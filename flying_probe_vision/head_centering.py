"""Experimental, bounded camera centering. Never controls Z.

This fresh, in-memory visual-servo session is separate from the saved fine
calibration. Only an explicit prepare request moves the machine to measure J.
The existing motion HTTP service remains the sole owner of the serial port.
"""
import copy
import json
import math
import re
import secrets
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request
from local_fiducial import DIFFERENCE_LIMIT, MOTION_LIMIT, LocalFiducial, settle_metric

MAX_STEP = 0.5
SESSION_RADIUS = 50.0
CLICK_DISTANCE = 20.0
FEED = 300
TRAVEL_FEED = 1500
CAL_TRAVEL_MAX = 8.0
CAL_TRAVEL_MIN = 3.0
CENTER_TOLERANCE_PX = 0.7
CENTER_ACCEPT_PX = 2.0
CENTER_ITERATIONS = 6
ARRIVAL = 0.04
REFERENCE_TTL = 120.0
APPROACH_MM = 1.0
SETTLE_TIMEOUT = 3.0
SETTLE_WINDOW = 0.12
# Fit and prediction errors are accepted relative to the half-travel used; closure and
# repeatability are mechanical diagnostics that only produce warnings.
THRESHOLDS = {"fit_max_mm": 0.05, "prediction_mm": 0.05}
WARN_CLOSURE_MM = 0.10
WARN_REPEATABILITY_MM = 0.05
TIP_OFFSET_MAX = 100.0   # the tip and the camera sit on the same head
TIP_SPREAD_WARN_MM = 0.15
BASE = "http://127.0.0.1:8765"


def unsettled_reason(detail):
    """Why the picture never counted as still: the last frame-to-frame comparison names the cause."""
    if detail is None:
        return "停稳检查没有拿到可比较的画面；未继续移动"
    if not detail["texture"]:
        return ("所选位置对比度太低或纹理太少，无法判断画面是否停稳（不是机器在晃）。"
                "请换黑白分明、有拐角的标记，例如棋盘格的角点；未继续移动")
    if detail["motion_px"] is None:
        return "所选位置的图案跟踪不上（模糊、反光或被遮挡），无法判断画面是否停稳；请对焦或换一个清晰的标记；未继续移动"
    if detail["motion_px"] > MOTION_LIMIT:
        return (f"画面还在晃：相邻两帧移动 {detail['motion_px']:.2f} px（上限 {MOTION_LIMIT:.2f} px）。"
                "请检查机头、相机和板子是否固定；未继续移动")
    return (f"画面位置没动，但相邻两帧亮度差异 {detail['difference']:.3f}（上限 {DIFFERENCE_LIMIT:.2f}）。"
            "多半是灯光频闪、曝光在自动变化，或标记对比度低而噪声大；请用稳定光源、固定曝光，"
            "或换黑白分明的标记（如棋盘格）；未继续移动")


class CenterError(Exception):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def require(test, message, status=409):
    if not test:
        raise CenterError(message, status)


def pair(value):
    require(isinstance(value, (list, tuple)) and len(value) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in value),
            "坐标必须是两个有限数字", 400)
    return np.asarray(value, dtype=float)


def checked_status(s, moving=False):
    require(s.get("connected") is True and s.get("homed") is True,
            "运动控制未连接或未回零，请先在运动页面完成回零")
    require(s.get("command_synced") is True and s.get("report_inches") is False,
            "运动控制通信或毫米单位未确认")
    require(not s.get("initializing") and not s.get("homing"), "机器正在初始化或回零")
    require(s.get("state") in (("Idle", "Run") if moving else ("Idle",)), "机器不是可用的停稳状态")
    if not moving:
        require(s.get("target") is None, "另一个移动尚未结束")
    return pair([s.get("x"), s.get("y")])


class MotionHTTP:
    def __init__(self):
        self.token = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path, body=None, timeout=2.0):
        headers = {}
        if self.token:
            headers["X-Token"] = self.token
        if body is not None:
            headers["Content-Type"] = "application/json"
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        req = urllib.request.Request(BASE + path, data=data, headers=headers)
        try:
            with self.opener.open(req, timeout=timeout) as response:
                require(response.geturl() == BASE + path, "运动接口重定向已拒绝")
                raw = response.read(1048577)
            require(len(raw) <= 1048576, "运动接口响应过大")
            return raw.decode("utf-8")
        except CenterError:
            raise
        except Exception:
            raise CenterError("运动服务通信失败；移动请求不会自动重发") from None

    def connect(self):
        text = self._request("/")
        match = re.search(r'\bconst\s+TOKEN\s*=\s*[\"\']([A-Za-z0-9_-]{24,256})[\"\']', text)
        require(match is not None, "无法读取运动服务认证")
        self.token = match.group(1)

    def status(self):
        require(self.token is not None, "运动服务尚未连接")
        return json.loads(self._request("/api/status"))

    def move(self, xy, feed=FEED):
        result = json.loads(self._request("/api/move", {"x": float(xy[0]), "y": float(xy[1]), "f": float(feed)}))
        require(result.get("ok") is True, str(result.get("error") or "移动被拒绝"))

    def stop(self):
        if self.token is None:
            self.connect()
        result = json.loads(self._request("/api/stop", {}, timeout=5))
        require(result.get("ok") is True, "急停请求未确认")


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()


def image_shift(before, after, center=None, radius=None):
    """Robust local translation from independent forward/backward LK matches."""
    a, b = gray(before), gray(after)
    require(a.shape == b.shape, "相机画面尺寸已变化")
    h, w = a.shape
    mask = np.zeros_like(a)
    if center is None:
        mask[h//6:5*h//6, w//6:5*w//6] = 255
    else:
        x, y = map(int, np.round(center))
        r = int(radius or 45)
        mask[max(0, y-r):min(h, y+r+1), max(0, x-r):min(w, x+r+1)] = 255
    p = cv2.goodFeaturesToTrack(a, 160, 0.02, 5 if center is not None else 10, mask=mask, blockSize=5)
    minimum = 5 if center is not None else 20
    require(p is not None and len(p) >= minimum, "画面局部纹理不足，请选择带清晰边缘的焊点")
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(25, 25), maxLevel=3)
    require(q is not None and ok is not None, "目标跟踪失败")
    back, bok, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(25, 25), maxLevel=3)
    require(back is not None and bok is not None, "反向跟踪失败")
    good = (ok.ravel() == 1) & (bok.ravel() == 1) & (np.linalg.norm(back-p, axis=2).ravel() < 0.8)
    aa, bb = p.reshape(-1, 2)[good], q.reshape(-1, 2)[good]
    require(len(aa) >= minimum, "目标纹理跟踪数量不足")
    transform, inliers = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC, ransacReprojThreshold=1.3)
    require(transform is not None and inliers is not None, "图像位移拟合失败")
    use = inliers.ravel().astype(bool)
    require(int(use.sum()) >= minimum and float(use.mean()) >= 0.65, "图像位移不一致，可能有遮挡或反光")
    scale = math.hypot(transform[0, 0], transform[1, 0])
    rotation = abs(math.atan2(transform[1, 0], transform[0, 0]))
    require(abs(scale-1) < 0.015 and rotation < 0.02, "图像出现缩放或旋转，请检查固定状态")
    displacement = bb[use] - aa[use]
    shift = np.median(displacement, axis=0).astype(float)
    residual = np.linalg.norm(displacement-shift, axis=1)
    require(float(np.percentile(residual, 90)) < 1.8, "局部图像位移散差过大")
    return shift, {"features": int(use.sum()), "spread_px": float(np.percentile(residual, 90))}


def target_patch(frame, point):
    # Public request validation stays strict; internal points are NumPy floats.
    p = pair(np.asarray(point).tolist())
    h, w = frame.shape[:2]
    require(34 <= p[0] < w-34 and 34 <= p[1] < h-34, "目标太靠近画面边缘，请选择距边缘至少 34 像素的位置")
    patch = cv2.getRectSubPix(gray(frame), (51, 51), tuple(map(float, p)))
    require(float(patch.std()) >= 12, "所选区域缺少清晰纹理，请点击焊点边缘附近的中心")
    return patch


def track_target(previous, current, point, prediction, template):
    a = gray(current)
    h, w = a.shape
    expected = np.asarray(point) + np.asarray(prediction)
    radius = int(min(25, max(7, np.linalg.norm(prediction)*0.55+4)))
    cx, cy = map(int, np.round(expected))
    x0, y0 = max(0, cx-25-radius), max(0, cy-25-radius)
    x1, y1 = min(w, cx+26+radius), min(h, cy+26+radius)
    region = a[y0:y1, x0:x1]
    require(min(region.shape) >= 55, "目标已接近画面边缘")
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(scores)
    require(math.isfinite(score) and score >= 0.78, "焊点图像匹配不足，已停止移动")
    ix, iy = loc
    competitors = scores.copy()
    competitors[max(0,iy-4):iy+5, max(0,ix-4):ix+5] = -1
    require(score-float(competitors.max()) >= 0.025, "附近存在相似焊点，无法唯一确认目标")
    delta = [0.0, 0.0]
    for axis, k in enumerate((ix, iy)):
        length = scores.shape[1-axis]
        if 0 < k < length-1:
            left, middle, right = (scores[iy, ix-1:ix+2] if axis == 0 else scores[iy-1:iy+2, ix])
            denom = float(left-2*middle+right)
            if denom < -1e-6:
                delta[axis] = float(np.clip(0.5*(left-right)/denom, -0.5, 0.5))
    found = np.asarray([x0+ix+25+delta[0], y0+iy+25+delta[1]])
    shift, detail = image_shift(previous, current, center=point, radius=42)
    require(np.linalg.norm(found-(np.asarray(point)+shift)) <= 2.2,
            "光流与焊点匹配不一致，已停止移动")
    return found, {**detail, "match": float(score)}


def matrix_ok(j):
    """The same bounds are used to accept a new measurement and to load a saved one."""
    if not np.all(np.isfinite(j)):
        return False
    singular = np.linalg.svd(j, compute_uv=False)
    return bool(singular[-1] >= 3 and singular[0] <= 250 and singular[0]/singular[-1] < 3)


def parabola(scores, ix, iy):
    delta = np.zeros(2)
    for axis in (0, 1):
        v = scores[iy, ix-1:ix+2] if axis == 0 else scores[iy-1:iy+2, ix]
        length = scores.shape[1-axis]
        if 0 < (ix, iy)[axis] < length-1:
            denom = float(v[0]-2*v[1]+v[2])
            if denom < -1e-6:
                delta[axis] = float(np.clip(0.5*(v[0]-v[2])/denom, -0.5, 0.5))
    return delta


def best_match(region, template, minimum, margin, label):
    """Best normalized match; the runner-up must be at least `margin` lower and >6 px away."""
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(scores)
    require(math.isfinite(score) and score >= minimum, label+"匹配不足，已停止移动")
    ix, iy = loc
    if margin:
        competitors = scores.copy()
        yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        competitors[(xx-ix)**2+(yy-iy)**2 <= 36] = -1
        require(score-float(competitors.max()) >= margin, "附近存在相似焊点，无法唯一确认目标")
    return float(score), ix, iy, parabola(scores, ix, iy)


def reacquire(previous, current, point, prediction, template):
    """Find `point` again after a large move.

    Optical flow from the previous frame is useless after a jump of tens of pixels and
    repeated pads look alike, so a large context patch is matched first and the small
    template only refines the position inside that result.
    """
    a, b = gray(previous), gray(current)
    h, w = b.shape
    point, prediction = np.asarray(point, dtype=float), np.asarray(prediction, dtype=float)
    expected = point+prediction
    half = int(min(100, point[0], point[1], w-1-point[0], h-1-point[1]))
    coarse, context_score, window = None, None, 12
    centre = expected
    if 2*half+1 >= 61:
        side = 2*half+1
        patch = cv2.getRectSubPix(a, (side, side), tuple(map(float, point)))
        radius = int(np.clip(math.ceil(0.15*np.linalg.norm(prediction))+10, 12, 48))
        cx, cy = map(int, np.round(expected))
        x0, y0 = max(0, cx-half-radius), max(0, cy-half-radius)
        x1, y1 = min(w, cx+half+radius+1), min(h, cy+half+radius+1)
        region = b[y0:y1, x0:x1]
        require(region.shape[0] >= side and region.shape[1] >= side, "目标已接近画面边缘")
        context_score, ix, iy, sub = best_match(region, patch, 0.6, 0.02, "周围图像")
        coarse = np.asarray([x0+ix+half, y0+iy+half], dtype=float)+sub
        centre, window = coarse, 6
    cx, cy = map(int, np.round(centre))
    x0, y0 = max(0, cx-25-window), max(0, cy-25-window)
    x1, y1 = min(w, cx+26+window), min(h, cy+26+window)
    region = b[y0:y1, x0:x1]
    require(min(region.shape) >= 55, "目标已接近画面边缘")
    score, ix, iy, sub = best_match(region, template, 0.78, 0 if coarse is not None else 0.02, "焊点图像")
    found = np.asarray([x0+ix+25, y0+iy+25], dtype=float)+sub
    require(coarse is None or np.linalg.norm(found-coarse) <= 2.5, "焊点匹配与周围图像不一致，已停止")
    return found, {"match": score, "context_match": context_score}


def write_json(path, data):
    """Write atomically: a temp file in the same directory, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class HeadCentering:
    def __init__(self, camera_getter, motion=None, log_dir=None):
        self.camera_getter = camera_getter
        self.motion = motion or MotionHTTP()
        self.log_dir = Path(log_dir) if log_dir is not None else Path(__file__).parent / "run" / "head_centering"
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.token = secrets.token_urlsafe(32)
        self.state = {"revision": 0, "phase": "idle", "busy": False, "prepared": False,
                      "message": "先拍图，选择 PCB 同一平面的清晰标记，再启动自动标定。",
                      "reference_id": None, "reference_url": None, "width": None, "height": None,
                      "reference_purpose": None, "reference_expires_at": None,
                      "calibration_target": None, "method": "local_fiducial_v2", "report_url": None,
                      "aim_px": None, "origin_xy": None, "current_xy": None, "target_px": None,
                      "error_px": None, "error_mm": None, "history": [], "validation": None,
                      "calibration": None, "repeatability": None,
                      "tip": {"offset_mm": None, "saved_at": None, "samples_mm": [], "spread_mm": None,
                              "mark_xy": None},
                      "limits": {"session_radius_mm": SESSION_RADIUS, "click_distance_mm": CLICK_DISTANCE,
                                 "step_mm": MAX_STEP, "center_tolerance_px": CENTER_TOLERANCE_PX,
                                 "center_accept_px": CENTER_ACCEPT_PX},
                      "fine_calibration_accepted": False, "probe_offset_applied": False}
        self.reference = None
        self.reference_xy = None
        self.reference_time = 0
        self.configuration = None
        self.j = self.m = None       # the active matrix; only an accepted calibration replaces it
        self.cal_j = None            # candidate matrix while a calibration is running
        self.camera_info = self.cal_camera = None
        self.origin = None
        self.last_xy = None
        self.pending = False
        self.deadline = None
        self.stopping = 0
        self.stop_failure = None
        self.fiducial = None
        self.fiducial_point = None
        self.tracking_xy = None
        self.calibrating = False
        self.settle_point = None
        self.settle_details = []
        self.last_report = None
        self.reach = SESSION_RADIUS
        # Tip offset = machine XY with the tip on a mark, minus machine XY with the camera centred on it.
        self.tip_offset = None
        self.tip_samples = []
        self.tip_mark = None
        self.centered = None
        self.one_sided = False       # the head stands where an approach() left it
        self.clear_needle = None     # set by the workbench: raises the needle before an XY move
        self.needle_cleared = False
        self._load_calibration()
        try:
            data = json.loads((self.log_dir/"tip_offset.json").read_text(encoding="utf-8"))
            offset = pair(data["offset_mm"])
            require(data["schema"] == 1 and np.linalg.norm(offset) <= TIP_OFFSET_MAX, "")
            self.tip_offset = offset
            self.state["tip"].update(offset_mm=offset.tolist(), saved_at=data.get("saved_at"))
        except Exception:
            pass
        # Reports survive restarts for diagnosis.
        try:
            report = json.loads((self.log_dir/"latest_calibration_report.json").read_text(encoding="utf-8"))
            if report.get("schema") == 2 and report.get("method") == "local_fiducial_v2":
                self.last_report = report
                self.state["report_url"] = "/api/head/center/report.json"
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def _load_calibration(self):
        try:
            data = json.loads((self.log_dir/"local_calibration.json").read_text(encoding="utf-8"))
            camera = data["camera"]
            j = np.asarray(data["pixel_shift_per_machine_mm"], dtype=float)
            require(data["schema"] == 1 and j.shape == (2, 2) and matrix_ok(j)
                    and type(camera["width"]) is int and type(camera["height"]) is int, "")
            warnings = (data.get("validation") or {}).get("warnings") or []
            self.j, self.m = j, -np.linalg.inv(j)
            self.cal_camera = {"name": camera.get("name"), "width": camera["width"], "height": camera["height"]}
            self.state["prepared"] = True
            self.state["calibration"] = {
                "source": "saved", "saved_at": data.get("saved_at"),
                "px_per_mm": float(np.mean(np.linalg.svd(j, compute_uv=False))),
                "resolution": [camera["width"], camera["height"]],
                "warnings": [w for w in warnings if isinstance(w, str)]}
        except Exception:
            self.j = self.m = self.cal_camera = None

    def _drop_reference(self):
        """Forget the frozen image and the fiducial selection; the active matrix is kept."""
        with self.lock:
            self.reference = self.reference_xy = self.fiducial = None
            self.fiducial_point = self.tracking_xy = self.settle_point = None
            self.reference_time = 0
            self.update(prepared=self.m is not None, reference_id=None, reference_url=None,
                        reference_purpose=None, reference_expires_at=None, calibration_target=None,
                        target_px=None, error_px=None, error_mm=None)

    @contextmanager
    def configuration_change(self):
        """Hold across camera mode/control mutations; serializes with start/prepare."""
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "点击居中正在运行，不能修改相机模式或参数")
            self._drop_reference()
            self.update(phase="idle", message="相机参数已修改，请重新拍图（分辨率变化时需重新标定）。"
                        if self.m is not None else "相机参数已修改，请重新拍图选择标定点。")
            yield

    def snapshot(self):
        with self.lock:
            return {"ok": True, **copy.deepcopy(self.state), "token": self.token}

    def update(self, **changes):
        with self.lock:
            self.state.update(changes)
            self.state["revision"] += 1

    def record(self, **values):
        values["time"] = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self.state["history"].append(values)
            self.state["revision"] += 1

    def _check(self):
        require(not self.cancel.is_set(), "操作已停止")
        require(self.deadline is None or time.monotonic() < self.deadline, "本次操作超时，已停止")

    def camera(self, initialize=False):
        camera = self.camera_getter()
        require(camera is not None, "头相机未连接")
        s = camera.status()
        require(s.get("running") is True and not s.get("error"), "头相机未运行或发生错误")
        config = (id(camera), id(getattr(camera, "_stop", camera)), s.get("name"), s.get("device"),
                  s.get("width"), s.get("height"), s.get("fps_target"), s.get("capture_generation"))
        require(type(s.get("width")) is int and type(s.get("height")) is int
                and min(s["width"], s["height"]) >= 100, "相机尺寸无效")
        if initialize:
            self.configuration = config
            self.camera_info = {"name": s.get("name"), "width": s["width"], "height": s["height"]}
            self.update(width=s["width"], height=s["height"], aim_px=[s["width"]//2, s["height"]//2])
        else:
            require(config == self.configuration, "相机或模式已变化，请重新测量方向与比例")
        return camera

    def status(self, moving=False):
        s = self.motion.status()
        xy = checked_status(s, moving)
        self.update(current_xy=xy.tolist())
        return s, xy

    def frame(self, expected):
        self._check()
        _, before = self.status()
        require(np.linalg.norm(before-expected) < ARRIVAL, "拍照前机器坐标已变化")
        camera = self.camera()
        seq, _ = camera.hub.get()
        for _ in range(2):
            new_seq, frame = camera.hub.wait(seq, 1.5)
            require(frame is not None and new_seq > seq, "相机没有新画面，已停止")
            seq = new_seq
        frame = frame.copy()
        require(frame.shape[1] == self.state["width"] and frame.shape[0] == self.state["height"], "图像尺寸改变")
        # The controller's Idle report does not prove the camera has stopped vibrating.
        # Observe the selected plane locally over a window of fresh frames.
        point = None if self.settle_point is None else np.asarray(self.settle_point, dtype=float)
        settle_radius = 32
        if self.calibrating and self.fiducial is not None:
            delta = expected-self.tracking_xy
            # The tracker sees one jump per sample (up to twice the half-travel), so the
            # search window grows with the predicted shift.
            prediction = self.fiducial_point + (self.cal_j@delta if self.cal_j is not None else 0)
            search = (max(12,min(48,int(math.ceil(np.linalg.norm(self.cal_j@delta)*0.25+10))))
                      if self.cal_j is not None else min(160,max(16,int(math.ceil(250*np.linalg.norm(delta)+10)))))
            settle_radius = min(48,self.fiducial.radius)
            try:
                point, _ = self.fiducial.locate(frame, prediction, search=search)
            except ValueError as exc:
                raise CenterError(str(exc)) from None
        if point is not None:
            end = time.monotonic()+SETTLE_TIMEOUT
            anchor = previous = frame.copy()
            start, count = time.monotonic(), 0
            detail = None
            while time.monotonic() < end:
                self._check()
                self.cancel.wait(0.04)
                new_seq, candidate = camera.hub.wait(seq, 0.6)
                require(candidate is not None and new_seq > seq, "相机停稳检查没有新画面")
                seq = new_seq
                candidate = candidate.copy()
                require(candidate.shape == previous.shape, "相机画面尺寸已变化")
                detail = settle_metric(previous, candidate, point=point, radius=settle_radius)
                window = settle_metric(anchor, candidate, point=point, radius=settle_radius)
                if detail["stable"] and window["stable"]:
                    count += 1
                    if count >= 3 and time.monotonic()-start >= SETTLE_WINDOW:
                        frame = candidate
                        measured = {"frames": count+1, "window_s": time.monotonic()-start,
                                    "motion_px": window["motion_px"], "difference": window["difference"]}
                        self.settle_details.append(measured)
                        self.update(settling=measured)
                        break
                else:
                    anchor, start, count = candidate.copy(), time.monotonic(), 0
                previous = candidate
            else:
                raise CenterError(unsettled_reason(detail))
        self._check()
        self.camera()
        require(frame.shape[1] == self.state["width"] and frame.shape[0] == self.state["height"], "图像尺寸改变")
        _, after = self.status()
        require(np.linalg.norm(after-before) < 0.02 and np.linalg.norm(after-expected) < ARRIVAL,
                "拍照期间机器被移动")
        if self.calibrating and self.fiducial is not None:
            try:
                self.fiducial_point, detail = self.fiducial.locate(frame, point, search=12)
            except ValueError as exc:
                raise CenterError(str(exc)) from None
            self.tracking_xy = expected.copy()
            self.record(kind="fiducial", xy=expected.tolist(), point_px=self.fiducial_point.tolist(), **detail)
        return frame

    def safe_xy(self, xy):
        require(np.all(np.isfinite(xy)), "非有限目标坐标")
        require(np.linalg.norm(xy-self.origin) <= self.reach, f"超出本次允许的 {self.reach:g} mm 范围，请重新准备")
        require(np.all(xy >= 1) and np.all(xy <= 299), "目标超出机器 1–299 mm 工作边界")

    def move_step(self, target, limit=MAX_STEP, feed=FEED):
        self._check()
        self.camera()
        target = np.asarray(target, dtype=float)
        self.safe_xy(target)
        _, start = self.status()
        require(np.linalg.norm(start-self.last_xy) < ARRIVAL, "检测到外部移动，本次操作已取消")
        distance = float(np.linalg.norm(target-start))
        require(distance <= limit+1e-6, f"单步移动超出 {limit:g} mm")
        self.record(kind="move", from_xy=start.tolist(), to_xy=target.tolist(), feed=feed)
        if self.clear_needle and not self.needle_cleared:  # once per operation: lowering is refused while busy
            self.clear_needle()
            self.needle_cleared = True
        self._check()
        self.pending = True  # Set before POST: a timeout can still mean the move was accepted.
        self.one_sided = False
        self.motion.move(target, feed)
        until, settled = time.monotonic()+8+2*distance/(feed/60), None
        while time.monotonic() < until:
            self._check()
            s, actual = self.status(moving=True)
            pending_target = s.get("target")
            if pending_target is not None:
                require(isinstance(pending_target, (list, tuple)) and len(pending_target) >= 2,
                        "运动服务目标格式改变")
                require(np.linalg.norm(pair(list(pending_target[:2]))-target) < ARRIVAL,
                        "检测到其他页面修改了移动目标")
            self.safe_xy(actual)
            delta = target-start
            denom = float(delta@delta)
            fraction = float(np.clip((actual-start)@delta/denom, 0, 1)) if denom else 0
            require(np.linalg.norm(actual-(start+fraction*delta)) < 0.08, "机器偏离本次移动路线")
            if s["state"] == "Idle" and s.get("target") is None and np.linalg.norm(actual-target) < ARRIVAL:
                settled = settled or time.monotonic()
                if time.monotonic()-settled >= 0.18:
                    self.pending = False
                    self.last_xy = actual.copy()
                    return actual
            else:
                settled = None
            self.cancel.wait(0.04)
        raise CenterError("移动未在预计时间内停稳")

    def approach(self, target, limit=25):
        """Back off APPROACH_MM on both axes, then finish with a +X/+Y move; one frame at the end."""
        target = np.asarray(target, dtype=float)
        pre = target-APPROACH_MM
        self.safe_xy(pre)
        self.safe_xy(target)
        self.move_step(pre, limit=limit, feed=TRAVEL_FEED)
        self.move_step(target, limit=2)
        self.one_sided = True
        return self.frame(self.last_xy)

    def reference_image(self, frame, xy, purpose="centering"):
        with self.lock:
            self.reference = frame.copy()
            self.reference_xy = np.asarray(xy).copy()
            self.reference_time = time.monotonic()
            identifier = secrets.token_hex(12)
            self.update(reference_id=identifier, reference_url="/api/head/center/reference.png?reference_id="+identifier,
                        reference_purpose=purpose, reference_expires_at=time.time()+REFERENCE_TTL)

    def _edge_ok(self, point):
        margin = self.fiducial.radius+60
        return margin <= point[0] <= self.state["width"]-margin and margin <= point[1] <= self.state["height"]-margin

    def _prepare(self):
        self.motion.connect()
        _, actual = self.status()
        require(np.linalg.norm(actual-self.reference_xy) < ARRIVAL, "选标记后机器被移动，请重新拍图选点")
        self.origin = actual.copy()
        self.last_xy = self.origin.copy()
        self.safe_xy(self.origin)
        self.camera()
        require(self.fiducial is not None, "请先选择标定点")
        self.cal_j = None
        self.calibrating = True
        self.tracking_xy = self.origin.copy()
        self.settle_details = []
        selected = self.fiducial_point.copy()
        self.frame(self.origin)
        require(np.linalg.norm(self.fiducial_point-selected) <= 1.2, "选点后标记已移动，请重新拍图选点")
        edge = "标记离画面边缘太近，请选择靠近画面中央的标记"
        require(self._edge_ok(self.fiducial_point), edge)
        # Validate the whole route against the machine limits before the first move.
        rough = [np.array(p, float) for p in ((2, 0), (0, 2))]
        main_unit = [np.array(p, float) for p in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        check_unit = [np.array(p, float) for p in ((.6, .5), (-.5, -.6))]
        for offset in rough+[u*CAL_TRAVEL_MAX for u in main_unit+check_unit]+[np.zeros(2)]:
            self.safe_xy(self.origin+offset)
            self.safe_xy(self.origin+offset-APPROACH_MM)
        self.update(origin_xy=self.origin.tolist())
        self.approach(self.origin)
        base_point = self.fiducial_point.copy()
        image_shifts, poses, returns = [], [], []

        def sample(offset, kind):
            self.approach(self.origin+offset)
            shift = self.fiducial_point-base_point
            displacement = self.last_xy-self.origin
            self.record(kind=kind, xy=self.last_xy.tolist(), offset=displacement.tolist(),
                        shift_px=shift.tolist(), point_px=self.fiducial_point.tolist())
            return displacement.copy(), shift.copy()

        def fit():
            return np.linalg.lstsq(np.asarray(poses), np.asarray(image_shifts), rcond=None)[0].T

        unreliable = "测得的比例或方向不可靠，请检查镜头、固定结构和运动"
        for i, offset in enumerate(rough):
            self.update(message=f"单标记粗略比例：{i+1}/{len(rough)}；正在等待局部画面停稳")
            pose, shift = sample(offset, "rough_sample")
            poses.append(pose)
            image_shifts.append(shift)
        self.cal_j = fit()
        require(matrix_ok(self.cal_j), unreliable)
        # Largest half-travel T for which every predicted fiducial position stays well inside the frame.
        travel = CAL_TRAVEL_MAX
        while travel >= CAL_TRAVEL_MIN-1e-9 and not all(
                self._edge_ok(base_point+self.cal_j@(u*travel)) for u in main_unit+check_unit):
            travel -= 0.5
        require(travel >= CAL_TRAVEL_MIN-1e-9, edge)
        for i, unit in enumerate(main_unit):
            self.update(message=f"单标记比例标定：{i+1}/{len(main_unit)}（行程 ±{travel:.1f} mm）；正在等待局部画面停稳")
            pose, shift = sample(unit*travel, "calibration_sample")
            poses.append(pose)
            image_shifts.append(shift)
        j = fit()
        require(matrix_ok(j), unreliable)
        self.cal_j = j
        inverse = np.linalg.inv(j)
        fit_errors = np.linalg.norm((np.asarray(image_shifts)-np.asarray(poses)@j.T)@inverse.T, axis=1)
        self.update(message="回到起点复核闭合")
        returns.append(sample(np.zeros(2), "return_check")[1])
        independent = []
        for i, unit in enumerate(check_unit):
            self.update(message=f"独立位置验证：{i+1}/{len(check_unit)}（不参与拟合）")
            pose, shift = sample(unit*travel, "independent_check")
            independent.append(float(np.linalg.norm(inverse@shift-pose)))
        for i in range(2):
            self.update(message=f"同向靠近回程复核：{i+1}/2")
            returns.append(sample(np.zeros(2), "return_check")[1])
        returned_mm = np.asarray(returns)@inverse.T
        verify_error = max(independent)
        return_error = float(np.max(np.linalg.norm(returned_mm,axis=1)))
        repeatability = float(np.max(np.linalg.norm(returned_mm-np.median(returned_mm,axis=0),axis=1)))
        warnings = []
        if return_error > WARN_CLOSURE_MM:
            warnings.append(f"回程误差 {return_error:.3f} mm 偏大；开环移动受机械重复性限制，点击居中依靠视觉反馈修正。")
        if repeatability > WARN_REPEATABILITY_MM:
            warnings.append(f"同向回程重复性 {repeatability:.3f} mm 偏大；开环移动受机械重复性限制，建议运行重复性测试。")
        measured = {"prediction_mm": verify_error, "independent_errors_mm": independent,
                    "closure_mm": return_error, "repeatability_mm": repeatability,
                    "fit_max_mm": float(max(fit_errors)), "travel_mm": travel, "condition": float(np.linalg.cond(j)),
                    "pixel_shift_per_machine_mm": j.tolist(), "machine_delta_per_pixel": (-inverse).tolist(),
                    "approach_mm": APPROACH_MM, "warnings": warnings,
                    "approach": "标定采样先退让 X/Y 各 1 mm，再沿正方向靠近；点击以局部视觉反馈修正",
                    "settling": {"samples":len(self.settle_details), "min_window_s":SETTLE_WINDOW,
                                 "max_motion_px":max((v["motion_px"] for v in self.settle_details),default=0.0)},
                    "thresholds":{**THRESHOLDS, "closure_mm_warning":WARN_CLOSURE_MM,
                                  "repeatability_mm_warning":WARN_REPEATABILITY_MM},
                    "training_points":len(poses), "independent_points":len(check_unit),
                    "scope": "当前高度、局部范围、固定速度下的相机居中检查；非完整镜头畸变或针尖落点标定"}
        # Only the matrix quality decides; closure and repeatability are mechanical diagnostics.
        failed = [name for name, limit in THRESHOLDS.items() if measured[name]/travel > limit]
        measured["passed"] = not failed
        measured["failed_checks"] = failed
        self.update(validation=measured)
        labels = {"fit_max_mm":"拟合", "prediction_mm":"独立验证"}
        require(not failed, "局部标定未通过："+"、".join(labels[name] for name in failed)
                +f"；独立 {verify_error:.3f} mm / 拟合 {measured['fit_max_mm']:.3f} mm（行程 ±{travel:.1f} mm）。"
                "请查看报告，检查标记、光照与固定")
        self.calibrating = False
        self.settle_point = self.fiducial_point.copy()
        final_frame = self.frame(self.last_xy)
        self.settle_point = None
        with self.lock:
            self._check()
            self.j, self.m, self.cal_j = j, -inverse, None
            self.cal_camera = dict(self.camera_info)
            saved_at = datetime.now(timezone.utc).isoformat()
            try:
                write_json(self.log_dir/"local_calibration.json",
                           {"schema": 1, "saved_at": saved_at, "camera": self.cal_camera,
                            "pixel_shift_per_machine_mm": j.tolist(), "validation": measured})
            except OSError:
                warnings.append("标定矩阵未能保存到磁盘，重启后需要重新标定。")
            self.reference_image(final_frame, self.last_xy)
            self.update(prepared=True, phase="ready", validation=measured,
                        calibration={"source": "session", "saved_at": saved_at,
                                     "px_per_mm": float(np.mean(np.linalg.svd(j, compute_uv=False))),
                                     "resolution": [self.cal_camera["width"], self.cal_camera["height"]],
                                     "warnings": list(warnings)},
                        message="局部标定通过，可切换点击焊点居中。"
                        +("".join(" 注意："+w for w in warnings)))

    def _anchor_camera(self):
        """Re-anchor to the machine's current position and check the matrix still fits the camera."""
        self.motion.connect()
        _, actual = self.status()
        self.origin = self.last_xy = actual.copy()
        require(np.all(actual >= 1) and np.all(actual <= 299), "机头还在回零点（工作范围之外），请先移到板子上方再拍图")
        self.camera(initialize=True)
        if self.cal_camera != self.camera_info:
            self.j = self.m = self.cal_camera = None
            self.update(prepared=False, calibration=None)
            raise CenterError("已保存的标定与当前相机或分辨率不符，请重新标定")
        self.update(origin_xy=actual.tolist())
        return actual

    def _capture(self):
        actual = self._anchor_camera()
        self.reference_image(self.frame(actual), actual)
        self.update(phase="ready", message="已拍摄新的选点图，点击焊点即可开始相机居中。",
                    target_px=None, error_px=None, error_mm=None)

    def _centered(self, current, error, message):
        error_mm = float(np.linalg.norm(self.m@error))
        with self.lock:
            self._check()
            self.reference_image(current, self.last_xy)
            # "xy" is where the target would sit exactly on the centre: the residual is removed.
            self.centered = {"reference_id": self.state["reference_id"], "at": self.last_xy.copy(),
                             "xy": self.last_xy+self.m@error, "one_sided": self.one_sided}
            self.update(phase="success", error_px=float(np.linalg.norm(error)), error_mm=error_mm,
                        message=message.format(px=float(np.linalg.norm(error)), mm=error_mm)
                        +("可点“针尖到相机中心”。" if self.tip_offset is not None else "针尖偏移尚未标定。"))

    def _center(self, point, reference, xy):
        template = target_patch(reference, point)
        self.settle_point = np.asarray(point).copy()
        current = self.frame(xy)
        target, _ = track_target(reference, current, point, [0,0], template)
        require(np.linalg.norm(target-point) <= 1.2, "拍照后 PCB 或相机发生移动，请重新拍图")
        aim = np.asarray(self.state["aim_px"], dtype=float)
        low = np.array([34.0, 34.0])
        high = np.array([self.state["width"]-35.0, self.state["height"]-35.0])
        moves, travel = 0, 0.0
        while True:
            self._check()
            error = target-aim
            self.update(target_px=target.tolist(), error_px=float(np.linalg.norm(error)),
                        message=f"相机居中中：第 {moves} 步，剩余 {np.linalg.norm(error):.2f} px")
            self.record(kind="observation", xy=self.last_xy.tolist(), target_px=target.tolist(),
                        error_px=float(np.linalg.norm(error)))
            if np.linalg.norm(error) <= CENTER_TOLERANCE_PX:
                # One more look at the stationary scene before declaring success.
                self.settle_point = target.copy()
                following = self.frame(self.last_xy)
                target, _ = track_target(current, following, target, [0,0], template)
                current = following
                error = target-aim
                self.record(kind="observation", xy=self.last_xy.tolist(), target_px=target.tolist(),
                            error_px=float(np.linalg.norm(error)))
                if np.linalg.norm(error) <= CENTER_TOLERANCE_PX:
                    self._centered(current, error, "相机已居中（剩余 {px:.2f} px，约 {mm:.3f} mm）。")
                    return
            if moves >= CENTER_ITERATIONS:
                break
            moves += 1
            delta = self.m@error
            length = float(np.linalg.norm(delta))
            require(np.all(np.isfinite(delta)) and length > 1e-6, "换算出的移动量无效")
            proposed = self.last_xy+delta
            self.safe_xy(proposed)
            require(np.linalg.norm(proposed-xy) <= CLICK_DISTANCE+1e-6, "本次移动超过 20 mm 范围，已停止")
            travel += length
            require(travel <= 30, "本次累计移动过长，已停止")
            self.settle_point = np.clip(target+self.j@delta, low, high)
            before = self.last_xy.copy()
            following = self.approach(proposed)
            prediction = self.j@(self.last_xy-before)
            found, detail = reacquire(current, following, target, prediction, template)
            observed = found-target
            # The 5 px floor (about 0.4 mm) covers backlash: the first move starts from wherever
            # a manual jog left the head. It is still less than a 0.5 mm pad pitch.
            require(np.linalg.norm(observed-prediction) <= max(5.0, 0.15*np.linalg.norm(prediction)),
                    "本步图像位移偏离预计，请重新标定")
            self.record(kind="track", displacement_px=observed.tolist(), **detail)
            target, current = found, following
        error = target-aim
        remaining = float(np.linalg.norm(error))
        if remaining <= CENTER_ACCEPT_PX:
            self._centered(current, error, "已尽力居中：剩余 {px:.2f} px（约 {mm:.3f} mm）；"
                           f"未达到 {CENTER_TOLERANCE_PX} px，受机械重复性限制。")
            return
        raise CenterError(f"居中未达标：{CENTER_ITERATIONS} 步后仍剩余 {remaining:.2f} px"
                          f"（约 {float(np.linalg.norm(self.m@error)):.3f} mm），已停止")

    def _repeatability(self):
        actual = self._anchor_camera()
        origin = actual.copy()
        reach = 2.0
        directions = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
        for unit in directions.values():
            for offset in (np.asarray(unit)*reach, np.zeros(2)):
                self.safe_xy(origin+offset)
                self.safe_xy(origin+offset-APPROACH_MM)
        inverse = np.linalg.inv(self.j)
        self.settle_point = np.array([self.state["width"]/2, self.state["height"]/2])
        base = self.approach(origin)
        modes = {"direct": [], "one_sided": []}
        by_direction = {name: [] for name in directions}
        for name, unit in directions.items():
            out = origin+np.asarray(unit)*reach
            for repeat in range(5):
                self.update(message=f"重复性测试：{name} 方向 {repeat+1}/5")
                self.move_step(out, limit=reach+0.5)
                self.move_step(origin, limit=reach+0.5)
                shift, _ = image_shift(base, self.frame(self.last_xy))
                error = inverse@shift
                modes["direct"].append(error)
                by_direction[name].append(error)
                self.move_step(out, limit=reach+0.5)
                shift, _ = image_shift(base, self.approach(origin))
                modes["one_sided"].append(inverse@shift)
                self.record(kind="repeatability", direction=name, repeat=repeat,
                            direct_mm=modes["direct"][-1].tolist(), one_sided_mm=modes["one_sided"][-1].tolist())

        def spread(values):
            values = np.asarray(values)
            deviation = np.abs(values-np.median(values, axis=0)).max(axis=0)
            return {"x": float(deviation[0]), "y": float(deviation[1])}

        direct, one_sided = spread(modes["direct"]), spread(modes["one_sided"])
        report = {"created_at": datetime.now(timezone.utc).isoformat(), "samples": len(modes["direct"]),
                  "direct_mm": direct, "one_sided_mm": one_sided,
                  "direct_by_direction_mm": {k: np.mean(v, axis=0).tolist() for k, v in by_direction.items()}}
        write_json(self.log_dir/"latest_repeatability.json", report)
        self.settle_point = None
        self._drop_reference()
        self.update(repeatability=report, phase="ready",
                    message=f"直接到位散布 X {direct['x']:.3f} / Y {direct['y']:.3f} mm；"
                            f"同向靠近 X {one_sided['x']:.3f} / Y {one_sided['y']:.3f} mm")

    def _begin(self, phase, message, worker):
        # Caller holds self.lock. No second worker can clear another's cancel flag.
        require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中，请等待")
        self.cancel.clear()
        self.stop_failure = None
        self.deadline = time.monotonic()+{"preparing": 900, "diagnosing": 300, "centering": 240,
                                          "tip_moving": 60}.get(phase, 30)
        self.operation = phase
        self.needle_cleared = False
        self.update(busy=True, phase=phase, message=message, history=[])
        threading.Thread(target=self._run, args=(worker,), daemon=True, name="head-centering").start()

    def _run(self, worker):
        operation = self.operation
        try:
            worker()
            self._check()
        except Exception as exc:
            reason = str(exc) if isinstance(exc, (CenterError, ValueError)) else "内部视觉处理失败，请检查后重新准备"
            # On image mismatch after a settled move, do not reset a stationary
            # controller unnecessarily. An unconfirmed POST must always stop.
            if self.pending and not self.cancel.is_set():
                try:
                    self.motion.stop()
                except Exception:
                    reason += "；急停通信也失败，请使用机器物理停止措施"
            # The active matrix survives; only the frozen image is dropped.
            self._drop_reference()
            self.update(phase="stopped" if self.cancel.is_set() else "error", message=reason)
            self.record(kind="error", message=reason)
        finally:
            with self.lock:
                if self.cancel.is_set():
                    self._drop_reference()
                    self.update(phase="stopped", message=self.stop_failure or "已停止；请重新回零后拍图。")
                self.pending = False
                self.calibrating = False
                self.reach = SESSION_RADIUS
                self.cal_j = None
                self.settle_point = None
                self.deadline = None
                saved = copy.deepcopy(self.state)  # Deliberately excludes authentication token.
                saved["busy"] = False
                if operation == "preparing":
                    self.last_report = {"schema":2, "method":"local_fiducial_v2", "created_at":datetime.now(timezone.utc).isoformat(),
                                        "accepted":saved["phase"] == "ready" and bool((saved["validation"] or {}).get("passed")), "result":saved,
                                        "automatic_reuse":False, "lens_distortion_calibrated":False, "probe_offset_applied":False}
                    self.update(report_url="/api/head/center/report.json")
                    report_copy = copy.deepcopy(self.last_report)
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ.json")
                (self.log_dir/name).write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                if operation == "preparing":
                    temp = self.log_dir/(name+".tmp")
                    temp.write_text(json.dumps(report_copy, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                    with self.lock:
                        if self.last_report.get("created_at") == report_copy["created_at"]:
                            temp.replace(self.log_dir/"latest_calibration_report.json")
                        else:
                            temp.unlink(missing_ok=True)
            except Exception:
                pass
            finally:
                with self.lock:
                    if self.cancel.is_set():
                        self._drop_reference()
                        self.update(phase="stopped", message=self.stop_failure or "已停止；请重新回零后拍图。")
                    self.update(busy=False)

    def _selection(self):
        self.motion.connect()
        _, xy = self.status()
        self.origin = self.last_xy = xy.copy()
        self.camera(initialize=True)
        frame = self.frame(xy)
        with self.lock:
            self._check()
            self.reference_image(frame, xy, purpose="calibration")
            self.update(phase="selecting", origin_xy=xy.tolist(),
                        message="点击冻结图内 PCB 同一平面的清晰标记或棋盘内角；选点本身不会移动。")

    def selection(self):
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中")
            self._drop_reference()
            self._begin("capturing_selection", "正在拍摄标定选点图（不移动）…", self._selection)
            return self.snapshot()

    def _check_selection(self, reference_id):
        require(self.state["reference_purpose"] == "calibration" and self.reference is not None,
                "请先拍摄标定选点图")
        require(reference_id == self.state["reference_id"], "选点图已更新，请重新选点")
        require(time.monotonic()-self.reference_time <= REFERENCE_TTL, "标定选点图超过 2 分钟，请重新拍图")
        self.camera()
        _, actual = self.status()
        require(np.linalg.norm(actual-self.reference_xy) < ARRIVAL, "选点后机器已移动，请重新拍图")

    def target(self, body):
        point = pair(body.get("point"))
        radius = body.get("radius_px", 32)
        require(type(radius) is int and 16 <= radius <= 64, "标记半径应为 16–64 像素的整数", 400)
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中")
            require(self.state["phase"] in ("selecting", "target_ready"), "请重新拍图选择标定点")
            self._check_selection(body.get("reference_id"))
            try:
                fiducial = LocalFiducial(self.reference, point, radius=radius)
                # Check the widest pre-calibration search now, before any movement.
                fiducial.locate(self.reference, point, search=160)
            except ValueError as exc:
                raise CenterError(str(exc), 400) from None
            self.fiducial = fiducial
            self.fiducial_point = point.copy()
            self.tracking_xy = self.reference_xy.copy()
            self.update(phase="target_ready", calibration_target={"point_px":point.tolist(), "radius_px":radius},
                        message="已选定局部标记。确认选区都在 PCB 同一平面，勾选净空后启动自动标定。")
            return self.snapshot()

    def prepare(self, body):
        require(body.get("clearance_confirmed") is True, "请先确认 PCB、相机固定且周围 50 mm 无碰撞", 400)
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中")
            require(self.state["phase"] == "target_ready" and self.fiducial is not None, "请先拍图并选择同平面标记")
            self._check_selection(body.get("reference_id"))
            self.update(target_px=None, error_px=None, validation=None)
            self._begin("preparing", "正在用选定的标记自动标定方向与比例…", self._prepare)
            return self.snapshot()

    def capture(self):
        with self.lock:
            require(self.state["prepared"], "请先完成当前 PCB 高度下的方向与比例检查")
            self._begin("capturing", "正在拍摄停稳后的选点图…", self._capture)
            return self.snapshot()

    def repeatability(self, body):
        require(body.get("clearance_confirmed") is True, "请先确认 PCB、相机固定且周围 5 mm 无碰撞", 400)
        with self.lock:
            require(self.state["prepared"] and self.m is not None, "请先完成当前 PCB 高度下的方向与比例检查")
            self._begin("diagnosing", "正在测量机械重复性（共 40 次小移动）…", self._repeatability)
            return self.snapshot()

    def start(self, body):
        point = pair(body.get("point"))
        with self.lock:
            require(not self.state["busy"], "已有操作进行中")
            require(self.state["prepared"] and self.reference is not None and self.state["reference_purpose"] == "centering",
                    "请先完成局部标定并拍摄居中选点图")
            require(body.get("reference_id") == self.state["reference_id"], "选点图已更新，请使用最新图片")
            require(time.monotonic()-self.reference_time <= REFERENCE_TTL, "选点图超过 2 分钟，请重新拍图")
            target_patch(self.reference, point)
            delta = self.m@(point-np.asarray(self.state["aim_px"]))
            require(np.linalg.norm(delta) <= CLICK_DISTANCE, "目标距离中心超过本次 20 mm 上限，请先粗移到附近")
            self.safe_xy(self.reference_xy+delta)
            reference, xy = self.reference.copy(), self.reference_xy.copy()
            self._begin("centering", "正在核对选点图与当前图像…", lambda: self._center(point, reference, xy))
            return self.snapshot()

    # ---- Tip offset: prick a mark with the tip, centre the camera on it, subtract. ----

    def _tip_update(self, **changes):
        samples = np.asarray(self.tip_samples, dtype=float).reshape(-1, 2)
        spread = float(np.linalg.norm(samples-self.tip_offset, axis=1).max()) if len(samples) > 1 else None
        self.update(tip={**self.state["tip"], "samples_mm": samples.tolist(), "spread_mm": spread,
                         "offset_mm": None if self.tip_offset is None else self.tip_offset.tolist(),
                         "mark_xy": None if self.tip_mark is None else self.tip_mark.tolist()}, **changes)

    def _is_centered(self):
        return (self.state["phase"] == "success" and self.centered is not None
                and self.centered["reference_id"] == self.state["reference_id"])

    def _tip_ready(self, offset=True):
        require(self.state["prepared"] and self.m is not None, "请先完成近焦局部标定")
        require(not offset or self.tip_offset is not None, "尚未标定针尖偏移")

    def _tip_mark(self):
        # The same +X/+Y approach as centring, so backlash cancels in the difference.
        self.approach(self._anchor_camera())
        with self.lock:
            self._check()
            self.tip_mark = self.last_xy.copy()
            self._drop_reference()
            self._tip_update(phase="ready", message="针尖位置已记录。现在让针尖在标记纸上留下针眼（机头不要再动），"
                             "然后把相机移到针眼上方，点“拍图居中”再点针眼。")

    def _tip_move(self, target, freeze, message):
        """One-sided move to target(actual); `freeze` leaves a centring image of the arrival."""
        actual = self._anchor_camera()
        self.reach = TIP_OFFSET_MAX+5
        frame = self.approach(target(actual), limit=self.reach)
        self.reach = SESSION_RADIUS
        self.origin = self.last_xy.copy()
        with self.lock:
            self._check()
            if freeze:
                self.reference_image(frame, self.last_xy)
            else:
                self._drop_reference()
            self.update(phase="ready", origin_xy=self.origin.tolist(), target_px=None, error_px=None,
                        error_mm=None, message=message)

    def tip_mark_here(self):
        with self.lock:
            self._tip_ready(offset=False)
            self._begin("tip_marking", "正在同向靠近并记录针尖位置（先退 1 mm 再回来）…", self._tip_mark)
            return self.snapshot()

    def tip_view(self, body):
        """Put the camera where the tip is now, or over the pending mark."""
        with self.lock:
            self._tip_ready()
            offset = self.tip_offset.copy()
            mark = None
            if body.get("mark") is True:
                require(self.tip_mark is not None, "请先记录针尖位置")
                mark = self.tip_mark.copy()
            self._begin("tip_moving", "正在把相机移到针尖所在的位置…",
                        lambda: self._tip_move(lambda actual: (actual if mark is None else mark)-offset, True,
                                               "相机已移到针尖刚才所在的位置，点击目标即可居中。"))
            return self.snapshot()

    def tip_go(self):
        """Put the tip where the camera centre is looking."""
        with self.lock:
            self._tip_ready()
            offset = self.tip_offset.copy()
            centred = self.centered if self._is_centered() else None

            def target(actual):
                exact = centred is not None and np.linalg.norm(actual-centred["at"]) < ARRIVAL
                return (centred["xy"] if exact else actual)+offset
            self._begin("tip_moving", "正在把针尖移到相机对准的位置…",
                        lambda: self._tip_move(target, False, "针尖已移到相机刚才对准的位置。"))
            return self.snapshot()

    def tip_record(self):
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中")
            require(self.tip_mark is not None, "请先记录针尖位置并留下针眼")
            require(self._is_centered(), "请先把相机移到针眼上方，拍图居中点针眼，成功后再记录")
            require(self.centered["one_sided"], "这次居中没有移动，无法保证同向靠近；请微动 1 mm 后重新拍图居中")
            sample = self.tip_mark-self.centered["xy"]
            require(np.linalg.norm(sample) <= TIP_OFFSET_MAX, "针眼与相机距离超过 100 mm，请确认点的是刚才的针眼")
            self.tip_samples.append(sample)
            self.tip_offset = np.mean(self.tip_samples, axis=0)
            self.tip_mark = self.centered = None
            saved_at = datetime.now(timezone.utc).isoformat()
            self.state["tip"]["saved_at"] = saved_at
            self._tip_update()
            tip = self.state["tip"]
            count = len(self.tip_samples)
            message = f"针尖偏移 X {tip['offset_mm'][0]:+.3f} / Y {tip['offset_mm'][1]:+.3f} mm（{count} 次）。"
            if count == 1:
                message += "建议换两个位置再各做一次取平均。"
            else:
                message += f"各次与平均最大相差 {tip['spread_mm']:.3f} mm。"
                if tip["spread_mm"] > TIP_SPREAD_WARN_MM:
                    message += "相差偏大：请检查针是否松动、针眼是否点准，或清空后重做。"
            try:
                write_json(self.log_dir/"tip_offset.json", {"schema": 1, "saved_at": saved_at, **{
                    k: tip[k] for k in ("offset_mm", "samples_mm", "spread_mm")}})
            except OSError:
                message += "未能保存到磁盘，重启后需要重做。"
            self.update(message=message)
            return self.snapshot()

    def tip_reset(self):
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中")
            self.tip_samples, self.tip_mark = [], None
            self._tip_update(message="已清空本次采样。" + ("已保存的偏移继续使用，记录新的采样后会被替换。"
                                                    if self.tip_offset is not None else ""))
            return self.snapshot()

    def stop(self):
        with self.lock:
            self.cancel.set()  # This short state lock is never held during a move or poll.
            self.stopping += 1
            self._drop_reference()
            self.tip_mark = None  # re-homing after a stop shifts the coordinates slightly
            self._tip_update()
            self.update(phase="stopped", message="已停止；请重新回零后拍图。")
        try:
            self.motion.stop()
        except Exception:
            self.stop_failure = "急停通信失败，请使用机器物理停止措施。"
            self.update(message="急停通信失败，请使用机器物理停止措施。")
            raise CenterError("急停通信失败，请使用机器物理停止措施", 503) from None
        finally:
            with self.lock:
                self.stopping -= 1
        return self.snapshot()


def make_blueprint(camera_getter, controller=None):
    service = controller or HeadCentering(camera_getter)
    bp = Blueprint("head_centering", __name__)
    bp.centering = service

    @bp.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @bp.get("/api/head/center/state")
    def state():
        return jsonify(service.snapshot())

    @bp.get("/api/head/center/report.json")
    def report():
        with service.lock:
            require(service.last_report is not None, "尚无本次标定报告", 404)
            data = copy.deepcopy(service.last_report)
        return Response(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),mimetype="application/json",
                        headers={"Content-Disposition":"attachment; filename=local-calibration-report.json"})

    @bp.get("/api/head/center/reference.png")
    def reference():
        with service.lock:
            require(service.reference is not None and request.args.get("reference_id") == service.state["reference_id"],
                    "选点图已失效，请重新拍图", 404)
            image = service.reference.copy()
        ok, encoded = cv2.imencode(".png", image)
        require(ok, "无法编码选点图", 500)
        return Response(encoded.tobytes(), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @bp.before_request
    def authorization():
        if request.method == "POST":
            supplied = request.headers.get("X-Center-Token", "")
            require(secrets.compare_digest(supplied, service.token), "点击居中会话已更新，请刷新页面", 403)
            origin = request.headers.get("Origin")
            require(origin is None or origin.rstrip("/") == request.host_url.rstrip("/"), "拒绝跨站运动请求", 403)

    @bp.errorhandler(CenterError)
    def error(exc):
        return jsonify({"ok": False, "error": str(exc)}), exc.status

    @bp.post("/api/head/center/<action>")
    def action(action):
        data = request.get_json(silent=True)
        require(isinstance(data, dict), "请求必须是 JSON 对象", 400)
        if action == "selection":
            return jsonify(service.selection())
        if action == "target":
            return jsonify(service.target(data))
        if action == "prepare":
            return jsonify(service.prepare(data))
        if action == "capture":
            return jsonify(service.capture())
        if action == "start":
            return jsonify(service.start(data))
        if action == "repeatability":
            return jsonify(service.repeatability(data))
        if action == "tip_mark":
            return jsonify(service.tip_mark_here())
        if action == "tip_view":
            return jsonify(service.tip_view(data))
        if action == "tip_go":
            return jsonify(service.tip_go())
        if action == "tip_record":
            return jsonify(service.tip_record())
        if action == "tip_reset":
            return jsonify(service.tip_reset())
        if action == "stop":
            return jsonify(service.stop())
        raise CenterError("未知操作", 404)

    return bp
