"""Experimental, bounded camera centering. Never controls Z or assumes probe offset.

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
from local_fiducial import LocalFiducial, settle_metric

MAX_STEP = 0.5
SESSION_RADIUS = 50.0
CLICK_DISTANCE = 20.0
FEED = 300
ARRIVAL = 0.04
REFERENCE_TTL = 120.0
APPROACH_MM = 1.0
SETTLE_TIMEOUT = 3.0
SETTLE_WINDOW = 0.12
THRESHOLDS = {"fit_max_mm": 0.2, "prediction_mm": 0.2, "closure_mm": 0.15,
              "repeatability_mm": 0.1}
BASE = "http://127.0.0.1:8765"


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

    def move(self, xy):
        result = json.loads(self._request("/api/move", {"x": float(xy[0]), "y": float(xy[1]), "f": FEED}))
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
                      "error_px": None, "history": [], "validation": None,
                      "limits": {"session_radius_mm": SESSION_RADIUS, "click_distance_mm": CLICK_DISTANCE,
                                 "step_mm": MAX_STEP, "center_tolerance_px": 2.0},
                      "fine_calibration_accepted": False, "probe_offset_applied": False}
        self.reference = None
        self.reference_xy = None
        self.reference_time = 0
        self.configuration = None
        self.j = self.m = None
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
        # Reports survive restarts for diagnosis; no stored matrix is auto-armed.
        try:
            report = json.loads((self.log_dir/"latest_calibration_report.json").read_text(encoding="utf-8"))
            if report.get("schema") == 2 and report.get("method") == "local_fiducial_v2":
                self.last_report = report
                self.state["report_url"] = "/api/head/center/report.json"
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    @contextmanager
    def configuration_change(self):
        """Hold across camera mode/control mutations; serializes with start/prepare."""
        with self.lock:
            require(not self.state["busy"] and not self.stopping, "点击居中正在运行，不能修改相机模式或参数")
            self.reference = None
            self.fiducial = None
            self.update(prepared=False, reference_id=None, reference_url=None, reference_purpose=None,
                        reference_expires_at=None, calibration_target=None, phase="idle",
                        message="相机参数已修改，请重新拍图选择标定点。")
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
            prediction = self.fiducial_point + (self.j@delta if self.j is not None else 0)
            search = (max(12,min(32,int(math.ceil(np.linalg.norm(self.j@delta)*0.5+8))))
                      if self.j is not None else min(160,max(16,int(math.ceil(250*np.linalg.norm(delta)+10)))))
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
                raise CenterError("局部标记画面未停稳，请检查振动、光照、固定或标记纹理；未继续移动")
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
        require(np.linalg.norm(xy-self.origin) <= SESSION_RADIUS, "超出本次确认的 50 mm 范围，请重新准备")
        require(np.all(xy >= 1) and np.all(xy <= 299), "目标超出机器 1–299 mm 工作边界")

    def move_step(self, target):
        self._check()
        self.camera()
        target = np.asarray(target, dtype=float)
        self.safe_xy(target)
        _, start = self.status()
        require(np.linalg.norm(start-self.last_xy) < ARRIVAL, "检测到外部移动，本次操作已取消")
        require(np.linalg.norm(target-start) <= MAX_STEP+1e-6, "单步移动超出 0.5 mm")
        self.record(kind="move", from_xy=start.tolist(), to_xy=target.tolist(), feed=FEED)
        self._check()
        self.pending = True  # Set before POST: a timeout can still mean the move was accepted.
        self.motion.move(target)
        until, settled = time.monotonic()+8, None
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
        raise CenterError("移动未在 8 秒内停稳")

    def move_to(self, target):
        start = self.last_xy.copy()
        n = max(1, math.ceil(float(np.linalg.norm(target-start))/MAX_STEP))
        for i in range(1, n+1):
            self.move_step(start+(np.asarray(target)-start)*i/n)

    def approach(self, target):
        """Use the same final +X/+Y approach for measurement endpoints."""
        endpoints = (np.asarray(target)-APPROACH_MM, np.asarray(target))
        for endpoint in endpoints:
            self.safe_xy(endpoint)
        for endpoint in endpoints:
            start = self.last_xy.copy()
            n = max(1, math.ceil(float(np.linalg.norm(endpoint-start))/MAX_STEP))
            for i in range(1, n+1):
                self.move_step(start+(endpoint-start)*i/n)
                self.frame(self.last_xy)

    def reference_image(self, frame, xy, purpose="centering"):
        with self.lock:
            self.reference = frame.copy()
            self.reference_xy = np.asarray(xy).copy()
            self.reference_time = time.monotonic()
            identifier = secrets.token_hex(12)
            self.update(reference_id=identifier, reference_url="/api/head/center/reference.png?reference_id="+identifier,
                        reference_purpose=purpose, reference_expires_at=time.time()+REFERENCE_TTL)

    def _prepare(self):
        self.motion.connect()
        _, actual = self.status()
        require(np.linalg.norm(actual-self.reference_xy) < ARRIVAL, "选标记后机器被移动，请重新拍图选点")
        self.origin = actual.copy()
        self.last_xy = self.origin.copy()
        self.safe_xy(self.origin)
        self.camera()
        require(self.fiducial is not None, "请先选择标定点")
        self.j = self.m = None
        self.calibrating = True
        self.tracking_xy = self.origin.copy()
        self.settle_details = []
        selected = self.fiducial_point.copy()
        self.frame(self.origin)
        require(np.linalg.norm(self.fiducial_point-selected) <= 1.2, "选点后标记已移动，请重新拍图选点")
        # Validate the complete calibration and direction-diagnostic route before motion.
        training = [np.array(p, float) for p in ((1.5,0),(-1.5,0),(0,1.5),(0,-1.5),
                                                (1.5,1.5),(-1.5,1.5),(-1.5,-1.5),(1.5,-1.5))]
        checking = [np.array(p, float) for p in ((.65,.9),(-.65,.9),(-.65,-.9),(.65,-.9))]
        for offset in training+checking+[np.zeros(2),np.array([1.,0.]),np.array([0.,1.])]:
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

        for i, offset in enumerate(training):
            self.update(message=f"单标记比例标定：{i+1}/{len(training)}；正在等待局部画面停稳")
            pose, shift = sample(offset, "calibration_sample")
            poses.append(pose)
            image_shifts.append(shift)
        j = np.linalg.lstsq(np.asarray(poses), np.asarray(image_shifts), rcond=None)[0].T
        singular = np.linalg.svd(j, compute_uv=False)
        require(np.all(np.isfinite(j)) and singular[-1] >= 3 and singular[0] <= 250 and singular[0]/singular[-1] < 3,
                "测得的比例或方向不可靠，请检查镜头、固定结构和运动")
        self.j = j
        inverse = np.linalg.inv(j)
        fit_errors = np.linalg.norm((np.asarray(image_shifts)-np.asarray(poses)@j.T)@inverse.T, axis=1)
        returns.append(sample(np.zeros(2), "return_check")[1])
        independent = []
        for i, offset in enumerate(checking):
            self.update(message=f"独立位置验证：{i+1}/{len(checking)}（不参与拟合）")
            pose, shift = sample(offset, "independent_check")
            independent.append(float(np.linalg.norm(inverse@shift-pose)))

        # Measure bidirectional arrival differences separately. They are a diagnostic,
        # not an unconditional coordinate correction or proof of mechanical backlash.
        bidirectional = {}
        for axis, name in enumerate(("x", "y")):
            groups = {1: [], -1: []}
            for repeat in range(3):
                for direction in (1, -1):
                    self.update(message=f"{name.upper()} 轴双向到位检查：{repeat+1}/3；此项单独报告")
                    pre = self.origin.copy()
                    pre[axis] -= direction*APPROACH_MM
                    self.approach(pre)
                    start = self.last_xy.copy()
                    n = max(1, math.ceil(float(np.linalg.norm(self.origin-start))/MAX_STEP))
                    for k in range(1, n+1):
                        self.move_step(start+(self.origin-start)*k/n)
                        self.frame(self.last_xy)
                    groups[direction].append((inverse@(self.fiducial_point-base_point)).tolist())
                    self.record(kind="direction_check", axis=name, direction=direction,
                                repeat=repeat, apparent_mm=groups[direction][-1])
            positive, negative = np.asarray(groups[1]), np.asarray(groups[-1])
            vector = np.median(negative,axis=0)-np.median(positive,axis=0)
            spread = max(float(np.max(np.linalg.norm(group-np.median(group,axis=0),axis=1)))
                         for group in (positive,negative))
            bidirectional[name+"_mm"] = abs(float(vector[axis]))
            bidirectional[name+"_vector_mm"] = vector.tolist()
            bidirectional[name+"_repeatability_mm"] = spread
            bidirectional[name+"_samples_mm"] = {"positive": positive.tolist(), "negative": negative.tolist()}

        for i in range(3):
            self.update(message=f"同向靠近回程复核：{i+1}/3")
            returns.append(sample(np.zeros(2), "return_check")[1])
        returned_mm = np.asarray(returns)@inverse.T
        verify_error = max(independent)
        return_error = float(np.max(np.linalg.norm(returned_mm,axis=1)))
        repeatability = float(np.max(np.linalg.norm(returned_mm-np.median(returned_mm,axis=0),axis=1)))
        measured = {"prediction_mm": verify_error, "independent_errors_mm": independent,
                    "closure_mm": return_error, "repeatability_mm": repeatability,
                    "fit_max_mm": float(max(fit_errors)), "condition": float(np.linalg.cond(j)),
                    "pixel_shift_per_machine_mm": j.tolist(), "machine_delta_per_pixel": (-inverse).tolist(),
                    "backlash": bidirectional, "approach_mm": APPROACH_MM,
                    "approach": "标定采样先退让 X/Y 各 1 mm，再沿正方向靠近；点击以局部视觉反馈修正",
                    "settling": {"samples":len(self.settle_details), "min_window_s":SETTLE_WINDOW,
                                 "max_motion_px":max((v["motion_px"] for v in self.settle_details),default=0.0)},
                    "thresholds":THRESHOLDS.copy(), "training_points":len(training), "independent_points":len(checking),
                    "scope": "当前高度、局部范围、固定速度下的相机居中检查；非完整镜头畸变或针尖落点标定"}
        failed = [name for name, limit in THRESHOLDS.items() if measured[name] > limit]
        if max(bidirectional["x_repeatability_mm"],bidirectional["y_repeatability_mm"]) > 0.15:
            failed.append("direction_repeatability")
        measured["passed"] = not failed
        measured["failed_checks"] = failed
        self.update(validation=measured)
        labels = {"fit_max_mm":"拟合", "prediction_mm":"独立验证", "closure_mm":"回程", "repeatability_mm":"重复性",
                  "direction_repeatability":"双向检查重复性"}
        require(not failed, "局部标定未通过："+"、".join(labels[name] for name in failed)
                +f"；独立 {verify_error:.3f} mm / 回程 {return_error:.3f} mm。请查看报告，检查标记、光照、固定与机构重复性")
        self.j, self.m = j, -inverse
        self.calibrating = False
        self.settle_point = self.fiducial_point.copy()
        final_frame = self.frame(self.last_xy)
        self.settle_point = None
        with self.lock:
            self._check()
            self.reference_image(final_frame, self.last_xy)
            self.update(prepared=True, phase="ready", message="局部标定与独立检查通过，可切换点击焊点居中；未标定镜头畸变和针尖偏移。")

    def _capture(self):
        _, actual = self.status()
        require(np.linalg.norm(actual-self.last_xy) < ARRIVAL, "机器在其他页面移动过，请重新测量方向与比例")
        self.safe_xy(actual)
        self.reference_image(self.frame(actual), actual)
        self.update(phase="ready", message="已拍摄新的选点图，点击焊点即可开始相机居中。", target_px=None, error_px=None)

    def _center(self, point, reference, xy):
        template = target_patch(reference, point)
        self.settle_point = np.asarray(point).copy()
        current = self.frame(xy)
        target, _ = track_target(reference, current, point, [0,0], template)
        require(np.linalg.norm(target-point) <= 1.2, "拍照后 PCB 或相机发生移动，请重新拍图")
        aim = np.asarray(self.state["aim_px"], dtype=float)
        previous_error = float(np.linalg.norm(target-aim))
        no_progress, stable, travel = 0, 0, 0.0
        for step in range(61):
            self._check()
            error = float(np.linalg.norm(target-aim))
            self.update(target_px=target.tolist(), error_px=error, message=f"相机居中中：第 {step} 步，剩余 {error:.2f} px")
            self.record(kind="observation", xy=self.last_xy.tolist(), target_px=target.tolist(), error_px=error)
            if error <= 2.0:
                stable += 1
                if stable >= 2:
                    with self.lock:
                        self._check()
                        self.reference_image(current, self.last_xy)
                        self.update(phase="success", message=f"相机已居中，连续两帧误差 ≤ 2 px（本次 {error:.2f} px）。未补偿针尖偏移。")
                    return
                self.settle_point = target.copy()
                following = self.frame(self.last_xy)
                target, _ = track_target(current, following, target, [0,0], template)
                current = following
                continue
            stable = 0
            require(step < 60, "达到本次 60 步上限，已停止")
            delta = self.m@(target-aim)
            length = float(np.linalg.norm(delta))
            require(length > 1e-6, "换算出的移动量无效")
            delta *= min(0.7, MAX_STEP/length)
            proposed = self.last_xy+delta
            self.safe_xy(proposed)
            require(np.linalg.norm(proposed-xy) <= CLICK_DISTANCE+1e-6, "本次移动超过 20 mm 范围，已停止")
            travel += float(np.linalg.norm(delta))
            require(travel <= 30, "本次累计移动过长，已停止")
            actual = self.move_step(proposed)
            self.settle_point = target+self.j@delta
            following = self.frame(actual)
            prediction = self.j@delta
            tracked, detail = track_target(current, following, target, prediction, template)
            observed = tracked-target
            require(float(observed@prediction) >= -2.0, "观察到的方向与预计不符，已停止")
            require(np.linalg.norm(observed-prediction) <= max(3, np.linalg.norm(prediction)*0.7),
                    "本步图像位移偏离预计，请重新测量比例")
            new_error = float(np.linalg.norm(tracked-aim))
            require(new_error <= previous_error+3.0, "目标正在远离中心，已停止")
            no_progress = no_progress+1 if new_error > previous_error-0.25 else 0
            require(no_progress < 4, "连续四步没有明显靠近中心，已停止")
            self.record(kind="track", displacement_px=observed.tolist(), **detail)
            previous_error, target, current = new_error, tracked, following
        raise CenterError("本次居中未完成")

    def _begin(self, phase, message, worker):
        # Caller holds self.lock. No second worker can clear another's cancel flag.
        require(not self.state["busy"] and not self.stopping, "已有操作或急停进行中，请等待")
        self.cancel.clear()
        self.stop_failure = None
        self.deadline = time.monotonic()+(900 if phase == "preparing" else 240 if phase == "centering" else 30)
        self.operation = phase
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
            self.update(prepared=False, phase="stopped" if self.cancel.is_set() else "error", message=reason)
            self.record(kind="error", message=reason)
        finally:
            with self.lock:
                if self.cancel.is_set():
                    self.update(prepared=False, phase="stopped", message=self.stop_failure or "已停止；继续前请重新回零并准备。")
                self.pending = False
                self.calibrating = False
                self.settle_point = None
                self.deadline = None
                saved = copy.deepcopy(self.state)  # Deliberately excludes authentication token.
                saved["busy"] = False
                if operation == "preparing":
                    self.last_report = {"schema":2, "method":"local_fiducial_v2", "created_at":datetime.now(timezone.utc).isoformat(),
                                        "accepted":bool(saved["prepared"]), "result":saved,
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
                        self.update(prepared=False, phase="stopped", message=self.stop_failure or "已停止；继续前请重新回零并准备。")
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
            self.fiducial = None
            self.reference = None
            self.j = self.m = None
            self.update(prepared=False, calibration_target=None, reference_id=None, reference_url=None,
                        reference_purpose=None, reference_expires_at=None, target_px=None, error_px=None)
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
            self.update(prepared=False, target_px=None, error_px=None, validation=None)
            self._begin("preparing", "正在使用同一局部标记自动标定方向、比例与双向到位差…", self._prepare)
            return self.snapshot()

    def capture(self):
        with self.lock:
            require(self.state["prepared"], "请先完成当前 PCB 高度下的方向与比例检查")
            self._begin("capturing", "正在拍摄停稳后的选点图…", self._capture)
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

    def stop(self):
        with self.lock:
            self.cancel.set()  # This short state lock is never held during a move or poll.
            self.stopping += 1
            self.update(prepared=False, phase="stopped", message="已请求急停；继续前请重新回零并准备。")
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
        if action == "stop":
            return jsonify(service.stop())
        raise CenterError("未知操作", 404)

    return bp
