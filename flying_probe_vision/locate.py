"""PCB localisation for the top-down global camera (pure functions, no camera access).

Pipeline: segment (background difference / HSV colour / grey threshold) -> largest blob -> convex hull ->
minimum-area rectangle. With a calibrated platform the rectangle is fitted in machine millimetres, so lens
distortion and perspective are already corrected when the centre and rotation are read out.

Calibration model: pixel -> normalised coords xn = (p - centre) / (max(w, h) / 2), radial correction
xu = xn * (1 + k1 * |xn|^2), then a homography H maps xu to machine mm.
"""
import math
import time

import cv2
import numpy as np

PROC_W = 1280          # segmentation runs on a copy no wider than this
SQUARE_RATIO = 1.08    # long/short below this: the long axis (and so the angle) is ambiguous by 90 deg


def wrap(a, period):
    """Map angle a into (-period/2, period/2]."""
    h = period / 2.0
    a = (a + h) % period - h
    return h if a == -h else a


# --------------------------------------------------------------------------- geometry

def _persp(M, pts):
    p = np.c_[pts, np.ones(len(pts))] @ M.T
    return p[:, :2] / p[:, 2:3]


class Geometry:
    """Pixel <-> machine-mm mapping for one resolution."""

    def __init__(self, H, k1, w, h):
        self.H = np.asarray(H, float).reshape(3, 3)
        self.Hinv = np.linalg.inv(self.H)
        self.k1 = float(k1)
        self.w, self.h = int(w), int(h)
        self.c = np.array([w / 2.0, h / 2.0])
        self.s = max(w, h) / 2.0

    def px2mm(self, px):
        px = np.asarray(px, float).reshape(-1, 2)
        xn = (px - self.c) / self.s
        xu = xn * (1.0 + self.k1 * (xn ** 2).sum(1, keepdims=True))
        return _persp(self.H, xu)

    def mm2px(self, mm):
        mm = np.asarray(mm, float).reshape(-1, 2)
        xu = _persp(self.Hinv, mm)
        xd = xu.copy()
        for _ in range(15):  # invert the radial model by fixed-point iteration
            xd = xu / (1.0 + self.k1 * (xd ** 2).sum(1, keepdims=True))
        return xd * self.s + self.c

    def mm_per_pixel(self):
        """Local scale at the image centre."""
        p = self.px2mm(np.array([self.c, self.c + [1, 0], self.c + [0, 1]]))
        return float((np.hypot(*(p[1] - p[0])) + np.hypot(*(p[2] - p[0]))) / 2.0)


def fit_calibration(px, mm, w, h, fit_distortion=False):
    """Fit homography (+ optional k1) from >= 4 point pairs. Returns dict with H, k1 and error stats (mm)."""
    px, mm = np.asarray(px, float), np.asarray(mm, float)
    n = len(px)
    if n < 4:
        raise ValueError("至少需要 4 个标定点")
    if fit_distortion and n < 6:
        raise ValueError("拟合畸变至少需要 6 个标定点")
    if not (np.isfinite(px).all() and np.isfinite(mm).all()):
        raise ValueError("标定点含有非数字")
    for arr, name in ((px, "像素"), (mm, "机床"), ):
        d = arr - arr.mean(0)
        sv = np.linalg.svd(d, compute_uv=False)
        if sv[0] <= 0 or sv[-1] / sv[0] < 0.03:
            raise ValueError(f"标定点的{name}坐标几乎在一条直线上,请把点分散到整个工作区")
    dmin = min(np.hypot(*(px[i] - px[j])) for i in range(n) for j in range(i + 1, n))
    if dmin < 3:
        raise ValueError("有两个标定点的像素位置几乎重合")
    c, s = np.array([w / 2.0, h / 2.0]), max(w, h) / 2.0
    xn = (px - c) / s

    def solve(k1):
        xu = xn * (1.0 + k1 * (xn ** 2).sum(1, keepdims=True))
        H, _ = cv2.findHomography(xu, mm, 0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            return math.inf, None, None
        err = np.linalg.norm(_persp(H, xu) - mm, axis=1)
        return float(np.sqrt((err ** 2).mean())), H, err

    if fit_distortion:
        grid = np.linspace(-0.6, 0.6, 49)
        vals = [solve(k)[0] for k in grid]
        i = int(np.argmin(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        g = (math.sqrt(5) - 1) / 2
        a, b = lo, hi
        for _ in range(40):  # golden-section refinement
            c1, c2 = b - g * (b - a), a + g * (b - a)
            if solve(c1)[0] < solve(c2)[0]:
                b = c2
            else:
                a = c1
        k1 = (a + b) / 2.0
    else:
        k1 = 0.0
    rms, H, err = solve(k1)
    if H is None:
        raise ValueError("标定失败:无法由这些点求出变换,检查点的坐标是否有误")
    geom = Geometry(H, k1, w, h)
    mpp = geom.mm_per_pixel()
    if not (math.isfinite(mpp) and mpp > 0):
        raise ValueError("标定失败:得到的比例尺无效,检查像素坐标与机床坐标是否对应")
    return {"H": H.reshape(-1).tolist(), "k1": float(k1), "rms_mm": rms, "max_err_mm": float(err.max()),
            "errors_mm": [float(e) for e in err], "n_points": n, "mm_per_pixel": mpp}


# --------------------------------------------------------------------------- segmentation

def _shrink(img):
    h, w = img.shape[:2]
    sc = min(1.0, PROC_W / float(w))
    if sc < 1.0:
        img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    return img, sc


def _blur(img, k):
    k = int(k) | 1
    return cv2.GaussianBlur(img, (k, k), 0) if k > 1 else img


def segment(small, cfg, bg_small=None):
    """Binary mask (255 = board) of an already shrunk BGR frame."""
    mode = cfg["mode"]
    img = _blur(small, cfg["blur"])
    if mode == "background":
        diff = cv2.absdiff(img, _blur(bg_small, cfg["blur"]))
        d = diff.max(axis=2) if diff.ndim == 3 else diff
        _, mask = cv2.threshold(d, cfg["diff_threshold"], 255, cv2.THRESH_BINARY)
    elif mode == "color":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lo, hi = [int(v) for v in cfg["hsv_lo"]], [int(v) for v in cfg["hsv_hi"]]
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        else:  # hue range wraps through 0 (reds)
            m1 = cv2.inRange(hsv, np.array([lo[0], lo[1], lo[2]], np.uint8), np.array([179, hi[1], hi[2]], np.uint8))
            m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), np.array([hi[0], hi[1], hi[2]], np.uint8))
            mask = cv2.bitwise_or(m1, m2)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        typ = cv2.THRESH_BINARY_INV if cfg["invert"] else cv2.THRESH_BINARY
        if cfg["auto_threshold"]:
            _, mask = cv2.threshold(gray, 0, 255, typ | cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, cfg["threshold"], 255, typ)
    k = max(3, int(round(small.shape[1] * 0.008)) | 1)  # ~0.8 % of the width: removes speckle, closes small gaps
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)


def _fail(msg, size):
    return {"found": False, "message": msg, "t": time.monotonic(), "size": size}


def mask_for(frame, cfg, bg_full):
    """Segmentation mask of a full-res frame (debug view). Raises ValueError when it cannot be computed."""
    small, _ = _shrink(frame)
    bg_small = None
    if cfg["mode"] == "background":
        if bg_full is None or bg_full.shape[:2] != frame.shape[:2]:
            raise ValueError("没有可用的背景(未采集,或分辨率与当前不同)")
        bg_small, _ = _shrink(bg_full)
    return segment(small, cfg, bg_small)


def detect(frame, cfg, bg_full):
    """Find the board in a full-res BGR frame. Returns a detection dict (found=True with hull, or found=False)."""
    fh, fw = frame.shape[:2]
    size = (fw, fh)
    small, sc = _shrink(frame)
    bg_small = None
    if cfg["mode"] == "background":
        if bg_full is None:
            return _fail("未采集背景:先把平台上的板子拿走,再点击「采集空平台背景」", size)
        if bg_full.shape[:2] != frame.shape[:2]:
            return _fail("背景分辨率与当前不同,请重新采集背景", size)
        bg_small, _ = _shrink(bg_full)
    mask = segment(small, cfg, bg_small)
    mh, mw = mask.shape[:2]
    total = float(mh * mw)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        hint = "确认板子已放上、背景已采集" if cfg["mode"] == "background" else "调整阈值/颜色范围"
        return _fail(f"分割结果为空,{hint}", size)
    areas = [cv2.contourArea(c) for c in contours]
    lo, hi = cfg["min_area_pct"] / 100.0 * total, cfg["max_area_pct"] / 100.0 * total
    ok = [(a, c) for a, c in zip(areas, contours) if lo <= a <= hi]
    if not ok:
        big = max(areas) / total * 100.0
        if max(areas) > hi:
            extra = ",可能是曝光/白平衡变了,请锁定手动曝光后重新采集背景" if cfg["mode"] == "background" else ""
            return _fail(f"最大区域占画面 {big:.1f}%,超过面积上限 {cfg['max_area_pct']:.1f}%{extra}", size)
        return _fail(f"没有找到足够大的区域(最大只占 {big:.2f}%,下限 {cfg['min_area_pct']:.1f}%),调低阈值或面积下限", size)
    area, cnt = max(ok, key=lambda t: t[0])
    x, y, bw, bh = cv2.boundingRect(cnt)
    touches = x <= 1 or y <= 1 or x + bw >= mw - 1 or y + bh >= mh - 1
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64)
    hull = (hull + 0.5) / sc - 0.5  # shrunk-pixel index -> full-resolution pixel index
    return {"found": True, "hull": hull, "contour_area_px": float(area) / (sc * sc), "area_pct": area / total * 100.0,
            "warning": "板子碰到图像边缘,可能被截断,结果不可靠" if touches else "",
            "mode": cfg["mode"], "t": time.monotonic(), "size": size}


# --------------------------------------------------------------------------- rectangle fit

def _rect(points):
    """Min-area rectangle -> (centre, long_len, short_len, long_dir_unit, corners 4x2)."""
    rect = cv2.minAreaRect(np.ascontiguousarray(points, dtype=np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    l0, l1 = float(np.hypot(*e0)), float(np.hypot(*e1))
    d = e0 if l0 >= l1 else e1
    d = d / max(float(np.hypot(*d)), 1e-12)
    return np.array(rect[0], float), max(l0, l1), min(l0, l1), d, box


def _r(v, n=3):
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, n) for x in v]
    return round(float(v), n)


def solve(det, geom, board, cfg):
    """Board pose from a detection. Returns (public_result_dict, context_for_targets)."""
    hull = det["hull"]
    c_px, long_px, short_px, d_px, box_px = _rect(hull)
    ang_img = wrap(math.degrees(math.atan2(d_px[1], d_px[0])), 180.0)
    ratio = long_px / max(short_px, 1e-9)
    ambiguity = 90 if ratio < SQUARE_RATIO else 180
    pub = {"found": True, "mode": det["mode"], "message": det.get("warning", ""),
           "center_px": _r(c_px, 2), "size_px": _r([long_px, short_px], 1), "angle_img_deg": _r(ang_img, 2),
           "corners_px": _r(box_px, 1), "fill_ratio": _r(det["contour_area_px"] / max(long_px * short_px, 1e-9), 3),
           "area_pct": _r(det["area_pct"], 2), "angle_ambiguity": ambiguity,
           "center_mm": None, "size_mm": None, "angle_deg": None, "u_axis_deg": None}
    axis = cfg["expect_long_axis"]
    base = 0.0 if axis == "x" else 90.0
    flip = 180.0 if cfg["flip_180"] else 0.0
    ctx = {"calibrated": False}
    if geom is not None:
        hull_mm = geom.px2mm(hull)
        if np.isfinite(hull_mm).all():
            c_mm, long_mm, short_mm, d_mm, box_mm = _rect(hull_mm)
            theta = math.degrees(math.atan2(d_mm[1], d_mm[0]))
            dev = wrap(theta - base, 180.0)
            if ambiguity == 90:
                dev = wrap(dev, 90.0)
            u_deg = base + dev + flip
            ur = math.radians(u_deg)
            u, v = np.array([math.cos(ur), math.sin(ur)]), np.array([-math.sin(ur), math.cos(ur)])
            reach = 0.3 * long_mm
            pts = geom.mm2px(np.vstack([c_mm, c_mm + u * reach, c_mm + v * reach]))
            pub.update(center_px=_r(pts[0], 2), corners_px=_r(geom.mm2px(box_mm), 1),
                       center_mm=_r(c_mm, 3), size_mm=_r([long_mm, short_mm], 2),
                       angle_deg=_r(wrap(u_deg - base, 360.0), 3), u_axis_deg=_r(wrap(u_deg, 360.0), 3),
                       axes_px={"o": _r(pts[0], 1), "u": _r(pts[1], 1), "v": _r(pts[2], 1)})
            ctx.update(calibrated=True, c_mm=c_mm, size_mm=(long_mm, short_mm), u_deg=u_deg)
    if not ctx["calibrated"]:  # image-space only; assumes the image looks like machine X right / Y up
        a = ang_img
        if axis == "y" and math.sin(math.radians(a)) > 0:
            a -= 180.0
        a += flip
        ar = math.radians(a)
        u, v = np.array([math.cos(ar), math.sin(ar)]), np.array([math.sin(ar), -math.cos(ar)])
        reach = 0.3 * long_px
        pub["axes_px"] = {"o": _r(c_px, 1), "u": _r(c_px + u * reach, 1), "v": _r(c_px + v * reach, 1)}
        ctx.update(c_px=c_px, size_px=(long_px, short_px), u_img_deg=a)
    return pub, ctx


def targets(ctx, board, fiducials, geom):
    """Fiducials (board coordinates) -> pixel / machine / print-head coordinates and a G-code line."""
    out = []
    L, W = board.get("width_mm"), board.get("height_mm")
    off = np.array(board.get("head_offset_mm") or [0.0, 0.0], float)
    if ctx["calibrated"]:
        L = L or ctx["size_mm"][0]
        W = W or ctx["size_mm"][1]
        ur = math.radians(ctx["u_deg"])
        R = np.array([[math.cos(ur), -math.sin(ur)], [math.sin(ur), math.cos(ur)]])
    else:
        ar = math.radians(ctx["u_img_deg"])
        R = np.array([[math.cos(ar), math.sin(ar)], [math.sin(ar), -math.cos(ar)]])  # columns: u, v (image, y down)
    for f in fiducials:
        item = {"name": f["name"], "px": None, "mm": None, "head_mm": None, "gcode": None}
        loc = np.array([f["x"], f["y"]], float)
        if board["origin"] == "corner":
            if L is None or W is None:
                out.append(item)
                continue
            loc = loc - np.array([L / 2.0, W / 2.0])
        if ctx["calibrated"]:
            mm = ctx["c_mm"] + R @ loc
            head = mm - off
            item.update(px=_r(geom.mm2px(mm[None])[0], 1), mm=_r(mm, 3), head_mm=_r(head, 3),
                        gcode=f"G0 X{head[0]:.2f} Y{head[1]:.2f}")
        elif board.get("width_mm"):  # rough pixel position from the nominal board length
            scale = ctx["size_px"][0] / board["width_mm"]
            item["px"] = _r(ctx["c_px"] + (R @ loc) * scale, 1)
        out.append(item)
    return out


def pick_color_range(patch_bgr):
    """HSV range around the (median) colour of a small BGR patch. Returns (lo, hi) lists."""
    hsv = cv2.cvtColor(np.ascontiguousarray(patch_bgr), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = [int(x) for x in np.median(hsv, axis=0)]
    if s < 30:  # grey/white: hue is meaningless
        return [0, 0, max(0, v - 50)], [179, min(255, s + 50), min(255, v + 50)]
    lo_h, hi_h = (h - 12) % 180, (h + 12) % 180  # lo > hi means the range wraps through 0
    return [lo_h, max(0, s - 70), max(0, v - 80)], [hi_h, min(255, s + 70), min(255, v + 80)]
