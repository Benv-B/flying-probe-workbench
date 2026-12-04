"""Local, fixed-template fiducial tracking and image-based settling.

This module does not command motion, infer real-world scale, or choose a plane.
The operator must select a flat feature on the actual working plane. The same
template is kept for the entire measurement so background features cannot take
over a calibration when objects at different heights move by different amounts.
"""
import math

import cv2
import numpy as np


def _gray(frame):
    a = np.asarray(frame)
    if a.ndim == 3 and a.shape[2] in (3, 4):
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY if a.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if a.ndim != 2 or a.dtype != np.uint8 or min(a.shape) < 32:
        raise ValueError("图像格式或尺寸无效")
    return a


def _point(value):
    try:
        p = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("标记坐标必须是两个有限数字") from None
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError("标记坐标必须是两个有限数字")
    return p


def _crop(a, point, radius):
    p = _point(point)
    h, w = a.shape
    if not (radius + 2 <= p[0] < w - radius - 2 and
            radius + 2 <= p[1] < h - radius - 2):
        raise ValueError("标记区域靠近画面边缘，请把标记移到画面中央")
    side = 2 * radius + 1
    return cv2.getRectSubPix(a, (side, side), tuple(map(float, p)))


def _normal(a):
    b = a.astype(np.float32)
    return (b - float(b.mean())) / max(float(b.std()), 1.0)


def _texture(a):
    # Both gradient directions must contain information: a single straight edge
    # cannot define a unique two-dimensional target position.
    f = a.astype(np.float32) / 255.0
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gram = np.asarray([[np.mean(gx * gx), np.mean(gx * gy)],
                       [np.mean(gx * gy), np.mean(gy * gy)]])
    eigen = np.linalg.eigvalsh(gram)
    return float(a.std()), float(eigen[0])


def _subpixel(scores, ix, iy):
    delta = np.zeros(2, dtype=float)
    for axis in (0, 1):
        v = scores[iy, ix-1:ix+2] if axis == 0 else scores[iy-1:iy+2, ix]
        denominator = float(v[0] - 2 * v[1] + v[2])
        if denominator < -1e-7:
            delta[axis] = float(np.clip(0.5 * (v[0] - v[2]) / denominator, -0.5, 0.5))
    return delta


class LocalFiducial:
    """Track one operator-selected image patch without changing its template.

    ``locate`` returns a NumPy point and JSON-safe numeric diagnostics. Searching
    is bounded about the caller's prediction; an ambiguous, clipped, changed, or
    missing feature raises ValueError instead of silently switching targets.
    """

    def __init__(self, frame, point, radius=32):
        if type(radius) is not int or not 16 <= radius <= 80:
            raise ValueError("标记半径必须为 16–80 像素的整数")
        a = _gray(frame)
        self.shape = a.shape
        self.point = _point(point).copy()
        self.radius = radius
        self.template = _crop(a, self.point, radius).copy()
        contrast, direction = _texture(self.template)
        if contrast < 12 or direction < 0.002:
            raise ValueError("所选标记缺少二维清晰纹理，请选择圆形标记、棋盘内角或独特平面特征")
        self.contrast = contrast

    def locate(self, frame, expected=None, search=24):
        a = _gray(frame)
        if a.shape != self.shape:
            raise ValueError("标定过程中相机图像尺寸改变")
        if isinstance(search, bool) or not isinstance(search, (int, float)) or not math.isfinite(search) or not 3 <= search <= 160:
            raise ValueError("标记搜索半径必须在 3–160 像素之间")
        p = self.point if expected is None else _point(expected)
        r, s = self.radius, int(math.ceil(search))
        h, w = a.shape
        x0 = max(0, int(math.floor(p[0])) - r - s)
        y0 = max(0, int(math.floor(p[1])) - r - s)
        x1 = min(w, int(math.ceil(p[0])) + r + s + 1)
        y1 = min(h, int(math.ceil(p[1])) + r + s + 1)
        region = a[y0:y1, x0:x1]
        side = 2 * r + 1
        if min(region.shape, default=0) < side + 4:
            raise ValueError("标记搜索区域超出画面")
        scores = cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(scores)
        ix, iy = loc
        if not math.isfinite(score) or score < 0.82:
            # Say how far off the match was and whether the spot is blown out: glare is the usual cause.
            cx, cy = int(round(p[0])), int(round(p[1]))
            spot = a[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            glare = float((spot >= 250).mean()) if spot.size else 0.0
            raise ValueError(f"标记匹配不足（相似度 {score:.2f}，需要 0.82）"
                             + (f"：标记该在的位置有 {glare:.0%} 过曝发白，是反光。请降低曝光或挪开灯，或换一个远离亮斑的标记"
                                if glare >= 0.05 else "，请检查反光、遮挡或标记移动"))
        competitors = scores.copy()
        yy, xx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        competitors[(xx - ix) ** 2 + (yy - iy) ** 2 <= 5 ** 2] = -1
        margin = float(score - competitors.max())
        if margin < 0.025:
            raise ValueError("标记附近存在重复或相似纹理，请选更独特的平面标记")
        if not (1 <= ix < scores.shape[1] - 1 and 1 <= iy < scores.shape[0] - 1):
            raise ValueError("标记到达搜索范围边缘，无法确认位置")
        found = np.asarray([x0 + ix + r, y0 + iy + r], dtype=float) + _subpixel(scores, ix, iy)
        if float(np.linalg.norm(found - p, ord=np.inf)) > search:
            raise ValueError("标记超出本次预测搜索范围")
        patch = _crop(a, found, r)
        # A second check on the recentered, normalized patch rejects appearance
        # changes even if the integer NCC maximum happened to remain plausible.
        residual = float(np.sqrt(np.mean((_normal(self.template) - _normal(patch)) ** 2)))
        if residual > 0.48:
            raise ValueError("标记外观变化过大，无法继续使用同一平面特征")
        return found, {"match": float(score), "margin": margin,
                       "template_residual": residual, "radius_px": r}


MOTION_LIMIT = 0.20


def settle_metric(previous, current, point=None, radius=48, motion_limit=MOTION_LIMIT):
    """Score consecutive new frames, using the selected local region only.

    The controller must require several consecutive stable frames over a minimum
    duration. A single True does not establish settling. Lack of trackable
    texture is returned as stable=False, not interpreted as a still camera.

    Movement is the median optical-flow shift of the strong corners in the region.
    On 40 frames of the real camera at rest (calibration_session/settle_rest_20261204)
    it stays under 0.13 px and reads about 0.25 px for a true 0.2 px shift.
    ``difference`` (RMS frame difference over local contrast) and ``spread_px``
    (90th percentile of the corner shifts) are reported for the record only: on that
    camera the frame-to-frame noise on edges alone put both over any useful limit
    while the picture was still.
    """
    a, b = _gray(previous), _gray(current)
    if a.shape != b.shape:
        raise ValueError("停稳检查时图像尺寸改变")
    if type(radius) is not int or not 16 <= radius <= 160:
        raise ValueError("停稳检查半径无效")
    if point is None:
        point = [(a.shape[1] - 1) / 2, (a.shape[0] - 1) / 2]
    aa, bb = _crop(a, point, radius), _crop(b, point, radius)
    contrast, direction = _texture(aa)
    texture = contrast >= 12 and direction >= 0.002
    af = cv2.GaussianBlur(aa.astype(np.float32), (3, 3), 0.65)
    bf = cv2.GaussianBlur(bb.astype(np.float32), (3, 3), 0.65)
    difference = float(np.sqrt(np.mean((af - bf) ** 2)) / max(20.0, float(af.std())))
    mask = np.zeros_like(aa)
    mask[6:-6, 6:-6] = 255
    # Strong corners only: weaker points sit on straight edges, where noise slides them along the edge.
    points = cv2.goodFeaturesToTrack(aa, 80, 0.10, 4, mask=mask, blockSize=5)
    result = {"shift_px": [0.0, 0.0], "motion_px": None, "spread_px": None,
              "difference": difference, "texture": bool(texture),
              "stable": False, "features": 0}
    if not texture or points is None or len(points) < 1:
        return result
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(aa, bb, points, None, winSize=(15, 15), maxLevel=2)
    if moved is None or ok is None:
        return result
    back, bok, _ = cv2.calcOpticalFlowPyrLK(bb, aa, moved, None, winSize=(15, 15), maxLevel=2)
    if back is None or bok is None:
        return result
    good = (ok.ravel() == 1) & (bok.ravel() == 1) & (np.linalg.norm(back-points, axis=2).ravel() <= 0.4)
    if good.sum() < 1 or good.mean() < 0.70:
        return result
    delta = (moved - points).reshape(-1, 2)[good]
    shift = np.median(delta, axis=0)
    motion = float(np.linalg.norm(shift))
    result.update(shift_px=[float(v) for v in shift], motion_px=motion,
                  spread_px=float(np.percentile(np.linalg.norm(delta, axis=1), 90)),
                  features=int(good.sum()), stable=bool(motion <= motion_limit))
    return result
