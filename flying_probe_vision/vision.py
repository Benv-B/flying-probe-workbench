"""Pad / fiducial detection and all frame annotations (drawn into the MJPEG stream)."""
import math

import cv2
import numpy as np

GREEN = (0, 255, 0)
LIME = (0, 255, 128)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
GRID_COLOR = (200, 200, 0)  # BGR cyan-ish, readable on dark and bright boards
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def empty_result():
    return {"found": False, "cx": None, "cy": None, "dx": None, "dy": None, "dist_px": None,
            "dx_mm": None, "dy_mm": None, "dist_mm": None, "area": None, "circularity": None, "locked": False}


def frame_center(w, h):
    """Crosshair pixel. Offsets are measured against this pixel in pixel-index coordinates."""
    return w // 2, h // 2


def _roi(w, h, cx, cy, r):
    return max(0, cx - r), max(0, cy - r), min(w, cx + r + 1), min(h, cy + r + 1)


def _find_contour(gray, cfg, cen):
    if cfg["auto_threshold"]:
        flag = (cv2.THRESH_BINARY_INV if cfg["invert"] else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
        _, mask = cv2.threshold(gray, 0, 255, flag)
    else:
        typ = cv2.THRESH_BINARY_INV if cfg["invert"] else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, cfg["threshold"], 255, typ)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K3)  # drop single-pixel speckle
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gh, gw = gray.shape[:2]
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg["min_area"] or area > cfg["max_area"]:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 0 or y <= 0 or x + bw >= gw or y + bh >= gh:
            continue  # touches the search window edge: background or a cut-off blob
        per = cv2.arcLength(c, True)
        circ = 4.0 * math.pi * area / (per * per) if per > 0 else 0.0
        if circ < cfg["min_circularity"]:
            continue
        m = cv2.moments(c)
        if m["m00"] <= 0:
            continue
        px, py = m["m10"] / m["m00"], m["m01"] / m["m00"]
        d = math.hypot(px - cen[0], py - cen[1])
        if d > cfg["search_radius"]:
            continue
        if best is None or d < best["d"]:
            best = {"d": d, "x": px, "y": py, "area": area, "circ": circ, "contour": c}
    return best, mask


def _find_hough(gray, cfg, cen):
    rmin = max(2, int(math.sqrt(cfg["min_area"] / math.pi)))
    rmax = min(int(math.sqrt(cfg["max_area"] / math.pi)) + 1, cfg["search_radius"])
    rmax = max(rmax, rmin + 1)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=max(10, int(rmin * 1.5)),
                               param1=100, param2=cfg["hough_param2"], minRadius=rmin, maxRadius=rmax)
    edges = cv2.Canny(gray, 50, 100)
    best = None
    if circles is not None:
        for x, y, r in circles[0]:
            d = math.hypot(x - cen[0], y - cen[1])
            if d > cfg["search_radius"]:
                continue
            if best is None or d < best["d"]:
                best = {"d": d, "x": float(x), "y": float(y), "area": math.pi * r * r, "circ": None, "r": float(r)}
    return best, edges


def detect(frame, cfg, mm_per_px):
    """Find the pad closest to the crosshair. Returns (result dict, draw info for annotate())."""
    h, w = frame.shape[:2]
    ccx, ccy = frame_center(w, h)
    x0, y0, x1, y1 = _roi(w, h, ccx, ccy, cfg["search_radius"])
    roi = frame[y0:y1, x0:x1]
    gray = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    cen = (ccx - x0, ccy - y0)
    best, mask = (_find_contour if cfg["mode"] == "contour" else _find_hough)(gray, cfg, cen)

    res = empty_result()
    draw = {"roi": (x0, y0, x1, y1), "mask": mask if cfg["show_mask"] else None, "best": best}
    if best:
        cx, cy = best["x"] + x0, best["y"] + y0
        dx, dy = cx - ccx, cy - ccy
        dist = math.hypot(dx, dy)
        res.update(found=True, cx=round(cx, 3), cy=round(cy, 3), dx=round(dx, 3), dy=round(dy, 3),
                   dist_px=round(dist, 3), area=round(best["area"], 1),
                   circularity=None if best["circ"] is None else round(best["circ"], 3),
                   locked=bool(dist < cfg["lock_px"]))
        if mm_per_px:
            res.update(dx_mm=round(dx * mm_per_px, 4), dy_mm=round(dy * mm_per_px, 4), dist_mm=round(dist * mm_per_px, 4))
    return res, draw


# --------------------------------------------------------------------------- drawing

def _text(img, txt, org, scale, color, thick=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_grid(img, step, s):
    h, w = img.shape[:2]
    cx, cy = frame_center(w, h)
    for x in range(cx % step, w, step):  # lines are anchored on the crosshair so the grid is symmetric
        cv2.line(img, (x, 0), (x, h - 1), GRID_COLOR, 1, cv2.LINE_AA)
    for y in range(cy % step, h, step):
        cv2.line(img, (0, y), (w - 1, y), GRID_COLOR, 1, cv2.LINE_AA)


def _draw_crosshair(img, locked, s):
    h, w = img.shape[:2]
    cx, cy = frame_center(w, h)
    col = LIME if locked else GREEN
    t = max(1, int(round((3 if locked else 2) * s)))
    arm, gap = int(70 * s), int(5 * s)
    cv2.line(img, (cx - arm, cy), (cx - gap, cy), col, t, cv2.LINE_AA)
    cv2.line(img, (cx + gap, cy), (cx + arm, cy), col, t, cv2.LINE_AA)
    cv2.line(img, (cx, cy - arm), (cx, cy - gap), col, t, cv2.LINE_AA)
    cv2.line(img, (cx, cy + gap), (cx, cy + arm), col, t, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(12 * s), col, max(1, t - 1), cv2.LINE_AA)  # bullseye
    cv2.circle(img, (cx, cy), max(1, int(2 * s)), col, -1, cv2.LINE_AA)
    if locked:
        cv2.circle(img, (cx, cy), int(34 * s), col, max(2, int(3 * s)), cv2.LINE_AA)
        _text(img, "LOCKED", (cx + int(42 * s), cy - int(40 * s)), 0.9 * s, LIME, max(2, int(2 * s)))


def _draw_vision(img, res, draw, cfg, mm_per_px, s):
    h, w = img.shape[:2]
    ccx, ccy = frame_center(w, h)
    x0, y0, x1, y1 = draw["roi"]
    if draw["mask"] is not None:  # binary preview blended over the search window
        m = cv2.cvtColor(draw["mask"], cv2.COLOR_GRAY2BGR)
        img[y0:y1, x0:x1] = cv2.addWeighted(img[y0:y1, x0:x1], 0.4, m, 0.6, 0)
    cv2.circle(img, (ccx, ccy), cfg["search_radius"], (120, 120, 120), 1, cv2.LINE_AA)  # search radius

    fs, th, line_h = 0.6 * s, max(1, int(round(s))), int(26 * s)
    y = int(28 * s)
    if res["found"]:
        best = draw["best"]
        if "contour" in best:
            cv2.drawContours(img, [best["contour"]], -1, ORANGE, max(1, int(round(2 * s))), cv2.LINE_AA, offset=(x0, y0))
        else:
            cv2.circle(img, (int(round(best["x"] + x0)), int(round(best["y"] + y0))), int(round(best["r"])), ORANGE,
                       max(1, int(round(2 * s))), cv2.LINE_AA)
        px, py = res["cx"], res["cy"]
        p = (int(round(px)), int(round(py)))
        r = int(7 * s)
        cv2.line(img, (p[0] - r, p[1]), (p[0] + r, p[1]), RED, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.line(img, (p[0], p[1] - r), (p[0], p[1] + r), RED, max(1, int(2 * s)), cv2.LINE_AA)
        length = math.hypot(ccx - p[0], ccy - p[1])
        if length >= 2:  # arrow: pad center -> crosshair, i.e. the direction to move the PCB
            tip = min(0.5, 14.0 * s / length)
            cv2.arrowedLine(img, p, (ccx, ccy), YELLOW, max(2, int(2 * s)), cv2.LINE_AA, 0, tip)
        col = LIME if res["locked"] else YELLOW
        _text(img, f"dX {res['dx']:+7.2f} px  dY {res['dy']:+7.2f} px  |d| {res['dist_px']:.2f} px", (10, y), fs, col, th)
        y += line_h
        if res["dist_mm"] is not None:
            _text(img, f"dX {res['dx_mm']:+8.4f} mm  dY {res['dy_mm']:+8.4f} mm  |d| {res['dist_mm']:.4f} mm", (10, y), fs, col, th)
        else:
            _text(img, "mm: not calibrated for this resolution", (10, y), fs, (160, 160, 160), th)
        y += line_h
        if res["locked"]:
            _text(img, "LOCKED", (10, y + int(8 * s)), 0.9 * s, LIME, max(2, int(2 * s)))
    else:
        _text(img, "VISION: no pad found", (10, y), fs, RED, th)


def annotate(frame, s_overlay, s_vision, vis, mm_per_px, info):
    """Draw all overlays on `frame` (a private copy). vis = (result, draw) or None."""
    h, w = frame.shape[:2]
    s = max(0.75, h / 720.0)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    locked = bool(vis and vis[0]["locked"])
    if s_overlay["grid"]:
        _draw_grid(frame, s_overlay["grid_step"], s)
    if vis:
        _draw_vision(frame, vis[0], vis[1], s_vision, mm_per_px, s)
    if s_overlay["crosshair"]:
        _draw_crosshair(frame, locked, s)
    if s_overlay["info"]:
        _text(frame, f"{w}x{h}  cam {info['fps_cam']:.1f} fps  view {info['fps_view']:.1f} fps",
              (10, h - int(12 * s)), 0.6 * s, WHITE, max(1, int(round(s))))
    return frame
