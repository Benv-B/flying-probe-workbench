"""Offline checks of vision.py on synthetic images (no camera needed): python vision_selftest.py"""
import math
import sys

import cv2
import numpy as np

import vision

CFG = {"enabled": True, "mode": "contour", "auto_threshold": False, "threshold": 128, "invert": False,
       "min_area": 300, "max_area": 20000, "min_circularity": 0.6, "hough_param2": 30, "search_radius": 250,
       "lock_px": 2.0, "show_mask": False}
W, H = 1280, 720
CX, CY = W // 2, H // 2
fails = 0


def check(name, ok, extra=""):
    global fails
    fails += (not ok)
    print(("PASS " if ok else "FAIL ") + name, extra)


def scene(px, py, r=40, bright_pad=True, noise=True):
    bg, fg = (30, 200) if bright_pad else (200, 30)
    img = np.full((H, W, 3), bg, np.uint8)
    # supersampled circle so the true centre is known to sub-pixel accuracy
    big = np.full((H * 4, W * 4), bg, np.uint8)
    cv2.circle(big, (int(round(px * 4 + 2)), int(round(py * 4 + 2))), r * 4, fg, -1, cv2.LINE_8)
    g = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if noise:
        img = np.clip(img.astype(np.int16) + np.random.default_rng(1).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return img


for mode in ("contour", "hough"):
    cfg = dict(CFG, mode=mode)
    # pad offset (+23, -11) from the crosshair pixel
    img = scene(CX + 23, CY - 11)
    res, draw = vision.detect(img, cfg, 0.0123)
    ok = res["found"] and abs(res["dx"] - 23) < (0.6 if mode == "contour" else 1.5) and abs(res["dy"] + 11) < (0.6 if mode == "contour" else 1.5)
    check(f"{mode}: offset detection", ok, f"dx={res['dx']} dy={res['dy']} dist={res['dist_px']} mm={res['dist_mm']}")
    out = vision.annotate(img.copy(), {"crosshair": True, "grid": True, "grid_step": 80, "info": True}, cfg, (res, draw), 0.0123,
                          {"fps_cam": 59.9, "fps_view": 30.0})
    check(f"{mode}: annotate keeps shape", out.shape == img.shape)
    cv2.imwrite(f"/tmp/vis_{mode}.png", out)

cfg = dict(CFG)
res, _ = vision.detect(scene(CX + 0.4, CY - 0.3), cfg, None)
check("contour: locked when <2px", res["found"] and res["locked"] and res["dx_mm"] is None, f"dist={res['dist_px']}")
res, _ = vision.detect(scene(CX + 5, CY), cfg, None)
check("contour: not locked at 5px", res["found"] and not res["locked"], f"dist={res['dist_px']}")

# sub-pixel accuracy sweep (contour centroid on a clean pad)
errs = []
for i in range(20):
    ox, oy = np.random.default_rng(i).uniform(-30, 30, 2)
    r, _ = vision.detect(scene(CX + ox, CY + oy), cfg, None)
    errs.append(math.hypot(r["dx"] - ox, r["dy"] - oy))
check("contour: centroid error < 0.5px (sweep)", max(errs) < 0.5, f"max={max(errs):.3f} mean={np.mean(errs):.3f}")

res, _ = vision.detect(scene(CX + 8, CY, bright_pad=False), dict(cfg, invert=True), None)
check("invert: dark pad on bright board", res["found"] and abs(res["dx"] - 8) < 0.6, f"dx={res['dx']}")
res, _ = vision.detect(scene(CX + 8, CY, bright_pad=False), dict(cfg, invert=True, auto_threshold=True), None)
check("otsu: dark pad", res["found"] and abs(res["dx"] - 8) < 0.6, f"dx={res['dx']}")
res, _ = vision.detect(scene(CX, CY), dict(cfg, min_area=10000, max_area=20000), None)
check("area filter rejects pad (area ~5000)", not res["found"])
res, _ = vision.detect(scene(CX + 400, CY), cfg, None)
check("search_radius excludes far pad", not res["found"])
res, _ = vision.detect(np.full((H, W, 3), 40, np.uint8), cfg, None)
check("blank frame -> not found", not res["found"])
mono = cv2.cvtColor(scene(CX + 5, CY), cv2.COLOR_BGR2GRAY)
res, _ = vision.detect(mono, cfg, None)
check("single-channel frame", res["found"] and abs(res["dx"] - 5) < 0.6)
cfg_mask = dict(cfg, show_mask=True)
r, d = vision.detect(scene(CX + 5, CY), cfg_mask, None)
out = vision.annotate(scene(CX + 5, CY), {"crosshair": True, "grid": False, "grid_step": 80, "info": True}, cfg_mask, (r, d), None,
                      {"fps_cam": 1, "fps_view": 1})
check("show_mask draws", out.shape == (H, W, 3))

# small frame (640x480): ROI clipped at borders
small = cv2.resize(scene(CX, CY), (640, 480))
r, _ = vision.detect(small, dict(cfg, search_radius=400), None)
check("640x480 clip ROI", r["found"], f"dx={r['dx']} dy={r['dy']}")
sys.exit(1 if fails else 0)
