"""Offline accuracy test of locate.py on synthetic top-down scenes (no camera needed): python locate_selftest.py

A known camera model (perspective + barrel distortion) renders a green PCB at a known pose in machine mm.
We calibrate from noisy point clicks, locate the board, and compare with the ground truth.
"""
import math
import sys

import cv2
import numpy as np

import locate

W, H = 1920, 1080
TRUE = locate.Geometry([[150.0, 6.0, 150.0], [-5.0, -146.0, 100.0], [0.012, 0.009, 1.0]], k1=-0.12, w=W, h=H)
rng = np.random.default_rng(7)
fails = 0


def check(name, ok, extra=""):
    global fails
    fails += (not ok)
    print(("PASS " if ok else "FAIL ") + name, extra)


def board_poly(cx, cy, L, Wd, ang_deg, n=60):
    """Board outline in mm, long side along direction ang_deg, sampled densely (edges curve under distortion)."""
    a = math.radians(ang_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    pts = []
    for p, q in (((-L / 2, -Wd / 2), (L / 2, -Wd / 2)), ((L / 2, -Wd / 2), (L / 2, Wd / 2)),
                 ((L / 2, Wd / 2), (-L / 2, Wd / 2)), ((-L / 2, Wd / 2), (-L / 2, -Wd / 2))):
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((1 - t) * np.array(p) + t * np.array(q))
    return (R @ np.array(pts).T).T + [cx, cy]


def render(poly_mm, with_board=True, tone=(70, 140, 50), exposure_shift=0):
    yy, xx = np.mgrid[0:H, 0:W]
    bg = (150 + 25 * np.sin(xx / 170.0) * np.cos(yy / 230.0)).astype(np.float32)
    img = np.dstack([bg * 0.9, bg, bg * 1.05]) + exposure_shift
    img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    if with_board:
        px = TRUE.mm2px(poly_mm)
        sm = np.full((H * 2, W * 2, 3), 0, np.uint8)
        cv2.fillPoly(sm, [np.round(px * 2).astype(np.int32)], tone, cv2.LINE_8)
        mask = cv2.resize((sm.sum(2) > 0).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        col = np.empty_like(img, np.float32)
        col[:] = tone
        col += rng.normal(0, 3.0, img.shape)
        img = (img * (1 - mask[..., None]) + col * mask[..., None]).clip(0, 255).astype(np.uint8)
    return img


CFG = {"mode": "background", "live": False, "blur": 5, "diff_threshold": 30, "threshold": 128, "auto_threshold": True,
       "invert": False, "hsv_lo": [35, 60, 40], "hsv_hi": [90, 255, 255], "min_area_pct": 2.0, "max_area_pct": 85.0,
       "expect_long_axis": "x", "flip_180": False}
BOARD = {"width_mm": None, "height_mm": None, "origin": "center", "head_offset_mm": [0.0, 0.0]}

# ------------------------------------------------------------------ calibration
mm_pts = np.array([[20, 20], [280, 20], [280, 160], [20, 160], [150, 90], [60, 120], [240, 50], [150, 30]], float)
px_true = TRUE.mm2px(mm_pts)
px_click = px_true + rng.normal(0, 0.6, px_true.shape)  # +-0.6 px click noise
FLAT = locate.Geometry(TRUE.H, 0.0, W, H)  # same camera without lens distortion
flat_click = FLAT.mm2px(mm_pts) + rng.normal(0, 0.6, px_true.shape)
cal0 = locate.fit_calibration(flat_click, mm_pts, W, H, False)
check("calibration, distortion-free lens, homography only", cal0["rms_mm"] < 0.6,
      f"rms={cal0['rms_mm']:.3f}mm max={cal0['max_err_mm']:.3f}mm")
cal_plain = locate.fit_calibration(px_click, mm_pts, W, H, False)
cal = locate.fit_calibration(px_click, mm_pts, W, H, True)
check("calibration, barrel lens, fit_distortion recovers k1", cal["rms_mm"] < 0.6 and abs(cal["k1"] + 0.12) < 0.05,
      f"rms={cal['rms_mm']:.3f}mm max={cal['max_err_mm']:.3f}mm k1={cal['k1']:+.3f} mm/px={cal['mm_per_pixel']:.4f}")
check("barrel lens: homography-only is much worse (so wide-angle needs fit_distortion)", cal_plain["rms_mm"] > 5 * cal["rms_mm"],
      f"without={cal_plain['rms_mm']:.2f}mm with={cal['rms_mm']:.3f}mm")
G = locate.Geometry(cal["H"], cal["k1"], W, H)
probe = np.array([[100, 70], [200, 130], [40, 140]], float)
err = np.linalg.norm(G.px2mm(TRUE.mm2px(probe)) - probe, axis=1)
check("held-out points map back < 0.5 mm", err.max() < 0.5, f"max={err.max():.3f}mm")
check("mm2px inverts px2mm", np.abs(G.mm2px(G.px2mm(np.array([[300, 200], [1700, 900]], float))) - [[300, 200], [1700, 900]]).max() < 0.01)

for bad, msg in (((px_click[:3], mm_pts[:3], False), "4 points"), ((px_click[:5], mm_pts[:5], True), "6 points")):
    try:
        locate.fit_calibration(bad[0], bad[1], W, H, bad[2]); check(f"rejects too few points ({msg})", False)
    except ValueError:
        check(f"rejects too few points ({msg})", True)
try:
    locate.fit_calibration(px_click[:4], np.c_[mm_pts[:4, 0], np.zeros(4)], W, H)
    check("rejects collinear mm points", False)
except ValueError:
    check("rejects collinear mm points", True)

# ------------------------------------------------------------------ localisation
bg = render(None, with_board=False)
cases = [("long-x +0", 150, 90, 100, 70, 0.0), ("rot +7", 120, 70, 100, 70, 7.0), ("rot -12", 180, 110, 100, 70, -12.0),
         ("rot +35", 150, 90, 100, 70, 35.0), ("long-y near 90", 150, 90, 100, 70, 88.0)]
worst_c, worst_a = 0.0, 0.0
for name, cx, cy, L, Wd, ang in cases:
    frame = render(board_poly(cx, cy, L, Wd, ang))
    cfg = dict(CFG, expect_long_axis="y" if abs(ang) > 60 else "x")
    det = locate.detect(frame, cfg, bg)
    if not det["found"]:
        check(f"locate {name}", False, det["message"]); continue
    pub, ctx = locate.solve(det, G, BOARD, cfg)
    exp_ang = ang - 90.0 if cfg["expect_long_axis"] == "y" else ang
    exp_ang = locate.wrap(exp_ang, 180.0)
    dc = math.hypot(pub["center_mm"][0] - cx, pub["center_mm"][1] - cy)
    da = abs(locate.wrap(pub["angle_deg"] - exp_ang, 180.0))
    dl = abs(pub["size_mm"][0] - L) + abs(pub["size_mm"][1] - Wd)
    worst_c, worst_a = max(worst_c, dc), max(worst_a, da)
    check(f"locate {name}", dc < 0.8 and da < 1.0 and dl < 2.0,
          f"centre err={dc:.2f}mm angle err={da:.2f}deg size err={dl:.2f}mm fill={pub['fill_ratio']}")
check("overall within +-2 mm and +-2 deg", worst_c < 2.0 and worst_a < 2.0, f"worst centre={worst_c:.2f}mm angle={worst_a:.2f}deg")

# modes: colour and threshold on the same scene
frame = render(board_poly(150, 90, 100, 70, 7.0))
det = locate.detect(frame, dict(CFG, mode="color"), None)
pub, _ = locate.solve(det, G, BOARD, CFG) if det["found"] else ({"center_mm": [9e9, 9e9]}, None)
check("colour segmentation", det["found"] and math.hypot(pub["center_mm"][0] - 150, pub["center_mm"][1] - 90) < 0.8, f"centre_mm={pub['center_mm']}")
dark = render(board_poly(150, 90, 100, 70, 7.0), tone=(35, 40, 35))  # black solder mask on a light platform
det = locate.detect(dark, dict(CFG, mode="threshold", invert=True, auto_threshold=True), None)
pub, _ = locate.solve(det, G, BOARD, CFG) if det["found"] else ({"center_mm": [9e9, 9e9]}, None)
check("grey Otsu segmentation (dark board, good contrast)", det["found"] and math.hypot(pub["center_mm"][0] - 150, pub["center_mm"][1] - 90) < 1.0, f"centre_mm={pub['center_mm']}")
det = locate.detect(frame, dict(CFG, mode="threshold", invert=True, auto_threshold=True), None)  # mid-green board: low contrast
pub, _ = locate.solve(det, G, BOARD, CFG) if det["found"] else ({"center_mm": [9e9, 9e9]}, None)
print("    info: Otsu on a low-contrast board over uneven light ->", "centre_mm", pub["center_mm"], "(true 150, 90): use background mode instead")
lo, hi = locate.pick_color_range(frame[500:520, 900:920])
check("pick_color range contains board colour", lo[0] <= 64 <= hi[0] or lo[0] > hi[0], f"lo={lo} hi={hi}")

# failure messages
print("   ", locate.detect(bg, CFG, bg)["message"])
check("empty platform -> not found", not locate.detect(bg, CFG, bg)["found"])
check("no background -> clear message", "背景" in locate.detect(frame, CFG, None)["message"])
check("wrong-size background", "分辨率" in locate.detect(frame, CFG, cv2.resize(bg, (640, 360)))["message"])
bright = render(board_poly(150, 90, 100, 70, 0), with_board=False, exposure_shift=45)
d = locate.detect(bright, CFG, bg)
check("exposure shift flagged", (not d["found"]) and "曝光" in d["message"], d["message"])

# flip_180 and uncalibrated fallback
cfgf = dict(CFG, flip_180=True)
pub_f, ctx_f = locate.solve(locate.detect(frame, CFG, bg), G, BOARD, cfgf)
pub_n, ctx_n = locate.solve(locate.detect(frame, CFG, bg), G, BOARD, CFG)
check("flip_180 rotates by 180", abs(locate.wrap(pub_f["u_axis_deg"] - pub_n["u_axis_deg"], 360.0)) > 179.9)
pub_u, ctx_u = locate.solve(locate.detect(frame, CFG, bg), None, BOARD, CFG)
check("uncalibrated: pixel result only", pub_u["found"] and pub_u["center_mm"] is None and pub_u["angle_img_deg"] is not None)

# fiducials: two marks 40 mm either side of the centre along the long axis, board centred at (150, 90) rot 7 deg
fid = [{"name": "F1", "x": -40.0, "y": 25.0}, {"name": "F2", "x": 40.0, "y": -25.0}]
det = locate.detect(frame, CFG, bg)
pub, ctx = locate.solve(det, G, BOARD, CFG)
tg = locate.targets(ctx, dict(BOARD, head_offset_mm=[10.0, -5.0]), fid, G)
a = math.radians(7.0)
R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
worst = 0
for t, f in zip(tg, fid):
    truth = np.array([150, 90]) + R @ [f["x"], f["y"]]
    worst = max(worst, math.hypot(t["mm"][0] - truth[0], t["mm"][1] - truth[1]))
check("fiducial machine coords within 1 mm", worst < 1.0, f"worst={worst:.2f}mm")
check("head offset subtracted + gcode", abs(tg[0]["head_mm"][0] - (tg[0]["mm"][0] - 10.0)) < 1e-6 and tg[0]["gcode"].startswith("G0 X"), tg[0]["gcode"])
print("    px of F1:", tg[0]["px"], " truth px:", np.round(TRUE.mm2px(np.array([150, 90]) + R @ [-40, 25])[0], 1))
tgc = locate.targets(ctx, dict(BOARD, origin="corner", width_mm=100.0, height_mm=70.0), [{"name": "C", "x": 0.0, "y": 0.0}], G)
truth = np.array([150, 90]) + R @ [-50, -35]
check("corner origin (nominal size)", math.hypot(tgc[0]["mm"][0] - truth[0], tgc[0]["mm"][1] - truth[1]) < 1.0, str(tgc[0]["mm"]))

# edge-touching board gets a warning
edge = render(board_poly(30, 90, 100, 70, 0))
d = locate.detect(edge, CFG, bg)
check("edge-touching board warned", d["found"] and "边缘" in d["warning"], d.get("warning") or d.get("message"))
sys.exit(1 if fails else 0)
