"""Smoke test of the global-camera API against a running server (run on the Pi): python global_selftest.py [base_url]

Uses whatever the camera currently sees, so it checks plumbing and error handling, not accuracy
(accuracy is covered by locate_selftest.py).
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000"
fails = 0


def call(path, data=None, raw=False):
    req = urllib.request.Request(BASE + path, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def check(name, ok, extra=""):
    global fails
    fails += (not ok)
    print(("PASS " if ok else "FAIL ") + name, extra)


code, s = call("/api/global/state")
check("state", code == 200 and s["present"], f"{s['camera']['name']} {s['camera']['width']}x{s['camera']['height']}@{s['camera']['fps_target']} cam={s['camera']['fps_cam']}fps")
W, H = s["camera"]["width"], s["camera"]["height"]
try:
    check("page /global", urllib.request.urlopen(BASE + "/global").status == 200)
except urllib.error.HTTPError as e:
    check("page /global", False, f"HTTP {e.code} (is static/global.html deployed?)")
print("  modes:", [(m["width"], m["height"], m["fps"]) for m in s["camera"]["modes"]][:6], "...")

code, c = call("/api/global/controls")
print("  controls:", json.dumps(c))
check("controls (exposure/gain/focus supported)", code == 200 and all(c[k]["supported"] for k in ("exposure", "gain", "focus")))
code, c2 = call("/api/global/controls", {"auto_focus": False, "focus": 300, "exposure_us": 8000, "gain": 20})
check("set manual focus/exposure/gain", code == 200 and c2["focus"]["auto"] is False and c2["exposure"]["auto"] is False
      and c2["gain"]["value"] == 20, json.dumps(c2))
time.sleep(1.5)

code, r = call("/api/global/locate", {})
print("  locate with no background:", r["result"])
check("locate without background -> message", code == 200 and not r["result"]["found"] and "背景" in r["result"]["message"])

code, r = call("/api/global/background", {})
check("capture background", code == 200 and r["background"]["has"] and r["background"]["applies"], str(r["background"]))
code, r = call("/api/global/locate", {})
print("  locate on unchanged scene:", r["result"].get("message"), "found=", r["result"]["found"])
check("empty scene vs own background -> not found", code == 200 and not r["result"]["found"])
code, m = call("/api/global/mask.png", raw=True)
check("mask.png is a PNG", code == 200 and m[:4] == b"\x89PNG", f"{len(m)} bytes")

code, r = call("/api/global/settings", {"locate": {"mode": "threshold", "auto_threshold": True, "invert": False, "blur": 6, "min_area_pct": 50, "max_area_pct": 10}})
lc = r["locate"]
check("settings clamp (blur odd, min<=max)", lc["blur"] == 7 and lc["min_area_pct"] <= lc["max_area_pct"], f"blur={lc['blur']} min={lc['min_area_pct']} max={lc['max_area_pct']}")
code, r = call("/api/global/locate", {})
print("  threshold mode:", {k: r["result"].get(k) for k in ("found", "message", "center_px", "size_px", "angle_img_deg", "area_pct", "fill_ratio")})
check("locate threshold returns a verdict", code == 200 and "found" in r["result"])
call("/api/global/settings", {"locate": {"mode": "background", "min_area_pct": 2.0, "max_area_pct": 85.0, "blur": 5}})

code, r = call("/api/global/settings", {"board": {"width_mm": 100, "height_mm": 0, "origin": "corner", "head_offset_mm": [12.5, -3]}})
check("board settings", code == 200 and r["board"]["width_mm"] == 100 and r["board"]["height_mm"] is None and r["board"]["head_offset_mm"] == [12.5, -3.0], str(r["board"]))
code, r = call("/api/global/fiducials", {"fiducials": [{"name": "F1", "x": -40, "y": 30}, {"name": "", "x": 10, "y": 5.5}]})
check("fiducials saved + named", code == 200 and [f["name"] for f in r["fiducials"]] == ["F1", "F2"], str(r["fiducials"]))

# calibration with 4 well-spread synthetic correspondences, then clear
pts = [{"px": [W * a, H * b], "mm": [300 * a, 200 * (1 - b)]} for a, b in ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))]
code, r = call("/api/global/calibration", {"points": pts, "fit_distortion": False})
cal = r["calibration"]
check("calibration (4 points)", code == 200 and cal["has"] and cal["applies"] and cal["rms_mm"] < 1e-6 and cal["n_points"] == 4, str({k: cal[k] for k in ("rms_mm", "mm_per_pixel", "n_points")}))
code, r = call("/api/global/calibration", {"points": pts[:3], "fit_distortion": False})
check("calibration rejects 3 points", code == 400, r.get("error", ""))
code, r = call("/api/global/calibration", {"points": [dict(p, px=[10, 10]) for p in pts], "fit_distortion": False})
check("calibration rejects identical pixels", code == 400, r.get("error", ""))
code, r = call("/api/global/calibration", {"points": pts, "fit_distortion": True})
check("calibration rejects distortion fit with 4 points", code == 400, r.get("error", ""))
code, r = call("/api/global/calibration/clear", {})
check("calibration clear", code == 200 and not r["calibration"]["has"])

code, r = call("/api/global/pick_color", {"x": W / 2, "y": H / 2})
check("pick_color sets hsv range", code == 200 and r["locate"]["hsv_lo"] != [35, 60, 40], f"{r['locate']['hsv_lo']} .. {r['locate']['hsv_hi']}")
code, r = call("/api/global/pick_color", {"x": W + 50, "y": 1})
check("pick_color rejects outside image", code == 400, r.get("error", ""))
code, r = call("/api/global/settings", {"locate": {"nope": 1}})
check("unknown setting rejected", code == 400, r.get("error", ""))
code, r = call("/api/global/settings", {"result": {"found": True}})
check("result is read-only", code == 400, r.get("error", ""))
code, r = call("/api/global/snapshot", {})
check("snapshot", code == 200 and r["ok"] and r["filename"].startswith("global_"), r.get("path", ""))

code, r = call("/api/global/camera/mode", {"width": 1280, "height": 720, "fps": 30})
check("mode switch 1280x720@30", code == 200 and r["camera"]["width"] == 1280, f"{r['camera']['width']}x{r['camera']['height']}")
code, r = call("/api/global/camera/mode", {"width": 1, "height": 1, "fps": 1})
check("bad mode rejected", code == 400, r.get("error", ""))
code, r = call("/api/global/camera/mode", {"width": 1920, "height": 1080, "fps": 30})
check("mode back to 1920x1080@30", code == 200 and r["camera"]["width"] == 1920)
time.sleep(1)
call("/api/global/controls", {"auto_exposure": True, "auto_focus": True})
call("/api/global/background/clear", {})
code, st = call("/api/state")
check("head-camera API still answers", code == 200 and "camera" in st, f"head={st['camera']['name']} err={st['camera']['error']}")
sys.exit(1 if fails else 0)
