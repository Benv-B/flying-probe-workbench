"""Smoke test against a running server (run on the Pi): python selftest.py [base_url]"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000"


def call(path, data=None):
    req = urllib.request.Request(BASE + path, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def rates(label):
    c = call("/api/state")[1]["camera"]
    print(f"  [{label}] fps_cam={c['fps_cam']} fps_view={c['fps_view']} {c['width']}x{c['height']}@{c['fps_target']} err={c['error']}")


def mjpeg(seconds):
    """Read the stream for N seconds, return (frames, bytes)."""
    t0, buf, frames = time.time(), 0, 0
    with urllib.request.urlopen(BASE + "/stream.mjpg", timeout=10) as r:
        pending = b""
        while time.time() - t0 < seconds:
            chunk = r.read(65536)
            if not chunk:
                break
            buf += len(chunk)
            pending += chunk
            frames += pending.count(b"\xff\xd8\xff")
            pending = pending[-4:]
    return frames, buf


def cpu():
    out = subprocess.run("top -b -n1 | head -12 | tail -6", shell=True, capture_output=True, text=True).stdout
    print(out)


print("controls (auto):", call("/api/controls")[1]["exposure"])
print("set manual 4000us, gain 10:", call("/api/controls", {"exposure_us": 4000, "gain": 10})[1])
time.sleep(2)
rates("manual 4ms")
f, b = mjpeg(5)
print(f"  stream 5s: {f} frames ({f/5:.1f}/s), {b/5/1024:.0f} KiB/s")
rates("after stream")
cpu()

print("snapshot:", call("/api/snapshot", {}))
print("clamp test:", {k: v for k, v in call("/api/settings", {"vision": {"threshold": 999, "min_area": 50000, "max_area": 100}})[1]["vision"].items()
                       if k in ("threshold", "min_area", "max_area")})
print("bad key:", call("/api/settings", {"vision": {"bogus": 1}}))
print("bad calib:", call("/api/calibration", {"pixel_distance": -1, "real_distance_mm": 2.54}))
print("no-body POST:", call("/api/settings"))

call("/api/settings", {"vision": {"enabled": True, "min_area": 300, "max_area": 20000, "threshold": 128}})
f, b = mjpeg(5)
print(f"  stream w/ vision 5s: {f} frames ({f/5:.1f}/s), {b/5/1024:.0f} KiB/s")
s = call("/api/state")[1]
print("  vision result:", s["vision"]["result"])
rates("vision on")
cpu()

print("mode switch 640x480@120:", call("/api/camera/mode", {"width": 640, "height": 480, "fps": 120})[1]["camera"]["width"])
time.sleep(2)
rates("640x480")
print("bad mode:", call("/api/camera/mode", {"width": 1, "height": 1, "fps": 1}))
rates("after failed switch")
print("mode back:", call("/api/camera/mode", {"width": 1280, "height": 720, "fps": 60})[1]["camera"]["width"])
call("/api/settings", {"vision": {"enabled": False}})
call("/api/controls", {"auto_exposure": True})
print("restored auto exposure:", call("/api/controls")[1]["exposure"]["auto"])
