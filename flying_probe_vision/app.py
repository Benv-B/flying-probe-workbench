#!/usr/bin/env python3
"""Flying-probe vision debug console: MJPEG stream + overlays + camera controls + pad-lock vision.

Run:  python app.py            (listens on 0.0.0.0:5000)
      python app.py --list     (only detect cameras and print them)
"""
import argparse
import json
import os
import socket
import sys
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

import cameras
import calibration_wizard
import globalcam
import head_centering
import head_xy_status
import vision
import workbench
from settings import BASE_DIR, SNAP_DIR, Calibration, Settings

STATIC_DIR = os.path.join(BASE_DIR, "static")
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
app.json.sort_keys = False

settings = Settings()
calib = Calibration()
cam = None
pipe = None
controls_lock = threading.Lock()
app.register_blueprint(head_xy_status.make_blueprint(lambda: cam))
head_center = head_centering.HeadCentering(lambda: cam)
app.register_blueprint(head_centering.make_blueprint(lambda: cam, controller=head_center))
app.register_blueprint(workbench.make_blueprint(head_center))


class ViewPipeline(threading.Thread):
    """Takes the newest camera frame, runs vision, draws overlays, JPEG-encodes it for all MJPEG clients."""

    def __init__(self, camera):
        super().__init__(daemon=True, name="view")
        self.cam = camera
        self.jpegs = cameras.FrameHub()
        self.meter = cameras.RateMeter()
        self.result = vision.empty_result()
        self.preview_jpegs = cameras.FrameHub()
        self._clients = 0
        self._preview_clients = 0
        self._clock = threading.Lock()

    def client(self, delta, preview=False):
        with self._clock:
            if preview:
                self._preview_clients += delta
            else:
                self._clients += delta

    def reset_result(self):
        self.result = vision.empty_result()

    def run(self):
        last_seq, last_out, last_preview, last_size = 0, 0.0, 0.0, None
        while True:
            seq, frame = self.cam.hub.wait(last_seq, 0.5)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            full, small = self._clients > 0, self._preview_clients > 0
            if not (full or small):  # nobody watching: don't burn CPU
                self.meter.reset()
                continue
            st = settings.snapshot()
            now = time.monotonic()
            want_full = full and now - last_out >= 0.9 / st["stream"]["max_fps"]
            want_small = small and now - last_preview >= 0.9 / globalcam.PREVIEW_FPS
            if not (want_full or want_small):
                continue
            if want_full:
                last_out = now
            if want_small:
                last_preview = now
            h, w = frame.shape[:2]
            if last_size != (w, h):
                last_size = (w, h)
                self.reset_result()
            vis = None
            try:
                if st["vision"]["enabled"]:
                    vis = vision.detect(frame, st["vision"], calib.mm_per_pixel_for(w, h))
                    self.result = vis[0]
                else:
                    self.result = vision.empty_result()
                ov = st["overlay"]
                if vis or ov["crosshair"] or ov["grid"] or ov["info"]:
                    out = vision.annotate(frame.copy(), ov, st["vision"], vis, calib.mm_per_pixel_for(w, h),
                                          {"fps_cam": self.cam.meter.fps, "fps_view": self.meter.fps})
                else:
                    out = frame
                ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, st["stream"]["quality"]]) if want_full else (False, None)
                small_jpg = globalcam.encode_preview(out) if want_small else None  # overlays are already drawn
            except Exception as e:  # a bad frame/setting must not kill the stream
                print(f"[view] frame error: {e!r}", file=sys.stderr)
                continue
            if ok:
                self.jpegs.put(buf.tobytes())
            if small_jpg:
                self.preview_jpegs.put(small_jpg)
            if ok or small_jpg:
                self.meter.tick()


# --------------------------------------------------------------------------- helpers

def full_state():
    c = cam.status()
    c["fps_view"] = round(pipe.meter.fps, 1)
    st = settings.snapshot()
    st["vision"]["result"] = pipe.result
    return {"camera": c, "overlay": st["overlay"], "vision": st["vision"],
            "calibration": calib.info(cam.width, cam.height), "stream": st["stream"]}


def err(msg, code=400):
    return jsonify({"error": str(msg)}), code


def body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("request body must be a JSON object")
    return data


@app.errorhandler(ValueError)
def _bad_request(e):
    return err(e, 400)


@app.errorhandler(head_centering.CenterError)
def _center_error(e):
    return err(e, e.status)


@app.errorhandler(Exception)
def _server_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return err(e.description, e.code)
    print(f"[error] {request.method} {request.path}: {e!r}", file=sys.stderr)
    return err(e, 500)


@app.after_request
def _no_cache(resp):
    if request.path.startswith(("/api/", "/static/", "/")) and not request.path.startswith("/snapshots/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# --------------------------------------------------------------------------- routes

@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "workbench.html")


@app.get("/head")
def head_page():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/calibrate")
def calibration_page():
    return send_from_directory(STATIC_DIR, "wizard.html")


@app.get("/stream.mjpg")
def stream():
    preview = request.args.get("preview") == "1"

    def gen():
        pipe.client(+1, preview)
        hub = pipe.preview_jpegs if preview else pipe.jpegs
        seq = 0
        try:
            while True:
                seq, jpg = hub.wait(seq, 2.0)
                if jpg is None:
                    continue
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                       + b"\r\n\r\n" + jpg + b"\r\n")
        finally:
            pipe.client(-1, preview)

    resp = Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.get("/api/state")
def api_state():
    return jsonify(full_state())


@app.post("/api/settings")
def api_settings():
    settings.update(body())
    return jsonify(full_state())


@app.post("/api/camera/mode")
def api_mode():
    d = body()
    try:
        w, h, fps = int(d["width"]), int(d["height"]), int(d["fps"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("width, height and fps (integers) are required")
    with controls_lock, head_center.configuration_change():
        cam.set_mode(w, h, fps)
    pipe.reset_result()
    return jsonify(full_state())


@app.get("/api/controls")
def api_controls_get():
    with controls_lock:
        return jsonify(cam.get_controls())


@app.post("/api/controls")
def api_controls_set():
    d = body()
    if cam.switching:
        return err("camera is switching mode, try again", 409)
    with controls_lock, head_center.configuration_change():
        try:
            return jsonify(cam.set_controls(d))
        except RuntimeError as e:
            return err(e, 500)


@app.post("/api/calibration")
def api_calibration():
    d = body()
    calib.save(d.get("pixel_distance"), d.get("real_distance_mm"), d.get("points"), (cam.width, cam.height))
    return jsonify(full_state())


@app.post("/api/snapshot")
def api_snapshot():
    _, frame = cam.hub.get()
    if frame is None:
        return err("no frame available yet", 503)
    os.makedirs(SNAP_DIR, exist_ok=True)
    h, w = frame.shape[:2]
    stem = f"snap_{time.strftime('%Y%m%d_%H%M%S')}_{w}x{h}"
    name, n = stem + ".png", 1
    while os.path.exists(os.path.join(SNAP_DIR, name)):
        n += 1
        name = f"{stem}_{n}.png"
    path = os.path.join(SNAP_DIR, name)
    if not cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]):  # lossless, no overlays
        return err("failed to write snapshot", 500)
    return jsonify({"ok": True, "filename": name, "path": f"snapshots/{name}", "url": f"/snapshots/{name}",
                    "bytes": os.path.getsize(path)})


@app.get("/snapshots/<path:name>")
def snapshot_file(name):
    return send_from_directory(SNAP_DIR, name)


# --------------------------------------------------------------------------- main

def lan_ips():
    ips = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    return ips


def main():
    global cam, pipe
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--camera", choices=["auto", "csi", "usb"], default="auto", help="head camera: auto = CSI first, then USB")
    ap.add_argument("--device", help="head camera USB device node, e.g. /dev/video0")
    ap.add_argument("--mode", help="head camera WIDTHxHEIGHT@FPS, e.g. 1280x720@60 (default: 1280x720 at <=60 fps)")
    ap.add_argument("--global-id", default=cameras.GLOBAL_USB_ID,
                    help=f"USB vendor:product of the top-down global camera (default {cameras.GLOBAL_USB_ID}, XC-TECH XC-CAMERA)")
    ap.add_argument("--global-mode", help="global camera WIDTHxHEIGHT@FPS (default: 1920x1080@30)")
    ap.add_argument("--no-global", action="store_true", help="do not look for a global camera")
    ap.add_argument("--list", action="store_true", help="detect cameras, print them as JSON and exit")
    args = ap.parse_args()

    if args.list:
        det = cameras.detect_all()
        print(cameras.summarize(det))
        print(json.dumps(det, indent=2, default=str))
        return

    def parse_mode(text, flag):
        try:
            size, fps = text.split("@")
            w, h = size.lower().split("x")
            return int(w), int(h), int(fps)
        except ValueError:
            sys.exit(f"{flag} must look like 1280x720@60")

    head_mode = parse_mode(args.mode, "--mode") if args.mode else None
    global_mode = parse_mode(args.global_mode, "--global-mode") if args.global_mode else None

    cam, gcam, det = cameras.open_pair("" if args.no_global else args.global_id, args.camera, args.device)
    print("Detected cameras:\n" + cameras.summarize(det))
    cam.start(head_mode)
    if cam.kind == "none":
        print(f"Head camera: NOT CONNECTED ({cam.error})")
    else:
        print(f"Head camera   {cam.kind.upper()} '{cam.name}' via {cam.backend}: {cam.width}x{cam.height}@{cam.fps_target}")
    try:
        gcam.start(global_mode)
    except Exception as e:  # a broken global camera must not take the head-camera console down
        print(f"Global camera failed to start: {e}", file=sys.stderr)
        gcam = cameras.NullCamera("全局相机", f"全局相机启动失败:{e}")
    if gcam.kind == "none":
        print(f"Global camera: NOT CONNECTED ({gcam.error})")
    else:
        print(f"Global camera {gcam.kind.upper()} '{gcam.name}' via {gcam.backend}: {gcam.width}x{gcam.height}@{gcam.fps_target}")

    pipe = ViewPipeline(cam)
    pipe.start()
    gstation = globalcam.GlobalStation(gcam)
    gstation.start()
    app.register_blueprint(globalcam.make_blueprint(gstation))
    app.register_blueprint(calibration_wizard.make_blueprint(gstation))
    for ip in lan_ips() or ["<raspberry-pi-ip>"]:
        print(f"Open  http://{ip}:{args.port}        (global camera: http://{ip}:{args.port}/global)")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
