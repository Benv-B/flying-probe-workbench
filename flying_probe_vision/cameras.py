"""Camera discovery and capture: USB (OpenCV V4L2 + v4l2-ctl controls) and MIPI CSI (picamera2)."""
import glob
import os
import re
import subprocess
import threading
import time
from collections import deque

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

import cv2

MAX_DECODE_FPS = 60  # at higher camera rates (e.g. 120 fps) only every other frame is decoded


def _run(cmd, timeout=5):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)


# --------------------------------------------------------------------------- detection

def parse_formats(text):
    """Parse `v4l2-ctl --list-formats-ext` -> {fourcc: {(w, h): [fps, ...]}}."""
    fmts, cur, size = {}, None, None
    for line in text.splitlines():
        m = re.match(r"\s*\[\d+\]:\s*'(\w{4})'", line)
        if m:
            cur, size = fmts.setdefault(m.group(1), {}), None
            continue
        m = re.match(r"\s*Size:\s*Discrete\s+(\d+)x(\d+)", line)
        if m and cur is not None:
            size = (int(m.group(1)), int(m.group(2)))
            cur.setdefault(size, [])
            continue
        m = re.match(r"\s*Interval:.*\(([\d.]+)\s*fps\)", line)
        if m and cur is not None and size is not None:
            fps = int(round(float(m.group(1))))
            if fps not in cur[size]:
                cur[size].append(fps)
    return fmts


def _modes_from(sizes):
    return [{"width": w, "height": h, "fps": sorted(f, reverse=True)}
            for (w, h), f in sorted(sizes.items(), key=lambda kv: -kv[0][0] * kv[0][1]) if f]


def _usb_ids(node):
    """USB vendor:product and product string from sysfs, best effort."""
    try:
        dev = os.path.realpath(f"/sys/class/video4linux/{os.path.basename(node)}/device")
        for d in (dev, os.path.dirname(dev)):
            if os.path.exists(os.path.join(d, "idVendor")):
                rd = lambda n: open(os.path.join(d, n)).read().strip() if os.path.exists(os.path.join(d, n)) else ""
                return f"{rd('idVendor')}:{rd('idProduct')}", rd("product")
    except OSError:
        pass
    return "", ""


def detect_usb():
    """UVC cameras. Returns a list of info dicts (one per physical camera capture node)."""
    rc, out, _ = _run(["v4l2-ctl", "--list-devices"], 8)
    if rc != 0:
        return []
    found, name, bus, nodes = [], None, "", []

    def flush():
        if name and "usb" in bus.lower():
            for node in nodes:
                rc2, o2, _ = _run(["v4l2-ctl", "-d", node, "--list-formats-ext"], 8)
                fmts = parse_formats(o2) if rc2 == 0 else {}
                fmts = {k: v for k, v in fmts.items() if v}
                if not fmts:
                    continue  # metadata node
                fourcc = "MJPG" if "MJPG" in fmts else ("YUYV" if "YUYV" in fmts else next(iter(fmts)))
                vidpid, product = _usb_ids(node)
                found.append({"kind": "usb", "name": name, "device": node, "bus": bus,
                              "usb_id": vidpid, "product": product, "fourcc": fourcc,
                              "formats": {k: _modes_from(v) for k, v in fmts.items()},
                              "modes": _modes_from(fmts[fourcc])})
                break  # first capture node of the camera

    for line in out.splitlines():
        if not line.strip():
            continue
        if not line[0].isspace():
            flush()
            m = re.match(r"(.*?)\s*\((.*)\):\s*$", line)
            name, bus, nodes = (m.group(1), m.group(2), []) if m else (line.strip(), "", [])
        elif line.strip().startswith("/dev/video"):
            nodes.append(line.strip())
    flush()
    return found


def detect_csi():
    """MIPI CSI cameras via picamera2. Returns (list of info dicts, diagnostic string)."""
    try:
        from picamera2 import Picamera2
    except Exception as e:
        return [], f"picamera2 not importable: {e}"
    try:
        import logging
        Picamera2.set_logging(logging.ERROR)
        infos = Picamera2.global_camera_info()
    except Exception as e:
        return [], f"picamera2 enumeration failed: {e}"
    cams = []
    for idx, info in enumerate(infos):
        if "usb" in str(info.get("Id", "")).lower():
            continue  # UVC camera exposed through libcamera: handled by the USB path
        num = info.get("Num", idx)
        try:
            p = Picamera2(num)
            smodes = [{"size": tuple(m["size"]), "fps": float(m["fps"]), "bit_depth": m.get("bit_depth"),
                       "format": str(m.get("format", ""))} for m in p.sensor_modes]
            ctrls = dict(p.camera_controls)
            p.close()
        except Exception as e:
            return cams, f"CSI camera {num} found but could not be opened: {e}"
        sizes = {}
        for m in smodes:
            sizes.setdefault(m["size"], [])
            f = int(round(m["fps"]))
            if f not in sizes[m["size"]]:
                sizes[m["size"]].append(f)
        cams.append({"kind": "csi", "name": info.get("Model", "csi"), "device": f"csi:{num}", "num": num,
                     "location": info.get("Location"), "sensor_modes": smodes, "ctrl_ranges": ctrls,
                     "modes": _modes_from(sizes)})
    return cams, "" if cams else "no CSI camera reported by libcamera"


def pick_default_mode(modes, pref=(1280, 720), cap=60):
    """Preferred size at the highest rate <= cap fps; otherwise the first (largest) mode."""
    if not modes:
        return None
    cand = [m for m in modes if (m["width"], m["height"]) == tuple(pref)] or modes[:1]
    m = cand[0]
    fps = [f for f in m["fps"] if f <= cap] or m["fps"][-1:]
    return m["width"], m["height"], max(fps)


# --------------------------------------------------------------------------- shared pieces

class FrameHub:
    """Holds the latest frame; consumers block until a newer one arrives."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame, self._seq = None, 0

    def put(self, frame):
        with self._cond:
            self._frame, self._seq = frame, self._seq + 1
            self._cond.notify_all()

    def get(self):
        with self._cond:
            return self._seq, self._frame

    def wait(self, last_seq, timeout=0.5):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq, timeout)
            return self._seq, self._frame


class RateMeter:
    def __init__(self, n=30):
        self._t = deque(maxlen=n)
        self.fps = 0.0

    def tick(self):
        self._t.append(time.monotonic())
        if len(self._t) >= 2 and self._t[-1] > self._t[0]:
            self.fps = (len(self._t) - 1) / (self._t[-1] - self._t[0])

    def reset(self):
        self._t.clear()
        self.fps = 0.0


class CameraBase:
    kind = ""
    backend = ""
    default_wh = (1280, 720)  # size used when no --mode is given
    default_fps_cap = 60
    max_decode_fps = MAX_DECODE_FPS  # USB cameras decode at most this many frames/s

    def __init__(self, info):
        self.info = info
        self.name = info["name"]
        self.device = info["device"]
        self.modes = info["modes"]
        self.hub = FrameHub()
        self.meter = RateMeter()
        self.error = None
        self.running = False
        self.switching = False
        self.width = self.height = self.fps_target = 0
        self.capture_generation = 0
        self._thread = None
        self._stop = threading.Event()
        self._mode_lock = threading.Lock()

    # subclasses implement: _open(w, h, fps) / _close() / _loop(stop) / get_controls() / set_controls(patch)
    def start(self, mode=None):
        mode = mode or pick_default_mode(self.modes, self.default_wh, self.default_fps_cap)
        self._start(*mode)

    def _start(self, w, h, fps):
        self.meter.reset()
        self._open(w, h, fps)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._guarded_loop, args=(self._stop,), daemon=True, name="capture")
        self._thread.start()
        self.running = True

    def _stop_capture(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._close()
        self.running = False

    def stop(self):
        with self._mode_lock:
            self._stop_capture()

    def set_mode(self, w, h, fps):
        ok = any(m["width"] == w and m["height"] == h and fps in m["fps"] for m in self.modes)
        if not ok:
            raise ValueError(f"unsupported mode {w}x{h}@{fps}")
        with self._mode_lock:
            prev = (self.width, self.height, self.fps_target)
            self.switching = True
            try:
                self._stop_capture()
                try:
                    self._start(w, h, fps)
                except Exception:
                    if all(prev):  # new mode failed: bring the old one back so the stream keeps working
                        self._close()
                        self._start(*prev)
                    raise
            finally:
                self.switching = False

    def _guarded_loop(self, stop):
        try:
            self._loop(stop)
        except Exception as e:  # keep the process alive; surface the error in the UI
            self.error = f"capture thread crashed: {e!r}"
            self.running = False

    def status(self):
        return {"kind": self.kind, "name": self.name, "device": self.device, "backend": self.backend,
                "width": self.width, "height": self.height, "fps_target": self.fps_target,
                "fps_cam": round(self.meter.fps, 1),
                "running": self.running and not self.switching and not self.error,
                "capture_generation": getattr(self, "capture_generation", 0),
                "stable_device": getattr(self, "stable_device", None),
                "error": self.error, "modes": self.modes}


# --------------------------------------------------------------------------- USB / UVC

CTRL_RE = re.compile(r"^\s*(\w+)\s+0x[0-9a-fA-F]+\s+\((\w+)\)\s*:\s*(.*)$")


class V4L2Ctl:
    """Thin wrapper around v4l2-ctl for UVC controls (works while OpenCV has the device open)."""

    def __init__(self, device):
        self.device = device
        self._lock = threading.Lock()

    def list(self):
        rc, out, err = _run(["v4l2-ctl", "-d", self.device, "--list-ctrls"])
        ctrls = {}
        for line in out.splitlines():
            m = CTRL_RE.match(line)
            if not m:
                continue
            name, typ, rest = m.groups()
            kv = dict(re.findall(r"(\w+)=(-?\d+)", rest))
            ctrls[name] = {"type": typ, "inactive": "inactive" in rest,
                           **{k: int(v) for k, v in kv.items() if k in ("min", "max", "step", "default", "value")}}
        return ctrls

    def set(self, name, value):
        with self._lock:
            rc, _, err = _run(["v4l2-ctl", "-d", self.device, "-c", f"{name}={int(value)}"])
        if rc != 0:
            raise RuntimeError(f"v4l2-ctl failed to set {name}: {err.strip()}")


def _first(ctrls, names):
    for n in names:
        if n in ctrls:
            return n
    return None


def _node_stamp(node):
    """Identify this devtmpfs node instance, not just its reusable video number."""
    try:
        s = os.stat(node)
        return (s.st_dev, s.st_ino, s.st_rdev, s.st_ctime_ns)
    except OSError:
        return None


def _stable_usb_device(node):
    """Bind only the by-id symlink for the already selected capture node."""
    target = os.path.realpath(node)
    for path in sorted(glob.glob("/dev/v4l/by-id/*")):
        if os.path.islink(path) and os.path.exists(path) and os.path.realpath(path) == target:
            return path
    return None


class UsbCamera(CameraBase):
    kind = "usb"
    backend = "opencv-v4l2"

    def __init__(self, info):
        super().__init__(info)
        self.cap = None
        self.fourcc = info["fourcc"]
        self.stable_device = _stable_usb_device(self.device)
        self._initial_node = os.path.realpath(self.device)
        self._initial_stamp = _node_stamp(self._initial_node)
        self.v4l2 = V4L2Ctl(self.device)
        self._manual_exposure = None  # last mode we set, to avoid redundant writes

    def _resolve_device(self):
        if self.stable_device:
            # Never fall back to a reused /dev/videoN when this camera is absent.
            if not os.path.islink(self.stable_device) or not os.path.exists(self.stable_device):
                raise RuntimeError(f"USB camera is disconnected: {self.stable_device}")
            node = os.path.realpath(self.stable_device)
            if not re.fullmatch(r"/dev/video\d+", node):
                raise RuntimeError("USB camera identity has an invalid capture target")
            return node
        # Without a stable identity, allow the original node only while it is the
        # same device-node instance. After unplug/re-enumeration, require discovery.
        if self._initial_stamp is None or _node_stamp(self._initial_node) != self._initial_stamp:
            raise RuntimeError("USB camera has no stable identity; rediscover cameras after reconnecting")
        return self._initial_node

    def _open(self, w, h, fps):
        node = self._resolve_device()
        cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"cannot open {node}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            target_fps = int(round(cap.get(cv2.CAP_PROP_FPS))) or fps
        except Exception:
            cap.release()
            raise
        self.cap = cap
        self.device = self.v4l2.device = node
        self.width, self.height, self.fps_target = width, height, target_fps
        self.capture_generation += 1
        self._manual_exposure = None
        self.error = None

    def _close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _loop(self, stop):
        cap, fails, last_decode = self.cap, 0, 0.0
        while not stop.is_set():
            if not cap.grab():
                fails += 1
                if fails > 50:  # camera stalled or unplugged: try to reopen
                    self.error = "camera read failed, reconnecting..."
                    self.meter.reset()
                    cap.release()
                    self.cap = None
                    while not stop.is_set():
                        if stop.wait(1.0):
                            break
                        try:
                            self._open(self.width, self.height, self.fps_target)
                            cap, fails = self.cap, 0
                            break
                        except Exception:
                            continue
                else:
                    stop.wait(0.01)
                continue
            fails, now = 0, time.monotonic()
            self.error = None
            self.meter.tick()
            if now - last_decode < 0.9 / self.max_decode_fps:
                continue  # grab() is cheap; skip decoding surplus frames
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                last_decode = now
                self.hub.put(frame)

    # -- controls ------------------------------------------------------------
    def get_controls(self):
        self.v4l2.device = self._resolve_device()
        c = self.v4l2.list()
        ea, ex = _first(c, ("auto_exposure", "exposure_auto")), _first(c, ("exposure_time_absolute", "exposure_absolute"))
        fa, fx = _first(c, ("focus_automatic_continuous", "focus_auto")), _first(c, ("focus_absolute",))
        gn = _first(c, ("gain",))
        res = {
            "exposure": {"supported": False, "auto": None, "value_us": None, "min_us": None, "max_us": None, "step_us": None},
            "gain": {"supported": False, "value": None, "min": None, "max": None, "step": None},
            "focus": {"supported": False, "auto": None, "value": None, "min": None, "max": None, "step": None},
        }
        if ex:
            e = c[ex]
            res["exposure"] = {"supported": True, "auto": (c[ea]["value"] != 1) if ea else False,
                               "value_us": e["value"] * 100, "min_us": e["min"] * 100,
                               "max_us": e["max"] * 100, "step_us": max(e.get("step", 1), 1) * 100}
        if gn:
            g = c[gn]
            res["gain"] = {"supported": True, "value": g["value"], "min": g["min"], "max": g["max"], "step": g.get("step", 1)}
        if fx:
            f = c[fx]
            res["focus"] = {"supported": True, "auto": bool(c[fa]["value"]) if fa else False, "value": f["value"],
                            "min": f["min"], "max": f["max"], "step": f.get("step", 1)}
        return res

    def set_controls(self, patch):
        self.v4l2.device = self._resolve_device()
        c = self.v4l2.list()
        ea, ex = _first(c, ("auto_exposure", "exposure_auto")), _first(c, ("exposure_time_absolute", "exposure_absolute"))
        fa, fx = _first(c, ("focus_automatic_continuous", "focus_auto")), _first(c, ("focus_absolute",))
        gn = _first(c, ("gain",))

        def num(key):
            v = patch.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{key} must be a number")
            return v

        if "auto_exposure" in patch or "exposure_us" in patch:
            if not ex:
                raise ValueError("exposure control not supported by this camera")
            want_auto = bool(patch["auto_exposure"]) if "auto_exposure" in patch and "exposure_us" not in patch else False
            if ea:
                self.v4l2.set(ea, 3 if want_auto else 1)
            if "exposure_us" in patch and not want_auto:
                e = c[ex]
                raw = int(round(num("exposure_us") / 100.0))
                self.v4l2.set(ex, min(max(raw, e["min"]), e["max"]))
        if "gain" in patch:
            if not gn:
                raise ValueError("gain control not supported by this camera")
            g = c[gn]
            self.v4l2.set(gn, min(max(int(round(num("gain"))), g["min"]), g["max"]))
        if "auto_focus" in patch or "focus" in patch:
            if not fx:
                raise ValueError("focus control not supported by this camera")
            if fa:
                self.v4l2.set(fa, 1 if ("auto_focus" in patch and "focus" not in patch and patch["auto_focus"]) else 0)
            if "focus" in patch:
                f = c[fx]
                self.v4l2.set(fx, min(max(int(round(num("focus"))), f["min"]), f["max"]))
        return self.get_controls()


# --------------------------------------------------------------------------- MIPI CSI (picamera2)

class CsiCamera(CameraBase):
    kind = "csi"
    backend = "picamera2"

    def __init__(self, info):
        super().__init__(info)
        self.picam2 = None
        self.ranges = info.get("ctrl_ranges", {})
        self._meta = {}
        self._set = {"AeEnable": True}  # user-chosen controls, re-applied after a mode switch
        self._frame_us = 16667

    def _open(self, w, h, fps):
        from picamera2 import Picamera2
        p = Picamera2(self.info["num"])
        sm = [m for m in self.info["sensor_modes"] if m["size"] == (w, h)]
        sm = min(sm, key=lambda m: abs(m["fps"] - fps)) if sm else None
        kwargs = {"main": {"size": (w, h), "format": "RGB888"}, "buffer_count": 4,
                  "controls": {"FrameDurationLimits": (int(1e6 / fps), int(1e6 / fps))}}
        if sm:
            kwargs["sensor"] = {"output_size": sm["size"], "bit_depth": sm["bit_depth"]}
        p.configure(p.create_video_configuration(**kwargs))
        p.start()
        self.picam2, self.width, self.height, self.fps_target = p, w, h, fps
        self._frame_us = int(1e6 / fps)
        self.ranges = dict(p.camera_controls)
        self._apply(self._set)
        self.error = None

    def _close(self):
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            finally:
                self.picam2.close()
                self.picam2 = None

    def _loop(self, stop):
        p = self.picam2
        while not stop.is_set():
            try:
                req = p.capture_request()
            except Exception as e:
                self.error = f"capture failed: {e}"
                time.sleep(0.2)
                continue
            try:
                frame = req.make_array("main")  # BGR order for RGB888
                self._meta = req.get_metadata()
            finally:
                req.release()
            self.error = None
            self.meter.tick()
            self.hub.put(frame)

    def _apply(self, controls):
        if self.picam2 is not None and controls:
            c = dict(controls)
            if "ExposureTime" in c:  # frame duration must allow the exposure
                d = max(self._frame_us, int(c["ExposureTime"]))
                c["FrameDurationLimits"] = (d, d)
            self.picam2.set_controls(c)

    def get_controls(self):
        r, m = self.ranges, self._meta
        res = {
            "exposure": {"supported": False, "auto": None, "value_us": None, "min_us": None, "max_us": None, "step_us": None},
            "gain": {"supported": False, "value": None, "min": None, "max": None, "step": None},
            "focus": {"supported": False, "auto": None, "value": None, "min": None, "max": None, "step": None},
        }
        if "ExposureTime" in r:
            lo, hi = int(r["ExposureTime"][0]), int(r["ExposureTime"][1])
            cur = int(self._set.get("ExposureTime") or m.get("ExposureTime", lo))
            res["exposure"] = {"supported": True, "auto": bool(self._set.get("AeEnable", True)),
                               "value_us": int(m.get("ExposureTime", cur)) if self._set.get("AeEnable", True) else cur,
                               "min_us": max(lo, 1), "max_us": min(hi, 1_000_000), "step_us": 1}
        if "AnalogueGain" in r:
            lo, hi = float(r["AnalogueGain"][0]), float(r["AnalogueGain"][1])
            res["gain"] = {"supported": True, "value": round(float(self._set.get("AnalogueGain", m.get("AnalogueGain", lo))), 2),
                           "min": lo, "max": hi, "step": 0.1}
        if "LensPosition" in r and "AfMode" in r:
            lo, hi = float(r["LensPosition"][0]), float(r["LensPosition"][1])
            auto = self._set.get("AfMode", 0) != 0
            res["focus"] = {"supported": True, "auto": auto, "min": lo, "max": hi, "step": 0.05,
                            "value": round(float(m.get("LensPosition", self._set.get("LensPosition", lo))), 2)}
        return res

    def set_controls(self, patch):
        r, new = self.ranges, {}

        def num(key):
            v = patch.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{key} must be a number")
            return v

        if "auto_exposure" in patch or "exposure_us" in patch:
            if "ExposureTime" not in r:
                raise ValueError("exposure control not supported by this camera")
            auto = bool(patch["auto_exposure"]) if "exposure_us" not in patch else False
            new["AeEnable"] = auto
            if not auto:
                lo, hi = r["ExposureTime"][0], min(r["ExposureTime"][1], 1_000_000)
                cur = self._set.get("ExposureTime") or self._meta.get("ExposureTime") or lo
                new["ExposureTime"] = int(min(max(num("exposure_us") if "exposure_us" in patch else cur, lo), hi))
                g = self._set.get("AnalogueGain") or self._meta.get("AnalogueGain")
                if g:
                    new["AnalogueGain"] = float(g)  # AE off: pin gain too, or it jumps back to default
        if "gain" in patch:
            if "AnalogueGain" not in r:
                raise ValueError("gain control not supported by this camera")
            new["AnalogueGain"] = float(min(max(num("gain"), r["AnalogueGain"][0]), r["AnalogueGain"][1]))
        if "auto_focus" in patch or "focus" in patch:
            if "LensPosition" not in r or "AfMode" not in r:
                raise ValueError("focus control not supported by this camera")
            if "focus" in patch:
                new["AfMode"] = 0
                new["LensPosition"] = float(min(max(num("focus"), r["LensPosition"][0]), r["LensPosition"][1]))
            else:
                new["AfMode"] = 2 if patch["auto_focus"] else 0
        self._apply(new)
        self._set.update(new)
        return self.get_controls()


class NullCamera(CameraBase):
    """Placeholder for a camera that is not connected, so the web pages still load and explain why."""
    kind = "none"
    backend = ""

    def __init__(self, label, reason):
        self.label = label
        self.info = {}
        self.name = "未连接"
        self.device = ""
        self.modes = []
        self.hub = FrameHub()
        self.meter = RateMeter()
        self.error = reason
        self.running = False
        self.switching = False
        self.width = self.height = self.fps_target = 0

    def start(self, mode=None):
        pass

    def stop(self):
        pass

    def set_mode(self, w, h, fps):
        raise ValueError(f"{self.label}未连接")

    def get_controls(self):
        return {"exposure": {"supported": False, "auto": None, "value_us": None, "min_us": None, "max_us": None, "step_us": None},
                "gain": {"supported": False, "value": None, "min": None, "max": None, "step": None},
                "focus": {"supported": False, "auto": None, "value": None, "min": None, "max": None, "step": None}}

    def set_controls(self, patch):
        raise ValueError(f"{self.label}未连接")


GLOBAL_USB_ID = "5843:7884"  # XC-TECH XC-CAMERA, the top-down camera


def open_pair(global_usb_id=GLOBAL_USB_ID, head_pref="auto", head_device=None):
    """Return (head_camera, global_camera, detection). Missing cameras become NullCamera placeholders.

    The global camera is picked by USB id. The head camera is CSI first, then any other USB camera.
    """
    det = detect_all()
    gi = [u for u in det["usb"] if global_usb_id and u["usb_id"].lower() == global_usb_id.lower()]
    glob = None
    if gi:
        glob = UsbCamera(gi[0])
        glob.default_wh, glob.default_fps_cap = (1920, 1080), 30
        glob.max_decode_fps = 15  # 1080p MJPEG decode is ~13 ms/frame; 15 Hz is plenty for a static platform
    else:
        glob = NullCamera("全局相机", f"未检测到全局相机(USB {global_usb_id}),请接好相机后在树莓派上执行 ./run.sh restart")
    head = None
    if head_pref in ("auto", "csi") and det["csi"]:
        head = CsiCamera(det["csi"][0])
    if head is None and head_pref in ("auto", "usb"):
        cands = [u for u in det["usb"] if not gi or u["device"] != gi[0]["device"]]
        if head_device:
            cands = [u for u in cands if u["device"] == head_device] or cands
        if cands:
            head = UsbCamera(cands[0])
    if head is None:
        head = NullCamera("打印头相机", "未检测到打印头相机(CSI 或 USB),请接好相机后在树莓派上执行 ./run.sh restart")
    return head, glob, det


# --------------------------------------------------------------------------- selection

def detect_all():
    csi, csi_msg = detect_csi()
    usb = detect_usb()
    return {"csi": csi, "csi_note": csi_msg, "usb": usb}


def open_camera(prefer="auto", device=None):
    """CSI first (picamera2), then USB (OpenCV V4L2)."""
    det = detect_all()
    cam = None
    if prefer in ("auto", "csi") and det["csi"]:
        cam = CsiCamera(det["csi"][0])
    elif prefer in ("auto", "usb") and det["usb"]:
        usb = det["usb"]
        if device:
            usb = [u for u in usb if u["device"] == device] or usb
        cam = UsbCamera(usb[0])
    if cam is None:
        raise RuntimeError(f"no usable camera found (prefer={prefer}); detection: {summarize(det)}")
    return cam, det


def summarize(det):
    lines = []
    for c in det["csi"]:
        lines.append(f"CSI  {c['name']} ({c['device']}) modes: " + _fmt_modes(c["modes"]))
    if not det["csi"]:
        lines.append(f"CSI  none ({det['csi_note']})")
    for u in det["usb"]:
        lines.append(f"USB  {u['name']} {u['device']} usb_id={u['usb_id'] or '?'} format={u['fourcc']} modes: " + _fmt_modes(u["modes"]))
    if not det["usb"]:
        lines.append("USB  none")
    return "\n".join(lines)


def _fmt_modes(modes):
    return ", ".join(f"{m['width']}x{m['height']}@" + "/".join(map(str, m["fps"])) for m in modes)
