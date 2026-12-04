"""Top-down global camera: settings, calibration, background, PCB localisation, annotated MJPEG view, routes."""
import copy
import json
import math
import os
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request, send_from_directory

import locate
from cameras import FrameHub, NullCamera, RateMeter
from settings import BASE_DIR, SNAP_DIR, _coerce
from vision import GRID_COLOR, LIME, ORANGE, RED, WHITE, YELLOW, _text

STATIC_DIR = os.path.join(BASE_DIR, "static")
SETTINGS_PATH = os.path.join(BASE_DIR, "global_settings.json")
CALIB_PATH = os.path.join(BASE_DIR, "global_calibration.json")
BG_PATH = os.path.join(BASE_DIR, "global_background.png")
BG_META_PATH = os.path.join(BASE_DIR, "global_background.json")
BG_FRAMES = 8
LIVE_INTERVAL = 0.2     # s between live localisations (~5 Hz)
LIVE_IDLE_S = 5.0       # live mode pauses when no browser has polled the state for this long


PREVIEW_FPS, PREVIEW_QUALITY = 12, 65  # ?preview=1 streams: half size, lower quality, capped rate


def encode_preview(frame):
    """Half-size JPEG for the workbench live views; returns bytes or None."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
    return buf.tobytes() if ok else None


class Unavailable(RuntimeError):
    """Camera missing / not ready: reported to the client as HTTP 503."""


DEFAULTS = {
    "stream": {"max_fps": 15, "quality": 75},
    "overlay": {"grid": False, "grid_step": 100, "info": True},
    "locate": {"mode": "background", "live": False, "blur": 5, "diff_threshold": 30, "threshold": 128,
               "auto_threshold": True, "invert": False, "hsv_lo": [35, 60, 40], "hsv_hi": [90, 255, 255],
               "min_area_pct": 2.0, "max_area_pct": 85.0, "expect_long_axis": "x", "flip_180": False},
    "board": {"width_mm": None, "height_mm": None, "origin": "center", "head_offset_mm": [0.0, 0.0]},
}
SPECS = {
    "stream": {"max_fps": ("int", 1, 30), "quality": ("int", 30, 100)},
    "overlay": {"grid": ("bool",), "grid_step": ("int", 20, 400), "info": ("bool",)},
    "locate": {
        "mode": ("enum", ("background", "color", "threshold")), "live": ("bool",), "blur": ("int", 1, 31),
        "diff_threshold": ("int", 5, 120), "threshold": ("int", 0, 255), "auto_threshold": ("bool",),
        "invert": ("bool",), "hsv_lo": ("hsv",), "hsv_hi": ("hsv",),
        "min_area_pct": ("float", 0.1, 90.0), "max_area_pct": ("float", 0.1, 90.0),
        "expect_long_axis": ("enum", ("x", "y")), "flip_180": ("bool",),
    },
    "board": {"width_mm": ("optf", 1.0, 5000.0), "height_mm": ("optf", 1.0, 5000.0),
              "origin": ("enum", ("center", "corner")), "head_offset_mm": ("pair", -1000.0, 1000.0)},
}


def _coerce2(name, value, spec):
    kind = spec[0]
    if kind == "hsv":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError(f"{name} must be [H, S, V]")
        return [_coerce(f"{name}[{i}]", v, ("int", 0, m)) for i, (v, m) in enumerate(zip(value, (179, 255, 255)))]
    if kind == "pair":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{name} must be [x, y]")
        return [_coerce(f"{name}[{i}]", v, ("float", spec[1], spec[2])) for i, v in enumerate(value)]
    if kind == "optf":
        if value is None:
            return None
        v = _coerce(name, value, ("float", 0.0, spec[2]))
        return None if v < spec[1] else v  # 0 or tiny = "not set"
    return _coerce(name, value, spec)


def _atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _finite(v, name, lim=1e6):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > lim:
        raise ValueError(f"{name} must be a finite number")
    return float(v)


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --------------------------------------------------------------------------- calibration store

class GlobalCalibration:
    def __init__(self, path=CALIB_PATH):
        self.path, self.data, self._geom = path, None, None
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if len(d["H"]) == 9 and len(d["resolution"]) == 2 and math.isfinite(d["k1"]):
                self.data = d
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[global] ignoring unreadable {path}: {e}")

    def geometry(self, w, h):
        d = self.data
        if not d or [int(d["resolution"][0]), int(d["resolution"][1])] != [int(w), int(h)]:
            return None
        if self._geom is None or (self._geom.w, self._geom.h) != (w, h):
            self._geom = locate.Geometry(d["H"], d["k1"], w, h)
        return self._geom

    def info(self, w, h):
        d = self.data
        if not d:
            return {"has": False, "applies": False, "resolution": None, "points": [], "k1": 0.0, "rms_mm": None,
                    "max_err_mm": None, "mm_per_pixel": None, "saved_at": None, "n_points": 0, "fit_distortion": False}
        return {"has": True, "applies": self.geometry(w, h) is not None, "resolution": d["resolution"],
                "points": d["points"], "k1": round(d["k1"], 5), "rms_mm": round(d["rms_mm"], 4),
                "max_err_mm": round(d["max_err_mm"], 4), "mm_per_pixel": round(d["mm_per_pixel"], 6),
                "saved_at": d["saved_at"], "n_points": len(d["points"]), "fit_distortion": d.get("fit_distortion", False)}

    def fit_and_save(self, points, fit_distortion, w, h):
        if not (w and h):
            raise Unavailable("全局相机未连接,无法标定")
        if not isinstance(points, list) or not 4 <= len(points) <= 200:
            raise ValueError("points 必须是 4 到 200 个点的列表")
        px, mm, clean = [], [], []
        for i, p in enumerate(points):
            if not isinstance(p, dict) or not isinstance(p.get("px"), list) or not isinstance(p.get("mm"), list) \
                    or len(p["px"]) != 2 or len(p["mm"]) != 2:
                raise ValueError(f"第 {i + 1} 个点格式应为 {{\"px\":[x,y],\"mm\":[X,Y]}}")
            a = [_finite(v, f"点{i + 1}.px", 1e5) for v in p["px"]]
            b = [_finite(v, f"点{i + 1}.mm", 1e5) for v in p["mm"]]
            if not (-1 <= a[0] <= w + 1 and -1 <= a[1] <= h + 1):
                raise ValueError(f"第 {i + 1} 个点的像素坐标超出图像范围 {w}x{h}")
            px.append(a), mm.append(b)
            clean.append({"px": [round(a[0], 2), round(a[1], 2)], "mm": [round(b[0], 4), round(b[1], 4)]})
        if not isinstance(fit_distortion, bool):
            raise ValueError("fit_distortion 必须是 true/false")
        fit = locate.fit_calibration(px, mm, w, h, fit_distortion)
        data = {"H": fit["H"], "k1": fit["k1"], "resolution": [int(w), int(h)], "points": clean,
                "fit_distortion": fit_distortion, "rms_mm": fit["rms_mm"], "max_err_mm": fit["max_err_mm"],
                "errors_mm": fit["errors_mm"], "mm_per_pixel": fit["mm_per_pixel"], "saved_at": _now_iso()}
        _atomic_write(self.path, json.dumps(data, ensure_ascii=False, indent=2))
        self.data, self._geom = data, None

    def clear(self):
        self.data, self._geom = None, None
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------- overlays

def _draw(frame, ov, res, age, live, info):
    """Annotate a private copy of the frame. Text is ASCII only (cv2 Hershey fonts have no CJK glyphs)."""
    h, w = frame.shape[:2]
    s = min(3.0, max(0.75, h / 720.0))
    t2 = max(2, int(round(2 * s)))
    if ov["grid"]:
        step = ov["grid_step"]
        for x in range(step, w, step):
            cv2.line(frame, (x, 0), (x, h - 1), GRID_COLOR, 1, cv2.LINE_AA)
        for y in range(step, h, step):
            cv2.line(frame, (0, y), (w - 1, y), GRID_COLOR, 1, cv2.LINE_AA)
    y0 = int(30 * s)
    if res is not None:
        if res["found"]:
            cv2.polylines(frame, [np.round(np.array(res["corners_px"])).astype(np.int32)], True, LIME, t2, cv2.LINE_AA)
            ax = res.get("axes_px")
            if ax:
                o = tuple(int(round(v)) for v in ax["o"])
                cv2.arrowedLine(frame, o, tuple(int(round(v)) for v in ax["u"]), (0, 0, 255), t2, cv2.LINE_AA, 0, 0.15)
                cv2.arrowedLine(frame, o, tuple(int(round(v)) for v in ax["v"]), (255, 160, 0), t2, cv2.LINE_AA, 0, 0.2)
                _text(frame, "u", tuple(int(round(v)) + int(6 * s) for v in ax["u"]), 0.7 * s, (0, 0, 255), 2)
                _text(frame, "v", tuple(int(round(v)) + int(6 * s) for v in ax["v"]), 0.7 * s, (255, 160, 0), 2)
            c = tuple(int(round(v)) for v in res["center_px"])
            r = int(10 * s)
            cv2.line(frame, (c[0] - r, c[1]), (c[0] + r, c[1]), YELLOW, t2, cv2.LINE_AA)
            cv2.line(frame, (c[0], c[1] - r), (c[0], c[1] + r), YELLOW, t2, cv2.LINE_AA)
            for t in res.get("targets") or []:
                if t.get("px"):
                    p = (int(round(t["px"][0])), int(round(t["px"][1])))
                    cv2.circle(frame, p, int(9 * s), ORANGE, t2, cv2.LINE_AA)
                    cv2.line(frame, (p[0] - int(15 * s), p[1]), (p[0] + int(15 * s), p[1]), ORANGE, 1, cv2.LINE_AA)
                    cv2.line(frame, (p[0], p[1] - int(15 * s)), (p[0], p[1] + int(15 * s)), ORANGE, 1, cv2.LINE_AA)
                    label = t["name"].encode("ascii", "replace").decode()
                    if t.get("mm"):
                        label += f" ({t['mm'][0]:.1f},{t['mm'][1]:.1f})"
                    _text(frame, label, (p[0] + int(12 * s), p[1] - int(12 * s)), 0.55 * s, ORANGE, 1)
            if res.get("center_mm"):
                line = (f"PCB X{res['center_mm'][0]:.2f} Y{res['center_mm'][1]:.2f} mm  rot {res['angle_deg']:+.2f} deg  "
                        f"{res['size_mm'][0]:.1f}x{res['size_mm'][1]:.1f} mm")
            else:
                line = (f"PCB px ({res['center_px'][0]:.0f},{res['center_px'][1]:.0f})  img angle "
                        f"{res['angle_img_deg']:+.1f} deg  NOT CALIBRATED")
            _text(frame, line, (10, y0), 0.7 * s, LIME if res.get("center_mm") else YELLOW, max(1, int(round(s))))
            y0 += int(30 * s)
        else:
            _text(frame, "PCB: not found", (10, y0), 0.7 * s, RED, max(1, int(round(s))))
            y0 += int(30 * s)
        if age is not None:
            _text(frame, "LIVE" if live else f"located {age:.0f}s ago", (10, y0), 0.55 * s, WHITE, 1)
    if ov["info"]:
        _text(frame, f"{w}x{h}  cam {info['fps_cam']:.1f} fps  view {info['fps_view']:.1f} fps",
              (10, h - int(12 * s)), 0.6 * s, WHITE, max(1, int(round(s))))
    return frame


def placeholder_jpeg(text):
    img = np.full((360, 640, 3), 40, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(img, text, ((640 - tw) // 2, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


# --------------------------------------------------------------------------- station

class GlobalStation:
    def __init__(self, cam):
        self.cam = cam
        self.lock = threading.RLock()
        self.ctl_lock = threading.Lock()
        self.mode_lock = threading.Lock()
        self.data = copy.deepcopy(DEFAULTS)
        self.fiducials = []
        self.cal = GlobalCalibration()
        self._bg, self._bg_meta = None, None
        self._det = self._result = None
        self._result_t, self._result_size = 0.0, None
        self.jpegs, self.meter = FrameHub(), RateMeter()
        self.preview_jpegs = FrameHub()
        self._clients, self._preview_clients, self._last_poll = 0, 0, 0.0
        self._client_lock = threading.Lock()
        self._load_settings()
        self._load_background()
        self.thread = threading.Thread(target=self._run, daemon=True, name="global-view")

    @property
    def present(self):
        return not isinstance(self.cam, NullCamera)

    def start(self):
        self.thread.start()

    def client(self, delta, preview=False):
        with self._client_lock:
            if preview:
                self._preview_clients += delta
            else:
                self._clients += delta

    # ---- persistence
    def _load_settings(self):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
        except FileNotFoundError:
            return
        except Exception as e:
            print(f"[global] ignoring unreadable {SETTINGS_PATH}: {e}")
            return
        for section, values in (saved or {}).items():
            if section in SPECS and isinstance(values, dict):
                for k, v in values.items():
                    try:
                        if k in SPECS[section]:
                            self.data[section][k] = _coerce2(f"{section}.{k}", v, SPECS[section][k])
                    except ValueError:
                        pass
        self.data["locate"]["live"] = False  # never resume with live localisation burning CPU
        self.data["locate"]["blur"] |= 1
        try:
            self.fiducials = self._clean_fiducials(saved.get("fiducials", []))
        except ValueError:
            self.fiducials = []

    def _save_settings(self):
        _atomic_write(SETTINGS_PATH, json.dumps({**self.data, "fiducials": self.fiducials}, ensure_ascii=False, indent=2))

    def _load_background(self):
        try:
            if not os.path.exists(BG_PATH):
                return
            img = cv2.imread(BG_PATH, cv2.IMREAD_COLOR)
            if img is not None:
                with open(BG_META_PATH, "r", encoding="utf-8") as f:
                    self._bg_meta = json.load(f)
                self._bg = img
        except Exception as e:
            print(f"[global] ignoring unreadable background: {e}")
            self._bg = self._bg_meta = None

    # ---- settings
    def settings_snapshot(self):
        with self.lock:
            return copy.deepcopy(self.data)

    def update_settings(self, patch):
        if not isinstance(patch, dict):
            raise ValueError("body must be a JSON object")
        with self.lock:
            new = copy.deepcopy(self.data)
            for section, values in patch.items():
                if section not in SPECS:
                    raise ValueError(f"unknown or read-only section: {section}")
                if not isinstance(values, dict):
                    raise ValueError(f"{section} must be an object")
                for key, value in values.items():
                    if key not in SPECS[section]:
                        raise ValueError(f"unknown setting: {section}.{key}")
                    new[section][key] = _coerce2(f"{section}.{key}", value, SPECS[section][key])
            lc = new["locate"]
            lc["blur"] |= 1
            if lc["min_area_pct"] > lc["max_area_pct"]:  # the field the user just moved wins
                if "min_area_pct" in patch.get("locate", {}):
                    lc["max_area_pct"] = lc["min_area_pct"]
                else:
                    lc["min_area_pct"] = lc["max_area_pct"]
            self.data = new
            self._save_settings()
            self._recompute()

    @staticmethod
    def _clean_fiducials(items):
        if not isinstance(items, list) or len(items) > 50:
            raise ValueError("fiducials 必须是最多 50 项的列表")
        out = []
        for i, f in enumerate(items):
            if not isinstance(f, dict):
                raise ValueError(f"第 {i + 1} 个基准点格式错误")
            name = str(f.get("name") or "").strip()[:32] or f"F{i + 1}"
            out.append({"name": name, "x": round(_finite(f.get("x"), f"{name}.x", 1e5), 4),
                        "y": round(_finite(f.get("y"), f"{name}.y", 1e5), 4)})
        return out

    def set_fiducials(self, items):
        with self.lock:
            self.fiducials = self._clean_fiducials(items)
            self._save_settings()
            self._recompute()

    # ---- camera access
    def _need_camera(self):
        if not self.present:
            raise Unavailable(self.cam.error or "全局相机未连接")
        if self.cam.switching or not self.cam.running:
            raise Unavailable("全局相机正在切换模式或未在运行")

    def _fresh_frame(self):
        """A frame captured after this call (not an old buffered one)."""
        self._need_camera()
        seq0, _ = self.cam.hub.get()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.5:
            seq, f = self.cam.hub.wait(seq0, 0.5)
            if f is not None and seq != seq0:
                return f
        raise Unavailable("全局相机没有输出新画面")

    def set_mode(self, w, h, fps):
        if not self.present:
            raise Unavailable(self.cam.error or "全局相机未连接")
        with self.mode_lock:
            self.cam.set_mode(w, h, fps)
        with self.lock:
            self._det = self._result = None

    def controls(self, patch=None):
        with self.ctl_lock:
            if patch is None:
                return self.cam.get_controls()
            if self.cam.switching:
                raise Unavailable("相机正在切换模式,请稍后再试")
            return self.cam.set_controls(patch)

    # ---- localisation
    def _recompute(self):
        """Rebuild the public result from the last detection (cheap; no new capture)."""
        with self.lock:
            det = self._det
            if det is None:
                self._result = None
                return
            self._result_t, self._result_size = det["t"], tuple(det["size"])
            if not det["found"]:
                self._result = {"found": False, "message": det["message"]}
                return
            w, h = det["size"]
            geom = self.cal.geometry(w, h)
            try:
                pub, ctx = locate.solve(det, geom, self.data["board"], self.data["locate"])
                pub["targets"] = locate.targets(ctx, self.data["board"], self.fiducials, geom)
            except Exception as e:
                self._result = {"found": False, "message": f"计算失败:{e}"}
                return
            self._result = pub

    def _locate_frame(self, frame):
        det = locate.detect(frame, self.settings_snapshot()["locate"], self._bg)
        with self.lock:
            self._det = det
            self._recompute()

    def locate_now(self):
        self._locate_frame(self._fresh_frame())

    def capture_background(self):
        self._need_camera()
        acc, seq, got, t0 = None, 0, 0, time.monotonic()
        while got < BG_FRAMES:
            if time.monotonic() - t0 > 8:
                raise Unavailable("采集背景超时:相机没有持续输出画面")
            s, f = self.cam.hub.wait(seq, 0.5)
            if f is None or s == seq:
                continue
            seq = s
            if acc is None:
                acc = np.zeros(f.shape, np.float32)
            elif f.shape != acc.shape:
                raise Unavailable("采集过程中分辨率发生变化,请重试")
            cv2.accumulate(f, acc)
            got += 1
        bg = np.clip(np.rint(acc / got), 0, 255).astype(np.uint8)
        meta = {"resolution": [bg.shape[1], bg.shape[0]], "saved_at": _now_iso()}
        cv2.imwrite(BG_PATH, bg)
        _atomic_write(BG_META_PATH, json.dumps(meta))
        self._bg, self._bg_meta = bg, meta

    def clear_background(self):
        self._bg = self._bg_meta = None
        for p in (BG_PATH, BG_META_PATH):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass

    def pick_color(self, x, y):
        frame = self._fresh_frame()
        h, w = frame.shape[:2]
        x, y = _finite(x, "x", 1e5), _finite(y, "y", 1e5)
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("点击位置超出图像范围")
        r = max(4, w // 160)
        x0, x1, y0, y1 = max(0, int(x) - r), min(w, int(x) + r + 1), max(0, int(y) - r), min(h, int(y) + r + 1)
        lo, hi = locate.pick_color_range(cv2.GaussianBlur(frame, (5, 5), 0)[y0:y1, x0:x1])
        with self.lock:
            self.data["locate"]["hsv_lo"], self.data["locate"]["hsv_hi"] = lo, hi
            self._save_settings()

    def calibrate(self, points, fit_distortion):
        self.cal.fit_and_save(points, fit_distortion, self.cam.width, self.cam.height)
        self._recompute()

    def clear_calibration(self):
        self.cal.clear()
        self._recompute()

    def mask_png(self):
        frame = self._fresh_frame()
        try:
            mask = locate.mask_for(frame, self.settings_snapshot()["locate"], self._bg)
        except ValueError as e:
            raise Unavailable(str(e))
        return cv2.imencode(".png", mask)[1].tobytes()

    def snapshot(self):
        _, frame = self.cam.hub.get()
        if frame is None:
            raise Unavailable("还没有可用的画面")
        os.makedirs(SNAP_DIR, exist_ok=True)
        h, w = frame.shape[:2]
        stem = f"global_{time.strftime('%Y%m%d_%H%M%S')}_{w}x{h}"
        name, n = stem + ".png", 1
        while os.path.exists(os.path.join(SNAP_DIR, name)):
            n += 1
            name = f"{stem}_{n}.png"
        path = os.path.join(SNAP_DIR, name)
        if not cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise RuntimeError("failed to write snapshot")
        return {"ok": True, "filename": name, "path": f"snapshots/{name}", "url": f"/snapshots/{name}",
                "bytes": os.path.getsize(path)}

    # ---- state
    def state(self):
        self._last_poll = time.monotonic()
        c = self.cam.status()
        c["fps_view"] = round(self.meter.fps, 1)
        with self.lock:
            d = copy.deepcopy(self.data)
            res = copy.deepcopy(self._result)
            res_t = self._result_t
            fids = copy.deepcopy(self.fiducials)
        if res is None:
            result = {"found": False, "age_s": None, "message": "尚未定位"}
        else:
            result = dict(res)
            result["age_s"] = round(time.monotonic() - res_t, 1)
        meta = self._bg_meta
        bg = {"has": self._bg is not None, "applies": False, "resolution": None, "saved_at": None}
        if self._bg is not None:
            bg.update(resolution=meta["resolution"], saved_at=meta["saved_at"],
                      applies=meta["resolution"] == [self.cam.width, self.cam.height])
        return {"present": self.present, "camera": c, "stream": d["stream"], "overlay": d["overlay"],
                "locate": d["locate"], "background": bg, "calibration": self.cal.info(self.cam.width, self.cam.height),
                "board": d["board"], "fiducials": fids, "result": result}

    # ---- view thread
    def _run(self):
        last_seq, last_out, last_preview, last_live = 0, 0.0, 0.0, 0.0
        while True:
            seq, frame = self.cam.hub.wait(last_seq, 0.5)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            try:
                now = time.monotonic()
                st = self.settings_snapshot()
                if st["locate"]["live"] and now - self._last_poll < LIVE_IDLE_S and now - last_live >= LIVE_INTERVAL:
                    last_live = now
                    self._locate_frame(frame)
                full, small = self._clients > 0, self._preview_clients > 0
                if not (full or small):
                    self.meter.reset()
                    continue
                want_full = full and now - last_out >= 0.9 / st["stream"]["max_fps"]
                want_small = small and now - last_preview >= 0.9 / PREVIEW_FPS
                if not (want_full or want_small):
                    continue
                if want_full:
                    last_out = now
                if want_small:
                    last_preview = now
                h, w = frame.shape[:2]
                with self.lock:
                    res = self._result if self._result_size == (w, h) else None
                    age = (now - self._result_t) if res is not None else None
                    res = copy.deepcopy(res)
                ov = st["overlay"]
                if res is not None or ov["grid"] or ov["info"]:
                    out = _draw(frame.copy(), ov, res, age, st["locate"]["live"],
                                {"fps_cam": self.cam.meter.fps, "fps_view": self.meter.fps})
                else:
                    out = frame
                ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, st["stream"]["quality"]]) if want_full else (False, None)
                small_jpg = encode_preview(out) if want_small else None  # overlays are already drawn
                if ok:
                    self.jpegs.put(buf.tobytes())
                if small_jpg:
                    self.preview_jpegs.put(small_jpg)
                if ok or small_jpg:
                    self.meter.tick()
            except Exception as e:  # one bad frame must not stop the view
                print(f"[global] view error: {e!r}")


# --------------------------------------------------------------------------- routes

def make_blueprint(gs):
    bp = Blueprint("global_cam", __name__)

    def body():
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            raise ValueError("request body must be a JSON object")
        return d

    def state():
        return jsonify(gs.state())

    @bp.errorhandler(Unavailable)
    def _unavailable(e):
        return jsonify({"error": str(e)}), 503

    @bp.get("/global")
    def page():
        return send_from_directory(STATIC_DIR, "global.html")

    @bp.get("/stream_global.mjpg")
    def stream():
        wait_text = placeholder_jpeg("NO GLOBAL CAMERA" if not gs.present else "WAITING FOR CAMERA")
        preview = request.args.get("preview") == "1"

        def gen():
            gs.client(+1, preview)
            hub = gs.preview_jpegs if preview else gs.jpegs
            seq = 0
            try:
                while True:
                    seq, jpg = hub.wait(seq, 2.0)
                    if jpg is None:
                        jpg = wait_text  # keeps the connection alive and lets us notice a closed browser
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                           + b"\r\n\r\n" + jpg + b"\r\n")
            finally:
                gs.client(-1, preview)

        resp = Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        resp.headers["X-Accel-Buffering"] = "no"
        return resp

    @bp.get("/api/global/state")
    def api_state():
        return state()

    @bp.post("/api/global/settings")
    def api_settings():
        gs.update_settings(body())
        return state()

    @bp.post("/api/global/camera/mode")
    def api_mode():
        d = body()
        try:
            w, h, fps = int(d["width"]), int(d["height"]), int(d["fps"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("width, height and fps (integers) are required")
        gs.set_mode(w, h, fps)
        return state()

    @bp.get("/api/global/controls")
    def api_controls_get():
        return jsonify(gs.controls())

    @bp.post("/api/global/controls")
    def api_controls_set():
        d = body()
        try:
            return jsonify(gs.controls(d))
        except RuntimeError as e:
            if isinstance(e, Unavailable):
                raise
            return jsonify({"error": str(e)}), 500

    @bp.post("/api/global/locate")
    def api_locate():
        body()
        gs.locate_now()
        return state()

    @bp.post("/api/global/background")
    def api_background():
        body()
        gs.capture_background()
        return state()

    @bp.post("/api/global/background/clear")
    def api_background_clear():
        body()
        gs.clear_background()
        return state()

    @bp.post("/api/global/pick_color")
    def api_pick():
        d = body()
        gs.pick_color(d.get("x"), d.get("y"))
        return state()

    @bp.post("/api/global/calibration")
    def api_calibration():
        d = body()
        gs.calibrate(d.get("points"), d.get("fit_distortion", False))
        return state()

    @bp.post("/api/global/calibration/clear")
    def api_calibration_clear():
        body()
        gs.clear_calibration()
        return state()

    @bp.post("/api/global/fiducials")
    def api_fiducials():
        gs.set_fiducials(body().get("fiducials"))
        return state()

    @bp.post("/api/global/snapshot")
    def api_snapshot():
        body()
        return jsonify(gs.snapshot())

    @bp.get("/api/global/mask.png")
    def api_mask():
        return Response(gs.mask_png(), mimetype="image/png", headers={"Cache-Control": "no-store"})

    return bp
