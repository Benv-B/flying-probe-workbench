"""Runtime settings (validated + clamped) and calibration.json persistence."""
import copy
import json
import math
import os
import threading
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(BASE_DIR, "calibration.json")
SNAP_DIR = os.path.join(BASE_DIR, "snapshots")

DEFAULTS = {
    "overlay": {"crosshair": True, "grid": False, "grid_step": 80, "info": True},
    "vision": {
        "enabled": False, "mode": "contour", "auto_threshold": False, "threshold": 128,
        "invert": False, "min_area": 300, "max_area": 20000, "min_circularity": 0.6,
        "hough_param2": 30, "search_radius": 250, "lock_px": 2.0, "show_mask": False,
    },
    "stream": {"max_fps": 30, "quality": 80},
}

# key -> ("bool",) | ("int", lo, hi) | ("float", lo, hi) | ("enum", (values...))
SPECS = {
    "overlay": {
        "crosshair": ("bool",), "grid": ("bool",), "info": ("bool",),
        "grid_step": ("int", 20, 400),
    },
    "vision": {
        "enabled": ("bool",), "auto_threshold": ("bool",), "invert": ("bool",), "show_mask": ("bool",),
        "mode": ("enum", ("contour", "hough")),
        "threshold": ("int", 0, 255),
        "min_area": ("int", 1, 500000), "max_area": ("int", 1, 500000),
        "min_circularity": ("float", 0.0, 1.0),
        "hough_param2": ("int", 5, 100),
        "search_radius": ("int", 10, 1000),
        "lock_px": ("float", 0.5, 10.0),
    },
    "stream": {"max_fps": ("int", 1, 120), "quality": ("int", 30, 100)},
}


def _coerce(name, value, spec):
    kind = spec[0]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true/false")
        return value
    if kind == "enum":
        if value not in spec[1]:
            raise ValueError(f"{name} must be one of {list(spec[1])}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    value = min(max(value, spec[1]), spec[2])
    return int(round(value)) if kind == "int" else float(value)


class Settings:
    """Thread-safe overlay / vision / stream settings."""

    def __init__(self):
        self._lock = threading.RLock()
        self._data = copy.deepcopy(DEFAULTS)

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._data)

    def update(self, patch):
        if not isinstance(patch, dict):
            raise ValueError("body must be a JSON object")
        with self._lock:
            new = copy.deepcopy(self._data)
            for section, values in patch.items():
                if section not in SPECS:
                    raise ValueError(f"unknown section: {section}")
                if not isinstance(values, dict):
                    raise ValueError(f"{section} must be an object")
                for key, value in values.items():
                    if key == "result" and section == "vision":
                        continue  # read-only
                    if key not in SPECS[section]:
                        raise ValueError(f"unknown setting: {section}.{key}")
                    new[section][key] = _coerce(f"{section}.{key}", value, SPECS[section][key])
            v = new["vision"]
            if v["min_area"] > v["max_area"]:  # keep min <= max; the field the user just moved wins
                if "min_area" in patch.get("vision", {}):
                    v["max_area"] = v["min_area"]
                else:
                    v["min_area"] = v["max_area"]
            self._data = new
            return copy.deepcopy(new)


class Calibration:
    """mm/pixel calibration stored in calibration.json (valid only for the resolution it was made at)."""

    def __init__(self, path=CALIB_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._saved = None
        self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if float(data["mm_per_pixel"]) > 0 and len(data["resolution"]) == 2:
                self._saved = data
        except FileNotFoundError:
            pass
        except Exception as e:  # corrupt file: ignore, will be overwritten on next save
            print(f"[calibration] ignoring unreadable {self.path}: {e}")

    def saved(self):
        with self._lock:
            return copy.deepcopy(self._saved)

    def mm_per_pixel_for(self, width, height):
        """mm/pixel if a calibration exists for exactly this resolution, else None."""
        with self._lock:
            s = self._saved
            if s and [int(s["resolution"][0]), int(s["resolution"][1])] == [int(width), int(height)]:
                return float(s["mm_per_pixel"])
        return None

    def info(self, width, height):
        with self._lock:
            s = copy.deepcopy(self._saved)
        return {
            "mm_per_pixel": s["mm_per_pixel"] if s else None,
            "applies": self.mm_per_pixel_for(width, height) is not None,
            "saved": s,
        }

    def save(self, pixel_distance, real_distance_mm, points, resolution):
        for name, v in (("pixel_distance", pixel_distance), ("real_distance_mm", real_distance_mm)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a positive number")
        pts = None
        if points is not None:
            try:
                pts = [[float(p[0]), float(p[1])] for p in points][:2]
            except (TypeError, ValueError, IndexError):
                raise ValueError("points must be [[x1,y1],[x2,y2]]")
        data = {
            "mm_per_pixel": float(real_distance_mm) / float(pixel_distance),
            "resolution": [int(resolution[0]), int(resolution[1])],
            "pixel_distance": float(pixel_distance),
            "real_distance_mm": float(real_distance_mm),
            "points": pts,
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        tmp = self.path + ".tmp"
        with self._lock:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
            self._saved = data
        return data
