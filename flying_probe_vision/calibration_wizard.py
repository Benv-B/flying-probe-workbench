"""Persistent, read-only-to-motion calibration capture wizard.

The motion service is only accessed with HTTP GET. This module never sends
motion commands or opens a serial port. Pixel points refer to a frozen image;
machine positions refer to the user's fixed temporary pointer.
"""
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

import locate
from settings import BASE_DIR

ORDER = [1, 2, 3, 4, 5, 6, 7, 0]
MOTION_URL = "http://127.0.0.1:8765"
STABLE_INTERVAL_S = 0.5
STABLE_TOLERANCE_MM = 0.01


class WizardError(Exception):
    def __init__(self, message, status=400, **details):
        super().__init__(message)
        self.status, self.details = status, details


def _now():
    return datetime.now(timezone.utc).isoformat()


def _pair(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise WizardError(f"{name} 必须是两个有限数字")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise WizardError(f"{name} 必须是两个有限数字")
    return [float(x) for x in value]


def _marker_id(value):
    if isinstance(value, bool) or not isinstance(value, int) or value not in ORDER:
        raise WizardError("id 必须是 0 到 7 的整数")
    return value


class MotionReader:
    """Fetch a token privately, then read status; deliberately no POST API."""
    def __init__(self):
        self._token = None
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get(self, path, headers=None, limit=65536):
        req = urllib.request.Request(MOTION_URL + path, headers=headers or {}, method="GET")
        with self._opener.open(req, timeout=3.0) as response:
            if response.geturl() != MOTION_URL + path:
                raise WizardError("运动服务返回了意外的重定向", 503)
            raw = response.read(limit + 1)
        if len(raw) > limit:
            raise WizardError("运动服务响应过大", 503)
        return raw.decode("utf-8")

    def __call__(self):
        with self._lock:
            try:
                for attempt in range(2):
                    if self._token is None:
                        page = self._get("/", limit=1024 * 1024)
                        match = re.search(r'\bconst\s+TOKEN\s*=\s*[\"\']([A-Za-z0-9_-]{24,256})[\"\']', page)
                        if not match:
                            raise WizardError("无法读取运动服务的认证信息", 503)
                        self._token = match.group(1)
                    try:
                        data = json.loads(self._get("/api/status", {"X-Token": self._token}))
                        if not isinstance(data, dict):
                            raise WizardError("运动服务状态格式错误", 503)
                        return data
                    except urllib.error.HTTPError as exc:
                        if exc.code in (401, 403) and attempt == 0:
                            self._token = None
                            continue
                        raise
            except WizardError:
                raise
            except (OSError, ValueError, urllib.error.URLError):
                raise WizardError("无法读取运动服务；请确认控制页面已连接", 503) from None
        raise WizardError("无法读取运动服务", 503)


class CalibrationWizard:
    def __init__(self, gs, state_path=None, reference_path=None, motion_reader=None):
        self.gs = gs
        self.state_path = state_path or os.path.join(BASE_DIR, "wizard_state.json")
        self.reference_path = reference_path or os.path.join(os.path.dirname(self.state_path), "wizard_reference.png")
        self.motion_reader = motion_reader if motion_reader is not None else MotionReader()
        self.lock = threading.RLock()
        self.data = {"version": 1, "revision": 0, "reference": None, "samples": [],
                     "center_px": None, "fit": None, "validation": None,
                     "installed_fingerprint": None, "camera_changed": False,
                     "camera_change_details": None}
        self._monitor_time = 0.0
        self._monitor_status = {"status": "unknown", "median_shift_px": None,
                                "visible_ids": [], "message": "尚未检查相机位置"}
        self.load_error = None
        try:
            with open(self.state_path, "r", encoding="utf-8") as source:
                loaded = json.load(source)
            self._check_loaded(loaded)
            self.data.update(loaded)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, WizardError) as exc:
            self.load_error = f"标定进度文件无法读取，请保留文件后检查：{exc}"

    @staticmethod
    def _check_loaded(data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("不支持的进度文件版本")
        revision = data.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("revision 无效")
        reference = data.get("reference")
        if reference is not None:
            width, height = _pair(reference["resolution"], "resolution")
            if min(width, height) <= 0 or width != int(width) or height != int(height):
                raise ValueError("参考图分辨率无效")
            markers = reference["markers"]
            if len(markers) != 8 or {_marker_id(m["id"]) for m in markers} != set(ORDER):
                raise ValueError("参考图必须包含全部八个标签")
            for marker in markers:
                index = marker["target_corner_index"]
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index <= 3:
                    raise ValueError("标签角索引无效")
                _pair(marker["px"], "px")
                if len(marker["corners_px"]) != 4:
                    raise ValueError("标签四角无效")
                for corner in marker["corners_px"]:
                    _pair(corner, "corner")
        samples = data.get("samples", [])
        if not isinstance(samples, list) or len(samples) > 8:
            raise ValueError("采点列表无效")
        ids = [_marker_id(sample["id"]) for sample in samples]
        if len(set(ids)) != len(ids) or (samples and reference is None):
            raise ValueError("采点重复或没有参考图")
        for sample in samples:
            _pair(sample["xy"], "xy")
        if data.get("center_px") is not None:
            _pair(data["center_px"], "center_px")

    def _ensure_loaded(self):
        if self.load_error:
            raise WizardError(self.load_error, 503)

    def _check_revision(self, revision, force_camera=False):
        self._ensure_loaded()
        # A detected move can itself advance revision and invalidate a fit.
        # Do this before accepting a mutating request, never halfway through it.
        self._check_camera(force=force_camera)
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise WizardError("必须提供整数 revision，请刷新页面")
        if revision != self.data["revision"]:
            raise WizardError("进度已变化，请刷新后重试", 409, revision=self.data["revision"])

    def _resolution(self):
        return [int(self.gs.cam.width or 0), int(self.gs.cam.height or 0)]

    def _require_reference(self, allow_changed=False):
        reference = self.data["reference"]
        if reference is None:
            raise WizardError("请先拍摄能看清全部八个标签的参考图")
        if not allow_changed and reference["resolution"] != self._resolution():
            raise WizardError("相机分辨率已改变，请重新拍摄参考图", 409)
        if not allow_changed and self.data.get("camera_changed"):
            raise WizardError("检测到相机或标签位置变化，请先重新拍摄参考图；已有机器坐标会保留", 409)
        return reference

    def _fingerprint(self):
        data = getattr(self.gs.cal, "data", None)
        if not isinstance(data, dict) or not all(key in data for key in ("H", "k1", "resolution")):
            return None
        payload = {key: data[key] for key in ("H", "k1", "resolution")}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def _fit_valid(self):
        return bool(self.data["fit"] and self.data["installed_fingerprint"]
                    and not self.data.get("camera_changed")
                    and self.data["installed_fingerprint"] == self._fingerprint()
                    and self.data["reference"]
                    and self.data["reference"]["resolution"] == self._resolution())

    def _reference_after_samples(self):
        reference = self.data["reference"]
        if not reference:
            return False
        try:
            captured = datetime.fromisoformat(reference["captured_at"].replace("Z", "+00:00"))
            return all(captured >= datetime.fromisoformat(sample["recorded_at"].replace("Z", "+00:00"))
                       for sample in self.data["samples"])
        except (KeyError, TypeError, ValueError):
            return False

    def _check_camera(self, force=False):
        """Latch observed motion; occlusion alone cannot invalidate calibration."""
        if self.data.get("camera_changed"):
            self._monitor_status = self.data.get("camera_change_details") or {
                "status": "changed", "median_shift_px": None, "visible_ids": [],
                "message": "相机位置已变化，请重新拍摄参考图"}
            return
        reference = self.data["reference"]
        if reference is None:
            return
        now = time.monotonic()
        if not force and now - self._monitor_time < 2.0:
            return
        self._monitor_time = now
        if reference["resolution"] != self._resolution():
            monitor = {"status": "changed", "median_shift_px": None, "visible_ids": [],
                       "message": "相机分辨率已改变，请重新拍摄参考图；已采机器坐标保留"}
        else:
            try:
                frame = self.gs._fresh_frame()
                if frame is None or list(reversed(frame.shape[:2])) != reference["resolution"]:
                    raise ValueError("camera frame unavailable")
                dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
                params = cv2.aruco.DetectorParameters()
                params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(frame)
                current, duplicate = {}, set()
                for raw_id, polygon in zip([] if ids is None else ids.ravel(), corners):
                    mid = int(raw_id)
                    if mid in current:
                        duplicate.add(mid)
                    current[mid] = np.asarray(polygon, dtype=float).reshape(4, 2).mean(axis=0)
                previous = {marker["id"]: np.asarray(marker["corners_px"], dtype=float).mean(axis=0)
                            for marker in reference["markers"]}
                visible = sorted(set(current).intersection(previous).difference(duplicate))
                if len(visible) < 3:
                    monitor = {"status": "unknown", "median_shift_px": None, "visible_ids": visible,
                               "message": "能看到的标签不足三个，暂无法检查相机是否移动"}
                else:
                    shifts = np.array([np.linalg.norm(current[mid] - previous[mid]) for mid in visible])
                    median = float(np.median(shifts))
                    changed = median > 3.0 and int(np.count_nonzero(shifts > 3.0)) > len(visible) // 2
                    monitor = {"status": "changed" if changed else "stable", "median_shift_px": round(median, 3),
                               "visible_ids": visible, "message": "相机或多张标签位置已变化，请重新拍摄参考图；已采机器坐标保留"
                               if changed else "可见标签位置与参考图一致"}
            except Exception:
                monitor = {"status": "unknown", "median_shift_px": None, "visible_ids": [],
                           "message": "暂时无法检查相机位置，请确认相机画面正常"}
        self._monitor_status = monitor
        if monitor["status"] == "changed":
            data = copy.deepcopy(self.data)
            data["camera_changed"], data["camera_change_details"] = True, monitor
            self._commit(data, invalidate_fit=True)

    def state(self, check_camera=True):
        with self.lock:
            self._ensure_loaded()
            if check_camera:
                self._check_camera()
            result = {key: copy.deepcopy(self.data[key]) for key in
                      ("revision", "reference", "samples", "center_px", "fit", "validation")}
            result["order"] = list(ORDER)
            done = {sample["id"] for sample in result["samples"]}
            result["current_id"] = next((mid for mid in ORDER if mid not in done), None)
            result["camera_resolution"] = self._resolution()
            result["camera_monitor"] = copy.deepcopy(self._monitor_status)
            if result["reference"]:
                result["reference"]["url"] = "/api/global/wizard/reference.png"
            result["reference_applies"] = bool(result["reference"] and not self.data.get("camera_changed")
                                                and result["reference"]["resolution"] == self._resolution())
            result["fit_valid"] = self._fit_valid()
            result["reference_after_samples"] = self._reference_after_samples()
            if not result["fit_valid"]:
                result["fit"] = result["validation"] = None
            return result

    def _mapping_status(self):
        validation = self.data.get("validation")
        error = validation.get("error_mm") if isinstance(validation, dict) else None
        if isinstance(error, bool) or not isinstance(error, (int, float)) or not math.isfinite(error) or error < 0:
            error = None
        refreshable = {sample["id"] for sample in self.data["samples"]} == set(ORDER)
        if self.data.get("camera_changed"):
            reason = ("相机位置已变化；标签没动过的话，露出 8 张码后点“重新识别标定码”" if refreshable
                      else "相机或标签位置已变化，请重新拍图、计算标定并完成独立检查")
        elif not self._fit_valid():
            reason = ("当前没有有效标定；露出 8 张码后点“重新识别标定码”" if refreshable
                      else "当前没有有效标定，请先完成标定向导")
        elif error is None:
            reason = "当前标定还没有验收结果，请在“全局标定”里重新点“计算标定”"
        elif error > 2.0:
            reason = ("8 张码的拟合误差超过 2 mm，请检查标签是否被遮挡或移动过" if validation.get("method") == "tag_residual"
                      else "独立检查误差超过 2 mm，请重新检查标定")
        elif self._monitor_status.get("status") != "stable":
            reason = self._monitor_status.get("message") or "暂时无法确认相机位置，请露出至少三个标签"
        else:
            reason = ""
        return {"ready": not bool(reason), "reason": reason, "revision": self.data["revision"],
                "resolution": self._resolution(), "validation_mm": error, "refreshable": refreshable,
                "camera_monitor": copy.deepcopy(self._monitor_status)}

    def mapping_state(self):
        """Read readiness without exposing calibration internals or moving anything."""
        with self.lock:
            self._ensure_loaded()
            self._check_camera()
            return self._mapping_status()

    def map_pixel(self, px, resolution, revision):
        """Return fixed-pointer machine XY only after a fresh camera-position check."""
        with self.lock:
            self._check_revision(revision, force_camera=True)
            px = _pair(px, "像素坐标")
            supplied_resolution = _pair(resolution, "图像分辨率")
            if any(value <= 0 or value != int(value) for value in supplied_resolution):
                raise WizardError("图像分辨率必须是两个正整数")
            actual_resolution = self._resolution()
            if supplied_resolution != actual_resolution:
                raise WizardError("点击图像的分辨率与当前相机不一致，请刷新预览", 409)
            width, height = actual_resolution
            if not (0 <= px[0] < width and 0 <= px[1] < height):
                raise WizardError("像素坐标超出当前图像范围")
            readiness = self._mapping_status()
            if not readiness["ready"]:
                raise WizardError(readiness["reason"], 409, revision=self.data["revision"])
            fingerprint = self._fingerprint()
            calibration = copy.deepcopy(self.gs.cal.data)
            try:
                geometry = locate.Geometry(calibration["H"], calibration["k1"], width, height)
                xy = geometry.px2mm([px])[0].tolist()
            except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
                raise WizardError("当前标定无法换算该像素，请重新检查标定", 409) from None
            if not all(math.isfinite(value) for value in xy):
                raise WizardError("像素换算结果无效，请选择有效工作区内的位置")
            if fingerprint != self._fingerprint() or not self._fit_valid():
                raise WizardError("换算期间标定发生变化，请刷新后重试", 409, revision=self.data["revision"])
            return {"ok": True, "xy": xy, "px": px, "resolution": actual_resolution,
                    "revision": self.data["revision"]}

    def _save(self, data):
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
        temporary = self.state_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as destination:
            json.dump(data, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, self.state_path)

    def _commit(self, data, invalidate_fit=False):
        if invalidate_fit:
            fingerprint = self.data.get("installed_fingerprint")
            if fingerprint and fingerprint == self._fingerprint():
                self.gs.clear_calibration()
            data["fit"] = data["validation"] = data["installed_fingerprint"] = None
        data["revision"] = self.data["revision"] + 1
        self._save(data)
        self.data = data
        return self.state(check_camera=False)

    def machine(self):
        try:
            status = self.motion_reader()
        except WizardError:
            raise
        except Exception:
            raise WizardError("无法读取运动状态", 503) from None
        if not isinstance(status, dict):
            raise WizardError("运动状态格式错误", 503)
        # Do not relay arbitrary fields, authentication data or HTML to clients.
        keys = ("connected", "state", "x", "y", "homed", "homing", "target", "msg", "limits", "pn")
        return {key: copy.deepcopy(status.get(key)) for key in keys}

    @staticmethod
    def _stationary(status):
        if status.get("connected") is not True:
            raise WizardError("运动控制器未连接", 503)
        if status.get("homed") is not True or status.get("homing"):
            raise WizardError("请先在运动控制页面完成回零")
        if status.get("state") != "Idle" or status.get("target") is not None:
            raise WizardError("机头尚未停稳，请等待停止后再采集")
        return _pair([status.get("x"), status.get("y")], "机器坐标")

    def _stable_position(self):
        before = self.machine()
        first = self._stationary(before)
        time.sleep(STABLE_INTERVAL_S)
        after = self.machine()
        second = self._stationary(after)
        if math.dist(first, second) > STABLE_TOLERANCE_MM + 1e-9:
            raise WizardError("两次机器读数相差超过 0.01 mm，请停稳后重试")
        return second, before, after

    def reference(self, revision):
        with self.lock:
            self._check_revision(revision)
            try:
                frame = self.gs._fresh_frame()
            except Exception:
                raise WizardError("无法取得全局相机的新画面", 503) from None
            if frame is None or frame.ndim not in (2, 3):
                raise WizardError("全局相机画面无效", 503)
            height, width = frame.shape[:2]
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(frame)
            found = {}
            for raw_id, raw_corners in zip([] if ids is None else ids.ravel(), corners):
                mid = int(raw_id)
                if mid not in ORDER:
                    continue
                if mid in found:
                    raise WizardError(f"参考图中 ID {mid} 重复，请确保每个编号只有一张")
                found[mid] = np.asarray(raw_corners, dtype=float).reshape(4, 2)
            missing = [mid for mid in ORDER if mid not in found]
            if missing:
                raise WizardError("未识别到标签：" + ", ".join(map(str, missing)), missingIDs=missing)
            previous = {marker["id"]: marker for marker in (self.data["reference"] or {}).get("markers", [])}
            markers = []
            for mid in ORDER:
                polygon = found[mid]
                index = previous[mid]["target_corner_index"] if mid in previous else int(np.argmin(polygon.sum(axis=1)))
                markers.append({"id": mid, "corners_px": np.round(polygon, 4).tolist(),
                                "target_corner_index": index, "px": np.round(polygon[index], 4).tolist()})
            if [width, height] != self._resolution():
                raise WizardError("拍照期间分辨率发生变化，请重试", 409)
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise WizardError("参考图编码失败", 503)
            raw = encoded.tobytes()
            os.makedirs(os.path.dirname(os.path.abspath(self.reference_path)), exist_ok=True)
            temporary = self.reference_path + ".tmp"
            with open(temporary, "wb") as destination:
                destination.write(raw)
                destination.flush()
                os.fsync(destination.fileno())
            # Keep the prior image if committing the corresponding state fails.
            old_image = None
            if os.path.exists(self.reference_path):
                with open(self.reference_path, "rb") as source:
                    old_image = source.read()
            os.replace(temporary, self.reference_path)
            data = copy.deepcopy(self.data)
            data["reference"] = {"resolution": [width, height], "captured_at": _now(),
                                 "sha256": hashlib.sha256(raw).hexdigest(), "markers": markers}
            data["center_px"] = None
            data["camera_changed"], data["camera_change_details"] = False, None
            try:
                result = self._commit(data, invalidate_fit=True)
                self._monitor_time = time.monotonic()
                self._monitor_status = {"status": "stable", "median_shift_px": 0.0,
                                        "visible_ids": sorted(ORDER), "message": "已更新参考图"}
                result["camera_monitor"] = copy.deepcopy(self._monitor_status)
                return result
            except Exception:
                if old_image is not None:
                    with open(temporary, "wb") as destination:
                        destination.write(old_image)
                    os.replace(temporary, self.reference_path)
                else:
                    os.remove(self.reference_path)
                raise

    def reference_png(self):
        with self.lock:
            self._ensure_loaded()
            if self.data["reference"] is None:
                raise WizardError("尚未保存参考图", 404)
            try:
                with open(self.reference_path, "rb") as source:
                    raw = source.read()
            except OSError:
                raise WizardError("参考图文件不存在，请重新拍摄", 404) from None
            expected = self.data["reference"].get("sha256")
            if expected and hashlib.sha256(raw).hexdigest() != expected:
                raise WizardError("参考图与进度文件不一致，请重新拍摄", 409)
            return raw

    def capture(self, mid, revision, replace=False):
        with self.lock:
            self._check_revision(revision)
            mid = _marker_id(mid)
            if not isinstance(replace, bool):
                raise WizardError("replace 必须是布尔值")
            # XY still refers to the same physical label corner if the camera
            # moved. Collect it now, then refresh the image once all points are
            # captured; the fixed labels and pointer must not have moved.
            reference = self._require_reference(allow_changed=True)
            existing = next((sample for sample in self.data["samples"] if sample["id"] == mid), None)
            if existing is not None and not replace:
                raise WizardError("此点已经采集；重采时请明确确认替换", 409)
            if existing is None and mid != self.state(check_camera=False)["current_id"]:
                raise WizardError("请按页面提示的顺序采点", 409)
            xy, before, after = self._stable_position()
            self._require_reference(allow_changed=True)
            marker = next(marker for marker in reference["markers"] if marker["id"] == mid)
            sample = {"id": mid, "xy": xy, "recorded_at": _now(),
                      "target_corner_index": marker["target_corner_index"],
                      "motion_before": before, "motion_after": after}
            data = copy.deepcopy(self.data)
            data["samples"] = [item for item in data["samples"] if item["id"] != mid] + [sample]
            data["samples"].sort(key=lambda item: ORDER.index(item["id"]))
            return self._commit(data, invalidate_fit=True)

    def undo(self, mid, revision):
        with self.lock:
            self._check_revision(revision)
            mid = _marker_id(mid)
            if not any(sample["id"] == mid for sample in self.data["samples"]):
                raise WizardError("此点尚未采集，无法撤销", 409)
            data = copy.deepcopy(self.data)
            data["samples"] = [sample for sample in data["samples"] if sample["id"] != mid]
            return self._commit(data, invalidate_fit=True)

    def fit(self, revision, fit_distortion=True):
        with self.lock:
            self._check_revision(revision)
            reference = self._require_reference()
            if not isinstance(fit_distortion, bool):
                raise WizardError("fit_distortion 必须是布尔值")
            samples = {sample["id"]: sample for sample in self.data["samples"]}
            if set(samples) != set(ORDER):
                raise WizardError("请先完成全部八个标签的采点")
            if not self._reference_after_samples():
                raise WizardError("采点后请先移开机头，重新拍图识别全部八张码，再计算标定", 409)
            points = [{"px": marker["px"], "mm": samples[marker["id"]]["xy"]} for marker in reference["markers"]]
            self.gs.calibrate(points, fit_distortion)
            data = copy.deepcopy(self.data)
            data["fit"] = copy.deepcopy(self.gs.cal.info(*reference["resolution"]))
            data["fit"]["fitted_at"] = _now()
            data["fit_distortion"] = fit_distortion
            data["installed_fingerprint"] = self._fingerprint()
            # Accepted on the largest fit residual over the eight tags. The manual centre
            # check stays available, but nobody can be asked to judge a needle tip by eye.
            data["validation"] = {"method": "tag_residual", "error_mm": data["fit"]["max_err_mm"],
                                  "checked_at": _now()}
            return self._commit(data)

    def refresh(self):
        """The camera moved, the tags did not: re-detect them and refit from their saved machine XY.

        Nothing is jogged; like any fit it is accepted on the largest residual over the eight tags.
        """
        with self.lock:
            self._ensure_loaded()
            if {sample["id"] for sample in self.data["samples"]} != set(ORDER):
                raise WizardError("还没有全部八个标签的机械坐标，请先在“全局标定”里采点", 409)
            self._check_camera(force=True)  # latch a pending change now, so the revision below stays current
            self.reference(self.data["revision"])
            return self.fit(self.data["revision"], self.data.get("fit_distortion", True))

    def center(self, px, revision):
        with self.lock:
            self._check_revision(revision)
            reference = self._require_reference()
            px = _pair(px, "十字像素坐标")
            width, height = reference["resolution"]
            if not (0 <= px[0] < width and 0 <= px[1] < height):
                raise WizardError("十字像素坐标超出参考图范围")
            data = copy.deepcopy(self.data)
            data["center_px"] = px  # choosing a point for the optional check keeps the mapping usable
            return self._commit(data)

    def validate(self, revision):
        with self.lock:
            self._check_revision(revision)
            reference = self._require_reference()
            if not self._fit_valid():
                raise WizardError("请先使用当前全部采点重新计算标定")
            if self.data["center_px"] is None:
                raise WizardError("请先在参考图中选择中心十字交点")
            fingerprint = self._fingerprint()
            calibration = copy.deepcopy(self.gs.cal.data)
            xy, before, after = self._stable_position()
            if fingerprint != self._fingerprint() or not self._fit_valid():
                raise WizardError("验证期间标定发生变化，请重新验证", 409)
            geometry = locate.Geometry(calibration["H"], calibration["k1"], *reference["resolution"])
            predicted = geometry.px2mm([self.data["center_px"]])[0].tolist()
            if not all(math.isfinite(value) for value in predicted):
                raise WizardError("中心十字换算结果无效，请检查标定点")
            data = copy.deepcopy(self.data)
            data["validation"] = {"predicted_xy": predicted, "actual_xy": xy,
                                  "error_mm": math.dist(predicted, xy), "checked_at": _now(),
                                  "motion_before": before, "motion_after": after}
            return self._commit(data)


def make_blueprint(gs, state_path=None, reference_path=None, motion_reader=None):
    """Create routes; optional paths/reader let tests use isolated fake hardware."""
    wizard = CalibrationWizard(gs, state_path, reference_path, motion_reader)
    bp = Blueprint("calibration_wizard", __name__)
    bp.wizard = wizard

    @bp.errorhandler(WizardError)
    def wizard_error(exc):
        return jsonify({"error": str(exc), **exc.details}), exc.status

    @bp.errorhandler(ValueError)
    def value_error(exc):
        return jsonify({"error": str(exc)}), 400

    @bp.errorhandler(OSError)
    def io_error(exc):
        return jsonify({"error": "无法读写标定进度文件，请检查存储空间和权限"}), 503

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise WizardError("请求必须是 JSON 对象")
        return data

    @bp.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @bp.get("/api/global/wizard/state")
    def state_route():
        return jsonify(wizard.state())

    @bp.get("/api/global/wizard/machine")
    def machine_route():
        return jsonify(wizard.machine())

    @bp.get("/api/global/wizard/mapping-state")
    def mapping_state_route():
        return jsonify(wizard.mapping_state())

    @bp.post("/api/global/wizard/map")
    def map_route():
        data = body()
        return jsonify(wizard.map_pixel(data.get("px"), data.get("resolution"), data.get("revision")))

    @bp.get("/api/global/wizard/reference.png")
    def image_route():
        return Response(wizard.reference_png(), mimetype="image/png")

    @bp.post("/api/global/wizard/reference")
    def reference_route():
        data = body()
        return jsonify(wizard.reference(data.get("revision")))

    @bp.post("/api/global/wizard/capture")
    def capture_route():
        data = body()
        return jsonify(wizard.capture(data.get("id"), data.get("revision"), data.get("replace", False)))

    @bp.post("/api/global/wizard/undo")
    def undo_route():
        data = body()
        return jsonify(wizard.undo(data.get("id"), data.get("revision")))

    @bp.post("/api/global/wizard/fit")
    def fit_route():
        data = body()
        return jsonify(wizard.fit(data.get("revision"), data.get("fit_distortion", True)))

    @bp.post("/api/global/wizard/refresh")
    def refresh_route():
        body()
        return jsonify(wizard.refresh())

    @bp.post("/api/global/wizard/center")
    def center_route():
        data = body()
        return jsonify(wizard.center(data.get("px"), data.get("revision")))

    @bp.post("/api/global/wizard/validate")
    def validate_route():
        return jsonify(wizard.validate(body().get("revision")))

    return bp
