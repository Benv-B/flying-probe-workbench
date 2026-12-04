"""Same-origin, allow-listed motion bridge for the combined vision workbench.

The existing loopback HTTP motion service remains the sole serial-port owner.
This module never retries a POST and never accepts a caller-provided URL or G-code.
"""
import json
import math
import secrets
import threading

from flask import Blueprint, jsonify, request

from head_centering import CenterError, MotionHTTP, checked_status, require
from needle import Needle


class Workbench:
    def __init__(self, controller, motion=None, needle=None):
        self.controller = controller
        self.motion = motion or MotionHTTP()
        self.needle = needle or Needle()
        controller.clear_needle = self.needle.clear  # head operations raise the needle before their first move
        self.token = secrets.token_urlsafe(32)
        self.dispatch_lock = threading.Lock()

    def _connect(self):
        if self.motion.token is None:
            self.motion.connect()

    def _get(self, path):
        self._connect()
        result = json.loads(self.motion._request(path))
        require(isinstance(result, dict), "运动服务返回无效数据", 503)
        return result

    def state(self):
        try:
            motion = self._get("/api/status")
        except Exception:
            # Retry authentication on the next read, never replay an action.
            self.motion.token = None
            motion = {"connected": False, "homed": False, "state": "Offline",
                      "x": None, "y": None, "target": None,
                      "error": "运动服务未连接", "msg": "运动服务未连接，请检查服务与 USB 连接。"}
        if motion.get("connected") is True:
            try:
                targeting = self._get("/api/camera/status")
            except Exception:
                targeting = {"ready": False, "reason": "全局相机坐标转换服务暂不可用",
                             "revision": None, "resolution": None}
        else:
            targeting = {"ready": False, "reason": "请先连接运动服务",
                         "revision": None, "resolution": None}
        with self.controller.lock:
            head_busy = bool(self.controller.state["busy"] or self.controller.stopping)
        return {"ok": True, "token": self.token, "motion": motion,
                "global_targeting": targeting, "head_busy": head_busy, "needle": self.needle.state()}

    @staticmethod
    def _number(value, label):
        require(type(value) in (int, float) and math.isfinite(value), label+"必须是有限数字", 400)
        return float(value)

    @staticmethod
    def _keys(data, permitted, required=()):
        require(set(data) <= set(permitted) and set(required) <= set(data), "请求参数无效", 400)

    def _feed(self, data, status, default=1500):
        feed = self._number(data.get("f", default), "速度")
        configured = status.get("feed") or {}
        lo = max(300.0, self._number(configured.get("min", 300), "最低速度"))
        hi = min(6000.0, self._number(configured.get("max", 6000), "最高速度"))
        require(lo <= feed <= hi, "速度超出允许范围", 400)
        return feed

    def _limits(self, status):
        values = status.get("limits", [1, 299, 1, 299])
        require(isinstance(values, list) and len(values) == 4, "运动范围尚未确认", 503)
        values = [self._number(v, "运动范围") for v in values]
        bounds = [max(1, values[0]), min(299, values[1]), max(1, values[2]), min(299, values[3])]
        require(bounds[0] <= bounds[1] and bounds[2] <= bounds[3], "运动范围无效", 503)
        return bounds

    def _within(self, xy, status):
        lo_x, hi_x, lo_y, hi_y = self._limits(status)
        require(lo_x <= xy[0] <= hi_x and lo_y <= xy[1] <= hi_y,
                "目标超出机器范围；请指定范围内的 X、Y 坐标", 400)

    def _payload(self, action, data, status):
        if action in ("home", "unlock"):
            self._keys(data, ())
            require(status.get("connected") is True, "运动机构未连接")
            require(not status.get("initializing") and not status.get("homing"), "机器正在初始化或回零")
            require(status.get("state") in ("Idle", "Alarm") and status.get("target") is None,
                    "请先等机头停稳")
            return "/api/"+action, {}
        xy = checked_status(status)
        if action == "move":
            self._keys(data, ("x", "y", "f"), ("x", "y"))
            target = [self._number(data["x"], "X"), self._number(data["y"], "Y")]
            self._within(target, status)
            return "/api/move", {"x": target[0], "y": target[1], "f": self._feed(data, status)}
        if action == "nudge":
            self._keys(data, ("dx", "dy", "f"), ("dx", "dy"))
            delta = [self._number(data["dx"], "X 增量"), self._number(data["dy"], "Y 增量")]
            require(all(abs(v) <= 50 for v in delta) and any(v != 0 for v in delta), "微动量应为非零且每轴不超过 50 mm", 400)
            lo_x, hi_x, lo_y, hi_y = self._limits(status)
            target = []
            for i, (lo, hi) in enumerate(((lo_x, hi_x), (lo_y, hi_y))):
                current, wanted = float(xy[i]), float(xy[i])+delta[i]
                # Homing leaves the head at (0, 300), 1 mm outside the range on both axes.
                # From there an axis that stays put or moves inwards goes to the nearest
                # limit; an outward jog is still rejected below.
                inward = (current < lo and delta[i] >= 0) or (current > hi and delta[i] <= 0)
                target.append(min(max(wanted, lo), hi) if inward else wanted)
            self._within(target, status)
            # Absolute dispatch avoids the old service's hidden cmd_pos baseline
            # and its silent clamping of an out-of-bounds nudge.
            return "/api/move", {"x": target[0], "y": target[1], "f": self._feed(data, status)}
        if action == "global_move":
            self._keys(data, ("px", "resolution", "revision", "f"), ("px", "resolution", "revision"))
            px, size, revision = data["px"], data["resolution"], data["revision"]
            require(isinstance(px, list) and len(px) == 2, "图像坐标无效", 400)
            px = [self._number(v, "图像坐标") for v in px]
            require(isinstance(size, list) and len(size) == 2 and all(type(v) is int and 0 < v <= 16384 for v in size),
                    "图像分辨率无效", 400)
            require(type(revision) is int and revision >= 0, "标定版本无效", 400)
            require(all(0 <= px[i] < size[i] for i in range(2)), "请点击相机画面内的位置", 400)
            return "/api/camera/move", {"px": px, "resolution": size, "revision": revision,
                                         "f": self._feed(data, status)}
        raise CenterError("未知操作", 404)

    def _invalidate(self):
        # A manual move drops the frozen image, but the calibrated matrix stays valid:
        # it only depends on the camera, and the next capture re-anchors to the new position.
        c = self.controller
        c.reference = c.reference_xy = c.fiducial = None
        c.fiducial_point = c.tracking_xy = c.settle_point = None
        c.reference_time = 0
        c.one_sided = False
        active = c.m is not None
        c.update(prepared=active, reference_id=None, reference_url=None, reference_purpose=None,
                 reference_expires_at=None, calibration_target=None, target_px=None, error_px=None,
                 phase="idle",
                 message="机器已手动移动；标定仍然有效，请重新拍图后再点击焊盘。" if active
                 else "机器已执行手动操作，请重新拍图选择局部标记并标定。")

    def action(self, action, data):
        require(action in ("home", "unlock", "nudge", "move", "global_move", "stop", "needle", "needle_limit"),
                "未知操作", 404)
        require(isinstance(data, dict), "请求必须是 JSON 对象", 400)
        if action == "stop":
            self._keys(data, ())
            # This single stop also cancels any running local-calibration worker.
            result = self.controller.stop()
            return {"ok": True, "action": action, "result": {"phase": result.get("phase")}}
        if action == "needle":
            # The servo is independent of the XY controller. Raising is always allowed;
            # lowering waits until no head operation is running.
            # Without mm the needle travels all the way to the limit in that direction.
            self._keys(data, ("direction", "mm"), ("direction",))
            direction, mm = data["direction"], self._number(data["mm"], "移动量") if "mm" in data else None
            if direction != "up":
                with self.controller.lock:
                    require(not self.controller.state["busy"] and not self.controller.stopping,
                            "机头正在移动，暂时不能下针")
            result = self.needle.move(direction, mm)
            return {"ok": True, "action": action, "result": result, "needle": self.needle.state()}
        if action == "needle_limit":
            self._keys(data, ("set", "lower", "clear", "auto_raise"))
            require(len(data) == 1, "请求参数无效", 400)
            return {"ok": True, "action": action, "needle": self.needle.configure(data)}
        require(self.dispatch_lock.acquire(blocking=False), "上一条运动请求仍在处理，请稍候")
        reserved = False
        try:
            with self.controller.lock:
                require(not self.controller.state["busy"] and not self.controller.stopping,
                        "局部标定或焊点居中正在运行，请等待或停止")
                self.controller.cancel.clear()
                self.controller.update(busy=True)
                reserved = True
            # Reserve the controller, but never hold its state lock across HTTP:
            # head_center.stop() must remain able to cancel and stop immediately.
            raised = action != "unlock" and self.needle.clear()
            self._connect()
            status = self._get("/api/status")
            path, payload = self._payload(action, data, status)
            epoch, service_id = status.get("action_epoch"), status.get("service_id")
            require(type(epoch) is int and epoch >= 0 and isinstance(service_id, str)
                    and 16 <= len(service_id) <= 256,
                    "运动服务版本尚未更新，无法校验命令时序；请更新并重启运动服务", 503)
            payload.update(expected_epoch=epoch, expected_service_id=service_id)
            with self.controller.lock:
                require(not self.controller.cancel.is_set() and not self.controller.stopping,
                        "操作已被停止")
                self._invalidate()
            try:
                raw = self.motion._request(path, payload, timeout=6.0 if action == "global_move" else 4.0 if action == "unlock" else 2.0)
                result = json.loads(raw)
                require(isinstance(result, dict), "运动接口响应无效", 503)
            except Exception:
                # A lost response may still mean the action was accepted.
                # Stop once; do not replay a non-idempotent movement. A user
                # stop already in flight owns cancellation and is not duplicated.
                if not self.controller.cancel.is_set():
                    try:
                        self.controller.stop()
                    except Exception:
                        raise CenterError("运动回复丢失且急停未确认，请使用机器物理停止措施", 503) from None
                raise CenterError("运动回复丢失，已请求停止；本次指令不会重发，请检查并重新回零", 503) from None
            require(not self.controller.cancel.is_set(), "操作已被停止")
            require(result.get("ok") is True, str(result.get("error") or "运动请求被拒绝"))
            return {"ok": True, "action": action, "result": result, "needle_raised": raised}
        finally:
            if reserved:
                with self.controller.lock:
                    self.controller.update(busy=False)
            self.dispatch_lock.release()


def make_blueprint(controller, motion=None, needle=None):
    service = Workbench(controller, motion, needle)
    bp = Blueprint("workbench", __name__)
    bp.workbench = service

    @bp.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @bp.before_request
    def authorization():
        if request.method == "POST":
            require(secrets.compare_digest(request.headers.get("X-Workbench-Token", ""), service.token),
                    "工作台会话已更新，请刷新页面", 403)
            origin = request.headers.get("Origin")
            require(origin is None or origin.rstrip("/") == request.host_url.rstrip("/"), "拒绝跨站运动请求", 403)

    @bp.errorhandler(CenterError)
    def error(exc):
        return jsonify({"ok": False, "error": str(exc)}), exc.status

    @bp.get("/api/workbench/state")
    def state():
        return jsonify(service.state())

    @bp.post("/api/workbench/<action>")
    def action(action):
        return jsonify(service.action(action, request.get_json(silent=True)))

    return bp
