"""Read calibrated image targets from vision; queue only explicit, current clicks."""
import json
import math
import threading
import urllib.error
import urllib.request


class TargetError(ValueError):
    pass


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TargetError("点击参数无效")
    return float(value)


class VisionClient:
    def __init__(self, base_url="http://127.0.0.1:5000"):
        self.base_url = base_url

    def request(self, path, body=None):
        request = urllib.request.Request(
            self.base_url + "/api/global/wizard/" + path,
            data=None if body is None else json.dumps(body, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                message = json.load(exc).get("error", "相机坐标转换失败")
            except (ValueError, AttributeError):
                message = "相机坐标转换失败"
            raise TargetError(message) from None
        except (OSError, ValueError):
            raise TargetError("无法连接相机标定服务，请确认相机页面可用") from None
        if not isinstance(result, dict):
            raise TargetError("相机标定服务返回无效数据")
        return result


class CameraTargeting:
    def __init__(self, client=None):
        self.client = client or VisionClient()
        self.busy_lock = threading.Lock()

    def status(self):
        try:
            return self.client.request("mapping-state")
        except TargetError as exc:
            return {"ready": False, "reason": str(exc), "revision": None,
                    "resolution": None, "validation_mm": None}

    @staticmethod
    def _ready(machine):
        error = machine._ready_error()
        if error:
            raise TargetError(error)
        if machine.state != "Idle" or machine.target is not None:
            raise TargetError("请等机头停稳后再点击下一个位置")
        if machine.report_inches is not False:
            raise TargetError("控制器坐标单位尚未确认为毫米，暂不能使用相机点选")

    def move(self, machine, body, limits):
        if not self.busy_lock.acquire(blocking=False):
            raise TargetError("正在处理上一次点击，请稍候")
        try:
            px, size, revision = body.get("px"), body.get("resolution"), body.get("revision")
            if not isinstance(px, list) or len(px) != 2 or not isinstance(size, list) or len(size) != 2:
                raise TargetError("点击参数无效")
            px = [_number(value) for value in px]
            if any(type(value) is not int or value <= 0 for value in size):
                raise TargetError("画面分辨率无效")
            if type(revision) is not int or revision < 0:
                raise TargetError("标定版本无效，请刷新页面")
            if not (0 <= px[0] < size[0] and 0 <= px[1] < size[1]):
                raise TargetError("请点击相机画面内的位置")
            feed = _number(body.get("f", 1500))
            with machine.action_lock:
                if "expected_epoch" in body or "expected_service_id" in body:
                    if (type(body.get("expected_epoch")) is not int
                            or body["expected_epoch"] != machine.action_epoch
                            or body.get("expected_service_id") != getattr(machine, "service_id", None)):
                        raise TargetError("机器状态已变化，本次点击已取消，请刷新后重试")
                self._ready(machine)
                epoch = machine.action_epoch
            # Never hold the motion lock while waiting for a fresh camera frame.
            mapped = self.client.request("map", {"px": px, "resolution": size, "revision": revision})
            xy = mapped.get("xy")
            if mapped.get("ok") is not True or not isinstance(xy, list) or len(xy) != 2:
                raise TargetError(mapped.get("error", "相机坐标转换失败"))
            xy = [_number(value) for value in xy]
            if mapped.get("revision") != revision or mapped.get("resolution") != size:
                raise TargetError("标定已改变，请刷新后重新点击")
            if not (limits[0] <= xy[0] <= limits[1] and limits[2] <= xy[1] <= limits[3]):
                raise TargetError("点击位置超出机器可移动范围，请选择平台内的位置")
            with machine.action_lock:
                if epoch != machine.action_epoch:
                    raise TargetError("已有急停或其他运动操作，本次点击已取消")
                self._ready(machine)
                machine.action_epoch += 1
                error = machine.move_to(xy[0], xy[1], feed)
                if error:
                    raise TargetError(error)
            return {"ok": True, "xy": xy, "px": px, "resolution": size, "revision": revision}
        finally:
            self.busy_lock.release()
