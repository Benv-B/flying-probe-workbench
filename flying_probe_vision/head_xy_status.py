"""Read-only status of the head camera's local pixel-to-machine XY calibration."""
import json
import math
from pathlib import Path

from flask import Blueprint, jsonify


CALIBRATION_PATH = Path(__file__).with_name("head_xy_calibration.json")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length or not all(_number(v) for v in value):
        raise ValueError(f"{label} 必须包含 {length} 个有限数")
    return value


def _matrix(value, label):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} 必须为 2×2 矩阵")
    for row in value:
        _vector(row, 2, label)
    determinant = value[0][0] * value[1][1] - value[0][1] * value[1][0]
    if not math.isfinite(determinant) or determinant == 0:
        raise ValueError(f"{label} 不可逆")
    return value


def _finite_tree(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item)
    elif type(value) in (int, float) and not math.isfinite(value):
        raise ValueError("标定数据包含非有限数")


def load_calibration(path=CALIBRATION_PATH):
    """Validate a completed result; this module never writes or synthesizes one."""
    with Path(path).open("r", encoding="utf-8") as source:
        raw = source.read(262145)
    if len(raw) > 262144:
        raise ValueError("标定文件过大")
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("不支持的标定文件版本")
    _finite_tree(data)
    if data.get("kind") != "local_head_xy":
        raise ValueError("不是头相机局部 XY 标定")
    resolution = _vector(data.get("resolution"), 2, "分辨率")
    if any(type(v) is not int or v <= 0 for v in resolution):
        raise ValueError("分辨率必须为正整数")
    camera = data.get("camera")
    if not isinstance(camera, dict) or any(not isinstance(camera.get(k), str) or not camera[k].strip()
                                           for k in ("name", "device")):
        raise ValueError("缺少标定相机名称或设备标识")
    _vector(data.get("origin_xy_mm"), 2, "原点 XY")
    aim = _vector(data.get("aim_px"), 2, "准星像素")
    if not (0 <= aim[0] < resolution[0] and 0 <= aim[1] < resolution[1]):
        raise ValueError("准星超出标定分辨率")
    x0, y0, x1, y1 = _vector(data.get("roi_px"), 4, "局部区域")
    if not (0 <= x0 < x1 <= resolution[0] and 0 <= y0 < y1 <= resolution[1]):
        raise ValueError("局部区域超出标定分辨率")
    j = _matrix(data.get("pixel_shift_per_machine_mm"), "J")
    m = _matrix(data.get("machine_delta_per_pixel"), "M")
    for row in range(2):
        for col in range(2):
            product = sum(m[row][k] * j[k][col] for k in range(2))
            expected = -1 if row == col else 0
            if not math.isfinite(product) or abs(product - expected) > 0.001:
                raise ValueError("M 与 -inv(J) 不一致")
    validation = data.get("validation")
    if not isinstance(validation, dict) or any(not _number(validation.get(k)) or validation[k] < 0
                                               for k in ("max_prediction_mm", "closure_max_mm", "jitter_px")):
        raise ValueError("缺少有效的独立验证误差")
    if type(data.get("accepted")) is not bool:
        raise ValueError("accepted 必须为布尔值")
    reasons = data.get("rejection_reasons")
    if not isinstance(reasons, list) or any(not isinstance(reason, str) or not reason.strip() for reason in reasons):
        raise ValueError("rejection_reasons 必须为非空字符串组成的列表")
    if not data["accepted"] and not reasons:
        raise ValueError("未通过验收的结果必须说明原因")
    if "motion_strategy" in data:
        strategy = data["motion_strategy"]
        if (not isinstance(strategy, dict)
                or set(strategy) != {"type", "preload_mm", "required"}
                or strategy.get("type") != "positive_xy_approach"
                or strategy.get("required") is not True):
            raise ValueError("不支持的标定运动策略")
        preload = _vector(strategy.get("preload_mm"), 2, "退让量")
        if preload != [0.5, 0.5]:
            raise ValueError("此运动策略仅支持已约定的 X/Y 各 0.5 mm 退让量")
    if data.get("intrinsics_calibrated") is not False:
        raise ValueError("局部 XY 结果不能声明镜头内参已标定")
    for key in ("saved_at", "scope"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"缺少 {key}")
    return data


def calibration_status(camera_status, path=CALIBRATION_PATH):
    try:
        calibration = load_calibration(path)
    except FileNotFoundError:
        return {"calibrated": False, "applies": False, "reason": "尚未保存头相机局部 XY 标定结果", "calibration": None}
    except (ValueError, TypeError, OverflowError, RecursionError, OSError) as error:
        return {"calibrated": False, "applies": False, "reason": f"标定文件不可用：{error}", "calibration": None}

    if not calibration["accepted"]:
        return {"calibrated": False, "applies": False,
                "reason": "已完成测量，但精细验收未通过：" + "；".join(calibration["rejection_reasons"]),
                "calibration": calibration}

    current = camera_status or {}
    reason = "相机与分辨率匹配；仅在标定时的固定高度和安装位置适用"
    applies = False
    if not current or current.get("kind") == "none":
        reason = "头相机未连接，暂不能使用已保存结果"
    elif any(current.get(key) != calibration["camera"][key] for key in ("name", "device")):
        reason = "当前相机名称或设备与标定时不同，请重新标定"
    elif [current.get("width"), current.get("height")] != calibration["resolution"]:
        reason = "当前分辨率与标定分辨率不同，请恢复原分辨率或重新标定"
    elif not current.get("running"):
        reason = "头相机未运行，暂不能确认当前结果适用"
    else:
        applies = True
    return {"calibrated": True, "applies": applies, "reason": reason, "calibration": calibration}


def make_blueprint(camera_getter, path=CALIBRATION_PATH):
    bp = Blueprint("head_xy_status", __name__)

    @bp.get("/api/head/xy-calibration")
    def status():
        camera = camera_getter()
        current = camera.status() if camera is not None else None
        response = jsonify(calibration_status(current, path))
        response.headers["Cache-Control"] = "no-store"
        return response

    return bp
