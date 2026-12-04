# 测试数据说明

`calibration_session/` 同时包含离线测试脚本和真实设备调试数据。它们有不同用途，文件存在不代表标定通过。

## 本地实测记录

| 文件或系列 | 用途 |
| --- | --- |
| `confirmed_samples.json`、`wizard_seed.json`、`id1_*.json` | 全局 ArUco 角点采集与早期映射流程记录 |
| `global_raw.png`、`pointer_raw.png`、`probe_targets*.png/json` | 全局相机原图和标签/指针对点分析 |
| `head_xy_positive_plan.json`、`head_xy_features.png` | 局部 XY 运动方案与跟踪特征检查 |
| `head_center_*result.json`、`*before_state.json` | 局部居中准备、点击与服务状态的历史记录，包含失败结果 |
| `controller_recovery_20261204.json` | 控制器迟到启动后的初始化恢复实测；记录单位/同步/Idle 状态，不包含运行令牌，不代表已回零 |
| `pcb_trial_*.png` | PCB 粗定位尝试的原图、掩膜和匹配结果 |
| `camera-*.png`、`motion-camera-*.png`、`wizard-*.png` 等 | UI 布局、相机连接及浏览器显示检查截图 |

这些数据来自开发时的设备和安装位置；相机后来移动过，不能直接恢复为新设备的有效标定。记录中的内网地址、设备名称及采集时间用于追溯实验环境，不是访问凭据。

## 树莓派归档

`calibration_session/pi_archive/` 保存从树莓派复制的真实实验原件：

- `head_xy_session_20261203_232522_470031/`：第一组局部 XY 采集；`manifest.json` 关联机械位置与图像帧。
- `head_xy_session_20261203_233320_550111/`：采用同向靠近策略的后续采集；含全部帧及 `analysis_review/` 分析结果。
- `head_centering/`：局部居中历史 JSON 报告，包括取消、未通过或完成状态。

归档共 **249 个原始文件，119,639,231 字节（约 114.1 MiB）**。根 `manifest.json` 列出每个文件的字节数和树莓派原件 SHA-256；可在任意安装了 Python 的电脑离线核验：

```bash
python calibration_session/verify_archive.py
```

JSON 的 `accepted`、`prepared`、`phase`、误差和阈值才是判断依据。报告路径可能指向原树莓派目录；图像对应关系以每个会话的 `manifest.json` 为准。原始图像没有合成为测试用图，也不因验收失败而删除。

`head_xy_fit.py` 是离线重分析工具，例如：

```bash
python calibration_session/head_xy_fit.py --help
python calibration_session/head_xy_fit.py calibration_session/pi_archive/head_xy_session_20261203_233320_550111/manifest.json --roi 350,100,705,535
```

ROI 必须结合所分析帧和报告确认；使用不同 ROI 会改变结果。重分析输出是供审阅的结果，不会自动安装为生产标定。

## 合成与模拟测试

`*_selftest.py`、`*_ui_selftest.js` 使用假运动对象、合成帧或静态代码检查，验证算法、状态门控和接口边界，不证明实机精度。真实采集脚本（例如 `head_xy_collect.py`）会访问硬件，不属于离线测试入口。

服务 `run/` 中的令牌、日志和发布备份未直接提交。历史一次性浏览器脚本包含本机工具路径，不作为可复用测试提交；相应检查截图保留。重复 `snapshots/` 缓存不重复入库。

`homing_probe_20261203.log` 是单独保留的历史回零协议记录，仅用于说明当时收到 `ok` 后再收到 `Idle` 的完整顺序；不代表当前设备已回零。
