# Flying Probe Workbench · 飞针视觉工作台

把全局俯拍相机、机头 OV9281 近焦相机和 GRBL XY 运动控制放在同一页面。用于 PCB 粗定位、局部像素→机械 XY 标定，以及让相机中心对准选中的焊盘。

## 目录

| 目录 | 内容 |
| --- | --- |
| `flying_probe_vision/` | Flask 双相机服务、统一工作台、全局标定、局部视觉居中 |
| `laser_control/` | GRBL 串口服务、运动与状态校验 |
| `calibration_session/` | 离线测试、真实采集数据、历史失败报告和验证截图，见 [TEST_DATA.md](TEST_DATA.md) |
| `open_probe_console.vbs` | 已部署设备的 Windows 一键启动入口 |

工作台入口为 `http://<树莓派IP>:5000/`。运动服务只监听树莓派的 `127.0.0.1:8765`，由工作台后端转发请求。当前不包含另一个独立的 `auto_probe` KiCad/MCP 模拟上位机项目。

## 安装与启动

主要运行环境为 Raspberry Pi OS / Linux、Python 3.10+、两台 USB 相机和 CH340/GRBL 控制器。

```bash
git clone https://github.com/Benv-B/flying-probe-workbench.git
cd flying-probe-workbench
sudo apt-get update
sudo apt-get install python3-venv python3-numpy v4l-utils
python3 -m venv --system-site-packages flying_probe_vision/.venv
flying_probe_vision/.venv/bin/pip install -r flying_probe_vision/requirements.txt pyserial
chmod +x flying_probe_vision/run.sh flying_probe_vision/run_workbench.sh laser_control/run.sh
export PY="$PWD/flying_probe_vision/.venv/bin/python"
./flying_probe_vision/run_workbench.sh start
```

打开 `http://<树莓派IP>:5000/`。启动脚本末尾的 IP 提示和 Windows 启动器目前使用原设备地址 `10.10.103.50`，更换设备时需修改启动器并配置自己的 `pi-ip` SSH 别名；上面的实际服务仍监听本机所有网卡的 5000 端口。请在可信局域网使用。

默认全局相机 USB ID 为 `5843:7884`；近焦相机自动发现。可以用 `./flying_probe_vision/run.sh list` 查看设备。不同硬件可通过 `app.py --help` 中的 `--global-id`、`--camera`、`--device` 和图像模式参数配置。控制器默认按 CH340 USB ID 查找，也可以设置 `LASER_PORT=/dev/serial/by-id/...`。启动用户需有相机和串口设备访问权限。

若需要自定义相机参数，先启动运动服务，再使用以下方式启动视觉服务：

```bash
./laser_control/run.sh start
./flying_probe_vision/run.sh start --camera usb --mode 1280x720@60 --global-mode 1920x1080@30
```

服务只在用户发出命令后回零或移动，启动不会自动回零。已连接 USB 不代表机器已回零；控制器单位、状态和指令同步也需有效。原机运动范围为 300×300 mm，软件边界为 1–299 mm，更换机构前需核对控制器设置与代码边界。

## 操作流程

1. 在统一工作台确认两路图像和控制器状态，保持机头净空，再点击回零。
2. **全局粗定位**：固定 ArUco 标签，以针尖依次对准指定角点记录真实机械 XY；拍摄无遮挡参考图，计算映射；8 张码的最大拟合误差 ≤ 2 mm 即验收通过，针尖对准中心十字的独立检查改为可选。这 8 个机械坐标保存在 `flying_probe_vision/wizard_state.json`，标签不动就一直有效；之后只是相机动过时，露出 8 张码点“重新识别标定码”即可，不用再对针。标定可用后，在全局画面点“点击移动”，之后直接点实时画面上的位置，针尖就移到那里；这个模式在移动后保持开启，按停止、打开设置或再点一次按钮才退出。部署时不要删除 `wizard_state.json`、`wizard_reference.png` 和 `global_calibration.json`。
3. **近焦局部标定**：在 PCB 焊盘同一高度选择清晰、独特的平面标记，点击自动标定并检查。相机和板子要固定，软件通过小范围 XY 运动测出像素位移与机械位移的关系。
4. **点击焊点居中**：检查通过后，点冻结图中的焊盘，程序小步移动、复拍修正，让该点对准相机中心。
5. **针 Z（舵机）**：右侧“针 Z”一栏按步距抬针 / 下针，每次点击执行树莓派上 `~/servo_control/rack.py move <毫米> --delay 0`（负值为抬针）。在“针 Z 限位”里把针微动到位后各点一次“设为当前位置”，保存三个限位：上限、底板、PCB 面（存于 `flying_probe_vision/run/needle_limits.json`）。之后抬针不超过上限，下针停在 PCB 面；板子拿走时可切换成停在底板。“抬到上限”“下到 PCB 面”各是一键。设了上限后，任何 XY 移动（微动、移动到坐标、回零、全局点击、近焦居中和标定）开始前都会先把针抬到上限；抬不上去就不移动。没设上限时不做这个检查。调试时可以取消勾选“针 Z”一栏里的“XY 移动前自动抬针”：关闭后上述 XY 移动不再碰舵机，也不会因为舵机故障被拒绝；设置保存在同一个限位文件里，重启后保持，重新勾选即恢复。舵机脚本 `rack.py` 单条命令最多 20 mm，行程更长时（如从底板抬到上限）页面会自动拆成每段不超过 19 mm 的几条命令依次执行，某段失败就停在那里并报告已走多少毫米。限位是手动示教的舵机位置，目前没有触板传感器。
6. **针尖偏移标定**：让针尖在标记纸上扎一个眼，再把相机居中到针眼上，两次机械坐标之差就是偏移。标定后“相机看针尖处”“针尖到相机中心”各是一键。
7. 到位后自动下针尚未实现；目前下针只由“针 Z”按钮手动触发，实际落点仍需验收。

棋盘可以提供稳定的平面角点；当前局部运动标定不依赖打印格子的标称尺寸。完整镜头内参/畸变标定是另一项工作。详细流程见 [LOCAL_CALIBRATION.md](flying_probe_vision/LOCAL_CALIBRATION.md)。

## 精度与当前范围

- 点击居中表示**相机中心**到达所选位置；针尖要到同一点，需已标定针尖偏移并点“针尖到相机中心”。居中和针尖移动都不会自动下针，也不启用激光。
- 局部检查包含拟合、独立验证、回程、重复性；未通过不启用点选移动。
- 历史数据包含验收失败样本，不应作为已达标证明。旧 `head_xy_calibration.json` 保留的是历史局部测量结果。
- 未完成完整镜头畸变标定、全工作区精度验收及接触测量验收；不宣称微米级精度。
- 此处实现参考 OpenPnP 的平面视觉标定、停稳检测和回差诊断思路，并非 OpenPnP 软件的完整移植。

## 离线测试

在仓库根目录运行；这些脚本使用模拟运动、合成图像或静态数据，不连接实机移动。视觉测试需要上述 Python 依赖，JavaScript 测试需要 Node.js。

```bash
flying_probe_vision/.venv/bin/python calibration_session/local_fiducial_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/head_centering_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/workbench_backend_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/workbench_motion_guard_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/camera_targeting_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/motion_homing_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/motion_reconnect_selftest.py
flying_probe_vision/.venv/bin/python calibration_session/motion_boot_recovery_selftest.py
node calibration_session/workbench_ui_selftest.js
node calibration_session/head_centering_ui_selftest.js
```

`head_xy_collect.py` 等采集工具会访问真实硬件，与离线 `*_selftest.py` 不同；不要把整个目录当成可批量执行的测试集。服务运行令牌、虚拟环境、缓存和重复快照不入库，真实测试 JSON/PNG 放在 `calibration_session/` 中保留。
