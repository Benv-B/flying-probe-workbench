"""AtomStack (GRBL) 机头拖动控制 - 本地服务。

只监听 127.0.0.1。只接受白名单操作(移动/微动/回零/停止/解锁),
绝不发送 M3/M4/S 指令,激光始终保持关闭。
"""
import json
import math
import os
import queue
import re
import secrets
import sys
import threading
import time
from camera_targeting import CameraTargeting, TargetError

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import serial  # noqa: E402  (pip install pyserial; used on the Raspberry Pi)
except ImportError:  # Windows fallback: the pyserial copy bundled in libs/
    sys.path.insert(0, os.path.join(HERE, "libs"))
    import serial  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

PORT_NAME = os.environ.get("LASER_PORT", "")  # 留空则按 USB ID 自动查找
BAUD = 115200
MACHINE_USB_IDS = {(0x1A86, 0x7523)}  # WCH CH340,AtomStack 控制板所用的 USB 转串口芯片
RECONNECT_S = 2.0  # 串口断开后每隔这么多秒重试一次
HOMING_TIMEOUT_S = 90.0  # 超时一律失败；Idle 本身不能证明回零成功。
HTTP_PORT = int(os.environ.get("LASER_HTTP_PORT", "8765"))

# 工作范围(毫米)。回零点是 X=0, Y=300;留 1 mm 余量,避免撞到机械限位。
X_MIN, X_MAX = 1.0, 299.0
Y_MIN, Y_MAX = 1.0, 299.0
MIN_FEED, DEFAULT_FEED, MAX_FEED = 300, 3000, 6000  # mm/min
LEAD_MM = 8.0  # 命令队列最多比机头实际位置超前这么多毫米,拖动时不会积压

def _load_token():
    """Keep the token stable across restarts.

    A new token on every start silently breaks every already-open browser page: its requests get
    403 and the buttons look dead. Persisting it in run/token (owner-only) avoids that.
    """
    path = os.path.join(HERE, "run", "token")
    try:
        with open(path, "r", encoding="ascii") as f:
            t = f.read().strip()
        if len(t) >= 24:
            return t
    except FileNotFoundError:
        pass
    t = secrets.token_urlsafe(24)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(t)
    except OSError as e:
        print("warning: cannot persist token to %s: %s" % (path, e), flush=True)
    return t


TOKEN = _load_token()
SERVICE_ID = secrets.token_urlsafe(24)
CAMERA_TARGETING = CameraTargeting()


class MotionCancelled(Exception):
    pass


def clampf(v, lo, hi):
    return max(lo, min(hi, v))


def find_machine_port():
    """Return the COM port of the controller: LASER_PORT if set, else the first CH340 by USB ID."""
    if PORT_NAME:
        return PORT_NAME
    from serial.tools import list_ports
    for p in list_ports.comports():
        if (p.vid, p.pid) in MACHINE_USB_IDS:
            return p.device
    return None


class Machine:
    service_id = SERVICE_ID
    ARRIVE_MM = 0.05  # a move counts as finished when an Idle report is this close to the target
    LOST_S = 1.5  # fresh Idle reports away from the target for this long mean the move was lost
    status_count = 0  # number of "<...>" status reports parsed so far
    sent_move = None  # (x, y, monotonic time, status_count) of the last acknowledged G1

    def __init__(self, port, baud):
        self.configured_port = port  # Explicit override; self.port records the currently open device.
        self.port = port
        self.baud = baud
        self.ser = None
        self.wlock = threading.Lock()
        self.cmd_lock = threading.Lock()
        self.init_lock = threading.Lock()
        self.action_lock = threading.RLock()
        self.action_epoch = 0
        self.target_epoch = 0
        self.report_inches = None
        self.replies = queue.Queue()
        self.serial_session = 0
        self.pending_command = None
        self.command_synced = True
        self.initializing = False
        self.init_requested = None  # Serial session awaiting initialization after a reset banner.
        self.reset_seen = threading.Event()
        self.serial_trace = []
        self.last_status_trace = 0.0
        self.running = True
        self.connected = False
        self.state = "Unknown"
        self.hold_sub = None
        self.hold_ok = False  # 只有急停流程中才允许处于 Hold
        self.stopping = False
        self.last_resume = 0.0
        self.x = None
        self.y = None
        self.pn = ""
        self.homed = False
        self.homing = False
        self.homing_since = 0.0
        self.homing_id = 0
        self.homing_session = None
        self.homing_ack = False
        self.msg = ""
        self.target = None  # (x, y, feed) 最新目标
        self.cmd_pos = None  # 已下发的最后位置
        self.last_send = 0.0
        self.target_event = threading.Event()
        try:
            self.open_port()
        except Exception as e:  # not fatal: the supervisor keeps retrying
            self.connected = False
            self.msg = "串口未连接: %s" % e
        threading.Thread(target=self._supervisor, daemon=True).start()
        threading.Thread(target=self._poller, daemon=True).start()
        threading.Thread(target=self._mover, daemon=True).start()

    # ---------- 串口 ----------
    def open_port(self):
        """Open (or re-open) the serial port. Raises on failure; the supervisor retries."""
        self.report_inches = None
        # An automatically discovered /dev/ttyUSB number can change after a USB reconnect.
        # Keep an explicit override, but rediscover the device in automatic mode each time.
        port = self.configured_port or find_machine_port()
        if not port:
            raise OSError("没有找到 USB 转串口(CH340),请检查 USB 线,或设置环境变量 LASER_PORT")
        s = serial.Serial(port, self.baud, timeout=0.05, write_timeout=2)
        s.dtr = True
        s.rts = True
        with self.action_lock:
            with self.wlock:
                self.serial_session += 1
                self.ser, self.port = s, port
                self.replies = queue.Queue()
                self.pending_command = None
                self.command_synced = True
                self.initializing = True
                self.init_requested = None
                self.homed = False
                self.homing = False
                self.homing_ack = False
                self.homing_id += 1
                self.state, self.hold_sub = "Unknown", None
                self.connected = True
        self.msg = "已连接 %s" % port
        threading.Thread(target=self._reader, args=(s,), daemon=True).start()

    def _supervisor(self):
        """Keeps the port open: after a disconnect (unplug, re-enumeration), retry every RECONNECT_S."""
        while self.running:
            if not self.connected:
                try:
                    self.open_port()
                    time.sleep(0.6)
                    if self.init_modes():
                        self.msg = "串口已重新连接 %s,请重新回零" % self.port
                    else:
                        self.msg = "串口已连接 %s,但机器没有响应" % self.port
                except Exception as e:
                    self.msg = "串口未连接: %s(%.0f 秒后重试)" % (e, RECONNECT_S)
                    time.sleep(RECONNECT_S)
                    continue
            self._recover_modes()
            time.sleep(0.3)

    def _recover_modes(self):
        """A late boot banner starts a fresh, non-moving initialization exactly once.

        Run outside the reader: send_line waits for replies from that reader. The stop
        workflow owns its own initialization; a stale session must not initialize a new port.
        """
        with self.action_lock:
            session = self.init_requested
            if (session is None or session != self.serial_session or not self.connected
                    or self.stopping or self.state not in ("Idle", "Alarm")):
                return
            source = self.ser
        ok = self.init_modes(source=source, expected_session=session)
        with self.action_lock:
            if (ok is None or session != self.serial_session
                    or source is not self.ser or self.stopping):
                return
            self.msg = ("控制器已连接并完成初始化，请先回零" if ok
                        else "控制器初始化未完成，请检查供电后急停复位")

    def _drop(self, s, err):
        """Mark the port dead and close it; the supervisor will reopen it.

        Only the port that is currently open can drop the connection, so a stale reader thread
        from an earlier connection cannot close a newer one.
        """
        # Match send_line's lock order and invalidate work from the old serial session.
        with self.action_lock:
            with self.wlock:
                if s is not self.ser or not self.connected:
                    return
                self.action_epoch += 1
                self.serial_session += 1
                self.homing_id += 1
                self.connected = False
                self.homed = False
                self.homing = False
                self.homing_since = 0.0
                self.homing_ack = False
                self.homing_session = None
                self.initializing = False
                self.init_requested = None
                self.command_synced = False
                self.target = None
                self.cmd_pos = None
                self.x = self.y = None
                self.state, self.hold_sub = "Disconnected", None
                self.pn = ""
                self.report_inches = None
                self.target_event.clear()
                self._wake_reply("error:disconnected")
                self._trace("event", "串口断开: %s" % err)
        self.msg = "串口断开: %s" % err
        try:
            s.close()
        except Exception:
            pass

    def _write(self, data):
        with self.wlock:
            if not self.connected or self.ser is None:
                raise OSError("串口未连接")
            try:
                self.ser.write(data)
            except Exception as e:
                raise OSError("串口写入失败: %s" % e)

    def _reader(self, s):
        buf = b""
        while self.running and s is self.ser:
            try:
                data = s.read(256)
            except Exception as e:  # 串口被拔掉或 USB 重新枚举
                self._drop(s, e)
                return
            if not data:
                continue
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line.decode("ascii", "replace").strip(), source=s)

    def _trace(self, direction, line):
        # Kept out of the frequently-polled status response; available through /api/diagnostics.
        if not hasattr(self, "serial_trace"):
            self.serial_trace = []
        self.serial_trace.append({"at": round(time.time(), 3), "direction": direction, "line": str(line)[:200]})
        del self.serial_trace[:-60]

    def _wake_reply(self, reply):
        pending = getattr(self, "pending_command", None)
        (pending["queue"] if pending else self.replies).put(reply)

    def _invalidate_position(self, reason, wake=True, desynced=False):
        """End a failed/cancelled homing attempt without letting its old worker affect a new one."""
        with self.action_lock:
            self.action_epoch += 1
            self.homing_id += 1
            self.homed = False
            self.homing = False
            self.homing_ack = False
            self.homing_session = None
            self.homing_since = 0.0
            self.target = None
            self.cmd_pos = None
            self.target_event.clear()
            self.msg = reason
            if desynced:
                self.command_synced = False
            self._trace("event", reason)
            if wake:
                self._wake_reply("error:" + reason)

    def _handle(self, line, source=None):
        if not line:
            return
        with self.action_lock:
            # A reader from a disconnected USB session cannot update or acknowledge the new one.
            if source is not None and source is not self.ser:
                return
            if re.fullmatch(r"\$13=[01]", line):
                self.report_inches = line.endswith("1")
                self._trace("rx", line)
            if line.lower().startswith("grbl") or line.startswith("[MSG:Reset"):
                self._invalidate_position("控制器已复位，请重新回零")
                self.serial_session += 1
                self.command_synced = True
                self.report_inches = None
                self.init_requested = self.serial_session
                self.initializing = True
                self.reset_seen.set()
                self.state, self.hold_sub = "Unknown", None
                self.x = self.y = None
                self._trace("rx", line)
            elif line.startswith("<"):
                m = re.match(r"<([A-Za-z]+)(?::(\d+))?\|MPos:(-?[\d.]+),(-?[\d.]+)", line)
                if m:
                    prev_state = self.state
                    self.status_count += 1
                    self.state = m.group(1)
                    self.hold_sub = m.group(2)
                    self.x = float(m.group(3))
                    self.y = float(m.group(4))
                    pn = re.search(r"\|Pn:([A-Z]+)", line)
                    self.pn = pn.group(1) if pn else ""
                    now = time.monotonic()
                    if prev_state != self.state or (self.homing and now - self.last_status_trace > 0.5):
                        self._trace("rx", line)
                        self.last_status_trace = now
                    if self.state == "Alarm" and (self.homed or self.homing):
                        self._invalidate_position("控制器报警，回零未完成；请先急停复位", desynced=True)
                    # Only a fresh Idle report AFTER this attempt's $H acknowledgement is success.
                    if self.state == "Idle" and self.homing and self.homing_ack:
                        self._homing_done(True, self.homing_id, self.homing_session, "回零完成")
            elif line == "ok":
                self._trace("rx", line)
                pending = self.pending_command
                if pending and pending["session"] == self.serial_session:
                    if (pending["command"] == "$H" and self.homing
                            and pending.get("home_attempt") == self.homing_id
                            and self.homing_session == self.serial_session):
                        self.homing_ack = True
                    pending["queue"].put(line)
            elif line.startswith("error"):
                self._trace("rx", line)
                pending = self.pending_command
                homing_error = self.homing or (pending and pending["command"] == "$H")
                message = "控制器错误: " + line + ("；请先急停复位" if homing_error else "")
                # A normal parser error (e.g. M5 locked by Alarm) is a complete reply;
                # a failed homing cycle may still emit a late terminal reply and needs reset.
                self._invalidate_position(message, wake=False, desynced=bool(homing_error))
                self._wake_reply(line)
            elif line.startswith("ALARM"):
                self._trace("rx", line)
                self.state = "Alarm"
                self._invalidate_position("回零/运动失败: " + line + "；请先急停复位", desynced=True)
            elif line.startswith("[MSG"):
                self._trace("rx", line)
                self.msg = line

    def _homing_done(self, ok, attempt, session, message):
        with self.action_lock:
            if not self.homing or attempt != self.homing_id or session != self.serial_session:
                return False
            self.homing = False
            self.homing_since = 0.0
            self.homing_ack = False
            self.homed = bool(ok)
            self.cmd_pos = None
            self.msg = message
            self._trace("event", message)
            return True

    def _check_homing_timeout(self):
        with self.action_lock:
            if self.homing and self.homing_since and time.monotonic() - self.homing_since > HOMING_TIMEOUT_S:
                self._invalidate_position("回零超时，未确认完成；请急停复位后重新回零", desynced=True)

    def _poller(self):
        while self.running:
            if not self.connected:
                time.sleep(0.12)
                continue
            self._check_homing_timeout()
            try:
                self.rt(b"?")
                # Hold is never auto-resumed; the explicit stop/reset flow owns recovery.
            except Exception:
                pass
            time.sleep(0.12)

    def rt(self, b, source=None):
        with self.action_lock:
            if source is not None and (source is not self.ser or not self.connected):
                raise MotionCancelled()
            if b == b"\x18":
                self._invalidate_position("正在复位，必须重新回零", desynced=True)
                self.serial_session += 1
                # Sending reset is not proof it arrived: only a new controller banner restores sync.
                self.reset_seen.clear()
                self.state, self.hold_sub = "Unknown", None
                self.x = self.y = None
                self._trace("tx", "<soft-reset>")
            self._write(b)

    def cancel_camera_requests(self):
        with self.action_lock:
            self.action_epoch += 1

    def send_line(self, cmd, timeout=5.0, guard=None):
        with self.cmd_lock:
            with self.action_lock:
                if guard is not None and not guard():
                    raise MotionCancelled()
                if not getattr(self, "command_synced", True):
                    raise RuntimeError("上一条指令未确认，请先急停复位")
                replies = queue.Queue()
                self.replies = replies
                pending = {"queue": replies, "session": getattr(self, "serial_session", 0), "command": cmd}
                if cmd == "$H":
                    pending["home_attempt"] = self.homing_id
                self.pending_command = pending
                self._trace("tx", cmd)
            try:
                with self.action_lock:
                    if guard is not None and not guard():
                        raise MotionCancelled()
                    if pending["session"] != getattr(self, "serial_session", 0):
                        raise MotionCancelled()
                    try:
                        self._write((cmd + "\n").encode("ascii"))
                    except Exception:
                        self._invalidate_position("串口发送未确认，请先急停复位", desynced=True)
                        raise
                try:
                    r = replies.get(timeout=timeout)
                except queue.Empty:
                    with self.action_lock:
                        if pending["session"] == getattr(self, "serial_session", 0):
                            self._invalidate_position("指令超时: " + cmd + "；请先急停复位", desynced=True)
                    raise TimeoutError("指令无响应: " + cmd) from None
                with self.action_lock:
                    if pending["session"] != getattr(self, "serial_session", 0):
                        raise MotionCancelled()
                if r != "ok":
                    raise RuntimeError(r)
            finally:
                with self.action_lock:
                    if self.pending_command is pending:
                        self.pending_command = None

    def init_modes(self, source=None, expected_session=None):
        with self.init_lock:
            with self.action_lock:
                session = self.serial_session
                port = self.ser if source is None else source
                if (port is not self.ser or not self.connected
                        or (expected_session is not None and
                            (session != expected_session or self.stopping
                             or self.init_requested != expected_session))):
                    return None  # A newer session/owner cancelled this initialization.
                self.initializing = True
            try:
                for _ in range(3):
                    try:
                        guard = lambda: session == self.serial_session and port is self.ser and self.connected
                        self.send_line("M5", 2.0, guard=guard)  # 激光关
                        self.send_line("G90", 2.0, guard=guard)  # 绝对坐标
                        self.send_line("G21", 2.0, guard=guard)  # 毫米
                        self.send_line("$$", 2.0, guard=guard)  # 查询 $13，确认位置报告的单位
                        return True
                    except Exception:
                        if session != self.serial_session or not self.command_synced:
                            return False
                        time.sleep(0.3)
                return False
            finally:
                with self.action_lock:
                    if session == self.serial_session:
                        self.initializing = False
                        if self.init_requested == session:
                            self.init_requested = None

    # ---------- 移动 ----------
    def _mover(self):
        while self.running:
            self.target_event.wait(0.5)
            with self.action_lock:
                t, epoch = self.target, self.target_epoch
            if t is None:
                self.target_event.clear()
                continue
            if self.homing or self.state not in ("Idle", "Run") or self.x is None:
                time.sleep(0.03)
                continue
            if self.cmd_pos is None:
                self.cmd_pos = (self.x, self.y)
            cx, cy = self.cmd_pos
            tx, ty, f = t
            if abs(tx - cx) < 0.02 and abs(ty - cy) < 0.02:
                # Already commanded. GRBL acks when a move is queued, so keep the target until
                # a status report received after the G1 was sent shows Idle at the target.
                with self.action_lock:
                    if self.target is not t:
                        continue
                    sm = self.sent_move
                    if sm is None or abs(sm[0] - tx) >= 0.02 or abs(sm[1] - ty) >= 0.02:
                        self.target = None  # target equals the current position: nothing was sent
                        self.target_event.clear()
                        continue
                    if self.status_count > sm[3] and self.state == "Idle":
                        if abs(self.x - tx) < self.ARRIVE_MM and abs(self.y - ty) < self.ARRIVE_MM:
                            self.target = None
                            self.sent_move = None
                            self.target_event.clear()
                            continue
                        if time.monotonic() - sm[2] > self.LOST_S:
                            self.target = None
                            self.sent_move = None
                            self.cmd_pos = None
                            self.target_event.clear()
                            self.msg = "移动未到达目标位置，请检查后重试"
                            continue
                time.sleep(0.03)
                continue
            remaining = math.hypot(self.x - cx, self.y - cy)
            if remaining > LEAD_MM:
                if self.state == "Run" or time.time() - self.last_send < 1.0:
                    time.sleep(0.03)
                    continue
                self.cmd_pos = (self.x, self.y)  # 指令丢了,按实际位置重新同步
                continue
            try:
                self.send_line("G21 G90 G94 G53 G1 X%.3f Y%.3f F%d" % (tx, ty, f), 10.0,
                               guard=lambda: self.target is t and epoch == self.action_epoch
                               and not self._ready_error())
                with self.action_lock:
                    if self.target is t and epoch == self.action_epoch:
                        self.cmd_pos = (tx, ty)
                        self.last_send = time.time()
                        self.sent_move = (tx, ty, time.monotonic(), self.status_count)
            except MotionCancelled:
                with self.action_lock:
                    if self.target is t:
                        self.target = None
                        self.cmd_pos = None
            except Exception as e:
                self.msg = "移动失败: %s" % e
                with self.action_lock:
                    if self.target is t:
                        self.target = None
                        self.cmd_pos = None
            time.sleep(0.02)

    def _ready_error(self):
        if not self.connected:
            return "串口未连接"
        if self.stopping:
            return "正在急停"
        if getattr(self, "initializing", False):
            return "串口正在初始化，请稍候"
        if not getattr(self, "command_synced", True):
            return "上一条指令未确认，请先急停复位"
        if self.homing:
            return "正在回零"
        if not self.homed:
            return "请先回零"
        if self.state not in ("Idle", "Run"):
            return "机器状态为 %s,不能移动" % self.state
        return None

    def move_to(self, x, y, f):
        x, y, f = float(x), float(y), float(f)
        if not all(math.isfinite(v) for v in (x, y, f)):
            return "参数无效"
        x = clampf(x, X_MIN, X_MAX)
        y = clampf(y, Y_MIN, Y_MAX)
        f = int(clampf(f, MIN_FEED, MAX_FEED))
        with self.action_lock:
            err = self._ready_error()
            if err:
                return err
            self.target = (round(x, 3), round(y, 3), f)
            self.target_epoch = self.action_epoch
            self.target_event.set()
        return None

    def nudge(self, dx, dy, f):
        err = self._ready_error()
        if err:
            return err
        dx, dy = float(dx), float(dy)
        if not (math.isfinite(dx) and math.isfinite(dy)) or abs(dx) > 50 or abs(dy) > 50:
            return "参数无效"
        if self.target:
            bx, by = self.target[0], self.target[1]
        elif self.cmd_pos:
            bx, by = self.cmd_pos
        else:
            bx, by = self.x, self.y
        nx, ny = clampf(bx + dx, X_MIN, X_MAX), clampf(by + dy, Y_MIN, Y_MAX)
        # 在边界外(例如回零点)时,朝外的微动直接忽略,不会被"拉回"边界内
        if (dx > 0 and nx < bx) or (dx < 0 and nx > bx):
            nx = bx
        if (dy > 0 and ny < by) or (dy < 0 and ny > by):
            ny = by
        return self.move_to(nx, ny, f)

    def home(self):
        with self.action_lock:
            if self.homing:
                return "正在回零"
            if not self.connected:
                return "串口未连接"
            if self.stopping or self.initializing:
                return "正在急停或初始化，请稍候再回零"
            if not self.command_synced:
                return "上一条指令未确认，请先急停复位后再回零"
            if self.state not in ("Idle", "Alarm"):
                return "机器状态为 %s，请等待停稳或先急停" % self.state
            self.action_epoch += 1
            self.homing_id += 1
            attempt, session = self.homing_id, self.serial_session
            self.target = None
            self.target_event.clear()
            self.cmd_pos = None
            self.homed = False
            self.homing = True
            self.homing_ack = False
            self.homing_session = session
            self.homing_since = time.monotonic()
            self.msg = "回零中，等待控制器确认..."

        def run():
            try:
                self.send_line("$H", HOMING_TIMEOUT_S,
                               guard=lambda: self.homing and attempt == self.homing_id
                               and session == self.serial_session and not self.stopping)
                # The reader marks this $H acknowledgement atomically, then requires a later Idle.
                with self.action_lock:
                    if self.homing and attempt == self.homing_id and session == self.serial_session:
                        self.msg = "回零回复已收到，等待机头停止确认..."
            except Exception as e:
                self._homing_done(False, attempt, session, "回零失败: %s" % (str(e) or "已取消"))

        threading.Thread(target=run, daemon=True).start()
        return None

    def _wait(self, cond, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.05)
        return False

    def stop(self):
        with self.action_lock:
            if self.stopping:
                return
            self.stopping = True
            self.hold_ok = True
            source = self.ser
            self._invalidate_position("正在急停，原回零状态已失效", desynced=True)
            self.serial_session += 1
        try:
            # 1) 先让机器减速停住(Hold:0),空闲时这一步可能要几百毫秒
            self.rt(b"!", source=source)
            self._wait(lambda: self.state == "Hold" and self.hold_sub == "0", 2.0)
            # 2) 再复位,清掉队列
            self.rt(b"\x18", source=source)
            if not self.reset_seen.wait(3.0):
                self.msg = "未收到控制器复位确认，请检查连接后再次急停复位"
                return
            # 3) 复位后如果仍是 Hold,发 ~ 恢复
            for _ in range(3):
                if self._wait(lambda: self.state == "Idle", 1.0):
                    break
                self.rt(b"~", source=source)
            self.cmd_pos = None
            self.homing = False
            self.homing_since = 0.0
            self.homed = False
            self.init_modes(source=source)
            if self.state == "Idle":
                self.msg = "已急停并复位，请重新回零"
            else:
                self.msg = "已急停,但机器状态是 %s" % self.state
        except MotionCancelled:
            return
        finally:
            self.hold_ok = False
            self.stopping = False

    def unlock(self, guard=None):
        try:
            self.send_line("$X", 3.0, guard=guard)
            self.msg = "已解锁"
            return None
        except Exception as e:
            return "解锁失败: %s" % e

    def assume_homed(self):
        if self.homed and not self.homing and self.state == "Idle":
            return None
        return "不能跳过实际回零，请点击回零并等待控制器确认"

    def diagnostics(self):
        with self.action_lock:
            return {"session": self.serial_session, "homing_attempt": self.homing_id,
                    "homing_ack": self.homing_ack, "command_synced": self.command_synced,
                    "initializing": self.initializing, "recent_serial": list(self.serial_trace)}

    def status(self):
        with self.action_lock:
            return self._status_locked()

    def _status_locked(self):
        return {
            "action_epoch": self.action_epoch,
            "service_id": self.service_id,
            "connected": self.connected,
            "state": self.state,
            "x": self.x if self.x is not None else 0.0,
            "y": self.y if self.y is not None else 0.0,
            "pn": self.pn,
            "homed": self.homed,
            "homing": self.homing,
            "msg": self.msg,
            "target": self.target,
            "limits": [X_MIN, X_MAX, Y_MIN, Y_MAX],
            "feed": {"min": MIN_FEED, "default": DEFAULT_FEED, "max": MAX_FEED},
            "report_inches": self.report_inches,
            "initializing": self.initializing,
            "command_synced": self.command_synced,
        }


MACHINE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _host_ok(self):
        return self.headers.get("Host", "") in ("127.0.0.1:%d" % HTTP_PORT, "localhost:%d" % HTTP_PORT)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _auth(self):
        return self._host_ok() and secrets.compare_digest(self.headers.get("X-Token", ""), TOKEN)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, "forbidden", "text/plain")
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "r", encoding="utf-8") as f:
                html = f.read().replace("__TOKEN__", TOKEN)
            return self._send(200, html, "text/html; charset=utf-8")
        if self.path == "/api/status":
            if not self._auth():
                return self._send(403, "forbidden", "text/plain")
            return self._send(200, json.dumps(MACHINE.status()))
        if self.path == "/api/camera/status":
            if not self._auth():
                return self._send(403, "forbidden", "text/plain")
            return self._send(200, json.dumps(CAMERA_TARGETING.status()))
        if self.path == "/api/diagnostics":
            if not self._auth():
                return self._send(403, "forbidden", "text/plain")
            return self._send(200, json.dumps(MACHINE.diagnostics()))
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        if not self._auth():
            return self._send(403, "forbidden", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, json.dumps({"ok": False, "error": "bad json"}))
        try:
            if self.path == "/api/camera/move":
                result = CAMERA_TARGETING.move(MACHINE, body, [X_MIN, X_MAX, Y_MIN, Y_MAX])
                return self._send(200, json.dumps(result))
            err = self._dispatch(self.path, body)
        except TargetError as e:
            err = str(e)
        except (KeyError, TypeError, ValueError):
            err = "参数无效"
        except Exception as e:
            err = str(e)
        self._send(200, json.dumps({"ok": err is None, "error": err}))

    def _dispatch(self, path, b):
        m = MACHINE
        if path in ("/api/move", "/api/nudge", "/api/home", "/api/unlock") and (
                "expected_epoch" in b or "expected_service_id" in b):
            # A delayed workbench request must not start after stop, restart or
            # another action. Check and accept atomically with the controller.
            with m.action_lock:
                if (type(b.get("expected_epoch")) is not int
                        or b["expected_epoch"] != m.action_epoch
                        or b.get("expected_service_id") != m.service_id):
                    return "机器状态已变化，本次请求已取消，请刷新后重试"
                m.cancel_camera_requests()
                epoch = m.action_epoch
                if path == "/api/move":
                    return m.move_to(b["x"], b["y"], b.get("f", DEFAULT_FEED))
                if path == "/api/nudge":
                    return m.nudge(b["dx"], b["dy"], b.get("f", DEFAULT_FEED))
                if path == "/api/home":
                    return m.home()
            # Release the state lock before waiting for $X acknowledgement;
            # the reader and emergency stop both need it.
            return m.unlock(guard=lambda: m.action_epoch == epoch and not m.stopping)
        if path in ("/api/move", "/api/nudge", "/api/stop", "/api/home", "/api/unlock", "/api/assume_homed"):
            m.cancel_camera_requests()
        if path == "/api/move":
            return m.move_to(b["x"], b["y"], b.get("f", DEFAULT_FEED))
        if path == "/api/nudge":
            return m.nudge(b["dx"], b["dy"], b.get("f", DEFAULT_FEED))
        if path == "/api/home":
            return m.home()
        if path == "/api/stop":
            m.stop()
            return None
        if path == "/api/unlock":
            return m.unlock()
        if path == "/api/assume_homed":
            return m.assume_homed()
        return "未知操作"


def main():
    global MACHINE
    MACHINE = Machine(PORT_NAME, BAUD)
    time.sleep(0.6)
    if MACHINE.connected and not MACHINE.init_modes():
        print("警告: 机器对初始化指令没有响应,请检查电源和连接。")
    srv = ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), Handler)
    print("控制页面: http://127.0.0.1:%d/  %s" % (HTTP_PORT, MACHINE.msg), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MACHINE.running = False
        if MACHINE.ser is not None:
            try:
                MACHINE.ser.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
