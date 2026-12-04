"""Isolated reconnect checks: no serial hardware, token file or motion commands."""
import ast
import math
import pathlib
import queue
import re
import sys
import threading
import time
import types
from unittest.mock import patch


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "laser_control" / "server.py"


class DormantThread:
    def __init__(self, *args, **kwargs):
        self.target = kwargs.get("target")

    def start(self):
        pass


class FakeSerial:
    def __init__(self, port, baud, **kwargs):
        self.port = port
        self.closed = False
        self.writes = []

    def close(self):
        self.closed = True

    def write(self, data):
        self.writes.append(data)


ports = []
opened = []


def serial_factory(port, baud, **kwargs):
    instance = FakeSerial(port, baud, **kwargs)
    opened.append(instance)
    return instance


serial_module = types.ModuleType("serial")
serial_module.Serial = serial_factory
serial_tools = types.ModuleType("serial.tools")
list_ports = types.ModuleType("serial.tools.list_ports")
list_ports.comports = lambda: [types.SimpleNamespace(device=name, vid=0x1A86, pid=0x7523) for name in ports]
serial_tools.list_ports = list_ports
serial_module.tools = serial_tools

tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
names = {"Machine", "MotionCancelled", "find_machine_port", "clampf"}
selected = ast.Module(body=[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names], type_ignores=[])
namespace = {
    "SERVICE_ID": "test-motion-service",
    "serial": serial_module, "math": math, "queue": queue, "re": re, "time": time,
    "threading": types.SimpleNamespace(Thread=DormantThread, Lock=threading.Lock, RLock=threading.RLock, Event=threading.Event),
    "PORT_NAME": "", "MACHINE_USB_IDS": {(0x1A86, 0x7523)}, "RECONNECT_S": 0.01,
    "HOMING_TIMEOUT_S": 90, "X_MIN": 1, "X_MAX": 299, "Y_MIN": 1, "Y_MAX": 299,
    "MIN_FEED": 300, "MAX_FEED": 6000, "LEAD_MM": 8,
}
exec(compile(selected, str(SOURCE), "exec"), namespace)
Machine = namespace["Machine"]


def wait_for(predicate, message, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def poller_check(start_connected):
    machine = Machine.__new__(Machine)
    machine.action_lock = threading.RLock()
    machine.running = True
    machine.connected = start_connected
    machine.homing = False
    machine.homing_since = 0
    machine.state = "Idle"
    machine.hold_ok = False
    machine.last_resume = 0
    commands = []
    machine.rt = commands.append
    worker = threading.Thread(target=machine._poller)
    worker.start()
    try:
        if not start_connected:
            time.sleep(0.18)
            assert worker.is_alive() and not commands
            machine.connected = True
        wait_for(lambda: len(commands) >= 2, "connected controller was not queried")
        machine.connected = False
        time.sleep(0.18)
        count = len(commands)
        time.sleep(0.18)
        assert worker.is_alive(), "poller exited on disconnection"
        assert len(commands) == count, "poller queried while disconnected"
        machine.connected = True
        wait_for(lambda: len(commands) > count, "poller did not resume after reconnect")
        assert set(commands) == {b"?"}, "poller sent a movement or homing command"
    finally:
        machine.running = False
        worker.join(1)
        assert not worker.is_alive()


checks = []
with patch.dict(sys.modules, {"serial": serial_module, "serial.tools": serial_tools, "serial.tools.list_ports": list_ports}):
    ports[:] = ["/dev/ttyUSB0"]
    machine = Machine("", 115200)
    first = machine.ser
    machine.x, machine.y = 157, 125
    machine.target, machine.cmd_pos = (160, 130, 1500), (160, 130)
    machine.homed = machine.homing = True
    machine.homing_since = time.time()
    machine.report_inches = False
    machine.pn = "X"
    machine.target_event.set()
    original_epoch = machine.action_epoch
    machine._drop(first, OSError("mock unplug"))
    assert not machine.connected and not machine.homed and not machine.homing
    assert machine.x is None and machine.y is None and machine.cmd_pos is None
    assert machine.target is None and not machine.target_event.is_set()
    assert machine.report_inches is None and machine.state == "Disconnected" and machine.pn == ""
    assert machine.action_epoch == original_epoch + 1 and first.closed
    assert machine.replies.get_nowait() == "error:disconnected"
    checks.append("disconnect clears old positions, units, homing and pending camera epoch")

    ports[:] = ["/dev/ttyUSB1"]
    machine.open_port()
    assert machine.port == "/dev/ttyUSB1" and machine.ser.port == "/dev/ttyUSB1"
    assert machine.connected and machine.state == "Unknown" and machine.report_inches is None
    second = machine.ser
    current_epoch = machine.action_epoch
    machine._drop(first, OSError("late old reader failure"))
    assert machine.connected and machine.ser is second and not second.closed
    assert machine.action_epoch == current_epoch
    checks.append("auto discovery follows changed tty number; old reader cannot drop new port")

    explicit = Machine("/dev/explicit-controller", 115200)
    explicit._drop(explicit.ser, OSError("mock unplug"))
    ports[:] = ["/dev/ttyUSB2"]
    explicit.open_port()
    assert explicit.port == "/dev/explicit-controller"
    namespace["PORT_NAME"] = "/dev/serial/by-id/mock-controller"
    environment_override = Machine("", 115200)
    environment_override._drop(environment_override.ser, OSError("mock unplug"))
    environment_override.open_port()
    assert environment_override.port == "/dev/serial/by-id/mock-controller"
    namespace["PORT_NAME"] = ""
    checks.append("constructor and LASER_PORT overrides stay fixed")

    ports.clear()
    initially_absent = Machine("", 115200)
    assert not initially_absent.connected
    ports[:] = ["/dev/ttyUSB3"]
    initially_absent.open_port()
    assert initially_absent.connected and initially_absent.port == "/dev/ttyUSB3"
    checks.append("controller absent at startup can be discovered later")

poller_check(True)
checks.append("running poller survives disconnect and resumes status queries")
poller_check(False)
checks.append("poller started offline stays alive and begins queries on connect")
assert all(not instance.writes for instance in opened), "port lifecycle wrote hardware commands"

import json
print(json.dumps({"passed": len(checks), "checks": checks, "hardware_access": False}, ensure_ascii=False, indent=2))
