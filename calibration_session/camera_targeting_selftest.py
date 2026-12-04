"""No serial/network: mapping-to-motion boundaries and pending-command cancellation."""
import importlib.util
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent / "laser_control"
sys.path.insert(0, str(ROOT))
from camera_targeting import CameraTargeting, TargetError


class FakeMachine:
    def __init__(self):
        self.action_lock = threading.RLock()
        self.action_epoch = 0
        self.state = "Idle"
        self.target = None
        self.report_inches = False
        self.error = None
        self.moves = []

    def _ready_error(self):
        return self.error

    def move_to(self, x, y, f):
        self.moves.append((x, y, f))
        return None


class FakeVision:
    def __init__(self):
        self.entered = threading.Event()
        self.release = None
        self.xy = [157.04, 126.66]
        self.fail = False

    def request(self, path, body=None):
        self.entered.set()
        if self.release:
            assert self.release.wait(2)
        if self.fail:
            raise TargetError("标定失效")
        return {"ok": True, "xy": self.xy, "resolution": [1920, 1080], "revision": 18}


BODY = {"px": [1033, 423], "resolution": [1920, 1080], "revision": 18, "f": 1500}
LIMITS = [1, 299, 1, 299]


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine()
        self.vision = FakeVision()
        self.targeting = CameraTargeting(self.vision)

    def call(self, body=BODY):
        return self.targeting.move(self.machine, body, LIMITS)

    def test_valid(self):
        self.assertEqual(self.call()["xy"], self.vision.xy)
        self.assertEqual(self.machine.moves, [(157.04, 126.66, 1500)])

    def test_workbench_stale_epoch_or_process_rejected(self):
        self.machine.service_id = "current-process"
        for extra in ({"expected_epoch": 1, "expected_service_id": "current-process"},
                      {"expected_epoch": 0, "expected_service_id": "previous-process"},
                      {"expected_epoch": True, "expected_service_id": "current-process"}):
            with self.assertRaisesRegex(TargetError, "取消"):
                self.call({**BODY, **extra})
        self.assertEqual(self.machine.moves, [])
        self.assertFalse(self.vision.entered.is_set())

    def test_workbench_valid_guard_consumed_on_accept(self):
        self.machine.service_id = "current-process"
        guarded = {**BODY, "expected_epoch": 0, "expected_service_id": "current-process"}
        self.call(guarded)
        self.assertEqual(self.machine.action_epoch, 1)
        with self.assertRaisesRegex(TargetError, "取消"):
            self.call(guarded)
        self.assertEqual(len(self.machine.moves), 1)

    def test_bounds_not_clamped(self):
        for xy in ([-1, 120], [120, 301], [float("nan"), 50]):
            self.vision.xy = xy
            with self.assertRaises(TargetError): self.call()
        self.assertEqual(self.machine.moves, [])

    def test_bad_pixels_and_revision(self):
        for overrides in ({"px": [True, 1]}, {"px": [1920, 1]}, {"px": [float("inf"), 1]},
                          {"resolution": [0, 1080]}, {"revision": True}, {"revision": 17}):
            with self.assertRaises(TargetError): self.call({**BODY, **overrides})
        self.assertEqual(self.machine.moves, [])

    def test_not_ready(self):
        for state in ("Run", "Home", "Alarm"):
            self.machine.state = state
            with self.assertRaises(TargetError): self.call()
        self.machine.state = "Idle"
        for error in ("请先回零", "串口未连接", "正在急停"):
            self.machine.error = error
            with self.assertRaises(TargetError): self.call()
        self.machine.error = None
        self.machine.report_inches = None
        with self.assertRaises(TargetError): self.call()
        self.assertEqual(self.machine.moves, [])

    def test_failed_vision(self):
        self.vision.fail = True
        with self.assertRaisesRegex(TargetError, "标定失效"): self.call()
        self.assertEqual(self.machine.moves, [])

    def test_cancel_pending_and_reject_double_click(self):
        self.vision.release = threading.Event()
        result = []
        def run():
            try: self.call()
            except TargetError as exc: result.append(str(exc))
        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(self.vision.entered.wait(1))
        with self.assertRaisesRegex(TargetError, "上一次"): self.call()
        # The same epoch change is used by stop, homing and manual-motion actions.
        with self.machine.action_lock: self.machine.action_epoch += 1
        self.vision.release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIn("取消", result[0])
        self.assertEqual(self.machine.moves, [])


class SenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        destination = Path(cls.directory.name) / "server.py"
        destination.write_text((ROOT / "server.py").read_text(encoding="utf-8"), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("motion_test_server", destination)
        cls.server = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"serial": ModuleType("serial")}):
            spec.loader.exec_module(cls.server)

    @classmethod
    def tearDownClass(cls): cls.directory.cleanup()

    def machine(self):
        machine = self.server.Machine.__new__(self.server.Machine)
        machine.action_lock = threading.RLock()
        machine.action_epoch = machine.target_epoch = 0
        machine.cmd_lock = threading.Lock()
        machine.replies = queue.Queue()
        machine.target_event = threading.Event()
        machine.target_event.set()
        machine.target = (120, 130, 1500)
        machine.cmd_pos = (100, 100)
        machine.x = machine.y = 100
        machine.state = "Idle"
        machine.running = machine.connected = machine.homed = True
        machine.stopping = machine.homing = False
        machine.last_send = 0
        return machine

    def test_machine_coordinate_command(self):
        m = self.machine()
        writes = []
        def write(data):
            writes.append(data.decode())
            m.running = False
            m.replies.put("ok")
        m._write = write
        m._mover()
        self.assertEqual(writes, ["G21 G90 G94 G53 G1 X120.000 Y130.000 F1500\n"])

    def test_cancel_before_serial_write(self):
        m = self.machine()
        writes = []
        m._write = writes.append
        entered = threading.Event()
        original = m.send_line
        def send(*args, **kwargs):
            entered.set()
            return original(*args, **kwargs)
        m.send_line = send
        m.cmd_lock.acquire()
        thread = threading.Thread(target=m._mover)
        thread.start()
        self.assertTrue(entered.wait(1))
        with m.action_lock:
            m.action_epoch += 1
            m.target = None
            m.running = False
        m.cmd_lock.release()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(writes, [])

    def test_late_ack_does_not_restore_stopped_target(self):
        m = self.machine()
        def write(data):
            with m.action_lock:
                m.action_epoch += 1
                m.target = m.cmd_pos = None
                m.running = False
            m.replies.put("ok")
        m._write = write
        m._mover()
        self.assertIsNone(m.cmd_pos)
        self.assertIsNone(m.target)

    def test_report_units(self):
        m = self.machine()
        m._handle("$13=0")
        self.assertIs(m.report_inches, False)
        m._handle("$13=1")
        self.assertIs(m.report_inches, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
