"""Homing protocol regressions using in-memory serial messages, never real hardware."""
import pathlib
import runpy
import threading
import time
import unittest

# Reuse the AST-only loader and fake port fixtures; importing server.py is deliberately avoided.
fixture = runpy.run_path(str(pathlib.Path(__file__).with_name("motion_reconnect_selftest.py")))
Machine = fixture["Machine"]
namespace = fixture["namespace"]


class TestThread:
    workers = []

    def __init__(self, target=None, args=(), **kwargs):
        self.target, self.args = target, args

    def start(self):
        if self.target.__name__ == "run":
            worker = threading.Thread(target=self.target, args=self.args)
            self.workers.append(worker)
            worker.start()


namespace["threading"].Thread = TestThread


def wait_for(predicate, timeout=1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached")


class HomingTests(unittest.TestCase):
    def setUp(self):
        self.machine = Machine("fake-controller", 115200)
        self.machine.initializing = False
        self.machine.state = "Idle"
        self.machine.x, self.machine.y = 157, 125
        self.machine.homed = True
        self.machine.report_inches = False
        self.writes = []
        self.respond = lambda data: None

        def write(data):
            self.writes.append(data)
            self.respond(data)
        self.machine._write = write

    def tearDown(self):
        if self.machine.homing:
            self.machine._invalidate_position("test cleanup")
        for worker in TestThread.workers:
            worker.join(1)
            self.assertFalse(worker.is_alive(), "homing waiter did not wake")
        TestThread.workers.clear()

    def begin(self):
        self.assertIsNone(self.machine.home())
        wait_for(lambda: b"$H\n" in self.writes)

    def success(self, data):
        if data == b"$H\n":
            self.machine._handle("<Home|MPos:-10,10,0>")
            self.machine._handle("ok")
            self.machine._handle("<Idle|MPos:0,300,0>")

    def initialize_after_reset(self):
        previous = self.respond
        def respond(data):
            if data == b"$$\n":
                self.machine._handle("$13=0")
            if data.endswith(b"\n"):
                self.machine._handle("ok")
        self.respond = respond
        self.machine._recover_modes()
        self.respond = previous
        self.assertFalse(self.machine.initializing)

    def test_ack_then_idle_confirms_only_this_attempt(self):
        self.respond = self.success
        self.begin()
        wait_for(lambda: not self.machine.homing)
        self.assertTrue(self.machine.homed)
        self.assertEqual(self.machine.msg, "回零完成")

    def test_idle_without_ack_and_timeout_never_succeed(self):
        self.begin()
        self.assertFalse(self.machine.homed)
        self.machine.state = "Unknown"
        self.machine._handle("<Idle|MPos:0,0,0>")
        self.assertFalse(self.machine.homed)
        self.assertTrue(self.machine.homing)
        self.machine.homing_since = time.monotonic() - 91
        self.machine._check_homing_timeout()
        self.assertFalse(self.machine.homed or self.machine.homing or self.machine.command_synced)
        self.assertIn("超时", self.machine.msg)
        self.machine._handle("ok")
        self.assertFalse(self.machine.homed)
        self.assertIn("急停", self.machine.home())
        self.assertEqual(self.writes.count(b"$H\n"), 1)

    def test_ack_without_later_idle_is_not_completion(self):
        self.begin()
        self.machine._handle("ok")
        self.assertFalse(self.machine.homed)
        self.assertTrue(self.machine.homing)
        self.machine._handle("<Idle|MPos:0,300,0>")
        self.assertTrue(self.machine.homed)

    def test_alarm_and_error_wake_waiter_and_require_reset(self):
        self.begin()
        self.machine._handle("ALARM:9")
        self.assertFalse(self.machine.homing or self.machine.homed or self.machine.command_synced)
        self.assertIn("ALARM:9", self.machine.msg)
        self.assertIn("急停", self.machine.home())
        self.machine._handle("Grbl test ['$' for help]")
        self.machine._handle("<Idle|MPos:0,0,0>")
        for worker in TestThread.workers:
            worker.join(1)
        self.initialize_after_reset()
        self.begin()
        self.machine._handle("error:9")
        self.assertFalse(self.machine.homing or self.machine.homed or self.machine.command_synced)
        self.assertIn("error:9", self.machine.msg)

    def test_disconnect_cancels_attempt_and_old_reader_is_ignored(self):
        self.begin()
        port = self.machine.ser
        self.machine._drop(port, OSError("test unplug"))
        self.assertFalse(self.machine.homing or self.machine.homed)
        self.machine.ser = object()
        self.machine._handle("ok", source=port)
        self.machine._handle("<Idle|MPos:0,300,0>", source=port)
        self.assertFalse(self.machine.homed)

    def test_reset_requires_banner_and_always_invalidates_homed(self):
        self.machine.rt(b"\x18")
        self.assertFalse(self.machine.homed or self.machine.command_synced)
        self.machine._handle("ok")
        self.assertFalse(self.machine.command_synced)
        self.machine.initializing = True
        self.machine._handle("Grbl test ['$' for help]")
        self.assertTrue(self.machine.command_synced)
        self.assertFalse(self.machine.homed)
        self.assertTrue(self.machine.initializing)
        self.assertIsNone(self.machine.report_inches)
        self.assertIn("初始化", self.machine.home())

    def test_old_home_worker_cannot_change_new_success(self):
        entered, release = threading.Event(), threading.Event()
        real_send = self.machine.send_line
        first = [True]

        def delayed_send(*args, **kwargs):
            if first[0]:
                first[0] = False
                entered.set()
                release.wait(1)
                raise RuntimeError("old attempt failed")
            return real_send(*args, **kwargs)
        self.machine.send_line = delayed_send
        self.assertIsNone(self.machine.home())
        self.assertTrue(entered.wait(1))
        self.machine._handle("Grbl test ['$' for help]")
        self.machine._handle("<Idle|MPos:0,0,0>")
        # Do not let the delayed old homing worker intercept initialization.
        self.machine.send_line = real_send
        self.initialize_after_reset()
        self.respond = self.success
        self.begin()
        wait_for(lambda: self.machine.homed)
        release.set()
        for worker in TestThread.workers:
            worker.join(1)
        self.assertTrue(self.machine.homed)
        self.assertEqual(self.machine.msg, "回零完成")

    def test_explicit_stop_resets_even_when_not_homing(self):
        def respond(data):
            if data == b"!":
                self.machine._handle("<Hold:0|MPos:157,125,0>")
            elif data == b"\x18":
                self.machine._handle("Grbl test ['$' for help]")
                self.machine._handle("<Idle|MPos:0,0,0>")
            elif data.endswith(b"\n"):
                if data == b"$$\n":
                    self.machine._handle("$13=0")
                self.machine._handle("ok")
        self.respond = respond
        self.machine.stop()
        self.assertFalse(self.machine.homed or self.machine.homing)
        self.assertTrue(self.machine.command_synced)
        self.assertFalse(self.machine.report_inches)
        self.assertIn("重新回零", self.machine.msg)
        self.assertNotIn(b"$H\n", self.writes)

    def test_assume_homed_cannot_bypass_real_homing(self):
        self.machine.homed = False
        self.assertIn("不能跳过", self.machine.assume_homed())
        self.assertFalse(self.machine.homed)

    def test_plain_command_timeout_blocks_late_ack_reuse(self):
        with self.assertRaises(TimeoutError):
            self.machine.send_line("M5", timeout=0.01)
        self.machine._handle("ok")
        self.assertFalse(self.machine.command_synced or self.machine.homed)
        with self.assertRaisesRegex(RuntimeError, "急停"):
            self.machine.send_line("$H", timeout=0.01)
        self.assertNotIn(b"$H\n", self.writes)

    def test_regular_alarm_lock_error_is_terminal_and_does_not_lock_out_home(self):
        self.machine.state = "Alarm"
        self.respond = lambda data: self.machine._handle("error:9")
        with self.assertRaises(RuntimeError):
            self.machine.send_line("M5", timeout=0.1)
        self.assertTrue(self.machine.command_synced)
        self.assertFalse(self.machine.homed)
        self.respond = self.success
        self.begin()
        wait_for(lambda: self.machine.homed)

    def test_partial_write_failure_requires_reset(self):
        def fail_write(data):
            raise OSError("mock partial write")
        self.machine._write = fail_write
        with self.assertRaises(OSError):
            self.machine.send_line("M5", timeout=0.1)
        self.assertFalse(self.machine.command_synced or self.machine.homed)
        self.assertIn("急停", self.machine.home())


if __name__ == "__main__":
    unittest.main(verbosity=2)
