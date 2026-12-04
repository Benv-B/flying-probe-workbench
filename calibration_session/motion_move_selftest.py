"""Move-target visibility checks using in-memory serial messages, never real hardware."""
import pathlib
import runpy
import threading
import time
import unittest

# Reuse the AST-only loader and fake port fixtures; importing server.py is deliberately avoided.
fixture = runpy.run_path(str(pathlib.Path(__file__).with_name("motion_reconnect_selftest.py")))
Machine = fixture["Machine"]


def wait_for(predicate, timeout=1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached")


def report(state, x, y):
    return "<%s|MPos:%.3f,%.3f,0.000|FS:0,0>" % (state, x, y)


class MoveTests(unittest.TestCase):
    def setUp(self):
        m = self.machine = Machine("fake-controller", 115200)
        m.initializing = False
        m.state = "Idle"
        m.x, m.y = 100.0, 100.0
        m.homed = True
        m.report_inches = False
        m.writes = []

        def write(data):
            m.writes.append(data.decode())
            m._handle("ok")
        m._write = write
        m.LOST_S = 0.2
        self.worker = threading.Thread(target=m._mover)
        self.worker.start()

    def tearDown(self):
        self.machine.running = False
        self.machine.target_event.set()
        self.worker.join(2)
        self.assertFalse(self.worker.is_alive())

    def moves(self):
        return [w for w in self.machine.writes if "G1" in w]

    def settle(self):
        time.sleep(0.15)

    def test_target_kept_until_fresh_idle_at_target(self):
        m = self.machine
        m.LOST_S = 5.0
        self.assertIsNone(m.move_to(110, 100, 1500))
        wait_for(lambda: len(self.moves()) == 1)
        self.settle()
        self.assertIsNotNone(m.target)  # no report since the G1: still the stale Idle
        m._handle(report("Idle", 100, 100))  # fresh Idle, but not at the target and not lost yet
        self.settle()
        self.assertIsNotNone(m.target)
        m._handle(report("Run", 104, 100))
        self.settle()
        self.assertIsNotNone(m.target)
        m._handle(report("Idle", 110, 100))
        wait_for(lambda: m.target is None)
        self.assertEqual(len(self.moves()), 1)

    def test_lost_move_clears_with_message_and_no_resend(self):
        m = self.machine
        m.LOST_S = 0.3
        m.move_to(110, 100, 1500)
        wait_for(lambda: len(self.moves()) == 1)
        m._handle(report("Idle", 100, 100))
        self.settle()
        self.assertIsNotNone(m.target)
        time.sleep(0.2)
        m._handle(report("Idle", 100, 100))
        wait_for(lambda: m.target is None)
        self.assertEqual(m.msg, "移动未到达目标位置，请检查后重试")
        self.settle()
        self.assertEqual(len(self.moves()), 1)

    def test_second_move_during_move_is_sent(self):
        m = self.machine
        m.move_to(105, 100, 1500)
        wait_for(lambda: len(self.moves()) == 1)
        m._handle(report("Run", 101, 100))
        m.move_to(108, 100, 1500)
        wait_for(lambda: len(self.moves()) == 2)
        self.assertIn("X108.000", self.moves()[1])
        self.assertIsNotNone(m.target)
        m._handle(report("Idle", 108, 100))
        wait_for(lambda: m.target is None)

    def test_target_equal_to_current_position_clears(self):
        m = self.machine
        m.move_to(100, 100, 1500)
        wait_for(lambda: m.target is None)
        self.assertEqual(self.moves(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
