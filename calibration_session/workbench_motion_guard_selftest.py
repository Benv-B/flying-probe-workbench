"""Exercise the real HTTP dispatch guard with fake hardware; never opens a port."""
import ast
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import threading
import unittest

source = Path(__file__).resolve().parents[1] / "laser_control" / "server.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
handler_tree = ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Handler"], type_ignores=[])
namespace = {"BaseHTTPRequestHandler": BaseHTTPRequestHandler, "DEFAULT_FEED": 1500}
exec(compile(handler_tree, str(source), "exec"), namespace)


class FakeMachine:
    def __init__(self):
        self.action_lock = threading.RLock()
        self.action_epoch = 7
        self.service_id = "this-process"
        self.stopping = False
        self.calls = []

    def cancel_camera_requests(self):
        self.action_epoch += 1

    def move_to(self, *args):
        self.calls.append(("move", args))

    def nudge(self, *args):
        self.calls.append(("nudge", args))

    def home(self):
        self.calls.append(("home",))

    def stop(self):
        self.calls.append(("stop",))

    def unlock(self, guard=None):
        acquired = []
        def another_thread():
            ok = self.action_lock.acquire(timeout=.3)
            acquired.append(ok)
            if ok:
                self.action_lock.release()
        t = threading.Thread(target=another_thread)
        t.start(); t.join(1)
        assert acquired == [True], "unlock must not hold the reader/stop lock"
        assert guard is None or guard()
        self.action_epoch += 1  # A stop arrives before the serial write.
        if guard is not None:
            assert not guard(), "a cancelled unlock must not write"
        self.calls.append(("unlock",))


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.machine = FakeMachine()
        namespace["MACHINE"] = self.machine
        self.handler = namespace["Handler"].__new__(namespace["Handler"])
        self.guard = {"expected_epoch": 7, "expected_service_id": "this-process"}

    def call(self, action, values=None):
        return self.handler._dispatch("/api/" + action, values or {})

    def test_late_home_after_stop_is_rejected(self):
        self.machine.action_epoch += 1
        self.assertIn("取消", self.call("home", self.guard))
        self.assertEqual(self.machine.calls, [])

    def test_delayed_request_after_process_restart_is_rejected(self):
        self.machine.service_id = "new-process"
        self.assertIn("取消", self.call("home", self.guard))
        self.assertEqual(self.machine.calls, [])

    def test_guarded_move_and_replay(self):
        values = {**self.guard, "x": 12, "y": 34, "f": 500}
        self.assertIsNone(self.call("move", values))
        self.assertEqual(self.machine.calls, [("move", (12, 34, 500))])
        self.assertIn("取消", self.call("move", values))
        self.assertEqual(len(self.machine.calls), 1)

    def test_guarded_home(self):
        self.assertIsNone(self.call("home", self.guard))
        self.assertEqual(self.machine.calls, [("home",)])

    def test_unlock_releases_lock_and_checks_cancel_before_write(self):
        self.assertIsNone(self.call("unlock", self.guard))
        self.assertEqual(self.machine.calls, [("unlock",)])

    def test_bad_guard_never_dispatches(self):
        for invalid in ({"expected_epoch": True, "expected_service_id": "this-process"},
                        {"expected_epoch": 7}, {"expected_service_id": "this-process"}):
            self.assertIn("取消", self.call("home", invalid))
        self.assertEqual(self.machine.calls, [])

    def test_legacy_clients_still_work(self):
        self.assertIsNone(self.call("move", {"x": 12, "y": 34, "f": 500}))
        self.assertEqual(self.machine.calls, [("move", (12, 34, 500))])

    def test_stop_is_not_rejected_by_stale_epoch(self):
        self.assertIsNone(self.call("stop", {"expected_epoch": -1}))
        self.assertEqual(self.machine.calls, [("stop",)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
