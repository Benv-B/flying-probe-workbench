"""Offline workbench integration tests. Every motion call is a fake; no hardware.

Run with the Pi vision venv or another Python containing Flask/OpenCV/numpy.
Use --module-dir to test staged source without altering the running service.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--module-dir")
options, rest = parser.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, options.module_dir or str(Path(__file__).resolve().parent.parent / "flying_probe_vision"))

from flask import Flask
import head_centering as hc
import needle as nd
import workbench as wb

GUARD = {"expected_epoch": 17, "expected_service_id": "fake-process-service-id-01"}


class FakeMotion:
    def __init__(self):
        self.token = None
        self.reads, self.posts = [], []
        self.stop_count = 0
        self.on_status = self.on_post = None
        self.read_error = self.camera_error = self.post_error = False
        self.post_result = {"ok": True}
        self.state = dict(connected=True, homed=True, state="Idle", x=150., y=150., target=None,
                          command_synced=True, report_inches=False, initializing=False, homing=False,
                          limits=[1., 299., 1., 299.], feed={"min": 300, "max": 6000, "default": 3000}, msg="ready",
                          action_epoch=17, service_id=GUARD["expected_service_id"])
        self.targeting = dict(ready=True, reason="", revision=7, resolution=[1920, 1080], validation_mm=.8)

    def connect(self):
        if self.read_error:
            raise hc.CenterError("offline")
        self.reads.append("/")
        self.token = "upstream-secret-not-for-browser"

    def _request(self, path, body=None, timeout=2.):
        if body is None:
            self.reads.append(path)
            if self.read_error:
                raise hc.CenterError("offline")
            if path == "/api/status":
                if self.on_status:
                    self.on_status()
                return json.dumps(self.state)
            if path == "/api/camera/status":
                if self.camera_error:
                    raise hc.CenterError("mapping unavailable")
                return json.dumps(self.targeting)
            raise AssertionError("unexpected read: "+path)
        self.posts.append((path, copy.deepcopy(body)))
        if self.on_post:
            self.on_post(path, body)
        if self.post_error:
            raise hc.CenterError("lost response")
        return json.dumps(self.post_result)

    def status(self):
        return self.state.copy()

    def stop(self):
        self.stop_count += 1
        self.state["homed"] = False


class FakeRack:
    """Stands in for rack.py: the same output lines; a negative distance raises the needle.

    Like the real script it refuses a command of zero or over 20 mm without moving, and it can be told
    to fail on the Nth command (fail_on) to test a travel that is cut short part-way."""
    def __init__(self):
        self.position, self.calls, self.fail, self.fail_on = 1500, [], False, None

    def __call__(self, command, cwd, capture_output, text, timeout):
        self.calls.append(command[1:])
        if self.fail or (self.fail_on is not None and len(self.calls) == self.fail_on):
            return subprocess.CompletedProcess(command, 1, "", "Traceback (most recent call last):\nSerialException: port busy\n")
        mm, start = float(command[3]), self.position
        if command[2] == "move" and mm != 0 and not 0 < abs(mm) <= 20.0:
            return subprocess.CompletedProcess(command, 1, f"position={start} voltage=7.8V temp=27C torque=1 moving=0\n",
                                               "mm must be non-zero and within +/-20.0\n")
        self.position = start + round(mm * 4096 / (math.pi * 24))
        return subprocess.CompletedProcess(command, 0, (
            f"position={start} voltage=7.8V temp=27C torque=1 moving=0\n"
            f"start={start} target={self.position} ({mm:.3f} mm, 0.0 deg)\nreached {self.position} (error +0 counts)\n"), "")


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.motion = FakeMotion()
        self.head = hc.HeadCentering(lambda: None, motion=self.motion, log_dir=self.temp.name)
        self.rack = FakeRack()
        servo = Path(self.temp.name) / "servo_control"
        servo.mkdir()
        (servo / "rack.py").write_text("", encoding="utf-8")
        self.limits_file = Path(self.temp.name) / "needle_limits.json"
        self.needle = nd.Needle(directory=servo, limits_file=self.limits_file, run=self.rack)
        self.bp = wb.make_blueprint(self.head, motion=self.motion, needle=self.needle)
        self.service = self.bp.workbench
        self.app = Flask(__name__)
        self.app.register_blueprint(self.bp)
        self.client = self.app.test_client()
        self.headers = {"X-Workbench-Token": self.service.token, "Origin": "http://localhost"}
        self.network_guard = patch.object(hc.MotionHTTP, "_request", side_effect=AssertionError("real network forbidden"))
        self.network_guard.start()

    def tearDown(self):
        self.network_guard.stop()
        self.temp.cleanup()

    def post(self, action, data=None):
        return self.client.post("/api/workbench/"+action, json={} if data is None else data, headers=self.headers)

    def test_01_state_is_read_only_and_does_not_leak_motion_token(self):
        result = self.client.get("/api/workbench/state")
        self.assertEqual(result.status_code, 200)
        data = result.get_json()
        self.assertEqual(data["motion"]["x"], 150)
        self.assertEqual(data["global_targeting"]["revision"], 7)
        self.assertEqual(data["token"], self.service.token)
        self.assertNotIn(self.motion.token, result.get_data(as_text=True))
        self.assertEqual(self.motion.posts, [])
        self.assertEqual(self.motion.stop_count, 0)
        self.assertEqual(result.headers["Cache-Control"], "no-store")

    def test_02_every_mutation_requires_token(self):
        for action in ("home", "unlock", "move", "nudge", "global_move", "stop"):
            with self.subTest(action=action):
                response = self.client.post("/api/workbench/"+action, json={})
                self.assertEqual(response.status_code, 403)
        self.assertEqual(self.motion.posts, [])
        self.assertEqual(self.motion.stop_count, 0)

    def test_03_cross_origin_mutations_rejected(self):
        headers = dict(self.headers, Origin="https://unrelated.invalid")
        response = self.client.post("/api/workbench/home", json={}, headers=headers)
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.motion.posts, [])

    def test_04_no_raw_gcode_or_arbitrary_path(self):
        for action in ("assume_homed", "gcode", "http://example.invalid", "diagnostics"):
            with self.subTest(action=action):
                self.assertEqual(self.post(action, {"command": "$H"}).status_code, 404)
        self.assertEqual(self.motion.posts, [])

    def test_05_move_requires_finite_non_boolean_numbers(self):
        for value in (True, False, None, "150", float("nan"), float("inf")):
            with self.subTest(value=value):
                self.assertEqual(self.post("move", {"x": value, "y": 150}).status_code, 400)
        self.assertEqual(self.motion.posts, [])
        self.assertFalse(self.head.state["busy"])

    def test_06_bounds_and_feed_rejected_not_clamped(self):
        for data in ({"x": 0, "y": 150}, {"x": 150, "y": 300}, {"x": 150, "y": 150, "f": 299},
                     {"x": 150, "y": 150, "f": 6001}):
            self.assertEqual(self.post("move", data).status_code, 400)
        self.assertEqual(self.motion.posts, [])

    def test_07_unknown_fields_and_non_object_rejected(self):
        self.assertEqual(self.post("home", {"command": "$H"}).status_code, 400)
        self.assertEqual(self.post("move", {"x": 150, "y": 150, "base_url": "anything"}).status_code, 400)
        self.assertEqual(self.post("move", []).status_code, 400)
        self.assertEqual(self.motion.posts, [])

    def test_08_move_invalidates_frozen_reference_before_dispatch(self):
        self.head.reference = object()
        self.head.fiducial = object()
        self.head.update(prepared=False, reference_id="old", reference_url="old", reference_purpose="centering")
        def assert_invalid(path, body):
            self.assertIsNone(self.head.reference)
            self.assertIsNone(self.head.fiducial)
            self.assertIsNone(self.head.m)
            self.assertFalse(self.head.state["prepared"])
            self.assertIsNone(self.head.state["reference_id"])
            self.assertEqual(self.head.state["phase"], "idle")
            self.assertTrue(self.head.state["busy"])
        self.motion.on_post = assert_invalid
        response = self.post("move", {"x": 151, "y": 152, "f": 900})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.motion.posts, [("/api/move", {"x": 151., "y": 152., "f": 900., **GUARD})])
        self.assertFalse(self.head.state["busy"])

    def test_08b_manual_move_keeps_the_calibrated_matrix(self):
        j = np.asarray([[2.0, -19.0], [-21.0, -1.5]])
        self.head.reference = object()
        self.head.fiducial = object()
        self.head.j, self.head.m = j, -np.linalg.inv(j)
        self.head.one_sided = True
        self.head.tip_mark = np.asarray([150.0, 150.0])
        self.head.update(prepared=True, reference_id="old", reference_url="old", reference_purpose="centering",
                         calibration={"source": "saved"})
        seen = []
        self.motion.on_post = lambda path, body: seen.append((self.head.state["prepared"], self.head.m is not None,
                                                              self.head.reference))
        for action, data in (("move", {"x": 151, "y": 152}), ("nudge", {"dx": 1, "dy": 0}), ("home", {}),
                             ("global_move", {"px": [200, 300], "resolution": [1920, 1080], "revision": 7})):
            with self.subTest(action=action):
                self.head.reference = object()
                self.assertEqual(self.post(action, data).status_code, 200)
        self.assertEqual(seen, [(True, True, None)] * 4)
        state = self.head.state
        self.assertTrue(state["prepared"])
        np.testing.assert_array_equal(self.head.j, j)
        np.testing.assert_allclose(self.head.m @ j, -np.eye(2), atol=1e-12)
        self.assertEqual(state["calibration"], {"source": "saved"})
        self.assertIsNone(state["reference_id"])
        self.assertIsNone(self.head.reference)
        self.assertIsNone(self.head.fiducial)
        self.assertEqual(state["phase"], "idle")
        self.assertIn("标定仍然有效", state["message"])
        # A jog between pricking the mark and centring on it keeps the mark, not the approach direction.
        self.assertFalse(self.head.one_sided)
        np.testing.assert_array_equal(self.head.tip_mark, [150.0, 150.0])

    def test_09_nudge_uses_checked_absolute_target(self):
        result = self.post("nudge", {"dx": 1.5, "dy": -.5, "f": 300})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.motion.posts, [("/api/move", {"x": 151.5, "y": 149.5, "f": 300., **GUARD})])

    def test_09b_nudge_from_home_position_moves_into_range(self):
        # Homing ends at (0, 300), outside the 1-299 range on both axes.
        self.motion.state.update(x=0., y=300.)
        self.assertEqual(self.post("nudge", {"dx": 1, "dy": 0, "f": 300}).status_code, 200)
        self.assertEqual(self.post("nudge", {"dx": 0, "dy": -.5, "f": 300}).status_code, 200)
        self.assertEqual(self.motion.posts, [("/api/move", {"x": 1., "y": 299., "f": 300., **GUARD})]*2)
        for outward in ({"dx": -1, "dy": 0}, {"dx": 0, "dy": 1}):
            self.assertEqual(self.post("nudge", outward).status_code, 400)
        self.assertEqual(len(self.motion.posts), 2)

    def test_10_nudge_limits_and_machine_bounds_enforced(self):
        for data in ({"dx": 51, "dy": 0}, {"dx": 0, "dy": 0}, {"dx": True, "dy": 0}):
            self.assertEqual(self.post("nudge", data).status_code, 400)
        self.motion.state["x"] = 299
        self.assertEqual(self.post("nudge", {"dx": 1, "dy": 0}).status_code, 400)
        self.assertEqual(self.motion.posts, [])

    def test_11_global_move_preserves_revision_contract(self):
        self.motion.post_result = {"ok": True, "xy": [42., 83.], "revision": 7}
        response = self.post("global_move", {"px": [200, 300], "resolution": [1920, 1080], "revision": 7, "f": 1200})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["result"]["xy"], [42, 83])
        self.assertEqual(self.motion.posts[0], ("/api/camera/move", {"px": [200., 300.], "resolution": [1920, 1080], "revision": 7, "f": 1200., **GUARD}))

    def test_12_invalid_global_coordinates_never_dispatch(self):
        base = {"px": [200, 300], "resolution": [1920, 1080], "revision": 7}
        for change in ({"px": [1920, 300]}, {"px": [-1, 0]}, {"revision": True}, {"revision": -1},
                       {"resolution": [1920., 1080]}, {"resolution": [0, 1080]}):
            self.assertEqual(self.post("global_move", dict(base, **change)).status_code, 400)
        self.assertEqual(self.motion.posts, [])

    def test_13_upstream_mapping_rejection_preserved_without_retry(self):
        self.motion.post_result = {"ok": False, "error": "标定版本已改变"}
        response = self.post("global_move", {"px": [200, 300], "resolution": [1920, 1080], "revision": 7})
        self.assertEqual(response.status_code, 409)
        self.assertIn("标定版本", response.get_json()["error"])
        self.assertEqual(len(self.motion.posts), 1)
        self.assertEqual(self.motion.stop_count, 0)

    def test_14_head_worker_blocks_manual_but_stop_still_works(self):
        self.head.update(busy=True)
        for action in ("home", "unlock", "move", "nudge", "global_move"):
            self.assertEqual(self.post(action).status_code, 409)
        self.assertEqual(self.motion.posts, [])
        self.assertEqual(self.post("stop").status_code, 200)
        self.assertEqual(self.motion.stop_count, 1)
        self.assertTrue(self.head.cancel.is_set())

    def test_15_pending_target_and_unknown_units_rejected(self):
        self.motion.state["target"] = [151, 150, 300]
        self.assertEqual(self.post("move", {"x": 151, "y": 150}).status_code, 409)
        self.motion.state["target"] = None
        self.motion.state["report_inches"] = None
        self.assertEqual(self.post("move", {"x": 151, "y": 150}).status_code, 409)
        self.assertEqual(self.motion.posts, [])

    def test_16_timeout_stops_once_never_replays(self):
        self.motion.post_error = True
        response = self.post("move", {"x": 151, "y": 150})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(len(self.motion.posts), 1)
        self.assertEqual(self.motion.stop_count, 1)
        self.assertFalse(self.head.state["prepared"])
        self.assertFalse(self.head.state["busy"])

    def test_17_offline_state_is_renderable(self):
        self.motion.read_error = True
        response = self.client.get("/api/workbench/state")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertFalse(data["motion"]["connected"])
        self.assertIsNone(data["motion"]["x"])
        self.assertFalse(data["global_targeting"]["ready"])
        self.assertEqual(self.motion.posts, [])

    def test_18_mapping_failure_keeps_motion_status(self):
        self.motion.camera_error = True
        data = self.client.get("/api/workbench/state").get_json()
        self.assertTrue(data["motion"]["connected"])
        self.assertFalse(data["global_targeting"]["ready"])
        self.assertEqual(self.motion.posts, [])

    def _thread_action(self, action, data):
        result = []
        def worker():
            try:
                result.append(self.service.action(action, data))
            except Exception as exc:
                result.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        return thread, result

    def test_19_stop_is_not_blocked_by_inflight_dispatch(self):
        entered, release = threading.Event(), threading.Event()
        def block(path, data):
            entered.set()
            if not release.wait(3):
                raise AssertionError("test gate not released")
        self.motion.on_post = block
        thread, result = self._thread_action("move", {"x": 151, "y": 150})
        self.assertTrue(entered.wait(1))
        stopper, stops = self._thread_action("stop", {})
        stopper.join(1)
        try:
            self.assertFalse(stopper.is_alive(), "stop waited on a network-held controller lock")
            self.assertEqual(self.motion.stop_count, 1)
            with self.assertRaises(hc.CenterError):
                self.head.selection()
        finally:
            release.set()
            thread.join(2)
        self.assertIsInstance(result[0], hc.CenterError)
        self.assertFalse(self.head.state["busy"])
        self.assertFalse(self.head.state["prepared"])
        self.assertEqual(self.head.state["phase"], "stopped")

    def test_20_stop_during_status_prevents_late_home_post(self):
        entered, release = threading.Event(), threading.Event()
        def block():
            entered.set()
            if not release.wait(3):
                raise AssertionError("test gate not released")
        self.motion.on_status = block
        thread, result = self._thread_action("home", {})
        self.assertTrue(entered.wait(1))
        self.service.action("stop", {})
        release.set()
        thread.join(2)
        self.assertEqual(self.motion.posts, [])
        self.assertEqual(self.motion.stop_count, 1)
        self.assertIsInstance(result[0], hc.CenterError)

    def test_21_second_manual_operation_cannot_replace_inflight_one(self):
        entered, release = threading.Event(), threading.Event()
        def block(path, data):
            entered.set()
            if not release.wait(3):
                raise AssertionError("test gate not released")
        self.motion.on_post = block
        thread, _ = self._thread_action("move", {"x": 151, "y": 150})
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaises(hc.CenterError):
                self.service.action("home", {})
            with self.assertRaises(hc.CenterError):
                self.head.selection()
        finally:
            release.set()
            thread.join(2)
        self.assertEqual(len(self.motion.posts), 1)

    def test_22_home_and_unlock_allow_only_idle_or_alarm(self):
        self.motion.state.update(homed=False, state="Alarm")
        self.assertEqual(self.post("home").status_code, 200)
        self.assertEqual(self.post("unlock").status_code, 200)
        self.motion.state.update(state="Run")
        self.assertEqual(self.post("home").status_code, 409)
        self.assertEqual(self.motion.posts, [("/api/home", dict(GUARD)), ("/api/unlock", dict(GUARD))])

    def test_23_older_motion_service_fails_closed_without_epoch(self):
        for changes in ({"action_epoch": None}, {"service_id": None}, {"action_epoch": True}, {"service_id": ""}):
            baseline = self.motion.state.copy()
            self.motion.state.update(changes)
            self.assertEqual(self.post("home").status_code, 503)
            self.motion.state = baseline
        self.assertEqual(self.motion.posts, [])

    def needle_state(self):
        return self.client.get("/api/workbench/state").get_json()["needle"]

    def test_24_needle_jog_runs_the_proven_rack_command(self):
        up = self.post("needle", {"direction": "up", "mm": 1})
        self.assertEqual(up.status_code, 200, up.get_json())
        self.assertEqual(self.rack.calls, [["rack.py", "move", "-1.000", "--delay", "0"]])
        self.assertEqual(up.get_json()["result"]["position"], 1500-54)
        self.assertEqual(self.post("needle", {"direction": "down", "mm": .5}).status_code, 200)
        self.assertEqual(self.rack.calls[-1], ["rack.py", "move", "0.500", "--delay", "0"])
        state = self.needle_state()
        self.assertEqual((state["available"], state["position"], state["stop"]), (True, 1500-54+27, None))
        self.assertEqual(self.motion.posts, [])

    def test_25_needle_rejects_bad_requests_and_reports_a_failed_script(self):
        for body in ({"direction": "sideways", "mm": 1}, {"direction": "up", "mm": 0}, {"direction": "up", "mm": 10.5},
                     {"direction": "up", "mm": "1"}, {"direction": "up", "mm": True}, {"mm": 1},
                     {"direction": "up", "mm": 1, "f": 9}):
            self.assertEqual(self.post("needle", body).status_code, 400, body)
        self.assertEqual(self.post("needle", {"direction": "up"}).status_code, 409)  # no limit to travel to
        self.assertEqual(self.client.post("/api/workbench/needle", json={"direction": "up", "mm": 1}).status_code, 403)
        for body in ({}, {"set": "middle"}, {"set": "top", "clear": True}, {"lower": "top"}, {"clear": False}):
            self.assertEqual(self.post("needle_limit", body).status_code, 400, body)
        self.assertEqual(self.rack.calls, [])
        self.rack.fail = True
        failed = self.post("needle", {"direction": "up", "mm": 1})
        self.assertEqual(failed.status_code, 503)
        self.assertIn("SerialException", failed.get_json()["error"])

    def teach(self, top=1000, floor=2100, pcb=2013):
        for name, position in (("top", top), ("floor", floor), ("pcb", pcb)):
            self.rack.position = position
            result = self.post("needle_limit", {"set": name})
            self.assertEqual(result.status_code, 200, result.get_json())
        return result.get_json()["needle"]

    def test_26_three_taught_limits_bound_the_needle(self):
        state = self.teach()
        self.assertEqual(state["limits"], {"top": 1000, "pcb": 2013, "floor": 2100})
        self.assertEqual((state["lower"], state["stop"]), ("pcb", "pcb"))
        self.assertAlmostEqual(state["height_mm"], 0, places=6)
        self.assertEqual(json.loads(self.limits_file.read_text(encoding="utf-8"))["limits"], state["limits"])
        # On the PCB already: no further descent, but the needle can always be raised.
        refused = self.post("needle", {"direction": "down", "mm": 1})
        self.assertEqual(refused.status_code, 409)
        self.assertIn("PCB 面", refused.get_json()["error"])
        self.assertEqual(self.post("needle", {"direction": "up", "mm": 2}).status_code, 200)
        # A step longer than the room left is shortened to end on the limit.
        down = self.post("needle", {"direction": "down", "mm": 10}).get_json()
        self.assertEqual(down["result"]["limit"], "pcb")
        self.assertAlmostEqual(down["result"]["mm"], 2, delta=.03)
        self.assertLessEqual(self.rack.position, 2013)
        self.assertGreaterEqual(self.rack.position, 2011)
        # With no board on the plate the base plate is the stop.
        self.assertEqual(self.post("needle_limit", {"lower": "floor"}).get_json()["needle"]["stop"], "floor")
        down = self.post("needle", {"direction": "down", "mm": 10}).get_json()
        self.assertEqual(down["result"]["limit"], "floor")
        self.assertTrue(2098 <= self.rack.position <= 2100)
        self.assertEqual(self.post("needle", {"direction": "down", "mm": .1}).status_code, 409)
        # Raising ends at the top limit.
        for _ in range(2):
            self.assertIsNone(self.post("needle", {"direction": "up", "mm": 10}).get_json()["result"]["limit"])
        self.assertEqual(self.post("needle", {"direction": "up", "mm": 10}).get_json()["result"]["limit"], "top")
        self.assertTrue(1000 <= self.rack.position <= 1002)
        self.assertEqual(self.post("needle", {"direction": "up", "mm": 1}).status_code, 409)

    def test_27_limits_survive_a_restart_keep_their_order_and_can_be_cleared(self):
        self.teach()
        reloaded = nd.Needle(directory=self.needle.directory, limits_file=self.limits_file, run=self.rack)
        self.assertEqual(reloaded.limits, {"top": 1000, "pcb": 2013, "floor": 2100})
        for name, position in (("pcb", 2150), ("floor", 1900), ("top", 2013), ("pcb", 1000)):
            self.rack.position = position
            self.assertEqual(self.post("needle_limit", {"set": name}).status_code, 409, name)
        self.assertEqual(self.needle.limits, reloaded.limits)
        cleared = self.post("needle_limit", {"clear": True}).get_json()["needle"]
        self.assertEqual(cleared["limits"], {"top": None, "pcb": None, "floor": None})
        self.rack.position = 2090
        self.assertEqual(self.post("needle", {"direction": "down", "mm": 5}).get_json()["result"]["mm"], 5)

    def test_28_a_position_changed_outside_the_page_is_read_again(self):
        self.teach()
        self.post("needle", {"direction": "up", "mm": 5})
        self.rack.position = 2000  # someone ran rack.py by hand
        self.needle.position_time -= nd.FRESH_S + 1
        self.rack.calls.clear()
        down = self.post("needle", {"direction": "down", "mm": 5}).get_json()
        self.assertEqual(self.rack.calls[0], ["rack.py", "move", "0.000", "--delay", "0"])
        self.assertEqual(down["result"]["limit"], "pcb")
        self.assertTrue(2011 <= self.rack.position <= 2013)

    def test_30_one_click_travels_to_the_limit(self):
        self.teach()
        up = self.post("needle", {"direction": "up"}).get_json()
        self.assertEqual((up["result"]["limit"], up["needle"]["position"]), ("top", 1000))
        down = self.post("needle", {"direction": "down"}).get_json()
        self.assertEqual(down["result"]["limit"], "pcb")
        self.assertTrue(2011 <= self.rack.position <= 2013)
        self.assertEqual(self.post("needle", {"direction": "down"}).status_code, 409)

    def test_31_xy_moves_raise_the_needle_to_the_top_first(self):
        self.teach()  # leaves the needle on the PCB
        self.rack.calls.clear()
        moved = self.post("move", {"x": 20, "y": 30})
        self.assertEqual(moved.status_code, 200, moved.get_json())
        self.assertTrue(moved.get_json()["needle_raised"])
        self.assertEqual(self.rack.calls, [["rack.py", "move", "-18.647", "--delay", "0"]])
        self.assertEqual(self.rack.position, 1000)
        self.assertEqual([path for path, _ in self.motion.posts], ["/api/move"])
        # Already up: nothing more is sent to the servo, whatever the XY action.
        for action, body in (("nudge", {"dx": 1, "dy": 0}), ("home", {}), ("global_move", {"px": [5, 6], "resolution": [1920, 1080], "revision": 7})):
            result = self.post(action, body)
            self.assertEqual(result.status_code, 200, result.get_json())
            self.assertFalse(result.get_json()["needle_raised"])
        self.assertEqual(len(self.rack.calls), 1)

    def test_32_xy_is_refused_when_the_needle_cannot_be_raised(self):
        self.teach()
        self.rack.fail = True
        for action, body in (("move", {"x": 20, "y": 30}), ("nudge", {"dx": 1, "dy": 0}), ("home", {})):
            self.assertEqual(self.post(action, body).status_code, 503, action)
        self.assertEqual(self.motion.posts, [])
        self.assertFalse(self.head.state["busy"])
        self.assertEqual(self.post("unlock").status_code, 200)  # unlocking does not move

    def test_33_without_a_top_limit_xy_moves_as_before(self):
        self.assertEqual(self.post("move", {"x": 20, "y": 30}).status_code, 200)
        self.assertEqual(self.rack.calls, [])

    def test_34_head_operations_raise_the_needle_before_their_first_move(self):
        self.assertEqual(self.head.clear_needle, self.needle.clear)
        calls = []
        self.head.clear_needle = lambda: calls.append("raise")
        self.head.last_xy = np.array([150., 150.])
        self.head.origin = self.head.last_xy.copy()
        self.head.camera = lambda: None
        self.head.status = lambda: ({}, np.array([150., 150.]))
        self.head.motion.move = lambda target, feed: (_ for _ in ()).throw(hc.CenterError("stop here"))
        for _ in range(2):
            with self.assertRaises(hc.CenterError):
                self.head.move_step([150.5, 150.])
        self.assertEqual(calls, ["raise"])  # once per operation
        with self.head.lock:
            self.head._begin("tip_moving", "…", lambda: None)
            self.assertFalse(self.head.needle_cleared)
        for worker in threading.enumerate():
            if worker.name == "head-centering":
                worker.join(5)

    def test_29_lowering_waits_for_the_head_but_raising_does_not(self):
        self.head.update(busy=True)
        self.assertEqual(self.post("needle", {"direction": "down", "mm": 1}).status_code, 409)
        self.assertEqual(self.rack.calls, [])
        self.assertEqual(self.post("needle", {"direction": "up", "mm": 1}).status_code, 200)

    def test_35_auto_raise_switch_defaults_on_and_is_validated(self):
        self.assertTrue(self.needle_state()["auto_raise"])
        for body in ({"auto_raise": "false"}, {"auto_raise": 0}, {"auto_raise": None}, {"auto_raise": False, "clear": True},
                     {"auto_raise": False, "set": "top"}):
            self.assertEqual(self.post("needle_limit", body).status_code, 400, body)
        self.assertTrue(self.needle_state()["auto_raise"])
        self.assertEqual(self.rack.calls, [])

    def test_36_with_auto_raise_off_xy_moves_without_touching_the_servo(self):
        self.teach()  # the needle is on the PCB, a raise would be needed
        calls = len(self.rack.calls)
        off = self.post("needle_limit", {"auto_raise": False})
        self.assertEqual(off.status_code, 200)
        self.assertFalse(off.get_json()["needle"]["auto_raise"])
        self.assertEqual(off.get_json()["needle"]["limits"], {"top": 1000, "pcb": 2013, "floor": 2100})  # limits kept
        for action, body in (("move", {"x": 20, "y": 30}), ("nudge", {"dx": 1, "dy": 0}), ("home", {}),
                             ("global_move", {"px": [5, 6], "resolution": [1920, 1080], "revision": 7})):
            result = self.post(action, body)
            self.assertEqual(result.status_code, 200, (action, result.get_json()))
            self.assertFalse(result.get_json()["needle_raised"], action)
        self.assertEqual(len(self.rack.calls), calls)  # no servo command at all
        self.assertEqual(self.rack.position, 2013)  # the needle stayed down
        # A servo that cannot move no longer blocks XY while the switch is off.
        self.rack.fail = True
        self.assertEqual(self.post("move", {"x": 21, "y": 31}).status_code, 200)
        # The head operations' hook is the same method and honours the same switch.
        self.rack.fail = False
        self.assertFalse(self.needle.clear())
        self.assertEqual(len(self.rack.calls), calls)

    def test_37_turning_auto_raise_back_on_restores_the_raise_and_survives_a_restart(self):
        self.teach()
        self.post("needle_limit", {"auto_raise": False})
        reloaded = nd.Needle(directory=self.needle.directory, limits_file=self.limits_file, run=self.rack)
        self.assertFalse(reloaded.auto_raise)
        self.assertEqual(reloaded.limits, self.needle.limits)
        on = self.post("needle_limit", {"auto_raise": True})
        self.assertTrue(on.get_json()["needle"]["auto_raise"])
        self.assertTrue(self.post("move", {"x": 20, "y": 30}).get_json()["needle_raised"])  # raised again
        self.assertTrue(nd.Needle(directory=self.needle.directory, limits_file=self.limits_file, run=self.rack).auto_raise)
        # Clearing the limits or choosing the stop does not flip the switch.
        self.post("needle_limit", {"auto_raise": False})
        self.assertFalse(self.post("needle_limit", {"clear": True}).get_json()["needle"]["auto_raise"])
        self.assertFalse(self.post("needle_limit", {"lower": "floor"}).get_json()["needle"]["auto_raise"])

    def test_38_an_old_or_damaged_limits_file_keeps_auto_raise_on(self):
        for content in ('{"schema": 1, "limits": {"top": 1000, "pcb": 2013, "floor": 2100}, "lower": "pcb"}',
                        '{"schema": 1, "limits": {"top": 1000, "pcb": 2013, "floor": 2100}, "lower": "pcb", "auto_raise": "no"}',
                        '{"schema": 1, "limits": {"top": 1000, "pcb": 2013, "floor": 2100}, "lower": "pcb", "auto_raise": 0}'):
            self.limits_file.write_text(content, encoding="utf-8")
            loaded = nd.Needle(directory=self.needle.directory, limits_file=self.limits_file, run=self.rack)
            self.assertTrue(loaded.auto_raise, content)
            self.assertEqual(loaded.limits["top"], 1000)
        self.limits_file.write_text("not json", encoding="utf-8")
        self.assertTrue(nd.Needle(directory=self.needle.directory, limits_file=self.limits_file, run=self.rack).auto_raise)

    def test_39_head_operations_skip_the_raise_when_auto_raise_is_off(self):
        self.teach()
        self.post("needle_limit", {"auto_raise": False})
        calls = len(self.rack.calls)
        self.head.last_xy = np.array([150., 150.])
        self.head.origin = self.head.last_xy.copy()
        self.head.camera = lambda: None
        self.head.status = lambda: ({}, np.array([150., 150.]))
        self.head.motion.move = lambda target, feed: (_ for _ in ()).throw(hc.CenterError("stop here"))
        with self.assertRaises(hc.CenterError):
            self.head.move_step([150.5, 150.])  # the real hook, which is Needle.clear
        self.assertEqual(len(self.rack.calls), calls)

    # The real limits taught on the machine: 8.1 / 19.9 / 43.9 mm below count zero. Going from the
    # base plate to the top is 35.84 mm, more than the 20 mm rack.py accepts in one command.
    REAL = dict(top=440, pcb=1079, floor=2387)

    def moves(self):
        return [float(call[2]) for call in self.rack.calls if call[1] == "move" and float(call[2]) != 0]

    def test_40_the_fake_rack_refuses_what_the_real_one_refuses(self):
        done = self.rack(["python", "rack.py", "move", "35.840", "--delay", "0"], None, True, True, 20)
        self.assertEqual(done.returncode, 1)
        self.assertIn("within +/-20.0", done.stderr)
        self.assertEqual(self.rack.position, 1500)  # it did not move

    def test_41_one_click_to_the_top_from_the_base_plate_is_split_and_arrives(self):
        self.teach(**self.REAL)
        self.post("needle_limit", {"lower": "floor"})
        self.rack.position = self.REAL["floor"]
        self.needle.position = None
        self.rack.calls.clear()
        up = self.post("needle", {"direction": "up"})
        self.assertEqual(up.status_code, 200, up.get_json())
        self.assertLessEqual(abs(self.rack.position - self.REAL["top"]), 2)
        steps = self.moves()
        self.assertGreater(len(steps), 1)
        self.assertTrue(all(0 < abs(step) <= 19.01 for step in steps), steps)
        self.assertTrue(all(step < 0 for step in steps), steps)  # every piece raises
        self.assertAlmostEqual(-sum(steps), (self.REAL["floor"] - self.REAL["top"]) * math.pi * 24 / 4096, delta=.01)
        self.assertEqual(up.get_json()["result"]["limit"], "top")

    def test_42_one_click_down_to_the_base_plate_is_split_and_stops_on_the_limit(self):
        self.teach(**self.REAL)
        self.post("needle_limit", {"lower": "floor"})
        self.rack.position = self.REAL["top"]
        self.needle.position = None
        self.rack.calls.clear()
        down = self.post("needle", {"direction": "down"})
        self.assertEqual(down.status_code, 200, down.get_json())
        self.assertLessEqual(self.rack.position, self.REAL["floor"])  # never past the limit
        self.assertGreaterEqual(self.rack.position, self.REAL["floor"] - 2)
        steps = self.moves()
        self.assertGreater(len(steps), 1)
        self.assertTrue(all(0 < step <= 19.01 for step in steps), steps)

    def test_43_the_automatic_raise_before_xy_works_from_the_base_plate(self):
        self.teach(**self.REAL)
        self.rack.position = self.REAL["floor"]
        self.needle.position = None
        self.rack.calls.clear()
        moved = self.post("move", {"x": 20, "y": 30})
        self.assertEqual(moved.status_code, 200, moved.get_json())
        self.assertTrue(moved.get_json()["needle_raised"])
        self.assertTrue(all(abs(step) <= 19.01 for step in self.moves()), self.moves())
        self.assertLessEqual(abs(self.rack.position - self.REAL["top"]), 2)
        self.assertEqual([path for path, _ in self.motion.posts], ["/api/move"])

    def test_44_a_failure_part_way_stops_there_and_says_how_far_it_got(self):
        self.teach(**self.REAL)
        self.rack.position = self.REAL["floor"]
        self.needle.position = None
        self.rack.calls.clear()
        self.rack.fail_on = 3  # command 1 reads the position, command 2 is the first piece, 3 the second
        up = self.post("needle", {"direction": "up"})
        self.assertEqual(up.status_code, 503)
        message = up.get_json()["error"]
        self.assertIn("第 2 段失败", message)
        self.assertRegex(message, r"已走 17\.9\d\d / 35\.8\d\d mm")  # the room is 35.84 mm, cut to whole thousandths
        self.assertEqual(len(self.moves()), 2)  # the first piece, then the one that failed; nothing after it
        # The position is unknown after a failure and read again before the next move.
        self.assertIsNone(self.needle.position)
        self.rack.fail_on = None
        self.assertEqual(self.post("needle", {"direction": "up"}).status_code, 200)
        self.assertLessEqual(abs(self.rack.position - self.REAL["top"]), 2)

    def test_45_a_failure_part_way_blocks_xy_when_raising_is_on_and_not_when_off(self):
        self.teach(**self.REAL)
        self.rack.position = self.REAL["floor"]
        self.needle.position = None
        self.rack.calls.clear()
        self.rack.fail_on = 3  # the position read, the first piece, then the second piece fails
        self.assertEqual(self.post("move", {"x": 20, "y": 30}).status_code, 503)
        self.assertEqual(self.motion.posts, [])  # XY was not sent while the needle might still be down
        self.rack.fail_on = None
        self.post("needle_limit", {"auto_raise": False})
        self.assertEqual(self.post("move", {"x": 20, "y": 30}).status_code, 200)

    def test_46_segments_cover_the_travel_and_stay_under_the_rack_limit(self):
        for mm in (0.001, 0.5, 10, 11.76, 18.999, 19, 19.001, 24.08, 35.84, 38, 100, 113.998):
            pieces = nd.Needle._segments(mm)
            self.assertTrue(all(0 < p < 20 for p in pieces), (mm, pieces))
            self.assertAlmostEqual(sum(pieces), mm, delta=.0006)
            self.assertEqual(len(pieces), max(1, math.ceil(mm / nd.SEGMENT_MM)), (mm, pieces))
        self.assertEqual(nd.Needle._segments(11.76), [11.76])  # a short travel is one command, as before


if __name__ == "__main__":
    unittest.main(verbosity=2)
