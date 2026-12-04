"""Offline workbench integration tests. Every motion call is a fake; no hardware.

Run with the Pi vision venv or another Python containing Flask/OpenCV/numpy.
Use --module-dir to test staged source without altering the running service.
"""
import argparse
import copy
import json
from pathlib import Path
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


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.motion = FakeMotion()
        self.head = hc.HeadCentering(lambda: None, motion=self.motion, log_dir=self.temp.name)
        self.bp = wb.make_blueprint(self.head, motion=self.motion)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
