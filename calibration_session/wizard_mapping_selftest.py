"""Isolated mapping API regression checks: generated pixels and fake hardware.

Run beside a copied source/ directory, or from this workspace:
    python -B wizard_mapping_selftest.py
No camera, serial port, HTTP service or machine is accessed.
"""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from flask import Flask

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
if not SOURCE.is_dir():
    SOURCE = HERE.parent / "flying_probe_vision"
sys.path.insert(0, str(SOURCE))

import calibration_wizard as module
from globalcam import GlobalCalibration
import locate

WIDTH, HEIGHT = 960, 640
BASE = "/api/global/wizard"


def generated_frame(ids=range(8)):
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid in ids:
        x, y = 60 + (mid % 4) * 210, 90 + (mid // 4) * 340
        marker = cv2.aruco.generateImageMarker(dictionary, mid, 72)
        image[y:y + 72, x:x + 72] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return image


class FakeStation:
    def __init__(self, directory):
        self.frame = generated_frame()
        self.cam = SimpleNamespace(width=WIDTH, height=HEIGHT)
        self.cal = GlobalCalibration(str(directory / "calibration.json"))
        self.frame_reads = 0
        self.fail_camera = False

    def _fresh_frame(self):
        self.frame_reads += 1
        if self.fail_camera:
            raise RuntimeError("simulated camera unavailable")
        return self.frame.copy()

    def calibrate(self, points, fit_distortion):
        self.cal.fit_and_save(points, fit_distortion, self.cam.width, self.cam.height)

    def clear_calibration(self):
        self.cal.clear()


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="wizard-mapping-test-")
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        # Any accidental network or motion-read access fails the test immediately.
        self.network_guard = patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network access forbidden"))
        self.network_guard.start()
        self.addCleanup(self.network_guard.stop)
        self.motion_calls = 0

        def forbidden_motion():
            self.motion_calls += 1
            raise AssertionError("mapping must not read or command the machine")

        self.station = FakeStation(directory)
        self.blueprint = module.make_blueprint(
            self.station, state_path=str(directory / "wizard.json"),
            reference_path=str(directory / "reference.png"), motion_reader=forbidden_motion)
        self.wizard = self.blueprint.wizard
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.register_blueprint(self.blueprint)
        self.client = app.test_client()
        self.truth = locate.Geometry([[150.0, 5.0, 150.0], [-3.0, -148.0, 150.0],
                                      [0.012, 0.008, 1.0]], 0.12, WIDTH, HEIGHT)
        reference = self.wizard.reference(0)["reference"]
        self.wizard.data["samples"] = [
            {"id": marker["id"], "xy": self.truth.px2mm([marker["px"]])[0].tolist(),
             "recorded_at": "2000-01-01T00:00:00+00:00"}
            for marker in reference["markers"]]
        self.wizard.fit(self.wizard.data["revision"], True)
        self.wizard.data["center_px"] = [WIDTH / 2, HEIGHT / 2]
        self.wizard.data["validation"] = {
            "error_mm": 1.66, "predicted_xy": [150.0, 150.0], "actual_xy": [151.66, 150.0],
            "checked_at": "2000-01-02T00:00:00+00:00"}
        self.revision = self.wizard.data["revision"]

    def tearDown(self):
        self.assertEqual(self.motion_calls, 0)

    def map(self, expected=200, **overrides):
        payload = {"px": [410, 300], "resolution": [WIDTH, HEIGHT], "revision": self.revision}
        payload.update(overrides)
        response = self.client.post(BASE + "/map", json=payload)
        self.assertEqual(response.status_code, expected, response.get_json())
        return response.get_json()

    def test_valid_mapping_uses_distortion_and_preserves_progress(self):
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertTrue(state["ready"], state)
        self.assertEqual(state["validation_mm"], 1.66)
        self.assertEqual(state["resolution"], [WIDTH, HEIGHT])
        saved = copy.deepcopy(self.wizard.data)
        actual = self.map()
        expected = self.truth.px2mm([[410, 300]])[0]
        np.testing.assert_allclose(actual["xy"], expected, atol=0.005)
        self.assertTrue(actual["ok"])
        self.assertEqual(actual["revision"], self.revision)
        self.assertEqual(self.wizard.data, saved)

    def test_every_map_checks_a_new_frame_despite_throttle(self):
        before = self.station.frame_reads
        self.map()
        self.map()
        self.assertEqual(self.station.frame_reads, before + 2)

    def test_stale_revision_rejected(self):
        self.map(409, revision=self.revision - 1)
        for bad in (None, True, 2.0, "2"):
            with self.subTest(revision=bad):
                self.map(400, revision=bad)

    def test_invalid_pixel_and_resolution_rejected(self):
        for bad in ([True, 2], [float("nan"), 2], [float("inf"), 2], [1], None,
                    [-0.1, 0], [WIDTH, 0], [0, HEIGHT], ["1", 2]):
            with self.subTest(px=bad):
                self.map(400, px=bad)
        for bad in ([True, HEIGHT], [WIDTH, False], [WIDTH + 0.5, HEIGHT], [0, HEIGHT], None):
            with self.subTest(resolution=bad):
                self.map(400, resolution=bad)
        self.map(409, resolution=[640, 480])

    def test_absent_failed_or_invalid_validation_rejected(self):
        self.wizard.data["validation"] = None
        self.map(409)
        for error in (2.001, -1, True, float("nan"), float("inf"), "1.66"):
            with self.subTest(error=error):
                self.wizard.data["validation"] = {"error_mm": error}
                self.map(409)
                self.assertFalse(self.client.get(BASE + "/mapping-state").get_json()["ready"])
        self.wizard.data["validation"] = {"error_mm": 2.0}
        self.map()

    def test_three_visible_markers_suffice_but_two_reject_without_erasing_fit(self):
        self.station.frame = generated_frame([0, 2, 7])
        self.map()
        self.assertEqual(self.wizard._monitor_status["visible_ids"], [0, 2, 7])
        installed = self.wizard._fingerprint()
        self.station.frame = generated_frame([0, 2])
        self.map(409)
        self.assertEqual(self.wizard._monitor_status["status"], "unknown")
        self.assertEqual(self.wizard._fingerprint(), installed)
        self.assertIsNotNone(self.wizard.data["fit"])

    def test_drift_invalidates_mapping_and_retains_samples(self):
        samples = copy.deepcopy(self.wizard.data["samples"])
        self.station.frame = cv2.warpAffine(self.station.frame, np.float32([[1, 0, 12], [0, 1, 0]]),
                                           (WIDTH, HEIGHT), borderValue=(255, 255, 255))
        self.map(409)
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertFalse(state["ready"])
        self.assertEqual(state["camera_monitor"]["status"], "changed")
        self.assertEqual(state["revision"], self.revision + 1)
        self.assertIsNone(self.station.cal.data)
        self.assertEqual(self.wizard.data["samples"], samples)

    def test_refresh_after_a_camera_move_needs_no_jogging_or_manual_check(self):
        samples = copy.deepcopy(self.wizard.data["samples"])
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertTrue(state["refreshable"])
        # The camera is nudged: every tag lands 12 px to the right, the tags themselves stay put.
        shift = np.float32([[1, 0, 12], [0, 1, 0]])
        self.station.frame = cv2.warpAffine(self.station.frame, shift, (WIDTH, HEIGHT), borderValue=(255, 255, 255))
        self.wizard._monitor_time = 0  # the camera check runs at most every 2 s
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertFalse(state["ready"])
        self.assertIn("重新识别标定码", state["reason"])
        response = self.client.post(BASE + "/refresh", json={})
        self.assertEqual(response.status_code, 200, response.get_json())
        refreshed = response.get_json()
        self.assertEqual(refreshed["validation"]["method"], "tag_residual")
        self.assertLess(refreshed["validation"]["error_mm"], 0.2)
        self.assertEqual(self.wizard.data["samples"], samples)
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertTrue(state["ready"], state)
        # The same physical spot is now 12 px further right in the image.
        self.revision = state["revision"]
        np.testing.assert_allclose(self.map(px=[422, 300])["xy"], self.truth.px2mm([[410, 300]])[0], atol=0.2)

    def test_a_fit_is_usable_without_the_manual_centre_check(self):
        revision = self.wizard.data["revision"]
        fitted = self.client.post(BASE + "/fit", json={"revision": revision, "fit_distortion": True})
        self.assertEqual(fitted.status_code, 200, fitted.get_json())
        self.assertEqual(fitted.get_json()["validation"]["method"], "tag_residual")
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertTrue(state["ready"], state)
        # Picking a point for the optional check does not take the mapping away.
        picked = self.client.post(BASE + "/center", json={"revision": state["revision"], "px": [400, 300]})
        self.assertEqual(picked.status_code, 200, picked.get_json())
        self.assertTrue(self.client.get(BASE + "/mapping-state").get_json()["ready"])

    def test_refresh_refuses_without_all_tag_coordinates_or_with_a_hidden_tag(self):
        self.station.frame = generated_frame(range(7))
        response = self.client.post(BASE + "/refresh", json={})
        self.assertEqual(response.status_code, 400, response.get_json())
        self.assertIn("未识别到标签", response.get_json()["error"])
        self.station.frame = generated_frame()
        self.wizard.data["samples"] = self.wizard.data["samples"][:7]
        response = self.client.post(BASE + "/refresh", json={})
        self.assertEqual(response.status_code, 409, response.get_json())
        self.assertFalse(self.client.get(BASE + "/mapping-state").get_json()["refreshable"])

    def test_actual_camera_resolution_change_rejected(self):
        self.station.cam.width = WIDTH // 2
        self.map(409)
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertFalse(state["ready"])
        self.assertEqual(state["resolution"], [WIDTH // 2, HEIGHT])

    def test_camera_failure_rejected(self):
        self.station.fail_camera = True
        self.map(409)
        state = self.client.get(BASE + "/mapping-state").get_json()
        self.assertFalse(state["ready"])
        self.assertEqual(state["camera_monitor"]["status"], "unknown")

    def test_replaced_global_calibration_rejected_without_clearing_it(self):
        self.station.cal.data["H"][0] += 0.5
        replacement = copy.deepcopy(self.station.cal.data)
        self.map(409)
        self.assertEqual(self.station.cal.data, replacement)


if __name__ == "__main__":
    unittest.main(verbosity=2)
