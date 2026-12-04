"""Offline visual-servo integration tests; no serial, camera or network access.

Run with OpenCV/Flask available. Optional --module-dir points to a staged backend.
Every motion and image originates from the deterministic synthetic fixtures below.
"""
import argparse
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from flask import Flask

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--module-dir')
options, rest = parser.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, options.module_dir or str(Path(__file__).resolve().parent.parent / 'flying_probe_vision'))
import head_centering as hc


J = np.asarray([[2.0, -19.0], [-21.0, -1.5]])
ORIGIN = np.asarray([150.0, 150.0])
WIDTH, HEIGHT = 640, 480


class FakeMotion:
    def __init__(self):
        self.xy = ORIGIN.copy()
        self.visual_xy = ORIGIN.copy()
        self.moves = []
        self.stops = 0
        self.connected = self.homed = True
        self.target = None
        self.after_move = None
        self.stop_enter = self.stop_release = None

    def connect(self):
        pass

    def status(self):
        return dict(connected=self.connected, homed=self.homed, command_synced=True,
                    report_inches=False, initializing=False, homing=False, state='Idle',
                    target=self.target, x=float(self.xy[0]), y=float(self.xy[1]),
                    limits=[1, 299, 1, 299])

    def move(self, xy):
        old = self.xy.copy()
        self.xy = np.asarray(xy, dtype=float).copy()
        self.visual_xy = self.xy.copy()
        self.moves.append((old, self.xy.copy()))
        if self.after_move:
            self.after_move(old, self.xy.copy())

    def stop(self):
        self.stops += 1
        self.homed = False
        if self.stop_enter:
            self.stop_enter.set()
        if self.stop_release:
            if not self.stop_release.wait(5):
                raise AssertionError('test stop was not released')


class FakeHub:
    def __init__(self, camera):
        self.camera = camera
        self.seq = 1
        self.frozen = False
        self.enter = self.release = None

    def get(self):
        return self.seq, self.camera.render()

    def wait(self, seq, timeout=0.5):
        if self.enter:
            self.enter.set()
        if self.release and not self.release.wait(5):
            raise AssertionError('test image wait was not released')
        if not self.frozen:
            self.seq = max(self.seq, seq) + 1
        return self.seq, self.camera.render()


class FakeCamera:
    def __init__(self, motion):
        self.motion = motion
        self._stop = threading.Event()
        self.hub = FakeHub(self)
        rng = np.random.default_rng(6541)
        self.base = rng.integers(15, 240, (HEIGHT, WIDTH), dtype=np.uint8)
        self.base = cv2.GaussianBlur(self.base, (3, 3), 0.65)
        # Varied, non-periodic PCB-like edges, rings and pads.
        for i in range(140):
            x, y = rng.integers(25, [WIDTH-25, HEIGHT-25])
            value = int(rng.choice([10, 245]))
            cv2.circle(self.base, (int(x), int(y)), int(rng.integers(3, 10)), value, 2)
        self.bad_frame = False
        self.running = True
        self.capture_generation = 1

    def status(self):
        return dict(running=self.running, error=None, name='synthetic', device='fake:0',
                    width=WIDTH, height=HEIGHT, fps_target=60,
                    capture_generation=self.capture_generation)

    def render(self):
        if self.bad_frame:
            return np.zeros_like(self.base)
        shift = J @ (self.motion.visual_xy - ORIGIN)
        matrix = np.asarray([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float32)
        return cv2.warpAffine(self.base, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)


class CenterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.motion = FakeMotion()
        self.camera = FakeCamera(self.motion)
        self.center = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
        self.no_http = patch.object(hc.MotionHTTP, '_request', side_effect=AssertionError('network forbidden'))
        self.no_http.start()

    def tearDown(self):
        self.camera.hub.release and self.camera.hub.release.set()
        self.motion.stop_release and self.motion.stop_release.set()
        if self.center.snapshot()['busy']:
            self.center.cancel.set()
            self.finish()
        self.no_http.stop()
        self.tmp.cleanup()

    def prime(self):
        self.center.origin = ORIGIN.copy()
        self.center.last_xy = self.motion.xy.copy()
        self.center.camera(initialize=True)
        self.center.j, self.center.m = J.copy(), -np.linalg.inv(J)
        self.center.reference_image(self.camera.render(), self.motion.xy)
        self.center.update(prepared=True, phase='ready', origin_xy=ORIGIN.tolist())
        return self.center.snapshot()

    def finish(self, timeout=180):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            with self.center.lock:
                if not self.center.state['busy']:
                    break
            time.sleep(0.02)
        result = self.center.snapshot()
        self.assertFalse(result['busy'], result)
        return result

    def select_target(self, point=None):
        self.center.selection()
        result = self.finish()
        self.assertEqual(result['phase'], 'selecting', result['message'])
        self.assertEqual(result['reference_purpose'], 'calibration')
        self.center.target(dict(reference_id=result['reference_id'],
                                point=point or [WIDTH//2, HEIGHT//2], radius_px=32))
        result = self.finish()
        self.assertEqual(result['phase'], 'target_ready', result['message'])
        self.assertFalse(result['prepared'])
        return result

    def prepare_selected(self):
        selected = self.select_target()
        self.center.prepare({'clearance_confirmed': True,
                             'reference_id': selected['reference_id']})
        return self.finish()

    def start(self, point):
        # Simulate JSON numeric values; retain booleans so invalid-input tests are meaningful.
        values = [float(v) if isinstance(v, np.generic) else v for v in point]
        return self.center.start(dict(reference_id=self.center.snapshot()['reference_id'], point=values))

    def test_prepare_measures_sign_scale_and_returns_without_accepting_fine_calibration(self):
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'ready', result['message'])
        self.assertTrue(result['prepared'])
        self.assertFalse(result['fine_calibration_accepted'])
        self.assertFalse(result['probe_offset_applied'])
        np.testing.assert_allclose(self.center.j, J, atol=0.15)
        np.testing.assert_allclose(self.center.m @ J, -np.eye(2), atol=0.01)
        np.testing.assert_allclose(self.motion.xy, ORIGIN, atol=0.04)
        self.assertLess(result['validation']['prediction_mm'], 0.02)
        self.assertLess(result['validation']['closure_mm'], 0.02)
        self.assertLess(result['validation']['repeatability_mm'], 0.02)
        self.assertTrue(result['validation']['passed'])
        self.assertEqual(result['reference_purpose'], 'centering')
        self.assertGreater(len(self.motion.moves), 6)
        for before, after in self.motion.moves:
            self.assertLessEqual(np.linalg.norm(after-before), 0.50001)
            self.assertLessEqual(np.linalg.norm(after-ORIGIN), 4.0)
        app = Flask('local-calibration-report-test')
        app.register_blueprint(hc.make_blueprint(lambda: self.camera, self.center))
        response = app.test_client().get(result['report_url'])
        self.assertEqual(response.status_code, 200)
        report = response.json
        self.assertTrue(report['accepted'])
        self.assertFalse(report['automatic_reuse'])
        self.assertFalse(report['lens_distortion_calibrated'])
        self.assertFalse(report['probe_offset_applied'])
        self.assertNotIn(self.center.token, response.get_data(as_text=True))
        self.assertNotIn('token', report['result'])
        # Persisted reports are evidence, never automatic motor-enabling state.
        report_path = Path(self.tmp.name) / 'latest_calibration_report.json'
        until = time.monotonic() + 5
        while not report_path.exists() and time.monotonic() < until:
            time.sleep(0.02)
        self.assertTrue(report_path.exists())
        self.assertNotIn(self.center.token, report_path.read_text(encoding='utf-8'))
        restored = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
        self.assertFalse(restored.snapshot()['prepared'])
        self.assertIsNone(restored.j)
        self.assertIsNone(restored.m)

    def test_selection_and_target_never_move_or_prepare_implicitly(self):
        result = self.select_target()
        self.assertEqual(self.motion.moves, [])
        self.assertEqual(self.motion.stops, 0)
        self.assertIsNotNone(result['calibration_target'])
        self.assertFalse(result['prepared'])
        with self.assertRaises(hc.CenterError):
            self.center.start({'reference_id': result['reference_id'], 'point': [350, 260]})
        self.assertEqual(self.motion.moves, [])

    def test_prepare_requires_a_selected_current_reference(self):
        with self.assertRaises(hc.CenterError):
            self.center.prepare({'clearance_confirmed': True})
        self.center.selection()
        result = self.finish()
        with self.assertRaises(hc.CenterError):
            self.center.prepare({'clearance_confirmed': True, 'reference_id': result['reference_id']})
        result = self.select_target()
        with self.assertRaises(hc.CenterError):
            self.center.prepare({'clearance_confirmed': True, 'reference_id': 'stale'})
        self.assertEqual(self.motion.moves, [])

    def test_target_rejects_stale_image_and_invalid_coordinates_without_motion(self):
        self.center.selection()
        result = self.finish()
        for point in ([True, 100], [float('nan'), 100], [1, 1], [300]):
            with self.subTest(point=point), self.assertRaises(hc.CenterError):
                self.center.target({'reference_id': result['reference_id'], 'point': point, 'radius_px': 32})
        with self.assertRaises(hc.CenterError):
            self.center.target({'reference_id': 'stale', 'point': [320, 240], 'radius_px': 32})
        self.center.reference_time = time.monotonic() - hc.REFERENCE_TTL - 1
        with self.assertRaises(hc.CenterError):
            self.center.target({'reference_id': result['reference_id'], 'point': [320, 240], 'radius_px': 32})
        self.assertEqual(self.motion.moves, [])

    def test_external_move_after_target_selection_blocks_prepare_before_motion(self):
        selected = self.select_target()
        self.motion.xy += [0.3, 0]
        try:
            self.center.prepare({'clearance_confirmed': True, 'reference_id': selected['reference_id']})
        except hc.CenterError:
            pass
        else:
            result = self.finish()
            self.assertEqual(result['phase'], 'error', result)
            self.assertFalse(result['prepared'])
        self.assertEqual(self.motion.moves, [])

    def test_reopening_camera_invalidates_target_selection_before_motion(self):
        selected = self.select_target()
        self.camera.capture_generation += 1
        try:
            self.center.prepare({'clearance_confirmed': True, 'reference_id': selected['reference_id']})
        except hc.CenterError:
            pass
        else:
            result = self.finish()
            self.assertEqual(result['phase'], 'error', result)
            self.assertFalse(result['prepared'])
        self.assertEqual(self.motion.moves, [])

    def test_direction_dependent_offset_is_reported_and_same_direction_validated(self):
        directions = np.ones(2)
        half_offset = np.asarray([0.06, 0.04])
        def mechanical_play(before, after):
            movement = after - before
            changed = np.abs(movement) > 1e-6
            directions[changed] = np.sign(movement[changed])
            self.motion.visual_xy = after + directions * half_offset
        self.motion.after_move = mechanical_play
        # Start with the same physical offset as the positive approach baseline.
        self.motion.visual_xy = ORIGIN + half_offset
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'ready', result['message'])
        validation = result['validation']
        self.assertTrue(validation['passed'])
        self.assertAlmostEqual(abs(validation['backlash']['x_mm']), 0.12, delta=0.03)
        self.assertAlmostEqual(abs(validation['backlash']['y_mm']), 0.08, delta=0.03)
        self.assertLess(validation['repeatability_mm'], 0.03)
        self.assertLess(validation['closure_mm'], 0.03)
        self.assertFalse(result['fine_calibration_accepted'])

    def test_progressive_physical_drift_cannot_be_accepted_as_good_calibration(self):
        count = [0]
        def drifting_mount(before, after):
            count[0] += 1
            self.motion.visual_xy = after + np.asarray([count[0] * 0.004, 0.0])
        self.motion.after_move = drifting_mount
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'error', result)
        self.assertFalse(result['prepared'])
        self.assertFalse(result['fine_calibration_accepted'])
        if result['validation'] is not None:
            self.assertFalse(result['validation']['passed'])
        self.assertGreater(len(self.motion.moves), 0)
        for before, after in self.motion.moves:
            self.assertLessEqual(np.linalg.norm(after-before), 0.50001)

    def test_stable_frames_require_a_temporal_window_not_only_machine_idle(self):
        self.prime()
        self.center.settle_point = np.asarray([320.0, 240.0])
        before = self.camera.hub.seq
        frame = self.center.frame(self.motion.xy)
        self.assertEqual(frame.shape, (HEIGHT, WIDTH))
        self.assertGreaterEqual(self.camera.hub.seq - before, 5)
        self.assertGreaterEqual(self.center.settle_details[-1]['frames'], 4)
        self.assertGreaterEqual(self.center.settle_details[-1]['window_s'], hc.SETTLE_WINDOW)
        self.assertEqual(self.motion.moves, [])

    def test_idle_machine_with_visually_vibrating_target_is_rejected(self):
        self.prime()
        self.center.settle_point = np.asarray([320.0, 240.0])
        original = self.camera.render
        count = [0]
        def vibration():
            count[0] += 1
            image = original()
            shift = 0.9 if count[0] % 2 else -0.9
            return cv2.warpAffine(image, np.asarray([[1, 0, shift], [0, 1, 0]], dtype=np.float32),
                                  (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT_101)
        self.camera.render = vibration
        with patch.object(hc, 'SETTLE_TIMEOUT', 0.4), self.assertRaises(hc.CenterError):
            self.center.frame(self.motion.xy)
        self.assertEqual(self.motion.moves, [])

    def test_click_servo_handles_negative_xy_and_converges_visually(self):
        self.prime()
        point = np.asarray([292.0, 207.0])
        expected = ORIGIN - np.linalg.inv(J) @ (point - [WIDTH//2, HEIGHT//2])
        self.start(point)
        result = self.finish()
        self.assertEqual(result['phase'], 'success', result['message'])
        self.assertLessEqual(result['error_px'], 2)
        self.assertTrue(np.any(self.motion.xy < ORIGIN))
        self.assertLess(np.linalg.norm(self.motion.xy-expected), 0.15)
        self.assertFalse(result['fine_calibration_accepted'])
        for before, after in self.motion.moves:
            self.assertLessEqual(np.linalg.norm(after-before), 0.50001)
            self.assertLessEqual(np.linalg.norm(after-ORIGIN), 50)

    def test_bad_coordinates_and_stale_reference_never_move(self):
        state = self.prime()
        for point in ([True, 2], [float('nan'), 20], [1, float('inf')], [30], [2, 20]):
            with self.subTest(point=point), self.assertRaises(hc.CenterError):
                self.start(point)
        with self.assertRaises(hc.CenterError):
            self.center.start({'reference_id': 'old', 'point': [350, 250]})
        self.center.reference_time = time.monotonic() - hc.REFERENCE_TTL - 1
        with self.assertRaises(hc.CenterError):
            self.start([350, 250])
        self.assertEqual(self.motion.moves, [])
        self.assertEqual(self.center.snapshot()['reference_id'], state['reference_id'])

    def test_external_position_change_before_start_is_rejected(self):
        self.prime()
        self.motion.xy += [0.3, 0]
        self.start([350, 260])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertFalse(result['prepared'])
        self.assertEqual(self.motion.moves, [])

    def test_camera_restart_or_old_sequence_stops_before_moving(self):
        self.prime()
        self.camera._stop = threading.Event()
        self.start([350, 260])
        self.assertEqual(self.finish()['phase'], 'error')
        self.assertEqual(self.motion.moves, [])
        self.prime()
        self.camera.hub.frozen = True
        self.start([350, 260])
        self.assertEqual(self.finish()['phase'], 'error')
        self.assertEqual(self.motion.moves, [])

    def test_no_homing_and_prepare_without_clearance_do_not_move(self):
        with self.assertRaises(hc.CenterError):
            self.center.prepare({'clearance_confirmed': 1})
        selected = self.select_target()
        self.motion.homed = False
        with self.assertRaises(hc.CenterError):
            self.center.prepare({'clearance_confirmed': True, 'reference_id': selected['reference_id']})
        self.assertEqual(self.motion.moves, [])

    def test_blank_image_after_first_step_stops_without_further_motion(self):
        self.prime()
        self.motion.after_move = lambda *_: setattr(self.camera, 'bad_frame', True)
        self.start([355, 280])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertFalse(result['prepared'])
        self.assertEqual(len(self.motion.moves), 1)

    def test_large_direction_error_is_not_reported_as_success(self):
        self.prime()
        def reversed_motion(before, after):
            self.motion.visual_xy = before - (after-before)
        self.motion.after_move = reversed_motion
        self.start([355, 280])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertFalse(result['prepared'])
        self.assertEqual(len(self.motion.moves), 1)

    def test_stiction_or_severe_backlash_cannot_produce_false_success(self):
        self.prime()
        self.motion.after_move = lambda *_: setattr(self.motion, 'visual_xy', ORIGIN.copy())
        self.start([355, 280])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertFalse(result['prepared'])
        self.assertGreater(len(self.motion.moves), 0)
        self.assertLessEqual(len(self.motion.moves), 4)

    def test_stop_while_waiting_for_camera_prevents_any_motion(self):
        self.prime()
        self.camera.hub.enter = threading.Event()
        self.camera.hub.release = threading.Event()
        self.start([350, 260])
        self.assertTrue(self.camera.hub.enter.wait(3))
        with self.assertRaises(hc.CenterError):
            self.start([350, 260])
        self.center.stop()
        self.camera.hub.release.set()
        result = self.finish()
        self.assertEqual(result['phase'], 'stopped')
        self.assertFalse(result['prepared'])
        self.assertEqual(self.motion.moves, [])
        self.assertGreaterEqual(self.motion.stops, 1)

    def test_prepare_cannot_clear_cancel_during_idle_stop(self):
        self.prime()
        self.motion.stop_enter = threading.Event()
        self.motion.stop_release = threading.Event()
        stopper = threading.Thread(target=self.center.stop)
        stopper.start()
        try:
            self.assertTrue(self.motion.stop_enter.wait(3))
            with self.assertRaises(hc.CenterError):
                self.center.prepare({'clearance_confirmed': True})
            self.assertTrue(self.center.cancel.is_set())
        finally:
            self.motion.stop_release.set()
            stopper.join(5)
        self.assertFalse(self.center.snapshot()['prepared'])
        self.assertEqual(self.motion.moves, [])

    def test_capture_never_moves_and_refreshes_reference(self):
        before = self.prime()['reference_id']
        self.center.capture()
        after = self.finish()
        self.assertEqual(after['phase'], 'ready')
        self.assertNotEqual(after['reference_id'], before)
        self.assertEqual(self.motion.moves, [])

    def test_failed_post_is_not_retried_and_requests_stop(self):
        self.prime()
        original = self.motion.move
        def uncertain(xy):
            original(xy)
            raise hc.CenterError('uncertain POST response')
        self.motion.move = uncertain
        self.start([350, 260])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertEqual(len(self.motion.moves), 1)
        self.assertGreaterEqual(self.motion.stops, 1)

    def test_other_controller_overriding_pending_target_is_stopped(self):
        self.prime()
        self.motion.after_move = lambda before, after: setattr(self.motion, 'target',
                                                              [float(after[0]+1), float(after[1]), 300])
        self.start([350, 260])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertEqual(len(self.motion.moves), 1)
        self.assertGreaterEqual(self.motion.stops, 1)

    def test_configuration_cannot_change_during_motion_and_invalidates_idle_reference(self):
        self.prime()
        with self.center.configuration_change():
            pass
        self.assertFalse(self.center.snapshot()['prepared'])
        self.prime()
        self.camera.hub.enter = threading.Event()
        self.camera.hub.release = threading.Event()
        self.start([350, 260])
        self.assertTrue(self.camera.hub.enter.wait(3))
        with self.assertRaises(hc.CenterError):
            with self.center.configuration_change():
                pass
        self.center.stop()
        self.camera.hub.release.set()
        self.finish()
        self.assertEqual(self.motion.moves, [])

    def test_api_rejects_missing_token_and_cross_origin(self):
        app = Flask('head-center-test')
        app.register_blueprint(hc.make_blueprint(lambda: self.camera, self.center))
        client = app.test_client()
        token = client.get('/api/head/center/state').json['token']
        for action in ('selection', 'target', 'prepare', 'start', 'capture', 'stop'):
            path = '/api/head/center/' + action
            self.assertEqual(client.post(path, json={'clearance_confirmed': True}).status_code, 403)
            self.assertEqual(client.post(path, json={'clearance_confirmed': True}, headers={
                'X-Center-Token': token, 'Origin': 'http://attacker.invalid'}).status_code, 403)
        path = '/api/head/center/prepare'
        self.assertEqual(client.post(path, json=[], headers={'X-Center-Token': token}).status_code, 400)
        self.assertEqual(self.motion.moves, [])

    def test_session_radius_and_machine_bounds_are_rejected_without_move(self):
        self.prime()
        for point in ([201, 150], [150, 201], [-1, 150], [150, float('nan')]):
            with self.subTest(point=point), self.assertRaises(hc.CenterError):
                self.center.safe_xy(np.asarray(point, dtype=float))
        self.assertEqual(self.motion.moves, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
