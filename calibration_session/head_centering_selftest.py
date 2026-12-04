"""Offline visual-servo integration tests; no serial, camera or network access.

Run with OpenCV/Flask available. Optional --module-dir points to a staged backend.
Every motion and image originates from the deterministic synthetic fixtures below.
"""
import argparse
import json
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
        self.feeds = []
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

    def move(self, xy, feed=hc.FEED):
        self.feeds.append(feed)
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
        self.center.cal_camera = dict(self.center.camera_info)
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
        self.assertEqual(result['prepared'], self.center.m is not None)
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
        self.assertLessEqual(len(self.motion.moves), 40)
        self.assertEqual(result['calibration']['source'], 'session')
        self.assertEqual(result['calibration']['resolution'], [WIDTH, HEIGHT])
        self.assertEqual(result['validation']['warnings'], [])
        # The fiducial sits mid-frame, so the 60 px edge margin limits the half-travel to 7 mm.
        self.assertAlmostEqual(result['validation']['travel_mm'], 7.0)
        self.assertIn(hc.TRAVEL_FEED, self.motion.feeds)
        self.assertIn(hc.FEED, self.motion.feeds)
        for before, after in self.motion.moves:
            self.assertLessEqual(np.linalg.norm(after-before), 25.0)
            self.assertLessEqual(np.linalg.norm(after-ORIGIN), 8*math.sqrt(2)+1.5)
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
        # Persisted reports are evidence; the accepted matrix is saved separately and reloaded.
        report_path = Path(self.tmp.name) / 'latest_calibration_report.json'
        until = time.monotonic() + 5
        while not report_path.exists() and time.monotonic() < until:
            time.sleep(0.02)
        self.assertTrue(report_path.exists())
        self.assertNotIn(self.center.token, report_path.read_text(encoding='utf-8'))
        restored = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
        self.assertTrue(restored.snapshot()['prepared'])
        np.testing.assert_allclose(restored.j, self.center.j)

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

    def test_direction_dependent_offset_does_not_break_same_direction_calibration(self):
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
        self.assertNotIn('backlash', validation)
        self.assertLess(validation['repeatability_mm'], 0.03)
        self.assertLess(validation['closure_mm'], 0.03)
        self.assertFalse(result['fine_calibration_accepted'])

    def test_return_offset_with_good_fit_is_accepted_with_a_warning(self):
        returns = [0]
        def offset_returns(before, after):
            if np.linalg.norm(after - ORIGIN) < 1e-9:
                returns[0] += 1
                # The first arrival is the base image; every later return lands 0.25 mm off.
                self.motion.visual_xy = after + (np.asarray([0.25, 0.0]) if returns[0] > 1 else 0)
        self.motion.after_move = offset_returns
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'ready', result['message'])
        self.assertTrue(result['prepared'])
        validation = result['validation']
        self.assertTrue(validation['passed'])
        self.assertAlmostEqual(validation['closure_mm'], 0.25, delta=0.03)
        self.assertLess(validation['fit_max_mm'], 0.03)
        self.assertEqual(len(validation['warnings']), 1, validation['warnings'])
        self.assertIn('机械重复性', validation['warnings'][0])
        self.assertEqual(result['calibration']['warnings'], validation['warnings'])

    def test_scattered_returns_add_a_repeatability_warning_but_still_accept(self):
        returns = [0]
        def scattered(before, after):
            if np.linalg.norm(after - ORIGIN) < 1e-9:
                returns[0] += 1
                self.motion.visual_xy = after + (np.asarray([0.2, 0.0]) if returns[0] == 3 else 0)
        self.motion.after_move = scattered
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'ready', result['message'])
        self.assertTrue(result['validation']['passed'])
        self.assertGreater(result['validation']['repeatability_mm'], 0.05)
        self.assertTrue(any('重复性' in w for w in result['validation']['warnings']))

    def test_matrix_is_saved_reloaded_and_bound_to_camera_size(self):
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'ready', result['message'])
        path = Path(self.tmp.name) / 'local_calibration.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(data['schema'], 1)
        self.assertEqual(data['camera'], {'name': 'synthetic', 'width': WIDTH, 'height': HEIGHT})
        np.testing.assert_allclose(data['pixel_shift_per_machine_mm'], self.center.j)
        self.assertIn('closure_mm', data['validation'])
        self.assertTrue(data['saved_at'])
        self.assertEqual(list(Path(self.tmp.name).glob('*.tmp')), [])
        restored = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
        state = restored.snapshot()
        self.assertTrue(state['prepared'])
        self.assertEqual(state['calibration']['source'], 'saved')
        self.assertEqual(state['calibration']['saved_at'], data['saved_at'])
        self.assertEqual(state['calibration']['resolution'], [WIDTH, HEIGHT])
        self.assertGreater(state['calibration']['px_per_mm'], 10)
        np.testing.assert_allclose(restored.m @ restored.j, -np.eye(2), atol=1e-9)
        # The machine may be anywhere after a restart; capture re-anchors to it.
        self.motion.xy = self.motion.visual_xy = ORIGIN + [3.0, -2.0]
        restored.capture()
        for _ in range(900):
            if not restored.snapshot()['busy']:
                break
            time.sleep(0.02)
        state = restored.snapshot()
        self.assertEqual(state['phase'], 'ready', state['message'])
        np.testing.assert_allclose(state['origin_xy'], ORIGIN + [3.0, -2.0])
        # A saved matrix for another frame size must be refused at capture.
        data['camera']['width'] = WIDTH // 2
        path.write_text(json.dumps(data), encoding='utf-8')
        other = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
        self.assertTrue(other.snapshot()['prepared'])
        other.capture()
        for _ in range(900):
            if not other.snapshot()['busy']:
                break
            time.sleep(0.02)
        state = other.snapshot()
        self.assertEqual(state['phase'], 'error')
        self.assertIn('已保存的标定与当前相机或分辨率不符', state['message'])
        self.assertFalse(state['prepared'])
        self.assertIsNone(state['calibration'])
        # Bad files are ignored.
        for broken in ({**data, 'schema': 2}, {**data, 'pixel_shift_per_machine_mm': [[1, 0], [0, 1]]},
                       {**data, 'pixel_shift_per_machine_mm': [[1, 2, 3]]}):
            path.write_text(json.dumps(broken), encoding='utf-8')
            ignored = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
            self.assertFalse(ignored.snapshot()['prepared'])
            self.assertIsNone(ignored.snapshot()['calibration'])
        path.write_text('not json', encoding='utf-8')
        self.assertFalse(hc.HeadCentering(lambda: self.camera, motion=self.motion,
                                          log_dir=self.tmp.name).snapshot()['prepared'])

    def test_failed_calibration_keeps_the_active_matrix(self):
        self.prime()
        before = self.center.j.copy()
        selected = self.select_target()
        self.assertTrue(selected['prepared'])
        self.motion.after_move = lambda b, a: setattr(self.motion, 'visual_xy', ORIGIN.copy())
        self.center.prepare({'clearance_confirmed': True, 'reference_id': selected['reference_id']})
        result = self.finish()
        self.assertEqual(result['phase'], 'error', result['message'])
        self.assertTrue(result['prepared'])
        np.testing.assert_array_equal(self.center.j, before)
        self.assertIsNone(self.center.cal_j)
        self.assertIsNone(self.center.reference)

    def test_fiducial_near_the_frame_edge_aborts_before_large_moves(self):
        for x, moved in ((WIDTH - 60, False), (WIDTH - 120, True)):
            with self.subTest(x=x):
                self.motion.moves.clear()
                self.center.selection()
                selected = self.finish()
                self.center.target(dict(reference_id=selected['reference_id'], point=[x, HEIGHT//2], radius_px=32))
                self.center.prepare({'clearance_confirmed': True, 'reference_id': self.finish()['reference_id']})
                result = self.finish()
                self.assertEqual(result['phase'], 'error', result)
                self.assertIn('标记离画面边缘太近', result['message'])
                self.assertFalse(result['prepared'])
                self.assertEqual(bool(self.motion.moves), moved)
                for before, after in self.motion.moves:
                    self.assertLessEqual(np.linalg.norm(after-before), 3.5)

    def test_progressive_physical_drift_cannot_be_accepted_as_good_calibration(self):
        count = [0]
        def drifting_mount(before, after):
            count[0] += 1
            self.motion.visual_xy = after + np.asarray([count[0] * 0.05, 0.0])
        self.motion.after_move = drifting_mount
        result = self.prepare_selected()
        self.assertEqual(result['phase'], 'error', result)
        self.assertFalse(result['prepared'])
        self.assertFalse(result['fine_calibration_accepted'])
        if result['validation'] is not None:
            self.assertFalse(result['validation']['passed'])
        self.assertGreater(len(self.motion.moves), 0)
        for before, after in self.motion.moves:
            self.assertLessEqual(np.linalg.norm(after-before), 25.0)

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
        with patch.object(hc, 'SETTLE_TIMEOUT', 0.4), self.assertRaises(hc.CenterError) as caught:
            self.center.frame(self.motion.xy)
        self.assertIn('还在晃', str(caught.exception))
        self.assertEqual(self.motion.moves, [])

    def unsettled_message(self, change):
        self.prime()
        self.center.settle_point = np.asarray([320.0, 240.0])
        original, count = self.camera.render, [0]
        def render():
            count[0] += 1
            return change(original(), count[0])
        self.camera.render = render
        with patch.object(hc, 'SETTLE_TIMEOUT', 0.4), self.assertRaises(hc.CenterError) as caught:
            self.center.frame(self.motion.xy)
        self.assertEqual(self.motion.moves, [])
        return str(caught.exception)

    def test_a_still_but_featureless_spot_is_reported_as_low_contrast_not_as_shaking(self):
        message = self.unsettled_message(lambda image, n: np.full_like(image, 128))
        self.assertIn('对比度太低', message)
        self.assertNotIn('还在晃', message)

    def test_a_still_picture_under_flickering_light_counts_as_still(self):
        self.prime()
        self.center.settle_point = np.asarray([320.0, 240.0])
        original, count = self.camera.render, [0]
        def flicker():
            count[0] += 1
            return cv2.convertScaleAbs(original(), alpha=1.0 if count[0] % 2 else 0.93)
        self.camera.render = flicker
        self.assertEqual(self.center.frame(self.motion.xy).shape, (HEIGHT, WIDTH))

    def assert_same_final_direction(self):
        # Every iteration is a back-off move followed by a +X/+Y move.
        moves = self.motion.moves
        self.assertEqual(len(moves) % 2, 0)
        for before, after in moves[1::2]:
            self.assertTrue(np.all(after - before > 0), (before, after))
        for before, after in moves:
            self.assertLessEqual(np.linalg.norm(after-ORIGIN), 50)

    def test_click_servo_handles_negative_xy_and_converges_visually(self):
        self.prime()
        point = np.asarray([292.0, 207.0])
        expected = ORIGIN - np.linalg.inv(J) @ (point - [WIDTH//2, HEIGHT//2])
        self.start(point)
        result = self.finish()
        self.assertEqual(result['phase'], 'success', result['message'])
        self.assertLessEqual(result['error_px'], hc.CENTER_TOLERANCE_PX)
        self.assertLess(result['error_mm'], 0.1)
        self.assertTrue(np.any(self.motion.xy < ORIGIN))
        self.assertLess(np.linalg.norm(self.motion.xy-expected), 0.15)
        self.assertFalse(result['fine_calibration_accepted'])
        self.assertEqual(result['limits']['center_tolerance_px'], 0.7)
        self.assertEqual(result['limits']['center_accept_px'], 2.0)
        self.assert_same_final_direction()

    def small_scale(self):
        # About 12 px/mm, like the real head camera, so a 15 mm click stays inside the frame.
        return patch.object(sys.modules[__name__], 'J', np.asarray([[1.2, -11.4], [-12.6, -0.9]]))

    def test_click_from_15mm_converges_within_tolerance_in_six_iterations(self):
        with self.small_scale():
            self.prime()
            move = np.asarray([-10.0, -11.0])
            point = np.asarray([WIDTH//2, HEIGHT//2]) - J @ move
            self.start(point)
            result = self.finish()
            self.assertEqual(result['phase'], 'success', result['message'])
            self.assertLessEqual(result['error_px'], hc.CENTER_TOLERANCE_PX)
            np.testing.assert_allclose(self.motion.xy, ORIGIN + move, atol=0.1)
            self.assertLessEqual(len(self.motion.moves), 2 * hc.CENTER_ITERATIONS)
            self.assertGreaterEqual(len(self.motion.moves), 2)
            self.assertIn(hc.TRAVEL_FEED, self.motion.feeds)
            self.assert_same_final_direction()

    def test_random_arrival_error_ends_the_run_and_never_loops(self):
        rng = np.random.default_rng(7)
        with self.small_scale():
            self.prime()
            def noisy(before, after):
                self.motion.visual_xy = after + rng.uniform(-0.08, 0.08, 2)
            self.motion.after_move = noisy
            move = np.asarray([-6.0, 5.0])
            point = np.asarray([WIDTH//2, HEIGHT//2]) - J @ move
            self.start(point)
            result = self.finish()
            self.assertEqual(result['phase'], 'success', result['message'])
            self.assertLessEqual(result['error_px'], hc.CENTER_ACCEPT_PX)
            self.assertTrue(result['error_px'] <= hc.CENTER_TOLERANCE_PX or '未达到' in result['message'],
                            result['message'])
            self.assertIsNotNone(result['error_mm'])
            self.assertLessEqual(len(self.motion.moves), 2 * hc.CENTER_ITERATIONS)
            self.assert_same_final_direction()

    def test_repeatability_action_fills_the_report(self):
        with self.small_scale():
            self.prime()
            rng = np.random.default_rng(3)
            self.motion.after_move = lambda b, a: setattr(self.motion, 'visual_xy', a + rng.uniform(-0.03, 0.03, 2))
            with self.assertRaises(hc.CenterError):
                self.center.repeatability({'clearance_confirmed': 1})
            self.center.repeatability({'clearance_confirmed': True})
            result = self.finish(300)
            self.assertEqual(result['phase'], 'ready', result['message'])
            report = result['repeatability']
            self.assertEqual(report['samples'], 20)
            for mode in ('direct_mm', 'one_sided_mm'):
                self.assertEqual(set(report[mode]), {'x', 'y'})
                for axis in 'xy':
                    self.assertTrue(0 <= report[mode][axis] < 0.15, report)
            self.assertEqual(set(report['direct_by_direction_mm']), {'+x', '-x', '+y', '-y'})
            self.assertTrue(report['created_at'])
            self.assertTrue(result['message'].startswith('直接到位散布 X '), result['message'])
            self.assertIn('同向靠近 X ', result['message'])
            saved = json.loads((Path(self.tmp.name) / 'latest_repeatability.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, report)
            self.assertTrue(result['prepared'])
            self.assertLessEqual(np.linalg.norm(self.motion.xy-ORIGIN), 0.04)
            for before, after in self.motion.moves:
                self.assertLessEqual(np.linalg.norm(after-ORIGIN), 3.0)
        self.center.state['prepared'] = False
        with self.assertRaises(hc.CenterError):
            self.center.repeatability({'clearance_confirmed': True})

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
        self.assertTrue(result['prepared'])  # the matrix is still valid; only the image is stale
        self.assertIsNone(result['reference_id'])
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
        with patch.object(hc, 'SETTLE_TIMEOUT', 0.4):
            result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertTrue(result['prepared'])
        self.assertEqual(len(self.motion.moves), 2)  # back-off and final move of one iteration

    def test_large_direction_error_is_not_reported_as_success(self):
        self.prime()
        def reversed_motion(before, after):
            self.motion.visual_xy = before - (after-before)
        self.motion.after_move = reversed_motion
        self.start([355, 280])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertTrue(result['prepared'])
        self.assertEqual(len(self.motion.moves), 2)

    def test_stiction_or_severe_backlash_cannot_produce_false_success(self):
        self.prime()
        self.motion.after_move = lambda *_: setattr(self.motion, 'visual_xy', ORIGIN.copy())
        self.start([355, 280])
        result = self.finish()
        self.assertEqual(result['phase'], 'error')
        self.assertTrue(result['prepared'])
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
        self.assertTrue(result['prepared'])
        self.assertEqual(result['message'], '已停止；请重新回零后拍图。')
        self.assertIsNone(result['reference_id'])
        np.testing.assert_allclose(self.center.j, J)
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
        self.assertTrue(self.center.snapshot()['prepared'])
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
        def uncertain(xy, feed=hc.FEED):
            original(xy, feed)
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
        state = self.center.snapshot()
        self.assertTrue(state['prepared'])
        self.assertIsNone(state['reference_id'])
        np.testing.assert_allclose(self.center.j, J)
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
        for action in ('selection', 'target', 'prepare', 'start', 'capture', 'repeatability', 'stop',
                       'tip_mark', 'tip_view', 'tip_go', 'tip_record', 'tip_reset'):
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

    # ---- Tip offset. The simulated camera is centred on a mark at (mark - TIP). ----

    def mark_pixel(self, camera_xy):
        return np.asarray([WIDTH//2, HEIGHT//2]) + J @ (self.motion.xy - camera_xy)

    def jog(self, xy):
        self.motion.xy = np.asarray(xy, dtype=float).copy()
        self.motion.visual_xy = self.motion.xy.copy()
        self.center.one_sided = False  # what the workbench does on a manual move

    def test_tip_offset_is_the_mark_minus_the_centred_camera_position(self):
        true = np.asarray([6.0, -4.0])
        with self.small_scale():
            self.prime()
            self.center.tip_mark_here()
            result = self.finish()
            self.assertEqual(result['phase'], 'ready', result['message'])
            mark = np.asarray(result['tip']['mark_xy'])
            np.testing.assert_allclose(mark, ORIGIN, atol=0.04)
            self.assertEqual(len(self.motion.moves), 2)
            self.assert_same_final_direction()
            # First time there is no estimate: the user jogs the camera near the mark by hand.
            self.jog(mark - true + [2.0, -1.5])
            self.center.capture()
            self.finish()
            self.start(self.mark_pixel(mark - true))
            result = self.finish()
            self.assertEqual(result['phase'], 'success', result['message'])
            self.assertIn('针尖偏移尚未标定', result['message'])
            result = self.center.tip_record()
            np.testing.assert_allclose(result['tip']['offset_mm'], true, atol=0.03)
            self.assertEqual(len(result['tip']['samples_mm']), 1)
            self.assertIsNone(result['tip']['mark_xy'])
            self.assertIsNone(result['tip']['spread_mm'])
            # Second mark elsewhere: the camera now goes to it by itself and lands almost centred.
            self.jog(ORIGIN + [5.0, 7.0])
            self.center.tip_mark_here()
            mark = np.asarray(self.finish()['tip']['mark_xy'])
            self.center.tip_view({'mark': True})
            result = self.finish()
            self.assertEqual(result['phase'], 'ready', result['message'])
            self.assertEqual(result['reference_purpose'], 'centering')
            np.testing.assert_allclose(self.motion.xy, mark - true, atol=0.05)
            self.start(self.mark_pixel(mark - true))
            result = self.finish()
            self.assertEqual(result['phase'], 'success', result['message'])
            self.assertIn('针尖到相机中心', result['message'])
            result = self.center.tip_record()
            self.assertEqual(len(result['tip']['samples_mm']), 2)
            self.assertLess(result['tip']['spread_mm'], 0.03)
            np.testing.assert_allclose(result['tip']['offset_mm'], true, atol=0.03)
            self.assert_same_final_direction()
            saved = json.loads((Path(self.tmp.name) / 'tip_offset.json').read_text(encoding='utf-8'))
            np.testing.assert_allclose(saved['offset_mm'], result['tip']['offset_mm'])
            restored = hc.HeadCentering(lambda: self.camera, motion=self.motion, log_dir=self.tmp.name)
            np.testing.assert_allclose(restored.snapshot()['tip']['offset_mm'], saved['offset_mm'])
            self.assertEqual(restored.snapshot()['tip']['samples_mm'], [])
            # Clearing the session keeps the saved offset in use.
            result = self.center.tip_reset()
            self.assertEqual(result['tip']['samples_mm'], [])
            np.testing.assert_allclose(result['tip']['offset_mm'], true, atol=0.03)

    def test_tip_go_and_view_move_by_the_offset_with_the_same_final_direction(self):
        offset = np.asarray([6.0, -4.0])
        with self.small_scale():
            self.prime()
            self.center.tip_offset = offset.copy()
            self.start(np.asarray([WIDTH//2, HEIGHT//2]) - J @ np.asarray([-3.0, 2.0]))
            result = self.finish()
            self.assertEqual(result['phase'], 'success', result['message'])
            exact = self.center.centered['xy'].copy()
            count = len(self.motion.moves)
            self.center.tip_go()
            result = self.finish()
            self.assertEqual(result['phase'], 'ready', result['message'])
            # The tip goes to the exactly centred position, not to the last servo step.
            np.testing.assert_allclose(self.motion.xy, exact + offset, atol=1e-9)
            self.assertEqual(len(self.motion.moves), count + 2)
            self.assertIsNone(result['reference_id'])
            self.center.tip_view({})
            result = self.finish()
            self.assertEqual(result['phase'], 'ready', result['message'])
            np.testing.assert_allclose(self.motion.xy, exact, atol=1e-9)
            self.assertEqual(result['reference_purpose'], 'centering')
            self.assert_same_final_direction()

    def test_tip_actions_refuse_without_calibration_mark_or_centring(self):
        with self.assertRaises(hc.CenterError):
            self.center.tip_mark_here()
        self.prime()
        for call in (self.center.tip_go, lambda: self.center.tip_view({}), self.center.tip_record):
            with self.assertRaises(hc.CenterError):
                call()
        self.center.tip_offset = np.asarray([3.0, 3.0])
        with self.assertRaises(hc.CenterError):
            self.center.tip_view({'mark': True})
        self.assertEqual(self.motion.moves, [])
        # A target outside the machine or the 105 mm reach ends before the first move.
        self.center.tip_offset = np.asarray([150.0, 0.0])
        self.center.tip_go()
        self.assertEqual(self.finish()['phase'], 'error')
        self.assertEqual(self.motion.moves, [])

    def test_tip_record_needs_a_one_sided_centring_and_stop_forgets_the_mark(self):
        self.prime()
        self.center.tip_mark = ORIGIN + [6.0, -4.0]
        self.start([WIDTH//2, HEIGHT//2])
        result = self.finish()
        self.assertEqual(result['phase'], 'success', result['message'])
        self.assertEqual(self.motion.moves, [])
        with self.assertRaisesRegex(hc.CenterError, '同向'):
            self.center.tip_record()
        self.assertEqual(self.center.tip_samples, [])
        self.assertIsNone(self.center.stop()['tip']['mark_xy'])
        self.assertIsNone(self.center.tip_mark)


if __name__ == '__main__':
    unittest.main(verbosity=2)
