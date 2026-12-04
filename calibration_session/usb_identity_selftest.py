"""Offline USB identity/reconnect tests; all device discovery and capture are mocked."""
import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

parser = argparse.ArgumentParser()
parser.add_argument('--module-dir', default=str(Path(__file__).resolve().parents[1] / 'flying_probe_vision'))
args, remaining = parser.parse_known_args()
try:
    import cv2
except ImportError:
    # These tests never run image processing; Windows can use a constants-only stub.
    cv2 = ModuleType('cv2')
    for index, name in enumerate(('CAP_V4L2', 'CAP_PROP_FOURCC', 'CAP_PROP_FRAME_WIDTH',
                                  'CAP_PROP_FRAME_HEIGHT', 'CAP_PROP_FPS', 'CAP_PROP_BUFFERSIZE')):
        setattr(cv2, name, index)
    cv2.VideoWriter_fourcc = lambda *a: 0
    cv2.VideoCapture = None
    sys.modules['cv2'] = cv2
spec = importlib.util.spec_from_file_location('camera_identity_test_module', Path(args.module_dir) / 'cameras.py')
cameras = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cameras)

IDENTITY = '/dev/v4l/by-id/usb-openaicam_openaicam_5423534724-video-index0'
METADATA = '/dev/v4l/by-id/usb-openaicam_openaicam_5423534724-video-index1'
INFO = {'name': 'openaicam: openaicam', 'device': '/dev/video2', 'fourcc': 'MJPG',
        'modes': [{'width': 1280, 'height': 720, 'fps': [60]}]}


class FakeCapture:
    def __init__(self, opened=True, fail_set=False):
        self.opened, self.fail_set = opened, fail_set
        self.released = 0
        self.values = {}

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        if self.fail_set:
            raise RuntimeError('configuration failure')
        self.values[key] = value

    def get(self, key):
        return self.values.get(key, 0)

    def release(self):
        self.released += 1

    def grab(self):
        return False


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.mapping = {IDENTITY: '/dev/video2', METADATA: '/dev/video3'}
        self.exists = {IDENTITY, METADATA, '/dev/video2', '/dev/video3'}
        self.stamp = SimpleNamespace(st_dev=1, st_ino=2, st_rdev=3, st_ctime_ns=4)
        replacements = (
            patch.object(cameras.glob, 'glob', side_effect=lambda p: list(self.mapping)),
            patch.object(cameras.os.path, 'realpath', side_effect=lambda p: self.mapping.get(p, p)),
            patch.object(cameras.os.path, 'islink', side_effect=lambda p: p in self.mapping),
            patch.object(cameras.os.path, 'exists', side_effect=lambda p: p in self.exists),
            patch.object(cameras.os, 'stat', side_effect=lambda p: self.stamp),
        )
        for replacement in replacements:
            replacement.start()
            self.addCleanup(replacement.stop)

    def camera(self):
        return cameras.UsbCamera(dict(INFO))

    def test_exact_capture_symlink_skips_metadata(self):
        cam = self.camera()
        self.assertEqual(cam.stable_device, IDENTITY)
        self.assertNotEqual(cam.stable_device, METADATA)
        # If only the metadata symlink exists, never select it by camera prefix.
        self.mapping.pop(IDENTITY)
        self.assertIsNone(self.camera().stable_device)

    def test_reenumeration_updates_capture_and_controls_and_generation(self):
        cam = self.camera()
        first, second = FakeCapture(), FakeCapture()
        with patch.object(cameras.cv2, 'VideoCapture', side_effect=[first, second]) as opened:
            cam._open(1280, 720, 60)
            self.assertEqual(cam.capture_generation, 1)
            cam._close()
            self.mapping[IDENTITY] = '/dev/video0'
            self.exists.add('/dev/video0')
            cam._open(1280, 720, 60)
            self.assertEqual(opened.call_args.args[0], '/dev/video0')
            self.assertEqual(cam.device, '/dev/video0')
            self.assertEqual(cam.v4l2.device, '/dev/video0')
            self.assertEqual(cam.capture_generation, 2)
            self.assertEqual(cam.status()['stable_device'], IDENTITY)

    def test_missing_stable_camera_never_falls_back_to_reused_node(self):
        cam = self.camera()
        self.exists.remove(IDENTITY)
        with patch.object(cameras.cv2, 'VideoCapture') as opened:
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                cam._open(1280, 720, 60)
            opened.assert_not_called()
        with patch.object(cam.v4l2, 'list') as control_read:
            with self.assertRaises(RuntimeError):
                cam.get_controls()
            control_read.assert_not_called()

    def test_no_identity_reuses_same_node_but_rejects_recreated_node(self):
        self.mapping.clear()
        cam = self.camera()
        cap = FakeCapture()
        with patch.object(cameras.cv2, 'VideoCapture', return_value=cap) as opened:
            cam._open(1280, 720, 60)
            self.stamp = SimpleNamespace(st_dev=1, st_ino=8, st_rdev=3, st_ctime_ns=9)
            with self.assertRaisesRegex(RuntimeError, 'rediscover'):
                cam._open(1280, 720, 60)
            self.assertEqual(opened.call_count, 1)

    def test_failed_open_releases_handle_without_advancing_generation(self):
        cam = self.camera()
        for cap in (FakeCapture(opened=False), FakeCapture(fail_set=True)):
            with patch.object(cameras.cv2, 'VideoCapture', return_value=cap):
                with self.assertRaises(RuntimeError):
                    cam._open(1280, 720, 60)
                self.assertEqual(cap.released, 1)
                self.assertEqual(cam.capture_generation, 0)
                self.assertIsNone(cam.cap)

    def test_error_status_is_not_connected(self):
        cam = self.camera()
        cam.running = True
        self.assertTrue(cam.status()['running'])
        cam.error = 'camera read failed, reconnecting...'
        self.assertFalse(cam.status()['running'])

    def test_stop_during_reconnect_wait_does_not_reopen(self):
        class Stop:
            stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, timeout):
                if timeout == 1.0:
                    self.stopped = True
                return self.stopped

        cam = self.camera()
        cap = FakeCapture()
        cam.cap = cap
        with patch.object(cam, '_open') as opened:
            cam._loop(Stop())
            opened.assert_not_called()
        self.assertIsNone(cam.cap)
        self.assertEqual(cap.released, 1)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
