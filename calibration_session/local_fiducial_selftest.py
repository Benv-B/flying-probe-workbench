"""Deterministic offline tests: no camera, serial connection, or movement."""
import argparse
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--module-dir')
options, rest = parser.parse_known_args()
sys.argv = [sys.argv[0]] + rest
sys.path.insert(0, options.module_dir or str(Path(__file__).resolve().parent.parent / 'flying_probe_vision'))
from local_fiducial import LocalFiducial, settle_metric


P = np.asarray([160.0, 120.0])


def scene():
    a = np.full((240, 320), 35, dtype=np.uint8)
    cv2.circle(a, (160, 120), 13, 220, -1)
    cv2.rectangle(a, (177, 131), (181, 140), 175, -1)
    cv2.line(a, (138, 109), (147, 104), 140, 2)
    return cv2.GaussianBlur(a, (3, 3), 0.6)


def shifted(a, d):
    return cv2.warpAffine(a, np.float32([[1, 0, d[0]], [0, 1, d[1]]]),
                          (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


class LocalTests(unittest.TestCase):
    def test_subpixel_translations(self):
        a = scene()
        fid = LocalFiducial(a, P)
        for d in ([0, 0], [7.4, -3.25], [-10.2, 8.7], [0.3, 0.65]):
            found, metrics = fid.locate(shifted(a, d), P, search=24)
            self.assertLess(np.linalg.norm(found - P - d), 0.12, (d, found))
            self.assertGreater(metrics['match'], 0.9)

    def test_brightness_offset_and_gain(self):
        a = scene()
        b = np.clip(shifted(a, [5.3, -2.7]).astype(float) * 0.8 + 20, 0, 255).astype(np.uint8)
        found, _ = LocalFiducial(a, P).locate(b, P)
        self.assertLess(np.linalg.norm(found - P - [5.3, -2.7]), 0.12)

    def test_foreground_plane_not_background(self):
        rng = np.random.default_rng(110)
        bg = rng.integers(10, 240, (240, 320), dtype=np.uint8)
        a = bg.copy()
        a[75:165, 115:205] = scene()[75:165, 115:205]
        b = shifted(bg, [-12, 15])
        moved = shifted(scene(), [3.2, -2.4])
        b[75:165, 115:205] = moved[75:165, 115:205]
        found, _ = LocalFiducial(a, P, 24).locate(b, P, search=12)
        self.assertLess(np.linalg.norm(found - P - [3.2, -2.4]), 0.12)

    def test_repeated_pattern_rejected(self):
        yy, xx = np.indices((240, 320))
        a = (((xx // 16 + yy // 16) % 2) * 200 + 25).astype(np.uint8)
        fid = LocalFiducial(a, P, 24)
        with self.assertRaisesRegex(ValueError, '重复|相似'):
            fid.locate(a, P, search=48)

    def test_narrow_unique_but_wide_search_ambiguous(self):
        # Selection must preflight the maximum bootstrap search, not just the
        # narrow window used after a mechanical-to-pixel model is available.
        a = scene()
        a[88:153, 208:273] = a[88:153, 128:193].copy()
        fid = LocalFiducial(a, P, 24)
        found, _ = fid.locate(a, P, search=24)
        self.assertLess(np.linalg.norm(found - P), 0.05)
        with self.assertRaisesRegex(ValueError, '重复|相似'):
            fid.locate(a, P, search=160)

    def test_corner_supported(self):
        a = np.full((240, 320), 30, np.uint8)
        a[120:, 160:] = 220
        a[:120, :160] = 220
        fid = LocalFiducial(a, P, 24)
        found, _ = fid.locate(shifted(a, [3.4, -2.6]), P, search=12)
        self.assertLess(np.linalg.norm(found - P - [3.4, -2.6]), 0.15)

    def test_flat_and_single_edge_rejected(self):
        flat = np.full((240, 320), 100, np.uint8)
        with self.assertRaisesRegex(ValueError, '纹理'):
            LocalFiducial(flat, P)
        flat[:, 160:] = 230
        with self.assertRaisesRegex(ValueError, '纹理'):
            LocalFiducial(flat, P)

    def test_lost_and_outside_rejected(self):
        a = scene()
        fid = LocalFiducial(a, P)
        with self.assertRaises(ValueError):
            fid.locate(np.full_like(a, 100), P)
        with self.assertRaises(ValueError):
            fid.locate(shifted(a, [24, 0]), P, search=8)
        with self.assertRaises(ValueError):
            LocalFiducial(a, [3, 120])
        with self.assertRaises(ValueError):
            fid.locate(a[:200], P)

    def test_a_lost_mark_reports_how_far_off_and_whether_glare_hid_it(self):
        a = scene()
        fid = LocalFiducial(a, P)
        hidden = a.copy()
        cv2.circle(hidden, (160, 120), 30, 35, -1)  # covered: the mark is simply gone
        with self.assertRaisesRegex(ValueError, r"相似度 -?\d\.\d\d，需要 0\.82），请检查"):
            fid.locate(hidden, P, search=24)
        glare = a.copy()
        cv2.circle(glare, (160, 120), 30, 255, -1)  # washed out by a reflection
        with self.assertRaisesRegex(ValueError, "过曝发白"):
            fid.locate(glare, P, search=24)

    def test_still_and_noise(self):
        a = scene()
        self.assertTrue(settle_metric(a, a, P)['stable'])
        noise = np.random.default_rng(3).normal(0, 1, a.shape)
        b = np.clip(a.astype(float) + noise, 0, 255).astype(np.uint8)
        self.assertTrue(settle_metric(a, b, P)['stable'])

    def test_motion_is_not_registered_away(self):
        a = scene()
        for delta in ([0.4, 0], [0, -0.4], [2, 1], [-1, 0]):
            metric = settle_metric(a, shifted(a, delta), P)
            self.assertFalse(metric['stable'], (delta, metric))
            self.assertGreater(metric['motion_px'], 0.2)

    def test_untextured_does_not_count_as_still(self):
        a = np.full((240, 320), 100, np.uint8)
        metric = settle_metric(a, a, P)
        self.assertFalse(metric['stable'])
        self.assertIsNone(metric['motion_px'])

    def test_settling_ignores_unselected_plane(self):
        a = scene()
        b = a.copy()
        b[:, :90] = np.random.default_rng(4).integers(0, 255, (240, 90), dtype=np.uint8)
        self.assertTrue(settle_metric(a, b, P, radius=40)['stable'])


REST = sorted((Path(__file__).resolve().parent / 'settle_rest_20261204' / 'rest_frames').glob('*.png'))[:8]


@unittest.skipUnless(len(REST) == 8, 'resting-camera frames are not present')
class RealCameraAtRest(unittest.TestCase):
    """Frames of the head camera with no motion commanded (whole-frame shift under 0.02 px)."""
    TEXTURED = [(640, 360), (320, 360), (960, 360), (640, 540), (960, 540), (320, 180)]

    @classmethod
    def setUpClass(cls):
        cls.frames = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in REST]

    def test_a_still_camera_counts_as_still(self):
        for point in self.TEXTURED:
            for radius in (32, 48):
                for first, second in list(zip(range(7), range(1, 8))) + [(0, 7)]:
                    metric = settle_metric(self.frames[first], self.frames[second], point, radius=radius)
                    self.assertTrue(metric['stable'], (point, radius, first, second, metric))
                    self.assertLess(metric['motion_px'], 0.15)

    def test_a_real_shift_is_still_seen(self):
        height, width = self.frames[0].shape
        for point in self.TEXTURED:
            for dx, dy in ((0.3, 0), (0, -0.3), (0.21, 0.21)):
                moved = cv2.warpAffine(self.frames[1], np.float32([[1, 0, dx], [0, 1, dy]]), (width, height),
                                       flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                metric = settle_metric(self.frames[0], moved, point, radius=32)
                self.assertFalse(metric['stable'], (point, dx, dy, metric))

    def test_the_blown_out_patch_is_refused_for_lack_of_texture(self):
        metric = settle_metric(self.frames[0], self.frames[1], (640, 180), radius=32)
        self.assertFalse(metric['stable'])
        self.assertFalse(metric['texture'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
