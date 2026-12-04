"""Offline test of the ?preview=1 stream path: sizes, and no encoding without clients. No hardware."""
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "flying_probe_vision"))

import cv2
import numpy as np
import app
import cameras
import globalcam


class FakeCam:
    def __init__(self):
        self.hub, self.meter = cameras.FrameHub(), cameras.RateMeter()


def decode(jpg):
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE).shape[::-1]


class PreviewStream(unittest.TestCase):
    def feed(self, cam, n=6):
        frame = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
        for _ in range(n):
            cam.hub.put(frame)
            time.sleep(0.12)

    def test_encode_preview_is_half_size(self):
        jpg = globalcam.encode_preview(np.zeros((1080, 1920, 3), np.uint8))
        self.assertEqual(decode(jpg), (960, 540))

    def test_pipeline_encodes_only_for_connected_clients(self):
        cam = FakeCam()
        pipe = app.ViewPipeline(cam)
        pipe.start()
        self.feed(cam)
        self.assertEqual((pipe.jpegs.get()[0], pipe.preview_jpegs.get()[0]), (0, 0))
        pipe.client(+1, preview=True)
        self.feed(cam)
        self.assertEqual(pipe.jpegs.get()[0], 0)
        self.assertGreater(pipe.preview_jpegs.get()[0], 0)
        self.assertEqual(decode(pipe.preview_jpegs.get()[1]), (640, 360))
        pipe.client(-1, preview=True)
        pipe.client(+1)
        self.feed(cam)
        self.assertEqual(decode(pipe.jpegs.get()[1]), (1280, 720))
        count = pipe.preview_jpegs.get()[0]
        self.feed(cam)
        self.assertEqual(pipe.preview_jpegs.get()[0], count)
        pipe.client(-1)


if __name__ == "__main__":
    unittest.main()
