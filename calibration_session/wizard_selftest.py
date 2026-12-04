"""Isolated wizard regression checks: static image and fake motion only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent / 'source'))
import calibration_wizard as module
from globalcam import GlobalCalibration


class FakeMotion:
    def __init__(self):
        self.value = dict(connected=True, state='Idle', homed=True, homing=False,
                          x=0.0, y=0.0, target=None, msg='simulated')
        self.queue = []

    def __call__(self):
        return copy.deepcopy(self.queue.pop(0) if self.queue else self.value)


class FakeStation:
    def __init__(self, frame, path):
        self.frame = frame
        h, w = frame.shape[:2]
        self.cam = SimpleNamespace(width=w, height=h,
                                  hub=SimpleNamespace(get=lambda: (1, self.frame.copy())))
        self.cal = GlobalCalibration(str(path))

    def _fresh_frame(self):
        return self.frame.copy()

    def calibrate(self, points, fit_distortion):
        self.cal.fit_and_save(points, fit_distortion, self.cam.width, self.cam.height)

    def clear_calibration(self):
        self.cal.clear()


def xy_for(px):
    return [(px[0] - 850) * .45, 280 - (px[1] - 200) * .45]


def run():
    frame = cv2.imread(sys.argv[1])
    assert frame is not None
    module.STABLE_INTERVAL_S = .001
    # A test must never fall back to any real hardware reader.
    module.MotionReader.__call__ = lambda self: (_ for _ in ()).throw(AssertionError('real motion reader called'))
    checks = []
    with tempfile.TemporaryDirectory(prefix='wizard-test-') as temporary:
        root = Path(temporary)
        station = FakeStation(frame, root / 'calibration.json')
        motion = FakeMotion()
        state_path = str(root / 'wizard_state.json')
        bp = module.make_blueprint(station, state_path=state_path, motion_reader=motion)
        app = Flask(__name__)
        app.register_blueprint(bp)
        client = app.test_client()
        base = '/api/global/wizard'

        def state():
            response = client.get(base + '/state')
            assert response.status_code == 200, response.json
            return response.json

        def post(path, expected=200, **body):
            body.setdefault('revision', state()['revision'])
            response = client.post(base + '/' + path, json=body)
            assert response.status_code == expected, (path, response.status_code, response.json)
            return response.json

        initial = state()
        assert initial['current_id'] == 1 and not initial['samples']
        full = post('reference')
        assert len(full['reference']['markers']) == 8
        assert client.get(base + '/reference.png').data.startswith(b'\x89PNG')
        markers = {m['id']: m for m in full['reference']['markers']}
        checks.append('real static frame detects all 8 IDs; frozen PNG is readable')

        post('capture', expected=409, id=1, revision=0)
        post('capture', expected=409, id=2)
        motion.value['state'] = 'Run'
        post('capture', expected=400, id=1)
        motion.value['state'] = 'Idle'
        moving = copy.deepcopy(motion.value)
        moving['x'] = 1.0
        motion.queue = [copy.deepcopy(motion.value), moving]
        post('capture', expected=400, id=1)
        motion.value['connected'] = False
        post('capture', expected=503, id=1)
        motion.value['connected'] = True
        assert not state()['samples']
        checks.append('stale revision, wrong step, running, drifting and disconnected captures rejected')

        for mid in module.ORDER:
            motion.value['x'], motion.value['y'] = xy_for(markers[mid]['px'])
            recorded = post('capture', id=mid)
            assert next(s for s in recorded['samples'] if s['id'] == mid)['xy'] == [motion.value['x'], motion.value['y']]
        assert len(state()['samples']) == 8 and state()['current_id'] is None
        post('capture', expected=409, id=1)
        reloaded = module.CalibrationWizard(station, state_path=state_path, motion_reader=motion)
        assert len(reloaded.state()['samples']) == 8
        checks.append('8 sequential records persist across reload; duplicates need explicit replacement')

        post('fit', expected=409, fit_distortion=False)
        post('reference')
        fitted = post('fit', fit_distortion=False)
        assert fitted['fit_valid'] and fitted['fit']['rms_mm'] < .01
        centre = [1150.0, 490.0]
        post('center', px=centre)
        predicted = xy_for(centre)
        motion.value['x'], motion.value['y'] = predicted[0] + .6, predicted[1] + .8
        verified = post('validate')
        assert abs(verified['validation']['error_mm'] - 1.0) < .01
        assert station.cal.data['points'] and len(station.cal.data['points']) == 8
        checks.append('fit recovers known geometry; independent validation measures 1 mm without entering fit')

        before_revision = state()['revision']
        station.frame = np.zeros_like(frame)
        post('reference', expected=400)
        assert state()['revision'] == before_revision and len(state()['samples']) == 8
        station.frame = frame
        checks.append('failed incomplete reference capture preserves all existing points')

        transform = np.float32([[1, 0, 14], [0, 1, 9]])
        station.frame = cv2.warpAffine(frame, transform, (frame.shape[1], frame.shape[0]))
        time.sleep(2.2)
        shifted = state()
        assert shifted.get('camera_monitor', {}).get('status') == 'changed', shifted.get('camera_monitor')
        assert not shifted['fit_valid'] and shifted['fit'] is None
        assert len(shifted['samples']) == 8 and station.cal.data is None
        post('fit', expected=409, fit_distortion=False)
        refreshed = post('reference')
        assert len(refreshed['samples']) == 8
        assert {m['id']: m['target_corner_index'] for m in refreshed['reference']['markers']} == {
            mid: marker['target_corner_index'] for mid, marker in markers.items()}
        refitted = post('fit', fit_distortion=False)
        assert refitted['fit_valid'] and refitted['fit']['rms_mm'] < .2
        checks.append('camera drift invalidates owned global calibration; refresh preserves machine XY and corner identity')

        undone = post('undo', id=2)
        assert undone['current_id'] == 2 and not undone['fit_valid'] and station.cal.data is None
        checks.append('undo invalidates fit and returns to the missing step')

        centre_bad = [float(frame.shape[1]), 100]
        post('center', expected=400, px=centre_bad)
        checks.append('out-of-image validation points rejected')
    print(json.dumps({'passed': len(checks), 'checks': checks, 'hardware_access': False}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
