"""Import confirmed samples without inventing or replacing measurements."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
reference = json.loads((root / 'probe_targets_pointer.json').read_text(encoding='utf-8-sig'))
confirmed = json.loads((root / 'confirmed_samples.json').read_text(encoding='utf-8-sig'))
image = root / 'pointer_raw.png'
seed = {
    'version': 1, 'revision': 1,
    'reference': {
        'resolution': reference['resolution'],
        'captured_at': '2026-12-03T11:19:07+00:00',
        'sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
        'markers': [dict(id=p['id'], corners_px=p['corners_px'],
                         target_corner_index=p['target_corner_index'], px=p['target_px'])
                    for p in reference['points']],
    },
    'samples': [dict(id=p['marker_id'], xy=p['machine_xy'],
                     target_corner_index=p['target_corner_index'],
                     recorded_at=p['recorded_at_utc'],
                     motion_before=p['motion_before'], motion_after=p['motion_after'])
                for p in confirmed['samples'] if p['alignment_confirmed_by_user']],
    'center_px': None, 'fit': None, 'validation': None,
    'installed_fingerprint': None, 'camera_changed': False,
    'camera_change_details': None,
}
assert len(seed['reference']['markers']) == 8
destination = root / 'wizard_seed.json'
destination.write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'seed_file': str(destination), 'confirmed_ids': [p['id'] for p in seed['samples']]}))
