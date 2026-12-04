"""Read a saved camera frame and prepare ArUco pixels; never access motion hardware."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("output_prefix")
    args = parser.parse_args()
    source = Path(args.image)
    frame = cv2.imread(str(source))
    if frame is None:
        raise SystemExit("Cannot read image")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, rejected = detector.detectMarkers(frame)
    rows = []
    marked = frame.copy()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(marked, corners, ids)
        for marker_id, box in sorted(zip(ids.ravel(), corners), key=lambda p: int(p[0])):
            box = box.reshape(4, 2).astype(float)
            # The image of the physical square centre is its diagonal intersection.
            a, b = box[2] - box[0], box[3] - box[1]
            t = np.linalg.solve(np.column_stack([a, -b]), box[1] - box[0])[0]
            centre = box[0] + t * a
            # One sharp OUTER BLACK corner is easier to align physically than the patterned centre.
            # Select the visually upper-left corner in this frozen image, preserve its exact index.
            target_index = int(np.argmin(box[:, 0] + box[:, 1]))
            target = box[target_index]
            rows.append({"id": int(marker_id), "corners_px": box.round(3).tolist(),
                         "center_px": centre.round(3).tolist(), "target_corner_index": target_index,
                         "target_px": target.round(3).tolist(), "machine_xy": None})
            x, y = np.rint(target).astype(int)
            cv2.circle(marked, (x, y), 10, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.line(marked, (x - 16, y), (x + 16, y), (0, 165, 255), 1, cv2.LINE_AA)
            cv2.line(marked, (x, y - 16), (x, y + 16), (0, 165, 255), 1, cv2.LINE_AA)
            cv2.putText(marked, f"ID {int(marker_id)} target", (x - 18, y - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
    result = {"source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "resolution": [frame.shape[1], frame.shape[0]], "dictionary": "DICT_4X4_50",
              "calibrated": False, "points": rows,
              "missing_expected_ids": sorted(set(range(8)) - {r['id'] for r in rows}),
              "rejected_candidate_count": len(rejected),
              "note": "Pixels only. Each orange target needs a measured, stationary machine XY; no coordinates are inferred from placement."}
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if not cv2.imwrite(str(prefix.with_suffix('.png')), marked):
        raise SystemExit("Cannot save annotation")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
