"""Check the image-settling test against frames taken while the camera is known to be at rest.

The settling test (flying_probe_vision/local_fiducial.py: settle_metric) is meant to answer
"has the picture stopped moving?". If it reports "not still" on frames of a camera that is
verifiably still, the test measures something other than motion. This script measures that.

Input: a folder of consecutive PNG frames from the head camera with no motion commanded
(sorted by file name). Output: a JSON summary and a short printout. It reads frames only;
it never talks to the controller or the camera.

  python settle_rest_analysis.py FRAME_DIR --code-dir ../flying_probe_vision --out analysis.json

Needs numpy and opencv (the Pi's flying_probe_vision/.venv has both).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def load_frames(folder):
    paths = sorted(Path(folder).glob("*.png"))
    if len(paths) < 10:
        raise SystemExit(f"need at least 10 frames in {folder}, found {len(paths)}")
    frames = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in paths]
    if any(f is None for f in frames) or len({f.shape for f in frames}) != 1:
        raise SystemExit("unreadable frame or frame sizes differ")
    return paths, frames


def pct(values, q):
    values = [v for v in values if v is not None]
    return float(np.percentile(values, q)) if values else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", help="folder of consecutive PNG frames of a camera at rest")
    ap.add_argument("--code-dir", default=str(Path(__file__).resolve().parents[1] / "flying_probe_vision"),
                    help="folder holding local_fiducial.py (default: the repository's)")
    ap.add_argument("--radius", type=int, default=32, help="settle radius in px (head_centering uses 32-48)")
    ap.add_argument("--out", default="settle_rest_analysis.json")
    args = ap.parse_args()
    sys.path.insert(0, args.code_dir)
    from local_fiducial import settle_metric
    try:
        from local_fiducial import DIFFERENCE_LIMIT, MOTION_LIMIT
    except ImportError:  # versions before d531250 keep the limits as defaults
        MOTION_LIMIT, DIFFERENCE_LIMIT = 0.20, 0.04

    paths, frames = load_frames(args.frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f for f in frames]
    h, w = gray[0].shape
    stack = np.stack([g.astype(np.float32) for g in gray])
    mean_img, sigma_img = stack.mean(axis=0), stack.std(axis=0)
    out = {"frames": len(frames), "size": [w, h], "radius_px": args.radius,
           "limits": {"motion_px": MOTION_LIMIT, "difference": DIFFERENCE_LIMIT}}

    # 1. Is the camera really at rest? Whole-frame translation against the first frame,
    #    and brightness of the whole frame over time.
    shifts = np.array([cv2.phaseCorrelate(stack[0], stack[i])[0] for i in range(1, len(stack))])
    frame_means = stack.mean(axis=(1, 2))
    out["rest_evidence"] = {
        "phase_correlation_dx_range_px": [float(shifts[:, 0].min()), float(shifts[:, 0].max())],
        "phase_correlation_dy_range_px": [float(shifts[:, 1].min()), float(shifts[:, 1].max())],
        "frame_mean_gray_std": float(frame_means.std()),
        "frame_mean_gray_range": [float(frame_means.min()), float(frame_means.max())],
    }

    # 2. The real test on a 3x3 grid of candidate mark positions, consecutive frame pairs.
    grid = []
    for row in (1, 2, 3):
        for col in (1, 2, 3):
            cx, cy = int(w * col / 4), int(h * row / 4)
            metrics = [settle_metric(frames[i], frames[i + 1], point=(cx, cy), radius=args.radius)
                       for i in range(len(frames) - 1)]
            sl = (slice(cy - args.radius, cy + args.radius + 1), slice(cx - args.radius, cx + args.radius + 1))
            motion = [m["motion_px"] for m in metrics]
            diff = [m["difference"] for m in metrics]
            grid.append({
                "point_px": [cx, cy],
                "pairs": len(metrics),
                "texture_ok_pairs": int(sum(m["texture"] for m in metrics)),
                "stable_pairs": int(sum(m["stable"] for m in metrics)),
                "mean_gray": float(mean_img[sl].mean()),
                "local_contrast_std": float(mean_img[sl].std()),
                "temporal_sigma_gray": float(sigma_img[sl].mean()),
                "motion_px": {"median": pct(motion, 50), "p90": pct(motion, 90), "max": pct(motion, 100)},
                "difference": {"median": pct(diff, 50), "p90": pct(diff, 90), "max": pct(diff, 100)},
            })
    out["grid"] = grid

    # 3. Where does the frame-to-frame noise sit? (brightness bins and edge-strength bins)
    gx = cv2.Sobel(mean_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean_img, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    out["noise_by_brightness"] = []
    for lo, hi in ((0, 40), (40, 80), (80, 120), (120, 160), (160, 200), (200, 256)):
        m = (mean_img >= lo) & (mean_img < hi)
        out["noise_by_brightness"].append({"gray": [lo, hi], "pixel_share": float(m.mean()),
                                           "sigma_median": float(np.median(sigma_img[m])) if m.any() else None})
    edges = np.percentile(grad, [0, 25, 50, 75, 90, 99, 100])
    out["noise_by_edge_strength"] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (grad >= a) & (grad <= b)
        out["noise_by_edge_strength"].append({"gradient": [float(a), float(b)],
                                              "sigma_median": float(np.median(sigma_img[m]))})

    # 4. Can the test see a real shift? Translate the second frame of a pair by a known amount.
    centre = (w // 2, h // 2)
    out["shift_detection_at_centre"] = []
    for s in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        motion, diff = [], []
        for i in range(min(20, len(frames) - 1)):
            moved = cv2.warpAffine(frames[i + 1], np.float32([[1, 0, s], [0, 1, 0]]), (w, h),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            m = settle_metric(frames[i], moved, point=centre, radius=args.radius)
            motion.append(m["motion_px"])
            diff.append(m["difference"])
        mm, dd = pct(motion, 50), pct(diff, 50)
        out["shift_detection_at_centre"].append({
            "shift_px": s, "motion_px_median": mm, "difference_median": dd,
            "motion_test_flags": bool(mm is not None and mm > MOTION_LIMIT),
            "difference_test_flags": bool(dd > DIFFERENCE_LIMIT)})

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{len(frames)} frames {w}x{h}; limits: motion<={MOTION_LIMIT} px, difference<={DIFFERENCE_LIMIT}")
    r = out["rest_evidence"]
    print(f"rest: phase-corr dx {r['phase_correlation_dx_range_px']} dy {r['phase_correlation_dy_range_px']} px; "
          f"frame-mean brightness std {r['frame_mean_gray_std']:.3f}")
    print("point         contrast  sigma  stable/pairs  motion med   difference med (limit %.2f)" % DIFFERENCE_LIMIT)
    for g in grid:
        mo = g["motion_px"]["median"]
        print("(%4d,%4d)    %6.1f  %5.2f   %3d/%-3d      %s       %.4f" % (
            g["point_px"][0], g["point_px"][1], g["local_contrast_std"], g["temporal_sigma_gray"],
            g["stable_pairs"], g["pairs"], "n/a  " if mo is None else "%.3f" % mo, g["difference"]["median"]))
    print("real shift at centre (px -> motion_px / difference):")
    for d in out["shift_detection_at_centre"]:
        print("  %.1f -> %s / %.4f" % (d["shift_px"], "n/a" if d["motion_px_median"] is None else "%.3f" % d["motion_px_median"],
                                     d["difference_median"]))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
