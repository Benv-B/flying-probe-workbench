"""Offline, fixed-height head-camera XY analysis. No camera, network or motion access.

Usage: python head_xy_fit.py session/manifest.json --roi 350,100,705,535
       python head_xy_fit.py --selftest

Manifest v1: resolution, origin_xy, frames[{path, xy, role, phase, pose_id,
sample_index, endpoint, t}]. Paths are relative to the manifest. Every transit
frame is tracked; only training endpoints fit J. Validation never fits J.
Outputs are review artifacts, not an installed production calibration.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def finite_xy(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(name + " must contain two numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(name + " must contain finite numbers")
    return np.asarray(value, dtype=float)


def robust_j(q, displacement):
    """Fit dp = J dq through zero; displacement is poses x persistent points x 2."""
    q, displacement = np.asarray(q, float), np.asarray(displacement, float)
    if np.linalg.matrix_rank(q) != 2:
        raise ValueError("Training movement does not span both machine axes")
    x = np.repeat(q, displacement.shape[1], axis=0)
    y = displacement.reshape(-1, 2)
    weights = np.ones(len(x))
    for _ in range(12):
        sw = np.sqrt(weights)[:, None]
        b = np.linalg.lstsq(x * sw, y * sw, rcond=None)[0]
        residual = np.linalg.norm(y - x @ b, axis=1)
        scale = max(0.25, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        weights = np.minimum(1., 1.5 * scale / np.maximum(residual, 1e-12))
    return b.T


def stats(values):
    values = np.asarray(values, float).reshape(-1)
    if not len(values):
        return {"rms": None, "max": None, "median": None, "p95": None, "count": 0}
    return {"rms": float(np.sqrt(np.mean(values ** 2))), "max": float(np.max(values)),
            "median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "count": int(len(values))}


def errors(q, displacement, j):
    residual_px = displacement - np.asarray(q)[:, None, :] @ j.T
    residual_mm = residual_px @ np.linalg.inv(j).T
    return residual_px, residual_mm


def load_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    finite_xy(data.get("origin_xy"), "origin_xy")
    size = data.get("resolution")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("Manifest resolution is invalid")
    frames = data.get("frames")
    if not isinstance(frames, list) or len(frames) < 3:
        raise ValueError("At least three captured frames are required")
    for item in frames:
        finite_xy(item.get("xy"), "frame.xy")
        if not isinstance(item.get("path"), str) or not item["path"]:
            raise ValueError("Every frame needs a PNG path")
        if item.get("role") not in {"baseline", "train", "return", "validation"}:
            raise ValueError("Unknown frame role")
        if type(item.get("endpoint")) is not bool or "pose_id" not in item:
            raise ValueError("Every frame needs explicit endpoint and pose_id")
    return data


def track(cv, root, manifest, roi, max_jump, min_features):
    frames, size = manifest["frames"], manifest["resolution"]
    first = cv.imread(str(root / frames[0]["path"]), cv.IMREAD_GRAYSCALE)
    if first is None or list(first.shape[::-1]) != size:
        raise ValueError("First frame is missing or has a different resolution")
    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError("ROI must lie inside the image")
    mask = np.zeros_like(first)
    mask[y1:y2, x1:x2] = 255
    points = cv.goodFeaturesToTrack(first, maxCorners=80, qualityLevel=.03,
                                   minDistance=14, mask=mask, blockSize=7)
    if points is None or len(points) < min_features:
        raise ValueError("Too few clear reference texture features")
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, .01)
    cv.cornerSubPix(first, points, (5, 5), (-1, -1), criteria)
    count = len(points)
    tracks = np.full((len(frames), count, 2), np.nan, dtype=np.float32)
    tracks[0] = points.reshape(-1, 2)
    alive = np.arange(count)
    prev, last = first, first
    steps = []
    failure = None
    processed = 1
    for i, frame in enumerate(frames[1:], 1):
        current = cv.imread(str(root / frame["path"]), cv.IMREAD_GRAYSCALE)
        if current is None or list(current.shape[::-1]) != size:
            failure = "Frame %d is missing or its resolution changed" % i
            break
        dq = np.asarray(frame["xy"]) - np.asarray(frames[i - 1]["xy"])
        if np.max(np.abs(dq)) > .56:
            failure = "Frame %d skips a machine microstep (>0.56 mm on an axis)" % i
            break
        old = tracks[i - 1, alive].reshape(-1, 1, 2)
        new, forward, _ = cv.calcOpticalFlowPyrLK(prev, current, old, None,
                    winSize=(25, 25), maxLevel=3, criteria=criteria)
        if new is None or forward is None:
            failure = "LK forward tracking failed at frame %d" % i
            break
        back, backward, _ = cv.calcOpticalFlowPyrLK(current, prev, new, None,
                    winSize=(25, 25), maxLevel=3, criteria=criteria)
        if back is None or backward is None:
            failure = "LK backward tracking failed at frame %d" % i
            break
        old, new, back = [p.reshape(-1, 2) for p in (old, new, back)]
        fb = np.linalg.norm(back - old, axis=1)
        good = (forward.ravel() == 1) & (backward.ravel() == 1) & (fb <= .8)
        good &= np.isfinite(new).all(axis=1)
        good &= (new[:, 0] >= 6) & (new[:, 0] < size[0] - 6) & (new[:, 1] >= 6) & (new[:, 1] < size[1] - 6)
        valid = np.flatnonzero(good)
        if len(valid) < min_features:
            failure = "Only %d forward/backward tracks remain at frame %d" % (len(valid), i)
            break
        affine, inliers = cv.estimateAffine2D(old[valid], new[valid], method=cv.RANSAC,
                             ransacReprojThreshold=1.2, maxIters=2000, confidence=.995, refineIters=10)
        if affine is None or inliers is None:
            failure = "Local affine tracking check failed at frame %d" % i
            break
        valid = valid[inliers.ravel() != 0]
        if len(valid) < min_features:
            failure = "Only %d affine-consistent tracks remain at frame %d" % (len(valid), i)
            break
        shift = np.median(new[valid] - old[valid], axis=0)
        limit = max_jump if np.linalg.norm(dq) > .03 else min(max_jump, 5.)
        singular = np.linalg.svd(affine[:, :2], compute_uv=False)
        if np.linalg.norm(shift) > limit or singular.min() < .9 or singular.max() > 1.1:
            failure = "Implausible image jump/deformation at frame %d; possible periodic mismatch" % i
            break
        alive = alive[valid]
        tracks[i, alive] = new[valid]
        steps.append({"frame": i, "survivors": len(alive), "median_shift_px": shift.tolist(),
                      "fb_p95_px": float(np.percentile(fb[valid], 95)),
                      "machine_delta_xy": dq.tolist(), "affine": affine.tolist()})
        processed = i + 1
        prev, last = current, current
    return tracks[:processed], first, last, steps, failure


def endpoint_groups(frames, tracks):
    groups = {}
    for i, frame in enumerate(frames[:len(tracks)]):
        if frame["endpoint"]:
            key = (str(frame["pose_id"]), frame["role"], frame.get("phase", "training"))
            groups.setdefault(key, []).append(i)
    result = []
    for (pose, role, phase), indices in groups.items():
        q = np.asarray([frames[i]["xy"] for i in indices])
        if np.max(np.linalg.norm(q - np.median(q, axis=0), axis=1)) > .03:
            raise ValueError("Endpoint %s combines different machine positions" % pose)
        result.append({"pose_id": pose, "role": role, "phase": phase, "indices": indices,
                       "xy": np.median(q, axis=0), "points": np.median(tracks[indices], axis=0)})
    return result


def evaluate(manifest, tracks, ids, aim, roi, cv, thresholds):
    frames, origin = manifest["frames"], np.asarray(manifest["origin_xy"])
    groups = endpoint_groups(frames, tracks)
    baseline = [g for g in groups if g["role"] == "baseline"]
    if len(baseline) != 1 or len(baseline[0]["indices"]) < 3:
        raise ValueError("Exactly one baseline with at least three stationary frames is required")
    reference = baseline[0]["points"]
    train = [g for g in groups if g["role"] in {"train", "return", "baseline"} and g["phase"] != "validation"]
    validation = [g for g in groups if g["role"] == "validation"]
    returns = [g for g in groups if g["role"] == "return"]
    if not validation or not returns:
        raise ValueError("Independent validation and return endpoints are required")
    q = np.asarray([g["xy"] - origin for g in train])
    disp = np.asarray([g["points"] - reference for g in train])
    j = robust_j(q, disp)
    condition = float(np.linalg.cond(j))
    if not math.isfinite(condition) or condition > 1e6:
        raise ValueError("Estimated J is singular or unusable")
    inv = np.linalg.inv(j)
    reasons = []
    if np.linalg.norm(baseline[0]["xy"] - origin) > .03:
        reasons.append("Baseline is not at the declared machine origin")
    if any(sum(g["phase"] == phase for g in returns) < 4 for phase in ("training", "validation")):
        reasons.append("Each of the eight excursions must include a captured return")
    if condition > 10:
        reasons.append("J condition number exceeds 10")
    train_px, train_mm = errors(q, disp, j)
    if np.max(np.linalg.norm(train_mm, axis=-1)) > thresholds["validation_mm"]:
        reasons.append("Training residual exceeds validation tolerance")
    summaries = []
    val_errors, closure_errors, jitter_px, jitter_mm = [], [], [], []
    for group in groups:
        actual = group["xy"] - origin
        delta = group["points"] - reference
        predicted = delta @ inv.T
        err = np.linalg.norm(predicted - actual, axis=1)
        indices = group["indices"]
        qi = np.asarray([frames[i]["xy"] for i in indices])
        stationary = tracks[indices] - group["points"] - (qi - group["xy"])[:, None, :] @ j.T
        spx = np.linalg.norm(stationary, axis=-1)
        smm = np.linalg.norm(stationary @ inv.T, axis=-1)
        if len(indices) >= 3:
            jitter_px.extend(spx.ravel())
            jitter_mm.extend(smm.ravel())
        else:
            reasons.append("Endpoint %s has fewer than three stationary frames" % group["pose_id"])
        item = {"pose_id": group["pose_id"], "role": group["role"], "phase": group["phase"],
                "frame_indices": indices, "xy": group["xy"].tolist(), "actual_delta_xy": actual.tolist(),
                "median_pixel_delta": np.median(delta, axis=0).tolist(),
                "per_feature_displacement_px": delta.tolist(),
                "per_feature_residual_px": (delta - actual @ j.T).tolist(),
                "median_predicted_delta_xy": np.median(predicted, axis=0).tolist(),
                "per_feature_error_mm": err.tolist(), "error_mm": stats(err),
                "median_prediction_error_mm": float(np.linalg.norm(np.median(predicted, axis=0) - actual)),
                "jitter_px": stats(spx), "jitter_mm": stats(smm)}
        summaries.append(item)
        if group["role"] == "validation":
            val_errors.extend(err)
        elif group["role"] == "return":
            closure_errors.extend(err)
            if np.linalg.norm(actual) > .03:
                reasons.append("Return endpoint %s is not at origin" % group["pose_id"])
    if max(val_errors) > thresholds["validation_mm"]:
        reasons.append("Independent maximum validation error exceeds %.3f mm" % thresholds["validation_mm"])
    if max(closure_errors) > thresholds["closure_mm"]:
        reasons.append("Maximum return closure error exceeds %.3f mm" % thresholds["closure_mm"])
    if not jitter_mm or max(jitter_mm) > thresholds["closure_mm"]:
        reasons.append("Stationary jitter is unavailable or exceeds closure tolerance")
    expected_train = [(2, 0), (-2, 0), (0, 2), (0, -2)]
    expected_val = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for expected, rows, label in ((expected_train, train, "training"), (expected_val, validation, "validation")):
        positions = np.asarray([g["xy"] - origin for g in rows])
        if any(np.min(np.linalg.norm(positions - target, axis=1)) > .05 for target in expected):
            reasons.append("Required %s endpoints are missing" % label)
    hull = cv.convexHull(reference.astype(np.float32))
    area = float(cv.contourArea(hull))
    spans = np.ptp(reference, axis=0)
    coverage = area / ((roi[2] - roi[0]) * (roi[3] - roi[1]))
    aim_inside = cv.pointPolygonTest(hull, tuple(float(v) for v in aim), False) >= 0
    if min(spans) < 100 or coverage < .15:
        reasons.append("Persistent texture features have insufficient spatial coverage")
    if not aim_inside:
        reasons.append("Aim pixel is outside the validated feature convex hull")
    per_feature = []
    for k, feature_id in enumerate(ids):
        local_j = robust_j(q, disp[:, k:k + 1, :])
        per_feature.append({"id": int(feature_id), "reference_px": reference[k].tolist(),
                            "J": local_j.tolist(), "train_error_mm": stats(np.linalg.norm(train_mm[:, k], axis=1))})
    return {"accepted": not reasons, "rejection_reasons": list(dict.fromkeys(reasons)),
            "J_px_per_mm": j.tolist(), "M_mm_per_px": (-inv).tolist(), "condition_number": condition,
            "formula": "deltaXY = M @ (target_pixel - aim_pixel); targetXY = currentXY + deltaXY",
            "recommended_max_correction_mm": 1.0,
            "aim_pixel": list(aim), "aim_is_optical_principal_point": False,
            "training_error_px": stats(np.linalg.norm(train_px, axis=-1)),
            "training_error_mm": stats(np.linalg.norm(train_mm, axis=-1)),
            "validation_error_mm": stats(val_errors), "return_closure_error_mm": stats(closure_errors),
            "stationary_jitter_px": stats(jitter_px), "stationary_jitter_mm": stats(jitter_mm),
            "feature_distribution": {"count": len(ids), "span_px": spans.tolist(), "hull_area_px": area,
                "roi_hull_fraction": coverage, "aim_inside_hull": bool(aim_inside), "hull_px": hull.reshape(-1, 2).tolist()},
            "endpoints": summaries, "features": per_feature}


def artifacts(cv, output, first, last, tracks, ids, roi, aim):
    files = {}
    for name, source, index in (("first_features", first, 0), ("last_features", last, -1)):
        canvas = cv.cvtColor(source, cv.COLOR_GRAY2BGR)
        cv.rectangle(canvas, tuple(roi[:2]), tuple(roi[2:]), (0, 220, 220), 1)
        cv.drawMarker(canvas, tuple(int(round(v)) for v in aim), (0, 0, 255), cv.MARKER_CROSS, 20, 1)
        for k, feature_id in enumerate(ids):
            point = tuple(np.round(tracks[index, k]).astype(int))
            cv.circle(canvas, point, 3, (40, 240, 40), 1)
            cv.putText(canvas, str(feature_id), (point[0] + 4, point[1] - 4), cv.FONT_HERSHEY_SIMPLEX, .32, (40, 240, 40), 1)
        file = output / (name + ".png")
        if not cv.imwrite(str(file), canvas):
            raise OSError("Cannot write " + str(file))
        files[name] = str(file)
    canvas = cv.cvtColor(first, cv.COLOR_GRAY2BGR)
    for k, feature_id in enumerate(ids):
        color = (int(50 + feature_id * 71 % 205), int(50 + feature_id * 43 % 205), int(50 + feature_id * 97 % 205))
        path = np.round(tracks[:, k]).astype(np.int32).reshape(-1, 1, 2)
        cv.polylines(canvas, [path], False, color, 1, cv.LINE_AA)
    file = output / "feature_tracks.png"
    if not cv.imwrite(str(file), canvas):
        raise OSError("Cannot write " + str(file))
    files["feature_tracks"] = str(file)
    np.savez_compressed(output / "feature_tracks.npz", points=tracks, feature_ids=ids)
    files["tracks_npz"] = str(output / "feature_tracks.npz")
    return files


def analyze(manifest_path, output, roi=(350, 100, 705, 535), aim=(640., 360.),
            max_jump=24., min_features=15, max_validation=.2, max_closure=.1):
    import cv2 as cv
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"version": 1, "accepted": False, "manifest": str(manifest_path),
              "scope": "local_fixed_height_only", "intrinsics_calibrated": False, "distortion_calibrated": False,
              "installed_in_production": False,
              "limitations": ["Valid only for unchanged camera mount, focus, resolution and target-plane height.",
                 "Machine MPos is the millimetre reference; these checks are not independent metrology.",
                 "Aim is an image reticle, not a calibrated principal point or probe tip.",
                 "Validation excludes large image offsets and untested parts of the field of view.",
                 "No feature is replenished or re-numbered after the first frame."],
              "thresholds": {"validation_mm": max_validation, "closure_mm": max_closure,
                 "minimum_persistent_features": min_features, "lk_fb_px": .8, "maximum_step_px": max_jump}}
    try:
        data = load_manifest(manifest_path)
        report.update({"resolution": data["resolution"], "origin_xy": data["origin_xy"], "roi_xyxy": list(roi)})
        tracks, first, last, steps, failure = track(cv, manifest_path.parent, data, roi, max_jump, min_features)
        ids = np.flatnonzero(np.isfinite(tracks).all(axis=(0, 2)))
        persistent = tracks[:, ids]
        report.update({"frames_expected": len(data["frames"]), "frames_processed": len(tracks),
                       "initial_feature_count": tracks.shape[1], "persistent_feature_count": len(ids),
                       "persistent_feature_ids": ids.tolist(), "tracking_steps": steps})
        report["artifacts"] = artifacts(cv, output, first, last, persistent, ids, roi, aim)
        if failure:
            raise ValueError(failure)
        if len(ids) < min_features:
            raise ValueError("Too few features survived the complete sequence")
        report.update(evaluate(data, persistent, ids, aim, roi, cv, report["thresholds"]))
    except (ValueError, OSError, np.linalg.LinAlgError, cv.error) as exc:
        report["accepted"] = False
        report["rejection_reasons"] = [str(exc)]
    (output / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def selftest():
    rng = np.random.default_rng(7)
    q = np.array([[0, 0], [2, 0], [0, 0], [-2, 0], [0, 0], [0, 2], [0, 0], [0, -2], [0, 0]], float)
    truth = np.array([[-18., 2.], [-1., -17.]])
    disp = q[:, None, :] @ truth.T + rng.normal(0, .025, (len(q), 40, 2))
    disp[1, 0] += [7, -5]
    fitted = robust_j(q, disp)
    assert np.max(np.abs(fitted - truth)) < .02
    v = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], float)
    clean = np.repeat((v @ truth.T)[:, None, :], 40, axis=1)
    _, mm = errors(v, clean, fitted)
    assert np.max(np.linalg.norm(mm, axis=-1)) < .002
    broken = clean.copy()
    broken[0] += [8., 0.]
    assert np.max(np.linalg.norm(errors(v, broken, fitted)[1], axis=-1)) > .2
    p, aim = np.array([650., 350.]), np.array([640., 360.])
    dq = -np.linalg.inv(truth) @ (p - aim)
    assert np.allclose(p + truth @ dq, aim)
    try:
        robust_j(np.array([[0, 0], [1, 0]]), np.zeros((2, 20, 2)))
    except ValueError:
        pass
    else:
        raise AssertionError("Rank-deficient training was accepted")

    # Report/acceptance checks use a rectangular point grid and an exact NumPy hull stub.
    # OpenCV tracking is deliberately not mocked or claimed tested by this math-only check.
    class HullStub:
        @staticmethod
        def convexHull(points):
            lo, hi = points.min(axis=0), points.max(axis=0)
            return np.array([[lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]], np.float32).reshape(-1, 1, 2)

        @staticmethod
        def contourArea(hull):
            return float(np.prod(np.ptp(hull.reshape(-1, 2), axis=0)))

        @staticmethod
        def pointPolygonTest(hull, point, unused):
            vertices = hull.reshape(-1, 2)
            return 1 if np.all(point >= vertices.min(axis=0)) and np.all(point <= vertices.max(axis=0)) else -1

    base = np.array([(x, y) for y in np.linspace(120, 510, 5) for x in np.linspace(380, 680, 8)])
    origin = np.array([99., 165.])
    frames, positions = [], []
    poses = [("baseline", "training", [0, 0])]
    for delta in [[2, 0], [-2, 0], [0, 2], [0, -2]]:
        poses += [("train", "training", delta), ("return", "training", [0, 0])]
    for delta in [[1, 1], [-1, 1], [1, -1], [-1, -1]]:
        poses += [("validation", "validation", delta), ("return", "validation", [0, 0])]
    for pose_id, (role, phase, delta) in enumerate(poses):
        for _ in range(3):
            frames.append({"role": role, "phase": phase, "pose_id": pose_id, "endpoint": True,
                           "xy": (origin + delta).tolist()})
            positions.append(base + np.asarray(delta) @ truth.T + rng.normal(0, .01, base.shape))
    manifest, positions = {"origin_xy": origin.tolist(), "frames": frames}, np.asarray(positions)
    args = (np.arange(len(base)), (640., 360.), (350, 100, 705, 535), HullStub(),
            {"validation_mm": .2, "closure_mm": .1})
    clean_report = evaluate(manifest, positions, *args)
    assert clean_report["accepted"], clean_report["rejection_reasons"]
    bad_positions = positions.copy()
    for i, frame in enumerate(frames):
        if frame["phase"] == "validation":
            bad_positions[i] += [8, 0]
    bad_report = evaluate(manifest, bad_positions, *args)
    assert not bad_report["accepted"]
    assert np.array_equal(clean_report["J_px_per_mm"], bad_report["J_px_per_mm"]), "Validation leaked into fit"
    assert bad_report["validation_error_mm"]["max"] > .2
    assert bad_report["return_closure_error_mm"]["max"] > .1
    print("PASS: robust J, correction sign, rank rejection, complete report acceptance, validation isolation/rejection, closure rejection; no cv2 or hardware")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?")
    parser.add_argument("--out")
    parser.add_argument("--roi", default="350,100,705,535", help="x1,y1,x2,y2")
    parser.add_argument("--aim", default="640,360", help="u,v; an image reticle, not a principal point")
    parser.add_argument("--max-jump-px", type=float, default=24.)
    parser.add_argument("--min-features", type=int, default=15)
    parser.add_argument("--max-validation-mm", type=float, default=.2)
    parser.add_argument("--max-closure-mm", type=float, default=.1)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not args.manifest:
        parser.error("manifest is required unless --selftest is used")
    roi = tuple(int(v) for v in args.roi.split(","))
    aim = tuple(float(v) for v in args.aim.split(","))
    if len(roi) != 4 or len(aim) != 2 or not all(math.isfinite(v) for v in aim):
        parser.error("invalid ROI or aim")
    numeric = (args.max_jump_px, args.max_validation_mm, args.max_closure_mm)
    if args.min_features < 15 or any(not math.isfinite(v) or v <= 0 for v in numeric):
        parser.error("positive thresholds and at least 15 persistent features are required")
    out = args.out or str(Path(args.manifest).resolve().parent / "head_xy_analysis")
    report = analyze(args.manifest, out, roi, aim, args.max_jump_px, args.min_features,
                     args.max_validation_mm, args.max_closure_mm)
    print(json.dumps({key: report[key] for key in ("accepted", "rejection_reasons", "validation_error_mm",
                    "return_closure_error_mm", "condition_number") if key in report}, ensure_ascii=False, indent=2))
    print("Review artifacts: " + str(Path(out).resolve()))
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
