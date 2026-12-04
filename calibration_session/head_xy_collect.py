"""Small head-camera/XY acquisition. Default: print plan only. Never auto-home."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ORIGIN = (99.0, 165.0)
RESOLUTION = (1280, 720)
MAX_RADIUS, MAX_STEP, ARRIVAL, SETTLE = 2.0, 0.5, 0.05, 0.15
APPROACH_RADIUS = 2.6


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def finite_pair(value):
    require(isinstance(value, (list, tuple)) and len(value) == 2, "invalid XY")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in value), "non-finite XY")
    return tuple(map(float, value))


def safe_target(target, origin=ORIGIN, radius=MAX_RADIUS):
    target = finite_pair(target)
    require(math.dist(target, origin) <= radius + 1e-8, f"target exceeds {radius:g} mm capture envelope")
    require(all(1 <= v <= 299 for v in target), "target outside machine limits")
    return target


def plan(origin=ORIGIN):
    result = [{"xy": list(origin), "role": "baseline", "phase": "training", "pose_id": "main00"}]
    for phase, offsets in (("training", [(2, 0), (-2, 0), (0, 2), (0, -2)]),
                           ("validation", [(1, 1), (-1, 1), (-1, -1), (1, -1)])):
        for dx, dy in offsets:
            for target, role in (((origin[0] + dx, origin[1] + dy), "train" if phase == "training" else "validation"),
                                 (origin, "return")):
                result.append({"xy": list(safe_target(target, origin)), "role": role, "phase": phase,
                               "pose_id": f"main{len(result):02d}"})
    return result


def microsteps(start, end):
    count = max(1, math.ceil(math.dist(start, end) / MAX_STEP))
    return [tuple(start[j] + (end[j] - start[j]) * i / count for j in (0, 1)) for i in range(1, count + 1)]


def route_to(start, target, origin=ORIGIN, positive_approach=False):
    """Every endpoint uses the same final positive-X/positive-Y approach when requested."""
    radius = APPROACH_RADIUS if positive_approach else MAX_RADIUS
    legs = [([target[0] - 0.5, target[1] - 0.5], "preapproach"), (target, "approach")] if positive_approach else [(target, "direct")]
    result, previous = [], start
    for leg_index, (end, stage) in enumerate(legs):
        end = safe_target(end, origin, radius)
        steps = microsteps(previous, end)
        for index, xy in enumerate(steps):
            safe_target(xy, origin, radius)
            result.append({"xy": list(xy), "stage": stage,
                           "endpoint": leg_index == len(legs) - 1 and index == len(steps) - 1})
        previous = end
    return result


def dry_route(origin=ORIGIN, positive_approach=False):
    result, previous = [], origin
    points = plan(origin)
    for point in (points if positive_approach else points[1:]):
        for step in route_to(previous, point["xy"], origin, positive_approach):
            result.append({**step, "pose_id": point["pose_id"], "phase": point["phase"],
                           "role": point["role"], "capture": point["role"] != "baseline"})
            previous = step["xy"]
    return result


def checked_status(status, moving=False):
    require(status.get("connected") is True and status.get("homed") is True, "controller disconnected or not homed")
    require(not status.get("homing") and not status.get("initializing"), "controller is homing or initializing")
    require(status.get("report_inches") is False and status.get("command_synced") is True, "controller units/protocol not confirmed")
    require(status.get("state") in (("Idle", "Run") if moving else ("Idle",)), "unexpected controller state")
    if not moving:
        require(status.get("target") is None, "another movement is pending")
    return finite_pair([status.get("x"), status.get("y")])


class Collector:
    def __init__(self, origin=ORIGIN, positive_approach=False):
        self.origin = finite_pair(origin)
        self.positive_approach = bool(positive_approach)
        self.radius = APPROACH_RADIUS if self.positive_approach else MAX_RADIUS
        self.vision, self.motion = "http://127.0.0.1:5000", "http://127.0.0.1:8765"
        self.token = None
        html = self.request(self.motion, "/", raw=True).decode("utf-8")
        token = re.search(r'\bconst\s+TOKEN\s*=\s*"([^"\r\n]+)"', html)
        require(token is not None, "cannot read motion authentication token")
        self.token = token.group(1)  # Used only in memory; never printed or written.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.directory = Path.home() / "flying_probe_vision" / ("head_xy_session_" + stamp)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.manifest = {"version": 1, "resolution": list(RESOLUTION), "origin_xy": list(self.origin),
                         "created_at": now(), "status": "collecting", "plan": plan(self.origin), "frames": [], "commands": [],
                         "positive_approach": self.positive_approach, "max_radius_mm": self.radius}
        if self.positive_approach:
            self.manifest["approach"] = {"pre_offset_xy": [-0.5, -0.5], "final_direction": [1, 1],
                "final_segment": "simultaneous positive X/Y diagonal, divided into steps <=0.5 mm",
                "settle_seconds": SETTLE, "baseline_preconditioned": True}
        self.last_hash = None
        self.movement_attempted = False
        self.save()

    def request(self, base, path, body=None, raw=False, timeout=3):
        headers = {"Content-Type": "application/json"}
        if base == self.motion and self.token:
            headers["X-Token"] = self.token
        data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        with urlopen(Request(base + path, data=data, headers=headers), timeout=timeout) as response:
            content = response.read()
        return content if raw else json.loads(content)

    def status(self, moving=False, timeout=2):
        status = self.request(self.motion, "/api/status", timeout=timeout)
        return status, checked_status(status, moving)

    def save(self):
        temporary = self.directory / "manifest.json.tmp"
        temporary.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.directory / "manifest.json")

    def capture(self, target, point, endpoint, step_index):
        _, before = self.status()
        require(math.dist(before, target) < ARRIVAL, "position changed before capture")
        camera = self.request(self.vision, "/api/state")["camera"]
        require(camera.get("running") is True and not camera.get("error"), "head camera unavailable")
        require((camera.get("width"), camera.get("height")) == RESOLUTION, "head camera resolution changed")
        shot = self.request(self.vision, "/api/snapshot", {})
        require(shot.get("ok") is True and str(shot.get("url", "")).startswith("/snapshots/"), "snapshot failed")
        content = self.request(self.vision, shot["url"], raw=True)
        require(content[:8] == b"\x89PNG\r\n\x1a\n" and len(content) >= 24, "invalid PNG")
        require(struct.unpack(">II", content[16:24]) == RESOLUTION, "captured image size changed")
        digest = hashlib.sha256(content).hexdigest()
        require(digest != self.last_hash, "identical consecutive camera frames; possible stale capture")
        _, actual = self.status()
        require(math.dist(actual, target) < ARRIVAL and math.dist(actual, before) < 0.02, "machine moved during capture")
        index = len(self.manifest["frames"])
        filename = f"frame_{index:04d}.png"
        (self.directory / filename).write_bytes(content)
        self.last_hash = digest
        self.manifest["frames"].append({**point, "path": filename, "xy": list(actual), "requested_xy": list(target),
            "relative_xy": [actual[j] - self.origin[j] for j in (0, 1)], "sample_index": index,
            "step_index": step_index, "label": "training" if point["role"] == "train" else point["role"],
            "endpoint": endpoint, "t": now(), "sha256": digest, "snapshot": shot["filename"]})
        self.save()

    def move(self, start, target, point, step_index):
        target = safe_target(target, self.origin, getattr(self, "radius", MAX_RADIUS))
        require(math.dist(start, target) <= MAX_STEP + 1e-8, "motion segment exceeds 0.5 mm")
        _, actual = self.status()
        require(math.dist(actual, start) < ARRIVAL, "machine moved away from previous point")
        self.manifest["commands"].append({"target_xy": list(target), "f": 300, "t": now(),
                                         "step_index": step_index, "pose_id": point["pose_id"], "stage": point.get("stage", "direct")})
        self.save()
        self.movement_attempted = True
        end = time.monotonic() + 8
        result = self.request(self.motion, "/api/move", {"x": target[0], "y": target[1], "f": 300}, timeout=2)
        require(result.get("ok") is True, result.get("error", "movement rejected"))
        stable = None
        while time.monotonic() < end:
            status, actual = self.status(moving=True, timeout=min(2, max(0.01, end - time.monotonic())))
            require(time.monotonic() < end, "movement status exceeded the 8 second deadline")
            require(math.dist(actual, self.origin) <= self.radius + 0.05, "machine left capture envelope")
            delta = [target[j] - start[j] for j in (0, 1)]
            length2 = sum(v * v for v in delta)
            fraction = max(0, min(1, sum((actual[j] - start[j]) * delta[j] for j in (0, 1)) / length2)) if length2 else 0
            closest = [start[j] + fraction * delta[j] for j in (0, 1)]
            require(math.dist(actual, closest) < 0.08, "machine deviated from requested segment")
            if status["state"] == "Idle" and status.get("target") is None and math.dist(actual, target) < ARRIVAL:
                stable = stable or time.monotonic()
                if time.monotonic() - stable >= SETTLE:
                    return
            else:
                stable = None
            time.sleep(0.05)
        raise RuntimeError("movement did not settle within 8 seconds")

    def run(self, capture_only=False):
        try:
            _, actual = self.status()
            require(math.dist(actual, self.origin) < ARRIVAL, "initial XY differs from planned origin; no automatic repositioning")
            points = plan(self.origin)
            previous, step_index = self.origin, 0
            if self.positive_approach:
                require(not capture_only, "positive approach is a motion mode and cannot be capture-only")
                for step in route_to(previous, self.origin, self.origin, True):
                    step_index += 1
                    self.move(previous, step["xy"], {**points[0], "stage": step["stage"]}, step_index)
                    previous = tuple(step["xy"])
            for _ in range(3):
                time.sleep(SETTLE)
                self.capture(self.origin, points[0], True, step_index)
            print(f"baseline: XY={actual}, frames=3", flush=True)
            for point in ([] if capture_only else points[1:]):
                steps = route_to(previous, point["xy"], self.origin, self.positive_approach)
                for step in steps:
                    target = step["xy"]
                    step_index += 1
                    frame_point = {**point, "stage": step["stage"]}
                    self.move(previous, target, frame_point, step_index)
                    self.capture(target, frame_point, step["endpoint"], step_index)
                    previous = target
                for _ in range(2):
                    time.sleep(SETTLE)
                    self.capture(previous, {**point, "stage": steps[-1]["stage"]}, True, step_index)
                print(f"{point['pose_id']} {point['phase']}/{point['role']}: XY={self.manifest['frames'][-1]['xy']}", flush=True)
            self.manifest["status"] = "complete"
        except BaseException as error:
            self.manifest.update(status="aborted", error=str(error) or type(error).__name__)
            if not capture_only and self.movement_attempted:
                try:
                    self.manifest["stop_result"] = self.request(self.motion, "/api/stop", {}, timeout=8)
                except Exception as stop_error:
                    self.manifest["stop_error"] = str(stop_error)
            raise
        finally:
            self.manifest["finished_at"] = now()
            self.save()
            print(f"{self.manifest['status']}: {self.directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-origin", nargs=2, type=float, default=ORIGIN, metavar=("X", "Y"),
                        help="required starting MPos; default 99 165; never moves to this point automatically")
    parser.add_argument("--positive-approach", action="store_true",
                        help="approach every main endpoint from (-0.5,-0.5) mm, inside a 2.6 mm envelope")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true", help="execute the printed small-range motion plan")
    group.add_argument("--capture-only", action="store_true", help="capture three baseline frames without any motion/stop request")
    args = parser.parse_args()
    if args.positive_approach and args.capture_only:
        parser.error("--positive-approach cannot be combined with --capture-only")
    origin = finite_pair(args.expected_origin)
    points = plan(origin)
    if not args.execute and not args.capture_only:
        print(json.dumps({"mode": "plan-only; no network or hardware access", "origin_xy": origin,
                          "max_step_mm": MAX_STEP, "feed_mm_min": 300, "points": points,
                          "positive_approach": args.positive_approach,
                          "max_radius_mm": APPROACH_RADIUS if args.positive_approach else MAX_RADIUS,
                          "moves": dry_route(origin, args.positive_approach)}, indent=2))
        return
    Collector(origin, args.positive_approach).run(capture_only=args.capture_only)


if __name__ == "__main__":
    main()
