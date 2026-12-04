"""Offline scope/status guards; never sends requests to the device."""
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import unittest
from unittest.mock import patch

source = Path(__file__).with_name("head_xy_collect.py")
spec = importlib.util.spec_from_file_location("head_xy_collect", source)
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


class CollectTests(unittest.TestCase):
    def test_default_is_plan_only_without_network(self):
        with patch("sys.argv", [str(source)]), patch.object(collect, "urlopen", side_effect=AssertionError("network forbidden")) as request:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                collect.main()
            request.assert_not_called()
            self.assertIn("plan-only", output.getvalue())

    def test_plan_stays_in_scope_and_returns_after_every_target(self):
        points = collect.plan()
        self.assertEqual(len(points), 17)
        self.assertEqual(points[0]["xy"], [99, 165])
        previous = collect.ORIGIN
        for index, point in enumerate(points[1:], 1):
            if index % 2 == 0:
                self.assertEqual(point["xy"], list(collect.ORIGIN))
            for target in collect.microsteps(previous, point["xy"]):
                self.assertLessEqual(math.dist(previous, target), 0.5 + 1e-8)
                self.assertLessEqual(math.dist(collect.ORIGIN, target), 2 + 1e-8)
                previous = target
        self.assertEqual(tuple(points[-1]["xy"]), collect.ORIGIN)
        self.assertTrue(all(point["phase"] == "validation" for point in points[9:]))

    def test_bad_targets_and_units_are_rejected(self):
        for target in ([102, 165], [101, 167], [float("nan"), 165], [True, 165]):
            with self.assertRaises(RuntimeError):
                collect.safe_target(target)
        good = dict(connected=True, homed=True, command_synced=True, report_inches=False,
                    state="Idle", target=None, x=99, y=165)
        self.assertEqual(collect.checked_status(good), (99, 165))
        for change in (dict(connected=False), dict(homed=False), dict(command_synced=False),
                       dict(report_inches=None), dict(state="Run"), dict(target=[100, 165, 300])):
            with self.assertRaises(RuntimeError):
                collect.checked_status({**good, **change})

    def test_unsafe_move_never_reaches_motion_api(self):
        instance = collect.Collector.__new__(collect.Collector)
        instance.origin = collect.ORIGIN
        instance.request = lambda *args, **kwargs: self.fail("unsafe motion reached network")
        for start, target in ((collect.ORIGIN, (102, 165)), (collect.ORIGIN, (100, 165))):
            with self.assertRaises(RuntimeError):
                instance.move(start, target, {}, 1)

    def test_positive_approach_plan_stays_in_scope_and_finishes_positive(self):
        route = collect.dry_route(positive_approach=True)
        previous = collect.ORIGIN
        endpoints = []
        for step in route:
            self.assertLessEqual(math.dist(previous, step["xy"]), 0.5 + 1e-8)
            self.assertLessEqual(math.dist(collect.ORIGIN, step["xy"]), 2.6 + 1e-8)
            if step["stage"] == "preapproach":
                self.assertFalse(step["endpoint"])
            else:
                self.assertGreater(step["xy"][0], previous[0])
                self.assertGreater(step["xy"][1], previous[1])
            if step["endpoint"]:
                endpoints.append(step["xy"])
            previous = step["xy"]
        self.assertEqual(endpoints, [point["xy"] for point in collect.plan()])
        self.assertEqual(sum(not step["capture"] for step in route), 4)
        with self.assertRaises(RuntimeError):
            collect.safe_target((collect.ORIGIN[0] - 2.7, collect.ORIGIN[1]), radius=2.6)

    def test_positive_run_groups_exactly_three_endpoint_frames(self):
        instance = collect.Collector.__new__(collect.Collector)
        instance.origin, instance.positive_approach, instance.radius = collect.ORIGIN, True, 2.6
        instance.manifest = {"status": "collecting", "frames": [], "commands": []}
        instance.directory = "mock-output-no-files"
        instance.movement_attempted = False
        actual = [collect.ORIGIN]
        instance.save = lambda: None
        instance.status = lambda: ({}, actual[0])
        instance.request = lambda *args, **kwargs: self.fail("mock run attempted network")
        def move(start, target, point, index):
            self.assertLessEqual(math.dist(start, target), 0.5 + 1e-8)
            self.assertLessEqual(math.dist(collect.ORIGIN, target), 2.6 + 1e-8)
            actual[0] = tuple(target)
            instance.manifest["commands"].append({"xy": target, **point})
        def capture(target, point, endpoint, index):
            instance.manifest["frames"].append({**point, "xy": list(actual[0]), "endpoint": endpoint})
        instance.move, instance.capture = move, capture
        with patch.object(collect.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            instance.run()
        frames = instance.manifest["frames"]
        self.assertEqual(instance.manifest["status"], "complete")
        self.assertEqual(len([frame for frame in frames if frame["endpoint"]]), 51)
        for point in collect.plan():
            group = [frame for frame in frames if frame["pose_id"] == point["pose_id"] and frame["endpoint"]]
            self.assertEqual(len(group), 3)
            self.assertTrue(all(frame["xy"] == point["xy"] for frame in group))
        self.assertTrue(all(not frame["endpoint"] for frame in frames if frame.get("stage") == "preapproach"))

    def test_positive_dry_run_has_no_network(self):
        with patch("sys.argv", [str(source), "--positive-approach"]), patch.object(collect, "urlopen", side_effect=AssertionError("network forbidden")) as request:
            with contextlib.redirect_stdout(io.StringIO()):
                collect.main()
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
