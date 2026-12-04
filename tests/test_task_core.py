from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task_core import Goal, ObjectSnapshot, SortEvaluator, sample_positions


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.goals = {"left": Goal((-0.1, 0, 0.82), (0.06, 0.06, 0.03)),
                      "right": Goal((0.1, 0, 0.82), (0.06, 0.06, 0.03))}
        self.evaluator = SortEvaluator(self.goals, table_top_z=0.8, stable_s=0.3)
        self.placed = {name: ObjectSnapshot(g.center, (0.02, 0.02, 0.02),
                                           (0, 0, 0), (0, 0, 0), 0.15, True)
                       for name, g in self.goals.items()}

    def lift(self):
        lifted = {n: replace(o, position=(o.position[0], 0, 0.95), gripper_open=False, gripper_pinched=True, tcp_distance=.03)
                  for n, o in self.placed.items()}
        self.evaluator.update(lifted, 0.1)

    def test_cannot_win_by_starting_in_goal_without_lift(self):
        for _ in range(5):
            result = self.evaluator.update(self.placed, 0.1)
        self.assertFalse(result.success)

    def test_airborne_cube_requires_assigned_pinching_gripper_at_cube(self):
        for distance, pinched in ((.03, False), (.15, True)):
            objects = {n: replace(o, position=(o.position[0], 0, .95), tcp_distance=distance,
                                  gripper_open=False, gripper_pinched=pinched) for n, o in self.placed.items()}
            self.evaluator.update(objects, .05)
            self.assertFalse(any(self.evaluator.lifted.values()))

    def test_success_requires_release_and_stability(self):
        self.lift()
        held = {n: replace(o, gripper_open=False) for n, o in self.placed.items()}
        self.assertFalse(self.evaluator.update(held, 0.5).success)
        self.assertFalse(self.evaluator.update(self.placed, 0.1).success)
        self.assertFalse(self.evaluator.update(self.placed, 0.1).success)
        self.assertTrue(self.evaluator.update(self.placed, 0.1).success)

    def test_success_guard_is_required_through_the_stability_window(self):
        self.lift()
        for _ in range(5):
            result = self.evaluator.update(self.placed, 0.1, success_allowed=False)
            self.assertFalse(result.success)
        self.assertEqual(self.evaluator.stable_elapsed_s, 0.0)
        self.assertFalse(self.evaluator.update(self.placed, 0.1, success_allowed=True).success)
        self.assertFalse(self.evaluator.update(self.placed, 0.1, success_allowed=True).success)
        self.assertTrue(self.evaluator.update(self.placed, 0.1, success_allowed=True).success)

    def test_partial_overlap_does_not_count(self):
        self.lift()
        outside = dict(self.placed)
        outside["left"] = replace(outside["left"], position=(-0.05, 0, 0.82))
        self.assertFalse(self.evaluator.update(outside, 0.5).success)

    def test_motion_breaks_stability_window(self):
        self.lift()
        self.evaluator.update(self.placed, 0.2)
        moving = {n: replace(o, linear_velocity=(0.1, 0, 0)) for n, o in self.placed.items()}
        self.evaluator.update(moving, 0.1)
        self.assertFalse(self.evaluator.update(self.placed, 0.2).success)

    def test_drop_latches_until_reset(self):
        fallen = dict(self.placed)
        fallen["left"] = replace(fallen["left"], position=(0, 0, 0.5))
        result = self.evaluator.update(fallen, 0.1)
        self.assertEqual(result.reason, "object_dropped")
        self.assertTrue(result.terminated)
        self.assertEqual(self.evaluator.update(self.placed, 1), result)
        self.evaluator.reset()
        self.assertEqual(self.evaluator.update(self.placed, 0.1).reason, "running")

    def test_timeout_and_invalid_data(self):
        self.assertTrue(self.evaluator.update(self.placed, 30).truncated)
        self.evaluator.reset()
        with self.assertRaises(ValueError):
            self.evaluator.update(self.placed, float("nan"))
        with self.assertRaises(ValueError):
            self.evaluator.update({"left": self.placed["left"]}, 0.1)
        with self.assertRaises(ValueError):
            replace(self.placed["left"], position=(float("nan"), 0, 0))

    def test_sampling_is_reproducible_and_detects_impossible_layout(self):
        regions = {"left": ((-0.3, -0.2, 0.82), (-0.2, -0.1, 0.82)),
                   "right": ((0.2, -0.2, 0.82), (0.3, -0.1, 0.82))}
        self.assertEqual(sample_positions(42, regions), sample_positions(42, regions))
        self.assertNotEqual(sample_positions(42, regions), sample_positions(43, regions))
        with self.assertRaises(ValueError):
            sample_positions(0, {"a": ((0, 0, 0), (0, 0, 0)),
                                 "b": ((0, 0, 0), (0, 0, 0))})


if __name__ == "__main__":
    unittest.main()
