"""Critical intermediate events cannot be replaced with a plausible final pose."""
import unittest

import numpy as np

from cooperative_tasks import HANDLES, Progress, SPECS, sample_layout


def sample(task, height, held=(False, False)):
    body = np.r_[SPECS[task][3], height]
    h, z = HANDLES[task]
    return dict(body=body, rotation=np.eye(3), velocity=np.zeros(3), angular=np.zeros(3),
                tcp=[body + [sign*h, 0, z + (.019 if grasp else .14)]
                     for sign, grasp in zip((-1, 1), held)],
                fingers=np.array([[.0125 if grasp else .03]*2 for grasp in held]))


class CooperativeProgressTests(unittest.TestCase):
    def test_tabletop_regrasp_cannot_pass_as_air_handoff(self):
        progress = Progress("air_handoff")
        progress.update(**sample(progress.task, .9, (True, False)))
        progress.update(**sample(progress.task, .808))
        progress.update(**sample(progress.task, .9, (True, True)))
        progress.update(**sample(progress.task, .9, (False, True)))
        for _ in range(10):
            result = progress.update(**sample(progress.task, .808))
        self.assertFalse(result.success)
        self.assertNotIn("right_received", progress.events)

    def test_tray_requires_two_grippers_and_stable_release(self):
        progress = Progress("tray_carry")
        for _ in range(10):
            result = progress.update(**sample(progress.task, .806))
        self.assertFalse(result.success)
        progress.update(**sample(progress.task, .9, (False, True)))
        self.assertNotIn("both_lift", progress.events)
        progress.update(**sample(progress.task, .9, (True, True)))
        for _ in range(9):
            self.assertFalse(progress.update(**sample(progress.task, .806)).success)
        self.assertTrue(progress.update(**sample(progress.task, .806)).success)

    def test_cube_placed_in_grounded_basket_does_not_count(self):
        progress = Progress("hold_fill")
        for _ in range(20):
            frame = sample(progress.task, .806)
            result = progress.update(**frame, cube=frame["body"] + [0, 0, .021],
                                     cube_rotation=np.eye(3), cube_velocity=np.zeros(3), cube_angular=np.zeros(3))
        self.assertFalse(result.success)
        self.assertNotIn("filled_aloft", progress.events)

    def test_heldout_band_and_nominal_band_are_disjoint(self):
        for task in SPECS:
            center = np.array(SPECS[task][2][:2])
            for seed in range(10):
                close = sample_layout(task, seed)["body"][:2]
                outer = sample_layout(task, seed, True)["body"][:2]
                self.assertTrue((np.abs(close-center) <= .008).all())
                self.assertTrue((np.abs(outer-center) >= .014).all())
