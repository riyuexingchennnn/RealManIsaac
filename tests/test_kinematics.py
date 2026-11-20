from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinematics import URDFKinematics, downward_pose


class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = URDFKinematics(Path(__file__).resolve().parents[1]/"assets/generated/rm65_teaching_gripper.urdf")

    def test_both_arms_can_reach_pick_and_place_keyframes(self):
        for sign in (-1, 1):
            base = np.array([sign*0.36, -0.1, 0.8])
            initial = None
            for point in ((sign*0.2, 0.02, 1.02), (sign*0.165, 0.0275, 0.845),
                          (sign*0.165, 0.0275, 1.02), (sign*0.1, 0.2, 1.02),
                          (sign*0.1, 0.2, 0.855)):
                target = downward_pose(np.array(point)-base)
                q = self.kin.inverse(target, initial)
                actual = self.kin.forward(q)
                self.assertLess(np.linalg.norm(actual[:3, 3]-target[:3, 3]), 0.003)
                self.assertTrue(np.all(q >= self.kin.lower) and np.all(q <= self.kin.upper))
                initial = q

    def test_unreachable_target_fails_explicitly(self):
        with self.assertRaises(RuntimeError):
            self.kin.inverse(downward_pose([3.0, 0, 0]))


if __name__ == "__main__":
    unittest.main()
