from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expert import SortingExpert


class ExpertRegressionTests(unittest.TestCase):
    def test_closing_keeps_final_pose_target_despite_rate_limited_last_command(self):
        env = SimpleNamespace(dt=0.05, sides=("left", "right"),
                              last_action=np.zeros(14), goal_positions={"left": np.zeros(3)})
        env.snapshot = lambda: {"left": SimpleNamespace(position=np.zeros(3))}
        env._q = lambda side: np.zeros(8)
        env.tcp = lambda side: np.array([0, 0, 0.03])
        env.solve = lambda side, target, initial: np.full(6, 0.02)
        controller = SortingExpert(env)
        controller.phase = 1
        for _ in range(4):
            controller.action()
        self.assertEqual(controller.phase, 2)
        action = controller.action()
        np.testing.assert_allclose(action[:6], 0.02)
        self.assertEqual(action[6], 0.0)


if __name__ == "__main__":
    unittest.main()
