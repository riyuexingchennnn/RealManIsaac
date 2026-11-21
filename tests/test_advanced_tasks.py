from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advanced_tasks import TASKS, get_task_spec


class AdvancedTaskTests(unittest.TestCase):
    def test_three_distinct_two_arm_task_definitions_are_complete(self):
        task_names = ("sync_sort", "central_stage", "handoff_sort")
        self.assertTrue(set(task_names).issubset(TASKS))
        for name in task_names:
            task = get_task_spec(name)
            self.assertTrue(task.instruction)
            self.assertTrue(task.initial_distribution)
            self.assertTrue(task.allowed_actions)
            self.assertTrue(task.success_criteria)
            self.assertTrue(task.failure_criteria)
            self.assertGreater(task.timeout_s, 0)
        self.assertEqual(len({TASKS[name].instruction for name in task_names}), 3)

    def test_unknown_task_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown task"):
            get_task_spec("blue_block_only")


if __name__ == "__main__":
    unittest.main()
