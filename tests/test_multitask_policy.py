from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_multitask import LanguageConditionedPolicy, build_vocabulary, encode_instruction


class MultitaskPolicyTests(unittest.TestCase):
    def test_task_text_and_rgb_state_produce_finite_14d_action(self):
        instructions = [
            "Place the red block in the left cell",
            "Hand the red block from the left arm to the right arm",
        ]
        vocabulary = build_vocabulary([
            type("EpisodeStub", (), {"instruction": text}) for text in instructions
        ])
        tokens = np.stack([encode_instruction(text, vocabulary) for text in instructions])
        model = LanguageConditionedPolicy(len(vocabulary) + 2)
        action = model(torch.rand(2, 3, 128, 128), torch.zeros(2, 14), torch.from_numpy(tokens))
        self.assertEqual(tuple(action.shape), (2, 14))
        self.assertTrue(torch.isfinite(action).all())
        self.assertFalse(torch.equal(torch.from_numpy(tokens[0]), torch.from_numpy(tokens[1])))


if __name__ == "__main__":
    unittest.main()
