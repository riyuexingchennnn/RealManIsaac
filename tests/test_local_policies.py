"""Learning integration tests: source selection, optimization and checkpoint reload."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_runtime import activate_local_lerobot, register_project_policies


class LocalPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lerobot = activate_local_lerobot()
        register_project_policies()
        import torch
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        (ROOT/"outputs").mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def test_bundled_source_and_factory_registration(self):
        from lerobot.policies.factory import get_policy_class
        self.assertTrue(Path(self.lerobot.__file__).resolve().is_relative_to(ROOT/"third_party/lerobot/src"))
        self.assertEqual(get_policy_class("tiny_bc").__module__, "policies.tiny_bc.modeling_tiny_bc")

    def test_works_without_lerobot_pip_metadata(self):
        code = """
import importlib.metadata as metadata
original = metadata.version
def version(name):
    if name == 'lerobot':
        raise metadata.PackageNotFoundError(name)
    return original(name)
metadata.version = version
from project_runtime import activate_local_lerobot, register_project_policies
package = activate_local_lerobot()
register_project_policies()
from lerobot.policies.factory import get_policy_class
assert package.__version__ == '0.6.0'
assert get_policy_class('tiny_bc').name == 'tiny_bc'
print(package.__file__)
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("third_party", result.stdout)

    def test_custom_policy_learns_and_roundtrips_through_runtime(self):
        import numpy as np
        from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
        from policy_runtime import LeRobotPolicyRunner

        torch = self.torch
        torch.manual_seed(7)
        config = make_policy_config("tiny_bc", device="cpu", push_to_hub=False, hidden_dim=32,
            input_features={"observation.state": PolicyFeature(FeatureType.STATE, (14,)),
                            "observation.images.overhead": PolicyFeature(FeatureType.VISUAL, (3, 128, 128))},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))},
            normalization_mapping={key: NormalizationMode.IDENTITY for key in ("VISUAL", "STATE", "ACTION")})
        policy = get_policy_class("tiny_bc")(config)
        batch = {"observation.state": torch.randn(2, 14),
                 "observation.images.overhead": torch.rand(2, 3, 128, 128),
                 "action": torch.ones(2, 14)*0.25}
        optimizer = torch.optim.Adam(policy.get_optim_params(), lr=0.003)
        initial = float(policy(batch)[0].detach())
        for _ in range(12):
            loss, _ = policy(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(float(policy(batch)[0].detach()), initial)
        policy.eval()
        pre, post = make_pre_post_processors(config)
        with tempfile.TemporaryDirectory(prefix="policy_roundtrip_", dir=ROOT/"outputs") as directory:
            checkpoint = Path(directory).resolve()
            self.assertTrue(checkpoint.is_relative_to((ROOT/"outputs").resolve()))
            policy.save_pretrained(checkpoint)
            pre.save_pretrained(checkpoint)
            post.save_pretrained(checkpoint)
            runner = LeRobotPolicyRunner(checkpoint, "cpu")
            observation = {"observation.state": np.zeros(14, dtype=np.float32),
                           "observation.images.overhead": np.zeros((128, 128, 3), dtype=np.uint8)}
            action = runner.action(observation)
            self.assertEqual(action.shape, (14,))
            self.assertTrue(np.isfinite(action).all())
            expected = policy.select_action({"observation.state": torch.zeros(1, 14),
                                            "observation.images.overhead": torch.zeros(1, 3, 128, 128)})
            np.testing.assert_allclose(action, expected.detach().numpy()[0], atol=1e-6)
            runner.reset()
            np.testing.assert_allclose(runner.action(observation), action, atol=1e-6)

    @unittest.skipUnless(os.name == "nt", "Windows junction compatibility")
    def test_windows_last_checkpoint_keeps_both_targets(self):
        from training_compat import update_last_checkpoint_windows
        with tempfile.TemporaryDirectory(prefix="checkpoint_link_", dir=ROOT/"outputs") as directory:
            parent = Path(directory).resolve()
            self.assertTrue(parent.is_relative_to((ROOT/"outputs").resolve()))
            first, second = parent/"000001", parent/"000002"
            first.mkdir()
            second.mkdir()
            (first/"marker").write_text("first")
            (second/"marker").write_text("second")
            try:
                update_last_checkpoint_windows(first)
                update_last_checkpoint_windows(second)
                self.assertTrue((first/"marker").is_file())
                self.assertTrue((second/"marker").is_file())
                if (parent/"last").is_junction():
                    self.assertEqual((parent/"last/marker").read_text(), "second")
                else:
                    self.assertEqual((parent/"last_checkpoint.txt").read_text().strip(), "000002")
            finally:
                if (parent/"last").is_junction():
                    (parent/"last").rmdir()


if __name__ == "__main__":
    unittest.main()
