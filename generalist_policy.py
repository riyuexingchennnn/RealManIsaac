"""Task-conditioned policy plugin for Isaac Sim rollouts."""
import os
from pathlib import Path
import numpy as np
import torch

from train_multitask import LanguageConditionedPolicy, encode_instruction


class GeneralistPolicy:
    def __init__(self, env, checkpoint=None):
        configured = checkpoint or os.environ.get("REALMAN_GENERALIST_CHECKPOINT")
        if not configured:
            raise ValueError("Set REALMAN_GENERALIST_CHECKPOINT to a trained model.pt")
        self.device = torch.device(os.environ.get("REALMAN_POLICY_DEVICE", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; set REALMAN_POLICY_DEVICE=cpu")
        payload = torch.load(Path(configured), map_location="cpu", weights_only=False)
        self.metadata = payload["metadata"]
        self.vocabulary = self.metadata["vocabulary"]
        self.model = LanguageConditionedPolicy(len(self.vocabulary) + 2).to(self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.use_task_text = os.environ.get("REALMAN_DISABLE_TASK_TEXT", "0") != "1"

    def reset(self):
        pass

    def action(self, observation):
        image = np.asarray(observation["observation.images.overhead"])
        state = np.asarray(observation["observation.state"], dtype=np.float32)
        if image.shape != (128, 128, 3) or image.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB image with shape 128x128x3")
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected finite 14D joint and gripper state")
        instruction = observation.get("task", "") if self.use_task_text else ""
        tokens = encode_instruction(instruction, self.vocabulary)
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(device=self.device, dtype=torch.float32).div_(255)
        state_tensor = torch.from_numpy(state.copy()).unsqueeze(0).to(self.device)
        token_tensor = torch.from_numpy(tokens).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            action = self.model(image_tensor, state_tensor, token_tensor).squeeze(0).cpu().numpy()
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Generalist policy returned an invalid 14D action")
        return action.astype(np.float32)


def create(env):
    return GeneralistPolicy(env)
