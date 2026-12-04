"""Shared project-local policy loading for direct Isaac inference and HTTP serving."""
from pathlib import Path
import numpy as np
from camera_profiles import camera_profile_for_image
from project_runtime import activate_local_lerobot, register_project_policies

activate_local_lerobot()
register_project_policies()


class LeRobotPolicyRunner:
    def __init__(self, checkpoint, device="cuda"):
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        checkpoint = Path(checkpoint).resolve()
        if not (checkpoint/"config.json").is_file():
            raise FileNotFoundError(f"Expected a local pretrained_model directory: {checkpoint}")
        config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        self.image_key, = config.image_features
        channels, height, width = config.image_features[self.image_key].shape
        self.image_shape = (height, width, channels)
        if self.image_key == "observation.images.overhead":
            camera_profile_for_image(self.image_shape)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; pass --policy-device cpu")
        config.device = device
        self.policy = get_policy_class(config.type).from_pretrained(
            checkpoint, config=config, local_files_only=True).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config, pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}})
        self.reset()

    def set_episode_seed(self, seed):
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def reset(self):
        self.policy.reset()
        for processor in (self.pre, self.post):
            if hasattr(processor, "reset"):
                processor.reset()

    def action(self, observation):
        import torch

        state = np.asarray(observation["observation.state"], dtype=np.float32)
        image = np.asarray(observation[self.image_key])
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected finite 14D observation.state")
        if image.shape != self.image_shape or image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB overhead image {self.image_shape}")
        batch = {"observation.state": torch.from_numpy(state.copy()).unsqueeze(0),
                 self.image_key: torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float()/255,
                 "task": [observation.get("task", "Place the red block in the left tray cell and the blue block in the right tray cell.")]}
        with torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(batch)))
        values = action.detach().cpu().numpy().reshape(-1)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("Policy must return a finite 14D action")
        return values.astype(np.float32)
