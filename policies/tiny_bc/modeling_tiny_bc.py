"""Minimal RGB + proprioception policy; replace this network/loss to experiment."""
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.policies.pretrained import PreTrainedPolicy
from .configuration_tiny_bc import TinyBCConfig


class TinyBCPolicy(PreTrainedPolicy):
    config_class = TinyBCConfig
    name = "tiny_bc"

    def __init__(self, config: TinyBCConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64*4*4 + config.robot_state_feature.shape[0], config.hidden_dim),
            nn.ReLU(), nn.Linear(config.hidden_dim, config.action_feature.shape[0]),
        )

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        # No recurrent state in this single-frame baseline.
        pass

    def _predict(self, batch):
        image = batch[self.config.image_key]
        state = batch["observation.state"]
        if image.ndim == 5:
            image = image[:, -1]
        if state.ndim == 3:
            state = state[:, -1]
        return self.head(torch.cat((self.encoder(image), state), dim=-1))

    def forward(self, batch):
        prediction = self._predict(batch)
        target = batch["action"]
        if target.ndim == 3:
            target = target[:, 0]
        loss = F.mse_loss(prediction, target)
        return loss, {"mse": float(loss.detach())}

    @torch.no_grad()
    def select_action(self, batch, **kwargs):
        return self._predict(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        return self._predict(batch).unsqueeze(1)
