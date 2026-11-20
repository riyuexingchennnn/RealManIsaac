from dataclasses import dataclass, field
from lerobot.configs import FeatureType, NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamConfig


@PreTrainedConfig.register_subclass("tiny_bc")
@dataclass
class TinyBCConfig(PreTrainedConfig):
    image_key: str = "observation.images.overhead"
    hidden_dim: int = 256
    optimizer_lr: float = 1e-4
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=lambda: {
        "VISUAL": NormalizationMode.MEAN_STD,
        "STATE": NormalizationMode.MIN_MAX,
        "ACTION": NormalizationMode.MIN_MAX,
    })

    def __post_init__(self):
        super().__post_init__()
        if self.n_obs_steps != 1 or self.hidden_dim < 1:
            raise ValueError("TinyBC uses one observation and a positive hidden_dim")

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return None

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return AdamConfig(lr=self.optimizer_lr)

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        if self.image_key not in self.image_features:
            raise ValueError(f"Missing visual input: {self.image_key}")
        image = self.image_features[self.image_key]
        if len(image.shape) != 3 or image.shape[0] != 3 or min(image.shape[1:]) < 8:
            raise ValueError("TinyBC expects CHW RGB images at least 8x8")
        if self.robot_state_feature is None or len(self.robot_state_feature.shape) != 1:
            raise ValueError("TinyBC requires vector observation.state")
        if self.action_feature is None or len(self.action_feature.shape) != 1:
            raise ValueError("TinyBC requires vector action")
        if self.action_feature.type != FeatureType.ACTION:
            raise ValueError("Output must be an ACTION feature")
