"""Reuse LeRobot's common image/state/action normalization and device pipeline."""
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors


def make_tiny_bc_pre_post_processors(config, dataset_stats=None):
    # This upstream processor uses only PreTrainedConfig's common feature,
    # normalization and device fields; it does not perform diffusion sampling.
    return make_diffusion_pre_post_processors(config, dataset_stats=dataset_stats)
