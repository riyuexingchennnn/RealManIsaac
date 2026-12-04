"""Training sampler that gives more weight to expert grasp and release phases."""

from functools import partial
import logging
from math import ceil

import numpy as np
import torch
from lerobot.datasets import EpisodeAwareSampler
from lerobot.scripts import lerobot_train


class GripperTransitionSampler(EpisodeAwareSampler):
    """Mix uniform frames with task-balanced frames around gripper changes."""

    def __init__(self, *args, frame_tasks, frame_episodes, gripper_openings, **kwargs):
        super().__init__(*args, **kwargs)
        eligible = np.asarray(self.indices, dtype=np.int64)
        self.frames = torch.from_numpy(eligible)
        boundaries = np.flatnonzero(frame_episodes[1:] != frame_episodes[:-1]) + 1
        edges = np.r_[0, boundaries, len(frame_episodes)]
        near_change = np.zeros(len(frame_episodes), dtype=bool)
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            opened = gripper_openings[start:stop] >= 0.5
            changed = np.flatnonzero(np.any(opened[1:] != opened[:-1], axis=1)) + start + 1
            for frame in changed:
                near_change[max(start, frame - 28):min(stop, frame + 13)] = True

        eligible_tasks = frame_tasks[eligible]
        self.phase_frames = []
        for task in np.unique(eligible_tasks):
            task_frames = eligible[eligible_tasks == task]
            phase_frames = task_frames[near_change[task_frames]]
            if not len(phase_frames):
                raise ValueError(f"Task {task} has no eligible gripper transition frames")
            self.phase_frames.append(torch.from_numpy(phase_frames))
            logging.info("Task %s gripper phase frames: %s/%s", task, len(phase_frames), len(task_frames))

    def _iter_epoch(self, epoch, start):
        if not self.shuffle:
            return super()._iter_epoch(epoch, start)
        generator = self._epoch_generator(epoch)
        phase_count = len(self.frames) // 2
        uniform_order = torch.randperm(len(self.frames), generator=generator)
        uniform = self.frames[uniform_order[:len(self.frames) - phase_count]]
        per_task = ceil(phase_count / len(self.phase_frames))
        phase = torch.stack([
            frames[torch.randint(len(frames), (per_task,), generator=generator)]
            for frames in self.phase_frames
        ], dim=1).flatten()[:phase_count]
        mixed = torch.cat((uniform, phase))
        order = torch.randperm(len(mixed), generator=generator)
        return iter(mixed[order[start:]].tolist())


def enable_gripper_transition_sampling():
    """Read action labels from the training split only."""
    make_datasets = lerobot_train.make_train_eval_datasets

    def make_datasets_with_gripper_labels(cfg):
        dataset, eval_dataset = make_datasets(cfg)
        if cfg.dataset.streaming or not hasattr(dataset, "hf_dataset"):
            raise ValueError("Gripper transition sampling requires a local map-style LeRobot dataset")
        data = dataset.hf_dataset.data
        actions = np.asarray(data.column("action").to_pylist(), dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 14:
            raise ValueError("Gripper transition sampling requires the RM65 dual-arm 14D action format")
        lerobot_train.EpisodeAwareSampler = partial(
            GripperTransitionSampler,
            frame_tasks=data.column("task_index").to_numpy(),
            frame_episodes=data.column("episode_index").to_numpy(),
            gripper_openings=actions[:, [6, 13]],
        )
        return dataset, eval_dataset

    lerobot_train.make_train_eval_datasets = make_datasets_with_gripper_labels
