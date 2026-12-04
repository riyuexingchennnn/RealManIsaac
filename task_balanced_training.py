"""Opt-in equal task sampling for the local multi-task training dataset."""

from functools import partial
import logging
from math import ceil

import numpy as np
import torch
from lerobot.datasets import EpisodeAwareSampler
from lerobot.scripts import lerobot_train


class TaskBalancedSampler(EpisodeAwareSampler):
    """Draw one frame per task in each group, reshuffling a task when exhausted."""

    def __init__(self, *args, frame_tasks, **kwargs):
        super().__init__(*args, **kwargs)
        eligible = np.asarray(self.indices, dtype=np.int64)
        tasks = frame_tasks[eligible]
        self.frames_by_task = [torch.from_numpy(eligible[tasks == task]) for task in np.unique(tasks)]
        if len(self.frames_by_task) < 2:
            raise ValueError("Task-balanced sampling requires at least two tasks with eligible frames")
        logging.info("Equal task sampling across eligible frame counts %s",
                     [len(frames) for frames in self.frames_by_task])

    def _iter_epoch(self, epoch, start):
        generator = self._epoch_generator(epoch)
        task_count = len(self.frames_by_task)
        draws_per_task = ceil(len(self) / task_count)
        columns = []
        for frames in self.frames_by_task:
            permutations = [frames[torch.randperm(len(frames), generator=generator)]
                            for _ in range(ceil(draws_per_task / len(frames)))]
            columns.append(torch.cat(permutations)[:draws_per_task])
        draws = torch.stack(columns, dim=1)
        order = torch.rand(draws.shape, generator=generator).argsort(dim=1)
        return iter(draws.gather(1, order).flatten()[start:len(self)].tolist())


def enable_task_balanced_sampling():
    """Read task labels from the training split using LeRobot's existing frame indices."""
    make_datasets = lerobot_train.make_train_eval_datasets

    def make_datasets_with_task_labels(cfg):
        dataset, eval_dataset = make_datasets(cfg)
        if cfg.dataset.streaming or not hasattr(dataset, "hf_dataset"):
            raise ValueError("Task-balanced sampling requires a local map-style LeRobot dataset")
        frame_tasks = dataset.hf_dataset.data.column("task_index").to_numpy()
        lerobot_train.EpisodeAwareSampler = partial(TaskBalancedSampler, frame_tasks=frame_tasks)
        return dataset, eval_dataset

    lerobot_train.make_train_eval_datasets = make_datasets_with_task_labels
