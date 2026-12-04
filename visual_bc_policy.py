"""Fit a task-specific behavior-cloning model from successful sort trajectories."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np


IMAGE_KEY = "observation.images.overhead"
STATE_KEY = "observation.state"
COLOR_REGIONS = ((slice(40, 55), 0), (slice(74, 91), 2))


def cube_center(image, arm):
    """Use a subpixel centroid of the colored pixels in the arm's pickup region."""
    columns, channel = COLOR_REGIONS[arm]
    crop = image[62:78, columns].astype(float)
    other_channels = np.delete(crop, channel, axis=-1)
    color_excess = crop[..., channel] - other_channels.max(axis=-1)
    weights = np.maximum(color_excess - 12.0, 0.0) ** 1.25
    if weights.sum() == 0:
        raise ValueError(f"No cube pixels in pickup region for arm {arm}")
    center = np.indices(weights.shape) * weights
    return center.sum(axis=(1, 2)) / weights.sum()


def first_image(source, field="image"):
    with ZipFile(source) as archive, archive.open(field + ".npy") as image:
        version = np.lib.format.read_magic(image)
        if version != (1, 0):
            raise ValueError(f"Unsupported demonstration image encoding {version}")
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(image)
        expected = (128, 128, 3) if field == "image" else (96, 128, 3)
        if fortran_order or shape[1:] != expected or dtype != np.uint8:
            raise ValueError(f"Invalid demonstration image data in {source}")
        data = image.read(int(np.prod(expected)))
    return np.frombuffer(data, dtype=np.uint8).reshape(expected)


def rig_position(observation, arm, views):
    """Estimate a cube's pixel coordinates in the fixed camera and its own wrist view."""
    fields = [(IMAGE_KEY, (61, 83, 28, 56) if arm == 0 else (61, 83, 72, 104))]
    if views == "rig":
        fields.append(("observation.images." + ("left_wrist", "right_wrist")[arm], (49, 91, 20, 109)))
    return np.concatenate([color_center(observation[key][top:bottom, left:right], (0, 2)[arm])
                           for key, (top, bottom, left, right) in fields])


def color_center(crop, channel):
    pixels = np.asarray(crop, dtype=float)
    excess = pixels[..., channel] - np.delete(pixels, channel, axis=2).max(axis=2)
    weights = np.maximum(excess - 18., 0.) ** 1.25
    if not weights.sum():
        return (np.array(crop.shape[:2]) - 1) * .5
    return (np.indices(weights.shape) * weights).sum(axis=(1, 2)) / weights.sum()


def fit_trajectories(positions, targets, count):
    center = positions[:count].mean(axis=0)
    inputs = np.column_stack((np.ones(len(positions)), positions - center))
    weights = np.linalg.lstsq(inputs[:count], targets[:count], rcond=1.e-7)[0]
    return center, inputs, weights


def split_actions(actions):
    right_motion = np.max(np.abs(actions[:, 7:13] - actions[0, 7:13]), axis=1)
    right_start = int(np.flatnonzero(right_motion > 0.001)[0])
    active_segments = (actions[:right_start, :7], actions[right_start:, 7:])

    phases = []
    for segment in active_segments:
        closed = np.flatnonzero(segment[:, 6] < 0.5)
        close_at, open_at = int(closed[0]), int(closed[-1]) + 1
        phases.append(np.split(segment, (close_at, open_at)))
    return phases


def resample(actions, length):
    source = np.linspace(0, 1, len(actions))
    target = np.linspace(0, 1, length)
    return np.stack([np.interp(target, source, column) for column in actions.T], axis=1)


def train(dataset, destination, views=None):
    if views is None:
        metadata = dataset / "results.json"
        profile = json.loads(metadata.read_text()).get("camera_profile") if metadata.is_file() else None
        views = "rig" if profile == "sort_rig" else "legacy"
    trajectories = [[], []]
    positions = [[], []]
    for source in sorted(dataset.glob("episode_*.npz")):
        observation = {IMAGE_KEY: first_image(source)}
        if views == "rig":
            for key in ("left_wrist", "right_wrist"):
                observation["observation.images." + key] = first_image(source, key)
        with np.load(source, allow_pickle=False) as record:
            phases = split_actions(record["action"])
        for arm in range(2):
            trajectories[arm].append(phases[arm])
            positions[arm].append(cube_center(observation[IMAGE_KEY], arm) if views == "legacy"
                                  else rig_position(observation, arm, views))
    if len(trajectories[0]) < 3:
        raise ValueError("Need at least three successful demonstrations")

    model = {"episodes": np.array(len(trajectories[0]))}
    model["views"] = views
    n = len(trajectories[0])
    ntrain = n if views == "legacy" else n - max(1, n // 10)
    curves = []
    for arm in range(2):
        lengths = np.round(np.median([[len(phase) for phase in row]
                                      for row in trajectories[arm][:ntrain]], axis=0)).astype(int)
        actions = np.stack([np.concatenate([resample(phase, length)
                                            for phase, length in zip(row, lengths)])
                            for row in trajectories[arm]])
        cube_positions = np.stack(positions[arm])
        targets = actions.reshape(n, -1)
        for count in sorted({ntrain} if views == "legacy" else {max(2, ntrain*k//5) for k in range(1, 6)}):
            center, inputs, weights = fit_trajectories(cube_positions, targets, count)
            if views != "legacy":
                mse = np.square(inputs @ weights - targets).mean(axis=1)
                curves.append(dict(arm=arm, training_episodes=count, train_mse=float(mse[:count].mean()),
                                   validation_mse=float(mse[ntrain:].mean())))
        model[f"center_{arm}"] = center
        model[f"weights_{arm}"] = weights.reshape(len(center)+1, -1, 7)
        model[f"lengths_{arm}"] = lengths

    with destination.open("xb") as handle:
        np.savez_compressed(handle, **model)
    if curves:
        destination.with_suffix(".json").write_text(json.dumps(dict(views=views, train=ntrain, validation=n-ntrain, curves=curves), indent=2))
    print(f"Fit visual behavior cloning on {ntrain} demonstrations; held out {n-ntrain} of {n}")
    print(f"Median phase lengths: {model['lengths_0'].tolist()}, {model['lengths_1'].tolist()}")


class VisualBehaviorCloning:
    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as model:
            self.views = str(model["views"]) if "views" in model else "legacy"
            self.centers = [model[f"center_{arm}"] for arm in range(2)]
            self.weights = [model[f"weights_{arm}"] for arm in range(2)]
            self.transitions = [np.cumsum(model[f"lengths_{arm}"])[:-1] for arm in range(2)]
        self.reset()

    def reset(self):
        self.last_action = None
        self.current_arm = 0
        self.plan = None
        self.index = 0
        self.waited = 0

    def action(self, observation):
        state = observation[STATE_KEY]
        if self.last_action is None:
            self.last_action = state.copy()
            if self.views != "legacy":
                self.start_features = [rig_position(observation, arm, self.views) for arm in range(2)]
        if self.current_arm >= 2:
            return self.last_action.copy()

        arm = self.current_arm
        if self.plan is None:
            position = cube_center(observation[IMAGE_KEY], arm) if self.views == "legacy" else self.start_features[arm]
            features = np.r_[1.0, position - self.centers[arm]]
            self.plan = np.einsum("i,ijk->jk", features, self.weights[arm])

        start = 7 * arm
        target = self.plan[self.index]
        transition = self.index in self.transitions[arm]
        arrived = np.max(np.abs(state[start:start + 6] - target[:6])) < 0.04
        self.last_action[start:start + 6] = target[:6]
        if transition and not arrived and self.waited < 3:
            self.waited += 1
            return self.last_action.copy()

        self.last_action[start + 6] = np.clip(target[6], 0.0, 1.0)
        self.waited = 0
        self.index += 1
        if self.index == len(self.plan):
            self.current_arm += 1
            self.index = 0
            self.plan = None
        return self.last_action.copy()


def create(_env):
    return VisualBehaviorCloning(Path(os.environ["REALMAN_VISUAL_BC_CHECKPOINT"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--views", choices=("legacy", "head", "rig"))
    arguments = parser.parse_args()
    train(arguments.dataset, arguments.checkpoint, arguments.views)
