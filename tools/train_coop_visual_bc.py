"""Fit the basic visual BC independently on each task in the shared LeRobot export."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coop_visual_bc_policy import features, GRIPPERS
from cooperative_tasks import TASKS
from visual_bc_policy import fit_trajectories, resample


def load_task(dataset, mapping, task):
    meta = pq.read_table(dataset / "meta/episodes")
    episodes = {row["episode_index"]: row for row in meta.to_pylist()}
    positions, phases, signature = [], [], None
    tables = {}
    for row in mapping:
        episode = episodes[row["episode"]]
        prefix = "videos/observation.images.rig/"
        video = dataset / "videos/observation.images.rig" / (
            f"chunk-{episode[prefix+'chunk_index']:03}/file-{episode[prefix+'file_index']:03}.mp4")
        when = Fraction(round(5 * episode[prefix+"from_timestamp"]), 5)
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            container.seek(int(when / stream.time_base), stream=stream)
            frame = next(frame for frame in container.decode(stream) if frame.pts * frame.time_base >= when)
            if frame.pts * frame.time_base != when:
                raise ValueError(f"Missing initial frame for episode {row['episode']}")
            positions.append(features(frame.to_ndarray(format="rgb24"), task))
        file = dataset/"data"/f"chunk-{episode['data/chunk_index']:03}"/f"file-{episode['data/file_index']:03}.parquet"
        if file not in tables:
            tables[file] = pq.read_table(file, columns=["episode_index", "action"])
        table = tables[file]
        actions = np.asarray(table.filter(pc.equal(table["episode_index"], row["episode"]))["action"].to_pylist())
        if actions.shape != (row["frames"], 14):
            raise ValueError(f"Invalid actions for episode {row['episode']}")
        grip = actions[:, GRIPPERS] > .5
        boundaries = np.flatnonzero(np.any(grip[1:] != grip[:-1], axis=1)) + 1
        pattern = grip[np.r_[0, boundaries]].tolist()
        if signature is not None and pattern != signature:
            raise ValueError(f"Gripper phase sequence differs in episode {row['episode']}")
        signature = pattern
        phases.append(np.split(actions, boundaries))
    return np.stack(positions), phases


def train(dataset, dest, task):
    rows = [r for r in json.loads((dataset/"sources.json").read_text()) if r["task"] == task]
    if len(rows) != 50 or len({r["seed"] for r in rows}) != 50:
        raise ValueError("Expected 50 independent demonstrations per task")
    rows.sort(key=lambda row: row["episode"])
    x, phases = load_task(dataset, rows, task)
    ntrain = 45
    lengths = np.rint(np.median([[len(p) for p in row] for row in phases[:ntrain]], axis=0)).astype(int)
    sequences = np.stack([np.concatenate([resample(p, length) for p, length in zip(row, lengths, strict=True)])
                          for row in phases])
    y = sequences.reshape(len(rows), -1)
    curves = []
    for count in range(9, ntrain + 1, 9):
        center, inputs, weights = fit_trajectories(x, y, count)
        mse = np.square(inputs @ weights - y).mean(axis=1)
        curves.append(dict(training_episodes=count, train_mse=float(mse[:count].mean()),
                           validation_mse=float(mse[ntrain:].mean())))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/f"{task}.npz").open("xb") as out:
        np.savez_compressed(out, task=task, center=center, lengths=lengths,
                            weights=weights.reshape(len(center) + 1, -1, 14))
    result = dict(task=task, dataset=str(dataset), train_seeds=[r["seed"] for r in rows[:ntrain]],
                  validation_seeds=[r["seed"] for r in rows[ntrain:]], phase_lengths=lengths.tolist(), curves=curves)
    (dest/f"{task}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(task, curves[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/coop_multi"))
    parser.add_argument("--output", type=Path, default=Path("outputs/train/coop_visual_bc"))
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    for task in ([args.task] if args.task else TASKS):
        train(args.dataset, args.output, task)
