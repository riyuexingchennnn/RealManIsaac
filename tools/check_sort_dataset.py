"""Cross-check the three-camera sorting export against source frames and episode boundaries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_runtime import activate_local_lerobot


def check(root):
    activate_local_lerobot()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("course/" + root.name, root=root, video_backend="pyav")
    sources = (root / "source_episodes.txt").read_text().splitlines()
    if ds.fps != 20 or len(sources) != ds.num_episodes or len(sources) < 3:
        raise ValueError("Expected a 20 Hz sorting dataset with episode provenance")
    fields = {"image": "overhead", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
    expected = {"observation.state", *("observation.images." + name for name in fields.values())}
    if {key for key in ds.features if key.startswith("observation.")} != expected:
        raise ValueError("Unexpected policy observation fields")
    samples = []
    end = 0
    for ep, source in enumerate(sources):
        meta = ds.meta.episodes[ep]
        start, stop = meta["dataset_from_index"], meta["dataset_to_index"]
        if start != end or meta["length"] != stop - start or start == stop:
            raise ValueError(f"Invalid episode boundary {ep}")
        end = stop
        if ep not in (0, len(sources)//2, len(sources)-1):
            continue
        with np.load(ROOT / source, allow_pickle=False) as raw:
            q, a = raw["state"], raw["action"]
            if len(q) != stop-start or q.shape != a.shape or q.shape[1] != 14:
                raise ValueError(source)
            joints = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
            if (np.max(np.abs(np.diff(a[:, joints], axis=0)), initial=0) > .04001
                    or np.min(a[:, [6, 13]]) < 0 or np.max(a[:, [6, 13]]) > 1):
                raise ValueError(f"Applied action violates the 20 Hz limit or gripper bounds: {source}")
            frames = {k: raw[k] for k in fields}
            for i in [0, len(q)//2, len(q)-1]:
                row = ds[start+i]
                assert int(row["episode_index"]) == ep and int(row["frame_index"]) == i
                assert abs(float(row["timestamp"])-i/20) < 1.e-5 and row["task"]
                for key, truth in (("action", a[i]), ("observation.state", q[i])):
                    np.testing.assert_array_equal(row[key].numpy(), truth)
                    assert np.isfinite(truth).all()
                errors = {}
                for key, view in fields.items():
                    image = row["observation.images." + view].numpy().transpose(1, 2, 0) * 255
                    assert image.shape == frames[key][i].shape
                    mae = np.abs(image-frames[key][i]).mean()
                    if mae > 5:
                        raise ValueError(f"Decoded RGB differs at episode {ep}, frame {i}, {view}: {mae}")
                    errors[view] = round(float(mae), 3)
                samples.append(dict(episode=ep, seed=int(raw["seed"]), frame=i, rgb_mae_uint8=errors))
    if end != ds.num_frames:
        raise ValueError("Last episode boundary differs from the total frame count")
    return dict(episodes=ds.num_episodes, frames=ds.num_frames, fps=ds.fps,
                observation_keys=sorted(expected), sampled_frames=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.dataset), indent=2) + "\n")
