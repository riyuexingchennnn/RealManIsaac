"""Export successful PhysX demonstrations and their source seeds to local LeRobot datasets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_runtime import activate_local_lerobot
from cooperative_tasks import TASKS


def export(source, root, tasks):
    activate_local_lerobot()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    if root.exists():
        raise FileExistsError(root)
    names = [f"{s}.{n}" for s in ("left", "right") for n in
             [*(f"joint{i}" for i in range(1, 7)), "gripper_open"]]
    ds = LeRobotDataset.create(repo_id="course/" + root.name, root=root, fps=5,
        robot_type="dual_rm65_teaching_gripper", use_videos=True, streaming_encoding=True,
        encoder_queue_maxsize=200, encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", g=1, crf=15, preset="ultrafast"), features={
            "observation.state": {"dtype": "float32", "shape": (14,), "names": names},
            "action": {"dtype": "float32", "shape": (14,), "names": names},
            "observation.images.rig": {"dtype": "video", "shape": (384, 384, 3),
                                       "names": ["height", "width", "channels"]}})
    mapping = []
    used = set()
    counts = dict.fromkeys(tasks, 0)
    for batch in sorted(source.glob("*/results.json")):
        log = json.loads(batch.read_text())
        task = log["task"]
        if task not in tasks:
            continue
        if log["mode"] != "expert" or log["fps"] != 5:
            raise ValueError(batch)
        for row in log["episodes"]:
            if not row["success"] or counts[task] >= 50:
                continue
            path = batch.parent / row["demonstration"]
            with np.load(path, allow_pickle=False) as f:
                rgb, state, action = f["image"], f["state"], f["action"]
                if (rgb.shape != (len(state), 384, 384, 3) or state.shape != action.shape
                        or state.shape[1] != 14 or int(f["seed"]) != row["seed"]
                        or not np.isfinite(action).all() or not np.isfinite(state).all()
                        or (task, row["seed"]) in used or not len(state)):
                    raise ValueError(path)
                used.add((task, row["seed"]))
                counts[task] += 1
                for im, q, a in zip(rgb, state, action, strict=True):
                    ds.add_frame({"observation.images.rig": im, "observation.state": q.copy(),
                                  "action": a.copy(), "task": log["instruction"]})
                ds.save_episode()
                mapping.append({"episode": len(mapping), "task": task, "seed": row["seed"],
                                "frames": len(rgb), "source": str(path.relative_to(source))})
    ds.finalize()
    (root/"sources.json").write_text(json.dumps(mapping, indent=2))
    if any(sum(r["task"] == t for r in mapping) < 50 for t in tasks):
        raise ValueError("Expected at least 50 successful demonstrations per task")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--task", choices=TASKS)
    args = p.parse_args()
    export(args.source, args.root, [args.task] if args.task else list(TASKS))
