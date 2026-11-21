"""Export using the bundled LeRobot source; never uploads data."""
import argparse
import json
from pathlib import Path
import numpy as np
from project_runtime import activate_local_lerobot

activate_local_lerobot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--task-description", default="Place the red block in the left tray cell and the blue block in the right tray cell.")
    args = parser.parse_args()
    sources = sorted(args.input.rglob("episode_*.npz"))
    if not sources:
        parser.error("No successful recorded NPZ episodes found")
    if args.root.exists():
        parser.error("Dataset root must be a new directory")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # Stable 14D ordering: each arm's 6 joint angles then normalized opening.
    names = [f"{s}.{n}" for s in ("left", "right")
             for n in [*(f"joint{i}" for i in range(1, 7)), "gripper_open"]]
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=args.root, fps=20,
        robot_type="dual_rm65_teaching_gripper", use_videos=True,
        features={"observation.state": {"dtype": "float32", "shape": (14,), "names": names},
                  "action": {"dtype": "float32", "shape": (14,), "names": names},
                  "observation.images.overhead": {"dtype": "video", "shape": (128, 128, 3),
                                                   "names": ["height", "width", "channels"]}})
    relative_sources = []
    for source in sources:
        result_path = source.parent / "results.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing episode metadata: {result_path}")
        collection = json.loads(result_path.read_text(encoding="utf-8"))
        episode_index = int(source.stem.removeprefix("episode_"))
        matches = [row for row in collection.get("episodes", [])
                   if int(row.get("episode", -1)) == episode_index]
        if len(matches) != 1 or not matches[0].get("success"):
            raise ValueError(f"Expected one successful results row for {source}")
        task_description = collection.get("task_instruction") or args.task_description
        with np.load(source, allow_pickle=False) as data:
            image, state, action = data["image"], data["state"], data["action"]
            if (int(data["fps"]) != 20 or state.shape != action.shape or state.ndim != 2
                    or state.shape[1] != 14 or image.shape != (len(state), 128, 128, 3)
                    or image.dtype != np.uint8 or not np.isfinite(state).all()
                    or not np.isfinite(action).all() or len(state) == 0):
                raise ValueError(f"Invalid episode schema: {source}")
            for rgb, obs, target in zip(image, state, action):
                obs = obs.astype(np.float32, copy=True)
                obs[[6, 13]] = np.clip(obs[[6, 13]], 0, 1)
                dataset.add_frame({"observation.images.overhead": rgb,
                                   "observation.state": obs,
                                   "action": target.astype(np.float32),
                                   "task": task_description})
            dataset.save_episode()
        relative_sources.append(source.resolve().relative_to(Path(__file__).resolve().parent).as_posix())
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    (args.root/"source_episodes.txt").write_text("\n".join(relative_sources)+"\n", encoding="utf-8")
    print(f"Exported {len(sources)} episodes to {args.root}; no Hub upload")


if __name__ == "__main__":
    main()
