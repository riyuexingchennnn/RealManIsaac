"""Export using the bundled LeRobot source; never uploads data."""
import argparse
from pathlib import Path
import numpy as np
from project_runtime import activate_local_lerobot

activate_local_lerobot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    sources = sorted(args.input.glob("episode_*.npz"))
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
    for source in sources:
        with np.load(source, allow_pickle=False) as data:
            image, state, action = data["image"], data["state"], data["action"]
            if (int(data["fps"]) != 20 or state.shape != action.shape or state.ndim != 2
                    or state.shape[1] != 14 or image.shape != (len(state), 128, 128, 3)
                    or image.dtype != np.uint8 or not np.isfinite(state).all()
                    or not np.isfinite(action).all() or len(state) == 0):
                raise ValueError(f"Invalid episode schema: {source}")
            for rgb, obs, target in zip(image, state, action):
                dataset.add_frame({"observation.images.overhead": rgb,
                                   "observation.state": obs.astype(np.float32),
                                   "action": target.astype(np.float32),
                                   "task": "Place the red block in the left tray cell and the blue block in the right tray cell."})
            dataset.save_episode()
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    (args.root/"source_episodes.txt").write_text("\n".join(str(p.resolve()) for p in sources)+"\n", encoding="utf-8")
    print(f"Exported {len(sources)} episodes to {args.root}; no Hub upload")


if __name__ == "__main__":
    main()
