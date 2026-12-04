"""Export using the bundled LeRobot source; never uploads data."""
import argparse
import json
from pathlib import Path
import numpy as np
from camera_profiles import CAMERA_PROFILES, WRIST_KEYS, WRIST_SIZE
from project_runtime import activate_local_lerobot

activate_local_lerobot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--streaming-encoding", action="store_true",
                        help="Encode video directly from recorded RGB, without interim PNG files")
    parser.add_argument("--task-description", default="Place the red block in the left tray cell and the blue block in the right tray cell.")
    args = parser.parse_args()
    sources = sorted(args.input.rglob("episode_*.npz"))
    if not sources:
        parser.error("No successful recorded NPZ episodes found")
    if args.root.exists():
        parser.error("Dataset root must be a new directory")
    collections = {
        parent: json.loads((parent / "results.json").read_text(encoding="utf-8"))
        for parent in sorted({source.parent for source in sources})
    }
    profiles = {collection.get("camera_profile", "course") for collection in collections.values()}
    if len(profiles) != 1 or not profiles.issubset(CAMERA_PROFILES):
        parser.error("Export episodes recorded with one supported camera profile")
    profile, = profiles
    image_shape = CAMERA_PROFILES[profile].image_shape
    fields = {"overhead": ("image", image_shape)}
    if profile == "sort_rig":
        fields.update({key: (key, (*WRIST_SIZE[::-1], 3)) for key in WRIST_KEYS})
    encoder_queue_size = 30
    if args.streaming_encoding:
        # Buffer the longest recorded episode so offline export cannot drop frames.
        lengths = (row.get("steps", 0) for collection in collections.values()
                   for row in collection["episodes"] if row.get("success"))
        encoder_queue_size = max(30, max(lengths, default=0))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    # Stable 14D ordering: each arm's 6 joint angles then normalized opening.
    names = [f"{s}.{n}" for s in ("left", "right")
             for n in [*(f"joint{i}" for i in range(1, 7)), "gripper_open"]]
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=args.root, fps=20,
        robot_type="dual_rm65_teaching_gripper", use_videos=True,
        streaming_encoding=args.streaming_encoding, encoder_queue_maxsize=encoder_queue_size,
        encoder_threads=2, rgb_encoder=RGBEncoderConfig(vcodec="h264", g=1, crf=15, preset="ultrafast"),
        features={"observation.state": {"dtype": "float32", "shape": (14,), "names": names},
                  "action": {"dtype": "float32", "shape": (14,), "names": names},
                  **{"observation.images." + key: {"dtype": "video", "shape": shape,
                                                "names": ["height", "width", "channels"]}
                     for key, (_, shape) in fields.items()}})
    relative_sources = []
    for source in sources:
        collection = collections[source.parent]
        episode_index = int(source.stem.removeprefix("episode_"))
        matches = [row for row in collection.get("episodes", [])
                   if int(row.get("episode", -1)) == episode_index]
        if len(matches) != 1 or not matches[0].get("success"):
            raise ValueError(f"Expected one successful results row for {source}")
        task_description = collection.get("task_instruction") or args.task_description
        with np.load(source, allow_pickle=False) as data:
            state, action = data["state"], data["action"]
            images = {key: data[field] for key, (field, _) in fields.items()}
            if (int(data["fps"]) != 20 or state.shape != action.shape or state.ndim != 2
                    or state.shape[1] != 14 or any(image.shape != (len(state), *fields[key][1]) or image.dtype != np.uint8
                                                   for key, image in images.items())
                    or state.dtype != np.float32 or action.dtype != np.float32
                    or int(data["seed"]) != matches[0]["seed"] or not np.isfinite(state).all()
                    or not np.isfinite(action).all() or len(state) == 0):
                raise ValueError(f"Invalid episode schema: {source}")
            if args.streaming_encoding and len(state) > encoder_queue_size:
                raise ValueError(f"Episode exceeds the recorded frame bound: {source}")
            for index, (obs, target) in enumerate(zip(state, action, strict=True)):
                obs = obs.astype(np.float32, copy=True)
                obs[[6, 13]] = np.clip(obs[[6, 13]], 0, 1)
                dataset.add_frame({**{"observation.images." + key: frames[index] for key, frames in images.items()},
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
