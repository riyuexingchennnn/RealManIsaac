"""Validate recorded episodes and write collection statistics and provenance."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera_profiles import CAMERA_PROFILES


def summarize(directory):
    results_path = directory / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(results_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    camera_profile = results.get("camera_profile", "course")
    image_shape = CAMERA_PROFILES[camera_profile].image_shape
    episodes = results.get("episodes", [])
    seeds = [int(item["seed"]) for item in episodes]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Collection contains duplicate seeds")
    successful = [item for item in episodes if item.get("success")]
    files_by_index = {int(path.stem.removeprefix("episode_")): path
                      for path in directory.glob("episode_*.npz")}
    if len(files_by_index) != len(successful):
        raise ValueError(f"Expected one NPZ per successful episode, found {len(files_by_index)} for {len(successful)} successes")

    base = directory.resolve()
    source_batch = str(base.relative_to(ROOT)) if base.is_relative_to(ROOT) else base.name
    rows = []
    total_frames = 0
    total_bytes = 0
    sampled = []
    for result in episodes:
        index = int(result["episode"])
        path = files_by_index.get(index)
        if not result.get("success"):
            rows.append({"episode": index, "seed": int(result["seed"]),
                         "success": False, "npz": "", "frames": 0, "reason": _reason(result),
                         "source_batch": result.get("source_batch", source_batch),
                         "source_episode": result.get("source_episode", index)})
            continue
        if path is None:
            raise ValueError(f"Successful episode {index} has no NPZ")
        with np.load(path, allow_pickle=False) as data:
            image, state, action = data["image"], data["state"], data["action"]
            if (int(data["fps"]) != 20 or image.dtype != np.uint8
                    or image.shape != (len(state), *image_shape)
                    or state.shape != action.shape or state.ndim != 2
                    or state.shape[1] != 14 or len(state) == 0
                    or not np.isfinite(state).all() or not np.isfinite(action).all()):
                raise ValueError(f"Invalid synchronized image/state/action data in {path}")
            frames = len(state)
            total_frames += frames
            total_bytes += path.stat().st_size
            if len(sampled) < 3:
                sampled.append({"episode": index, "seed": int(result["seed"]), "frames": frames,
                                "image_shape": list(image.shape), "state_shape": list(state.shape),
                                "action_shape": list(action.shape),
                                "first_image_pixel_mean": float(image[0].mean()),
                                "first_state": state[0].tolist(), "first_action": action[0].tolist(),
                                "last_state": state[-1].tolist(), "last_action": action[-1].tolist()})
        rows.append({"episode": index, "seed": int(result["seed"]), "success": True,
                     "npz": path.name, "frames": frames, "reason": "success",
                     "source_batch": result.get("source_batch", source_batch),
                     "source_episode": result.get("source_episode", index)})

    reasons = {}
    for result in episodes:
        reason = "success" if result.get("success") else _reason(result)
        reasons[reason] = reasons.get(reason, 0) + 1
    summary = {
        "mode": results.get("mode"), "task": results.get("task", "sort"),
        "camera_profile": camera_profile,
        "attempts": len(episodes), "successes": len(successful),
        "valid_demonstrations": len(files_by_index), "total_frames": total_frames,
        "seed_range": [min(seeds), max(seeds)] if seeds else None,
        "success_seed_range": ([min(int(item["seed"]) for item in successful),
                                max(int(item["seed"]) for item in successful)] if successful else None),
        "success_rate": len(successful) / len(episodes) if episodes else 0.0,
        "failure_reasons": reasons, "npz_bytes": total_bytes,
        "batch_directory_bytes": sum(path.stat().st_size for path in directory.iterdir() if path.is_file()),
        "source_batches": sorted({row["source_batch"] for row in rows if row["source_batch"]}),
        "sampled_episode_audit": sampled,
    }
    return summary, rows


def _reason(result):
    task_result = result.get("task_result") or {}
    if result.get("error"):
        return result["error"]
    if task_result.get("reason"):
        return task_result["reason"]
    return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    directory = args.collection.resolve()
    summary, rows = summarize(directory)
    summary_path = args.summary or directory / "collection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mapping_path = summary_path.with_name("source_mapping.csv")
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("episode", "seed", "success", "npz", "frames",
                                                    "reason", "source_batch", "source_episode"))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {summary_path} and {mapping_path}")


if __name__ == "__main__":
    main()
