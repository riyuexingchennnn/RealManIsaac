"""Merge expert batches into a portable, uniquely numbered demonstration set."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from advanced_tasks import get_task_spec
from camera_profiles import CAMERA_PROFILES


def merge(output, batches):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    loaded = []
    task_name = None
    instruction = None
    camera_profile = None
    seen_seeds = set()
    for batch in batches:
        batch = batch.resolve()
        result_path = batch / "results.json"
        if not result_path.is_file():
            raise FileNotFoundError(result_path)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        batch_task = result.get("task", "sort")
        batch_instruction = result.get("task_instruction") or get_task_spec(batch_task).instruction
        batch_camera = result.get("camera_profile", "course")
        if task_name is not None and (batch_task != task_name or batch_instruction != instruction):
            raise ValueError("All input batches must describe the same task")
        if batch_camera not in CAMERA_PROFILES or (camera_profile and batch_camera != camera_profile):
            raise ValueError("All input batches must use the same supported camera profile")
        task_name, instruction = batch_task, batch_instruction
        camera_profile = batch_camera
        for episode in result.get("episodes", []):
            seed = int(episode["seed"])
            if seed in seen_seeds:
                raise ValueError(f"Duplicate seed {seed} across collection batches")
            seen_seeds.add(seed)
            original_index = int(episode["episode"])
            source_npz = batch / f"episode_{original_index:06d}.npz"
            if episode.get("success") and not source_npz.is_file():
                raise FileNotFoundError(f"Successful episode has no NPZ: {source_npz}")
            loaded.append((episode, source_npz if source_npz.is_file() else None,
                           batch.relative_to(ROOT).as_posix(), original_index))

    if not loaded:
        raise ValueError("No collection attempts were found")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staging = Path(temporary)
        _write_merged_data(staging, output, loaded, task_name, instruction, seen_seeds, camera_profile)
        staging.rename(output)


def _write_merged_data(staging, output, loaded, task_name, instruction, seen_seeds, camera_profile):
    attempts = []
    mapping_rows = []
    frame_count = 0
    data_bytes = 0
    successful = 0
    for merged_index, (source_result, source_npz, source_batch, source_index) in enumerate(loaded):
        row = dict(source_result)
        row["episode"] = merged_index
        row["source_episode"] = source_index
        row["source_batch"] = source_batch
        destination_name = ""
        frames = 0
        if source_result.get("success"):
            destination_name = f"episode_{merged_index:06d}.npz"
            destination = staging / destination_name
            shutil.copy2(source_npz, destination)
            with np.load(destination, allow_pickle=False) as data:
                frames = len(data["state"])
            successful += 1
            frame_count += frames
            data_bytes += destination.stat().st_size
        attempts.append(row)
        mapping_rows.append({"episode": merged_index, "seed": int(source_result["seed"]),
                             "success": bool(source_result.get("success")),
                             "npz": destination_name, "frames": frames,
                             "source_batch": source_batch, "source_episode": source_index})

    summary = {
        "task": task_name, "task_instruction": instruction, "camera_profile": camera_profile, "attempts": len(attempts),
        "successes": successful, "valid_demonstrations": successful, "total_frames": frame_count,
        "seed_range": [min(seen_seeds), max(seen_seeds)],
        "success_rate": successful / len(attempts), "npz_bytes": data_bytes,
        "source_batches": sorted({row[2] for row in loaded}),
    }
    results = {"mode": "expert", "task": task_name, "task_instruction": instruction,
               "camera_profile": camera_profile,
               "success_rate": summary["success_rate"], "episodes": attempts,
               "gripper": "simulation-only teaching gripper", "intra_arm_self_collision": False}
    (staging / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (staging / "collection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (staging / "source_mapping.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("episode", "seed", "success", "npz", "frames",
                                                    "source_batch", "source_episode"))
        writer.writeheader()
        writer.writerows(mapping_rows)
    print(f"Wrote merged data set to {output}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("batches", nargs="+", type=Path)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    batches = [path if path.is_absolute() else ROOT / path for path in args.batches]
    try:
        output = output.resolve().relative_to(ROOT)
    except ValueError as exc:
        parser.error("Merged output must be inside the project directory")
    merge(ROOT / output, batches)


if __name__ == "__main__":
    main()
