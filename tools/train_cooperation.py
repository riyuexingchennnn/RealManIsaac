"""Reproduce the shared three-task SmolVLA training run from 50 demonstrations per task."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cooperative_tasks import TASKS
from export_cooperation import export
from prepare_smolvla import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/coop_demos"))
    args = parser.parse_args()
    os.chdir(ROOT)
    dataset = Path("datasets/coop_multi")
    if not dataset.exists():
        export(args.source, dataset, list(TASKS))
    if not (dataset/"sources.json").exists():
        raise ValueError(f"Incomplete export {dataset}")
    standard = ["--dataset.root=" + str(dataset), "--dataset.repo_id=course/" + dataset.name,
                "--dataset.eval_split=0.1", "--num_workers=3", "--log_freq=100", "--eval_steps=1000",
                "--max_eval_samples=192", "--seed=42", "--batch_size=12"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", ACCELERATE_MIXED_PRECISION="bf16",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    from huggingface_hub import snapshot_download
    base = Path(snapshot_download("lerobot/smolvla_base", revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
                                  local_files_only=True))
    prepared = Path("outputs/coop_pretrained")
    if not prepared.exists():
        prepare(base, dataset, prepared)
    options = ["--config_path=configs/train_smolvla_rm65.json", "--policy.path=" + str(prepared),
               "--policy.chunk_size=16", "--policy.n_action_steps=4", "--policy.resize_imgs_with_padding=[192,192]",
               "--policy.optimizer_lr=0.0002", "--policy.scheduler_warmup_steps=200",
               "--policy.scheduler_decay_steps=5000", "--steps=5000", "--save_freq=5000"]
    env["REALMAN_BALANCE_TASKS"] = "1"
    subprocess.run([sys.executable, "-u", "train.py", *options, *standard,
                    "--output_dir=outputs/train/coop_smolvla"], check=True, env=env)


if __name__ == "__main__":
    main()
