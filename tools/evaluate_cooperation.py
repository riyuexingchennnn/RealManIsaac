"""Run one model/task cell with predeclared seeds, without expert actions or retries."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cooperative_tasks import TASKS


def evaluate(args):
    baseline = args.method == "visual_bc"
    task = args.task
    checkpoint = args.checkpoint or (Path("outputs/train/coop_visual_bc")/f"{task}.npz" if baseline else
                                     Path("outputs/train/coop_smolvla/checkpoints/005000/pretrained_model"))
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
               REALMAN_POLICY_URL=f"http://127.0.0.1:{args.port}")
    groups = ["visual_bc", "visual_bc_outer"] if baseline else ["smolvla", "no_language", "outer"]
    if args.development:
        groups = ["visual_bc_development" if baseline else "development"]
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if baseline:
        run_groups(args, env, groups, checkpoint, logs)
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    with (logs/f"service_smolvla_{task}.log").open("w") as log:
        server = subprocess.Popen([sys.executable, "-u", "serve_dp.py", "--checkpoint", str(checkpoint),
                                   "--port", str(args.port)], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"Policy service exited, see {log.name}")
                try:
                    with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                        break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError(f"Policy service timed out, see {log.name}")
            run_groups(args, env, groups, checkpoint, logs)
        finally:
            server.terminate()
            server.wait()


def run_groups(args, env, groups, checkpoint, logs):
    index = list(TASKS).index(args.task)
    for group in groups:
        outer = group in ("outer", "visual_bc_outer")
        start = (61000 if outer else 51000) + index*100
        n = 5 if outer else 20
        if args.development:
            start, n = 47000 + index*100, 2
        dest = args.output/group/args.task
        model_flag = "--bc-checkpoint" if args.method == "visual_bc" else "--checkpoint"
        cmd = [args.isaac, "-u", "run_cooperation.py", "--task", args.task, "--mode", "policy",
               model_flag, str(checkpoint), "--seed", str(start), "--episodes", str(n), "--output", str(dest)]
        if outer:
            cmd += ["--distribution", "outer"]
        if group == "no_language":
            cmd.append("--no-task-text")
        if group in ("smolvla", "visual_bc") or args.development:
            cmd.append("--video")
        with (logs/f"{group}_{args.task}.log").open("w") as simlog:
            subprocess.run(cmd, env=env, stdout=simlog, stderr=subprocess.STDOUT, check=True)
        rows = json.loads((dest/"results.json").read_text())["episodes"]
        if [r["seed"] for r in rows] != list(range(start, start+n)):
            raise RuntimeError(f"Incomplete evaluation in {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--method", choices=("smolvla", "visual_bc"), default="smolvla")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--isaac", required=True)
    p.add_argument("--development", action="store_true", help="Two independent calibration seeds per task")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("results/cooperation"))
    evaluate(p.parse_args())
