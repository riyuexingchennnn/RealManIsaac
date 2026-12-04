"""Collect and evaluate the three collaborative tasks in Isaac Sim. All seeds run once."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from cooperative_tasks import TASKS

# One policy observation and absolute joint-target command per four 20 Hz servo ticks.
STRIDE = 4
FPS = 20 // STRIDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, help="New directory for episode records")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distribution", choices=("nominal", "outer"), default="nominal")
    parser.add_argument("--mode", choices=("expert", "policy", "view"), default="expert")
    parser.add_argument("--headless", action="store_true", help="Run without the GUI (default for rollouts)")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--bc-checkpoint", type=Path, help="Local single-task visual behavior-cloning model")
    models.add_argument("--policy-path", type=Path, help="Load a local LeRobot checkpoint in the simulator process")
    parser.add_argument("--no-rgb", action="store_true")
    parser.add_argument("--no-task-text", action="store_true")
    parser.add_argument("--record", action="store_true", help="Save successful expert demonstrations")
    parser.add_argument("--export-scene", type=Path, help="Save the initial scene with embedded mesh assets as USDZ")
    parser.add_argument("--view", action="store_true", help="Inspect the initial physics scene in the Isaac viewport")
    parser.add_argument("--video", action="store_true", help="Record first episode and first success at original speed")
    models.add_argument("--checkpoint", type=Path, help="Local checkpoint used by the running policy service")
    args = parser.parse_args()
    args.view = args.view or args.mode == "view"
    if args.view and (args.headless or args.record or args.video or args.export_scene or args.mode == "policy"):
        parser.error("Interactive inspection requires a visible, non-recording scene")
    if not args.view and args.output is None:
        parser.error("Rollouts require a new --output directory")
    if args.record and args.mode != "expert":
        parser.error("--record collects expert demonstrations")
    model_path = args.checkpoint or args.policy_path or args.bc_checkpoint
    if model_path and args.mode != "policy":
        parser.error("Checkpoints require policy mode")
    if args.episodes <= 0 or (args.no_rgb and (args.record or args.video or args.mode == "policy")):
        parser.error("Recording and policy evaluation require RGB and a positive episode count")
    if args.mode == "policy" and not model_path:
        parser.error("Specify the checkpoint to evaluate")
    if args.export_scene and (args.export_scene.exists() or args.export_scene.suffix != ".usdz"):
        parser.error("Choose a new .usdz scene path")
    if not args.view:
        args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": not args.view, "disable_viewport_updates": not args.view, "width": 512,
                         "height": 384, "limit_cpu_threads": 4})
    env = None
    exit_code = 0
    try:
        import numpy as np
        from cooperative_env import CooperativeEnv
        from cooperative_expert import CooperativeExpert
        from policy_client import RemotePolicy
        import subprocess
        import tempfile
        env = CooperativeEnv(app, rgb=not args.no_rgb, task=args.task)
        if args.view:
            from run_task import view_scene
            view_scene(app, env, args.seed)
            return
        direct = None
        if args.policy_path:
            from policy_runtime import LeRobotPolicyRunner
            direct = LeRobotPolicyRunner(args.policy_path)
        if args.bc_checkpoint:
            from coop_visual_bc_policy import CooperativeVisualBC
            direct = CooperativeVisualBC(args.bc_checkpoint, args.task)
        records = []
        summary = {"task": args.task, "instruction": env.task_description, "mode": args.mode,
                   "instruction_enabled": not args.no_task_text, "distribution": args.distribution,
                   "checkpoint": str(model_path) if args.mode == "policy" else None,
                   "camera": "head+left_wrist+right_wrist", "fps": FPS, "episodes": records}
        if args.bc_checkpoint:
            summary["policy_type"] = "single_task_visual_bc"
        for n in range(args.episodes):
            seed = args.seed + n
            obs = env.reset(seed, distribution=args.distribution)
            if n == 0 and args.export_scene:
                from pxr import Sdf, UsdUtils
                args.export_scene.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp:
                    scene = Path(tmp)/"scene.usda"
                    if not env.stage.Flatten().Export(str(scene)) or not UsdUtils.CreateNewUsdzPackage(
                            Sdf.AssetPath(str(scene)), str(args.export_scene.resolve())):
                        raise RuntimeError("Could not package the cooperative scene")
            controller = CooperativeExpert(env) if args.mode == "expert" else (direct or RemotePolicy(env))
            if args.mode == "policy":
                if n == 0 and direct is None:
                    metadata = controller.request("/metadata", {})
                    if Path(metadata["checkpoint"]) != args.checkpoint.resolve() or metadata["image_key"] != "observation.images.rig":
                        raise ValueError("Running policy does not match the requested checkpoint or camera rig")
                if not args.bc_checkpoint:
                    controller.set_episode_seed(seed)
                controller.reset()
            trace, frames, states, actions = [], [], [], []
            video = args.video and (n == 0 or not any(r["success"] for r in records))
            while not env.done:
                if args.mode == "expert":
                    action = controller.action()
                else:
                    policy_obs = dict(obs)
                    if args.no_task_text:
                        policy_obs["task"] = ""
                    action = controller.action(policy_obs)
                if args.record or video:
                    frames.append(obs["observation.images.rig"])
                    states.append(obs["observation.state"])
                    actions.append(action)
                for tick in range(STRIDE):
                    result = env.tick(action, render=tick == STRIDE-1)
                    if env.done:
                        break
                obs = env.observe()
                if n == 0 or video:
                    trace.append({"t": result.elapsed_s, "phase": getattr(controller, "phase", None),
                                  "objects": {k: v[0].tolist() for k, v in env.measured().items()},
                                  "tcp": [env.tcp(s).tolist() for s in env.sides],
                                  "fingers": [env._q(s)[6:].tolist() for s in env.sides]})
            row = dict(seed=seed, **asdict(result), events=env.progress.events)
            if args.record and result.success:
                file = f"episode_{n:06d}.npz"
                np.savez_compressed(args.output/file, image=frames, state=np.asarray(states, "float32"),
                                    action=np.asarray(actions, "float32"), seed=seed, fps=FPS)
                row["demonstration"] = file
            if n == 0 or video and result.success:
                (args.output/f"trace_{seed}.json").write_text(json.dumps(trace))
                if video:
                    trajectory = f"controls_{seed}.npz"
                    np.savez_compressed(args.output/trajectory, seed=seed, fps=FPS,
                                        state=np.asarray(states, "float32"), action=np.asarray(actions, "float32"))
                    row["controls"] = trajectory
                    file = f"rollout_{seed}.mp4"
                    with tempfile.TemporaryFile() as raw:
                        for frame in frames + [obs["observation.images.rig"]]:
                            raw.write(frame.tobytes())
                        raw.seek(0)
                        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                        "-s", "384x384", "-r", str(FPS), "-i", "pipe:0", "-vf",
                                        "scale=768:768:flags=lanczos", "-c:v", "libx264", "-threads", "2",
                                        "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                        str(args.output/file)], stdin=raw, check=True)
                    row["video"] = file
            records.append(row)
            (args.output/"results.json.tmp").write_text(json.dumps(summary, indent=2))
            (args.output/"results.json.tmp").replace(args.output/"results.json")
            print(f"COOP: {args.task} {seed} {row}", flush=True)
    except Exception:
        exit_code = 1
        import traceback
        import sys
        detail = traceback.format_exc()
        if not args.view:
            (args.output/"fatal_error.txt").write_text(detail)
        print(detail, file=sys.stderr, flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
