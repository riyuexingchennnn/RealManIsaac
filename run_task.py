"""Run with the Isaac Sim Python launcher, not a plain LeRobot environment."""
import argparse
from dataclasses import asdict
import importlib
import os
import json
from pathlib import Path
import sys
import time
import traceback


def view_scene(app, env, seed):
    """Keep the GUI responsive with the initialized scene frozen for inspection."""
    from pxr import Gf, UsdGeom
    from omni.kit.viewport.utility import get_active_viewport
    from isaacsim.core.rendering_manager import RenderingManager
    import omni.timeline
    from inspection_state import InspectionPose

    env.reset(seed)
    inspection_pose = InspectionPose(env.stage)
    timeline = omni.timeline.get_timeline_interface()
    camera = UsdGeom.Camera.Define(env.stage, "/World/InspectionCamera")
    camera.CreateFocalLengthAttr(24)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.15, -1.25, 1.7),
                                Gf.Vec3d(0, 0.06, 0.85), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.camera_path = str(camera.GetPath())
    print("VIEW: scene ready; inspect freely. Close the window or press Ctrl+C to exit.", flush=True)
    was_stopped = timeline.is_stopped()
    while app.is_running():
        # This updates the UI and renderer without progressing task physics.
        RenderingManager.render()
        if not app.is_running():
            break
        stopped = timeline.is_stopped()
        if stopped and not was_stopped:
            # Stop resets USD to the imported URDF pose and invalidates physics
            # tensor handles. Restore only authored transforms while stopped.
            inspection_pose.restore()
            print("VIEW: stopped; inspection pose preserved.", flush=True)
        elif was_stopped and not stopped:
            # Viewing stays render-only even when the GUI timeline says Play;
            # no invalidated physics tensor handles are used after Stop.
            inspection_pose.restore()
            print("VIEW: play selected; continuing static scene inspection.", flush=True)
        was_stopped = stopped
        time.sleep(0.01)


def main():
    from cooperative_tasks import TASKS as cooperation_tasks
    dispatch = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    dispatch.add_argument("--task")
    request, _ = dispatch.parse_known_args()
    if request.task in cooperation_tasks:
        from run_cooperation import main as run_cooperative_task
        return run_cooperative_task()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-rgb", action="store_true")
    from camera_profiles import CAMERA_PROFILES, DEFAULT_CAMERA_PROFILE, WRIST_KEYS, camera_profile_for_image
    parser.add_argument("--camera-profile", choices=CAMERA_PROFILES,
                        help="Native RGB profile. Direct policies use the profile declared by their input shape.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None, help="Short smoke-test limit; never use for benchmark scores")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/rollout"))
    parser.add_argument("--mode", choices=("view", "expert", "hold", "policy"), default="expert",
                        help="view: keep the GUI open for scene inspection without running a task")
    from advanced_tasks import TASKS
    parser.add_argument("--task", choices=tuple(TASKS), default="sort",
                        help="Select a task. For cooperative task options use --task TASK --help.")
    parser.add_argument("--policy-plugin", help="module:factory, called factory(env); object exposes action(observation)")
    parser.add_argument("--policy-path", type=Path, help="Local LeRobot checkpoint for direct in-process policy inference")
    parser.add_argument("--policy-device", default="cuda", help="Device for --policy-path, e.g. cuda or cpu")
    parser.add_argument("--record", action="store_true", help="Save only successful RGB episodes as compressed NPZ")
    parser.add_argument("--record-trajectories", action="store_true",
                        help="Save every episode, including failures, for evaluation analysis")
    parser.add_argument("--record-reference", action="store_true",
                        help="Save the first successful and the first failed episode for replay")
    parser.add_argument("--no-snapshots", action="store_true",
                        help="Skip standalone initial and final PNG files")
    parser.add_argument("--distribution", choices=("nominal", "outer"), default="nominal",
                        help="Use the outer band of object positions for generalization testing")
    parser.add_argument("--export-scene", type=Path,
                        help="Export a self-contained USD at the first episode's initial state")
    parser.add_argument("--blackout-policy-rgb", action="store_true",
                        help="Sensor-fault diagnostic: pass black RGB to the policy, keep original RGB for replay")
    parser.add_argument("--no-task-text", action="store_true",
                        help="Use an empty instruction for policy ablation")
    args = parser.parse_args()
    disable_task_text = args.no_task_text or os.environ.get("REALMAN_DISABLE_TASK_TEXT") == "1"
    if args.mode == "view" and (args.headless or args.record or args.record_trajectories
                                or args.record_reference or args.export_scene):
        parser.error("view mode requires a visible window and does not record episodes")
    if args.blackout_policy_rgb and args.mode != "policy":
        parser.error("RGB fault injection requires a policy rollout")
    if args.mode == "policy" and bool(args.policy_path) == bool(args.policy_plugin):
        parser.error("policy mode requires exactly one of --policy-path or --policy-plugin")
    if args.mode != "policy" and (args.policy_path or args.policy_plugin):
        parser.error("--policy-path and --policy-plugin require --mode policy")
    if args.policy_path:
        try:
            config = json.loads((args.policy_path / "config.json").read_text(encoding="utf-8"))
            channels, height, width = config["input_features"]["observation.images.overhead"]["shape"]
            checkpoint_camera = camera_profile_for_image((height, width, channels))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Cannot select a camera for the checkpoint: {exc}")
        if args.camera_profile and CAMERA_PROFILES[args.camera_profile].image_shape != (height, width, channels):
            parser.error(f"Checkpoint requires the {checkpoint_camera} camera profile")
        args.camera_profile = args.camera_profile or checkpoint_camera
    if not args.camera_profile:
        args.camera_profile = DEFAULT_CAMERA_PROFILE
    recording_modes = (args.record, args.record_trajectories, args.record_reference)
    if (args.episodes < 1 or (any(recording_modes) and args.no_rgb)
            or sum(recording_modes) > 1
            or (args.mode == "policy" and args.no_rgb)):
        parser.error("Positive episodes and RGB enabled are required for recording")
    if args.export_scene and (args.mode == "view" or args.export_scene.exists()
                              or args.export_scene.suffix.lower() != ".usdz"):
        parser.error("Scene export requires an episode mode and a new output file")
    if args.mode != "view":
        if args.output.exists():
            parser.error("Choose a new output directory; results are never silently overwritten")
        args.output.mkdir(parents=True)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "disable_viewport_updates": args.headless,
                         "width": 1280 if args.mode == "view" else 640,
                         "height": 720 if args.mode == "view" else 480, "limit_cpu_threads": 4})
    env = None
    try:
        import numpy as np
        from isaac_env import DualRM65Env
        from expert import SortingExpert
        print("TASK: creating environment", flush=True)
        env = DualRM65Env(app, rgb=not args.no_rgb and args.mode != "view", task=args.task,
                          camera_profile=args.camera_profile)
        print("TASK: environment created", flush=True)
        if args.mode == "view":
            view_scene(app, env, args.seed)
            return 0
        direct_policy = None
        plugin_policy = None
        if args.policy_path:
            from policy_runtime import LeRobotPolicyRunner
            direct_policy = LeRobotPolicyRunner(args.policy_path, args.policy_device)
        elif args.policy_plugin:
            module, factory = args.policy_plugin.split(":", 1)
            plugin_policy = getattr(importlib.import_module(module), factory)(env)
        results = []
        for episode in range(args.episodes):
            seed = args.seed + episode
            observation = env.reset(seed, distribution=args.distribution)
            if episode == 0 and args.export_scene:
                args.export_scene.parent.mkdir(parents=True, exist_ok=True)
                from pxr import Sdf, UsdUtils
                flattened_stage = env.stage.Flatten()
                flattened_path = args.export_scene.with_name(
                    f"{args.export_scene.stem}_flattened.usda")
                try:
                    if not flattened_stage.Export(str(flattened_path.resolve())):
                        raise RuntimeError(f"Could not export flattened scene: {flattened_path}")
                    packaged = UsdUtils.CreateNewUsdzPackage(
                        Sdf.AssetPath(str(flattened_path.resolve())),
                        str(args.export_scene.resolve()))
                    if not packaged:
                        raise RuntimeError(f"Could not package scene assets: {args.export_scene}")
                finally:
                    flattened_path.unlink(missing_ok=True)
            if not args.no_rgb and not args.no_snapshots:
                from PIL import Image
                Image.fromarray(observation["observation.images.overhead"]).save(args.output/f"initial_{episode:06d}.png")
            controller = SortingExpert(env) if args.mode == "expert" else None
            if args.mode == "policy":
                if direct_policy is not None:
                    controller = direct_policy
                    controller.set_episode_seed(seed)
                    controller.reset()
                else:
                    controller = plugin_policy
                    if hasattr(controller, "set_episode_seed"):
                        controller.set_episode_seed(seed)
                    if hasattr(controller, "reset"):
                        controller.reset()
            capture_reference = args.record_trajectories or args.record_reference
            capture = args.record or capture_reference
            frames, states, actions = [], [], []
            wrist_frames = {key: [] for key in WRIST_KEYS} if args.camera_profile == "sort_rig" else {}
            replay_poses = [env.replay_pose()] if capture_reference else []
            start = time.monotonic()
            failure = None
            info = None
            max_steps = round(env.evaluator.timeout_s/env.dt)
            if args.max_steps is not None:
                max_steps = min(max_steps, args.max_steps)
            if max_steps < 1:
                raise ValueError("max-steps must be positive")
            for step in range(max_steps):
                try:
                    if args.mode == "expert":
                        action = controller.action()
                    elif args.mode == "hold":
                        action = env.last_action
                    else:
                        policy_input = {**observation, "task": ""} if disable_task_text else observation
                        if args.blackout_policy_rgb:
                            policy_input = {k: np.zeros_like(v) if k.startswith("observation.images.") else v
                                            for k, v in policy_input.items()}
                        action = controller.action(policy_input)
                    before = observation
                    observation, reward, terminated, truncated, info = env.step(action)
                    if capture:
                        frames.append(before["observation.images.overhead"])
                        for key in wrist_frames:
                            wrist_frames[key].append(before["observation.images." + key])
                        states.append(before["observation.state"])
                        actions.append(env.last_action.copy())  # Applied, rate-limited command.
                    if capture_reference:
                        replay_poses.append(env.replay_pose())
                    if terminated or truncated:
                        break
                except Exception as exc:
                    failure = str(exc)
                    print(traceback.format_exc(), file=sys.stderr, flush=True)
                    break
            success = bool(info is not None and info.success and failure is None)
            save_reference = args.record_reference and (
                not any(row["success"] == success for row in results)
            )
            result = {"episode": episode, "seed": seed, "success": success,
                      "wall_seconds": time.monotonic()-start, "steps": step+1,
                      "error": failure, "task_result": asdict(info) if info else None,
                      "smoke_step_limit": args.max_steps}
            try:
                result["final_objects"] = {s: asdict(value) for s, value in env.snapshot().items()}
            except Exception as exc:
                result["diagnostics_error"] = str(exc)
            if args.mode == "expert":
                result["expert_phase"] = {
                    "controller": controller.__class__.__name__,
                    "arm": getattr(controller, "side_index", None),
                    "phase": getattr(controller, "phase", None),
                }
            result["assigned_lift_time_s"] = dict(env.evaluator.lift_times)
            result["lifted"] = env.evaluator.lifted.copy()
            result["final_joint_positions"] = {s: env._q(s).tolist() for s in env.sides}
            if not args.no_rgb and not args.no_snapshots:
                Image.fromarray(observation["observation.images.overhead"]).save(args.output/f"final_{episode:06d}.png")
            results.append(result)
            if args.record and success:
                np.savez_compressed(args.output/f"episode_{episode:06d}.npz",
                                    image=np.stack(frames), state=np.stack(states).astype("float32"),
                                    action=np.stack(actions).astype("float32"), seed=seed, fps=20,
                                    physics_steps_per_control=env.substeps, physics_dt=env.dt/env.substeps, **wrist_frames)
            if args.record_trajectories or save_reference:
                trajectory_path = args.output/f"trajectory_{episode:06d}.npz"
                image_array = np.stack(frames) if frames else np.empty((0, *env.camera.image_shape), dtype=np.uint8)
                state_array = np.stack(states).astype("float32") if states else np.empty((0, 14), dtype=np.float32)
                action_array = np.stack(actions).astype("float32") if actions else np.empty((0, 14), dtype=np.float32)
                joints, cubes = zip(*replay_poses, strict=True)
                np.savez_compressed(trajectory_path, image=image_array, state=state_array, action=action_array,
                                    seed=seed, fps=20, physics_steps_per_control=env.substeps,
                                    physics_dt=env.dt/env.substeps, task=args.task,
                                    replay_joints=np.stack(joints), replay_cubes=np.stack(cubes),
                                    final_image=observation["observation.images.overhead"],
                                    **wrist_frames, **{"final_" + k: observation["observation.images." + k] for k in wrist_frames},
                                    success=success, reason=info.reason if info else "", error=failure or "")
                result["trajectory_file"] = trajectory_path.name
            (args.output/"results.json").write_text(json.dumps({"episodes": results,
                "success_rate": sum(r["success"] for r in results)/len(results),
                "mode": args.mode, "task": args.task,
                "task_instruction": env.task_description,
                "instruction_enabled": not disable_task_text,
                "initial_distribution": args.distribution,
                "blackout_policy_rgb": args.blackout_policy_rgb,
                "camera_profile": args.camera_profile,
                "success_rule": "assigned_pinched_lift_v2",
                "policy_checkpoint": (str(args.policy_path) if args.policy_path else
                                      os.environ.get("REALMAN_VISUAL_BC_CHECKPOINT")
                                      if args.policy_plugin == "visual_bc_policy:create" else None),
                "policy_plugin": args.policy_plugin,
                "gripper": "simulation-only teaching gripper",
                "intra_arm_self_collision": False}, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        detail = traceback.format_exc()
        print(detail, file=sys.stderr, flush=True)
        if args.mode != "view":
            (args.output/"fatal_error.txt").write_text(detail, encoding="utf-8")
        return 1
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    sys.exit(main())
