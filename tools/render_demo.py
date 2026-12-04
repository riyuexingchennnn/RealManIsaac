"""Render a recorded rollout or expert replay in Isaac Sim at 1080p."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WIDTH, HEIGHT = 1920, 1080
FOOTER_HEIGHT = 92
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def make_footer(task_label, controller_label, fps):
    footer = Image.new("RGB", (WIDTH, FOOTER_HEIGHT), "#14232d")
    draw = ImageDraw.Draw(footer)
    title_font = ImageFont.truetype(FONT_PATH, 36)
    detail_font = ImageFont.truetype(FONT_PATH, 26)
    draw.rectangle((0, 0, WIDTH - 1, 3), fill="#cd8b59")
    draw.text((40, 45), task_label, font=title_font, fill="#ffffff", anchor="lm")
    draw.text((520, 47), controller_label, font=detail_font, fill="#d7e1e5", anchor="lm")
    draw.text((WIDTH - 40, 47), f"1× 原速  /  {fps} fps", font=detail_font,
              fill="#d7e1e5", anchor="rm")
    return np.asarray(footer)


def capture_control_states(env, *, actions=None, controller=None, seed):
    """Run the task at its normal physics rate before attaching the HD camera."""
    env.reset(seed)
    states = [env.replay_pose()]
    info = None
    max_steps = round(env.evaluator.timeout_s / env.dt)
    for index in range(max_steps):
        if controller is not None:
            action = controller.action()
        else:
            if index >= len(actions):
                break
            action = actions[index]
        _, _, terminated, truncated, info = env.step(action)
        states.append(env.replay_pose())
        if terminated or truncated:
            if actions is not None and index + 1 != len(actions):
                raise RuntimeError(
                    f"Replay ended at action {index + 1}, expected {len(actions)}")
            break
    completed_steps = len(states) - 1
    if actions is not None and completed_steps != len(actions):
        raise RuntimeError(f"Replay has {completed_steps} steps, expected {len(actions)}")
    if info is None:
        raise RuntimeError("Control rollout produced no task result")
    return states, info, completed_steps


def render_states(env, annotator, states, footer, output, fps):
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-threads", "4", "-movflags", "+faststart", str(output),
    ]
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[-FOOTER_HEIGHT:] = footer
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index, (joints, cubes) in enumerate(states):
            for side, q, cube in zip(env.sides, joints, cubes, strict=True):
                arm = env.arms[side]
                indices = env.indices[side]
                arm.set_dof_positions(q, dof_indices=indices)
                arm.set_dof_velocities(np.zeros_like(q), dof_indices=indices)
                arm.set_dof_position_targets(q, dof_indices=indices)
                env.cubes[side].set_world_poses(
                    positions=[cube[:3]], orientations=[cube[3:]])
                env.cubes[side].set_velocities(
                    linear_velocities=[[0.0, 0.0, 0.0]],
                    angular_velocities=[[0.0, 0.0, 0.0]])
            SimulationManager.step(steps=1)
            RenderingManager.render()
            rgb = np.asarray(annotator.get_data())
            if rgb.dtype != np.uint8 or rgb.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(
                    f"Expected a native {WIDTH}x{HEIGHT} RGB frame, got {rgb.shape}")
            frame[:-FOOTER_HEIGHT] = rgb[:-FOOTER_HEIGHT, :, :3]
            encoder.stdin.write(memoryview(frame).cast("B"))
            if index and index % 100 == 0:
                print(f"Rendered {index}/{len(states) - 1} steps", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the state replay")
    print(f"Encoder finished: {output.stat().st_size} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", required=True, choices=("sort",))
    parser.add_argument("--task-label", required=True)
    parser.add_argument("--controller-label", required=True)
    parser.add_argument("--expect", required=True, choices=("success", "timeout"))
    parser.add_argument("--expert", action="store_true",
                        help="Run the deterministic expert live instead of replaying recorded actions")
    args = parser.parse_args()
    if args.output.suffix != ".mp4" or args.output.exists():
        parser.error("Choose a new MP4 output path")
    recorded_states = None
    with np.load(args.trajectory, allow_pickle=False) as data:
        actions, seed, fps = data["action"], int(data["seed"]), int(data["fps"])
        if not args.expert and "replay_joints" in data:
            joints, cubes = data["replay_joints"], data["replay_cubes"]
            if (joints.shape != (len(actions) + 1, 2, 8) or cubes.shape != (len(actions) + 1, 2, 7)
                    or not np.isfinite(joints).all() or not np.isfinite(cubes).all()
                    or str(data["task"]) != args.task or str(data["error"])
                    or str(data["reason"]) != args.expect or bool(data["success"]) != (args.expect == "success")):
                parser.error("Recorded poses do not match the expected task outcome")
            recorded_states = list(zip(joints, cubes, strict=True))
    if (actions.ndim != 2 or actions.shape[1] != 14 or not len(actions)
            or not np.isfinite(actions).all() or fps != 20):
        parser.error("Expected a full 20 Hz trajectory of finite 14D actions")
    if args.expert:
        actions = None

    from isaacsim import SimulationApp
    app = SimulationApp({
        "headless": True, "disable_viewport_updates": True, "limit_cpu_threads": 4,
        "renderer": "RaytracedLighting", "anti_aliasing": 2, "multi_gpu": False,
        "width": 640, "height": 480,
    })
    env = render_product = annotator = None
    try:
        import omni.replicator.core as rep
        from isaacsim.core.rendering_manager import RenderingManager
        from pxr import Gf, UsdGeom
        from isaac_env import DualRM65Env
        from expert import SortingExpert

        env = DualRM65Env(app, rgb=False, task=args.task)
        if recorded_states is not None:
            env.reset(seed)
            states, reason, completed_steps = recorded_states, args.expect, len(actions)
        else:
            controller = SortingExpert(env) if args.expert else None
            states, info, completed_steps = capture_control_states(
                env, actions=actions, controller=controller, seed=seed)
            if info.reason != args.expect:
                raise RuntimeError(f"Control rollout result {info!r} did not match {args.expect}")
            reason = info.reason

        camera = UsdGeom.Camera.Define(env.stage, "/World/DemoCamera")
        camera.CreateFocalLengthAttr(24)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20))
        view = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.10, -1.52, 2.30), Gf.Vec3d(0, 0.065, 0.90),
            Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
        render_product = rep.create.render_product(str(camera.GetPath()), (WIDTH, HEIGHT))
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(render_product)
        for _ in range(4):
            RenderingManager.render()

        args.output.parent.mkdir(parents=True, exist_ok=True)
        footer = make_footer(args.task_label, args.controller_label, fps)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            temporary_video = Path(temp) / args.output.name
            render_states(env, annotator, states, footer, temporary_video, fps)
            temporary_video.replace(args.output)
        print(json.dumps({"output": str(args.output), "seed": seed,
                          "steps": completed_steps, "reason": reason,
                          "objects": {side: obj.position for side, obj in env.snapshot().items()}}),
              flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if annotator is not None:
            annotator.detach(render_product)
        if render_product is not None:
            render_product.destroy()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
