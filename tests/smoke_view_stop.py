"""Isaac integration regression: timeline Stop must preserve inspection poses."""
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "disable_viewport_updates": True,
                         "width": 640, "height": 480, "limit_cpu_threads": 4})
    env = None
    try:
        import numpy as np
        import omni.timeline
        from pxr import UsdGeom
        from isaac_env import DualRM65Env
        from inspection_state import InspectionPose
        from isaacsim.core.rendering_manager import RenderingManager

        env = DualRM65Env(app, rgb=False)
        timeline = omni.timeline.get_timeline_interface()
        env.reset(0)
        snapshot = InspectionPose(env.stage)
        world_before = {path: np.array(UsdGeom.Xformable(env.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0))
                        for path in snapshot.transforms}
        for cycle in range(2):
            timeline.stop()
            RenderingManager.render()
            snapshot.restore()
            RenderingManager.render()
            error = max(float(np.max(np.abs(np.array(UsdGeom.Xformable(env.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0))-matrix)))
                        for path, matrix in world_before.items())
            if error > 1e-5:
                raise AssertionError(f"Stop changed the inspection pose: max matrix error={error}")
            print(f"PASS: Stop cycle {cycle+1}, {len(world_before)} rigid bodies, max error={error:.8f}", flush=True)
            timeline.play()
            RenderingManager.render()
            snapshot.restore()
            for _ in range(5):
                RenderingManager.render()
            error = max(float(np.max(np.abs(np.array(UsdGeom.Xformable(env.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0))-matrix)))
                        for path, matrix in world_before.items())
            if error > 1e-5:
                raise AssertionError(f"Play changed the static inspection pose: {error}")
            print(f"PASS: Play cycle {cycle+1}, static pose error={error:.8f}", flush=True)
        print("PASS: static inspection after repeated Stop/Play", flush=True)
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
