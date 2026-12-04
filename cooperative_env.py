"""PhysX cooperative objects and synchronous head / wrist RGB on the original RM65 pair."""
import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaac_env import DualRM65Env, array, make_box
from rig_cameras import attach_rig
from cooperative_tasks import HANDLES, Progress, SPECS, sample_layout


class CooperativeEnv(DualRM65Env):
    def _build_objects(self):
        task = self.task_name
        color = (.75, .11, .085) if task == "air_handoff" else (.12, .37, .55)
        root = "/World/Workpiece"
        body = UsdGeom.Xform.Define(self.stage, root)
        body.AddTranslateOp().Set(Gf.Vec3d(*SPECS[task][2]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(.045)
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
        rigid.CreateSolverPositionIterationCountAttr(32)
        rigid.CreateSolverVelocityIterationCountAttr(8)
        def part(name, pos, size):
            make_box(self.stage, root + "/" + name, pos, size, color)
        h, z = HANDLES[task]
        if task == "air_handoff":
            part("Block", (0, 0, 0), (.166, .033, .016))
        else:
            dx, dy = (.108, .055) if task == "tray_carry" else (.064, .056)
            part("Floor", (0, 0, 0), (2*dx, 2*dy, .012))
            for sign, label in [(-1, "A"), (1, "B")]:
                part("End" + label, (sign*(dx-.002), 0, .023), (.004, 2*dy, .046))
                part("Wall" + label, (0, sign*(dy-.002), .023), (2*dx, .004, .046))
        for sign, label in [(-1, "Left"), (1, "Right")]:
            if task == "hold_fill" and sign == 1:
                continue
            if task != "air_handoff":
                part("Bridge" + label, (sign*(h-.027), 0, .004), (.058, .033, .012))
            part("Grip" + label, (sign*h, 0, z), (.025, .034, 2*z))
        self.object_paths = {"body": root}
        if task == "hold_fill":
            self.object_paths["cube"] = "/World/BlueCube"
            make_box(self.stage, self.object_paths["cube"], (.15, .025, .816), (.03,)*3, (.12, .35, .93), .018)
        # Thin visual marker flush with the tabletop; no extra support surface in the air.
        width = {"air_handoff": .23, "tray_carry": .32, "hold_fill": .20}[task]
        pad = make_box(self.stage, "/World/GoalMark", (*SPECS[task][3], .8001),
                       (width, .145, .0002), (.17, .52, .26))
        pad.RemoveAPI(UsdPhysics.CollisionAPI)

    def _build_cameras(self):
        self.feeds = attach_rig(self.stage, self.flange_paths, (384, 240), (192, 144), capture=self.rgb_enabled)

    def observe(self):
        state = np.concatenate([np.r_[q[:6], np.clip(np.mean(q[6:])/.03, 0, 1)]
                                for q in (self._q(s) for s in self.sides)])
        obs = {"observation.state": state.astype("float32"), "task": self.task_description}
        if self.rgb_enabled:
            head, left, right = [np.asarray(feed.get_data())[:, :, :3] for feed, _ in self.feeds]
            obs["observation.images.rig"] = np.vstack((head, np.hstack((left, right)))).copy()
        return obs

    def reset(self, seed, *, distribution="nominal"):
        self.done = False
        self.progress = Progress(self.task_name)
        for name, p in sample_layout(self.task_name, seed, distribution == "outer").items():
            self.cubes[name].set_world_poses(positions=[p], orientations=[[1, 0, 0, 0]])
            self.cubes[name].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        for side in self.sides:
            q = np.r_[self.home[side], .03, .03]
            arm, idx = self.arms[side], self.indices[side]
            arm.set_dof_positions(q, dof_indices=idx)
            arm.set_dof_velocities([0.], dof_indices=idx)
            arm.set_dof_position_targets(q, dof_indices=idx)
        self.last_action = np.concatenate([np.r_[self.home[s], 1.] for s in self.sides])
        SimulationManager.step(steps=48)
        if self.rgb_enabled:
            for _ in range(3):
                RenderingManager.render()
        return self.observe()

    def measured(self):
        data = {}
        for key, obj in self.cubes.items():
            pos, quat = obj.get_world_poses()
            quat = array(quat)[0]
            linear, angular = obj.get_velocities()
            data[key] = (array(pos)[0], Rotation.from_quat(np.roll(quat, -1)).as_matrix(),
                         array(linear)[0], array(angular)[0])
        return data

    def tick(self, action, render):
        self.apply_joint_targets(action)
        SimulationManager.step(steps=self.substeps)
        if render and self.rgb_enabled:
            RenderingManager.render()
        objects = self.measured()
        pos, rot, vel, ang = objects["body"]
        cube, crot, cv, ca = objects.get("cube", (None,)*4)
        tcp = [self.tcp(s) for s in self.sides]
        fingers = np.stack([self._q(s)[6:] for s in self.sides])
        result = self.progress.update(body=pos, rotation=rot, velocity=vel, angular=ang, tcp=tcp,
                                      fingers=fingers, cube=cube, cube_rotation=crot,
                                      cube_velocity=cv, cube_angular=ca)
        self.done = result.terminated or result.truncated
        return result

    def close(self):
        for feed, product in getattr(self, "feeds", []):
            feed.detach(product)
        super().close()
