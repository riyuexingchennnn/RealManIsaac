"""Isaac Sim 6.x runtime. Import ONLY after creating SimulationApp."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema
import omni.timeline
import omni.usd
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from kinematics import URDFKinematics, downward_pose
from prepare_robot import ROOT
from advanced_tasks import get_task_spec
from task_core import Goal, ObjectSnapshot, SortEvaluator, sample_positions


def array(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def make_box(stage, path, position, size, color, mass=None):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(box)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    box.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    material = UsdShade.Material.Define(stage, path+"_VisualMaterial")
    shader = UsdShade.Shader.Define(stage, path+"_VisualShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(material)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        UsdPhysics.MassAPI.Apply(box.GetPrim()).CreateMassAttr(mass)
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(box.GetPrim())
        rigid.CreateSolverPositionIterationCountAttr(16)
        rigid.CreateSolverVelocityIterationCountAttr(4)
    return box.GetPrim()


class DualRM65Env:
    dt = 1 / 20
    substeps = 6
    sides = ("left", "right")
    base_positions = {"left": np.array([-0.36, -0.10, 0.80]),
                      "right": np.array([0.36, -0.10, 0.80])}
    goal_positions = {"left": np.array([-0.10, 0.20, 0.825]),
                      "right": np.array([0.10, 0.20, 0.825])}

    def __init__(self, app, *, rgb=True, task="sort"):
        self.app, self.rgb_enabled = app, rgb
        self.task_name = task
        self.task_spec = get_task_spec(task)
        self.task_description = self.task_spec.instruction
        self.base_positions = {side: position.copy() for side, position in type(self).base_positions.items()}
        if self.task_spec.goal_layout in ("two_depth_cells", "handoff_depth_cells"):
            left_goal_x = 0.05 if self.task_spec.goal_layout == "handoff_depth_cells" else -0.05
            self.goal_positions = {"left": np.array([-0.05, 0.09, 0.825]),
                                   "right": np.array([0.05, 0.19, 0.825])}
            self.goal_positions["left"][0] = left_goal_x
            self.goal_half_extents = (0.04, 0.03, 0.025)
        else:
            self.goal_positions = {side: position.copy() for side, position in type(self).goal_positions.items()}
            self.goal_half_extents = (0.055, 0.06, 0.025)
        urdf = ROOT / "assets/generated/rm65_teaching_gripper.urdf"
        if not urdf.exists():
            raise FileNotFoundError("Run prepare_robot.py first")
        self.kin = URDFKinematics(urdf)
        source_hash = hashlib.sha256(urdf.read_bytes()).hexdigest()
        cache_dir = ROOT / "assets/generated/usd" / source_hash[:12]
        manifest = ROOT / "assets/generated/usd_manifest.json"
        usd = None
        if manifest.is_file():
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            cached_usd = ROOT / cached.get("usd", "")
            if cached.get("urdf_sha256") == source_hash and cached_usd.is_file():
                usd = str(cached_usd)
        if usd is None:
            config = URDFImporterConfig(
                urdf_path=str(urdf), usd_path=str(cache_dir),
                fix_base=True, merge_fixed_joints=True, allow_self_collision=False,
                ros_package_paths=[{"name": "rm_description",
                                    "path": str(ROOT / "assets/vendor/ros2_rm_robot/rm_description")}],
                joint_drive_type="force", joint_target_type="position",
                override_joint_stiffness=600.0, override_joint_damping=35.0)
            usd = URDFImporter(config).import_urdf()
            if not usd or not Path(usd).is_file():
                raise RuntimeError(f"URDF importer did not return a USD file: {usd!r}")
            manifest.write_text(json.dumps({"urdf_sha256": source_hash,
                                            "usd": Path(usd).resolve().relative_to(ROOT).as_posix()},
                                           indent=2) + "\n", encoding="utf-8")
        self.stage = omni.usd.get_context().get_stage()
        print(f"TASK: robot USD ready: {usd}", flush=True)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        world = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(world.GetPrim())
        make_box(self.stage, "/World/Ground", (0, 0, -0.05), (4, 4, 0.1), (0.2, 0.2, 0.2))
        make_box(self.stage, "/World/Table", (0, 0.05, 0.76), (1.3, 1.0, 0.08), (0.55, 0.48, 0.38))
        light = UsdLux.DomeLight.Define(self.stage, "/World/Light")
        light.CreateIntensityAttr(1500)
        self.arm_paths = {}
        self.flange_paths = {}
        for side in self.sides:
            path = f"/World/{side}_rm65"
            prim = UsdGeom.Xform.Define(self.stage, path).GetPrim()
            prim.GetReferences().AddReference(str(usd))
            physics_variants = prim.GetVariantSets().GetVariantSet("Physics")
            if "physics" in physics_variants.GetVariantNames():
                physics_variants.SetVariantSelection("physics")
            UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*self.base_positions[side]))
            roots = []
            for item in Usd.PrimRange(prim):
                if item.HasAPI(UsdPhysics.ArticulationRootAPI):
                    roots.append(str(item.GetPath()))
                    # Official visual STL meshes need refined collision shapes
                    # for reliable intra-arm self-contact. Keep inter-arm and
                    # environment contact enabled in this teaching prototype.
                    PhysxSchema.PhysxArticulationAPI.Apply(item).CreateEnabledSelfCollisionsAttr(False)
                if item.GetName() == "Link6" and item.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.flange_paths[side] = str(item.GetPath())
                if item.IsA(UsdPhysics.FixedJoint):
                    fixed = UsdPhysics.FixedJoint(item)
                    if not fixed.GetBody0Rel().GetTargets() and fixed.GetBody1Rel().GetTargets():
                        fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*self.base_positions[side]))
            if len(roots) != 1:
                raise RuntimeError(f"Expected one articulation root for {side}, found {roots}")
            self.arm_paths[side] = roots[0]
        # Shared tray, with separate cells. Tray top is z=0.81 m.
        depth_layout = self.task_spec.goal_layout in ("two_depth_cells", "handoff_depth_cells")
        tray_center_y = 0.15 if depth_layout else 0.20
        make_box(self.stage, "/World/TrayFloor", (0, tray_center_y, 0.805),
                 (0.36, 0.18, 0.01), (0.25, 0.35, 0.45))
        if depth_layout:
            tray_walls = (
                ("front", (0, 0.245, 0.83), (0.38, 0.01, 0.06)),
                ("back", (0, 0.055, 0.83), (0.38, 0.01, 0.06)),
                ("left", (-0.185, tray_center_y, 0.83), (0.01, 0.18, 0.06)),
                ("right", (0.185, tray_center_y, 0.83), (0.01, 0.18, 0.06)),
                ("divider", (0, 0.125, 0.83), (0.38, 0.01, 0.06)),
            )
        else:
            tray_walls = (
                ("front", (0, 0.295, 0.83), (0.38, 0.01, 0.06)),
                ("back", (0, 0.105, 0.83), (0.38, 0.01, 0.06)),
                ("left", (-0.185, tray_center_y, 0.83), (0.01, 0.18, 0.06)),
                ("right", (0.185, tray_center_y, 0.83), (0.01, 0.18, 0.06)),
                ("divider", (0, tray_center_y, 0.83), (0.01, 0.18, 0.06)),
            )
        for label, pos, size in tray_walls:
            make_box(self.stage, f"/World/Tray_{label}", pos, size, (0.3, 0.4, 0.5))
        for side, color in (("left", (0.8, 0.1, 0.1)), ("right", (0.1, 0.2, 0.8))):
            make_box(self.stage, f"/World/{side}_cube", (0, 0, 1.1), (0.03,)*3, color, 0.025)
        material = UsdShade.Material.Define(self.stage, "/World/ContactMaterial")
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(1.0)
        physics_material.CreateDynamicFrictionAttr(0.8)
        physics_material.CreateRestitutionAttr(0.0)
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
                contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                contact.CreateContactOffsetAttr(0.001)
                contact.CreateRestOffsetAttr(0.0)
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr("convexHull")
        self.rgb = None
        self.render_product = None
        if rgb:
            import omni.replicator.core as rep
            camera = UsdGeom.Camera.Define(self.stage, "/World/Camera")
            camera.CreateFocalLengthAttr(18)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, -0.15, 1.8),
                                        Gf.Vec3d(0, 0.08, 0.82), Gf.Vec3d(0, 1, 0))
            UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
            self.render_product = rep.create.render_product(str(camera.GetPath()), (128, 128))
            self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            self.rgb.attach(self.render_product)
        SimulationManager.setup_simulation(dt=self.dt/self.substeps, device="cpu")
        print("TASK: physics setup complete", flush=True)
        self.arms = {s: Articulation(p) for s, p in self.arm_paths.items()}
        self.cubes = {s: RigidPrim(f"/World/{s}_cube") for s in self.sides}
        self.flanges = {s: RigidPrim(self.flange_paths[s]) for s in self.sides}
        omni.timeline.get_timeline_interface().play()
        self.app.update()
        SimulationManager.step()
        print("TASK: first physics step complete", flush=True)
        self.indices = {}
        for side, arm in self.arms.items():
            names = arm.dof_names
            required = self.kin.names + ["finger_left", "finger_right"]
            if not set(required).issubset(names):
                raise RuntimeError(f"Imported DOFs differ from URDF: {names}")
            self.indices[side] = [names.index(n) for n in required]
            arm.set_dof_gains(stiffnesses=[2000.0], dampings=[80.0], dof_indices=self.indices[side][:6])
            arm.set_dof_gains(stiffnesses=[1200.0], dampings=[30.0], dof_indices=self.indices[side][6:])
            arm.set_dof_max_efforts([20.0], dof_indices=self.indices[side][6:])
        self.evaluator = SortEvaluator({s: Goal(tuple(p), self.goal_half_extents)
                                       for s, p in self.goal_positions.items()},
                                       table_top_z=0.8, timeout_s=self.task_spec.timeout_s)
        self.home = {}
        for s in self.sides:
            self.home[s] = self.solve(s, (-0.2 if s == "left" else 0.2, 0.02, 1.02))
        self.last_action = None
        self.done = False

    def solve(self, side, world_position, initial=None):
        return self.kin.inverse(downward_pose(np.asarray(world_position) - self.base_positions[side]), initial)

    def _q(self, side):
        return array(self.arms[side].get_dof_positions())[0, self.indices[side]]

    def tcp(self, side):
        pos, quat = self.flanges[side].get_world_poses()
        quaternion = array(quat)[0]
        rotation = Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]]).as_matrix()
        return array(pos)[0] + rotation @ np.array([0, 0, 0.08])

    def _advance(self, render=True):
        before = SimulationManager.get_num_physics_steps()
        SimulationManager.step(steps=self.substeps)
        # render() already pumps the app with automatic physics temporarily
        # disabled. An extra app.update() would add two unwanted physics steps.
        RenderingManager.render()
        if not hasattr(self, "_step_check_done"):
            delta = SimulationManager.get_num_physics_steps()-before
            print(f"TASK: physics steps per control={delta}, expected={self.substeps}", flush=True)
            if delta != self.substeps:
                raise RuntimeError("Unexpected automatic physics steps; dataset FPS would be incorrect")
            self._step_check_done = True

    def reset(self, seed=0, *, distribution="nominal"):
        self.seed = seed
        regions = {"left": ((-0.19, 0.015, 0.818), (-0.14, 0.04, 0.818)),
                   "right": ((0.14, 0.015, 0.818), (0.19, 0.04, 0.818))}
        if distribution == "outer":
            regions = {"left": ((-0.20, 0.015, 0.818), (-0.192, 0.04, 0.818)),
                       "right": ((0.192, 0.015, 0.818), (0.20, 0.04, 0.818))}
        positions = sample_positions(seed, regions)
        self.last_action = np.concatenate([np.r_[self.home[s], 1.0] for s in self.sides])
        for s in self.sides:
            q = np.r_[self.home[s], 0.03, 0.03]
            self.arms[s].set_dof_positions(q, dof_indices=self.indices[s])
            self.arms[s].set_dof_velocities([0.0], dof_indices=self.indices[s])
            self.arms[s].set_dof_position_targets(q, dof_indices=self.indices[s])
            self.cubes[s].set_world_poses(positions=[positions[s]], orientations=[[1, 0, 0, 0]])
            self.cubes[s].set_velocities(linear_velocities=[[0, 0, 0]], angular_velocities=[[0, 0, 0]])
        for _ in range(10):
            self._advance()
        for s in self.sides:
            predicted = self.kin.forward(self._q(s)[:6])[:3, 3] + self.base_positions[s]
            error = np.linalg.norm(predicted-self.tcp(s))
            print(f"TASK: {s} FK vs physical TCP error={error:.6f} m", flush=True)
            if error > 0.01:
                raise RuntimeError(f"URDF/USD TCP mismatch: {s}, {error:.4f} m")
        self.evaluator.reset()
        self.handoff_received = False
        self.sync_grasp_times = {}
        self.sync_release_times = {}
        self.done = False
        return self.observe()

    def observe(self):
        state = np.concatenate([np.r_[self._q(s)[:6], np.clip(np.mean(self._q(s)[6:])/0.03, 0, 1)]
                                for s in self.sides])
        observation = {"observation.state": state.astype(np.float32),
                       "task": self.task_description}
        if self.rgb_enabled:
            image = np.asarray(self.rgb.get_data())
            if image.shape[:2] != (128, 128):
                raise RuntimeError(f"Camera not ready: {image.shape}")
            observation["observation.images.overhead"] = image[:, :, :3].astype(np.uint8).copy()
        return observation

    def snapshot(self):
        result = {}
        for s, cube in self.cubes.items():
            pos, quat = cube.get_world_poses()
            position, quaternion = array(pos)[0], array(quat)[0]
            matrix = Rotation.from_quat(np.r_[quaternion[1:], quaternion[0]]).as_matrix()
            half_extents = np.abs(matrix) @ np.full(3, 0.015)
            linear, angular = cube.get_velocities()
            result[s] = ObjectSnapshot(tuple(map(float, position)), tuple(map(float, half_extents)), tuple(map(float, array(linear)[0])),
                                       tuple(map(float, array(angular)[0])), float(np.linalg.norm(self.tcp(s)-position)),
                                       bool(np.min(self._q(s)[6:]) > 0.025))
        return result

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is terminal; call reset before stepping")
        action = np.asarray(action, dtype=float)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Action must be 14 finite values: left q[6],open; right q[6],open")
        applied = action.copy()
        for i, s in enumerate(self.sides):
            desired = np.clip(action[i*7:i*7+6], self.kin.lower, self.kin.upper)
            # Bound commanded joint-target motion to 0.8 rad/s.
            previous = self.last_action[i*7:i*7+6]
            desired = previous + np.clip(desired-previous, -0.8*self.dt, 0.8*self.dt)
            opening = float(np.clip(action[i*7+6], 0, 1))
            applied[i*7:i*7+6], applied[i*7+6] = desired, opening
            self.arms[s].set_dof_position_targets(np.r_[desired, opening*0.03, opening*0.03],
                                                  dof_indices=self.indices[s])
        self.last_action = applied
        self._advance()
        objects = self.snapshot()
        success_allowed = True
        if self.task_name == "sync_sort":
            current_time = self.evaluator.elapsed_s + self.dt
            for index, side in enumerate(self.sides):
                opening = applied[index * 7 + 6]
                if opening <= 0.2:
                    self.sync_grasp_times.setdefault(side, current_time)
                    self.sync_release_times.pop(side, None)
                elif opening >= 0.8 and self.evaluator.lifted[side]:
                    self.sync_release_times.setdefault(side, current_time)
            success_allowed = all(
                len(times) == 2 and max(times.values()) - min(times.values()) <= 0.5
                for times in (self.sync_grasp_times, self.sync_release_times)
            )
        if self.task_name == "handoff_sort" and not self.handoff_received:
            right_closed = np.min(self._q("right")[6:]) < 0.025
            left_open = np.min(self._q("left")[6:]) > 0.025
            right_tcp_distance = np.linalg.norm(self.tcp("right") - np.asarray(objects["left"].position))
            if (self.evaluator.lifted["left"] and right_closed and left_open
                    and right_tcp_distance < 0.05):
                self.handoff_received = True
        if self.task_name == "handoff_sort":
            success_allowed = self.handoff_received
        result = self.evaluator.update(objects, self.dt,
                                       success_allowed=success_allowed)
        self.done = result.terminated or result.truncated
        return self.observe(), float(result.success), result.terminated, result.truncated, result

    def close(self):
        if self.rgb is not None:
            self.rgb.detach(self.render_product)
        omni.timeline.get_timeline_interface().stop()
