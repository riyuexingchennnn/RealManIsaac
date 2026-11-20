"""URDF FK and bounded numerical IK for the actual official RM65 chain."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class URDFKinematics:
    def __init__(self, path: Path, tip="teaching_tcp"):
        root = ET.parse(path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain = []
        while tip in by_child:
            joint = by_child[tip]
            chain.insert(0, joint)
            tip = joint.find("parent").get("link")
        self.chain = []
        self.names, lower, upper = [], [], []
        for joint in chain:
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            movable = joint.get("type") != "fixed"
            axis = joint.find("axis")
            axis = np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" ")
            if movable:
                self.names.append(joint.get("name"))
                limits = joint.find("limit")
                lower.append(float(limits.get("lower")))
                upper.append(float(limits.get("upper")))
            self.chain.append((transform, axis, movable))
        self.lower, self.upper = np.array(lower), np.array(upper)
        if len(self.names) != 6:
            raise ValueError(f"Expected six arm DOFs to TCP, got {self.names}")

    def forward(self, q):
        result, index = np.eye(4), 0
        for transform, axis, movable in self.chain:
            result = result @ transform
            if movable:
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(axis*q[index]).as_matrix()
                result = result @ rotation
                index += 1
        return result

    def inverse(self, target, initial=None, *, seed=0):
        target = np.asarray(target, dtype=float)
        def residual(q):
            pose = self.forward(q)
            return np.r_[pose[:3, 3] - target[:3, 3],
                         0.15 * Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()]
        starts = [np.clip(initial, self.lower + 1e-6, self.upper - 1e-6)] if initial is not None else []
        heading = np.arctan2(target[1, 3], target[0, 3]) - np.pi
        # Prefer the non-flipped wrist branch; q4 near +/-pi folds the wrist
        # into neighboring links for this official collision geometry.
        starts.append(np.clip([heading, 0.5, 1.0, 0, 1.0, heading], self.lower, self.upper))
        rng = np.random.default_rng(seed)
        starts.extend(rng.uniform(self.lower, self.upper) for _ in range(12))
        best = None
        for start in starts:
            solution = least_squares(residual, start, bounds=(self.lower, self.upper), max_nfev=250)
            error = residual(solution.x)
            if best is None or np.linalg.norm(error) < best[0]:
                best = (np.linalg.norm(error), solution.x)
            pose = self.forward(solution.x)
            distance = np.linalg.norm(pose[:3, 3] - target[:3, 3])
            angle = np.linalg.norm(Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec())
            if distance < 0.003 and angle < 0.01:
                return solution.x
        raise RuntimeError(f"IK failed: best weighted residual={best[0]:.5f}; target={target[:3, 3]}")


def downward_pose(position):
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1, -1, -1])
    pose[:3, 3] = position
    return pose
