"""Simulator-independent dual-arm sorting task; SI units, world Z up."""
from dataclasses import dataclass
import math
import random
from typing import Mapping

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class TaskSpec:
    instruction: str
    expert: str
    goal_layout: str
    timeout_s: float
    transfer_height: float
    initial_distribution: str
    allowed_actions: str
    success_criteria: str
    failure_criteria: str


@dataclass(frozen=True)
class Goal:
    center: Vec3
    half_extents: Vec3

    def __post_init__(self):
        if len(self.center) != 3 or len(self.half_extents) != 3:
            raise ValueError("Goal requires three-dimensional coordinates")
        if not all(math.isfinite(v) for v in (*self.center, *self.half_extents)):
            raise ValueError("Goal values must be finite")
        if any(v <= 0 for v in self.half_extents):
            raise ValueError("Goal half extents must be positive")

    def contains(self, position: Vec3, object_half_extents: Vec3) -> bool:
        return all(abs(p - c) + h <= g for p, c, h, g in
                   zip(position, self.center, object_half_extents, self.half_extents))


@dataclass(frozen=True)
class ObjectSnapshot:
    position: Vec3
    half_extents: Vec3  # World AABB half extents, including rotation.
    linear_velocity: Vec3
    angular_velocity: Vec3
    tcp_distance: float
    gripper_open: bool
    gripper_pinched: bool = False

    def __post_init__(self):
        vectors = (self.position, self.half_extents, self.linear_velocity, self.angular_velocity)
        if any(len(v) != 3 for v in vectors):
            raise ValueError("Snapshots require three-dimensional vectors")
        if not all(math.isfinite(x) for v in vectors for x in v):
            raise ValueError("Snapshot values must be finite")
        if any(v <= 0 for v in self.half_extents):
            raise ValueError("Object half extents must be positive")
        if not math.isfinite(self.tcp_distance) or self.tcp_distance < 0:
            raise ValueError("TCP distance must be finite and nonnegative")


@dataclass(frozen=True)
class TaskResult:
    success: bool
    terminated: bool
    truncated: bool
    reason: str
    elapsed_s: float


class SortEvaluator:
    """Call once per control step, after physics; reset between episodes."""

    def __init__(self, goals: Mapping[str, Goal], *, table_top_z: float,
                 timeout_s: float = 30.0, stable_s: float = 0.5,
                 lift_clearance: float = 0.05, release_distance: float = 0.08,
                 linear_speed_limit: float = 0.02, angular_speed_limit: float = 0.2):
        if len(goals) != 2:
            raise ValueError("Dual sorting requires exactly two named objects")
        values = (timeout_s, stable_s, lift_clearance, release_distance,
                  linear_speed_limit, angular_speed_limit)
        if not math.isfinite(table_top_z) or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Task thresholds must be finite and positive")
        self.goals = dict(goals)
        self.table_top_z = table_top_z
        (self.timeout_s, self.stable_s, self.lift_clearance, self.release_distance,
         self.linear_speed_limit, self.angular_speed_limit) = values
        self.reset()

    def reset(self):
        self.elapsed_s = 0.0
        self.stable_elapsed_s = 0.0
        self.lifted = {name: False for name in self.goals}
        self.final_result = None
        self.lift_times = {}

    def update(self, objects: Mapping[str, ObjectSnapshot], dt: float, *, success_allowed=True) -> TaskResult:
        if self.final_result is not None:
            return self.final_result
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if set(objects) != set(self.goals):
            raise ValueError("Object IDs must match goal IDs exactly")
        self.elapsed_s += dt
        for name, obj in objects.items():
            bottom = obj.position[2] - obj.half_extents[2]
            if (not self.lifted[name] and obj.gripper_pinched and obj.tcp_distance <= .05
                    and bottom >= self.table_top_z + self.lift_clearance):
                self.lifted[name] = True
                self.lift_times[name] = self.elapsed_s
        dropped = any(o.position[2] + o.half_extents[2] < self.table_top_z - 0.05
                      for o in objects.values())
        stable = success_allowed and all(
            self.lifted[name]
            and self.goals[name].contains(o.position, o.half_extents)
            and math.sqrt(sum(v * v for v in o.linear_velocity)) <= self.linear_speed_limit
            and math.sqrt(sum(v * v for v in o.angular_velocity)) <= self.angular_speed_limit
            and o.gripper_open and o.tcp_distance >= self.release_distance
            for name, o in objects.items()
        )
        self.stable_elapsed_s = self.stable_elapsed_s + dt if stable else 0.0
        # A terminal step beyond the time budget may not introduce a new success.
        success = (not dropped and self.elapsed_s <= self.timeout_s + 1e-9
                   and self.stable_elapsed_s + 1e-9 >= self.stable_s)
        timeout = self.elapsed_s + 1e-9 >= self.timeout_s and not success and not dropped
        reason = "success" if success else "object_dropped" if dropped else "timeout" if timeout else "running"
        result = TaskResult(success, success or dropped, timeout, reason, self.elapsed_s)
        if result.terminated or result.truncated:
            self.final_result = result
        return result


def sample_positions(seed: int, regions: Mapping[str, tuple[Vec3, Vec3]], *,
                     min_center_distance: float = 0.10, max_attempts: int = 100) -> dict[str, Vec3]:
    """Deterministic center sampling; adapter must separately validate reachability."""
    if not math.isfinite(min_center_distance) or min_center_distance < 0 or max_attempts < 1:
        raise ValueError("Invalid separation or retry limit")
    for low, high in regions.values():
        if len(low) != 3 or len(high) != 3:
            raise ValueError("Sampling bounds must be three-dimensional")
        if not all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(low, high)):
            raise ValueError("Sampling bounds must be finite and ordered")
    rng = random.Random(seed)
    result = {}
    for name in sorted(regions):
        low, high = regions[name]
        for _ in range(max_attempts):
            position = tuple(rng.uniform(a, b) for a, b in zip(low, high))
            if all(math.dist(position, other) >= min_center_distance for other in result.values()):
                result[name] = position
                break
        else:
            raise ValueError(f"Cannot sample separated object {name}; check reset regions")
    return result
