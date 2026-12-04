"""Geometry and ordered success conditions for the three cooperative RM65 tasks (metres)."""
from dataclasses import dataclass, field

import numpy as np

from task_core import TaskResult, TaskSpec


SPECS = {
    "air_handoff": (
        "Pass the red block from the left gripper to the right gripper in the air, then set it on the green pad.",
        "Left lift, simultaneous airborne hold, right-only airborne hold, release on the pad.",
        (-.14, .015, .808), (.13, .12), 32,
    ),
    "tray_carry": (
        "Grasp both tray handles, lift the tray together and carry it to the green pad.",
        "Lift both ends, carry with both hands to the pad, then release level.",
        (0., -.005, .806), (0., .145), 24,
    ),
    "hold_fill": (
        "Lift and hold the basket with the left arm, put the blue block inside with the right arm, then lower the basket.",
        "Keep the basket aloft while the right hand releases its lifted cube inside, then set both down.",
        (-.005, .05, .806), (-.005, .05), 32,
    ),
}
TASKS = {name: TaskSpec(instr, "cooperative", name, limit, .975,
                        "Initial body xy perturbed independently within ±8 mm; hold_fill also samples cube xy.",
                        "Two 6-DOF joint targets and two gripper openings.", criterion,
                        "Object falls below the tabletop or the episode times out.")
         for name, (instr, criterion, _, _, limit) in SPECS.items()}
HANDLES = {"air_handoff": (.063, .023), "tray_carry": (.158, .031), "hold_fill": (.114, .033)}
TABLE = .8


def sample_layout(task, seed, outer=False):
    rng = np.random.default_rng(seed)
    def jitter():
        return (rng.uniform(.014, .022, 2) * rng.choice([-1, 1], 2)
                if outer else rng.uniform(-.008, .008, 2))
    primary = np.array(SPECS[task][2])
    primary[:2] += jitter()
    layout = {"body": primary}
    if task == "hold_fill":
        layout["cube"] = np.r_[np.array([.15, .025]) + jitter(), .816]
    return layout


@dataclass
class Progress:
    task: str
    events: dict = field(default_factory=dict)
    ticks: int = 0
    stable_ticks: int = 0
    airborne_broken: bool = False

    def mark(self, name, condition, previous=None):
        if condition and (previous is None or previous in self.events):
            self.events.setdefault(name, self.ticks)

    def update(self, *, body, rotation, velocity, angular, tcp, fingers, cube=None,
               cube_rotation=None, cube_velocity=None, cube_angular=None):
        self.ticks += 1
        h, z = HANDLES[self.task]
        handles = [body + rotation @ [sign*h, 0, z] for sign in (-1, 1)]
        # Actual finger separation must reflect a pinched tab as well as a nearby TCP.
        def grasp(side, point):
            return (np.max(fingers[side]) < .023 and np.min(fingers[side]) > .003
                    and np.linalg.norm(tcp[side] - (point + [0, 0, .019])) < .034)
        left, right = (grasp(i, p) for i, p in enumerate(handles))
        opened = np.min(fingers, axis=1) > .024
        level = rotation[2, 2] > .965
        up = body[2] > TABLE + .055
        at_pad = np.max(np.abs(body[:2] - SPECS[self.task][3])) < .028
        settled = (level and abs(body[2] - SPECS[self.task][2][2]) < .012
                   and np.linalg.norm(velocity) < .025 and np.linalg.norm(angular) < .35)
        if self.task == "air_handoff":
            self.mark("left_lift", left and up)
            if not up and "left_lift" in self.events and "right_received" not in self.events:
                self.airborne_broken = True
            self.mark("dual_air_grasp", up and left and right and not self.airborne_broken, "left_lift")
            self.mark("right_received", up and right and opened[0] and not self.airborne_broken, "dual_air_grasp")
            complete = "right_received" in self.events and at_pad
        elif self.task == "tray_carry":
            self.mark("both_lift", left and right and level and up)
            self.mark("both_carried", left and right and up and level and at_pad, "both_lift")
            complete = "both_carried" in self.events and at_pad
        else:
            local = rotation.T @ (cube - body)
            extent = np.abs(rotation.T @ cube_rotation) @ np.full(3, .015)
            inside = (np.all(np.abs(local[:2]) + extent[:2] <= [.06, .052])
                      and .003 <= local[2] - extent[2] <= .016 and local[2] + extent[2] <= .06)
            self.mark("basket_held", left and up and level)
            self.mark("cube_lifted", grasp(1, cube) and cube[2] > TABLE + .07)
            self.mark("filled_aloft", left and up and level and inside and opened[1]
                      and "cube_lifted" in self.events, "basket_held")
            complete = ("filled_aloft" in self.events and inside and at_pad
                        and np.linalg.norm(cube_velocity) < .025 and np.linalg.norm(cube_angular) < .35)
        retreat = all(np.linalg.norm(t - p) > .065 for t, p in zip(tcp, handles))
        self.stable_ticks = self.stable_ticks + 1 if complete and settled and opened.all() and retreat else 0
        success = self.stable_ticks >= 10
        dropped = body[2] < TABLE - .04 or (cube is not None and cube[2] < TABLE - .04)
        timeout = self.ticks >= TASKS[self.task].timeout_s * 20 and not (dropped or success)
        reason = "success" if success else "object_dropped" if dropped else "timeout" if timeout else "running"
        return TaskResult(bool(success), bool(success or dropped), bool(timeout), reason, self.ticks / 20)
