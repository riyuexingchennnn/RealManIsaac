"""Joint waypoints for collecting contact-driven demonstrations; no object pose writes."""
import numpy as np

from cooperative_tasks import HANDLES, SPECS


class CooperativeExpert:
    def __init__(self, env):
        self.env = env
        self.phase = 0
        self.waypoints = []
        self.wait = 0
        task = env.task_name
        objects = env.measured()
        body = objects["body"][0]
        h, z = HANDLES[task]
        lift = .092
        hover = .105
        grip_z = z + .026
        goal = np.r_[SPECS[task][3], body[2]]
        center = np.array([0., .025, body[2] + lift])
        left, right = -h, h
        def tip(p, x, dz=0):
            return np.asarray(p) + [x, 0, grip_z + dz]
        def waypoint(left_target=None, right_target=None, opening=(1., 1.)):
            self.waypoints.append((left_target, right_target, opening))
        home_l = env.kin.forward(env.home["left"])[:3, 3] + env.base_positions["left"]
        home_r = env.kin.forward(env.home["right"])[:3, 3] + env.base_positions["right"]
        if task == "air_handoff":
            waypoint(tip(body, left, hover))
            waypoint(tip(body, left))
            waypoint(opening=(0, 1))
            waypoint(tip(body, left, lift), opening=(0, 1))
            waypoint(tip(center, left), tip(center, right, .083), (0, 1))
            waypoint(right_target=tip(center, right), opening=(0, 1))
            waypoint(opening=(0, 0))
            waypoint(opening=(1, 0))
            waypoint(tip(center, left, .075), opening=(1, 0))
            waypoint(home_l, opening=(1, 0))
            waypoint(right_target=tip(goal, right, lift), opening=(1, 0))
            waypoint(right_target=tip(goal, right, .001), opening=(1, 0))
            waypoint()
            waypoint(right_target=tip(goal, right, hover))
            waypoint(right_target=home_r)
        elif task == "tray_carry":
            for p, dz, opening in [(body, hover, 1), (body, 0, 1), (body, 0, 0),
                                   (body, lift, 0), (goal, lift, 0), (goal, .001, 0),
                                   (goal, .001, 1), (goal, hover, 1)]:
                waypoint(tip(p, left, dz), tip(p, right, dz), (opening, opening))
        else:
            cube = objects["cube"][0]
            pick = cube + [0, 0, .028]
            waypoint(tip(body, left, hover), pick + [0, 0, hover])
            waypoint(tip(body, left), pick)
            waypoint(opening=(0, 0))
            waypoint(tip(body, left, lift), pick + [0, 0, .17], (0, 0))
            waypoint(right_target=body + [0, 0, .187], opening=(0, 0))
            waypoint(right_target=body + [0, 0, lift + .055], opening=(0, 0))
            waypoint(opening=(0, 1))
            waypoint(right_target=body + [0, 0, .20], opening=(0, 1))
            waypoint(right_target=home_r, opening=(0, 1))
            waypoint(tip(body, left, .001), opening=(0, 1))
            waypoint()
            waypoint(tip(body, left, hover))
            waypoint(home_l)
        self.previous = {s: env.home[s].copy() for s in env.sides}

    def action(self):
        if self.phase >= len(self.waypoints):
            return self.env.last_action.copy()
        env = self.env
        left_target, right_target, opening = self.waypoints[self.phase]
        positions = (left_target, right_target)
        reached = True
        for side, target in zip(env.sides, positions):
            if target is None:
                continue
            current = env.tcp(side)
            delta = target-current
            distance = np.linalg.norm(delta)
            reached &= distance < .005
            intermediate = current + delta * min(1., .018/max(distance, 1e-9))
            self.previous[side] = env.solve(side, intermediate, self.previous[side])
        out = np.concatenate([np.r_[self.previous[s], g] for s, g in zip(env.sides, opening)])
        self.wait = self.wait + 1 if reached else 0
        if self.wait >= 2:
            self.phase += 1
            self.wait = 0
        return out
