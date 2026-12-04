"""Sequential dual-arm pick/place baseline using measured object poses and IK.

This is a script baseline, NOT a collision-free motion planner. Actual physical
rollout is required to validate trajectories and contacts.
"""
import numpy as np


class SortingExpert:
    def __init__(self, env):
        self.env = env
        self.side_index = 0
        self.phase = 0
        self.phase_time = 0.0
        self.target_q = None
        self.target_position = None
        self.hold_q = None
        self.reached_time = 0.0
        self.failure = None

    def action(self):
        env = self.env
        output = env.last_action.copy()
        if self.side_index >= 2:
            return output
        side = env.sides[self.side_index]
        i = self.side_index * 7
        if self.target_q is None:
            position = np.array(env.snapshot()[side].position)
            goal = env.goal_positions[side]
            if self.phase == 0:  # above object
                target = np.r_[position[:2], env.task_spec.transfer_height]
            elif self.phase in (1, 2):  # descend / close
                target = position + [0, 0, 0.03]
            elif self.phase == 3:  # lift
                target = np.r_[position[:2], env.task_spec.transfer_height]
            elif self.phase == 4:  # above goal
                target = np.r_[goal[:2], env.task_spec.transfer_height]
            elif self.phase in (5, 6):  # place / release
                target = goal + [0, 0, 0.03]
            else:  # retreat
                target = np.r_[goal[:2], env.task_spec.transfer_height]
            try:
                # Closing/opening must hold the previous pose, not chase a cube
                # displaced by incidental finger contact during descent.
                self.target_q = (self.hold_q.copy() if self.phase in (2, 6)
                                 else env.solve(side, target, env._q(side)[:6]))
                if self.phase not in (2, 6):
                    self.target_position = target.copy()
                print(f"EXPERT: {side} phase={self.phase} target={np.round(target, 4).tolist()}", flush=True)
            except RuntimeError as exc:
                self.failure = str(exc)
                raise
        if self.phase in (0, 1, 3, 4, 5, 7):
            # Follow short Cartesian segments instead of sweeping fingers along
            # a joint-space arc through the block during the final descent.
            current = env.tcp(side)
            delta = self.target_position-current
            distance = np.linalg.norm(delta)
            waypoint = current + delta*min(1.0, 0.006/max(distance, 1e-9))
            self.target_q = env.solve(side, waypoint, env._q(side)[:6])
        output[i:i+6] = self.target_q
        output[i+6] = 0.0 if self.phase in (2, 3, 4, 5) else 1.0
        self.phase_time += env.dt
        reached = (np.max(np.abs(env._q(side)[:6] - self.target_q)) < 0.025
                   and np.linalg.norm(env.tcp(side)-self.target_position) < 0.006)
        self.reached_time = self.reached_time + env.dt if reached else 0.0
        dwell = 0.8 if self.phase in (2, 6) else 0.2
        if self.reached_time >= dwell:
            if self.phase == 2:
                print(f"EXPERT: closed {side}: tcp={env.tcp(side).round(4).tolist()}, "
                      f"cube={env.snapshot()[side].position}, fingers={env._q(side)[6:].round(4).tolist()}", flush=True)
            if self.phase == 3 and not env.evaluator.lifted[side]:
                raise RuntimeError(f"Physical grasp failed for {side}; object was not lifted")
            self.phase += 1
            self.hold_q = self.target_q.copy()
            self.phase_time = 0.0
            self.reached_time = 0.0
            self.target_q = None
            if self.phase > 7:
                self.phase = 0
                self.side_index += 1
        elif self.phase_time > 6:
            raise RuntimeError(f"Expert tracking timeout: {side}, phase={self.phase}; "
                               f"q={env._q(side)[:6].round(3).tolist()}; "
                               f"target={self.target_q.round(3).tolist()}; tcp={env.tcp(side).round(4).tolist()}")
        return output
