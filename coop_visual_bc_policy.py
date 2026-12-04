"""Task-specific version of the sorting visual BC with a synchronized bimanual plan."""
import numpy as np

from visual_bc_policy import color_center

# Rectangles refer to the three panels in the 192-square camera montage.
# In the filling task, the blue basket and the separate blue cube need separate crops.
CROPS = {
    "air_handoff": [(45, 90, 35, 150), (125, 192, 10, 96), (125, 192, 96, 182)],
    "tray_carry": [(40, 100, 45, 145), (130, 192, 15, 96), (130, 192, 96, 178)],
    "hold_fill": [(42, 91, 55, 115), (45, 92, 116, 147), (128, 192, 28, 96),
                  (128, 192, 96, 121), (132, 192, 122, 158)],
}
GRIPPERS = [6, 13]
JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def features(rgb, task):
    if rgb.shape != (384, 384, 3):
        raise ValueError("Expected the native 384-square three-camera montage")
    image = rgb.reshape(192, 2, 192, 2, 3).mean(axis=(1, 3))
    channel = 0 if task == "air_handoff" else 2
    return np.concatenate([color_center(image[y0:y1, x0:x1], channel)
                           for y0, y1, x0, x1 in CROPS[task]])


class CooperativeVisualBC:
    def __init__(self, checkpoint, task):
        with np.load(checkpoint, allow_pickle=False) as archive:
            if str(archive["task"]) != task:
                raise ValueError("Checkpoint and task disagree")
            self.task = task
            self.center = archive["center"]
            self.weights = archive["weights"]
            self.transitions = set(np.cumsum(archive["lengths"])[:-1])
        self.reset()

    def reset(self):
        self.plan = None
        self.index = 0
        self.waited = 0

    def action(self, obs):
        state = obs["observation.state"]
        if self.plan is None:
            x = features(obs["observation.images.rig"], self.task)
            self.plan = np.einsum("i,ijk->jk", np.r_[1., x - self.center], self.weights)
            self.grippers = state[GRIPPERS].copy()
        target = self.plan[self.index].copy()
        arrived = np.max(np.abs(state[JOINTS] - target[JOINTS])) < .04
        if self.index in self.transitions and not arrived and self.waited < 3:
            self.waited += 1
        else:
            self.grippers = np.clip(target[GRIPPERS], 0., 1.)
            self.index = min(self.index + 1, len(self.plan) - 1)
            self.waited = 0
        target[GRIPPERS] = self.grippers
        return target
