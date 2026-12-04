"""Isaac-side plugin for local policy inference in a separate LeRobot process."""
import base64
import json
import os
import urllib.request
import numpy as np


class RemotePolicy:
    def __init__(self, env):
        self.url = os.environ.get("REALMAN_POLICY_URL", "http://127.0.0.1:8765").rstrip("/")
        self.seed = None

    def set_episode_seed(self, seed):
        self.seed = seed

    def reset(self):
        self.request("/reset", {"seed": self.seed})

    def request(self, endpoint, body):
        request = urllib.request.Request(self.url+endpoint, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    def action(self, observation):
        key = "observation.images.rig" if "observation.images.rig" in observation else "observation.images.overhead"
        image = observation[key]
        result = self.request("/act", {"state": observation["observation.state"].tolist(),
            "image": base64.b64encode(image.tobytes()).decode("ascii"),
            "task": observation.get("task", "")})
        return np.asarray(result["action"], dtype=np.float32)


def create(env):
    return RemotePolicy(env)
