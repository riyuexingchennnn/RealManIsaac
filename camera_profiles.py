"""Native RGB camera settings shared by collection, training, and evaluation."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CameraProfile:
    size: int
    focal_length: float
    position: tuple[float, float, float]
    target: tuple[float, float, float]

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return self.size, self.size, 3


DEFAULT_CAMERA_PROFILE = "sort_rig"
HEAD_POSITION = (0, -.68, 1.61)
HEAD_TARGET = (0, .075, .845)
WRIST_SIZE = (128, 96)
WRIST_KEYS = ("left_wrist", "right_wrist")

CLOSE_OVERHEAD = CameraProfile(256, 26, (0, .34, 1.62), (0, .10, .82))
CAMERA_PROFILES = {
    DEFAULT_CAMERA_PROFILE: CameraProfile(128, 21, HEAD_POSITION, HEAD_TARGET),
    "course": CameraProfile(128, 18, (0, -.15, 1.80), (0, .08, .82)),
    "close_overhead": CLOSE_OVERHEAD,
    "close_overhead_512": replace(CLOSE_OVERHEAD, size=512),
}


def camera_profile_for_image(shape: tuple[int, int, int]) -> str:
    for name, camera in CAMERA_PROFILES.items():
        if name == DEFAULT_CAMERA_PROFILE:
            continue
        if camera.image_shape == tuple(shape):
            return name
    raise ValueError(f"Unsupported RM65 camera image shape {shape}")
