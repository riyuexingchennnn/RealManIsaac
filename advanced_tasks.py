"""Task definitions shared by collection, training, evaluation, and reports."""
from dataclasses import dataclass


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


INITIAL_DISTRIBUTION = (
    "Red cube center uniform in x=[-0.19,-0.14], y=[0.015,0.04] m; "
    "blue cube center uniform in x=[0.14,0.19], y=[0.015,0.04] m; both at z=0.818 m."
)

TASKS = {
    "sort": TaskSpec(
        instruction="Place the red block in the left tray cell and the blue block in the right tray cell.",
        expert="sequential", goal_layout="standard", timeout_s=30.0, transfer_height=1.02,
        initial_distribution=INITIAL_DISTRIBUTION,
        allowed_actions="Independent absolute joint targets and normalized gripper openings for both arms.",
        success_criteria="Both cubes are lifted, fully inside their color-matched cells, released, stable for 0.5 s, and both arms retreat.",
        failure_criteria="Dropped cube or 30 s timeout.",
    ),
    "sync_sort": TaskSpec(
        instruction="Synchronize both arms to pick the red and blue blocks and place them in their matching tray cells.",
        expert="synchronized", goal_layout="standard", timeout_s=30.0, transfer_height=1.02,
        initial_distribution=INITIAL_DISTRIBUTION,
        allowed_actions="Both arms move at each control step through the same pick, lift, place, release, and retreat phase.",
        success_criteria="Both cubes satisfy the placement predicate; the two grasp commands and the two release commands must each be within 0.5 s.",
        failure_criteria="Dropped cube, failed lift, phase tracking timeout, or 30 s task timeout.",
    ),
    "central_stage": TaskSpec(
        instruction="Move both blocks into the shared central tray, placing red in the front cell and blue in the rear cell.",
        expert="sequential", goal_layout="two_depth_cells", timeout_s=35.0, transfer_height=0.98,
        initial_distribution=INITIAL_DISTRIBUTION,
        allowed_actions="Both arms use absolute joint targets to carry their local block into separate front and rear cells in the shared central tray.",
        success_criteria="The red cube is fully inside the front cell and the blue cube is fully inside the rear cell, both released and stable for 0.5 s.",
        failure_criteria="Dropped cube, collision that prevents placement, or 35 s timeout.",
    ),
    "handoff_sort": TaskSpec(
        instruction="Hand the red block from the left arm to the right arm at the center, place it in the front right cell, then place blue in the rear right cell.",
        expert="handoff", goal_layout="handoff_depth_cells", timeout_s=60.0, transfer_height=0.98,
        initial_distribution=INITIAL_DISTRIBUTION,
        allowed_actions="The left arm carries red to the central handoff surface; the right arm receives red and places it in the front right cell, then carries blue to the rear right cell.",
        success_criteria="The red cube is in the front right cell and the blue cube is in the rear right cell after the prescribed left-to-right handoff, release, and 0.5 s stability.",
        failure_criteria="Failed grasp or handoff, dropped cube, collision, or 60 s timeout.",
    ),
}


def get_task_spec(task_name):
    try:
        return TASKS[task_name]
    except KeyError as exc:
        raise ValueError(f"Unknown task {task_name!r}; choose from {tuple(TASKS)}") from exc
