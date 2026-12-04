"""Task definitions shared by collection, training, evaluation, and reports."""
from cooperative_tasks import TASKS as COOPERATIVE_TASKS
from task_core import TaskSpec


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
        success_criteria="Each cube is pinched and lifted by its assigned hand, fully inside their color-matched cells, released, stable for 0.5 s, and both arms retreat.",
        failure_criteria="Dropped cube or 30 s timeout.",
    ),
}


TASKS.update(COOPERATIVE_TASKS)


def get_task_spec(task_name):
    try:
        return TASKS[task_name]
    except KeyError as exc:
        raise ValueError(f"Unknown task {task_name!r}; choose from {tuple(TASKS)}") from exc
