"""Project-only training compatibility fixes; upstream source stays unchanged."""
import logging
import os
from pathlib import Path


def update_last_checkpoint_windows(checkpoint_dir):
    """Use an NTFS junction instead of a privileged Windows symbolic link."""
    import _winapi

    checkpoint_dir = Path(checkpoint_dir).resolve(strict=True)
    last = checkpoint_dir.parent / "last"
    if last.is_symlink():
        last.unlink()
    elif last.is_junction():
        # Remove only the junction itself, never its checkpoint target.
        last.rmdir()
    try:
        if last.exists():
            raise OSError(f"Refusing to replace a regular existing directory: {last}")
        _winapi.CreateJunction(str(checkpoint_dir), str(last))
        return last
    except OSError as exc:
        pointer = checkpoint_dir.parent / "last_checkpoint.txt"
        pointer.write_text(checkpoint_dir.name+"\n", encoding="utf-8")
        logging.warning("Checkpoint is saved at %s. Could not create the optional last junction (%s); "
                        "wrote %s instead.", checkpoint_dir, exc, pointer)
        return checkpoint_dir


def apply_training_compatibility():
    if os.name == "nt":
        import lerobot.common.train_utils as train_utils
        train_utils.update_last_checkpoint = update_last_checkpoint_windows
    balance_tasks = os.environ.get("REALMAN_BALANCE_TASKS") == "1"
    sample_transitions = os.environ.get("REALMAN_SAMPLE_GRIPPER_TRANSITIONS") == "1"
    if balance_tasks and sample_transitions:
        raise ValueError("Choose either task-balanced or gripper transition sampling")
    if balance_tasks:
        from task_balanced_training import enable_task_balanced_sampling

        enable_task_balanced_sampling()
    if sample_transitions:
        from gripper_transition_training import enable_gripper_transition_sampling

        enable_gripper_transition_sampling()
