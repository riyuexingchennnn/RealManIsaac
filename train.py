"""Project training entry: bundled LeRobot + project-local policy registration."""
from project_runtime import activate_local_lerobot, register_project_policies

lerobot = activate_local_lerobot()
register_project_policies()


if __name__ == "__main__":
    print(f"Using bundled LeRobot {lerobot.__version__}: {lerobot.__file__}", flush=True)
    from training_compat import apply_training_compatibility
    apply_training_compatibility()
    from lerobot.scripts.lerobot_train import main
    main()
