"""Report bundled source and missing learning dependencies; never installs anything."""
import importlib.util
from pathlib import Path
import sys
from project_runtime import activate_local_lerobot


def main():
    package = activate_local_lerobot()
    print(f"LeRobot source: {package.__file__}")
    print(f"Source version: {package.__version__}")
    print(f"Python: {sys.executable}")
    required = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy",
                "datasets": "datasets", "av": "av", "accelerate": "accelerate",
                "diffusers": "diffusers", "draccus": "draccus", "safetensors": "safetensors"}
    missing = []
    for module, distribution in required.items():
        present = importlib.util.find_spec(module) is not None
        print(f"{'OK' if present else 'MISSING'}: {distribution}")
        if not present:
            missing.append(distribution)
    if missing:
        print("Missing dependencies: " + ", ".join(missing))
        print("Use requirements-learning.txt in a suitable learning environment; "
              "do not blindly replace Isaac Sim's dependencies.")
        return 1
    import torch
    from project_runtime import register_project_policies
    register_project_policies()
    from lerobot.policies.factory import get_policy_class
    print(f"Custom policy: {get_policy_class('tiny_bc').__module__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print("Imports passed. No pip installation of LeRobot was needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
