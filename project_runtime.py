"""Select the bundled LeRobot source without pip-installing the LeRobot package."""
import importlib
import os
from pathlib import Path
import sys
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parent
LEROBOT_ROOT = PROJECT_ROOT / "third_party/lerobot"
LEROBOT_SRC = LEROBOT_ROOT / "src"


def activate_local_lerobot():
    expected = LEROBOT_SRC / "lerobot/__init__.py"
    if not expected.is_file():
        raise RuntimeError(f"Bundled LeRobot source is missing: {expected}")
    for name, module in list(sys.modules.items()):
        if name == "lerobot" or name.startswith("lerobot."):
            origin = getattr(module, "__file__", None)
            if origin and not Path(origin).resolve().is_relative_to(LEROBOT_SRC.resolve()):
                raise RuntimeError("Another LeRobot was already imported. Restart Python and call "
                                   "activate_local_lerobot() before importing lerobot.")
    paths = [str(LEROBOT_SRC.resolve()), str(PROJECT_ROOT)]
    local_dependencies = PROJECT_ROOT / "third_party/python_deps"
    if local_dependencies.is_dir():
        paths.append(str(local_dependencies.resolve()))
    for path in reversed(paths):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    # Spawned DataLoader workers and child Python processes inherit the same code.
    inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in paths]
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + inherited)
    importlib.invalidate_caches()
    package = importlib.import_module("lerobot")
    if not Path(package.__file__).resolve().is_relative_to(LEROBOT_SRC.resolve()):
        raise RuntimeError(f"Wrong LeRobot source selected: {package.__file__}")
    # Upstream normally reads pip package metadata. A source snapshot has no pip
    # distribution; use its own pyproject version rather than an installed copy's.
    with (LEROBOT_ROOT / "pyproject.toml").open("rb") as handle:
        source_version = tomllib.load(handle)["project"]["version"]
    package.__version__ = source_version
    importlib.import_module("lerobot.__version__").__version__ = source_version
    return package


def register_project_policies():
    activate_local_lerobot()
    importlib.import_module("policies")
