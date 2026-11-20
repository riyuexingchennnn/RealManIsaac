"""Expand upstream learning extras into dependency requirements, excluding LeRobot itself."""
from pathlib import Path
import tomllib
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT/"third_party/lerobot/pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    dependencies = set()
    visited = set()

    def add(text):
        requirement = Requirement(text)
        if requirement.name.lower() == "lerobot":
            if requirement.marker is not None:
                raise ValueError(f"Unexpected marked self dependency: {text}")
            for extra in sorted(requirement.extras):
                expand(extra)
        else:
            dependencies.add(text)

    def expand(extra):
        if extra in visited:
            return
        visited.add(extra)
        for requirement in project["optional-dependencies"][extra]:
            add(requirement)

    for requirement in project["dependencies"]:
        add(requirement)
    for extra in ("training", "diffusion", "evaluation"):
        expand(extra)
    content = ("# Dependencies only: the LeRobot source is already bundled.\n"
               "# Generated from LeRobot v0.6.0 pyproject.toml.\n"
               "# For a NEW learning environment; do not overwrite Isaac Sim's environment blindly.\n"
               + "\n".join(sorted(dependencies, key=str.lower)) + "\n")
    (ROOT/"requirements-learning.txt").write_text(content, encoding="utf-8")
    print(f"Wrote {len(dependencies)} dependency requirements; LeRobot package excluded")


if __name__ == "__main__":
    main()
