"""Audit a local expanded URDF before Isaac import; no third-party dependencies."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def inspect(path: Path, packages: dict[str, Path]) -> dict:
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise ValueError("Expected an expanded URDF with a <robot> root")
    errors, warnings = [], []
    links = root.findall("link")
    link_names = [link.get("name") for link in links]
    if not links or any(not name for name in link_names) or len(set(link_names)) != len(link_names):
        errors.append("Link names are missing or duplicated, or there are no links")
    meshes = []
    for mesh in root.findall(".//mesh"):
        uri = mesh.get("filename", "")
        resolved = None
        if uri.startswith("package://"):
            package, sep, rel = uri[len("package://"):].partition("/")
            if sep and package in packages:
                resolved = (packages[package] / rel).resolve()
        elif uri.startswith("file://"):
            warnings.append(f"file URI needs manual path review: {uri}")
        elif "://" not in uri and uri:
            resolved = (path.parent / uri).resolve()
        exists = resolved.is_file() if resolved else False
        meshes.append({"uri": uri, "resolved": str(resolved) if resolved else None, "exists": exists})
        if not exists:
            errors.append(f"Unresolved or missing mesh: {uri}")
    for link in links:
        mass = link.find("inertial/mass")
        if mass is None:
            warnings.append(f"No mass/inertia declared: {link.get('name')}")
        else:
            try:
                value = float(mass.get("value", "nan"))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError()
            except ValueError:
                warnings.append(f"Nonpositive or invalid mass: {link.get('name')}")
        if link.find("collision") is None:
            warnings.append(f"No collision geometry: {link.get('name')}")
    joints, children, adjacency, joint_names = [], [], {}, set()
    for joint in root.findall("joint"):
        name, kind = joint.get("name"), joint.get("type")
        if not name or name in joint_names:
            errors.append(f"Missing or duplicate joint name: {name}")
        joint_names.add(name)
        parent, child = joint.find("parent"), joint.find("child")
        p = parent.get("link") if parent is not None else None
        c = child.get("link") if child is not None else None
        if p not in link_names or c not in link_names:
            errors.append(f"Unknown parent/child link in joint: {name}")
        children.append(c)
        adjacency.setdefault(p, []).append(c)
        limit = joint.find("limit")
        record = {"name": name, "type": kind, "parent": p, "child": c,
                  "limit": dict(limit.attrib) if limit is not None else None,
                  "mimic": joint.find("mimic") is not None}
        joints.append(record)
        if kind in ("revolute", "prismatic"):
            try:
                lo, hi = float(limit.get("lower")), float(limit.get("upper"))
                if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                    raise ValueError()
            except (AttributeError, TypeError, ValueError):
                errors.append(f"Missing/invalid position limits: {name}")
    roots = sorted(set(link_names) - set(children), key=str)
    if len(roots) != 1:
        errors.append(f"Expected one root link, got {roots}")
    if len(children) != len(set(children)):
        errors.append("A child link has multiple parent joints")
    visited, active = set(), set()

    def visit(node):
        if node in active:
            errors.append(f"Joint graph contains a cycle at {node}")
            return
        if node in visited:
            return
        active.add(node)
        for child in adjacency.get(node, []):
            visit(child)
        active.remove(node)
        visited.add(node)

    for name in link_names:
        visit(name)
    if any("xacro" in element.tag for element in root.iter()):
        errors.append("Unexpanded xacro elements found; expand before importing")
    return {"urdf": str(path.resolve()), "robot": root.get("name"), "root_links": roots,
            "link_count": len(links), "movable_joints": [j for j in joints if j["type"] != "fixed"],
            "meshes": meshes, "errors": errors, "warnings": warnings,
            "scope": "Static audit only; dynamics, gripper and Isaac import are not validated"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--package", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    packages = {}
    for item in args.package:
        name, sep, directory = item.partition("=")
        if not name or not sep or not directory:
            parser.error("--package must have the form NAME=PATH")
        packages[name] = Path(directory).resolve()
    report = inspect(args.urdf, packages)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
    raise SystemExit(1 if report["errors"] else 0)
