"""Resolve official RM65 meshes and attach a SIMULATION-ONLY parallel gripper."""
from pathlib import Path
import json
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "assets/vendor/ros2_rm_robot"


def box_link(name, size, mass):
    link = ET.Element("link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0.035" if "finger" in name else "0 0 0.0125")
    ET.SubElement(inertial, "mass", value=str(mass))
    x, y, z = size
    ET.SubElement(inertial, "inertia", ixx=str(mass*(y*y+z*z)/12),
                  iyy=str(mass*(x*x+z*z)/12), izz=str(mass*(x*x+y*y)/12),
                  ixy="0", ixz="0", iyz="0")
    for kind in ("visual", "collision"):
        element = ET.SubElement(link, kind)
        ET.SubElement(element, "origin", xyz="0 0 0.035" if "finger" in name else "0 0 0.0125")
        ET.SubElement(ET.SubElement(element, "geometry"), "box", size=" ".join(map(str, size)))
    return link


def prepare():
    source = VENDOR / "rm_description/urdf/rm_65.urdf"
    if not source.exists():
        raise FileNotFoundError("Official assets missing; follow README asset checkout instructions")
    tree = ET.parse(source)
    robot = tree.getroot()
    robot.set("name", "rm65_teaching_gripper")
    for mesh in robot.findall(".//mesh"):
        uri = mesh.get("filename", "")
        if not uri.startswith("package://rm_description/"):
            raise ValueError(f"Unexpected mesh URI: {uri}")
        path = VENDOR / "rm_description" / uri.removeprefix("package://rm_description/")
        if not path.is_file():
            raise FileNotFoundError(path)
    robot.append(box_link("teaching_palm", (0.08, 0.035, 0.025), 0.15))
    mount = ET.SubElement(robot, "joint", name="teaching_mount", type="fixed")
    ET.SubElement(mount, "parent", link="Link6")
    ET.SubElement(mount, "child", link="teaching_palm")
    ET.SubElement(mount, "origin", xyz="0 0 0.02", rpy="0 0 0")
    for label, sign in (("left", 1), ("right", -1)):
        robot.append(box_link(f"teaching_finger_{label}", (0.012, 0.025, 0.07), 0.035))
        joint = ET.SubElement(robot, "joint", name=f"finger_{label}", type="prismatic")
        ET.SubElement(joint, "parent", link="teaching_palm")
        ET.SubElement(joint, "child", link=f"teaching_finger_{label}")
        ET.SubElement(joint, "origin", xyz=f"{sign*0.006} 0 0.025", rpy="0 0 0")
        ET.SubElement(joint, "axis", xyz=f"{sign} 0 0")
        ET.SubElement(joint, "limit", lower="0", upper="0.03", effort="20", velocity="0.1")
    tcp = ET.SubElement(robot, "link", name="teaching_tcp")
    joint = ET.SubElement(robot, "joint", name="teaching_tcp_joint", type="fixed")
    ET.SubElement(joint, "parent", link="teaching_palm")
    ET.SubElement(joint, "child", link=tcp.get("name"))
    ET.SubElement(joint, "origin", xyz="0 0 0.06", rpy="0 0 0")
    output = ROOT / "assets/generated/rm65_teaching_gripper.urdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    source_record = json.loads((ROOT / "assets/ros2_rm_robot.source.json").read_text(encoding="utf-8"))
    revision = source_record["revision"]
    try:
        revision = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    (output.parent / "provenance.json").write_text(json.dumps({
        "repository": source_record["repository"], "revision": revision,
        "license": source_record["license"],
        "source": "rm_description/urdf/rm_65.urdf", "output": output.name,
        "gripper": "Procedural teaching model; NOT a calibrated RealMan gripper",
        "tcp_offset_from_Link6_m": [0, 0, 0.08],
    }, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(prepare())
