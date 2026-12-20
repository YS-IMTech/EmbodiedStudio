"""Export a robot's USD joint frames for the pinned URDF-only planner.

Geometry and physics remain in the original USD. This file only creates a
kinematic representation with the same joint names, axes, and body frames.
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROBOT_ROOT = "/r1pro"


def _matrix(position, quaternion):
    import numpy as np
    from transforms3d.quaternions import quat2mat

    result = np.eye(4)
    result[:3, :3] = quat2mat([float(quaternion.GetReal()), *map(float, quaternion.GetImaginary())])
    result[:3, 3] = position
    return result


def _origin(parent, matrix):
    from transforms3d.euler import mat2euler

    def numbers(value):
        return " ".join(format(float(number), ".17g") for number in value)

    ET.SubElement(
        parent,
        "origin",
        {
            "xyz": numbers(matrix[:3, 3]),
            "rpy": numbers(mat2euler(matrix[:3, :3], axes="sxyz")),
        },
    )


def export_joint_frames(usd_path, output):
    """Preserve both USD joint frames, including offset child-body origins."""
    import numpy as np
    from pxr import Usd, UsdPhysics

    source = Path(usd_path).resolve(strict=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(source))
    root = stage.GetPrimAtPath(ROBOT_ROOT)
    if not root:
        raise ValueError(f"Robot root missing in selected USD: {ROBOT_ROOT}")
    links = {prim.GetPath(): prim.GetName() for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    if len(set(links.values())) != len(links):
        raise ValueError("Robot body names must be distinct for kinematic export")
    model = ET.Element("robot", name=root.GetName())
    for name in links.values():
        ET.SubElement(model, "link", name=name)
    names = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if joint.GetJointEnabledAttr().Get() is False:
            continue
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parents or not children:
            continue  # World anchoring is represented by the URDF root.
        if len(parents) != 1 or len(children) != 1 or parents[0] not in links or children[0] not in links:
            raise ValueError(f"Joint has an unsupported body relationship: {prim.GetPath()}")
        parent, child = links[parents[0]], links[children[0]]
        t0 = _matrix(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        t1 = _matrix(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        name = prim.GetName()
        if prim.IsA(UsdPhysics.FixedJoint):
            element = ET.SubElement(model, "joint", name=name, type="fixed")
            ET.SubElement(element, "parent", link=parent)
            ET.SubElement(element, "child", link=child)
            _origin(element, t0 @ np.linalg.inv(t1))
            continue
        if prim.IsA(UsdPhysics.RevoluteJoint):
            typed = UsdPhysics.RevoluteJoint(prim)
            kind, scale, default_limit = "revolute", math.pi / 180.0, 4 * math.pi
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            typed = UsdPhysics.PrismaticJoint(prim)
            kind, scale, default_limit = "prismatic", 1.0, 100.0
        else:
            raise ValueError(f"Unsupported robot planning joint type: {prim.GetTypeName()}")
        frame = child + "__joint_frame"
        if frame in links.values():
            raise ValueError("Generated joint-frame name conflicts with a body")
        ET.SubElement(model, "link", name=frame)
        element = ET.SubElement(model, "joint", name=name, type=kind)
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=frame)
        _origin(element, t0)
        axis = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}[typed.GetAxisAttr().Get()]
        ET.SubElement(element, "axis", xyz=axis)
        lower, upper = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
        lower = float(lower) * scale if lower is not None and math.isfinite(lower) else -default_limit
        upper = float(upper) * scale if upper is not None and math.isfinite(upper) else default_limit
        if lower > upper:
            raise ValueError(f"Invalid robot joint limits: {name}")
        ET.SubElement(element, "limit", lower=str(lower), upper=str(upper), effort="2000", velocity="1.0")
        fixed = ET.SubElement(model, "joint", name=name + "__body_frame", type="fixed")
        ET.SubElement(fixed, "parent", link=frame)
        ET.SubElement(fixed, "child", link=child)
        _origin(fixed, np.linalg.inv(t1))
        names.append(name)
    ET.indent(model)
    ET.ElementTree(model).write(output, encoding="utf-8", xml_declaration=True)
    record = {
        "root": ROBOT_ROOT,
        "joint_names": names,
        "body_names": list(links.values()),
        "scope": "Kinematics only. Original USD geometry, contacts and drives are unchanged.",
    }
    output.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def r1pro_planner_config(asset_directory, urdf_path, joint_positions, *, active_joints, tool_frames):
    """Translate the upstream sphere preset to the existing CuRobo v2 runtime."""
    import yaml

    from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import CUROBO_PRESET, WHEEL_LINKS

    source = Path(asset_directory) / CUROBO_PRESET
    preset = yaml.safe_load(source.read_text())["robot_cfg"]["kinematics"]
    expected = list(preset["cspace"]["joint_names"])
    if set(expected) - joint_positions.keys():
        raise ValueError("Native joint state is missing names required by the R1 Pro planner")
    active = list(active_joints)
    if not active or len(set(active)) != len(active) or set(active) - set(expected):
        raise ValueError("Select distinct known R1 Pro planning joints")
    spheres = deepcopy(preset["collision_spheres"])
    # The upstream extra attached-object slots are not part of this physical
    # grasping adapter. No object proxy or grasp attachment is created.
    links = [name for name in preset["collision_link_names"] if name in spheres]
    ignore = {
        name: [other for other in others if other in links]
        for name, others in preset["self_collision_ignore"].items()
        if name in links
    }
    # The pinned CuRobo v2 loader computes a compensated local
    # self_collision_buffer but passes the original member into
    # create_from_link_pairs. Account for that translation here: the world
    # sphere inflation must not also enlarge the upstream self-collision
    # geometry. This preserves the official radii and per-link self padding,
    # including the base's explicit 0.02 m padding; no pair is disabled.
    world_buffer = preset["collision_sphere_buffer"]
    # Wheel spheres touch the floor at the declared initial pose. A world
    # clearance margin would classify that required support contact as a
    # collision. Allow 0.2 mm native contact-solver penetration on these three
    # support spheres; keep every other margin and all self-collision pairs.
    # Native physical radii are unchanged.
    world_padding = {name: -0.0002 if name in WHEEL_LINKS else float(world_buffer) for name in links}
    self_padding = {name: float(preset["self_collision_buffer"].get(name, 0.0)) - world_padding[name] for name in links}
    return {
        "planner": {"frame_bias": [0.0, 0.0, 0.0]},
        "robot_cfg": {
            "kinematics": {
                "format_version": 2.0,
                "base_link": preset["base_link"],
                "tool_frames": list(tool_frames),
                "urdf_path": str(Path(urdf_path).resolve(strict=True)),
                "asset_root_path": str(Path(urdf_path).resolve().parent),
                "collision_link_names": links,
                "collision_spheres": spheres,
                "collision_sphere_buffer": world_padding,
                "self_collision_buffer": self_padding,
                "self_collision_ignore": ignore,
                "lock_joints": {name: float(joint_positions[name]) for name in expected if name not in active},
                "cspace": {
                    "joint_names": active,
                    "default_joint_position": [float(joint_positions[name]) for name in active],
                    "cspace_distance_weight": [1.0] * len(active),
                    "null_space_weight": [1.0] * len(active),
                    "max_acceleration": float(preset["cspace"]["max_acceleration"]),
                    "max_jerk": float(preset["cspace"]["max_jerk"]),
                },
            }
        },
    }
