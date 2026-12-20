"""Experimental, unanchored rigid-segment representation of flexible strands.

Blender creates input-specific segments. Finite D6 angular springs join adjacent
segments; translations are constrained but object poses are never overwritten.
This is not a continuum rod, calibrated textile cord, or production route.
"""

import math

import numpy as np

from embodied_studio.simulation.physics.articulation.mechanism import (
    author_joint_frame,
    require_zero_frames,
    validate_joint_frames,
    vector,
)
from embodied_studio.simulation.physics.physics import (
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    reject_inherited_joints,
    reject_inherited_soft_physics,
    require_fields,
    require_number,
    require_prim,
    rigid_config,
    validate_physics,
)

ADAPTER = "segmented_flexible"
LIMITATIONS = [
    "Experimental discrete rigid segments and finite angular springs; not a calibrated continuum rope.",
    "Free open chains only; adjacent collision is disabled, other segment contact remains enabled.",
    "No knot, tensile stretch, breakage, cloth attachment, robot grasp or task qualification.",
]


def validate_body_transform(matrix):
    """Native rigid poses cannot carry Blender scale, shear or reflections."""
    m = np.asarray(matrix, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-6, rtol=0)
        or not math.isclose(float(np.linalg.det(m[:3, :3])), 1, abs_tol=1e-6)
    ):
        raise ValueError("Apply segment scale/reflection in Blender before native configuration")


def validate_slender(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter experimental flexible_chains",
        "flexible-chain configuration",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER or config["experimental"] is not True:
        raise ValueError("Select segmented_flexible with experimental: true")
    validate_physics(rigid_config(config))
    chains = config["flexible_chains"]
    if not isinstance(chains, dict) or not chains:
        raise ValueError("Declare flexible chains")
    used_links, used_joints = set(), set()
    for name, chain in chains.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Provide a nonempty chain name")
        require_fields(
            chain,
            "links joints angular_limits_rad stiffness_nm_rad damping_nms_rad max_torque_nm "
            "linear_damping_per_s angular_damping_per_s",
            "flexible chain",
        )
        links, joints = chain["links"], chain["joints"]
        if (
            not isinstance(links, list)
            or len(links) < 2
            or any(not isinstance(x, str) for x in links)
            or len(set(links)) != len(links)
            or used_links.intersection(links)
            or any(link not in config["bodies"] for link in links)
        ):
            raise ValueError("Use distinct declared rigid links in each open chain")
        used_links.update(links)
        if not isinstance(joints, list) or len(joints) != len(links) - 1:
            raise ValueError("Each consecutive link pair requires exactly one joint")
        for key in ("angular_limits_rad", "stiffness_nm_rad", "damping_nms_rad", "max_torque_nm"):
            vector(chain[key], 3, key)
            for value in chain[key]:
                require_number(value, key, minimum=0)
        if any(v > math.pi for v in chain["angular_limits_rad"]) or not any(chain["angular_limits_rad"]):
            raise ValueError("Angular limits must be within [0, pi] with at least one free bend axis")
        if any(v <= 0 for v in chain["max_torque_nm"]):
            raise ValueError("Explicit finite positive spring torque bounds required")
        if all(chain["angular_limits_rad"][i] > 0 for i in (1, 2)) and any(
            chain[key][1] != chain[key][2] for key in ("stiffness_nm_rad", "damping_nms_rad", "max_torque_nm")
        ):
            raise ValueError("The installed D6 swing drive requires matching Y/Z gains and torque limits")
        for key in ("linear_damping_per_s", "angular_damping_per_s"):
            require_number(chain[key], key, minimum=0)
        for link in links:
            colliders = [(p, v) for p, v in config["colliders"].items() if p.startswith(link + "/")]
            if len(colliders) != 1 or config["collision_profiles"][colliders[0][1]]["approximation"] != "convexHull":
                raise ValueError("Each segment needs one explicit convex-hull mesh collider")
        for joint in joints:
            require_fields(joint, "path position0_m position1_m rotation0_wxyz rotation1_wxyz", "chain joint")
            path = joint["path"]
            require_prim(path)
            if (
                path in used_joints
                or path == "/Scene"
                or any(path == p or path.startswith(p + "/") or p.startswith(path + "/") for p in config["bodies"])
            ):
                raise ValueError("Joint paths must be unique and outside rigid bodies")
            used_joints.add(path)
            validate_joint_frames(joint)
    return config


def apply_slender(stage, config):
    validate_slender(config)
    reject_inherited_joints(stage)
    reject_inherited_soft_physics(stage)
    apply_physics(stage, rigid_config(config))
    apply_chain_graph(stage, config)


def apply_chain_graph(stage, config):
    """Add disconnected strand joints after shared rigid physics is applied once."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    validate_slender(config)
    links = {p for c in config["flexible_chains"].values() for p in c["links"]}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            endpoints = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
            if any(str(p) in links for p in endpoints):
                raise ValueError("Flexible segments cannot connect to existing mechanism joints")
    for path in links:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Configure every segment as a rigid body first")
        parent = prim
        while parent and not parent.IsPseudoRoot():
            if parent.HasAPI(UsdPhysics.ArticulationRootAPI):
                raise ValueError("Flexible chains must remain outside articulations")
            parent = parent.GetParent()
    for chain in config["flexible_chains"].values():
        for i, joint in enumerate(chain["joints"]):
            if stage.GetPrimAtPath(joint["path"]):
                raise ValueError("Chain joint path already exists")
            transforms = []
            for side in (0, 1):
                prim = stage.GetPrimAtPath(chain["links"][i + side])
                if not prim:
                    raise ValueError("Missing chain segment")
                transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                validate_body_transform(transform)
                transforms.append(transform)
            require_zero_frames(joint["path"], joint, transforms)
    for chain in config["flexible_chains"].values():
        for link in chain["links"]:
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(link))
            api.CreateLinearDampingAttr(chain["linear_damping_per_s"])
            api.CreateAngularDampingAttr(chain["angular_damping_per_s"])
        for i, spec in enumerate(chain["joints"]):
            joint = UsdPhysics.Joint.Define(stage, spec["path"])
            joint.CreateBody0Rel().SetTargets([chain["links"][i]])
            joint.CreateBody1Rel().SetTargets([chain["links"][i + 1]])
            joint.CreateCollisionEnabledAttr(False)
            for side in (0, 1):
                author_joint_frame(joint, spec, side)
            for axis in ("transX", "transY", "transZ"):
                api = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
                api.CreateLowAttr(1)
                api.CreateHighAttr(-1)
            for axis, bound, stiffness, damping, effort in zip(
                ("rotX", "rotY", "rotZ"),
                chain["angular_limits_rad"],
                chain["stiffness_nm_rad"],
                chain["damping_nms_rad"],
                chain["max_torque_nm"],
            ):
                api = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
                api.CreateLowAttr(-math.degrees(bound) if bound else 1)
                api.CreateHighAttr(math.degrees(bound) if bound else -1)
                if bound:
                    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
                    drive.CreateTypeAttr("force")
                    drive.CreateStiffnessAttr(stiffness * math.pi / 180)
                    drive.CreateDampingAttr(damping * math.pi / 180)
                    drive.CreateMaxForceAttr(effort)
                    drive.CreateTargetPositionAttr(0)
                    drive.CreateTargetVelocityAttr(0)


def rotate_xyzw(q, points):
    q, points = np.asarray(q, dtype=float), np.asarray(points, dtype=float)
    return points + 2 * np.cross(q[:3], np.cross(q[:3], points) + q[3] * points)


def multiply_xyzw(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]), a[3] * b[3] - np.dot(a[:3], b[:3])]


def chain_measurements(chain, states):
    witnesses = []
    for i, joint in enumerate(chain["joints"]):
        anchors, rotations = [], []
        for side in (0, 1):
            state = np.asarray(states[chain["links"][i + side]], dtype=float)
            if (
                state.shape != (13,)
                or not np.isfinite(state).all()
                or not math.isclose(float(np.dot(state[3:7], state[3:7])), 1, abs_tol=1e-4)
            ):
                raise ValueError("Invalid native chain state")
            anchors.append(state[:3] + rotate_xyzw(state[3:7], joint[f"position{side}_m"]))
            q = joint[f"rotation{side}_wxyz"]
            rotations.append(multiply_xyzw(state[3:7], [*q[1:], q[0]]))
        angle = 2 * math.acos(float(np.clip(abs(np.dot(*rotations)), 0, 1)))
        witnesses.append(
            {
                "joint": joint["path"],
                "anchor0_m": anchors[0].tolist(),
                "anchor1_m": anchors[1].tolist(),
                "gap_m": float(np.linalg.norm(anchors[0] - anchors[1])),
                "frame_angle_rad": angle,
            }
        )
    return {
        "maximum_joint_gap": max(witnesses, key=lambda w: w["gap_m"]),
        "maximum_joint_frame_angle": max(witnesses, key=lambda w: w["frame_angle_rad"]),
        "joint_count": len(witnesses),
        "maximum_link_speed_m_s": max(float(np.linalg.norm(states[p][7:10])) for p in chain["links"]),
        "maximum_link_angular_speed_rad_s": max(float(np.linalg.norm(states[p][10:13])) for p in chain["links"]),
    }
