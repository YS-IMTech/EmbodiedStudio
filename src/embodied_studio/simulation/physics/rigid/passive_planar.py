"""Narrow, undriven world-XY constraints for isolated passive planar apparatus.

This adapter authors regular joints once. It contains no policy callback, body
pose write, axis switching, drive or centering force. Contact geometry remains
responsible for restricting translations to the physical cross guide.
"""

from __future__ import annotations

import struct

from embodied_studio.simulation.physics.physics import (
    FLOAT32_MAX,
    RIGID_FIELDS,
    RIGID_OPTIONAL,
    apply_physics,
    reject_inherited_joints,
    require_fields,
    require_number,
    require_prim,
    rigid_config,
    validate_physics,
)

ADAPTER = "passive_planar_rigid"
LIMITATIONS = [
    "Experimental isolated adapter; native mechanics and robot execution require separate validation.",
    "Identity-mounted, horizontal bodies only; XY translation remains free.",
    "Not a logical grid solver or guarantee against contact jamming.",
]
FREE = ("transX", "transY")
LOCKED = ("transZ", "rotX", "rotY", "rotZ")


def _vertical_limits(joint):
    """Return the exact float32 values authored by USD, without a tolerance."""
    if "vertical_limits_m" not in joint:
        return (1.0, -1.0)
    limits = joint["vertical_limits_m"]
    if not isinstance(limits, list) or len(limits) != 2:
        raise ValueError("vertical_limits_m requires two finite metre limits")
    for value in limits:
        try:
            require_number(value, "vertical_limits_m", minimum=-FLOAT32_MAX, maximum=FLOAT32_MAX)
        except OverflowError as exc:
            raise ValueError("vertical_limits_m exceeds native float32") from exc
    if not limits[0] < 0 < limits[1]:
        raise ValueError("vertical_limits_m must have low < 0 < high")
    encoded = tuple(struct.unpack("f", struct.pack("f", value))[0] for value in limits)
    if not encoded[0] < 0 < encoded[1]:
        raise ValueError("vertical_limits_m must retain a zero interior in native float32")
    return encoded


def validate_planar(config):
    require_fields(
        config,
        RIGID_FIELDS + " adapter joints",
        "passive planar physics",
        optional=RIGID_OPTIONAL,
    )
    if config["adapter"] != ADAPTER:
        raise ValueError("Wrong passive planar adapter")
    validate_physics(rigid_config(config))
    if not isinstance(config["joints"], dict) or not config["joints"]:
        raise ValueError("Declare explicit passive planar joints")
    targets = set()
    for path, joint in config["joints"].items():
        require_prim(path)
        require_fields(joint, "body anchor_m", "passive planar joint", optional=("vertical_limits_m",))
        _vertical_limits(joint)
        body = joint["body"]
        if body not in config["bodies"] or body in targets:
            raise ValueError("Each selected dynamic body needs one unique planar joint")
        if path == "/Scene" or any(path == b or path.startswith(b + "/") for b in config["bodies"]):
            raise ValueError("Joint prim must be outside dynamic body subtrees")
        anchor = joint["anchor_m"]
        if not isinstance(anchor, list) or len(anchor) != 3:
            raise ValueError("World anchor needs three finite metre coordinates")
        for value in anchor:
            require_number(value, "anchor_m")
            if abs(value) > 1e5:
                raise ValueError("Anchor exceeds supported scene range")
        targets.add(body)
    return config


def _identity_rotation(matrix, tolerance=1e-6):
    return all(abs(float(matrix[i][j]) - float(i == j)) <= tolerance for i in range(3) for j in range(3))


def apply_planar(stage, config):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    validate_planar(config)
    reject_inherited_joints(stage)
    cache = UsdGeom.XformCache()
    for path, spec in config["joints"].items():
        if stage.GetPrimAtPath(path):
            raise ValueError("Joint namespace already occupied")
        body = stage.GetPrimAtPath(spec["body"])
        if not body or not body.IsA(UsdGeom.Xform):
            raise ValueError("Missing planar body Xform")
        matrix = cache.GetLocalToWorldTransform(body)
        if not _identity_rotation(matrix):
            raise ValueError("Planar bodies must begin horizontal, unscaled and unrotated")
        if max(abs(float(a) - float(b)) for a, b in zip(matrix.ExtractTranslation(), spec["anchor_m"])) > 1e-6:
            raise ValueError("World anchor must match initial body origin")
    apply_physics(stage, rigid_config(config))
    for path, spec in config["joints"].items():
        joint = UsdPhysics.Joint.Define(stage, path)
        joint.CreateBody0Rel().SetTargets([])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(spec["body"])])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*spec["anchor_m"]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateJointEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        # USD D6: absent limit leaves an axis free; low > high locks it.
        # Reference: NVIDIA Omni Physics Joints / D6 Joint.
        for axis in LOCKED:
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            low, high = _vertical_limits(spec) if axis == "transZ" else (1.0, -1.0)
            limit.CreateLowAttr(low)
            limit.CreateHighAttr(high)
    return inspect_planar(stage, config)


def inspect_planar(stage, config, *, root="/Scene"):
    """Read back immutable joint frames, axes and absence of drives on load."""
    from pxr import UsdGeom, UsdPhysics

    from embodied_studio.simulation.state.reset_bindings import remap_path

    validate_planar(config)
    mount = stage.GetPrimAtPath(root)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(mount)
    if not _identity_rotation(matrix) or matrix.ExtractTranslation().GetLength() > 1e-7:
        raise ValueError("World-planar adapter requires identity scene mount")
    checked = []
    bounded = {}
    for source, spec in config["joints"].items():
        body = stage.GetPrimAtPath(remap_path(spec["body"], root))
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Passive planar target must remain a native rigid body")
        rigid = UsdPhysics.RigidBodyAPI(body)
        if rigid.GetKinematicEnabledAttr().Get() is not False or rigid.GetRigidBodyEnabledAttr().Get() is not True:
            raise ValueError("Passive planar target must remain dynamic and enabled")
        path = remap_path(source, root)
        prim = stage.GetPrimAtPath(path)
        if not prim or prim.GetTypeName() != "PhysicsJoint":
            raise ValueError(f"Expected regular passive joint: {path}")
        if any("Drive" in name for name in prim.GetAppliedSchemas()) or any(
            str(prop.GetName()).startswith("drive:") for prop in prim.GetProperties()
        ):
            raise ValueError("Passive planar joint cannot contain a drive")
        if "vertical_limits_m" in spec and (
            any(name.startswith("PhysxLimitAPI:") for name in prim.GetAppliedSchemas())
            or any(str(prop.GetName()).startswith("physxLimit:") for prop in prim.GetProperties())
        ):
            raise ValueError("Bounded passive Z uses hard limits without spring, damping or restitution overrides")
        limit_names = {
            name.split(":", 1)[1] for name in prim.GetAppliedSchemas() if name.startswith("PhysicsLimitAPI:")
        }
        if limit_names != set(LOCKED):
            raise ValueError("Unexpected or missing passive planar limit axes")
        joint = UsdPhysics.Joint(prim)
        if joint.GetBody0Rel().GetTargets() or [str(p) for p in joint.GetBody1Rel().GetTargets()] != [
            remap_path(spec["body"], root)
        ]:
            raise ValueError("Passive planar body relationship changed")
        if joint.GetJointEnabledAttr().Get() is not True or joint.GetExcludeFromArticulationAttr().Get() is not True:
            raise ValueError("Passive planar joint disabled or articulation exclusion changed")
        expected_frames = ((joint.GetLocalPos0Attr(), spec["anchor_m"]), (joint.GetLocalPos1Attr(), [0, 0, 0]))
        for attr, expected in expected_frames:
            value = attr.Get()
            if value is None or max(abs(float(a) - b) for a, b in zip(value, expected)) > 1e-6:
                raise ValueError("Passive planar joint frame changed")
        for attr in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()):
            value = attr.Get()
            if value is None or abs(abs(value.GetReal()) - 1) > 1e-6 or value.GetImaginary().GetLength() > 1e-6:
                raise ValueError("Passive planar joint frame rotation changed")
        for axis in FREE:
            if prim.HasAPI(UsdPhysics.LimitAPI, axis):
                raise ValueError(f"Free planar axis cannot have a limit: {axis}")
        for axis in LOCKED:
            limit = UsdPhysics.LimitAPI(prim, axis)
            expected = _vertical_limits(spec) if axis == "transZ" else (1.0, -1.0)
            if (
                not prim.HasAPI(UsdPhysics.LimitAPI, axis)
                or (limit.GetLowAttr().Get(), limit.GetHighAttr().Get()) != expected
            ):
                raise ValueError(f"Passive planar axis changed: {axis}")
        checked.append(path)
        if "vertical_limits_m" in spec:
            bounded[path] = {"transZ": list(_vertical_limits(spec))}
    report = {
        "adapter": ADAPTER,
        "checked_joints": checked,
        "drives": 0,
        "free_axes": list(FREE),
        "locked_axes": list(LOCKED),
    }
    if bounded:
        report["locked_axes"] = list(LOCKED[1:])
        report["bounded_axes_by_joint"] = bounded
        report["locked_z_joints"] = [path for path in checked if path not in bounded]
    return report
