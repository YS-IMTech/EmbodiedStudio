"""Disconnected payload observations for actual ARX diagnostic control.

No attachment or object-state writes. Contact forces and cooked collision bounds
are evidence of the requested behavior, not a complete penetration certificate.
"""

import math

import numpy as np

from embodied_studio.authoring.checks.workers.robot_probe import ARX_ARM_LINKS
from embodied_studio.simulation.geometry.collision_bounds import body_geometry, geometry_bounds, validate_geometry
from embodied_studio.simulation.geometry.collision_world import collision_snapshot, pose_matrix, wxyz_pose
from embodied_studio.simulation.physics.physics import duration_steps, region, require_fields, require_number


def prepare_payload(stage, view, config, path):
    from pxr import Usd, UsdPhysics

    if path not in config["bodies"]:
        raise ValueError("Payload must be explicitly configured as a rigid body")
    prim = stage.GetPrimAtPath(path)
    api = UsdPhysics.RigidBodyAPI(prim)
    if not api.GetRigidBodyEnabledAttr().Get() or api.GetKinematicEnabledAttr().Get():
        raise ValueError("Payload must be natively dynamic")
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(p)
            if path in [str(v) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()) for v in rel.GetTargets()]:
                raise ValueError("Observed payload must have no joints")
        if "Attachment" in p.GetTypeName():
            raise ValueError("Robot interaction probe does not permit attachments")
    body = view.create_rigid_body_view(path)
    if body.count != 1:
        raise ValueError("Exactly one payload instance required")
    poses = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath("/Scene")):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            state = view.create_rigid_body_view(str(p.GetPath())).get_transforms()[0].cpu().tolist()
            poses[str(p.GetPath())] = wxyz_pose(state)
    snapshot = collision_snapshot(stage, "/Scene", [0, 0, 0, 1, 0, 0, 0], [0, 0, 0], body_poses=poses)
    if not snapshot["ready"]:
        raise ValueError("Payload observation requires complete native collision geometry")
    return body, body_geometry(snapshot, path, poses[path])


def validate_payload_checks(checks):
    if not isinstance(checks, list):
        raise ValueError("Payload checks must be a list")
    for c in checks:
        require_fields(
            c,
            "id motion duration_s region minimum_finger_force_n maximum_finger_force_n maximum_other_link_force_n",
            "robot payload check",
        )
        if not isinstance(c["motion"], str) or not c["motion"]:
            raise ValueError("Name a robot motion")
        require_number(c["duration_s"], "observation duration", minimum=1e-6)
        region(c["region"])
        require_number(c["minimum_finger_force_n"], "minimum finger force", minimum=0)
        require_number(c["maximum_finger_force_n"], "maximum finger force", minimum=c["minimum_finger_force_n"])
        require_number(c["maximum_other_link_force_n"], "maximum nonfinger force", minimum=0)


def evaluate_payload(report, rows, criteria):
    validate_payload_checks(criteria)
    if not criteria:
        return [], []
    payload = report.get("payload", {})
    if (
        payload.get("path") != report["plan"].get("payload")
        or payload.get("dynamic") is not True
        or payload.get("no_joints") is not True
    ):
        raise ValueError("Require an independently observed, disconnected dynamic payload")
    geometry = {
        "vertices": payload["collision_vertices_local_m"],
        "spheres": payload.get("collision_spheres_local_m", []),
    }
    validate_geometry(geometry)
    for row in rows:
        state = np.asarray(row.get("payload_state_xyzw"), dtype=float)
        forces = np.asarray(row.get("finger_payload_force_n"), dtype=float)
        if (
            state.shape != (13,)
            or forces.shape != (2,)
            or not np.isfinite(state).all()
            or not np.isfinite(forces).all()
            or (forces < 0).any()
        ):
            raise ValueError("Incomplete or invalid actual payload/contact observations")
        pose_matrix(wxyz_pose(state))
    checks, issues = [], []
    dt = report["dt"]
    for c in criteria:
        phases = [i for i, m in enumerate(report["plan"]["motions"]) if m["name"] == c["motion"]]
        if len(phases) != 1:
            raise ValueError("Payload check motion absent")
        steps = duration_steps(c["duration_s"], dt)
        selected = [r for r in rows if r["phase"] == phases[0]][-(steps + 1) :]
        failures = []
        covered = max(0, len(selected) - 1) * dt
        if len(selected) <= steps:
            failures.append(dict(code="payload_observation_too_short", observed_s=covered))
        lowest, highest = np.full(3, np.inf), np.full(3, -np.inf)
        min_force, max_force, other_force = math.inf, 0.0, 0.0
        for row in selected:
            state = row["payload_state_xyzw"]
            lo, hi = geometry_bounds(geometry, wxyz_pose(state))
            lowest, highest = np.minimum(lowest, lo), np.maximum(highest, hi)
            forces = row["finger_payload_force_n"]
            arm_forces = row["link_net_contact_force_n"][: len(ARX_ARM_LINKS)]
            min_force, max_force = min(min_force, *forces), max(max_force, *forces)
            other_force = max(other_force, *arm_forces)
            failures_here = []
            if np.any(lo < c["region"]["min_m"]) or np.any(hi > c["region"]["max_m"]):
                failures_here.append(dict(code="payload_outside_region", min_m=lo.tolist(), max_m=hi.tolist()))
            if min(forces) < c["minimum_finger_force_n"] or max(forces) > c["maximum_finger_force_n"]:
                failures_here.append(dict(code="finger_payload_force_outside_range", observed_n=forces))
            if max(arm_forces) > c["maximum_other_link_force_n"]:
                failures_here.append(dict(code="nonfinger_robot_contact", observed_n=arm_forces))
            for f in failures_here:
                if not any(seen["code"] == f["code"] for seen in failures):
                    failures.append(dict(step=row["step"], **f))
        checks.append(
            dict(
                id=c["id"],
                motion=c["motion"],
                covered_s=covered,
                passed=not failures,
                bounds_m=None if not selected else [lowest.tolist(), highest.tolist()],
                minimum_finger_force_n=None if not selected else min_force,
                maximum_finger_force_n=max_force,
                maximum_other_link_force_n=other_force,
            )
        )
        issues.extend(dict(check_id=c["id"], motion=c["motion"], **f) for f in failures)
    return checks, issues
