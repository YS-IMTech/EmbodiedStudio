"""Measured approach feedback, separate from grasping or task qualification."""

import math

import numpy as np

from embodied_studio.authoring.checks.robot.robot_payload import evaluate_payload, validate_payload_checks
from embodied_studio.authoring.checks.workers.robot_probe import ARX_ARM_JOINTS, ARX_ARM_LINKS, validate_robot_plan
from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import FINGER_LINKS, GRIPPER_JOINTS
from embodied_studio.simulation.physics.physics import require_fields, require_number


def validate_criteria(criteria):
    require_fields(
        criteria,
        "schema_version checks"
        + (" payload_checks" if "payload_checks" in criteria else "")
        + (" scene_checks" if "scene_checks" in criteria else ""),
        "robot criteria",
    )
    validate_payload_checks(criteria.get("payload_checks", []))
    if "scene_checks" in criteria:
        from embodied_studio.authoring.checks.robot.robot_scene import validate_scene_checks

        validate_scene_checks(criteria["scene_checks"])
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported robot criteria version")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide explicit reach checks")
    names = set()
    for item in criteria["checks"]:
        require_fields(
            item,
            "id motion max_position_error_m max_orientation_error_rad max_net_contact_force_n"
            + (" max_other_link_force_n" if "max_other_link_force_n" in item else ""),
            "reach check",
        )
        if "max_other_link_force_n" in item:
            require_number(item["max_other_link_force_n"], "nonfinger contact force", minimum=0)
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in names:
            raise ValueError("Use unique check IDs")
        names.add(item["id"])
        if not isinstance(item["motion"], str) or not item["motion"]:
            raise ValueError("Name the requested motion")
        for key in ("max_position_error_m", "max_orientation_error_rad", "max_net_contact_force_n"):
            require_number(item[key], key, minimum=0)
    for item in criteria.get("payload_checks", []):
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in names:
            raise ValueError("Use unique check IDs")
        names.add(item["id"])
    return criteria


def evaluate_robot(report, rows, criteria, *, node_arrays=None):
    validate_criteria(criteria)
    if report.get("mode") == "layout_only":
        raise ValueError("Layout-only preview is not robot operation evidence")
    if (
        report.get("status") != "observed"
        or report.get("pose_or_joint_state_writes_after_reset") is not False
        or report.get("plan", {}).get("robot") != "arx_x5"
    ):
        raise ValueError("Require actual ARX observations without state writes")
    if type(report.get("physics_steps")) is not int or report["physics_steps"] != len(rows) or not rows:
        raise ValueError("Incomplete robot observations")
    validate_robot_plan(report["plan"], report["dt"])
    motions = report["plan"]["motions"]
    phases = report["phases"]
    if len(phases) != len(motions):
        raise ValueError("Incomplete robot phase results")
    previous = -1
    for i, row in enumerate(rows, 1):
        if (
            type(row.get("step")) is not int
            or row["step"] != i
            or type(row.get("phase")) is not int
            or not previous <= row["phase"] < len(motions)
        ):
            raise ValueError("Robot samples must be consecutive and ordered by phase")
        previous = row["phase"]
        for field, length in (
            ("joint_positions", len(ARX_ARM_JOINTS + GRIPPER_JOINTS)),
            ("flange_pose", 7),
            ("link_net_contact_force_n", len(ARX_ARM_LINKS + FINGER_LINKS)),
        ):
            values = np.asarray(row.get(field), dtype=float)
            if values.shape != (length,) or not np.isfinite(values).all():
                raise ValueError("Invalid robot samples")
        if min(row["link_net_contact_force_n"]) < 0:
            raise ValueError("Contact force norms must be nonnegative")
        if abs(np.linalg.norm(row["flange_pose"][3:]) - 1) > 1e-3:
            raise ValueError("Invalid measured flange quaternion")
    startup = [r for r in rows if r["phase"] == -1]
    if len(startup) != report["plan"]["settle_steps"]:
        raise ValueError("Incomplete initial settling observations")
    for i, phase in enumerate(phases):
        count = sum(r["phase"] == i for r in rows)
        if phase.get("executed") is True:
            steps = phase.get("planned_steps")
            if type(steps) is not int or not 1 <= steps <= report["plan"]["max_motion_steps"]:
                raise ValueError("Invalid executed trajectory length")
            if count != steps + report["plan"]["settle_steps"]:
                raise ValueError("Incomplete executed motion observations")
        elif count:
            raise ValueError("Unexecuted motion contains action samples")
    checks, issues = [], []
    for criterion in criteria["checks"]:
        found = [i for i, m in enumerate(motions) if m["name"] == criterion["motion"]]
        if len(found) != 1:
            raise ValueError("Requested motion absent from robot plan")
        phase = found[0]
        result = phases[phase]
        motion = motions[phase]
        if result["name"] != motion["name"] or result["requested_flange_pose"] != motion["flange_pose"]:
            raise ValueError("Observed motion differs from retained plan")
        observed = [r for r in rows if r["phase"] == phase]
        failures = []
        measurement = {"id": criterion["id"], "motion": motion["name"]}
        if result.get("executed") is not True or not observed:
            failures.append({"code": "approach_not_executed", "reason": result.get("reason")})
        else:
            if result.get("planning_advanced_physics") is not False:
                raise ValueError("Planner timing not verified")
            actual = np.asarray(observed[-1]["flange_pose"])
            goal = np.asarray(motion["flange_pose"])
            distance = float(np.linalg.norm(actual[:3] - goal[:3]))
            dot = float(np.dot(actual[3:], goal[3:]) / (np.linalg.norm(actual[3:]) * np.linalg.norm(goal[3:])))
            angle = 2 * math.acos(min(1, abs(dot)))
            force_rows = startup + observed
            force_row = max(force_rows, key=lambda r: max(r["link_net_contact_force_n"]))
            force = max(force_row["link_net_contact_force_n"])
            measurement.update(position_error_m=distance, orientation_error_rad=angle, peak_net_contact_force_n=force)
            if "max_other_link_force_n" in criterion:
                arm = len(ARX_ARM_LINKS)
                other_row = max(force_rows, key=lambda r: max(r["link_net_contact_force_n"][:arm]))
                other_force = max(other_row["link_net_contact_force_n"][:arm])
                measurement["peak_other_link_force_n"] = other_force
                if other_force > criterion["max_other_link_force_n"]:
                    failures.append(
                        {
                            "code": "nonfinger_robot_contact",
                            "observed": other_force,
                            "limit": criterion["max_other_link_force_n"],
                            "step": other_row["step"],
                        }
                    )
            for code, value, limit in [
                ("endpoint_position_error", distance, criterion["max_position_error_m"]),
                ("endpoint_orientation_error", angle, criterion["max_orientation_error_rad"]),
                ("link_contact_force", force, criterion["max_net_contact_force_n"]),
            ]:
                if value > limit:
                    failures.append(
                        {
                            "code": code,
                            "observed": value,
                            "limit": limit,
                            "step": force_row["step"] if code == "link_contact_force" else observed[-1]["step"],
                        }
                    )
        measurement["passed"] = not failures
        checks.append(measurement)
        issues.extend({"check_id": criterion["id"], "motion": motion["name"], **f} for f in failures)
    payload_checks, payload_issues = evaluate_payload(report, rows, criteria.get("payload_checks", []))
    checks.extend(payload_checks)
    issues.extend(payload_issues)
    if bool(report.get("scene_observation")) != bool(criteria.get("scene_checks")):
        raise ValueError("Observed deformables must have explicit robot scene checks")
    if "scene_checks" in criteria:
        from embodied_studio.authoring.checks.robot.robot_scene import evaluate_scene

        observed_scene = evaluate_scene(report, rows, criteria["scene_checks"], node_arrays)
        checks.extend({**c, "component": "robot_scene"} for c in observed_scene["checks"])
        issues.extend({**i, "component": "robot_scene"} for i in observed_scene["issues"])
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "scope": (
            "Measured robot endpoints, net forces and optional free-payload bounds/finger forces; "
            "no complete penetration or task certificate"
        ),
    }
