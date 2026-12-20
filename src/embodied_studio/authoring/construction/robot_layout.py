"""Construction-time robot layout preview; no motion or task-rule prerequisite."""

import json

from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import GRIPPER_JOINTS
from embodied_studio.simulation.geometry.collision_world import pose_matrix
from embodied_studio.simulation.physics.physics import require_fields, require_number
from embodied_studio.simulation.robot_groups import MAX_EMBODIMENTS, ROBOT_ID, TEAM_PRESETS


class LayoutReviewRequired(ValueError):
    """The current mounting configuration needs construction review again."""


# The recovery a native check records when it raised LayoutReviewRequired.
LAYOUT_REVIEW_RECOVERY = {"phase": "construction", "reason": "robot_layout_review"}


def require_arx_initial_joints(joints):
    """All eight ARX joints as numbers, the two coupled fingers at one opening."""
    if not isinstance(joints, dict) or set(joints) != {f"joint{i}" for i in range(1, 9)}:
        raise ValueError("Declare all eight ARX initial joints explicitly")
    for joint, value in joints.items():
        require_number(value, joint)
    if joints["joint8"] != joints["joint7"]:
        raise ValueError("The ARX fingers are coupled: give joint8 the joint7 opening")


def validate_layout_plan(plan, dt):
    require_fields(plan, "schema_version mode robot robots", "robot layout plan")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported robot layout version")
    if plan["mode"] != "layout_only" or plan["robot"] != "embodiments":
        raise ValueError("Choose layout_only with robot embodiments")
    require_number(dt, "dt", minimum=1e-6)
    if not isinstance(plan["robots"], list) or not 1 <= len(plan["robots"]) <= 4:
        raise ValueError("Declare the physical robot mounting poses")
    names = set()
    groups = {}
    for robot in plan["robots"]:
        require_fields(
            robot,
            "name preset embodiment_id base_pose" + (" initial_joints" if "initial_joints" in robot else ""),
            "robot layout",
        )
        name = robot["name"]
        if not isinstance(name, str) or not ROBOT_ID.fullmatch(name):
            raise ValueError("Robot names must be simple distinct identifiers")
        if name in names:
            raise ValueError("Robot names must be distinct")
        names.add(name)
        pose_matrix(robot["base_pose"])
        if "initial_joints" in robot:
            if robot["preset"] != "arx_x5":
                raise ValueError("Layout initial_joints are for ARX only")
            joints = robot["initial_joints"]
            require_arx_initial_joints(joints)
            for joint in GRIPPER_JOINTS:
                require_number(joints[joint], joint, minimum=0, maximum=0.044)
        identity = robot["embodiment_id"]
        if not isinstance(identity, str) or not ROBOT_ID.fullmatch(identity):
            raise ValueError("Use a simple embodiment_id for each logical robot")
        if robot["preset"] not in TEAM_PRESETS:
            raise ValueError("Layout supports ARX and R1 Pro")
        groups.setdefault(identity, []).append(robot["preset"])
    if len(groups) > MAX_EMBODIMENTS or any(
        sorted(presets) not in (["arx_x5", "arx_x5"], ["r1pro"]) for presets in groups.values()
    ):
        raise ValueError("Each of at most two embodiments is one R1 Pro or two ARX arms")
    return plan


def verify_layout_result(report):
    """Reject incomplete/advancing previews, independently of robot operation checks."""
    import numpy as np

    plan = validate_layout_plan(report["plan"], report["dt"])
    if (
        report.get("status") != "observed"
        or report.get("mode") != "layout_only"
        or report.get("robot_operation_validation") != "not_run"
        or report.get("physics_steps") != 0
        or report.get("state_writes_after_initialization") is not False
    ):
        raise ValueError("Layout preview cannot claim robot operation or advance physics")
    initial, final = report["initial_robots"], report["final_robots"]
    names = {robot["name"] for robot in plan["robots"]}
    if set(initial) != names or set(final) != names:
        raise ValueError("Layout preview must load every declared robot")
    for item in plan["robots"]:
        name, preset = item["name"], item["preset"]
        if preset == "r1pro":
            from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import (
                ARM_JOINTS,
                BASE_JOINTS,
                GRIPPER_JOINTS,
                PASSIVE_BASE_JOINTS,
                TORSO_JOINTS,
            )

            expected_joints = set(BASE_JOINTS + PASSIVE_BASE_JOINTS + TORSO_JOINTS)
            for side in ("left", "right"):
                expected_joints.update(ARM_JOINTS[side] + GRIPPER_JOINTS[side])
        else:
            expected_joints = {f"joint{i}" for i in range(1, 9)}
        for state in (initial[name], final[name]):
            if set(state["joint_names"]) != expected_joints or len(state["joint_names"]) != len(expected_joints):
                raise ValueError(f"Missing {preset} joints in native preview")
            values = np.asarray(state["positions"], dtype=float)
            if values.shape != (len(expected_joints),) or not np.isfinite(values).all() or not state["actuators"]:
                raise ValueError("Native robot joints/controllers are absent or invalid")
            pose_matrix(state["root_pose"])
        if "initial_joints" in item:
            # Match by actual native joint names, never implicit list order.
            expected = item["initial_joints"]
            for state in (initial[name], final[name]):
                actual = dict(zip(state["joint_names"], state["positions"]))
                if any(abs(actual[joint] - value) > 1e-7 for joint, value in expected.items()):
                    raise ValueError("Native initial joints differ from the declared layout")
        if not np.allclose(pose_matrix(item["base_pose"]), pose_matrix(initial[name]["root_pose"]), atol=1e-5, rtol=0):
            raise ValueError("Native robot mount differs from the declared layout")
        if not np.allclose(initial[name]["positions"], final[name]["positions"], atol=1e-7, rtol=0):
            raise ValueError("Robot joints changed during layout-only rendering")
        if not np.allclose(initial[name]["root_pose"], final[name]["root_pose"], atol=1e-7, rtol=0):
            raise ValueError("Robot root changed during layout-only rendering")
    if type(report.get("capture_step_before")) is not int or report["capture_step_before"] != report.get(
        "capture_step_after"
    ):
        raise ValueError("Layout image capture advanced physics")
    return report


def reviewed_layout(workspace, appearance):
    """Carry the robot state actually shown to the Critic into the fixed task."""
    from embodied_studio.authoring.tools.native import inspect_native

    request_file = appearance["files"].get("request.json")
    if request_file is None:
        return None
    request = json.loads(request_file.read_text())
    result = None
    for view in request["construction_delivery"]["appearance_review"].values():
        receipt = inspect_native(workspace, view["operation_id"])
        observed = receipt["result"]
        if receipt["operation"] != "probe-robot" or observed.get("mode") != "layout_only":
            continue
        verify_layout_result(observed)
        binding = {"robots": observed["initial_robots"], "robot_roster": observed["plan"]["robots"]}
        if result is not None and result["binding"] != binding:
            raise ValueError("Appearance review contains conflicting robot layouts")
        result = {
            "binding": binding,
            "operation_id": receipt["id"],
            "scope": "Reviewed loading/layout only; final native Task Setting must match",
        }
    return result


def reviewed_plan(layout):
    """The plan a reviewed layout was probed with, as a Full package's rebuild/robot-layout.json holds it."""
    return {
        "schema_version": 1,
        "mode": "layout_only",
        "robot": "embodiments",
        "robots": layout["binding"]["robot_roster"],
    }


def verify_loaded_layout(layout, robots):
    """Compare actual final Task Setting state with the reviewed layout."""
    import numpy as np

    if layout is None:
        return {"status": "not_applicable", "reason": "No construction robot layout was used in this review"}
    expected = layout["binding"]["robots"]
    if len(expected) != len(robots):
        raise LayoutReviewRequired("Task Setting robot count differs from reviewed layout; repeat layout review")
    identities = {item["name"]: item["embodiment_id"] for item in layout["binding"]["robot_roster"]}
    unmatched = dict(robots)
    matches = {}
    for name, state in expected.items():
        pose = np.asarray(state["root_pose"], dtype=float)
        joints = dict(zip(state["joint_names"], state["positions"]))
        for actual_name, actual in unmatched.items():
            if actual["embodiment_id"] != identities[name]:
                continue
            actual_pose = np.asarray(actual["root_pose"], dtype=float)
            values = np.asarray(actual["positions"], dtype=float).reshape(-1)
            actual_joints = dict(zip(actual["joint_names"], values))
            if (
                pose.shape != (7,)
                or actual_pose.shape != (7,)
                or set(joints) != set(actual_joints)
                or len(values) != len(actual["joint_names"])
            ):
                continue
            if (
                np.allclose(pose[:3], actual_pose[:3], rtol=0, atol=1e-5)
                and abs(float(np.dot(pose[3:], actual_pose[3:]))) >= 1 - 1e-5
                and all(abs(joints[key] - actual_joints[key]) <= 1e-5 for key in joints)
            ):
                matches[name] = actual_name
                break
        else:
            raise LayoutReviewRequired(
                "Task Setting robot pose/joints differ from reviewed layout; repeat layout review"
            )
        del unmatched[matches[name]]
    return {
        "status": "matched",
        "robots": matches,
        "operation_id": layout["operation_id"],
        "scope": "Initial layout match only; no robot operation validation",
    }
