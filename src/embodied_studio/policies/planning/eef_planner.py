"""Continuous EEF planning: equivalent-branch selection and quality checks around cuRobo."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from xml.etree import ElementTree


class NativePlanningGeometryError(RuntimeError):
    """A planning prerequisite failed; this is not a policy capability result."""


def nearest_revolute_goal(current, goal, limits, joint_types):
    """Select an equivalent endpoint, without changing any trajectory samples."""
    if not (len(current) == len(goal) == len(limits) == len(joint_types)):
        raise ValueError("Planner joint declarations have inconsistent dimensions")
    result = []
    for start, target, (low, high), kind in zip(current, goal, limits, joint_types):
        start, target, low, high = map(float, (start, target, low, high))
        if not all(math.isfinite(value) for value in (start, target, low, high)) or low > high:
            raise ValueError("Invalid planner joint state or limits")
        if kind in ("revolute", "continuous"):
            first = math.ceil((low - target) / math.tau)
            last = math.floor((high - target) / math.tau)
            if first > last:
                raise ValueError("No equivalent endpoint inside existing joint limits")
            turns = max(first, min(last, round((start - target) / math.tau)))
            target += math.tau * turns
        elif not low <= target <= high:
            raise ValueError("Planner endpoint outside existing joint limits")
        result.append(target)
    return result


def urdf_joint_bounds(urdf_path, names, soft_bounds):
    """Soft joint limits intersected with the URDF limits of the named joints, and their URDF joint types."""
    joints = {j.get("name"): j for j in ElementTree.parse(urdf_path).getroot().findall("joint")}
    bounds = [list(pair) for pair in soft_bounds]
    kinds = []
    for pair, name in zip(bounds, names):
        joint = joints[name]
        kinds.append(joint.get("type"))
        limit = joint.find("limit")
        if joint.get("type") != "continuous" and limit is not None:
            pair[0] = max(pair[0], float(limit.get("lower")))
            pair[1] = min(pair[1], float(limit.get("upper")))
    return bounds, kinds


def arm_joint_bounds(manager, robot, index):
    """The arm's soft joint limits intersected with its URDF limits, and the URDF joint types."""
    asset = manager.robot_key[manager.robot_list.index(robot)]
    soft = asset.data.soft_joint_pos_limits[index, robot.arm_joint_indices].detach().cpu().tolist()
    return urdf_joint_bounds(robot.urdf_path, robot.arm_joints_name, soft)


def plan_near_equivalent(planner, current, target_pose, base_pose, limits, joint_types):
    result = planner.plan_path(current, target_pose, real_robot_pose=copy.deepcopy(base_pose))
    event = {"pose_status": result.get("status"), "branch_replanned": False}
    if "diagnostics" in result:
        event["pose_diagnostics"] = result["diagnostics"]
    if result.get("status") != "Success":
        return result, event
    path = result["position"]
    if len(path) == 0:
        raise ValueError("Planner returned an empty trajectory")
    from embodied_studio.policies.planning.motion_quality import trajectory_metrics

    event["original_quality"] = trajectory_metrics(path, current, limits)
    goal = [float(value) for value in path[-1]]
    nearby = nearest_revolute_goal(current, goal, limits, joint_types)
    event.update(original_joint_goal=goal, nearby_joint_goal=nearby)
    if any(abs(a - b) > 1e-5 for a, b in zip(goal, nearby)):
        # Wrapping trajectory points would invalidate collision checks. Ask the
        # same native planner to build a new path to the equivalent endpoint.
        result = planner.plan_joint(current, nearby)
        event.update(branch_replanned=True, branch_status=result.get("status"))
        if "diagnostics" in result:
            event["branch_diagnostics"] = result["diagnostics"]
        if result.get("status") == "Success":
            path = result["position"]
            if len(path) == 0 or len(path[-1]) != len(nearby):
                raise ValueError("Replanned trajectory has no valid endpoint")
            if any(not math.isfinite(float(a)) or abs(float(a) - b) > 1e-3 for a, b in zip(path[-1], nearby)):
                raise ValueError("Replanned trajectory missed its joint endpoint")
    return result, event


def planner_for_environment(
    task_env, event_file: Path, *, mode="curobo_continuous", use_task_world=False, robots_by_arm
):
    """Continuous cuRobo planning on the preset robot and support world, with independent FK checks."""
    if mode != "curobo_continuous":
        raise ValueError("This planner implements planning_mode curobo_continuous")
    from embodied_studio.policies.planning.motion_quality import (
        RobotFK,
        check_trajectory,
        pose_disagrees,
        pose_error,
        pose_matrix,
    )
    from embodied_studio.policies.planning.preset_planner import PresetScenePlanner

    manager = task_env.robot_manager
    preset = PresetScenePlanner(task_env, event_file.parent / "planner-presets", use_task_world=use_task_world)
    fk_models = {}

    def plan(*, arm, target_pose):
        robot = robots_by_arm[arm]
        requested = [float(value) for value in target_pose]
        if getattr(robot, "parked", False):
            result = {"status": "Unavailable", "reason": "Arm is parked by this task"}
            event_file.parent.mkdir(parents=True, exist_ok=True)
            with event_file.open("a") as stream:
                stream.write(json.dumps({"arm": arm, "requested_flange_pose": requested, **result}) + "\n")
            return result
        index = int(getattr(task_env, "env_idx", 0))
        current = manager.get_joint(robot, env_idx_list=[index])[index]
        planner, base, geometry = preset.prepare(robot, index)
        if robot.arm_name not in fk_models:
            fk_models[robot.arm_name] = RobotFK(
                robot.urdf_path, robot.arm_joints_name, robot.base_link, robot.ee_link_name
            )
        fk = fk_models[robot.arm_name]
        root_pose = manager.get_link_pose(robot, robot.base_link, is_relative=True)[index]
        world_root = pose_matrix(root_pose)
        current_check = pose_error(world_root @ fk.matrix(current), pose_matrix(manager.get_real_endpose(robot)[index]))
        if pose_disagrees(current_check):
            raise NativePlanningGeometryError(
                "Independent robot FK disagrees with measured end effector: " + json.dumps(current_check)
            )
        bounds, kinds = arm_joint_bounds(manager, robot, index)
        result, event = plan_near_equivalent(planner, current, target_pose, base, bounds, kinds)
        event["current_fk_check"] = current_check
        if result.get("status") == "Success":
            quality = check_trajectory(result["position"], current, bounds, fk, world_root, target_pose)
            event["quality"] = quality
            if not quality["accepted"]:
                result = {"status": "QualityRejected:" + ",".join(quality["rejection_reasons"])}
        event["selected_status"] = result.get("status")
        event.update(
            planning_mode=mode,
            arm=arm,
            current=[float(value) for value in current],
            requested_flange_pose=requested,
            preset_geometry=geometry,
        )
        event_file.parent.mkdir(parents=True, exist_ok=True)
        with event_file.open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        return result

    plan.close = preset.close
    return plan
