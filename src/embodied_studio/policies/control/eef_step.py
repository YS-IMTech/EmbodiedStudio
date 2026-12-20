"""Short Cartesian steps, native cuRobo IK, measured execution feedback.

This backend deliberately does not call global trajectory planning. IK collision
checks are endpoint checks against the same support world as curobo_continuous;
interpolated segments are not advertised as swept-collision-certified paths.
"""

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from embodied_studio.policies import eef_pose as pose
from embodied_studio.policies.planning.eef_planner import (
    NativePlanningGeometryError,
    arm_joint_bounds,
    nearest_revolute_goal,
)
from embodied_studio.policies.planning.motion_quality import (
    RobotFK,
    pose_disagrees,
    pose_error,
    pose_matrix,
    trajectory_metrics,
)

MAX_TRANSLATION = 0.05
MAX_ROTATION = math.radians(15)
WAYPOINT_TRANSLATION = 0.01
WAYPOINT_ROTATION = math.radians(3)
MAX_IK_JOINT_JUMP = 0.35


def interpolate_grasp(start, goal, fraction, *, grasp_offset=pose.GRASP_POINT_OFFSET_M):
    """Shortest SO(3) arc and linear grasp point; never interpolate Euler angles."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if start.shape != (7,) or goal.shape != (7,) or not np.isfinite([start, goal]).all():
        raise ValueError("Expected finite XYZ/WXYZ poses")
    if not 0 <= fraction <= 1 or min(np.linalg.norm(start[3:]), np.linalg.norm(goal[3:])) < 1e-9:
        raise ValueError("Invalid interpolation or quaternion")
    qa, qb = start[3:] / np.linalg.norm(start[3:]), goal[3:] / np.linalg.norm(goal[3:])
    dot = float(qa @ qb)
    if dot < 0:
        qb, dot = -qb, -dot
    dot = min(1.0, max(-1.0, dot))
    angle = math.acos(dot)
    q = (
        (1 - fraction) * qa + fraction * qb
        if angle < 1e-7
        else (math.sin((1 - fraction) * angle) * qa + math.sin(fraction * angle) * qb) / math.sin(angle)
    )
    q /= np.linalg.norm(q)
    ga = start[:3] + grasp_offset * pose.quat_to_matrix(qa)[:, 0]
    gb = goal[:3] + grasp_offset * pose.quat_to_matrix(qb)[:, 0]
    grasp = ga + fraction * (gb - ga)
    return np.r_[grasp - grasp_offset * pose.quat_to_matrix(q)[:, 0], q]


def bounded_target(start, goal, *, grasp_offset=pose.GRASP_POINT_OFFSET_M):
    start, goal = (
        interpolate_grasp(start, start, 0, grasp_offset=grasp_offset),
        interpolate_grasp(goal, goal, 0, grasp_offset=grasp_offset),
    )
    ga = start[:3] + grasp_offset * pose.quat_to_matrix(start[3:])[:, 0]
    gb = goal[:3] + grasp_offset * pose.quat_to_matrix(goal[3:])[:, 0]
    distance = float(np.linalg.norm(gb - ga))
    rotation = 2 * math.acos(min(1.0, abs(float(start[3:] @ goal[3:]))))
    fraction = min(1.0, MAX_TRANSLATION / max(distance, 1e-12), MAX_ROTATION / max(rotation, 1e-12))
    return interpolate_grasp(start, goal, fraction, grasp_offset=grasp_offset), {
        "fraction": fraction,
        "partial": fraction < 1.0 - 1e-8,
        "requested_translation_m": distance,
        "requested_rotation_rad": rotation,
        "step_translation_m": distance * fraction,
        "step_rotation_rad": rotation * fraction,
    }


def solve_waypoints(current, start, goal, solve, limits, kinds, check_fk):
    """Warm each solve from its predecessor, reject branch jumps before execution."""
    effective, details = bounded_target(start, goal)
    n = max(
        1,
        math.ceil(details["step_translation_m"] / WAYPOINT_TRANSLATION),
        math.ceil(details["step_rotation_rad"] / WAYPOINT_ROTATION),
    )
    path = [np.asarray(current, float)]
    witnesses = []
    for i in range(1, n + 1):
        target = interpolate_grasp(start, effective, i / n)
        result = solve(path[-1], target)
        if result.get("status") != "Success":
            return {"status": "IKFail", "waypoint": i}, details
        selected = np.asarray(nearest_revolute_goal(path[-1], result["joint_value"], limits, kinds))
        jump = float(np.max(np.abs(selected - path[-1])))
        if jump > MAX_IK_JOINT_JUMP:
            return {"status": "IKBranchJump", "waypoint": i, "joint_jump_rad": jump}, details
        error = check_fk(selected, target)
        witnesses.append({"waypoint": i, "max_joint_delta_rad": jump, **error})
        if pose_disagrees(error):
            return {"status": "FKRejected", "waypoint": i, **error}, details
        path.append(selected)
    details.update(
        effective_flange_pose=effective.tolist(), waypoints=witnesses, quality=trajectory_metrics(path, current, limits)
    )
    return {"status": "Success", "position": np.asarray(path)}, details


def planner_for_environment(env, event_file, *, use_task_world=False, robots_by_arm):
    from embodied_studio.policies.planning.preset_planner import PresetScenePlanner

    manager = env.robot_manager
    preset = PresetScenePlanner(env, Path(event_file).parent / "planner-presets", use_task_world=use_task_world)
    fk_models, ik_ready = {}, set()

    def plan(*, arm, target_pose):
        robot = robots_by_arm[arm]
        if getattr(robot, "parked", False):
            return {"status": "Unavailable", "reason": "Arm is parked"}
        index = int(getattr(env, "env_idx", 0))
        current = manager.get_joint(robot, env_idx_list=[index])[index]
        start = manager.get_real_endpose(robot)[index]
        planner, base, geometry = preset.prepare(robot, index)
        if id(planner) not in ik_ready:
            # Use identical robot/support transforms. The inherited motion
            # planner is initialized by the preset adapter but is never queried.
            planner.attach_ik_solver()
            if planner.fixed_root_world_filter:
                from embodied_studio.policies.planning.native.fixed_base_collision import (
                    install_fixed_root_world_filter,
                )

                install_fixed_root_world_filter(planner.ik_solver, robot.base_link, native_fixed_base=True)
            ik_ready.add(id(planner))
        if arm not in fk_models:
            fk_models[arm] = RobotFK(robot.urdf_path, robot.arm_joints_name, robot.base_link, robot.ee_link_name)
        fk = fk_models[arm]
        root = pose_matrix(manager.get_link_pose(robot, robot.base_link, is_relative=True)[index])

        def check(q, target):
            return pose_error(root @ fk.matrix(q), pose_matrix(target))

        measured_check = check(current, start)
        if pose_disagrees(measured_check):
            raise NativePlanningGeometryError(
                "EEF-step independent FK differs from measured pose: " + json.dumps(measured_check)
            )
        limits, kinds = arm_joint_bounds(manager, robot, index)
        result, details = solve_waypoints(
            current,
            start,
            target_pose,
            lambda q, p: planner.solve_ik_to_joint(q, p, real_robot_pose=deepcopy(base)),
            limits,
            kinds,
            check,
        )
        record = {
            "arm": arm,
            "requested_flange_pose": np.asarray(target_pose).tolist(),
            "selected_status": result["status"],
            "backend": "eef_step",
            "current_fk_check": measured_check,
            "geometry": geometry,
            **details,
        }
        path = Path(event_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        return result

    plan.close = preset.close
    return plan


def with_eef_step(base):
    class EefStepMotion(base):
        def plan_motion(self, arguments, observation, commanded):
            by_arm, error = self._parse_targets(arguments.get("targets"))
            if error:
                return self._repair(error)
            adjusted = deepcopy(arguments)
            partial = {}
            for arm, axes in by_arm.items():
                if not any(axis != "gripper" for axis in axes):
                    continue
                measured = self.measured_values(observation, arm)
                target = pose.values_to_pose({**measured, **{k: v for k, v in axes.items() if k != "gripper"}})
                effective, details = bounded_target(observation.state[arm + "_ee_pose"], target)
                details["effective_flange_pose"] = effective.tolist()
                partial[arm] = details
                if details["partial"]:
                    adjusted["targets"].pop(arm + "_gripper", None)
                    details["gripper_deferred"] = "gripper" in axes
            result = super().plan_motion(adjusted, observation, commanded)
            if result.chunk:
                result.chunk.meta["trace"]["eef_step"] = partial
                for arm, details in partial.items():
                    result.chunk.meta["trace"]["arms"][arm]["executed_pose"] = details["effective_flange_pose"]
                    result.chunk.meta["trace"]["arms"][arm]["pose_semantics"] = (
                        "planned effective target, not measured arrival"
                    )
            return result

    return EefStepMotion
