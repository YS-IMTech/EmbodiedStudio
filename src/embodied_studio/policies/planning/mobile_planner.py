"""R1 Pro planning: local IK steps or cuRobo trajectories on its pinned robot geometry and basic static world.

The upstream sphere model checks this robot against its basic support world and
itself. The other live robot and carried objects are not certified obstacles.
"""

import gc
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from embodied_studio.policies.control.eef_step import (
    MAX_IK_JOINT_JUMP,
    WAYPOINT_ROTATION,
    WAYPOINT_TRANSLATION,
    bounded_target,
    interpolate_grasp,
)
from embodied_studio.policies.planning.eef_planner import NativePlanningGeometryError, nearest_revolute_goal
from embodied_studio.policies.planning.motion_quality import (
    START_TOLERANCE_RAD,
    RobotFK,
    pose_disagrees,
    pose_error,
    pose_matrix,
    trajectory_metrics,
)
from embodied_studio.policies.planning.preset_planner import basic_planning_world, world_in_planner_frame
from embodied_studio.simulation.geometry.kinematic_export import export_joint_frames, r1pro_planner_config


class MobileGeometry:
    def __init__(self, urdf, root, origin, native_limits):
        self.joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
        parents = {j.find("child").get("link"): j for j in self.joints.values()}
        self.models, self.origin, self.native_limits = {}, pose_matrix(origin), native_limits
        for side in ("left", "right"):
            link, names, seen = side + "_eef_link", [], set()
            while link != root:
                if link in seen or link not in parents:
                    raise NativePlanningGeometryError("R1 USD-derived chain does not reach its declared root")
                seen.add(link)
                joint = parents[link]
                if joint.get("type") != "fixed":
                    names.insert(0, joint.get("name"))
                link = joint.find("parent").get("link")
            self.models[side] = RobotFK(urdf, names, root, side + "_eef_link")

    def matrix(self, state, side):
        fk = self.models[side]
        return self.origin @ fk.matrix([state[name] for name in fk.names])

    def limits(self, names):
        bounds, kinds = [], []
        for name in names:
            joint = self.joints[name]
            limit = joint.find("limit")
            kind = joint.get("type")
            low, high = self.native_limits[name]
            if kind != "continuous":
                low, high = max(low, float(limit.get("lower"))), min(high, float(limit.get("upper")))
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                raise NativePlanningGeometryError("Invalid intersected R1 joint bounds")
            bounds.append([low, high])
            kinds.append(kind)
        return bounds, kinds

    def check_measured(self, state, poses):
        errors = {side: pose_error(self.matrix(state, side), pose_matrix(value)) for side, value in poses.items()}
        if any(pose_disagrees(e) for e in errors.values()):
            raise NativePlanningGeometryError(
                "R1 independent FK differs from measured native poses: " + json.dumps(errors)
            )
        return errors

    def check_targets(self, state, targets):
        return {side: pose_error(self.matrix(state, side), pose_matrix(target)) for side, target in targets.items()}


def resample_joint_path(names, positions, current, dt):
    """Keep the planned polyline and bound every executed joint increment."""
    from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import BASE_JOINTS, TORSO_JOINTS

    speeds = np.array(
        [(0.3 if n in BASE_JOINTS[:2] else 0.5 if n in (*BASE_JOINTS[2:], *TORSO_JOINTS) else 1.5) for n in names]
    )
    start = np.array([current[n] for n in names], float)
    path = np.vstack((start, np.asarray(positions, float)))
    distance = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)) / (speeds * dt), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1e-12]
    path, distance = path[keep], distance[keep]
    count = max(1, math.ceil(distance[-1]))
    t = np.linspace(0.0, distance[-1], count + 1)[1:]
    values = np.stack([np.interp(t, distance, path[:, i]) for i in range(len(names))], axis=1)
    velocities = np.diff(np.vstack((start, values)), axis=0) / dt
    return names, values, velocities


def joint_distance(a, b):
    """The largest joint difference between a and b, with whole revolute turns folded out."""
    return np.abs(np.remainder(np.asarray(a) - np.asarray(b) + math.pi, math.tau) - math.pi).max(axis=-1)


class MobilePlanner:
    def __init__(self, asset_directory, output, *, dt, origin, mode, native_limits, world=None):
        import yaml

        from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import CUROBO_PRESET

        self.assets, self.output = Path(asset_directory), Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.dt, self.origin = float(dt), list(map(float, origin))
        self.urdf = self.output / "r1pro_kinematics.urdf"
        export_joint_frames(self.assets / "usd/r1pro.usda", self.urdf)
        self.world = (
            basic_planning_world(world)
            if world is not None
            else {
                "cuboid": {"ground": {"dims": [100.0, 100.0, 0.1], "pose": [0, 0, -0.05, 1, 0, 0, 0]}},
            }
        )
        self.world = world_in_planner_frame(self.world, self.origin, [0, 0, 0])
        config = yaml.safe_load((self.assets / CUROBO_PRESET).read_text())
        root = config["robot_cfg"]["kinematics"]["base_link"]
        self.mode = mode
        self.geometry = MobileGeometry(self.urdf, root, self.origin, native_limits)
        self.last_details = {}

    def _create(self, state, active, tools):
        import yaml

        from embodied_studio.policies.planning.curobo_planner import CuroboPlanner

        config = r1pro_planner_config(self.assets, self.urdf, state, active_joints=active, tool_frames=tools)
        json.dumps(config, allow_nan=False)  # Non-finite joint state fails before the planner reads it.
        groups = sorted({name.rsplit("_joint", 1)[0] for name in active})
        path = self.output / f"r1pro-{'-'.join(groups)}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return CuroboPlanner(
            robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
            active_joints_name=list(active),
            dt=self.dt,
            yml_path=str(path),
            scene_model=self.world,
            num_trajopt_seeds=4,
        )

    def _record(self, record):
        with (self.output / "planning.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def validate_current(self, state, measured):
        return self.geometry.check_measured(state, measured)

    def _goal(self, planner, targets):
        from curobo.types import GoalToolPose, Pose
        import torch

        poses = {}
        for side, target in targets.items():
            p, q = planner.world_to_base(np.asarray(self.origin), np.asarray(target))
            poses[side + "_eef_link"] = Pose(
                position=torch.tensor([p.tolist()], device=planner.device_cfg.device, dtype=torch.float32),
                quaternion=torch.tensor([q.tolist()], device=planner.device_cfg.device, dtype=torch.float32),
            )
        return GoalToolPose.from_poses(poses, ordered_tool_frames=planner.tool_frames, num_goalset=1)

    def _solve(self, planner, current, targets):
        """The IK solutions to try stepping to from current, best first; empty when no seed succeeds.

        The solver ranks the successful solutions of its seeds by cost. Those whose largest joint step stays
        within MAX_IK_JOINT_JUMP come in that order, less any within START_TOLERANCE_RAD of an earlier one, so the
        solver's own choice is tried first. Near a singular pose, such as the stretched arm of the R1 Pro's zero
        pose, two elbow branches reach a waypoint about equally near, and only one may continue to the target;
        _local_ik_path then tries the other. With none within the limit, the nearest alone is returned, and
        _local_ik_path rejects its jump.
        """
        result = planner.ik_solver.solve_pose(
            goal_tool_poses=self._goal(planner, targets),
            current_state=planner.joint_state(current),
            return_seeds=planner.IK_SEEDS,
        )
        if not planner.succeeded(result.success):
            return []
        values = planner.active_joints(result.js_solution)
        success = np.asarray(result.success.detach().cpu(), dtype=bool).reshape(-1)
        solutions = values.reshape(-1, values.shape[-1])[success]  # best-ranked first
        steps = joint_distance(solutions, current)  # _local_ik_path picks the equivalent endpoint of a turn
        if not np.any(steps <= MAX_IK_JOINT_JUMP):
            return [solutions[int(np.argmin(steps))]]
        candidates = []
        for solution in solutions[steps <= MAX_IK_JOINT_JUMP]:
            if all(joint_distance(solution, other) > START_TOLERANCE_RAD for other in candidates):
                candidates.append(solution)
        return candidates

    def _local_ik_path(self, planner, state, active, current, bounds, kinds, starts, effective, count):
        # Cartesian distance is not a bound on joint displacement near a
        # singularity. Subdivide a rejected interval without relaxing the
        # branch/FK/limit checks or changing the requested Cartesian endpoint.
        # When the rest of the path fails from a waypoint's solution, its next
        # solution is tried. An interval is bisected when the solver's own
        # choice fails its checks.
        path = [current]
        audit = {
            "query_limit": 64,
            "subdivision_depth_limit": 6,
            "joint_increment_limit_rad": MAX_IK_JOINT_JUMP,
            "queries": [],
            "accepted_waypoints": 0,
            "rejected_queries": 0,
            "bisections": 0,
            "backtracks": 0,
            "native_actions_emitted_by_planner": 0,
            "scope": "IK queries and accepted planning waypoints, not executed actions",
        }
        self.last_details["local_ik"] = audit
        failure = {}

        def interval(low, high, depth, rest):
            # rest plans the remainder of the path from the waypoint at high.
            if len(audit["queries"]) >= audit["query_limit"]:
                failure.update(reason="IKQueryLimit", stop_reason="query_limit")
                return False
            waypoint = {
                side: interpolate_grasp(starts[side], goal, high, grasp_offset=0.0) for side, goal in effective.items()
            }
            query = {"from_fraction": low, "to_fraction": high, "subdivision_depth": depth}
            audit["queries"].append(query)
            first = {"status": "IKFail"}  # the solver's own choice
            for index, solution in enumerate(self._solve(planner, path[-1], waypoint)):
                candidate = {}
                try:
                    selected = np.asarray(nearest_revolute_goal(path[-1], solution, bounds, kinds))
                except ValueError:
                    candidate["status"] = "IKJointLimits"
                else:
                    candidate["max_joint_increment_rad"] = float(np.max(np.abs(selected - path[-1])))
                    if candidate["max_joint_increment_rad"] > audit["joint_increment_limit_rad"]:
                        candidate["status"] = "IKBranchJump"
                    else:
                        errors = self.geometry.check_targets({**state, **dict(zip(active, selected))}, waypoint)
                        if any(pose_disagrees(e) for e in errors.values()):
                            candidate.update(status="FKRejected", errors=errors)
                        else:
                            candidate["status"] = "accepted"
                if index == 0:
                    first = candidate
                if index == 0 or candidate["status"] == "accepted":
                    query.pop("errors", None)  # One solution per query: the solver's own choice or the accepted one.
                    query.update(candidate)
                if candidate["status"] != "accepted":
                    continue
                path.append(selected)
                audit["accepted_waypoints"] += 1
                if rest():
                    return True
                path.pop()
                audit["backtracks"] += 1
                query["backtracks"] = query.get("backtracks", 0) + 1
                if failure["stop_reason"] == "query_limit":
                    return False
            if first["status"] == "accepted":
                return False  # The waypoint was reached; the rest failed from each of its solutions.
            query.pop("max_joint_increment_rad", None)
            query.update(first)
            audit["rejected_queries"] += 1
            if depth >= audit["subdivision_depth_limit"]:
                failure.update(reason=first["status"], stop_reason="subdivision_depth_limit")
                return False
            audit["bisections"] += 1
            middle = (low + high) / 2
            return interval(low, middle, depth + 1, lambda: interval(middle, high, depth + 1, rest))

        def segment(i):
            return i == count or interval(i / count, (i + 1) / count, 0, lambda: segment(i + 1))

        if not segment(0):
            self.last_details["reason"] = failure["reason"]
            audit["stop_reason"] = failure["stop_reason"]
            return None  # Even accepted prefixes remain unexecuted.
        return np.asarray(path)

    def pose(self, state, targets):
        """Plan requested arm poses; other robot components retain their state."""
        from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import ARM_JOINTS

        active = [name for side in targets for name in ARM_JOINTS[side]]
        bounds, kinds = self.geometry.limits(active)
        current = np.array([state[name] for name in active])
        planner = self._create(state, active, [side + "_eef_link" for side in targets])
        self.last_details = {
            "backend": self.mode,
            "status": "planning_failed",
            "partial": False,
            "collision_scope": "same-robot spheres and preset support world; no other-robot "
            "or carried-object guarantee",
        }
        try:
            effective = targets
            if self.mode == "eef_step":
                from transforms3d.quaternions import mat2quat

                planner.attach_ik_solver()
                starts, effective, details = {}, {}, {}
                for side, target in targets.items():
                    matrix = self.geometry.matrix(state, side)
                    starts[side] = np.r_[matrix[:3, 3], mat2quat(matrix[:3, :3])]
                    effective[side], details[side] = bounded_target(starts[side], target, grasp_offset=0.0)
                self.last_details.update(steps=details, partial=any(v["partial"] for v in details.values()))
                count = max(
                    [1]
                    + [
                        max(
                            math.ceil(v["step_translation_m"] / WAYPOINT_TRANSLATION),
                            math.ceil(v["step_rotation_rad"] / WAYPOINT_ROTATION),
                        )
                        for v in details.values()
                    ]
                )
                positions = self._local_ik_path(
                    planner, state, active, current, bounds, kinds, starts, effective, count
                )
                if positions is None:
                    return None
            else:
                from embodied_studio.policies.planning.planning_diagnostics import (
                    capture_ik_attempts,
                    planning_diagnostics,
                )

                with capture_ik_attempts(planner.motion_planner.ik_solver) as attempts:
                    result = planner.motion_planner.plan_pose(
                        goal_tool_poses=self._goal(planner, targets),
                        current_state=planner.joint_state(current),
                        max_attempts=5,
                        enable_graph_attempt=5,
                    )
                self.last_details["diagnostics"] = planning_diagnostics(result, ik_attempts=attempts)
                if result is None or not planner.succeeded(result.success):
                    return None
                positions = planner.active_trajectory(result.get_interpolated_plan())
                nearby = nearest_revolute_goal(current, positions[-1], bounds, kinds)
                self.last_details["original_quality"] = trajectory_metrics(positions, current, bounds)
                self.last_details["branch_replanned"] = bool(np.max(np.abs(positions[-1] - nearby)) > 1e-5)
                if self.last_details["branch_replanned"]:
                    replan = planner.plan_joint(current, nearby)
                    if replan["status"] != "Success":
                        self.last_details["reason"] = "BranchReplanFailed"
                        return None
                    positions = replan["position"]
                    if np.max(np.abs(positions[-1] - nearby)) > 0.001:
                        self.last_details["reason"] = "BranchEndpointMismatch"
                        return None
            quality = trajectory_metrics(positions, current, bounds)
            errors = self.geometry.check_targets({**state, **dict(zip(active, positions[-1]))}, effective)
            self.last_details.update(quality=quality, endpoint_fk=errors)
            if (
                quality["start_error_rad"] > START_TOLERANCE_RAD
                or not quality["within_joint_limits"]
                or any(pose_disagrees(e) for e in errors.values())
            ):
                self.last_details["reason"] = "TrajectoryQualityRejected"
                return None
            self.last_details.update(
                status="planned", effective_targets={k: list(map(float, v)) for k, v in effective.items()}
            )
            return resample_joint_path(active, positions, state, self.dt)
        finally:
            self._record(self.last_details)
            del planner
            gc.collect()

    def joints(self, state, goal):
        """Plan base/torso/arms as one joint-space trajectory for coordinated execution."""
        # Explicit base turns and torso targets keep their requested values;
        # never normalize their branches or turn an arm-only action into locomotion.
        names = list(goal)
        bounds, kinds = self.geometry.limits(names)
        if any(not lo <= goal[n] <= hi for n, (lo, hi) in zip(names, bounds)):
            self.last_details = {"status": "planning_failed", "reason": "JointGoalLimits"}
            return None
        planner = self._create(state, names, ["left_eef_link", "right_eef_link"])
        try:
            result = planner.plan_joint([state[name] for name in names], list(goal.values()))
            self._record(
                {
                    "phase": "coordinated",
                    "status": result["status"],
                    "joints": names,
                    "diagnostics": result.get("diagnostics"),
                }
            )
            if result["status"] != "Success":
                return None
            positions = result["position"]
        finally:
            del planner
            gc.collect()
        metrics = trajectory_metrics(positions, [state[n] for n in names], bounds)
        if not metrics["within_joint_limits"] or metrics["start_error_rad"] > START_TOLERANCE_RAD:
            return None
        self._record({"backend": self.mode, "phase": "coordinated", "quality": metrics})
        return resample_joint_path(names, positions, state, self.dt)
