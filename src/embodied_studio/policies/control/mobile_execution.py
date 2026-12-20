"""Physical R1 Pro action streams; the caller owns the shared simulation clock."""

import json
import math
from pathlib import Path

import numpy as np

from embodied_studio.policies.decisions.mobile_actions import MobileAction
from embodied_studio.policies.eef_pose import r1_pose_to_values, r1_values_to_pose
from embodied_studio.policies.failures import InvalidReply
from embodied_studio.policies.planning.motion_backend import STEP_LIMIT_REASON, validate_mode
from embodied_studio.policies.planning.motion_quality import (
    TRACKING_BAD_SAMPLES,
    TRACKING_STOP_REASON,
    TRACKING_TOLERANCE_RAD,
    pose_error,
    pose_matrix,
)
from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import (
    ARM_JOINTS,
    BASE_ACCELERATION,
    BASE_JOINTS,
    GRIPPER_JOINTS,
    GRIPPER_TRAVEL_M,
    TORSO_JOINTS,
)

# The hold after each gripper motion.
GRIPPER_SETTLE_SECONDS = 0.5


class MobileExecutor:
    def __init__(
        self, articulation, asset_directory, output, *, dt, origin, motion_mode, world, max_motion_seconds, history
    ):
        self.asset, self.dt = articulation, float(dt)
        self.output, self.asset_directory = Path(output), Path(asset_directory)
        self.origin, self.world = np.asarray(origin, dtype=float), world
        self._control, self._gripper_keys = history
        self.max_motion_seconds = None if max_motion_seconds is None else float(max_motion_seconds)
        if self.dt <= 0 or (
            self.max_motion_seconds is not None
            and (not math.isfinite(self.max_motion_seconds) or self.max_motion_seconds <= 0)
        ):
            raise ValueError("Mobile execution cadence and budgets must be positive")
        self.joint_ids = {name: i for i, name in enumerate(self.asset.joint_names)}
        self.base_names, self.torso_names = tuple(BASE_JOINTS), tuple(TORSO_JOINTS)
        self.base_accelerations = dict.fromkeys(self.base_names[:2], BASE_ACCELERATION)
        self.gripper_names, self.arm_names = GRIPPER_JOINTS, ARM_JOINTS
        required = set(self.base_names + self.torso_names) | {j for names in GRIPPER_JOINTS.values() for j in names}
        if required - self.joint_ids.keys():
            raise ValueError("R1 Pro native articulation is missing required control joints")
        self.base_id = self.asset.find_bodies("base_link")[0][0]
        self.hand_ids = {side: self.asset.find_bodies(f"{side}_eef_link")[0][0] for side in ("left", "right")}
        self.motion_mode = validate_mode(motion_mode)
        self.output.mkdir(parents=True, exist_ok=True)
        self.execution_feedback = None
        self._commanded = {}
        self._tracking_previous = None
        self._tracking_travel = None
        self._bad_samples = 0
        self._partial_sides = set()
        self._arrival = {}
        self._planner = None
        self.last_phase = None

    @property
    def planner(self):
        if self._planner is None:
            from embodied_studio.policies.planning.mobile_planner import MobilePlanner

            bounds = self.asset.data.soft_joint_pos_limits[0].detach().cpu().tolist()
            self._planner = MobilePlanner(
                self.asset_directory,
                self.output / "planner",
                dt=self.dt,
                origin=self.origin,
                world=self.world,
                mode=self.motion_mode,
                native_limits=dict(zip(self.asset.joint_names, bounds)),
            )
        return self._planner

    def state(self):
        return dict(zip(self.asset.joint_names, self.asset.data.joint_pos[0].detach().cpu().tolist()))

    def observation(self):
        pose = self.asset.data.body_link_pose_w[0, self.base_id].detach().cpu().numpy()
        q = pose[3:]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        joints = self.state()
        hands = {}
        for side, body in self.hand_ids.items():
            hand = self.asset.data.body_link_pose_w[0, body].detach().cpu().numpy()
            hands[side] = {
                **r1_pose_to_values(hand),
                "gripper": float(np.mean([joints[n] / GRIPPER_TRAVEL_M for n in self.gripper_names[side]])),
            }
        return {
            "base": {"x_m": float(pose[0]), "y_m": float(pose[1]), "yaw_deg": math.degrees(yaw)},
            "torso": {f"joint{i + 1}_rad": joints[name] for i, name in enumerate(self.torso_names)},
            "hands": hands,
            "arm_joints_rad": {side: [joints[name] for name in self.arm_names[side]] for side in ("left", "right")},
            "joint_positions": joints,
        }

    def measured_poses(self):
        return {
            side: self.asset.data.body_link_pose_w[0, body].detach().cpu().numpy()
            for side, body in self.hand_ids.items()
        }

    def after_execution(self, *, terminal=False):
        state = self.state()
        names = [*self.base_names, *self.torso_names, *self.arm_names["left"], *self.arm_names["right"]]
        measured = np.array([state[n] for n in names])
        commanded = np.array([self._commanded.get(n, state[n]) for n in names])
        previous = self._tracking_previous if self._tracking_previous is not None else measured
        increment = np.abs(measured - previous)
        self._tracking_travel = increment if self._tracking_travel is None else self._tracking_travel + increment
        self._tracking_previous = measured
        error = np.abs(measured - commanded)
        limits = np.array([0.03 if n in self.base_names[:2] else TRACKING_TOLERANCE_RAD for n in names])
        self._bad_samples = self._bad_samples + 1 if np.any(error > limits) else 0
        stopped = self._bad_samples >= TRACKING_BAD_SAMPLES and not terminal and self.last_phase != "wait"
        self.execution_feedback = {
            "event": "executed_control",
            "backend": self.motion_mode,
            "joint_names": names,
            "joint_tracking_error": error.tolist(),
            "measured_total_travel": self._tracking_travel.tolist(),
            "units": ["m" if n in self.base_names[:2] else "rad" for n in names],
            "consecutive_bad_samples": self._bad_samples,
            "task_terminal": bool(terminal),
            "remaining_motion_stopped": stopped,
            "phase": self.last_phase,
        }
        with (self.output / "execution-feedback.jsonl").open("a") as stream:
            stream.write(json.dumps(self.execution_feedback, allow_nan=False) + "\n")
        if stopped:
            return {"reason": TRACKING_STOP_REASON, **self.execution_feedback}
        return None

    def _write(self, positions=None, velocities=None):
        import torch

        env_ids = torch.tensor([0], dtype=torch.int32, device=self.asset.device)
        for values, setter in (
            (positions, self.asset.set_joint_position_target),
            (velocities, self.asset.set_joint_velocity_target),
        ):
            if values:
                ids = [self.joint_ids[name] for name in values]
                tensor = torch.tensor([list(values.values())], dtype=torch.float32, device=self.asset.device)
                setter(tensor, joint_ids=ids, env_ids=env_ids)

    def hold(self):
        # Position targets are retained. In particular, no Cartesian hand hold
        # fights a base-only command, and no physical object is attached.
        self._write(velocities={name: 0.0 for name in self.joint_ids})
        state = self.state()
        self._commanded.update({name: state[name] for name in self.base_names})

    def safe_hold(self):
        state = self.state()
        positions = {n: state[n] for n in (*self.torso_names, *self.arm_names["left"], *self.arm_names["right"])}
        self._commanded.update(positions)
        self._write(positions)
        self.hold()

    def _base_goal(self, action, observation):
        base = observation["base"]
        goal = action.base_goal(base["x_m"], base["y_m"], math.radians(base["yaw_deg"]))
        from transforms3d.quaternions import quat2mat

        rotation = quat2mat(self.origin[3:])
        xyz = rotation.T @ (np.array([goal[0], goal[1], self.origin[2]]) - self.origin[:3])
        origin_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        current = self.state()[self.base_names[2]]
        yaw = goal[2] - origin_yaw
        # Preserve the requested turn magnitude, including turns crossing pi.
        call_yaw = math.radians(base["yaw_deg"]) - origin_yaw
        yaw += math.tau * round((current - call_yaw) / math.tau)
        return dict(zip(self.base_names, [float(xyz[0]), float(xyz[1]), yaw]))

    def _write_path_sample(self, names, positions, velocities):
        state = self.state()
        position_targets, velocity_targets = {}, {}
        for name, target, velocity in zip(names, positions, velocities):
            if name in self.base_names:
                limit = 1.0 if name == self.base_names[2] else 0.75
                velocity_targets[name] = float(np.clip(velocity + 4.0 * (target - state[name]), -limit, limit))
            else:
                position_targets[name], velocity_targets[name] = float(target), float(velocity)
        self._commanded.update(dict(zip(names, map(float, positions))))
        self._write(position_targets, velocity_targets)

    def _trajectory(self, names, positions, velocities):
        for positions_i, velocities_i in zip(positions, velocities):
            yield lambda p=positions_i.copy(), v=velocities_i.copy(): self._write_path_sample(names, p, v)
        # The final target persists; feed-forward velocities do not.
        self.hold()

    def _interpolate(self, goal, *, speed, starts=None, accelerations=None):
        names = list(goal)
        state = {**self.state(), **(starts or {})}
        start, target = np.array([state[n] for n in names]), np.array(list(goal.values()))
        travel = np.abs(target - start)
        # Quintic interpolation has peak slope 1.875 and peak acceleration 10 / sqrt(3) times the travel over
        # the squared duration. The duration comes from the nominal speed, which bounds the commanded speed,
        # and from each joint's acceleration bound in accelerations, which a short move would otherwise exceed.
        duration = max(self.dt, float(np.max(travel)) * 1.875 / speed)
        for name, distance in zip(names, travel):
            if accelerations and name in accelerations:
                duration = max(duration, math.sqrt(10 / math.sqrt(3) * float(distance) / accelerations[name]))
        bounds, _ = self.planner.geometry.limits(names)
        if any(not lo <= goal[n] <= hi for n, (lo, hi) in zip(names, bounds)):
            raise ValueError("Requested mobile joint goal is outside native limits")
        count = max(1, math.ceil(duration / self.dt))
        duration = count * self.dt
        for step in range(1, count + 1):
            t = step / count
            factor, derivative = 10 * t**3 - 15 * t**4 + 6 * t**5, (30 * t**2 - 60 * t**3 + 30 * t**4) / duration
            p, v = start + factor * (target - start), derivative * (target - start)
            yield lambda p=p, v=v: self._write_path_sample(names, p, v)
        self.hold()

    def _finger_starts(self, goal):
        """Each finger's path starts at its last drive target while that target is ahead of the measured opening
        towards the goal, and at the measured opening otherwise, as the ARX jaw does (process_control_info). A
        finger blocked by a held object thus keeps pressing with its force cap, and a repeated goal holds
        instead of restarting at the object's surface, which would unload the grip; a reversal starts at once.
        """
        state = self.state()
        targets = self.asset.data.joint_pos_target[0].detach().cpu().tolist()
        starts = {}
        for name, value in goal.items():
            measured, previous = state[name], targets[self.joint_ids[name]]
            starts[name] = previous if (previous - measured) * (value - measured) > 0 else measured
        return starts

    def _arm_targets(self, action, observation):
        targets = {}
        for side in ("left", "right"):
            fields = {
                k[len(side) + 1 :]: v
                for k, v in action.targets.items()
                if k.startswith(side + "_") and not k.endswith("_gripper")
            }
            if fields:
                values = {**observation["hands"][side], **fields}
                targets[side] = r1_values_to_pose(values).tolist()
        return targets

    def _track_arms(self, targets):
        """Close the loop on measured world poses, including passive-base motion.

        Each correction uses the same collision planner and normal native joint
        drives. The outer stream's existing motion-time budget covers every
        correction and settling step.
        """
        self.planner.validate_current(self.state(), self.measured_poses())
        path = self.planner.pose(self.state(), targets)
        if path is None:
            return {
                "status": "planning_failed",
                "reason": "planning returned no trajectory for the arms; this does not establish that the pose "
                "is unreachable",
                "phase": "arms",
                "planning": self.planner.last_details,
            }
        details = self.planner.last_details
        self._partial_sides.update(side for side, item in details.get("steps", {}).items() if item["partial"])
        yield from self._trajectory(*path)
        for _ in range(max(1, math.ceil(0.2 / self.dt))):
            yield self.hold
        effective = details.get("effective_targets", targets)
        errors = {
            side: pose_error(pose_matrix(self.measured_poses()[side]), pose_matrix(target))
            for side, target in effective.items()
        }
        reached = all(e["position_error_m"] <= 0.004 and e["rotation_error_rad"] <= 0.04 for e in errors.values())
        for side, target in targets.items():
            error = pose_error(pose_matrix(self.measured_poses()[side]), pose_matrix(target))
            self._arrival[side] = {
                "position_mm": round(error["position_error_m"] * 1000, 1),
                "angle_deg": round(math.degrees(error["rotation_error_rad"]), 1),
            }
        return {
            "status": "completed" if reached else "tracking_failed",
            **({} if reached else {"reason": "the hands did not settle on the target"}),
            "phase": "arms",
            "partial": bool(self._partial_sides),
            "measured_endpoint_errors": errors,
            "planning": details,
        }

    def _phases(self, action):
        initial_observation = self.observation()
        base_goal = self._base_goal(action, initial_observation) if action.base else {}
        torso_goal = {self.torso_names[int(name[5]) - 1]: value for name, value in action.torso.items()}
        for phase in action.phases():
            self.last_phase = phase
            if phase == "base":
                yield from self._interpolate(base_goal, speed=0.3, accelerations=self.base_accelerations)
            elif phase == "torso":
                yield from self._interpolate(torso_goal, speed=0.5)
            elif phase == "arms":
                result = yield from self._track_arms(self._arm_targets(action, self.observation()))
                if result["status"] != "completed":
                    return result
            elif phase == "coordinated":
                if self.motion_mode == "eef_step":
                    # Local stepping cannot silently invoke a global whole-body planner.
                    return {
                        "status": "unsupported_action",
                        "reason": "eef_step uses sequential base/torso/arms; coordinated "
                        "whole-body motion is not supported",
                    }
                state = self.state()
                self.planner.validate_current(state, self.measured_poses())
                goal = {**base_goal, **torso_goal}
                if action.has_arm_pose:
                    # Solve requested EEFs at the explicitly requested future
                    # base/torso configuration, then plan ONE joint trajectory
                    # from the actual current state to that combined goal.
                    future = {**state, **goal}
                    path = self.planner.pose(future, self._arm_targets(action, initial_observation))
                    if path is None:
                        return {
                            "status": "planning_failed",
                            "reason": "planning returned no trajectory",
                            "phase": phase,
                        }
                    goal.update(dict(zip(path[0], map(float, path[1][-1]))))
                path = self.planner.joints(state, goal)
                if path is None:
                    return {"status": "planning_failed", "reason": "planning returned no trajectory", "phase": phase}
                yield from self._trajectory(*path)
            elif phase == "grippers":
                goal = {
                    name: value * GRIPPER_TRAVEL_M
                    for side, value in action.grippers.items()
                    for name in self.gripper_names[side]
                    if side not in self._partial_sides
                }
                if not goal:
                    continue
                # The evaluation records each gripper action from the last target sent.
                records = self._control.prev_control[0]
                for side, value in action.grippers.items():
                    if side not in self._partial_sides:
                        records[self._gripper_keys[side]] = {"position": [value * GRIPPER_TRAVEL_M] * 2, "velocity": 0}
                yield from self._interpolate(goal, speed=0.05, starts=self._finger_starts(goal))
                for _ in range(math.ceil(GRIPPER_SETTLE_SECONDS / self.dt)):
                    yield self.hold
        return {
            "status": "partial" if self._partial_sides else "completed",
            **({"reason": STEP_LIMIT_REASON} if self._partial_sides else {}),
            "gripper_deferred": sorted(self._partial_sides),
        }

    def prepare(self, arguments):
        """Parse a move_eef_mobile call and check its joint goals before any physics.

        InvalidReply means the model must correct the call.
        """
        try:
            action = MobileAction.parse(arguments)
        except ValueError as error:
            raise InvalidReply(str(error)) from None
        goals = {self.torso_names[int(name[5]) - 1]: value for name, value in action.torso.items()}
        if action.base:
            goals.update(self._base_goal(action, self.observation()))
        if goals:
            names = list(goals)
            bounds, _ = self.planner.geometry.limits(names)
            for name, (low, high) in zip(names, bounds):
                if not low <= goals[name] <= high:
                    label = next(
                        (f"torso.joint{i + 1}_rad" for i, n in enumerate(self.torso_names) if n == name), "base"
                    )
                    raise InvalidReply(f"{label} leaves the robot's joint limits [{low:.4f}, {high:.4f}]")
        return action

    def run(self, action):
        """Execute a prepared move_eef_mobile on the shared clock."""
        self._partial_sides = set()
        self._arrival = {}
        self._bad_samples = 0
        self._commanded = self.state()
        self.hold()
        phases = self._phases(action)
        steps = 0
        cap = None if self.max_motion_seconds is None else math.floor(self.max_motion_seconds / self.dt + 1e-8)
        try:
            while cap is None or steps < cap:
                try:
                    command = next(phases)
                except StopIteration as completed:
                    return {
                        **(completed.value or {}),
                        "mode": action.mode,
                        "elapsed_seconds": steps * self.dt,
                        "arrival": self._arrival,
                        "observation": self.observation(),
                    }
                steps += 1
                yield command
            return {
                "status": "motion_time_limit",
                "reason": f"stopped at the {self.max_motion_seconds:g} s motion time limit",
                "arrival": self._arrival,
                "mode": action.mode,
                "phase": self.last_phase,
                "elapsed_seconds": steps * self.dt,
                "observation": self.observation(),
            }
        finally:
            self.hold()
            phases.close()

    def wait(self, steps):
        self.last_phase = "wait"
        for _ in range(steps):
            yield self.hold
        return {"status": "completed", "phase": "wait"}
