"""Run the shared EEF motion surface for one dual-arm ARX, alone or within a team.

Cartesian parsing, planning and arm-before-gripper timing come from EefMotion, path sampling and
execution feedback from with_motion_feedback; this executor adds the robot identity and the
shared-clock execution.
"""

from copy import copy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from embodied_studio.policies.control.actions import Action, ActionChunk, ActionSpec, Observation
from embodied_studio.policies.control.gripper_command import commanded_gripper_goals, drive_pair, drive_positions
from embodied_studio.policies.failures import InfrastructureFailure, InvalidReply
from embodied_studio.policies.planning.motion_backend import STEP_LIMIT_REASON, validate_mode

# What one env step actually delivers. A step target lands only if the joint can
# accelerate and brake inside the step; measured over 3494 planned moves, under 1%
# land more than 100 mm off target up to 0.054 rad per step, 62% miss at 0.081,
# so 0.05 is the last clean value (the 5 rad/s actuator ceiling would declare 0.2).
_TRACKED_ARM_STEP_RAD = 0.05


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _declared_step(span: float, per_step: float) -> float | None:
    """Per-step budget for one arm joint: the smaller of the actuator ceiling and the tracked step."""
    if not np.isfinite(per_step) or per_step <= 0:
        return None
    per_step = min(per_step, _TRACKED_ARM_STEP_RAD)
    if per_step >= span:
        return None
    return float(per_step)


def _gripper_step(per_step: float) -> float | None:
    """Per-step budget of the normalized jaw: the share of its travel the finger speed covers in one step."""
    if not np.isfinite(per_step) or per_step <= 0:
        return None
    return float(min(1.0, per_step))


def _positive_rate(name: str, value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        raise InfrastructureFailure(
            f"The environment reported {name}={value!r}; it must be finite and > 0. "
            "Check the observation section of the environment config."
        )
    return float(value)


def action_spec_for(task_env: Any) -> ActionSpec:
    """Read bounds, rate and mounting from the live dual-ARX embodiment."""
    manager = getattr(task_env, "robot_manager", None)
    if manager is None:
        raise RuntimeError("The task environment has no robot_manager to derive action bounds from")
    labels: list[str] = []
    low: list[float] = []
    high: list[float] = []
    max_step: list[float | None] = []
    sides: list[str] = []
    mount_poses: dict[str, Any] = {}
    control_hz = _positive_rate("collect_freq", float(getattr(task_env.obs_manager, "collect_freq", 0.0)))
    for index, robot in enumerate(manager.robot_list):
        if robot.type != "target":
            continue
        side = str(robot.arm_name).removesuffix("_arm")
        sides.append(side)
        mount_pose = getattr(robot, "entity_origin_pose", None)
        if mount_pose is not None:
            mount_poses[side] = mount_pose
        asset = manager.robot_key[index]
        limits = _as_numpy(asset.data.soft_joint_pos_limits[0, robot.arm_joint_indices])
        names = tuple(str(name) for name in robot.arm_joints_name)
        if limits.shape != (len(names), 2):
            raise RuntimeError(f"{side} joint limits have shape {limits.shape}, expected {(len(names), 2)}")
        velocities = _as_numpy(asset.data.joint_vel_limits[0, robot.arm_joint_indices])
        if velocities.shape != (len(names),):
            raise RuntimeError(f"{side} joint velocity limits have shape {velocities.shape}, expected {(len(names),)}")
        labels.extend(f"{side}_{name}" for name in names)
        low.extend(float(value) for value in limits[:, 0])
        high.extend(float(value) for value in limits[:, 1])
        max_step.extend(
            _declared_step(float(hi - lo), float(vel) / control_hz)
            for lo, hi, vel in zip(limits[:, 0], limits[:, 1], velocities, strict=True)
        )
        jaw_speed = float(robot.gripper_speed)
        labels.append(f"{side}_gripper")
        low.append(0.0)
        high.append(1.0)
        max_step.append(_gripper_step(jaw_speed / control_hz / (robot.gripper_scale[1] - robot.gripper_scale[0])))
    poses = {side: tuple(float(v) for v in _as_numpy(value).reshape(-1)) for side, value in mount_poses.items()}
    spec = ActionSpec(
        labels=tuple(labels),
        low=np.asarray(low, dtype=np.float64),
        high=np.asarray(high, dtype=np.float64),
        control_hz=control_hz,
        max_step=tuple(max_step),
        mount_poses=poses,
    )
    if tuple(sides) != ("left", "right") or len(spec.labels) != 14:
        raise RuntimeError(
            "The desktop executor expects a dual 6-DoF ARX X5 enumerated left then right, matching the "
            f"joint channel order; got sides={sides}, dimensions={len(spec.labels)}"
        )
    return spec


class DesktopGroupExecutor:
    def __init__(self, task_env, group, output, settings):
        from embodied_studio.policies.control import eef_step
        from embodied_studio.policies.control.eef_motion import EefMotion
        from embodied_studio.policies.control.motion_feedback import with_motion_feedback
        from embodied_studio.policies.planning import eef_planner

        self.env, self.manager, self.group = task_env, task_env.robot_manager, group
        self.mode = validate_mode(settings["planning_mode"])
        self.last_action = None
        self.execution_feedback = None
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if group.preset != "arx_x5" or len(group.arm_indices) != 2:
            raise ValueError("The desktop executor requires a dual-arm ARX X5 group")
        self.robots = [self.manager.robot_list[i] for i in group.arm_indices]
        self.assets = [self.manager.robot_key[i] for i in group.arm_indices]
        # A read-only view gives the shared action declaration local left/right
        # names. Never rename the live RobotManager.
        views = [copy(robot) for robot in self.robots]
        for side, robot in zip(("left", "right"), views):
            robot.arm_name = side + "_arm"
        view = SimpleNamespace(
            robot_manager=SimpleNamespace(robot_list=views, robot_key=self.assets), obs_manager=task_env.obs_manager
        )
        spec = action_spec_for(view)
        planner_module = eef_step if self.mode == "eef_step" else eef_planner
        options = {} if self.mode == "eef_step" else {"mode": self.mode}
        self.planner = planner_module.planner_for_environment(
            task_env,
            self.output / "planner-events.jsonl",
            robots_by_arm=dict(zip(("left", "right"), self.robots)),
            use_task_world=settings["use_task_planning_world"],
            **options,
        )
        policy_type = eef_step.with_eef_step(EefMotion) if self.mode == "eef_step" else EefMotion
        policy_type = with_motion_feedback(policy_type, self.output / "execution-feedback.jsonl")
        self.mount_poses = spec.mount_poses
        self.motion = policy_type(
            action_spec=spec,
            planner=self.planner,
            max_motion_seconds=settings["max_motion_seconds"],
            gripper_dwell_step=float(settings["gripper_dwell_step"]),
        )
        if self.mode == "eef_step":
            self.motion.gripper_goals.update(
                commanded_gripper_goals(task_env, dict(zip(("left", "right"), group.arm_indices)))
            )
        self.pending = []
        self.last_control = {}
        self._queue_action(Action(data=self.motion.held_action_data(self.observation_object())))

    def observation_object(self):
        state = {}
        for side, robot in zip(("left", "right"), self.robots):
            state[side + "_arm_joint_state"] = self.manager.get_joint(robot, [0])[0]
            state[side + "_ee_pose"] = self.manager.get_real_endpose(robot, [0], is_relative=False)[0]
            physical = float(self.manager.get_end_effector_real_val(robot, [0])[0][0])
            low, high = robot.gripper_scale
            normalized = (physical - low) / (high - low)
            state[side + "_ee_joint_state"] = np.array(
                [normalized if robot.gripper_move["sign"] == 1 else 1 - normalized]
            )
        return Observation(state=state, extra={"env_step": int(self.env.take_action_cnt[0])})

    def observation(self):
        observation = self.observation_object()
        return {
            "hands": {
                side: {
                    **self.motion.measured_values(observation, side),
                    "gripper": self.motion.measured_gripper(observation, side),
                }
                for side in ("left", "right")
            },
            "arm_joints_rad": {
                side: observation.state[side + "_arm_joint_state"].tolist() for side in ("left", "right")
            },
        }

    def _queue_action(self, action):
        self.last_action = action
        control = {}
        for side, robot in zip(("left", "right"), self.robots):
            arm_key = self.manager.process_name(robot.arm_name)
            gripper_key = self.manager.process_name(robot.gripper_name)
            control[arm_key] = {"position": action.data[side + "_arm_joint_state"].tolist()}
            fraction = float(np.clip(action.data[side + "_ee_joint_state"][0], 0, 1))
            control[gripper_key] = {"position": drive_positions(robot, fraction)}
        # Retain the existing per-physics-step interpolation; invoke it only on this group's channels.
        self.pending = self.env.process_control_info(control, 0)
        self.last_control = self.pending[-1]

    def before_physics(self):
        import torch

        if not self.last_control:
            return
        control = self.pending.pop(0) if self.pending else self.last_control
        # The next interpolation reads these back: a repeated arm target or jaw goal is held,
        # not restarted from the measured joints or opening.
        history = self.manager.control_manager.prev_control[0]
        for robot, asset in zip(self.robots, self.assets):
            arm = control[self.manager.process_name(robot.arm_name)]
            primary = float(control[self.manager.process_name(robot.gripper_name)]["position"][0])
            jaw = drive_pair(robot, primary)
            history[self.manager.process_name(robot.arm_name)] = {"position": list(arm["position"]), "velocity": 0}
            history[self.manager.process_name(robot.gripper_name)] = {"position": jaw, "velocity": 0}
            env_ids = torch.tensor([0], device=asset.device, dtype=torch.int32)
            for ids, values in ((robot.arm_joint_indices, arm["position"]), (robot.gripper_joint_indices, jaw)):
                target = torch.tensor([values], device=asset.device, dtype=torch.float32)
                asset.set_joint_position_target(target, joint_ids=ids, env_ids=env_ids)
                asset.set_joint_velocity_target(torch.zeros_like(target), joint_ids=ids, env_ids=env_ids)

    def hold(self):
        self.pending = []
        # Preserve the final target and jaw squeeze when a teammate is still moving.

    def safe_hold(self):
        self.pending = []
        self._queue_action(Action(data=self.motion.held_action_data(self.observation_object())))

    def after_execution(self, *, terminal=False):
        if self.last_action is None:
            return None
        observation = self.observation_object()
        if getattr(self.motion, "tracking", None) is None:
            from embodied_studio.policies.planning.motion_quality import TrackingMonitor

            self.motion.tracking = {
                side: TrackingMonitor(observation.state[side + "_arm_joint_state"]) for side in ("left", "right")
            }
            self.motion.tracking_motion = False
        result = self.motion.after_execution(self.last_action, observation, terminal=terminal)
        self.execution_feedback = self.motion.motion_feedback
        return result

    def prepare(self, arguments):
        """Plan a move_eef call before any physics; InvalidReply means the model must correct it."""
        motion = self.motion
        # Planning latches targets and jaw goals; keep them out of the robot's state until it runs.
        before = (dict(motion.last_targets), dict(motion.gripper_goals))
        outcome = motion.plan_motion(arguments, self.observation_object(), self.last_action.data)
        latched = (dict(motion.last_targets), dict(motion.gripper_goals))
        motion.last_targets, motion.gripper_goals = before
        if outcome.chunk is None and outcome.repairable:
            raise InvalidReply(outcome.tool_result)
        return outcome, latched

    def run(self, prepared):
        """Execute a prepared move_eef on the shared clock; the result names one of the feedback statuses."""
        outcome, latched = prepared
        if outcome.chunk is None:
            return {"status": "refused", "reason": outcome.tool_result}
        self.motion.last_targets, self.motion.gripper_goals = latched
        self.motion.begin_execution(self.observation_object(), outcome.chunk)
        for action in outcome.chunk.actions:
            yield lambda a=action: self._queue_action(a)
        steps = outcome.chunk.meta.get("trace", {}).get("eef_step", {})
        shortened = any(item.get("partial") for item in steps.values())
        return {
            "status": "partial" if shortened else "completed",
            **({"reason": STEP_LIMIT_REASON} if shortened else {}),
            "arrival": self.motion.arrival(self.observation_object()),
            "gripper_deferred": sorted(arm for arm, item in steps.items() if item.get("gripper_deferred")),
            "trace": outcome.chunk.meta.get("trace"),
            "execution_feedback": self.execution_feedback,
        }

    def wait(self, steps):
        observation = self.observation_object()
        # Hold the last commanded joint targets and jaw goals (before any move, the hold queued at the start):
        # re-holding the measured joints would let a held load sink at every wait. The next move plans each
        # arm it moves from where that arm is.
        held = Action(data={name: value.copy() for name, value in self.last_action.data.items()})
        self.motion.last_targets = {}
        self.motion.begin_execution(observation, ActionChunk(actions=[held], meta={"trace": {"tool": "wait"}}))
        command = partial(self._queue_action, held)
        for _ in range(steps):
            yield command
        return {"status": "completed", "phase": "wait"}

    def close(self):
        self.planner.close()
