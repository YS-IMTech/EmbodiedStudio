"""World-frame grasp-point motion surface for the dual-arm ARX: one move_eef call becomes a joint-path chunk."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from embodied_studio.policies import eef_pose as pose
from embodied_studio.policies.control.actions import (
    JOINT_CHANNELS,
    Action,
    ActionChunk,
    ActionSpace,
    ActionSpec,
    MotionOutcome,
    Observation,
)
from embodied_studio.policies.failures import InfrastructureFailure

Planner = Callable[..., Mapping[str, Any]]


class EefMotion:
    """The model names world-frame grasp-point dimensions; a planner turns them into joint paths.

    with_motion_feedback supplies the path sampling (`_arm_steps`, `_resample_path`).
    """

    def __init__(
        self,
        *,
        planner: Planner,
        action_spec: ActionSpec,
        max_motion_seconds: float | None,
        gripper_dwell_step: float,
    ) -> None:
        self.action_spec = action_spec
        self._planner = planner
        self._mount_poses = action_spec.mount_poses
        self._max_duration_s = max_motion_seconds
        self._gripper_dwell_step = gripper_dwell_step
        for key, value in (
            ("max_motion_seconds", self._max_duration_s),
            ("gripper_dwell_step", self._gripper_dwell_step),
        ):
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise InfrastructureFailure(f"{key} must be finite and > 0")
        limits = self._declared_step_limits()
        located = ActionSpace(JOINT_CHANNELS).offsets()
        self._arm_step_limits: dict[str, np.ndarray] = {}
        self._gripper_step_limits: dict[str, float] = {}
        for arm in pose.ARMS:
            start, size = located[f"{arm}_arm_joint_state"]
            self._arm_step_limits[arm] = limits[start : start + size]
            start, _ = located[f"{arm}_ee_joint_state"]
            # The declaration is the jaw's ceiling; the dwell asks for less than that.
            self._gripper_step_limits[arm] = min(float(limits[start]), self._gripper_dwell_step)
        self.reset()

    @property
    def _max_steps(self) -> int | float:
        if self._max_duration_s is None:
            return np.inf
        return max(1, int(np.ceil(self._max_duration_s * self.action_spec.control_hz)))

    def reset(self) -> None:
        self.last_targets: dict[str, np.ndarray] = {}
        self.gripper_goals: dict[str, float] = {}

    def _axis_bounds(self, label: str) -> tuple[float, float]:
        return pose.bounds(label, self._mount_poses)

    def arrival(self, observation: Observation) -> dict[str, dict[str, float]]:
        """How far each arm's grasp point ended up from the last requested target."""
        result = {}
        for arm, target in sorted(self.last_targets.items()):
            measured = self._measured_pose(observation, arm)
            if measured is None:
                continue
            reached, wanted = pose.pose_to_values(measured), pose.pose_to_values(target)
            offset = float(np.linalg.norm([reached[axis] - wanted[axis] for axis in pose.POSITION_AXES]))
            angle = pose.orientation_error_deg(measured[3:7], target[3:7])
            result[arm] = {"position_mm": round(offset * 1000, 1), "angle_deg": round(angle, 1)}
        return result

    @staticmethod
    def _measured_pose(observation: Observation, arm: str) -> np.ndarray | None:
        raw = np.asarray(observation.state.get(f"{arm}_ee_pose", []), dtype=np.float64).reshape(-1)
        if raw.size < 7 or not np.isfinite(raw[:7]).all():
            return None
        if float(np.linalg.norm(raw[3:7])) <= 1e-8:
            return None
        return raw[:7]

    def measured_values(self, observation: Observation, arm: str) -> dict[str, float] | None:
        measured = self._measured_pose(observation, arm)
        if measured is None:
            return None
        return pose.pose_to_values(measured)

    @staticmethod
    def measured_gripper(observation: Observation, arm: str) -> float:
        raw = np.asarray(observation.state.get(f"{arm}_ee_joint_state", [0.0]), dtype=np.float64).reshape(-1)
        return float(raw[0]) if raw.size else 0.0

    # -- motion --------------------------------------------------------------------------

    def plan_motion(
        self, arguments: Mapping[str, Any], observation: Observation, commanded: Mapping[str, np.ndarray]
    ) -> MotionOutcome:
        by_arm, error = self._parse_targets(arguments.get("targets"))
        if error:
            return self._repair(error)
        assert by_arm is not None

        paths: dict[str, np.ndarray] = {}
        target_poses: dict[str, np.ndarray] = {}
        for arm in sorted(by_arm):
            axes = {axis: value for axis, value in by_arm[arm].items() if axis != "gripper"}
            if not axes:
                continue
            measured = self.measured_values(observation, arm)
            if measured is None:
                raise InfrastructureFailure(
                    f"The simulator reported no usable {arm}_ee_pose; an absolute "
                    "Cartesian target cannot be built from a missing flange pose"
                )
            target_pose = pose.values_to_pose({**measured, **axes})
            path, failure = self._plan_arm(arm, target_pose)
            if failure is not None:
                return MotionOutcome(chunk=None, tool_result=f"{arm} arm: {failure.tool_result}")
            assert path is not None
            paths[arm] = path
            target_poses[arm] = target_pose

        grippers = {
            arm: (self.measured_gripper(observation, arm), overrides["gripper"])
            for arm, overrides in by_arm.items()
            if overrides.get("gripper") is not None
        }
        # The jaw moves only once the arm has arrived; closing in transit sweeps the
        # object away. The step count therefore adds the two phases.
        arm_steps = self._arm_steps(paths)
        gripper_steps = self._gripper_steps(grippers)
        steps = arm_steps + gripper_steps
        if steps > self._max_steps:
            return self._repair(
                f"this motion needs {steps / self.action_spec.control_hz:.1f}s at "
                f"the safe speed, over the {self._max_duration_s:g}s playout cap; "
                "split it into smaller motions"
            )
        if steps == 0:
            # Every named dimension already holds the requested value.
            arm_steps = steps = 1
        # Waypoint counts are never clamped to the planner's point count: resampling
        # interpolates along the same collision-checked polyline.
        synchronized = {arm: self._resample_path(path, max(1, arm_steps)) for arm, path in paths.items()}
        actions = []
        for index in range(steps):
            data = self.held_action_data(observation)
            for arm in pose.ARMS:
                if arm in synchronized:
                    # Both arms travel over the same waypoints, then hold while the jaws move.
                    data[f"{arm}_arm_joint_state"] = synchronized[arm][min(index, arm_steps - 1)]
                else:
                    # An arm that does not move keeps aiming at its last command: re-holding its measured
                    # joints would let a held load sink at every move of the other arm.
                    data[f"{arm}_arm_joint_state"] = commanded[f"{arm}_arm_joint_state"].copy()
                if arm in grippers and index >= arm_steps:
                    data[f"{arm}_ee_joint_state"][:] = grippers[arm][1]
            actions.append(Action(data=data))

        self.last_targets = dict(target_poses)
        # Latched after the waypoints are built: the arm travels holding the previous grip.
        for arm, (_, target) in grippers.items():
            self.gripper_goals[arm] = float(target)
        trace = {
            "tool": "move_eef",
            "mode": "bimanual" if len(by_arm) == 2 else "single_arm",
            "arms": {
                arm: {
                    "named": {f"{arm}_{axis}": value for axis, value in sorted(by_arm[arm].items())},
                    "target_pose": target_poses[arm].round(6).tolist() if arm in target_poses else None,
                    "executed_pose": target_poses[arm].round(6).tolist() if arm in target_poses else None,
                    "source_waypoints": len(paths[arm]) if arm in paths else 0,
                }
                for arm in sorted(by_arm)
            },
            "plan_status": "Success",
            "planned_waypoints": steps,
            "arm_waypoints": arm_steps,
            "gripper_waypoints": gripper_steps,
        }
        return MotionOutcome(
            chunk=ActionChunk(actions=actions, meta={"trace": trace}),
            tool_result="",
        )

    def _parse_targets(self, raw: Any) -> tuple[dict[str, dict[str, float]] | None, str | None]:
        if not isinstance(raw, Mapping) or not raw:
            return None, "move_eef.targets must be a non-empty object of dimension name to value"
        valid = pose.labels()
        by_arm: dict[str, dict[str, float]] = {}
        for raw_label, raw_value in raw.items():
            label = str(raw_label)
            if label not in valid:
                return None, f"unknown dimension {label!r}; valid names: {', '.join(valid)}"
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                return None, f"value for {label!r} must be a finite number, got {raw_value!r}"
            value = float(raw_value)
            if not np.isfinite(value):
                return None, f"value for {label!r} must be a finite number, got {raw_value!r}"
            low, high = self._axis_bounds(label)
            if not low <= value <= high:
                return None, f"target for {label!r} is outside [{low:.4g}, {high:.4g}]"
            arm, _, axis = label.partition("_")
            by_arm.setdefault(arm, {})[axis] = value
        return by_arm, None

    def _plan_arm(self, arm: str, target_pose: np.ndarray) -> tuple[np.ndarray | None, MotionOutcome | None]:
        planned = self._planner(arm=arm, target_pose=target_pose)
        if planned.get("status") != "Success" or planned.get("position") is None:
            status = str(planned.get("status", "Fail"))
            return None, MotionOutcome(
                chunk=None,
                tool_result=(
                    f"planning returned no trajectory (planner status: {status}); "
                    "this does not establish that the pose is unreachable"
                ),
            )
        path = np.asarray(planned["position"], dtype=np.float32)
        if path.ndim != 2 or path.shape[1] != 6 or not np.isfinite(path).all():
            raise InfrastructureFailure(f"EEF planner returned path shape {path.shape}; expected finite (N, 6)")
        if len(path) == 0:
            raise InfrastructureFailure("EEF planner returned an empty joint path")
        return path, None

    def _declared_step_limits(self) -> np.ndarray:
        """Per-step budget of each joint-space dimension; an undeclared one is bounded by its range."""
        labels = self.action_spec.labels
        declared = self.action_spec.max_step or (None,) * len(labels)
        span = self.action_spec.high - self.action_spec.low
        limits = np.asarray(
            [span[index] if entry is None else entry for index, entry in enumerate(declared)], dtype=np.float64
        )
        if not np.isfinite(limits).all() or bool(np.any(limits <= 0.0)):
            offenders = [label for label, limit in zip(labels, limits, strict=True) if limit <= 0.0]
            raise InfrastructureFailure(
                "every action dimension needs a positive per-step budget to "
                f"derive a waypoint count from; {offenders} have none"
            )
        return limits

    def _gripper_steps(self, grippers: Mapping[str, tuple[float, float]]) -> int:
        """Env steps the jaw setpoint is held for, scaled to its travel."""
        steps = 0
        for arm, (start, target) in grippers.items():
            steps = max(steps, int(np.ceil(abs(target - start) / self._gripper_step_limits[arm])))
        return steps

    @staticmethod
    def _repair(message: str) -> MotionOutcome:
        return MotionOutcome(chunk=None, tool_result=message, repairable=True)

    def held_action_data(self, observation: Observation) -> dict[str, np.ndarray]:
        """Hold the arms where they are and the jaws on what they were last told.

        The reported jaw state is the measured opening; on a held object that is the
        object's width, so echoing it would relax a closed grip. Re-sending the last
        commanded value keeps the squeeze; before any command, the reading is all
        there is.
        """
        data = {name: np.asarray(observation.state[name], dtype=np.float32).copy() for name, _ in JOINT_CHANNELS}
        for arm, goal in self.gripper_goals.items():
            data[f"{arm}_ee_joint_state"][:] = goal
        return data
