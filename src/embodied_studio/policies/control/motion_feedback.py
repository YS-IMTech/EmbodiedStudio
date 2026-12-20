"""Execution feedback shared by the EEF motion surfaces; no extra physics steps."""

from copy import deepcopy
import json

import numpy as np

from embodied_studio.policies.control.actions import ActionSpace, MotionOutcome
from embodied_studio.policies.planning.motion_quality import TRACKING_STOP_REASON, TrackingMonitor, check_control_path


def with_motion_feedback(base, evidence):
    class FeedbackMotion(base):
        def reset(self):
            super().reset()
            self.motion_feedback = None
            self.tracking = None

        def plan_motion(self, arguments, observation, commanded):
            targets_before = deepcopy(getattr(self, "last_targets", {}))
            grippers_before = deepcopy(getattr(self, "gripper_goals", {}))
            outcome = super().plan_motion(arguments, observation, commanded)
            if outcome.chunk is None:
                return outcome
            planned = outcome.chunk.meta["trace"]["arms"]
            diagnostics = {}
            for arm in ("left", "right"):
                key = arm + "_arm_joint_state"
                start, count = ActionSpace().offsets()[key]
                ids = slice(start, start + count)
                # A planned path leaves from the measured joints; an arm that does not move continues its
                # last command.
                moving = arm in planned and planned[arm]["source_waypoints"] > 0
                diagnostics[arm] = check_control_path(
                    [a.data[key] for a in outcome.chunk.actions],
                    observation.state[key] if moving else commanded[key],
                    self.action_spec.low[ids],
                    self.action_spec.high[ids],
                    self._arm_step_limits[arm],
                )
            outcome.chunk.meta["motion_quality"] = diagnostics
            self._write({"event": "control_check", "env_step": observation.extra.get("env_step"), "arms": diagnostics})
            if any(not item["accepted"] for item in diagnostics.values()):
                self.last_targets, self.gripper_goals = targets_before, grippers_before
                reasons = {a: d["rejection_reasons"] for a, d in diagnostics.items() if not d["accepted"]}
                return MotionOutcome(
                    chunk=None, tool_result="the planned joint path failed the control check: " + json.dumps(reasons)
                )
            return outcome

        def _arm_steps(self, paths):
            # Parameterize the existing polyline by normalized joint travel.
            # Each interval has <= one declared step in every joint. Uniform
            # source-index sampling does not provide that bound on uneven paths.
            self._motion_sampling = {}
            steps = 0
            for arm, path in paths.items():
                lengths = np.max(np.abs(np.diff(path, axis=0)) / self._arm_step_limits[arm], axis=1)
                distance = np.r_[0.0, np.cumsum(lengths)]
                self._motion_sampling[id(path)] = distance
                steps = max(steps, int(np.ceil(distance[-1])))
            return steps

        def _resample_path(self, path, steps):
            distance = self._motion_sampling[id(path)]
            keep = np.r_[True, np.diff(distance) > 0.0]
            path, distance = path[keep], distance[keep]
            if distance[-1] == 0.0:
                return np.repeat(path[-1:], steps, axis=0).astype(np.float32)
            targets = np.linspace(0.0, distance[-1], steps + 1)[1:]
            return np.stack([np.interp(targets, distance, path[:, j]) for j in range(6)], axis=1).astype(np.float32)

        def begin_execution(self, observation, chunk):
            self.motion_feedback = None
            self.tracking = {
                arm: TrackingMonitor(observation.state[arm + "_arm_joint_state"]) for arm in ("left", "right")
            }
            self.tracking_motion = (chunk.meta.get("trace") or {}).get("tool") == "move_eef"

        def after_execution(self, action, observation, *, terminal=False):
            arms = {
                arm: monitor.update(observation.state[arm + "_arm_joint_state"], action.data[arm + "_arm_joint_state"])
                for arm, monitor in self.tracking.items()
            }
            stopped = self.tracking_motion and not terminal and any(item["stop_remaining"] for item in arms.values())
            self.motion_feedback = {
                "env_step": observation.extra.get("env_step"),
                "arms": arms,
                "remaining_motion_stopped": stopped,
                "task_terminal": bool(terminal),
                "cause": "persistent_joint_tracking_error" if stopped else None,
            }
            self._write({"event": "executed_control", **self.motion_feedback})
            if stopped:
                # A jaw command in the discarded suffix must not leak into a later hold.
                self.gripper_goals = {arm: self.measured_gripper(observation, arm) for arm in ("left", "right")}
                return {"reason": TRACKING_STOP_REASON, "arms": arms}
            return None

        def _write(self, record):
            evidence.parent.mkdir(parents=True, exist_ok=True)
            with evidence.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    return FeedbackMotion
