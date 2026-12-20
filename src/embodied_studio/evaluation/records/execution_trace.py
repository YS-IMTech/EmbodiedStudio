"""Private execution-side action and native robot feedback records."""

import json
from pathlib import Path
import time
from uuid import uuid4


def _json_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported execution trace value: {type(value).__name__}")


def native_robot_state(env, env_idx):
    """Read actual state without invoking observations or advancing physics."""
    native = env.sim.sim
    before = native.current_time_step_index
    robots = {}
    for robot, asset in zip(env.robot_manager.robot_list, env.robot_manager.robot_key):
        robots[robot.arm_name] = {
            "joint_names": asset.joint_names,
            "joint_positions": asset.data.joint_pos[env_idx].detach().cpu().tolist(),
            "joint_velocities": asset.data.joint_vel[env_idx].detach().cpu().tolist(),
            "body_names": asset.body_names,
            "body_poses_wxyz": asset.data.body_link_pose_w[env_idx].detach().cpu().tolist(),
        }
    if native.current_time_step_index != before or not robots:
        raise ValueError("Native robot feedback must exist and must not advance physics")
    return {"native_step": int(before), "simulation_time_s": float(native.current_time), "robots": robots}


class ExecutionTrace:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.episodes = {}

    def _append(self, episode, row):
        row["wall_elapsed_s"] = time.monotonic() - episode["started"]
        data = json.dumps(row, default=_json_value, allow_nan=False, separators=(",", ":")) + "\n"
        with episode["path"].open("a", encoding="utf-8") as stream:
            stream.write(data)

    def start(self, env_idx, layout, initial):
        path = self.directory / f"layout_{layout:07d}_{uuid4().hex}.jsonl"
        path.touch(exist_ok=False)
        episode = {
            "path": path,
            "started": time.monotonic(),
            "count": 0,
            "initial_step": initial["native_step"],
            "last_step": initial["native_step"],
            "complete": False,
        }
        self.episodes[env_idx] = episode
        self._append(episode, {"event": "initial", "layout_id": int(layout), "state": initial})

    def action(self, env_idx, index, requested, controls, before_step, after, score, ended):
        episode = self.episodes[env_idx]
        if episode["complete"] or index != episode["count"] + 1:
            raise ValueError("Execution trace action sequence changed")
        if before_step != episode["last_step"]:
            raise ValueError("Physics advanced between explicit policy actions")
        if after["native_step"] <= before_step:
            raise ValueError("An executed control action must advance native physics")
        self._append(
            episode,
            {
                "event": "executed_action",
                "action_index": index,
                "requested": requested,
                "controller_sequence": controls,
                "native_step_before": int(before_step),
                "native_steps": after["native_step"] - before_step,
                "after": after,
                "task_score": score,
                "episode_ended": bool(ended),
            },
        )
        episode.update(count=index, last_step=after["native_step"])

    def finish(self, env_idx, expected_actions, final):
        episode = self.episodes[env_idx]
        if episode["complete"] or episode["count"] != expected_actions or final["native_step"] != episode["last_step"]:
            raise ValueError("Execution trace does not match completed actions and native state")
        self._append(episode, {"event": "terminal", "executed_actions": expected_actions, "state": final})
        episode["complete"] = True
        return {
            "file": str(episode["path"].relative_to(self.directory.parent)),
            "bytes": episode["path"].stat().st_size,
            "executed_actions": expected_actions,
            "native_steps": episode["last_step"] - episode["initial_step"],
            "no_uncommanded_steps_between_actions": True,
            "scope": "Requested actions, actual controller sequences and native robot feedback; execution-side only",
        }
