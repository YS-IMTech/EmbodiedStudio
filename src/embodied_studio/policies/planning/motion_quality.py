"""Robot-only motion checks: continuity, limits and tracking.

No task/object truth, reward queries, joint-limit changes, or trajectory wrapping.
Large total travel is diagnostic, not a new task violation.
"""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from embodied_studio.simulation.geometry.rotations import rotation_matrix

START_TOLERANCE_RAD = 0.03
END_POSITION_TOLERANCE_M = 0.002
END_ROTATION_TOLERANCE_RAD = 0.03
TRACKING_TOLERANCE_RAD = 0.15
TRACKING_BAD_SAMPLES = 2
# The feedback reason of a motion stopped after TRACKING_BAD_SAMPLES bad tracking samples.
TRACKING_STOP_REASON = "persistent joint tracking error"


def axis_rotation(axis, angle):
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


def pose_matrix(pose):
    value = np.asarray(pose, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("Expected finite XYZ/WXYZ pose")
    norm = np.linalg.norm(value[3:])
    if abs(norm - 1) > 1e-3:
        raise ValueError("Expected unit quaternion")
    result = np.eye(4)
    result[:3, 3] = value[:3]
    w, x, y, z = value[3:] / norm
    result[:3, :3] = rotation_matrix(w, x, y, z)
    return result


def pose_error(actual, target):
    actual, target = np.asarray(actual), np.asarray(target)
    return {
        "position_error_m": float(np.linalg.norm(actual[:3, 3] - target[:3, 3])),
        "rotation_error_rad": float(math.acos(np.clip((np.trace(actual[:3, :3] @ target[:3, :3].T) - 1) / 2, -1, 1))),
    }


def pose_disagrees(error):
    """Whether a pose_error exceeds the end-pose tolerances."""
    return (
        error["position_error_m"] > END_POSITION_TOLERANCE_M or error["rotation_error_rad"] > END_ROTATION_TOLERANCE_RAD
    )


class RobotFK:
    """Independent FK from the actual robot URDF, using named active joints."""

    def __init__(self, urdf, joint_names, base_link, tip_link):
        joints = list(ET.parse(Path(urdf)).getroot().findall("joint"))
        parents = {j.find("child").get("link"): j for j in joints}
        self.names = list(joint_names)
        self.chain = []
        seen = set()
        while tip_link != base_link:
            if tip_link in seen or tip_link not in parents:
                raise ValueError("URDF base/tip chain is incomplete or cyclic")
            seen.add(tip_link)
            j = parents[tip_link]
            if j.find("mimic") is not None:
                raise ValueError("Active FK chain has unsupported mimic joint")
            origin, axis = j.find("origin"), j.find("axis")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            vector = np.fromstring(axis.get("xyz", "1 0 0"), sep=" ") if axis is not None else np.array([1.0, 0.0, 0.0])
            if (
                any(v.shape != (3,) or not np.isfinite(v).all() for v in (xyz, rpy, vector))
                or np.linalg.norm(vector) < 1e-9
            ):
                raise ValueError("Malformed URDF transform/axis")
            transform = np.eye(4)
            transform[:3, :3] = (
                axis_rotation([0, 0, 1], rpy[2]) @ axis_rotation([0, 1, 0], rpy[1]) @ axis_rotation([1, 0, 0], rpy[0])
            )
            transform[:3, 3] = xyz
            self.chain.insert(0, (j.get("name"), j.get("type"), transform, vector / np.linalg.norm(vector)))
            tip_link = j.find("parent").get("link")
        moving = [n for n, kind, _, _ in self.chain if kind != "fixed"]
        if len(set(self.names)) != len(self.names) or set(moving) != set(self.names):
            raise ValueError("Active joint names do not match URDF FK chain")

    def matrix(self, q):
        q = np.asarray(q, float)
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("Invalid FK joint vector")
        values, result = dict(zip(self.names, q)), np.eye(4)
        for name, kind, origin, axis in self.chain:
            motion = np.eye(4)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = axis_rotation(axis, values[name])
            elif kind == "prismatic":
                motion[:3, 3] = axis * values[name]
            elif kind != "fixed":
                raise ValueError("Unsupported FK joint type")
            result = result @ origin @ motion
        return result


def trajectory_metrics(path, current, limits):
    path, current, limits = (np.asarray(x, float) for x in (path, current, limits))
    if (
        current.ndim != 1
        or path.ndim != 2
        or path.shape[1] != len(current)
        or len(path) < 1
        or limits.shape != (len(current), 2)
        or not all(np.isfinite(x).all() for x in (path, current, limits))
        or np.any(limits[:, 0] > limits[:, 1])
    ):
        raise ValueError("Malformed trajectory/current/limits")
    increments = np.diff(np.vstack((current, path)), axis=0)
    travel = np.abs(increments).sum(axis=0)
    displacement = path[-1] - current
    return {
        "start_error_rad": float(np.max(np.abs(path[0] - current))),
        "endpoint_displacement_rad": displacement.tolist(),
        "total_travel_rad": travel.tolist(),
        "total_travel_sum_rad": float(travel.sum()),
        "max_source_increment_rad": np.max(np.abs(increments), axis=0).tolist(),
        "detour_rad": (travel - np.abs(displacement)).tolist(),
        "over_one_turn_joints": np.flatnonzero(travel > 2 * math.pi).tolist(),
        "within_joint_limits": bool(np.all(path >= limits[:, 0] - 1e-5) and np.all(path <= limits[:, 1] + 1e-5)),
    }


def check_trajectory(path, current, limits, fk, world_root, target_pose):
    metrics = trajectory_metrics(path, current, limits)
    metrics["endpoint_fk"] = pose_error(world_root @ fk.matrix(path[-1]), pose_matrix(target_pose))
    errors = []
    if metrics["start_error_rad"] > START_TOLERANCE_RAD:
        errors.append("trajectory_start_mismatch")
    if not metrics["within_joint_limits"]:
        errors.append("trajectory_joint_limits")
    if pose_disagrees(metrics["endpoint_fk"]):
        errors.append("trajectory_endpoint_fk_mismatch")
    metrics.update(accepted=not errors, rejection_reasons=errors)
    return metrics


def check_control_path(actions, current, low, high, step_limits):
    """Check the actual resampled controls, not only source planner samples."""
    actions, current, low, high, step_limits = (
        np.asarray(x, float) for x in (actions, current, low, high, step_limits)
    )
    if (
        actions.ndim != 2
        or actions.shape[1:] != current.shape
        or not len(actions)
        or any(x.shape != current.shape for x in (low, high, step_limits))
        or not all(np.isfinite(x).all() for x in (actions, current, low, high, step_limits))
    ):
        raise ValueError("Malformed executed-control path")
    if np.any(step_limits <= 0) or np.any(low > high):
        raise ValueError("Invalid action bounds")
    delta = np.abs(np.diff(np.vstack((current, actions)), axis=0))
    max_delta = delta.max(axis=0)
    reasons = []
    if np.any(actions < low - 1e-5) or np.any(actions > high + 1e-5):
        reasons.append("control_joint_limits")
    if np.any(max_delta > step_limits + 1e-5):
        reasons.append("control_increment_exceeded")
    return {
        "accepted": not reasons,
        "rejection_reasons": reasons,
        "max_control_increment_rad": max_delta.tolist(),
        "total_control_travel_rad": delta.sum(axis=0).tolist(),
    }


class TrackingMonitor:
    def __init__(self, initial):
        self.last = np.asarray(initial, float).copy()
        self.travel = np.zeros_like(self.last)
        self.bad_samples = 0
        self.maximum_error = 0.0

    def update(self, measured, commanded):
        measured, commanded = np.asarray(measured, float), np.asarray(commanded, float)
        if (
            measured.shape != self.last.shape
            or commanded.shape != measured.shape
            or not np.isfinite([measured, commanded]).all()
        ):
            raise ValueError("Invalid measured/commanded joint state")
        increment = np.abs(measured - self.last)
        self.travel += increment
        self.last = measured.copy()
        error = float(np.max(np.abs(measured - commanded)))
        self.maximum_error = max(self.maximum_error, error)
        self.bad_samples = self.bad_samples + 1 if error > TRACKING_TOLERANCE_RAD else 0
        return {
            "joint_tracking_error_rad": error,
            "max_tracking_error_rad": self.maximum_error,
            "measured_increment_rad": increment.tolist(),
            "measured_total_travel_rad": self.travel.tolist(),
            "consecutive_bad_samples": self.bad_samples,
            "stop_remaining": self.bad_samples >= TRACKING_BAD_SAMPLES,
        }
