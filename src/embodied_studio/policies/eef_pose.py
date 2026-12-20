"""World-frame grasp-point dimensions the model names one at a time, for the ARX and the R1 Pro.

Orientation is three angles in degrees measured from ``TOP_DOWN_QUAT_WXYZ``, the
straight-down grasp, rather than absolute roll/pitch/yaw about the world axes.
Expressed absolutely in the extrinsic-XYZ convention a straight-down flange sits
at ``pitch = +90``, the convention's gimbal lock; measured from the reference it
is all zeros and stays clear of the singularity in practice. The ``_deg`` suffix
in each angle's name keeps the unit from being misread as radians.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from embodied_studio.simulation.geometry.rotations import quat_conjugate, quat_multiply, quat_normalize, quat_to_matrix

#: Flange orientation of a straight-down grasp; its outward tool axis (flange +x) points at world -z.
TOP_DOWN_QUAT_WXYZ: tuple[float, float, float, float] = (0.5, -0.5, 0.5, 0.5)

#: Flange (link6) to the centre of the gripping face along the flange's +x. In the
#: ARX X5 URDF the finger joints sit at x = 0.08657 and the gripping face of link7
#: spans x = 0.0560 to 0.0710, so the face runs 0.1426 to 0.1576 from the flange.
#: The fingers are prismatic along the jaw axis, so this does not change as the
#: gripper opens. Every reported and commanded position is this point.
GRASP_POINT_OFFSET_M = 0.1501

#: Depth of the gripping face along the tool axis.
JAW_DEPTH_M = 0.015

#: Coarse per-axis position bound from each robot base: the largest accepted
#: flange-to-base distance (0.642 m) plus the grasp-point offset, rounded up.
GRASP_REACH_M = 0.80

POSITION_AXES: tuple[str, ...] = ("x", "y", "z")
ANGLE_AXES: tuple[str, ...] = ("pitch_deg", "roll_deg", "yaw_deg")
#: Every dimension of one hand, in the order the tools advertise them.
AXES: tuple[str, ...] = (*POSITION_AXES, *ANGLE_AXES, "gripper")

#: Holding the middle angle (roll) in [-90, 90] covers every orientation exactly once.
ANGLE_BOUNDS: dict[str, tuple[float, float]] = {
    "pitch_deg": (-180.0, 180.0),
    "roll_deg": (-90.0, 90.0),
    "yaw_deg": (-180.0, 180.0),
}

GRIPPER_BOUNDS = (0.0, 1.0)

ARMS: tuple[str, ...] = ("left", "right")

_GIMBAL_EPS = 1e-7


def arm_labels(arm: str) -> tuple[str, ...]:
    """Name every dimension of one arm in the order the tool advertises them."""
    return tuple(f"{arm}_{axis}" for axis in AXES)


def labels() -> tuple[str, ...]:
    """Name all 14 Cartesian dimensions, left arm first."""
    return tuple(label for arm in ARMS for label in arm_labels(arm))


def bounds(label: str, mount_poses: Mapping[str, Sequence[float]]) -> tuple[float, float]:
    """Return the advertised ``[low, high]`` for one dimension name."""
    arm, _, axis = label.partition("_")
    if axis == "gripper":
        return GRIPPER_BOUNDS
    if axis in ANGLE_BOUNDS:
        return ANGLE_BOUNDS[axis]
    origin = mount_poses[arm][:3]
    index = POSITION_AXES.index(axis)
    return (round(origin[index] - GRASP_REACH_M, 3), round(origin[index] + GRASP_REACH_M, 3))


_REFERENCE_QUAT = np.asarray(TOP_DOWN_QUAT_WXYZ, dtype=np.float64)


def _axis_quat(axis: int, radians: float) -> np.ndarray:
    half = radians / 2.0
    quaternion = np.zeros(4, dtype=np.float64)
    quaternion[0] = math.cos(half)
    quaternion[axis + 1] = math.sin(half)
    return quaternion


def angles_to_quat(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """Flange quaternion for one angle triple: extrinsic pitch (x), roll (y), yaw (z) on the reference."""
    rotation = _axis_quat(0, math.radians(float(pitch_deg)))
    rotation = quat_multiply(_axis_quat(1, math.radians(float(roll_deg))), rotation)
    rotation = quat_multiply(_axis_quat(2, math.radians(float(yaw_deg))), rotation)
    return quat_multiply(rotation, _REFERENCE_QUAT)


def quat_to_angles(quaternion: np.ndarray) -> tuple[float, float, float]:
    """Recover ``(pitch_deg, roll_deg, yaw_deg)`` from a wxyz flange quaternion."""
    relative = quat_multiply(quat_normalize(quaternion), quat_conjugate(_REFERENCE_QUAT))
    matrix = quat_to_matrix(relative)
    roll = math.asin(float(np.clip(-matrix[2, 0], -1.0, 1.0)))
    if abs(math.cos(roll)) > _GIMBAL_EPS:
        pitch = math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))
        yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
    else:
        # Roll at +/-90 couples pitch and yaw; pin yaw so the triple still round-trips.
        yaw = 0.0
        sign = 1.0 if matrix[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * float(matrix[0, 1]), float(matrix[1, 1]))
    # Adding zero folds -0.0 into 0.0, so the reference renders as plain zeros.
    return math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0


def tool_axis(quaternion: np.ndarray) -> np.ndarray:
    """World direction the jaw points along: the flange's own +x axis."""
    return quat_to_matrix(quaternion)[:, 0]


def pose_to_values(pose: np.ndarray) -> dict[str, float]:
    """Split a ``[x, y, z, qw, qx, qy, qz]`` flange pose into grasp-point axis values.

    This and :func:`values_to_pose` convert between flange and grasp point; eef_step interpolates grasp
    points with the same offset.
    """
    array = np.asarray(pose, dtype=np.float64).reshape(-1)
    if array.size < 7 or not np.isfinite(array[:7]).all():
        raise ValueError("a flange pose needs seven finite numbers")
    pitch, roll, yaw = quat_to_angles(array[3:7])
    position = array[:3] + GRASP_POINT_OFFSET_M * tool_axis(array[3:7])
    return {
        "x": float(position[0]),
        "y": float(position[1]),
        "z": float(position[2]),
        "pitch_deg": pitch,
        "roll_deg": roll,
        "yaw_deg": yaw,
    }


def values_to_pose(values: dict[str, float]) -> np.ndarray:
    """Rebuild the flange pose the planner takes from named grasp-point values.

    The offset comes off along the target orientation's tool axis, so a rotation
    pivots about the grasp point rather than the flange.
    """
    quaternion = angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"])
    grasp = np.asarray([values["x"], values["y"], values["z"]], dtype=np.float64)
    return np.concatenate([grasp - GRASP_POINT_OFFSET_M * tool_axis(quaternion), quaternion])


#: The R1 Pro EEF frame of a straight-down grasp. Its +z points out through the fingers, as the ARX
#: flange's +x does, so R1 values keep the ARX top-down zero and world-axis angles in the R1's own tool frame.
R1_TOP_DOWN = np.array([0.0, 0.0, 1.0, 0.0])


def r1_pose_to_values(pose):
    """Split an R1 Pro ``[x, y, z, qw, qx, qy, qz]`` EEF pose into grasp-point axis values."""
    pose = np.asarray(pose, dtype=float)
    virtual = quat_multiply(quat_multiply(pose[3:7], quat_conjugate(R1_TOP_DOWN)), _REFERENCE_QUAT)
    pitch, roll, yaw = quat_to_angles(virtual)
    return {
        "x": float(pose[0]),
        "y": float(pose[1]),
        "z": float(pose[2]),
        "pitch_deg": pitch,
        "roll_deg": roll,
        "yaw_deg": yaw,
    }


def r1_values_to_pose(values):
    """Rebuild the R1 Pro EEF pose from named grasp-point values."""
    virtual = angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"])
    native = quat_multiply(quat_multiply(virtual, quat_conjugate(_REFERENCE_QUAT)), R1_TOP_DOWN)
    return np.array([values["x"], values["y"], values["z"], *native], dtype=float)


def orientation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    """Angle in degrees between two wxyz orientations."""
    dot = float(abs(np.dot(quat_normalize(left), quat_normalize(right))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))
