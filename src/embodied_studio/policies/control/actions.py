"""Observation, action and action-space types of the dual-ARX motion executor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# The dual-ARX action dict, in channel order.
JOINT_CHANNELS: tuple[tuple[str, int], ...] = (
    ("left_arm_joint_state", 6),
    ("left_ee_joint_state", 1),
    ("right_arm_joint_state", 6),
    ("right_ee_joint_state", 1),
)


@dataclass(frozen=True)
class Observation:
    """The measured robot state the motion executor plans from."""

    state: Mapping[str, np.ndarray]
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Action:
    """One environment action in channel form."""

    data: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class ActionChunk:
    """Open-loop actions executed before the policy is consulted again."""

    actions: Sequence[Action]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.actions:
            raise ValueError("An action chunk must contain at least one action.")

    def __len__(self) -> int:
        return len(self.actions)


class ActionSpace:
    """Joint channel layout of the action dict."""

    def __init__(self, channels: Sequence[tuple[str, int]] = JOINT_CHANNELS) -> None:
        self.channels = tuple(channels)

    @property
    def width(self) -> int:
        return sum(size for _, size in self.channels)

    def offsets(self) -> dict[str, tuple[int, int]]:
        """Where each channel sits in the flat vector, as ``(start, size)``."""
        located: dict[str, tuple[int, int]] = {}
        offset = 0
        for name, size in self.channels:
            located[name] = (offset, size)
            offset += size
        return located


@dataclass(frozen=True)
class ActionSpec:
    """Per-dimension labels, bounds and rate read from the live embodiment."""

    labels: tuple[str, ...]
    low: np.ndarray
    high: np.ndarray
    control_hz: float
    max_step: tuple[float | None, ...] | None = None
    mount_poses: dict[str, tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        if self.mount_poses is not None:
            if set(self.mount_poses) != {"left", "right"}:
                raise ValueError("Cartesian mounting requires both robot roots")
            for values in self.mount_poses.values():
                pose = np.asarray(values, dtype=np.float64)
                if pose.shape != (7,) or not np.all(np.isfinite(pose)) or np.linalg.norm(pose[3:]) <= 0:
                    raise ValueError("Robot mounting pose must contain finite xyz and a nonzero wxyz quaternion")
        width = len(self.labels)
        channel_width = ActionSpace(JOINT_CHANNELS).width
        if width != channel_width:
            raise ValueError(
                f"action spec has {width} labels but the joint channels carry {channel_width}; "
                "labels name channels by position"
            )
        if self.low.shape != (width,) or self.high.shape != (width,):
            raise ValueError("action bounds must be flat and match labels")
        if not np.all(np.isfinite(self.low)) or not np.all(np.isfinite(self.high)):
            raise ValueError("action bounds must be finite")
        if np.any(self.low > self.high):
            raise ValueError("action lower bounds must not exceed upper bounds")
        if not np.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError("control_hz must be finite and > 0")
        if self.max_step is None:
            return
        if len(self.max_step) != width:
            raise ValueError("max_step must be one entry per action dimension")
        for entry in self.max_step:
            if entry is not None and (not np.isfinite(entry) or entry <= 0):
                raise ValueError("max_step entries must be finite and > 0 or None")


@dataclass(frozen=True)
class MotionOutcome:
    """Result of validating one model motion call."""

    chunk: ActionChunk | None
    tool_result: str
    repairable: bool = False
