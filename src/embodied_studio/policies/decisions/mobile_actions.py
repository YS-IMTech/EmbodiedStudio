"""R1 Pro move_eef_mobile semantics, independent of the simulator and model provider."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

from embodied_studio.policies import eef_pose as pose

BASE_LABELS = ("dx_m", "dy_m", "dyaw_deg")
TORSO_LABELS = tuple(f"joint{i}_rad" for i in range(1, 5))


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _numeric_fields(value, labels, label):
    if not isinstance(value, Mapping) or not value or set(value) - set(labels):
        raise ValueError(f"{label} must name one or more of: {', '.join(labels)}")
    return {key: _number(number, f"{label}.{key}") for key, number in value.items()}


@dataclass(frozen=True)
class MobileAction:
    base: dict[str, float]
    torso: dict[str, float]
    targets: dict[str, float]
    mode: str = "sequential"
    note: str = ""

    @classmethod
    def parse(cls, value):
        if not isinstance(value, Mapping) or set(value) - {"base", "torso", "targets", "mode", "note"}:
            raise ValueError("move_eef_mobile accepts base, torso, targets, mode and note")
        if not any(key in value for key in ("base", "torso", "targets")):
            raise ValueError("Name at least one mobile motion component")
        mode = value.get("mode", "sequential")
        if mode not in ("sequential", "coordinated"):
            raise ValueError("mode must be sequential or coordinated")
        note = value.get("note", "")
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        base = _numeric_fields(value["base"], BASE_LABELS, "base") if "base" in value else {}
        torso = _numeric_fields(value["torso"], TORSO_LABELS, "torso") if "torso" in value else {}
        targets = _numeric_fields(value["targets"], pose.labels(), "targets") if "targets" in value else {}
        for key, number in targets.items():
            if key.endswith("_gripper") and not 0 <= number <= 1:
                raise ValueError("Gripper targets use 0 closed and 1 open")
        # Position reachability belongs to the selected robot planner. Do not
        # inherit the desktop task's rectangular workspace/height limits.
        return cls(base=base, torso=torso, targets=targets, mode=mode, note=note)

    def base_goal(self, measured_x, measured_y, measured_yaw_rad):
        """World planar target using the heading at the start of this call."""
        values = [_number(v, "base pose") for v in (measured_x, measured_y, measured_yaw_rad)]
        x, y, yaw = values
        dx, dy = self.base.get("dx_m", 0.0), self.base.get("dy_m", 0.0)
        return (
            x + math.cos(yaw) * dx - math.sin(yaw) * dy,
            y + math.sin(yaw) * dx + math.cos(yaw) * dy,
            yaw + math.radians(self.base.get("dyaw_deg", 0.0)),
        )

    @property
    def has_arm_pose(self):
        return any(not key.endswith("_gripper") for key in self.targets)

    @property
    def grippers(self):
        return {key.split("_")[0]: value for key, value in self.targets.items() if key.endswith("_gripper")}

    def phases(self):
        """Requested phases only; omitted components keep their control goals."""
        if self.mode == "coordinated":
            phases = ["coordinated"] if self.base or self.torso or self.has_arm_pose else []
        else:
            phases = [
                name
                for name, active in (
                    ("base", bool(self.base)),
                    ("torso", bool(self.torso)),
                    ("arms", self.has_arm_pose),
                )
                if active
            ]
        if self.grippers:
            phases.append("grippers")
        return tuple(phases)
