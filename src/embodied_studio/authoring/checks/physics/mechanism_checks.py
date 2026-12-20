"""Measured phase-end joint checks; task/scoring acceptance remains separate."""

import math

from embodied_studio.simulation.physics.articulation.mechanism import ADAPTER
from embodied_studio.simulation.physics.physics import (
    duration_steps,
    positive,
    require_fields,
    require_number,
    require_prim,
)


def phase_index(value, count=None):
    """Resolve a final observation after the action plan, without a fixed phase number."""
    if value == "final":
        if count is None:
            return value
        return count - 1
    if type(value) is not int or value < 0 or (count is not None and value >= count):
        raise ValueError("Select an observed phase index or 'final'")
    return value


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "mechanism criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported mechanism criteria version")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide nonempty joint checks")
    return criteria


def evaluate_mechanism(report, rows, criteria):
    validate_criteria(criteria)
    if (
        report.get("status") != "observed"
        or report.get("adapter") != ADAPTER
        or report.get("pose_or_joint_state_writes_after_reset") is not False
        or report.get("command_type") != "finite_force_drive_targets"
    ):
        raise ValueError("Require native finite-force mechanism observations without state writes")
    dt = report["dt"]
    positive(dt, "timestep")
    if type(report["steps"]) is not int or report["steps"] < 1 or len(rows) != report["steps"]:
        raise ValueError("Incomplete mechanism observations")
    phase_steps = []
    for phase in report["plan"]["phases"]:
        positive(phase["duration_s"], "phase duration")
        count = round(phase["duration_s"] / dt)
        if count < 1 or not math.isclose(count * dt, phase["duration_s"], abs_tol=1e-10, rel_tol=1e-9):
            raise ValueError("Invalid phase step count")
        phase_steps.append(count)
    if sum(phase_steps) != len(rows):
        raise ValueError("Plan and samples have different durations")
    phase, end = 0, phase_steps[0]
    for step, row in enumerate(rows, 1):
        if step > end:
            phase += 1
            end += phase_steps[phase]
        if (
            type(row.get("step")) is not int
            or row["step"] != step
            or type(row.get("phase")) is not int
            or row["phase"] != phase
        ):
            raise ValueError("Mechanism samples must be consecutive and match plan phases")
        for path in report["joint_units"]:
            state = row.get("joints", {}).get(path)
            require_fields(state, "position velocity", "measured joint state")
            require_number(state["position"], "joint position")
            require_number(state["velocity"], "joint velocity")
    checks, issues, names = [], [], set()
    for criterion in criteria["checks"]:
        require_fields(
            criterion,
            "id joint phase duration_s",
            "joint check",
            optional=("target", "tolerance", "position_range", "max_speed"),
        )
        if not isinstance(criterion["id"], str) or not criterion["id"].strip() or criterion["id"] in names:
            raise ValueError("Provide unique nonempty check IDs")
        names.add(criterion["id"])
        require_prim(criterion["joint"])
        if criterion["joint"] not in report["joint_units"]:
            raise ValueError("Selected joint was not observed")
        phase = phase_index(criterion["phase"], len(phase_steps))
        if ("target" in criterion) != ("tolerance" in criterion):
            raise ValueError("Joint target and tolerance must be supplied together")
        if "target" in criterion:
            require_number(criterion["target"], "joint target")
            require_number(criterion["tolerance"], "tolerance", minimum=0)
        if "position_range" in criterion:
            bounds = criterion["position_range"]
            if "target" in criterion or not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError("Use a position range or a target/tolerance pair")
            for v in bounds:
                require_number(v, "joint range")
            if bounds[0] >= bounds[1]:
                raise ValueError("Joint range is reversed")
        if "max_speed" in criterion:
            require_number(criterion["max_speed"], "max_speed", minimum=0)
        require_number(criterion["duration_s"], "check duration", minimum=0)
        start, stop = sum(phase_steps[:phase]), sum(phase_steps[: phase + 1])
        count = duration_steps(criterion["duration_s"], dt) + 1
        window = rows[max(start, stop - count) : stop]
        covered = (len(window) - 1) * dt
        key = criterion["joint"]
        target = criterion.get("target", 0)
        farthest = max(window, key=lambda r: abs(r["joints"][key]["position"] - target))
        fastest = max(window, key=lambda r: abs(r["joints"][key]["velocity"]))
        error = abs(farthest["joints"][key]["position"] - target) if "target" in criterion else None
        speed = abs(fastest["joints"][key]["velocity"])
        # The native velocity criterion decides acceptance. Position-derived motion
        # is independent diagnostic evidence, especially when fixed supports
        # conflict with contact rest offsets and the solver reports high speed.
        intervals = [
            {
                "from_step": a["step"],
                "to_step": b["step"],
                "position_difference_speed": (b["joints"][key]["position"] - a["joints"][key]["position"]) / dt,
                "reported_mean_velocity": (a["joints"][key]["velocity"] + b["joints"][key]["velocity"]) / 2,
            }
            for a, b in zip(window, window[1:])
        ]
        positions = [row["joints"][key]["position"] for row in window]
        motion = {
            "position_span": max(positions) - min(positions),
            "maximum_position_difference_speed": max(
                (abs(v["position_difference_speed"]) for v in intervals), default=None
            ),
            "largest_velocity_disagreement": max(
                intervals,
                key=lambda v: abs(v["position_difference_speed"] - v["reported_mean_velocity"]),
                default=None,
            ),
            "role": "Diagnostic only; neither replaces native velocity nor changes acceptance",
        }
        failures = []
        if len(window) < count:
            failures.append(("insufficient_phase_observation", covered, criterion["duration_s"], window[-1]))
        if error is not None and error > criterion["tolerance"]:
            failures.append(("joint_position_outside_tolerance", error, criterion["tolerance"], farthest))
        if "position_range" in criterion:
            lo, hi = criterion["position_range"]
            outside = [r for r in window if not lo <= r["joints"][key]["position"] <= hi]
            if outside:
                failures.append(
                    (
                        "joint_position_outside_range",
                        outside[0]["joints"][key]["position"],
                        criterion["position_range"],
                        outside[0],
                    )
                )
        if "max_speed" in criterion and speed > criterion["max_speed"]:
            failures.append(("joint_velocity_above_limit", speed, criterion["max_speed"], fastest))
        checks.append(
            {
                "id": criterion["id"],
                "joint": key,
                "phase": phase,
                "unit": report["joint_units"][key],
                "maximum_position_error": error,
                "maximum_speed": speed,
                "position_motion_diagnostic": motion,
                "observed_duration_s": covered,
                "observed_range": [min(positions), max(positions)],
                "speed_role": "explicit_limit" if "max_speed" in criterion else "diagnostic_only",
                "passed": not failures,
            }
        )
        for code, measured, expected, row in failures:
            issues.append(
                {
                    "check_id": criterion["id"],
                    "joint": key,
                    "code": code,
                    "observed": measured,
                    "expected": expected,
                    "step": row["step"],
                    "time_s": row["step"] * dt,
                    "state": row["joints"][key],
                    "position_motion_diagnostic": motion,
                }
            )
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "scope": "Joint motion only; no contact holding or robot task qualification",
    }
