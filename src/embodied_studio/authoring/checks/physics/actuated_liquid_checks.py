"""Combined measured joint phases, conserved particles and transfer regions."""

from embodied_studio.authoring.checks.physics.liquid_checks import (
    evaluate_liquid,
    validate_criteria as validate_liquid_criteria,
)
from embodied_studio.authoring.checks.physics.mechanism_checks import evaluate_mechanism
from embodied_studio.simulation.physics.articulation.actuated_liquid import ADAPTER
from embodied_studio.simulation.physics.articulation.mechanism import ADAPTER as MECHANISM_ADAPTER
from embodied_studio.simulation.physics.particles.liquid import ADAPTER as LIQUID_ADAPTER
from embodied_studio.simulation.physics.physics import duration_steps, require_fields

JOINT_FIELDS = {"joints", "rigid_states_xyzw", "phase", "time_s", "targets"}


def validate_criteria(criteria):
    require_fields(criteria, "schema_version liquid_checks joint_checks phase_checks", "actuated liquid checks")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported actuated liquid criteria")
    validate_liquid_criteria({"schema_version": 1, "checks": criteria["liquid_checks"]})
    if not isinstance(criteria["joint_checks"], list) or not criteria["joint_checks"]:
        raise ValueError("Require measured joint behavior")
    if not isinstance(criteria["phase_checks"], list) or not criteria["phase_checks"]:
        raise ValueError("Require observed liquid regions during explicit phases")
    ids = set()
    for c in criteria["phase_checks"]:
        require_fields(c, "id phase region minimum_fraction maximum_fraction duration_s", "phase region check")
        if type(c["phase"]) is not int or c["phase"] < 0:
            raise ValueError("Select a nonnegative measured phase")
        projected = {k: v for k, v in c.items() if k != "phase"}
        validate_liquid_criteria({"schema_version": 1, "checks": [{**projected, "kind": "region_fraction"}]})
        if c["id"] in ids:
            raise ValueError("Duplicate phase check ID")
        ids.add(c["id"])
    return criteria


def evaluate_actuated_liquid(report, rows, criteria):
    validate_criteria(criteria)
    if report.get("adapter") != ADAPTER:
        raise ValueError("Require native actuated-liquid observations")
    joint = evaluate_mechanism(
        {**report, "adapter": MECHANISM_ADAPTER}, rows, {"schema_version": 1, "checks": criteria["joint_checks"]}
    )
    projected = {
        **report,
        "adapter": LIQUID_ADAPTER,
        "plan": {k: report["plan"][k] for k in ("schema_version", "regions")},
        "initial": {k: v for k, v in report["initial"].items() if k not in JOINT_FIELDS},
        "final": {k: v for k, v in report["final"].items() if k not in JOINT_FIELDS},
    }
    projected_rows = [{k: v for k, v in r.items() if k not in JOINT_FIELDS} for r in rows]
    liquid = evaluate_liquid(projected, projected_rows, {"schema_version": 1, "checks": criteria["liquid_checks"]})
    checks, issues = [], []
    for component, result in (("joint", joint), ("liquid", liquid)):
        checks.extend({**c, "component": component} for c in result["checks"])
        issues.extend({**c, "component": component} for c in result["issues"])
    for c in criteria["phase_checks"]:
        if c["phase"] >= len(report["plan"]["phases"]) or c["region"] not in report["plan"]["regions"]:
            raise ValueError("Phase check names an unobserved phase or region")
        phase = [r for r in rows if r["phase"] == c["phase"]]
        n = duration_steps(c["duration_s"], report["dt"]) + 1
        window = phase[-n:]
        duration = (len(window) - 1) * report["dt"]
        fractions = [r["regions"][c["region"]]["count"] / report["particle_count"] for r in window]
        expected = [c["minimum_fraction"], c["maximum_fraction"]]
        failures = [r for r, f in zip(window, fractions) if not expected[0] <= f <= expected[1]]
        observed = [min(fractions), max(fractions)]
        short = len(window) < n
        checks.append(
            {
                "id": c["id"],
                "component": "phase_region",
                "phase": c["phase"],
                "region": c["region"],
                "observed": observed,
                "observed_duration_s": duration,
                "passed": not short and not failures,
            }
        )
        if short or failures:
            witness = failures[0] if failures else window[-1]
            issues.append(
                {
                    "check_id": c["id"],
                    "component": "phase_region",
                    "phase": c["phase"],
                    "region": c["region"],
                    "code": "liquid_outside_phase_fraction" if failures else "insufficient_phase_observation",
                    "observed": observed,
                    "expected": expected,
                    "observed_duration_s": duration,
                    "required_duration_s": c["duration_s"],
                    "step": witness["step"],
                    "time_s": witness["step"] * report["dt"],
                    "outside_particle": witness["regions"][c["region"]]["outside_witness"],
                }
            )
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "scope": "Native finite-force motion and conserved particle-region transfer; "
        "not calibrated material, robot manipulation or formal qualification.",
    }
