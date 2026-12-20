"""Count-preserving liquid trajectory checks with localized spill witnesses."""

import math

from embodied_studio.simulation.physics.particles.liquid import ADAPTER, validate_regions
from embodied_studio.simulation.physics.physics import duration_steps, positive, require_fields, require_number


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "liquid criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported liquid criteria")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide liquid checks")
    ids = set()
    for c in criteria["checks"]:
        fields = {
            "region_fraction": "id kind region minimum_fraction maximum_fraction duration_s",
            "displacement": "id kind minimum_m",
            "minimum_z": "id kind plane_z_m tolerance_m",
        }
        if not isinstance(c, dict) or c.get("kind") not in fields:
            raise ValueError("Unsupported liquid check")
        require_fields(c, fields[c["kind"]], "liquid check")
        if not isinstance(c["id"], str) or not c["id"].strip() or c["id"] in ids:
            raise ValueError("Provide unique liquid check IDs")
        ids.add(c["id"])
        if c["kind"] == "region_fraction":
            if not isinstance(c["region"], str) or not c["region"]:
                raise ValueError("Select a measured region")
            require_number(c["minimum_fraction"], "minimum fraction", minimum=0, maximum=1)
            require_number(c["maximum_fraction"], "maximum fraction", minimum=c["minimum_fraction"], maximum=1)
            positive(c["duration_s"], "Dwell")
        elif c["kind"] == "displacement":
            positive(c["minimum_m"], "Requested displacement")
        else:
            require_number(c["plane_z_m"], "reference plane")
            require_number(c["tolerance_m"], "plane tolerance", minimum=0)
    return criteria


def evaluate_liquid(report, rows, criteria):
    validate_criteria(criteria)
    if (
        report.get("status") != "observed"
        or report.get("adapter") != ADAPTER
        or report.get("particle_measurements_schema_version") != 1
    ):
        raise ValueError("Require native liquid observations")
    for name in ("particle_writes_after_reset", "object_pose_writes_after_reset", "attachments"):
        if report.get(name) is not False:
            raise ValueError("Require passive liquid observations without state writes or attachments")
    if report.get("readback") != {"suppress_readback": False, "positions_and_velocities_to_usd": True}:
        raise ValueError("Required native particle readback was not enabled")
    plan = validate_regions(report["plan"])
    require_number(report["dt"], "timestep", minimum=0)
    if report["dt"] == 0 or type(report["steps"]) is not int or report["steps"] < 1 or len(rows) != report["steps"]:
        raise ValueError("Incomplete liquid trajectory")
    if report["native_final_step"] - report["native_initial_step"] != report["steps"]:
        raise ValueError("Native clock differs from liquid observations")
    count = report["particle_count"]
    if type(count) is not int or count < 1:
        raise ValueError("Missing fixed particle count")
    samples = [{"step": 0, **report["initial"]}, *rows]
    for step, row in enumerate(samples):
        if (
            type(row.get("step")) is not int
            or row["step"] != step
            or type(row.get("count")) is not int
            or row["count"] != count
        ):
            raise ValueError("Particle samples must be consecutive and preserve every particle")
        for key in ("min_m", "max_m", "centroid_m"):
            if not isinstance(row[key], list) or len(row[key]) != 3:
                raise ValueError("Particle bounds need three coordinates")
            for value in row[key]:
                require_number(value, "particle coordinate")
        if any(not a <= b <= c for a, b, c in zip(row["min_m"], row["centroid_m"], row["max_m"])):
            raise ValueError("Inconsistent particle bounds")
        require_number(row["max_speed_m_s"], "particle speed", minimum=0)
        if set(row["regions"]) != set(plan["regions"]):
            raise ValueError("Regions and observed counts differ")
        for name, item in row["regions"].items():
            require_fields(item, "count outside_witness", "region count")
            n = item["count"]
            if type(n) is not int or not 0 <= n <= count:
                raise ValueError("Invalid region count")
            witness = item["outside_witness"]
            if (witness is None) != (n == count):
                raise ValueError("Missing outside-particle witness")
            if witness is not None:
                require_fields(witness, "index position_m", "particle witness")
                if type(witness["index"]) is not int or not 0 <= witness["index"] < count:
                    raise ValueError("Invalid particle witness index")
                xyz = witness["position_m"]
                if not isinstance(xyz, list) or len(xyz) != 3:
                    raise ValueError("Particle witness needs three coordinates")
                for value in xyz:
                    require_number(value, "particle witness coordinate")
                box = plan["regions"][name]
                if all(a <= b <= c for a, b, c in zip(box["min_m"], xyz, box["max_m"])):
                    raise ValueError("Outside witness lies inside its region")
    if {k: v for k, v in rows[-1].items() if k != "step"} != report["final"]:
        raise ValueError("Final liquid report and trajectory differ")
    checks, issues = [], []
    for c in criteria["checks"]:
        witness = rows[-1]
        extra = {}
        if c["kind"] == "region_fraction":
            if c["region"] not in plan["regions"]:
                raise ValueError("Criterion names an unmeasured region")
            steps = duration_steps(c["duration_s"], report["dt"])
            window = samples[-(steps + 1) :]
            duration = (len(window) - 1) * report["dt"]
            fractions = [row["regions"][c["region"]]["count"] / count for row in window]
            observed = [min(fractions), max(fractions)]
            expected = [c["minimum_fraction"], c["maximum_fraction"]]
            failures = [row for row, fraction in zip(window, fractions) if not expected[0] <= fraction <= expected[1]]
            passed = len(window) > steps and not failures
            witness = failures[0] if failures else window[-1]
            code = "region_fraction_outside_range" if failures else "insufficient_liquid_observation"
            extra = {
                "region": c["region"],
                "observed_duration_s": duration,
                "outside_particle": witness["regions"][c["region"]]["outside_witness"],
            }
        elif c["kind"] == "displacement":
            observed = math.dist(report["initial"]["centroid_m"], report["final"]["centroid_m"])
            expected = c["minimum_m"]
            passed = observed >= expected
            code = "insufficient_liquid_centroid_displacement"
        else:
            witness = min(samples, key=lambda row: row["min_m"][2])
            observed = witness["min_m"][2]
            expected = c["plane_z_m"] - c["tolerance_m"]
            passed = observed >= expected
            code = "particles_below_reference_plane"
            extra = {"lowest_particle": witness["lowest"]}
        checks.append({"id": c["id"], "kind": c["kind"], "passed": passed, "observed": observed, **extra})
        if not passed:
            issues.append(
                {
                    "check_id": c["id"],
                    "code": code,
                    "observed": observed,
                    "expected": expected,
                    "step": witness["step"],
                    "time_s": witness["step"] * report["dt"],
                    **extra,
                }
            )
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "scope": "Measured particle regions and motion; not pouring/contact or visual acceptance",
    }
