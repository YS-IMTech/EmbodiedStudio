"""Measured strand connectivity, shape, clearance and settling feedback."""

import math

import numpy as np

from embodied_studio.authoring.checks.physics.motion_checks import inside
from embodied_studio.simulation.measurements.node_passage import (
    NodePassageObserver,
    evaluate_passages,
    validate_aperture,
)
from embodied_studio.simulation.physics.articulation.contact import ADAPTER as CONTACT_ADAPTER
from embodied_studio.simulation.physics.articulation.slender import ADAPTER, chain_measurements, rotate_xyzw
from embodied_studio.simulation.physics.physics import duration_steps, positive, region, require_fields, require_number


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "strand criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported strand criteria")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Declare nonempty checks")
    ids = set()
    for c in criteria["checks"]:
        fields = {
            "joint_gap": "max_gap_m",
            "frame_bend": "min_angle_rad max_angle_rad",
            "minimum_z": "plane_z_m tolerance_m",
            "link_region": "link region duration_s",
            "settled": "duration_s max_linear_speed_m_s max_angular_speed_rad_s",
            "passage": "pose half_extent_m direction minimum_fraction",
        }
        if not isinstance(c, dict) or c.get("kind") not in fields:
            raise ValueError("Unsupported strand check")
        require_fields(c, "id chain kind " + fields[c["kind"]] + (" phase" if "phase" in c else ""), "strand check")
        if "phase" in c and (type(c["phase"]) is not int or c["phase"] < 0):
            raise ValueError("Select an actual observed phase")
        if not isinstance(c["id"], str) or not c["id"].strip() or c["id"] in ids:
            raise ValueError("Check IDs must be unique and nonempty")
        ids.add(c["id"])
        if not isinstance(c["chain"], str) or not c["chain"].strip():
            raise ValueError("Name a configured chain")
        if c["kind"] == "passage":
            if "phase" in c:
                raise ValueError("Strand passage checks the complete retained trajectory")
            validate_aperture(c)
            require_number(c["minimum_fraction"], "passage fraction", minimum=1e-9, maximum=1)
            continue
        for key in fields[c["kind"]].split():
            if key == "region":
                region(c[key])
            elif key == "link":
                if not isinstance(c[key], str):
                    raise ValueError("Name a native chain link")
            else:
                require_number(c[key], key, **({} if key == "plane_z_m" else {"minimum": 0}))
        if "duration_s" in c:
            positive(c["duration_s"], "duration")
        if c["kind"] == "frame_bend" and not 0 <= c["min_angle_rad"] <= c["max_angle_rad"] <= math.pi:
            raise ValueError("Invalid frame angle bounds")
    return criteria


def evaluate_slender(report, rows, criteria, *, contact=False, structural_bonds_checked=False):
    validate_criteria(criteria)
    expected_adapter = CONTACT_ADAPTER if contact else ADAPTER
    if report.get("adapter") != expected_adapter or report.get("status") != "observed":
        raise ValueError("Require native strand observations")
    expected_attachments = bool(contact and structural_bonds_checked and report.get("surface_rigid_bonds"))
    if report.get("attachments") is not expected_attachments:
        raise ValueError("Unverified attachment physics")
    if any(
        report.get(k) is not False
        for k in (
            "object_pose_writes_after_reset",
            "chain_drive_target_writes_after_reset" if contact else "drive_target_writes_after_reset",
        )
    ):
        raise ValueError("Require strand without post-reset state writes, attachments or chain target changes")
    dt, steps = report["dt"], report["steps"]
    positive(dt, "timestep")
    if type(steps) is not int or steps < 1 or len(rows) != steps:
        raise ValueError("Incomplete strand trajectory")
    if report.get("native_final_step", -1) - report.get("native_initial_step", -1) != steps:
        raise ValueError("Native clock does not match observed steps")
    chains = report["chains"]
    if any(c["chain"] not in chains for c in criteria["checks"]):
        raise ValueError("Check names a missing chain")
    vertices = report["chain_collision_vertices_local_m"]
    if set(vertices) != {p for c in chains.values() for p in c["links"]}:
        raise ValueError("Segment geometry differs from observed chain links")
    points = {p: np.asarray(v, dtype=float) for p, v in vertices.items()}
    if any(v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Invalid retained segment geometry")
    samples = []
    for row in [{"step": 0, **report["initial"]}, *rows]:
        bounds = {}
        for link, v in points.items():
            state = row["states_xyzw"][link]
            world = rotate_xyzw(state[3:7], v) + state[:3]
            bounds[link] = {"min_m": world.min(0).tolist(), "max_m": world.max(0).tolist()}
        samples.append({**row, "collision_geometry_bounds": bounds})
    measured = []
    for i, row in enumerate(samples):
        if type(row.get("step")) is not int or row["step"] != i:
            raise ValueError("Strand samples must be consecutive")
        # Recompute connectivity from body poses rather than trusting summaries.
        measured.append({name: chain_measurements(chain, row["states_xyzw"]) for name, chain in chains.items()})
        for chain in chains.values():
            for link in chain["links"]:
                bounds = row["collision_geometry_bounds"][link]
                require_fields(bounds, "min_m max_m", "segment geometry bounds")
                for key in ("min_m", "max_m"):
                    if not isinstance(bounds[key], list) or len(bounds[key]) != 3:
                        raise ValueError("Require three-dimensional bounds")
                    for value in bounds[key]:
                        require_number(value, "segment bound")
                if any(a > b for a, b in zip(bounds["min_m"], bounds["max_m"])):
                    raise ValueError("Inverted segment bounds")
    checks, issues = [], []
    for c in criteria["checks"]:
        name = c["chain"]
        states = [m[name] for m in measured]
        item = {k: c[k] for k in ("id", "chain", "kind")}
        failures = []
        indices = [i for i, row in enumerate(samples) if "phase" not in c or row.get("phase") == c["phase"]]
        if not indices:
            raise ValueError("Selected chain phase was not observed")
        last = indices[-1]
        if "phase" in c:
            item["phase"] = c["phase"]
        if c["kind"] == "passage":
            passage = {c["id"]: {"body": name, **{k: c[k] for k in ("pose", "half_extent_m", "direction")}}}
            observer = NodePassageObserver(passage)
            observed = []
            for row in samples:
                world = []
                for link in chains[name]["links"]:
                    state = row["states_xyzw"][link]
                    world.append(rotate_xyzw(state[3:7], points[link]) + state[:3])
                observed.append({"step": row["step"], "node_passages": observer.sample({name: np.concatenate(world)})})
            result = evaluate_passages(
                {"plan": {"passages": passage}, "initial": observed[0]},
                observed[1:],
                [{"id": c["id"], "passage": c["id"], "minimum_fraction": c["minimum_fraction"]}],
            )
            checks.extend({**item, **value} for value in result["checks"])
            issues.extend({**value, "chain": name, "step": last, "time_s": last * dt} for value in result["issues"])
            continue
        if c["kind"] == "joint_gap":
            step = max(indices, key=lambda i: states[i]["maximum_joint_gap"]["gap_m"])
            witness = states[step]["maximum_joint_gap"]
            item.update(witness=witness, step=step, maximum_gap_m=witness["gap_m"])
            if witness["gap_m"] > c["max_gap_m"]:
                failures.append(("joint_separation_above_limit", step, witness, c["max_gap_m"]))
        elif c["kind"] == "frame_bend":
            witness = states[last]["maximum_joint_frame_angle"]
            item.update(witness=witness, angle_rad=witness["frame_angle_rad"])
            if not c["min_angle_rad"] <= witness["frame_angle_rad"] <= c["max_angle_rad"]:
                failures.append(("final_bend_outside_range", last, witness, [c["min_angle_rad"], c["max_angle_rad"]]))
        elif c["kind"] == "minimum_z":
            pairs = [
                (r["collision_geometry_bounds"][link]["min_m"][2], r["step"], link)
                for r in (samples[i] for i in indices)
                for link in chains[name]["links"]
            ]
            height, step, link = min(pairs)
            item.update(minimum_z_m=height, step=step, link=link)
            if height < c["plane_z_m"] - c["tolerance_m"]:
                failures.append(
                    (
                        "segment_geometry_below_plane",
                        step,
                        {"link": link, "z_m": height},
                        c["plane_z_m"] - c["tolerance_m"],
                    )
                )
        else:
            count = duration_steps(c["duration_s"], dt) + 1
            indices = indices[-count:]
            duration = (indices[-1] - indices[0]) * dt
            item["observed_duration_s"] = duration
            if len(indices) < count:
                failures.append(("insufficient_observation_duration", last, duration, c["duration_s"]))
            if c["kind"] == "link_region":
                if c["link"] not in chains[name]["links"]:
                    raise ValueError("Region check link is not in the named chain")
                outside = [
                    r["step"]
                    for r in (samples[i] for i in indices)
                    if not all(
                        inside(r["collision_geometry_bounds"][c["link"]][key], c["region"])
                        for key in ("min_m", "max_m")
                    )
                ]
                item["outside_steps"] = outside[:20]
                if outside:
                    failures.append(
                        (
                            "link_geometry_outside_region",
                            outside[0],
                            samples[outside[0]]["collision_geometry_bounds"][c["link"]],
                            c["region"],
                        )
                    )
            else:
                for key, bound, code in (
                    ("maximum_link_speed_m_s", "max_linear_speed_m_s", "link_speed_above_limit"),
                    ("maximum_link_angular_speed_rad_s", "max_angular_speed_rad_s", "link_spin_above_limit"),
                ):
                    step = max(indices, key=lambda i: states[i][key])
                    item[key] = states[step][key]
                    if states[step][key] > c[bound]:
                        failures.append((code, step, states[step][key], c[bound]))
        item["passed"] = not failures
        checks.append(item)
        for code, step, observed, expected in failures:
            issues.append(
                {
                    "check_id": c["id"],
                    "chain": name,
                    "code": code,
                    "step": step,
                    "time_s": step * dt,
                    "observed": observed,
                    "expected": expected,
                }
            )
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "scope": "Discrete strand observations; other mechanism drives are allowed only in explicit contact probes. "
        "Convex geometry bounds omit contact offsets. "
        "Frame bend is not continuum strain, knot validity, robot grasp or material calibration.",
    }
