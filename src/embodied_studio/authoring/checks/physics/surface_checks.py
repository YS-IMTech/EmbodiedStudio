"""Measured passive-surface feedback; proposed criteria never grant acceptance."""

import math

from embodied_studio.authoring.checks.physics.motion_checks import inside
from embodied_studio.simulation.measurements.node_motion import (
    WINDOW_S,
    motion_feedback,
    verify_motion_arrays,
)
from embodied_studio.simulation.measurements.sheet_fold import FIELDS as FOLD_FIELDS, final_fold, validate_fold
from embodied_studio.simulation.physics.deformable.surface import ADAPTER
from embodied_studio.simulation.physics.physics import (
    duration_steps,
    positive,
    region,
    require_fields,
    require_number,
    require_prim,
)


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "surface criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported surface check schema")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide nonempty surface checks")
    names = set()
    for check in criteria["checks"]:
        fields = {
            "minimum_z": "id body kind plane_z_m tolerance_m",
            "shape_change": "id body kind minimum_rms_m maximum_rms_m",
            "settled_centroid": "id body kind region duration_s max_speed_m_s",
            "settled_positions": "id body kind region duration_s max_node_span_m max_centroid_span_m",
            "bounds_region": "id body kind region duration_s",
            "self_crossings_final": "id body kind",
            "folded_layers": "id body kind " + FOLD_FIELDS,
        }
        if not isinstance(check, dict) or check.get("kind") not in fields:
            raise ValueError("Unsupported surface check")
        require_fields(check, fields[check["kind"]], "surface check")
        if not isinstance(check["id"], str) or not check["id"].strip() or check["id"] in names:
            raise ValueError("Provide unique nonempty check IDs")
        names.add(check["id"])
        require_prim(check["body"])
        if check["kind"] == "self_crossings_final":
            continue
        if check["kind"] == "folded_layers":
            validate_fold(check)
            continue
        if check["kind"] == "minimum_z":
            require_number(check["plane_z_m"], "reference plane")
            require_number(check["tolerance_m"], "plane tolerance", minimum=0)
        elif check["kind"] == "shape_change":
            for key in ("minimum_rms_m", "maximum_rms_m"):
                require_number(check[key], key, minimum=0)
            if check["minimum_rms_m"] > check["maximum_rms_m"]:
                raise ValueError("Shape residual bounds are reversed")
        else:
            region(check["region"])
            require_number(check["duration_s"], "observation duration", minimum=0)
            if check["kind"] == "bounds_region":
                continue
            positive(check["duration_s"], "settled duration")
            if check["kind"] == "settled_centroid":
                require_number(check["max_speed_m_s"], "speed bound", minimum=0)
            else:
                for key in ("max_node_span_m", "max_centroid_span_m"):
                    require_number(check[key], key, minimum=0)
                if check["duration_s"] != WINDOW_S:
                    raise ValueError(f"settled_positions requires the native final {WINDOW_S}-second window")
    return criteria


def evaluate_surface(report, rows, criteria, *, node_arrays=None, structural_bonds_checked=False):
    validate_criteria(criteria)
    if report.get("status") != "observed" or report.get("adapter") != ADAPTER:
        raise ValueError("Require native surface observations")
    expected_attachments = bool(structural_bonds_checked and report.get("surface_rigid_bonds"))
    if report.get("attachments") is not expected_attachments:
        raise ValueError("Unverified attachment physics")
    for key in ("node_writes_after_reset", "object_pose_writes_after_reset"):
        if report.get(key) is not False:
            raise ValueError("Require passive observations without post-reset writes or attachments")
    dt = report["dt"]
    positive(dt, "timestep")
    if type(report["steps"]) is not int or report["steps"] < 1 or len(rows) != report["steps"]:
        raise ValueError("Incomplete surface trajectory")
    bodies = {check["body"] for check in criteria["checks"]}
    version = report.get("node_diagnostics_schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported surface node diagnostics version")
    samples = [{"step": 0, **report["initial"]}, *rows]
    for step, row in enumerate(samples):
        if type(row.get("step")) is not int or row["step"] != step:
            raise ValueError("Surface samples must be consecutive")
        for body in bodies:
            state = row.get("surfaces", {}).get(body)
            require_fields(
                state, "min_m max_m centroid_m max_speed_m_s shape_residual_rms_m max_displacement_m", "surface sample"
            )
            for key in ("min_m", "max_m", "centroid_m"):
                if not isinstance(state[key], list) or len(state[key]) != 3:
                    raise ValueError("Surface positions require three coordinates")
                for number in state[key]:
                    require_number(number, "surface coordinate")
            if any(not a <= c <= b for a, b, c in zip(state["min_m"], state["max_m"], state["centroid_m"])):
                raise ValueError("Surface centroid must lie within node bounds")
            for key in ("max_speed_m_s", "shape_residual_rms_m", "max_displacement_m"):
                require_number(state[key], key, minimum=0)
            validate_diagnostics(row.get("surface_diagnostics", {}).get(body), state)
    windows = motion_feedback(report, bodies)
    position_bodies = {c["body"] for c in criteria["checks"] if c["kind"] == "settled_positions"}
    if position_bodies:
        verify_motion_arrays(report, samples, position_bodies, node_arrays)
    checks, issues = [], []
    for criterion in criteria["checks"]:
        states = [row["surfaces"][criterion["body"]] for row in samples]
        item = {key: criterion[key] for key in ("id", "body", "kind")}
        failures = []
        if criterion["kind"] == "folded_layers":
            measured = final_fold(report, criterion["body"], node_arrays, criterion)
            item.update(measured, step=len(rows), time_s=len(rows) * dt)
            if not measured["passed"]:
                failures.append(
                    (
                        "folded_layers_not_aligned",
                        measured["aligned_pair_fraction"],
                        criterion["minimum_aligned_fraction"],
                        len(rows),
                    )
                )
        elif criterion["kind"] == "self_crossings_final":
            from embodied_studio.simulation.geometry.mesh_self_contact import final_surface_crossings

            measured = final_surface_crossings(report, criterion["body"], node_arrays)
            item.update(measured, step=len(rows), time_s=len(rows) * dt)
            if measured["crossing_pairs"]:
                failures.append(("surface_final_self_crossings", measured["crossing_pairs"], 0, len(rows)))
        elif criterion["kind"] == "minimum_z":
            step = min(range(len(states)), key=lambda i: states[i]["min_m"][2])
            actual = states[step]["min_m"][2]
            bound = criterion["plane_z_m"] - criterion["tolerance_m"]
            item.update(minimum_z_m=actual, step=step, time_s=step * dt)
            if actual < bound:
                failures.append(("nodes_below_reference_plane", actual, bound, step))
        elif criterion["kind"] == "shape_change":
            actual = states[-1]["shape_residual_rms_m"]
            item["shape_residual_rms_m"] = actual
            if not criterion["minimum_rms_m"] <= actual <= criterion["maximum_rms_m"]:
                failures.append(
                    (
                        "shape_change_outside_range",
                        actual,
                        [criterion["minimum_rms_m"], criterion["maximum_rms_m"]],
                        len(rows),
                    )
                )
        elif criterion["kind"] == "bounds_region":
            count = duration_steps(criterion["duration_s"], dt) + 1
            window = states[-count:]
            covered = (len(window) - 1) * dt
            outside = [
                len(states) - len(window) + i
                for i, s in enumerate(window)
                if not inside(s["min_m"], criterion["region"]) or not inside(s["max_m"], criterion["region"])
            ]
            item.update(
                observed_duration_s=covered,
                outside_steps=outside[:20],
                final_bounds={k: states[-1][k] for k in ("min_m", "max_m")},
                maximum_node_speed_m_s=max(s["max_speed_m_s"] for s in window),
                motion_role="diagnostic_only; containment does not require settling",
            )
            if len(window) < count:
                failures.append(("insufficient_observation_duration", covered, criterion["duration_s"], len(rows)))
            if outside:
                failures.append(("nodes_outside_region", states[outside[0]], criterion["region"], outside[0]))
        else:
            count = duration_steps(criterion["duration_s"], dt) + 1
            start = max(0, len(states) - count)
            window = states[start:]
            covered = (len(window) - 1) * dt
            outside = [start + i for i, s in enumerate(window) if not inside(s["centroid_m"], criterion["region"])]
            worst = start + max(range(len(window)), key=lambda i: window[i]["max_speed_m_s"])
            speed = states[worst]["max_speed_m_s"]
            item.update(
                observed_duration_s=covered,
                maximum_node_speed_m_s=speed,
                outside_steps=outside[:20],
                maximum_speed_step=worst,
                maximum_speed_time_s=worst * dt,
            )
            if len(window) < count:
                failures.append(("insufficient_observation_duration", covered, criterion["duration_s"], len(rows)))
            if outside:
                failures.append(
                    ("centroid_outside_region", states[outside[0]]["centroid_m"], criterion["region"], outside[0])
                )
            if criterion["kind"] == "settled_centroid":
                quiet_start = len(states) - 1
                while (
                    quiet_start >= start
                    and states[quiet_start]["max_speed_m_s"] <= criterion["max_speed_m_s"]
                    and inside(states[quiet_start]["centroid_m"], criterion["region"])
                ):
                    quiet_start -= 1
                item["quiet_tail_duration_s"] = max(0, len(states) - quiet_start - 2) * dt
                if speed > criterion["max_speed_m_s"]:
                    failures.append(("node_speed_above_limit", speed, criterion["max_speed_m_s"], worst))
            else:
                motion = windows[criterion["body"]]
                if motion["start_step"] != start or motion["requested_duration_s"] != criterion["duration_s"]:
                    raise ValueError("Native motion window does not match settled_positions interval")
                centroids = [s["centroid_m"] for s in window]
                lo = [min(x[i] for x in centroids) for i in range(3)]
                hi = [max(x[i] for x in centroids) for i in range(3)]
                centroid_span = math.dist(lo, hi)
                node_span = motion["maximum_node_bbox_diagonal_m"]
                item.update(
                    start_step=start,
                    end_step=len(rows),
                    maximum_node_bbox_diagonal_m=node_span,
                    centroid_bbox_diagonal_m=centroid_span,
                    centroid_min_m=lo,
                    centroid_max_m=hi,
                    centroid_definition="arithmetic mean of simulation nodes, not mass-weighted center of mass",
                    largest_span_node=motion["largest_span_node"],
                    velocity_role="diagnostic; no velocity threshold in this position criterion",
                )
                for code, actual, limit in (
                    ("node_excursion_above_limit", node_span, criterion["max_node_span_m"]),
                    ("centroid_excursion_above_limit", centroid_span, criterion["max_centroid_span_m"]),
                ):
                    if actual > limit:
                        failures.append((code, actual, limit, None))
        item["passed"] = not failures
        checks.append(item)
        for code, observed, expected, step in failures:
            issue = {
                "check_id": item["id"],
                "body": item["body"],
                "code": code,
                "observed": observed,
                "expected": expected,
                "step": step,
                "time_s": step * dt if step is not None else None,
            }
            if code in {"node_speed_above_limit", "nodes_below_reference_plane"}:
                key = "fastest_node" if code == "node_speed_above_limit" else "lowest_node"
                issue["native_node_witness"] = samples[step]["surface_diagnostics"][item["body"]][key]
            issues.append(issue)
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "task_acceptance": False,
        "node_motion_windows": windows,
        "scope": "Sampled nodes only. Plane crossings are not contact diagnoses; "
        "shape change is not a material calibration.",
    }


def validate_diagnostics(value, state):
    """Reject missing or inconsistent node witnesses."""
    require_fields(value, "node_count fastest_node lowest_node rms_speed_m_s centroid_velocity_m_s", "node diagnostics")
    count = value["node_count"]
    if type(count) is not int or count < 1:
        raise ValueError("Invalid diagnostic node count")
    for key in ("fastest_node", "lowest_node"):
        item = value[key]
        require_fields(item, "node_index position_m velocity_m_s", "node witness")
        if type(item["node_index"]) is not int or not 0 <= item["node_index"] < count:
            raise ValueError("Invalid diagnostic node index")
        for field in ("position_m", "velocity_m_s"):
            if not isinstance(item[field], list) or len(item[field]) != 3:
                raise ValueError("Node witness needs three coordinates")
            for number in item[field]:
                require_number(number, "node witness coordinate")
        if not all(a <= c <= b for a, b, c in zip(state["min_m"], state["max_m"], item["position_m"])):
            raise ValueError("Node witness is outside sampled bounds")
    if not math.isclose(
        math.dist(value["fastest_node"]["velocity_m_s"], [0, 0, 0]), state["max_speed_m_s"], rel_tol=1e-8, abs_tol=1e-10
    ):
        raise ValueError("Fastest node does not match measured speed")
    if value["lowest_node"]["position_m"][2] != state["min_m"][2]:
        raise ValueError("Lowest node does not match measured bound")
    require_number(value["rms_speed_m_s"], "RMS speed", minimum=0, maximum=state["max_speed_m_s"] + 1e-10)
    center_v = value["centroid_velocity_m_s"]
    if not isinstance(center_v, list) or len(center_v) != 3:
        raise ValueError("Centroid velocity needs three coordinates")
    for number in center_v:
        require_number(number, "centroid velocity")
