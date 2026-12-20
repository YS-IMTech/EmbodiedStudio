"""Check disconnected payload motion and measured contact alongside joint action."""

import numpy as np

from embodied_studio.authoring.checks.physics.mechanism_checks import evaluate_mechanism, phase_index
from embodied_studio.simulation.geometry.collision_bounds import geometry_bounds, validate_geometry
from embodied_studio.simulation.geometry.collision_world import pose_matrix, wxyz_pose
from embodied_studio.simulation.physics.physics import (
    duration_steps,
    positive,
    region,
    require_fields,
    require_number,
    require_prim,
)


def validate_criteria(criteria, *, require_payload=True):
    require_fields(criteria, "schema_version joint_checks body_checks contact_checks", "rigid interaction criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported rigid interaction criteria")
    for key in ("joint_checks", "body_checks", "contact_checks"):
        if not isinstance(criteria[key], list):
            raise ValueError("Checks must be lists")
    if not criteria["joint_checks"] or (require_payload and not criteria["body_checks"]):
        raise ValueError("Observe actual joint action and payload behavior together")
    if not criteria["body_checks"] and not criteria["contact_checks"]:
        raise ValueError("Observe a payload or measured contact forces alongside joint motion")
    names = set()
    for c in criteria["body_checks"]:
        fields = {
            "region": "id body kind phase duration_s region",
            "minimum_z": "id body kind phase plane_z_m tolerance_m",
            "displacement": "id body kind phase minimum_m",
        }
        if c.get("kind") not in fields:
            raise ValueError("Unsupported rigid body check")
        require_fields(c, fields[c["kind"]], "payload check")
        require_prim(c["body"])
        phase_index(c["phase"])
        if c["kind"] == "region":
            region(c["region"])
            require_number(c["duration_s"], "region duration", minimum=0)
        elif c["kind"] == "minimum_z":
            require_number(c["plane_z_m"], "plane")
            require_number(c["tolerance_m"], "clearance tolerance", minimum=0)
        else:
            positive(c["minimum_m"], "required displacement")
    for c in criteria["contact_checks"]:
        require_fields(
            c,
            "id pair phase duration_s",
            "contact check",
            optional=("minimum_force_n", "maximum_force_n", "aggregation"),
        )
        if not isinstance(c["pair"], str) or not c["pair"]:
            raise ValueError("Name the observed contact pair")
        phase_index(c["phase"])
        require_number(c["duration_s"], "contact duration", minimum=0)
        if c.get("aggregation", "all_samples") not in {"all_samples", "peak", "mean"}:
            raise ValueError("Contact aggregation must be all_samples, peak or mean")
        if "minimum_force_n" in c:
            require_number(c["minimum_force_n"], "minimum force", minimum=0)
        if "maximum_force_n" in c:
            require_number(c["maximum_force_n"], "maximum force", minimum=c.get("minimum_force_n", 0))
    for c in criteria["joint_checks"] + criteria["body_checks"] + criteria["contact_checks"]:
        if not isinstance(c.get("id"), str) or not c["id"] or c["id"] in names:
            raise ValueError("Use unique check IDs across all components")
        names.add(c["id"])
    return criteria


def evaluate_rigid_interaction(report, rows, criteria, *, require_payload=True):
    validate_criteria(criteria, require_payload=require_payload)
    result = evaluate_mechanism(report, rows, dict(schema_version=1, checks=criteria["joint_checks"]))
    if report.get("free_bodies_have_no_joints") is not True or report.get("free_bodies_are_dynamic") is not True:
        raise ValueError("Payload freedom and native dynamic mode were not checked")
    spec = report["rigid_observations"]
    vertices = report["free_body_collision_vertices_local_m"]
    if spec != report["plan"].get("rigid_observations") or set(vertices) != set(spec["free_bodies"]):
        raise ValueError("Body observations differ from the retained probe plan")
    required = {c["body"] for c in criteria["body_checks"]}
    if required - set(vertices):
        raise ValueError("Payload was not independently observed")
    spheres = report.get("free_body_collision_spheres_local_m", {})
    if set(spheres) - set(vertices):
        raise ValueError("Sphere observations differ from the retained probe plan")
    geometry = {p: {"vertices": vertices[p], "spheres": spheres.get(p, [])} for p in required}
    for value in geometry.values():
        validate_geometry(value)
    for row in [report["initial"], *rows]:
        for p in required:
            s = np.asarray(row.get("rigid_states_xyzw", {}).get(p), dtype=float)
            if s.shape != (13,) or not np.isfinite(s).all():
                raise ValueError("Invalid payload state")
            pose_matrix(wxyz_pose(s))
        for name in spec["contact_pairs"]:
            f = np.asarray(row.get("pair_contact_force_n", {}).get(name), dtype=float)
            if f.shape != (3,) or not np.isfinite(f).all():
                raise ValueError("Invalid native pair contact force")
    dt = report["dt"]
    nphases = len(report["plan"]["phases"])

    def window(c):
        phase = phase_index(c["phase"], nphases)
        selected = [r for r in rows if r["phase"] == phase]
        if "duration_s" in c:
            selected = selected[-(duration_steps(c["duration_s"], dt) + 1) :]
        return selected

    def record(c, measurement, failures):
        result["checks"].append(
            {"id": c["id"], "component": "rigid_interaction", **measurement, "passed": not failures}
        )
        result["issues"].extend({"check_id": c["id"], "phase": c["phase"], **f} for f in failures)

    for c in criteria["body_checks"]:
        selected = window(c)
        body = c["body"]
        failures = []
        bounds = []
        for row in selected:
            state = row["rigid_states_xyzw"][body]
            bounds.append(geometry_bounds(geometry[body], wxyz_pose(state)))
        if c["kind"] == "region":
            covered = (len(selected) - 1) * dt
            if len(selected) <= duration_steps(c["duration_s"], dt):
                failures.append({"code": "insufficient_phase_observation", "observed_s": covered})
            violations = [
                i
                for i, (lo, hi) in enumerate(bounds)
                if np.any(lo < np.asarray(c["region"]["min_m"])) or np.any(hi > np.asarray(c["region"]["max_m"]))
            ]
            if violations:
                i = violations[0]
                failures.append(
                    {
                        "code": "payload_outside_region",
                        "step": selected[i]["step"],
                        "min_m": bounds[i][0].tolist(),
                        "max_m": bounds[i][1].tolist(),
                    }
                )
            measurement = {"body": body, "covered_s": covered, "violating_samples": len(violations)}
        elif c["kind"] == "minimum_z":
            i = min(range(len(bounds)), key=lambda i: bounds[i][0][2])
            lowest = float(bounds[i][0][2])
            limit = c["plane_z_m"] - c["tolerance_m"]
            if lowest < limit:
                failures.append(
                    {"code": "payload_below_plane", "step": selected[i]["step"], "observed_m": lowest, "limit_m": limit}
                )
            measurement = {"body": body, "minimum_z_m": lowest}
        else:
            before = np.asarray(report["initial"]["rigid_states_xyzw"][body][:3])
            after = np.asarray(selected[-1]["rigid_states_xyzw"][body][:3])
            displacement = float(np.linalg.norm(after - before))
            if displacement < c["minimum_m"]:
                failures.append(
                    {
                        "code": "payload_displacement_insufficient",
                        "step": selected[-1]["step"],
                        "observed_m": displacement,
                        "minimum_m": c["minimum_m"],
                    }
                )
            measurement = {"body": body, "displacement_m": displacement}
        record(c, measurement, failures)
    for c in criteria["contact_checks"]:
        if c["pair"] not in spec["contact_pairs"]:
            raise ValueError("Selected contact pair not observed")
        selected = window(c)
        forces = [float(np.linalg.norm(r["pair_contact_force_n"][c["pair"]])) for r in selected]
        failures = []
        covered = (len(selected) - 1) * dt
        if len(selected) <= duration_steps(c["duration_s"], dt):
            failures.append({"code": "insufficient_phase_observation", "observed_s": covered})
        aggregation = c.get("aggregation", "all_samples")
        measured = max(forces) if aggregation == "peak" else sum(forces) / len(forces)
        values = forces if aggregation == "all_samples" else [measured]
        bad = [
            i
            for i, f in enumerate(values)
            if ("minimum_force_n" in c and f < c["minimum_force_n"])
            or ("maximum_force_n" in c and f > c["maximum_force_n"])
        ]
        if bad:
            i = bad[0]
            failures.append(
                {
                    "code": "pair_contact_force_outside_range",
                    "step": selected[i]["step"] if aggregation == "all_samples" else selected[-1]["step"],
                    "observed_n": values[i],
                    "aggregation": aggregation,
                }
            )
        measurement = {
            "pair": c["pair"],
            "minimum_force_n": min(forces),
            "maximum_force_n": max(forces),
            "covered_s": covered,
            "mean_force_n": sum(forces) / len(forces),
            "aggregation": aggregation,
            "force_role": "explicit_limit" if "minimum_force_n" in c or "maximum_force_n" in c else "diagnostic_only",
        }
        record(c, measurement, failures)
    result["status"] = "failed" if result["issues"] else "passed"
    result["scope"] = "Native free payload, pair forces and joint action; not robot or full penetration qualification"
    return result
