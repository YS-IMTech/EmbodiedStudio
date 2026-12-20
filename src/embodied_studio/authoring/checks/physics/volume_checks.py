"""Volume feedback separates contact bounds from simulation cage diagnostics."""

from embodied_studio.authoring.checks.physics.surface_checks import (
    evaluate_surface,
    validate_criteria as validate_surface_criteria,
)
from embodied_studio.simulation.physics.deformable.surface import ADAPTER as SURFACE_ADAPTER
from embodied_studio.simulation.physics.deformable.volume import ADAPTER
from embodied_studio.simulation.physics.physics import positive, require_fields, require_number, require_prim

COMMON = {"shape_change", "settled_centroid", "settled_positions", "bounds_region"}


def validate_criteria(criteria):
    require_fields(criteria, "schema_version checks", "volume criteria")
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported volume criteria schema")
    if not isinstance(criteria["checks"], list) or not criteria["checks"]:
        raise ValueError("Provide volume checks")
    names = set()
    for check in criteria["checks"]:
        if not isinstance(check, dict):
            raise ValueError("Invalid volume check")
        if check.get("kind") in COMMON:
            validate_surface_criteria({"schema_version": 1, "checks": [check]})
        elif check.get("kind") == "collision_minimum_z":
            require_fields(check, "id body kind plane_z_m tolerance_m", "collision clearance check")
            require_number(check["plane_z_m"], "collision reference plane")
            require_number(check["tolerance_m"], "collision tolerance", minimum=0)
        elif check.get("kind") == "tet_ratio":
            require_fields(check, "id body kind minimum_ratio maximum_ratio", "tetrahedral quality check")
            positive(check["minimum_ratio"], "Minimum tetrahedral ratio")
            require_number(check["maximum_ratio"], "maximum ratio", minimum=check["minimum_ratio"])
        else:
            raise ValueError("Unsupported volume check; collision and simulation bounds are distinct")
        require_prim(check["body"])
        if not isinstance(check["id"], str) or not check["id"].strip() or check["id"] in names:
            raise ValueError("Provide unique nonempty check IDs")
        names.add(check["id"])
    return criteria


def evaluate_volume(report, rows, criteria, *, node_arrays=None, structural_bonds_checked=False):
    validate_criteria(criteria)
    if (
        report.get("status") != "observed"
        or report.get("adapter") != ADAPTER
        or report.get("volume_measurements_schema_version") != 1
        or report.get("tet_reference") != "native_rest_shape"
    ):
        raise ValueError("Require native volume observations")
    paths = set(report["volumes"])
    if not paths or any(c["body"] not in paths for c in criteria["checks"]):
        raise ValueError("Volume check names a missing native body")
    # Reuse the common *simulation-node* state and trajectory validator. Its
    # unbounded shape checks validate input consistency only, not qualification.
    projected = {**report, "adapter": SURFACE_ADAPTER, "surfaces": report["volumes"]}

    def project(row):
        return {**row, "surfaces": row["volumes"], "surface_diagnostics": row["volume_diagnostics"]}

    projected["initial"] = project(report["initial"])
    common = [c for c in criteria["checks"] if c["kind"] in COMMON]
    base = evaluate_surface(
        projected,
        [project(row) for row in rows],
        {
            "schema_version": 1,
            "checks": [
                {
                    "id": "validate_" + str(i),
                    "kind": "shape_change",
                    "body": path,
                    "minimum_rms_m": 0,
                    "maximum_rms_m": 1e30,
                }
                for i, path in enumerate(sorted(paths))
            ]
            + common,
        },
        node_arrays=node_arrays,
        structural_bonds_checked=structural_bonds_checked,
    )
    result = {**base, "checks": [c for c in base["checks"] if c["id"] in {x["id"] for x in common}]}
    samples = [{"step": 0, **report["initial"]}, *rows]
    for row in samples:
        for path in paths:
            quality, bounds = row["tet_quality"][path], row["collision_bounds"][path]
            require_fields(bounds, "min_m max_m node_count", "collision bounds")
            if type(bounds["node_count"]) is not int or bounds["node_count"] < 1:
                raise ValueError("Missing native collision nodes")
            for key in ("min_m", "max_m"):
                if not isinstance(bounds[key], list) or len(bounds[key]) != 3:
                    raise ValueError("Collision bounds require three coordinates")
                for v in bounds[key]:
                    require_number(v, "collision coordinate")
            if any(a > b for a, b in zip(bounds["min_m"], bounds["max_m"])):
                raise ValueError("Inverted collision bounds")
            require_fields(
                quality, "minimum_ratio maximum_ratio inverted_elements element_count worst_element", "tet quality"
            )
            for key in ("minimum_ratio", "maximum_ratio"):
                require_number(quality[key], "tet ratio")
            if quality["minimum_ratio"] > quality["maximum_ratio"]:
                raise ValueError("Inverted tetrahedral ratio bounds")
            count, inverted = quality["element_count"], quality["inverted_elements"]
            if type(count) is not int or count < 1 or type(inverted) is not int or not 0 <= inverted <= count:
                raise ValueError("Invalid tetrahedral counts")
            if bool(inverted) != (quality["minimum_ratio"] <= 0):
                raise ValueError("Inconsistent inversion observation")
            witness = quality["worst_element"]
            require_fields(witness, "index node_indices positions_m", "tet witness")
            if type(witness["index"]) is not int or not 0 <= witness["index"] < count:
                raise ValueError("Invalid tetrahedral witness index")
            if (
                not isinstance(witness["node_indices"], list)
                or len(witness["node_indices"]) != 4
                or len(set(witness["node_indices"])) != 4
                or any(
                    type(i) is not int or not 0 <= i < report["volumes"][path]["node_count"]
                    for i in witness["node_indices"]
                )
            ):
                raise ValueError("Invalid tetrahedral witness nodes")
            if not isinstance(witness["positions_m"], list) or len(witness["positions_m"]) != 4:
                raise ValueError("Invalid tetrahedral witness positions")
            for xyz in witness["positions_m"]:
                if not isinstance(xyz, list) or len(xyz) != 3:
                    raise ValueError("Tetrahedral position needs three coordinates")
                for v in xyz:
                    require_number(v, "tetrahedral coordinate")
    # Inversion always blocks a usable-volume verdict, even if not named by the
    # author. Keep a single worst witness per body instead of thousands of issues.
    for path in sorted(paths):
        worst = min(samples, key=lambda row: row["tet_quality"][path]["minimum_ratio"])
        q = worst["tet_quality"][path]
        if q["inverted_elements"]:
            result["issues"].append(
                {
                    "code": "inverted_tetrahedra",
                    "body": path,
                    "step": worst["step"],
                    "time_s": worst["step"] * report["dt"],
                    "observed": q,
                    "expected": "No collapsed or inverted native simulation elements",
                }
            )
    for check in criteria["checks"]:
        if check["kind"] in COMMON:
            continue
        path = check["body"]
        if check["kind"] == "collision_minimum_z":
            worst = min(samples, key=lambda row: row["collision_bounds"][path]["min_m"][2])
            observed = worst["collision_bounds"][path]["min_m"][2]
            expected = check["plane_z_m"] - check["tolerance_m"]
            passed = observed >= expected
            code = "collision_nodes_below_reference_plane"
        else:
            worst = min(samples, key=lambda row: row["tet_quality"][path]["minimum_ratio"])
            observed = [
                worst["tet_quality"][path]["minimum_ratio"],
                max(row["tet_quality"][path]["maximum_ratio"] for row in samples),
            ]
            expected = [check["minimum_ratio"], check["maximum_ratio"]]
            passed = expected[0] <= observed[0] and observed[1] <= expected[1]
            if observed[0] >= expected[0] and observed[1] > expected[1]:
                worst = max(samples, key=lambda row: row["tet_quality"][path]["maximum_ratio"])
            code = "tet_volume_ratio_outside_range"
        result["checks"].append(
            {"id": check["id"], "body": path, "kind": check["kind"], "passed": passed, "observed": observed}
        )
        if not passed:
            result["issues"].append(
                {
                    "check_id": check["id"],
                    "body": path,
                    "code": code,
                    "observed": observed,
                    "expected": expected,
                    "step": worst["step"],
                    "time_s": worst["step"] * report["dt"],
                }
            )
    result.update(
        status="failed" if result["issues"] else "passed",
        scope="Sampled native volume and collision nodes only; not material calibration or task acceptance",
    )
    return result
