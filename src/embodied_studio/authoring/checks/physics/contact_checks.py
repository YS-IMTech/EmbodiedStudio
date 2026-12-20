"""Check explicit joint phases and persistent deformable node selections together."""

import numpy as np

from embodied_studio.authoring.checks.physics.mechanism_checks import evaluate_mechanism, phase_index
from embodied_studio.authoring.checks.physics.motion_checks import inside
from embodied_studio.authoring.checks.physics.rigid_interaction_checks import (
    evaluate_rigid_interaction,
    validate_criteria as validate_rigid,
)
from embodied_studio.authoring.checks.physics.slender_checks import (
    evaluate_slender,
    validate_criteria as validate_chains,
)
from embodied_studio.authoring.checks.physics.surface_checks import (
    evaluate_surface,
    validate_criteria as validate_surface,
)
from embodied_studio.authoring.checks.physics.volume_checks import evaluate_volume, validate_criteria as validate_volume
from embodied_studio.simulation.measurements.contact_geometry import (
    evaluate_penetration,
    validate_penetration_checks,
)
from embodied_studio.simulation.measurements.contact_observer import selection_indices
from embodied_studio.simulation.measurements.deformable_overlap import evaluate_pairs
from embodied_studio.simulation.measurements.node_passage import (
    evaluate_passages,
    validate_passage_checks,
)
from embodied_studio.simulation.physics.articulation.contact import ADAPTER, deformable_kinds
from embodied_studio.simulation.physics.articulation.mechanism import ADAPTER as MECHANISM_ADAPTER
from embodied_studio.simulation.physics.deformable.surface import ADAPTER as SURFACE_ADAPTER
from embodied_studio.simulation.physics.deformable.volume import ADAPTER as VOLUME_ADAPTER
from embodied_studio.simulation.physics.physics import duration_steps, positive, region, require_fields, require_number

# The robot scene probe's observations, checked as deformable contact.
ROBOT_ADAPTER = "robot_deformable_contact"


def validate_criteria(criteria, *, robot=False):
    require_fields(
        criteria,
        "schema_version deformable_kind deformable_checks joint_checks selection_checks"
        + (" chain_checks" if "chain_checks" in criteria else "")
        + (" penetration_checks" if "penetration_checks" in criteria else "")
        + (" deformable_pair_checks" if "deformable_pair_checks" in criteria else "")
        + (" selection_distance_checks" if "selection_distance_checks" in criteria else "")
        + (" passage_checks" if "passage_checks" in criteria else "")
        + (" rigid_checks" if "rigid_checks" in criteria else "")
        + (" bond_checks" if "bond_checks" in criteria else ""),
        "contact criteria",
    )
    if type(criteria["schema_version"]) is not int or criteria["schema_version"] != 1:
        raise ValueError("Unsupported contact criteria schema")
    kinds = deformable_kinds(criteria)
    if len(kinds) == 2:
        require_fields(criteria["deformable_checks"], "surface volume", "mixed-family checks")
    for kind in kinds:
        checks = criteria["deformable_checks"][kind] if len(kinds) == 2 else criteria["deformable_checks"]
        validate = validate_surface if kind == "surface" else validate_volume
        validate({"schema_version": 1, "checks": checks})
    if not isinstance(criteria["joint_checks"], list) or (not robot and not criteria["joint_checks"]):
        raise ValueError("Contact checks must include observed joint actuation")
    if robot and criteria["joint_checks"]:
        raise ValueError("Robot actuation is checked by robot criteria; scene joint checks are separate")
    if not isinstance(criteria["selection_checks"], list) or not criteria["selection_checks"]:
        raise ValueError("Contact checks must include persistent deformable selection behavior")
    if "chain_checks" in criteria:
        validate_chains({"schema_version": 1, "checks": criteria["chain_checks"]})
    if "penetration_checks" in criteria:
        validate_penetration_checks(criteria["penetration_checks"])
    if "deformable_pair_checks" in criteria:
        validate_penetration_checks(criteria["deformable_pair_checks"])
    if "passage_checks" in criteria:
        validate_passage_checks(criteria["passage_checks"])
    if "rigid_checks" in criteria:
        if robot:
            raise ValueError("Rigid fixture force checks require the mechanism probe")
        validate_rigid(criteria["rigid_checks"], require_payload=False)
    names = set()
    for c in criteria["selection_checks"]:
        require_fields(c, "id selection phase region duration_s", "selection check")
        if not isinstance(c["id"], str) or not c["id"].strip() or c["id"] in names:
            raise ValueError("Provide unique selection check IDs")
        names.add(c["id"])
        if not isinstance(c["selection"], str) or not c["selection"].strip():
            raise ValueError("Select a named persistent node group")
        phase_index(c["phase"])
        region(c["region"])
        require_number(c["duration_s"], "selection observation duration", minimum=0)
    validate_selection_distances(criteria.get("selection_distance_checks", []))
    return criteria


def validate_selection_distances(checks):
    if not isinstance(checks, list):
        raise ValueError("Selection distances must be a list")
    names = set()
    for c in checks:
        require_fields(c, "id selection_a selection_b phase duration_s max_distance_m", "selection distance")
        if not isinstance(c["id"], str) or not c["id"].strip() or c["id"] in names:
            raise ValueError("Provide unique selection distance IDs")
        names.add(c["id"])
        if any(not isinstance(c[k], str) or not c[k].strip() for k in ("selection_a", "selection_b")):
            raise ValueError("Select two named node groups")
        if c["selection_a"] == c["selection_b"]:
            raise ValueError("Select distinct node groups")
        phase_index(c["phase"])
        require_number(c["duration_s"], "selection distance duration", minimum=0)
        positive(c["max_distance_m"], "selection maximum distance")


def evaluate_selection_distances(report, rows, criteria):
    validate_selection_distances(criteria)
    checks, issues = [], []
    for c in criteria:
        if any(c[k] not in report["node_selections"] for k in ("selection_a", "selection_b")):
            raise ValueError("Selection distance names an unobserved group")
        phase = phase_index(c["phase"], len(report["plan"]["phases"]))
        count = duration_steps(c["duration_s"], report["dt"]) + 1
        window = [r for r in rows if r["phase"] == phase][-count:]
        if len(window) != count:
            raise ValueError("Insufficient phase observations for selection distance")
        distances = [
            float(
                np.linalg.norm(
                    np.asarray(r["selection_states"][c["selection_a"]]["centroid_m"])
                    - np.asarray(r["selection_states"][c["selection_b"]]["centroid_m"])
                )
            )
            for r in window
        ]
        index = int(np.argmax(distances))
        measured = distances[index]
        passed = measured <= c["max_distance_m"]
        checks.append(
            {
                "id": c["id"],
                "component": "selection_distance",
                "maximum_distance_m": measured,
                "observed_duration_s": (count - 1) * report["dt"],
                "passed": passed,
            }
        )
        if not passed:
            row = window[index]
            issues.append(
                {
                    "check_id": c["id"],
                    "component": "selection_distance",
                    "code": "selected_centroids_too_far_apart",
                    "observed": measured,
                    "expected": c["max_distance_m"],
                    "step": row["step"],
                    "time_s": row["step"] * report["dt"],
                }
            )
    return {"checks": checks, "issues": issues}


def evaluate_contact(report, rows, criteria, *, node_arrays=None, robot=False):
    validate_criteria(criteria, robot=robot)
    kind = criteria["deformable_kind"]
    kinds = deformable_kinds(criteria)
    expected_adapter = ROBOT_ADAPTER if robot else ADAPTER
    if report.get("adapter") != expected_adapter or report.get("deformable_kind") != kind:
        raise ValueError("Require matching native deformable-contact observations")
    if bool(report.get("chains")) != bool(criteria.get("chain_checks")):
        raise ValueError("Observe and check flexible chains together when included in a contact candidate")
    from embodied_studio.simulation.physics.deformable.surface_rigid_bonds import evaluate_bonds

    bonds = evaluate_bonds(report, rows, criteria.get("bond_checks"))
    joints = (
        {"checks": [], "issues": []}
        if robot
        else evaluate_mechanism(
            {**report, "adapter": MECHANISM_ADAPTER},
            rows,
            {"schema_version": 1, "checks": criteria["joint_checks"]},
        )
    )
    deformable = {"checks": [], "issues": [], "node_motion_windows": {}}
    body_kinds = {}
    for family in kinds:
        evaluate = evaluate_surface if family == "surface" else evaluate_volume
        adapter = SURFACE_ADAPTER if family == "surface" else VOLUME_ADAPTER
        family_checks = criteria["deformable_checks"][family] if len(kinds) == 2 else criteria["deformable_checks"]
        result = evaluate(
            {**report, "adapter": adapter},
            rows,
            {"schema_version": 1, "checks": family_checks},
            node_arrays=node_arrays,
            structural_bonds_checked=bool(report.get("surface_rigid_bonds")),
        )
        for key in ("checks", "issues"):
            deformable[key].extend(result[key])
        deformable["node_motion_windows"].update(result.get("node_motion_windows", {}))
        for body in report[family + "s"]:
            if body in body_kinds:
                raise ValueError("A native body cannot belong to multiple deformable families")
            body_kinds[body] = family
    if node_arrays is None:
        raise ValueError("Contact evidence requires retained initial node arrays")
    samples = [{"step": 0, **report["initial"]}, *rows]
    declared = report["plan"]["node_selections"]
    if not declared or set(declared) != set(report["node_selections"]):
        raise ValueError("Native node groups differ from the fixed observation plan")
    for name, source in declared.items():
        selection = report["node_selections"][name]
        if any(selection[k] != source[k] for k in ("body", "initial_region")):
            raise ValueError("Native node selection changed")
        node_source = source.get("node_source", "simulation")
        if node_source not in ("simulation", "collision") or selection.get("node_source", "simulation") != node_source:
            raise ValueError("Native selection measurement source changed")
        if selection["body"] not in body_kinds:
            raise ValueError("Selection names an undeclared native deformable")
        family = body_kinds[selection["body"]]
        info = report[family + "s"][selection["body"]]
        suffix = "_collision_initial" if node_source == "collision" else "_initial"
        count = info.get("collision_node_count") if node_source == "collision" else info["node_count"]
        initial = np.asarray(node_arrays[info["array_key"] + suffix], dtype=float)
        if initial.shape != (count, 3) or not np.isfinite(initial).all():
            raise ValueError("Invalid initial node arrays")
        indices = selection_indices(initial, selection["initial_region"])
        if (
            not isinstance(selection["node_indices"], list)
            or any(type(i) is not int for i in selection["node_indices"])
            or selection["node_indices"] != indices.tolist()
        ):
            raise ValueError("Node selection must keep original identities through all phases")
        for row in samples:
            state = row["selection_states"][name]
            require_fields(state, "node_count min_m max_m centroid_m", "selection state")
            if type(state["node_count"]) is not int or state["node_count"] != len(indices):
                raise ValueError("Observed selection lost or changed nodes")
            for field in ("min_m", "max_m"):
                if not isinstance(state[field], list) or len(state[field]) != 3:
                    raise ValueError("Selection bounds need three coordinates")
                for v in state[field]:
                    require_number(v, "selection coordinate")
            if any(a > b for a, b in zip(state["min_m"], state["max_m"])):
                raise ValueError("Inverted selection bounds")
            xyz = state["centroid_m"]
            if not isinstance(xyz, list) or len(xyz) != 3:
                raise ValueError("Selection centroid needs three coordinates")
            for v in xyz:
                require_number(v, "selection centroid")
            whole = row["collision_bounds" if node_source == "collision" and family == "volume" else family + "s"][
                selection["body"]
            ]
            if not inside(state["min_m"], whole) or not inside(state["max_m"], whole):
                raise ValueError("Selected node bounds leave whole-body native bounds")
            if not inside(xyz, state):
                raise ValueError("Selection centroid outside native bounds")
        for key, expected in (
            ("min_m", initial[indices].min(0)),
            ("max_m", initial[indices].max(0)),
        ):
            if not np.array_equal(samples[0]["selection_states"][name][key], expected):
                raise ValueError("Initial selection bounds disagree with retained arrays")
    checks, issues = [], []
    for component, result in (("joint", joints), ("deformable", deformable), ("structural_bond", bonds)):
        checks.extend({**c, "component": component} for c in result["checks"])
        issues.extend({**i, "component": component} for i in result["issues"])
    if bool(report["plan"].get("rigid_observations")) != bool(criteria.get("rigid_checks")):
        raise ValueError("Observe and check rigid press/payload behavior together")
    if "rigid_checks" in criteria:
        rigid_result = evaluate_rigid_interaction(
            {**report, "adapter": MECHANISM_ADAPTER}, rows, criteria["rigid_checks"], require_payload=False
        )
        checks.extend({**c, "component": "rigid"} for c in rigid_result["checks"])
        issues.extend({**i, "component": "rigid"} for i in rigid_result["issues"])
    if "chain_checks" in criteria:
        chain_result = evaluate_slender(
            report,
            rows,
            {"schema_version": 1, "checks": criteria["chain_checks"]},
            contact=True,
            structural_bonds_checked=bool(report.get("surface_rigid_bonds")),
        )
        checks.extend({**c, "component": "chain"} for c in chain_result["checks"])
        issues.extend({**i, "component": "chain"} for i in chain_result["issues"])
    if report.get("penetration_pairs", {}) != report["plan"].get("penetration_pairs", {}):
        raise ValueError("Native penetration measurements differ from the retained plan")
    if bool(report.get("penetration_pairs")) != bool(criteria.get("penetration_checks")):
        raise ValueError("Observe and check node penetration pairs together")
    if "penetration_checks" in criteria:
        result = evaluate_penetration(report, rows, criteria["penetration_checks"])
        checks.extend({**c, "component": "penetration"} for c in result["checks"])
        issues.extend({**i, "component": "penetration"} for i in result["issues"])
    if report.get("deformable_pairs", {}) != report["plan"].get("deformable_pairs", {}):
        raise ValueError("Native surface/volume measurements differ from the retained plan")
    if bool(report.get("deformable_pairs")) != bool(criteria.get("deformable_pair_checks")):
        raise ValueError("Observe and check surface/volume pairs together")
    if "deformable_pair_checks" in criteria:
        result = evaluate_pairs(report, rows, criteria["deformable_pair_checks"])
        checks.extend({**c, "component": "deformable_pair"} for c in result["checks"])
        issues.extend({**i, "component": "deformable_pair"} for i in result["issues"])
    if bool(report["plan"].get("passages")) != bool(criteria.get("passage_checks")):
        raise ValueError("Observe and check passages together")
    if "passage_checks" in criteria:
        result = evaluate_passages(report, rows, criteria["passage_checks"])
        checks.extend({**c, "component": "passage"} for c in result["checks"])
        issues.extend({**i, "component": "passage"} for i in result["issues"])
    dt = report["dt"]
    distances = evaluate_selection_distances(report, rows, criteria.get("selection_distance_checks", []))
    checks.extend(distances["checks"])
    issues.extend(distances["issues"])
    for c in criteria["selection_checks"]:
        if c["selection"] not in declared:
            raise ValueError("Selection criterion names an unobserved group/phase")
        phase_id = phase_index(c["phase"], len(report["plan"]["phases"]))
        phase = [r for r in rows if r["phase"] == phase_id]
        count = duration_steps(c["duration_s"], dt) + 1
        window = phase[-count:]
        covered = (len(window) - 1) * dt
        outside = [
            r
            for r in window
            if any(not inside(r["selection_states"][c["selection"]][k], c["region"]) for k in ("min_m", "max_m"))
        ]
        failed = []
        if len(window) < count:
            failed.append(("insufficient_phase_observation", covered, c["duration_s"], window[-1]))
        if outside:
            failed.append(
                (
                    "selected_nodes_outside_region",
                    outside[0]["selection_states"][c["selection"]],
                    c["region"],
                    outside[0],
                )
            )
        checks.append(
            {
                "id": c["id"],
                "component": "selection",
                "selection": c["selection"],
                "phase": c["phase"],
                "observed_duration_s": covered,
                "outside_steps": [r["step"] for r in outside[:20]],
                "passed": not failed,
            }
        )
        for code, observed, expected, row in failed:
            issues.append(
                {
                    "check_id": c["id"],
                    "component": "selection",
                    "selection": c["selection"],
                    "code": code,
                    "observed": observed,
                    "expected": expected,
                    "step": row["step"],
                    "time_s": row["step"] * dt,
                }
            )
    return {
        "status": "failed" if issues else "passed",
        "checks": checks,
        "issues": issues,
        "node_motion_windows": deformable.get("node_motion_windows", {}),
        "task_acceptance": False,
        "scope": "Finite-force joint movement and fixed-node behavior, with optional measured rigid-pair forces. "
        "Rigid-pair force measurements do not measure deformable contact forces. Full contact-surface "
        "penetration and robot manipulation require additional evidence.",
    }
