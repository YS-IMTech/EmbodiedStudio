"""Requirement decisions over native measurements, separate from diagnostic limits."""

import copy

from embodied_studio.authoring.checks.qualification.policy_control_check import ACTION_PATH_PASSED
from embodied_studio.simulation.physics.physics import require_fields

RUNTIME_CHECKS = frozenset({"robots", "controllers", "cameras", "scorer", "reset"})


def verification_items(plan, stage=None):
    """Project verification assignments without rewriting retained user meaning."""
    requirements = {item["id"]: item for item in plan["requirements"]}
    return [
        {**item, "source": "\n".join(requirements[key]["source"] for key in item["requirement_ids"])}
        for item in plan["verification"]
        if stage is None or item["stage"] == stage
    ]


def runtime_obligations(plan):
    return verification_items(plan, "task_runtime")


def runtime_obligation_results(plan, native, behavior):
    """Resolve deferred checks only from their corresponding trusted runtime results."""
    observed = native.get("result", {})
    passed = native.get("status") == "passed" and observed.get("status") == "passed"
    available = {
        "robots": passed and bool(observed.get("initial_robots")),
        "controllers": passed and observed.get("robot_operation_validation") == ACTION_PATH_PASSED,
        "cameras": passed and observed.get("camera_qualification", {}).get("status") == "passed",
        "reset": passed and bool(observed.get("restored_robots")) and bool(observed.get("final_reset")),
        "scorer": behavior.get("report", {}).get("status") == "passed",
    }
    return {
        item["id"]: {
            "requirement_ids": item["requirement_ids"],
            "stage": "task_runtime",
            "status": "satisfied" if all(available[key] for key in item["checks"]) else "pending",
            "checks": {key: "satisfied" if available[key] else "pending" for key in item["checks"]},
            "native_operation_id": native.get("id"),
            "rule_check_id": behavior.get("report", {}).get("id"),
        }
        for item in runtime_obligations(plan)
    }


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Provide {name}")
    return value


def criterion_index(value):
    """Collect named leaf checks, including mixed-physics component lists."""
    if isinstance(value, dict) and "id" in value:
        return {value["id"]: value}
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    result = {}
    for child in children:
        for name, check in criterion_index(child).items():
            if name in result:
                raise ValueError("Use unique check IDs across a requirement's components")
            result[name] = check
    return result


def validate_gates(requirement):
    text(requirement["source"], "the original requirement or reference observation")
    if requirement["kind"] != "physical":
        return
    text(requirement["observation_stage"], "when the requested behavior can actually be judged")
    checks = criterion_index(requirement["criteria"])
    gates = requirement["gates"]
    if not isinstance(gates, list) or not gates:
        raise ValueError("Each physical requirement needs a measured outcome check")
    seen = set()
    for gate in gates:
        require_fields(gate, "check_id basis reason", "requirement gate")
        key = gate["check_id"]
        if key not in checks or key in seen:
            raise ValueError("Select distinct checks present in this requirement")
        seen.add(key)
        if gate["basis"] not in {"required_outcome", "user_precision"}:
            raise ValueError("Only required outcomes or explicit user precision can gate construction")
        text(gate["reason"], "why this check distinguishes the requested outcome from failure")
        # A telemetry-only joint sample is not evidence of opening or release.
        check = checks[key]
        if "joint" in check and not ({"target", "position_range", "max_speed"} & check.keys()):
            raise ValueError("Joint telemetry alone cannot establish a required outcome")
        if "pair" in check and not ({"minimum_force_n", "maximum_force_n"} & check.keys()):
            raise ValueError("Force telemetry alone cannot establish a required outcome")


def preserve_requirements(previous, current):
    """Retain semantics and explicit precision; provisional methods may change."""
    proposed = {r["id"]: r for r in current["requirements"]}
    for requirement in previous["requirements"]:
        name = requirement["id"]
        if name not in proposed or any(
            requirement[key] != proposed[name][key] for key in ("id", "description", "source")
        ):
            raise ValueError("Retained user requirements cannot be removed or rewritten during repair")
    # Classification is an authored verification choice, not original user meaning.
    # Stable check IDs keep explicit precision fixed.
    methods = {r["id"]: r for r in verification_items(current)}
    for requirement in verification_items(previous):
        if requirement["kind"] != "physical":
            continue
        name = requirement["id"]
        before = criterion_index(requirement["criteria"])
        replacement = methods.get(name, {})
        after = criterion_index(replacement.get("criteria", {}))
        gates = {g["check_id"]: g for g in replacement.get("gates", [])}
        for gate in requirement["gates"]:
            key = gate["check_id"]
            if gate["basis"] == "user_precision" and (
                replacement.get("checker") != requirement["checker"]
                or replacement.get("requirement_ids") != requirement["requirement_ids"]
                or gates.get(key) != gate
                or after.get(key) != before[key]
            ):
                raise ValueError("Explicit user precision is fixed; do not revise it as a provisional diagnostic")


def assess_measurements(requirement, result):
    """Do not change or hide the original checker result, including failed limits."""
    checks = {c["id"]: c for c in result["checks"]}
    selected = {g["check_id"] for g in requirement["gates"]}
    if selected - checks.keys():
        raise ValueError("A required outcome was not measured")
    missing, unmet, diagnostics = [], [], []
    for issue in result["issues"]:
        if issue.get("check_id") not in selected:
            diagnostics.append(copy.deepcopy(issue))
        elif issue.get("code", "").startswith(("insufficient_", "missing_")):
            missing.append(copy.deepcopy(issue))
        else:
            unmet.append(copy.deepcopy(issue))
    # A checker must not return a failed selected predicate without an issue.
    explained = {i.get("check_id") for i in missing + unmet}
    for key in selected:
        if checks[key].get("passed") is not True and key not in explained:
            unmet.append({"check_id": key, "code": "required_outcome_not_demonstrated"})
    status = "unmet" if unmet else "insufficient_evidence" if missing else "satisfied"
    return {
        "status": status,
        "next_action": {
            "unmet": "inspect_functional_defect",
            "insufficient_evidence": "observe_missing_outcome",
            "satisfied": "continue_without_repair",
        }[status],
        "unmet": unmet,
        "missing_evidence": missing,
        "diagnostics": diagnostics,
        "observation_stage": requirement["observation_stage"],
        "scope": "Host-recomputed selected outcomes; diagnostic excursions alone do not request repairs",
    }
