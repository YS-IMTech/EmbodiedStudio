"""Conservative admission of critic claims to automatic repair.

This checks evidence structure, not the truth of arbitrary model reasoning.
Missing or disputed premises never become a repair through a model label alone.
"""

from __future__ import annotations


def assessment_schema(evidence):
    reference = {"type": "string", "enum": list(evidence)}
    statement = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "claim": {"type": "string", "minLength": 1},
            "status": {"type": "string", "enum": ["established", "unknown", "contradicted"]},
            "evidence": {"type": "array", "items": reference},
        },
        "required": ["claim", "status", "evidence"],
    }
    return {
        "type": ["object", "null"],
        "additionalProperties": False,
        "properties": {
            "rule_status": {"type": "string", "enum": ["clear", "ambiguous"]},
            "rule_reason": {"type": "string", "minLength": 1},
            "basis": {"type": "string", "enum": ["source_trace", "measured_failure"]},
            "path_status": {"type": "string", "enum": ["established", "unknown", "component_only"]},
            "premises": {"type": "array", "items": statement, "minItems": 1},
            "trace": {"type": "array", "items": statement, "minItems": 1},
        },
        "required": ["rule_status", "rule_reason", "basis", "path_status", "premises", "trace"],
    }


def defect_gap(finding):
    """Return a stable reason why a claimed defect is not repair-ready."""
    proof = finding.get("defect_assessment")
    if not isinstance(proof, dict):
        return "missing_defect_assessment"
    if proof.get("rule_status") != "clear":
        return "ambiguous_requirement"
    if not str(proof.get("rule_reason", "")).strip():
        return "missing_rule_reason"
    if proof.get("basis") not in {"source_trace", "measured_failure"}:
        return "missing_counterexample_basis"
    if proof.get("path_status") != "established":
        return "unproven_runtime_path"
    cited = set(finding.get("evidence", []))
    for key in ("premises", "trace"):
        rows = proof.get(key)
        if not isinstance(rows, list) or not rows:
            return "missing_" + key
        for row in rows:
            if not isinstance(row, dict) or row.get("status") != "established":
                return "unproven_" + key
            refs = row.get("evidence")
            if (
                not str(row.get("claim", "")).strip()
                or not isinstance(refs, list)
                or not refs
                or any(not isinstance(ref, str) or ref not in cited for ref in refs)
            ):
                return "unsupported_" + key
    return None


def uncertainty_reason(finding):
    if finding.get("status") == "satisfied":
        return None
    if finding.get("evidence_state") == "implementation_defect" or finding.get("defect_assessment"):
        return defect_gap(finding)
    return None


def prioritize_domains(domains, findings):
    """Recheck repair targets first, then implementation, then optional physics."""
    targets = {
        f.get("domain")
        for f in findings
        if f.get("evidence_state") == "implementation_defect" and defect_gap(f) is None
    }
    order = ("scoring", "control_and_budget", "observations", "input_fidelity", "portability", "physical_capabilities")
    return sorted(domains, key=lambda d: (d not in targets, order.index(d)))
