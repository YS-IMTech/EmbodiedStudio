"""Lightweight review policy shared by the critic, workflow and public clients.

Missing proof never establishes a defect. Reports keep implementation judgments,
validation coverage and platform delivery separate; stored receipts are never
rewritten in place.
"""

from __future__ import annotations

from .defect_gate import defect_gap, uncertainty_reason
from .quality_budget import BASIC_VALIDATION

DOMAINS = ("input_fidelity", "scoring", "observations", "physical_capabilities", "control_and_budget", "portability")
COMPLETED_STATUSES = frozenset(
    {
        "passed",
        "scoped_passed",
        "needs_repair",
        "not_verified",
        "validation_pending",
        "evidence_pending",
        "review_incomplete",
    }
)


def confirmed_defect(finding):
    return (
        finding.get("status") == "unmet"
        and finding["evidence_state"] == "implementation_defect"
        and finding.get("recheck_status") != "not_rechecked"
        and defect_gap(finding) is None
    )


def optional_physics_proof(finding):
    """A missing representative proof, never a known defect or basic check."""
    return (
        finding.get("domain") == "physical_capabilities"
        and finding.get("status") == "insufficient_evidence"
        and finding.get("evidence_state") == "genuinely_absent"
        and finding.get("basic_contract") is None
    )


def validation_requested(finding, policy=None):
    policy = policy or {}
    if finding.get("explicit_verification_quote"):
        return True
    if finding.get("domain") != "physical_capabilities":
        return False
    mode = policy.get("physical_validation", BASIC_VALIDATION)
    return mode == "core" or (mode == "custom" and finding.get("validation_check") in policy.get("physical_checks", []))


def finding_status(finding, policy=None):
    if finding.get("status") == "satisfied":
        return "passed"
    if finding.get("recheck_status") == "not_rechecked":
        return "review_incomplete"
    if confirmed_defect(finding):
        return "needs_repair"
    if uncertainty_reason(finding) or finding.get("investigation_progress", {}).get("status") in {
        "queued",
        "investigating",
        "blocked",
    }:
        return "review_incomplete"
    if (
        finding.get("evidence_state") == "existing_not_supplied"
        or finding.get("triage") == "platform_evidence_delivery"
    ):
        return "evidence_pending"
    if finding.get("evidence_state") == "genuinely_absent":
        if validation_requested(finding, policy):
            return "validation_pending"
        if finding.get("domain") == "physical_capabilities" and not finding.get("basic_contract"):
            return "not_verified"
    return "review_incomplete"


def review_summary(findings, domains=(), *, policy=None, delivery=None, complete=True):
    policy = policy or {}
    states = [finding_status(f, policy) for f in findings if f.get("status") != "satisfied"]
    pending = bool(
        (delivery or {}).get("status") == "pending"
        or (delivery or {}).get("pending_domains")
        or (delivery or {}).get("review_interrupted")
    )
    if not complete or any(d.get("status") == "not_rechecked" for d in domains):
        states.append("review_incomplete")
    if pending or any(d.get("pending_unit_count", 0) for d in domains):
        states.append("evidence_pending")
    # A domain cannot become PASS merely because the model omitted a finding.
    for domain in domains:
        if domain.get("status") != "satisfied" and not any(
            f.get("domain") == domain.get("domain") and f.get("status") != "satisfied" for f in findings
        ):
            states.append("review_incomplete")
    status = next(
        (
            s
            for s in ("needs_repair", "review_incomplete", "evidence_pending", "validation_pending", "not_verified")
            if s in states
        ),
        "passed",
    )
    physics = [
        finding_status(f, policy)
        for f in findings
        if f.get("domain") == "physical_capabilities" and f.get("status") != "satisfied"
    ]
    physical_reviewed = any(
        d.get("domain") == "physical_capabilities" and d.get("status") == "satisfied" for d in domains
    )
    selected = policy.get("physical_validation", BASIC_VALIDATION) != BASIC_VALIDATION
    physical = (
        "defect_found"
        if "needs_repair" in physics
        else "validation_pending"
        if "validation_pending" in physics
        else "not_verified"
        if physics or not selected or not physical_reviewed
        else "verified_selected_scope"
    )
    return {
        "status": status,
        "implementation": (
            "defects_found"
            if "needs_repair" in states
            else "inconclusive"
            if any(s in states for s in ("review_incomplete", "evidence_pending"))
            else "no_confirmed_defects"
        ),
        "physical_validation": physical,
        "evidence_delivery": "pending" if "evidence_pending" in states else "complete",
        "finding_statuses": {f["id"]: finding_status(f, policy) for f in findings},
        "finding_uncertainties": {f["id"]: uncertainty_reason(f) for f in findings if uncertainty_reason(f)},
        "physical_mode": policy.get("physical_validation", BASIC_VALIDATION),
        "physical_checks": list(policy.get("physical_checks", [])),
    }


def policy_instructions(policy):
    mode = policy.get("physical_validation", BASIC_VALIDATION)
    checks = policy.get("physical_checks", [])
    return (
        "\nLightweight review policy (host-owned). "
        f"Physical validation mode: {mode}; selected checks: {checks!r}. "
        "Always check explicit input fidelity, actual basic runtime evidence, scoring semantics, "
        "observation delivery, budgets/cadence and package integrity. Do not demand exhaustive edge cases. "
        "Keep reviewing existing physical evidence and report demonstrated defects in every mode. "
        "In basic mode do not require new physical experiments. Missing manipulation proof is "
        "insufficient_evidence/genuinely_absent, never unmet. In core mode only representative core "
        "input mechanisms need proof. In custom mode only the selected checks need new proof; set "
        "validation_check to the exact selected item for such a finding, otherwise null. "
        "An input explicitly requiring a verification report/test remains required in every mode: "
        "set explicit_verification_quote to its exact supplied mandate, otherwise null. A description "
        "of desired physical behavior alone is NOT a mandate to deliver a test/report. "
        "Do not infer a physical defect from a picture, a missing experiment or a speculative contact. "
        "implementation_defect requires an actual measurement or a concrete source counterexample "
        "with its reachable preconditions, cited code and violated rule. Uncertain hypotheses belong "
        "in optional_notes. Missing existing source/configuration belongs to platform delivery. "
        "Component fixtures can verify only their tested scope, not robot reach or a complete solution."
        " For each claimed defect provide defect_assessment: the exact rule interpretation, evidence-backed "
        "premises, and the complete reachable runtime path from actual upstream inputs to the violation. "
        "Mark every unproved premise unknown; a fabricated unit-test input or a callable private helper "
        "does not prove native reachability. A measured failure must cite an executed, version-bound receipt; "
        "source tests are not execution. A source trace can suffice without physics only when all necessary "
        "preconditions follow from the actual configuration and call path. State reasonable alternative "
        "rule interpretations in rule_reason and use rule_status ambiguous when unresolved. Never invent "
        "whole-action rollback or a required implementation technique from a general scoring principle. "
        "Split confirmed defects and speculative extensions into separate findings. No new physical test "
        "is required merely to resolve a speculative claim in basic mode. Uncertainty must not be labelled "
        "satisfied; retain it as review_incomplete or a nonblocking optional improvement."
        " Host investigation_tasks are mandatory read-only follow-ups, not new task requirements. "
        "For each listed ID inspect existing upstream code/configuration and retained evidence first. "
        "Use evidence_requests for exact listed sources or catalog pages. Explain what you checked in "
        "investigation.checked with source citations. A ruled_out conclusion must disprove the original "
        "counterexample or show that the quoted rule does not require it; absence of proof is not disproof. "
        "A blocked conclusion must name the unresolved premise, concrete blocker and next step. "
        "Do not invent experiments or task changes. A requirement dispute needs the competing readings "
        "and a precise clarification question. A confirmed bug must still pass defect_assessment. "
        "Split a separate physical evidence gap from a suspected defect; do not silently replace one with the other."
    )


def policy_scope(policy=None):
    """Only semantic verification choices affect reuse, not execution limits."""
    policy = policy or {}
    return {
        "physical_validation": policy.get("physical_validation", BASIC_VALIDATION),
        "physical_checks": list(policy.get("physical_checks", [])),
    }


def require_unchanged_validation_task(before, after, before_manifest, after_manifest):
    """Evidence collection cannot silently substitute a repaired task payload."""

    def payload(review):
        return {
            name: digest
            for name, digest in review["files"].items()
            if name.startswith("task/") and name != "task/task.json"
        }

    def semantic_manifest(manifest):
        return {key: value for key, value in manifest.items() if key not in {"digest", "files", "version"}}

    if payload(before) != payload(after) or semantic_manifest(before_manifest) != semantic_manifest(after_manifest):
        raise ValueError("Validation changed the task payload; retain the prior qualified version")
