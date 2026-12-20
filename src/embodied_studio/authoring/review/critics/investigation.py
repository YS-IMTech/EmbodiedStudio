"""Read-only follow-up of inconclusive claims using the existing critic budget.

No task edits, new measurements, or author repair rounds are commissioned here.
A model disposition is evidence-linked advice, not a semantic proof checker.
"""

from __future__ import annotations

from embodied_studio.authoring.review.defect_gate import uncertainty_reason
from embodied_studio.authoring.review.quality_policy import confirmed_defect, finding_status


def investigation_schema(evidence):
    return {
        "type": ["object", "null"],
        "additionalProperties": False,
        "properties": {
            "outcome": {"type": "string", "enum": ["investigating", "ruled_out", "blocked"]},
            "checked": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "claim": {"type": "string", "minLength": 1},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string", "enum": list(evidence)},
                            "minItems": 1,
                        },
                    },
                    "required": ["claim", "evidence"],
                },
            },
            "conclusion": {"type": "string"},
            "blocker": {
                "type": "string",
                "enum": [
                    "none",
                    "missing_existing_evidence",
                    "requires_new_measurement",
                    "rule_clarification",
                    "insufficient_analysis",
                ],
            },
            "missing": {"type": "string"},
            "next_step": {"type": "string"},
        },
        "required": ["outcome", "checked", "conclusion", "blocker", "missing", "next_step"],
    }


def disposition_valid(finding, outcome):
    value = finding.get("investigation") or {}
    if value.get("outcome") != outcome or not value.get("conclusion", "").strip():
        return False
    checked = value.get("checked")
    if not checked or not all(
        row.get("claim", "").strip()
        and row.get("evidence")
        and set(row["evidence"]) <= set(finding.get("evidence", []))
        for row in checked
    ):
        return False
    if outcome == "ruled_out":
        return value.get("blocker") == "none" and not value.get("missing")
    return (
        value.get("blocker")
        in {"missing_existing_evidence", "requires_new_measurement", "rule_clarification", "insufficient_analysis"}
        and bool(value.get("missing", "").strip())
        and bool(value.get("next_step", "").strip())
    )


def unresolved(finding):
    # Delivery-only gaps and proven defects awaiting an ordinary recheck keep
    # their existing protocols. Investigate the underlying claim classification.
    original = {k: v for k, v in finding.items() if k != "recheck_status"}
    return original.get("status") != "satisfied" and finding_status(original) == "review_incomplete"


def tasks_for(findings, domain):
    return [
        {
            "id": f["id"],
            "reason": uncertainty_reason(f) or "inconclusive_review",
            "question": f.get("observation", "")[:1200],
            "prior_attempts": f.get("investigation_progress", {}).get("attempts", 0),
            "instruction": "Trace the disputed premise through existing source, configuration and retained receipts. "
            "Request exact originals/catalog pages as needed. Return the SAME finding ID with "
            "a supported defect_assessment, an evidence-backed ruled_out disposition, or a specific "
            "blocked disposition naming checked facts, missing premise and next step. Missing proof "
            "does not refute a claim. Do not edit tasks or run experiments.",
        }
        for f in findings
        if f.get("domain") == domain
        and unresolved(f)
        and f.get("investigation_progress", {}).get("status") != "blocked"
    ]


def accept_recheck(old, finding):
    """Do not silently downgrade a pending suspected defect to missing physics."""
    if not old or not unresolved(old):
        return finding
    if finding.get("status") == "satisfied":
        if disposition_valid(finding, "ruled_out"):
            return finding  # Keep exact raw recheck for receipt verification.
        return {**old, "investigation_rejection": "Claim withdrawal lacks cited counterevidence and an explicit reason"}
    if confirmed_defect(finding) or unresolved(finding):
        return finding
    return {
        **old,
        "investigation_rejection": "Pending claim cannot be replaced by a proof gap; explicitly resolve it first",
    }


def record_batch(findings, prior, domain, task_ids, supplied, receipt, digest):
    for identity, finding in findings.items():
        if finding.get("domain") != domain:
            continue
        previous = prior.get(identity, {}).get("investigation_progress", {})
        if previous.get("review_digest") != digest:
            previous = {}
        if not unresolved(finding) and not previous:
            continue
        progress = dict(previous)
        seen = set(progress.get("checked_sources", []))
        targeted = identity in task_ids
        progress.update(
            review_digest=digest,
            attempts=progress.get("attempts", 0) + int(targeted),
            checked_sources=sorted(seen | set(supplied)),
            receipt=receipt,
        )
        if targeted:
            progress["stalled_passes"] = 0 if set(supplied) - seen else progress.get("stalled_passes", 0) + 1
        if confirmed_defect(finding):
            progress.update(status="confirmed", reason="supported_counterexample")
        elif unresolved(finding):
            if progress.get("status") == "blocked" and set(supplied) - seen:
                progress.pop("reason", None)
                progress.pop("missing", None)
                progress.pop("next_step", None)
                progress["status"] = "investigating"
            progress.setdefault("status", "queued")
        finding["investigation_progress"] = progress


def pending_premise(finding):
    proof = finding.get("defect_assessment") or {}
    claims = [
        row["claim"]
        for key in ("premises", "trace")
        for row in proof.get(key, [])
        if row.get("status") != "established" and row.get("claim")
    ]
    if proof.get("rule_status") != "clear" and proof.get("rule_reason"):
        claims.insert(0, proof["rule_reason"])
    if not claims:
        claims = [finding.get("observation") or "No concrete claim was supplied"]
    return (uncertainty_reason(finding) or "inconclusive_review") + ": " + "; ".join(dict.fromkeys(claims))


def block(finding, reason, missing, next_step):
    progress = dict(finding.get("investigation_progress", {}))
    progress.update(status="blocked", reason=reason, missing=missing, next_step=next_step)
    finding["investigation_progress"] = progress


def plan_followup(findings, domain, *, has_pending_reads):
    """Require targeted follow-up, but never loop indefinitely on unchanged material."""
    active, focus = [], set()
    for f in findings:
        if f.get("domain") != domain or not unresolved(f):
            continue
        progress = f.get("investigation_progress", {})
        if progress.get("status") == "blocked":
            continue
        attempts = progress.get("attempts", 0)
        if attempts and disposition_valid(f, "blocked") and not has_pending_reads:
            value = f["investigation"]
            block(f, value["blocker"], value["missing"], value["next_step"])
            continue
        if attempts and progress.get("stalled_passes", 0) >= 2 and not has_pending_reads:
            block(
                f,
                "no_investigation_progress",
                (f.get("investigation_rejection", "") + " " + pending_premise(f)).strip(),
                "Inspect the listed sources and disputed premise manually, or "
                "provide a specific new source for targeted review",
            )
            continue
        progress["status"] = "investigating"
        f["investigation_progress"] = progress
        active.append(f)
        focus.update(f.get("evidence", []))
        focus.update(f.get("needed_evidence", []))
    return tasks_for(active, domain), focus


def stop_pending(findings, reason, domain=None):
    for f in findings:
        if (domain is None or f.get("domain") == domain) and unresolved(f):
            if f.get("investigation_progress", {}).get("status") == "blocked":
                continue
            block(
                f,
                reason,
                pending_premise(f),
                "Resume a targeted read-only review with the retained sources "
                "after resolving the stated limit or interruption",
            )
