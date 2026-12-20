"""One backend delivery disposition for the GUI and the CLI.

Quality judgments are preserved separately from runtime qualification. Delivery
never implies that an optional physical capability was demonstrated.
"""

from .quality_budget import BASIC_VALIDATION
from .quality_policy import confirmed_defect, finding_status, validation_requested


def delivery_decision(review, report):
    from embodied_studio.authoring.checks.basic_delivery import require_basic_contract

    findings = [f for f in report.get("findings", []) if f.get("status") != "satisfied"]

    def decision(status, action, **extra):
        return {
            "delivery_status": status,
            "next_action": action,
            "review_status": report["status"],
            **extra,
        }

    if any(confirmed_defect(f) for f in findings):
        return decision("blocked", "repair_confirmed_defects", construction_status="needs_repair")
    try:
        require_basic_contract(review)
    except (ValueError, KeyError, TypeError):
        return decision("blocked", "complete_basic_checks")
    policy = report.get("options", {})
    if any(
        finding_status(f, policy) == "validation_pending"
        or (validation_requested(f, policy) and finding_status(f, policy) in {"evidence_pending", "review_incomplete"})
        for f in findings
    ):
        return decision("blocked", "complete_required_verification")
    delivery = report.get("delivery") or {}
    terminal_gap = report.get("stop_reason") in {"platform_review_unresolved", "evidence_delivery_limit", "time_limit"}
    if (delivery.get("status") == "pending" or delivery.get("pending_domains")) and not terminal_gap:
        return decision("pending", "supply_existing_evidence")
    if delivery.get("review_interrupted") or report.get("stop_reason") in {
        "user_stopped",
        "interrupted_cycle",
        "quality_review_error",
    }:
        return decision("pending", "resume_review")
    if any(f.get("recheck_status") == "not_rechecked" for f in findings):
        return decision("pending", "recheck_changed_claims")
    if policy.get("physical_validation", BASIC_VALIDATION) != BASIC_VALIDATION and findings:
        return decision("pending", "complete_selected_review")
    warnings = [
        {
            "finding_id": f["id"],
            "kind": (
                "platform_evidence_unavailable"
                if finding_status(f, policy) == "evidence_pending"
                else "optional_verification_not_performed"
                if finding_status(f, policy) == "not_verified"
                else "unconfirmed_issue"
            ),
            "message": f.get("observation", f["id"]),
        }
        for f in findings
    ]
    if terminal_gap and not warnings:
        warnings.append(
            {
                "finding_id": "platform-review",
                "kind": "platform_review_incomplete",
                "message": "Review stopped with an unresolved delivery or interpretation gap.",
            }
        )
    return decision("deliverable", "deliver", construction_status="completed", warnings=warnings)
