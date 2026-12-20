"""Claim-level reconciliation of same-version appearance/quality judgments.

A broad PASS never rebuts a concrete bug. Only an exact shared requirement
creates a conflict, and neither opinion is converted into factual truth.
"""

import json
import re

from embodied_studio.authoring.review.quality_policy import confirmed_defect


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold().rstrip(".")


def appearance_claims(files, read):
    request_name = "evidence/appearance-critic/request.json"
    receipt_name = "evidence/appearance-critic/receipt.json"
    if request_name not in files or receipt_name not in files:
        return []
    request, receipt = json.loads(read(request_name)), json.loads(read(receipt_name))
    if request.get("candidate_id") != receipt.get("candidate_id"):
        return []
    requirements = {r["id"]: r for r in request.get("requirements", [])}
    rows = []
    for finding in receipt.get("requirements", []):
        rule = requirements.get(finding["id"], {})
        rows.append(
            {
                "requirement": rule,
                "finding": finding,
                "images": request.get("images", {}),
                "candidate_id": request["candidate_id"],
            }
        )
    return rows


def reconcile(finding, claims, *, already_checked=False):
    if already_checked or not confirmed_defect(finding):
        return finding, None
    quote = normalize(finding.get("requirement_quote", ""))
    for claim in claims:
        rule = claim["requirement"]
        texts = [normalize(v) for k, v in rule.items() if k != "id" and isinstance(v, str)]
        if not quote or quote not in texts or claim["finding"].get("status") != "satisfied":
            continue
        # Retain the proposed defect intact in the audit. Trigger the existing
        # active investigation protocol before assigning an author repair.
        audit = {
            "quality_finding": finding,
            "appearance_claim": claim,
            "reason": "opposite_judgments_for_exact_requirement",
            "status": "targeted_review_required",
        }
        assessment = dict(finding.get("defect_assessment") or {})
        assessment.update(
            rule_status="ambiguous",
            rule_reason=(
                "The same candidate has an opposite appearance judgment on this exact requirement. "
                "Compare the cited original images/code and explain the difference before repair."
            ),
        )
        return {
            **finding,
            "status": "insufficient_evidence",
            "defect_assessment": assessment,
            "critic_disagreement": audit,
            "observation": finding["observation"] + " Compare the retained opposite appearance claim.",
            "investigation_progress": {"status": "queued"},
        }, audit
    return finding, None
