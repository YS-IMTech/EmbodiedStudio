"""The task critic's response contract: output schema, response validation and finding triage."""

from __future__ import annotations

import re

from embodied_studio.authoring.checks.basic_delivery import BASIC_CLAIMS
from embodied_studio.authoring.review.critics.investigation import investigation_schema
from embodied_studio.authoring.review.defect_gate import assessment_schema
from embodied_studio.authoring.review.quality_policy import DOMAINS, confirmed_defect, finding_status, review_summary


def review_schema(requirements, evidence, domains=DOMAINS):
    # Native Structured Outputs requires every property in required.
    status = {"type": "string", "enum": ["satisfied", "unmet", "insufficient_evidence"]}
    finding = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "minLength": 1},
            "domain": {"type": "string", "enum": list(domains)},
            "status": status,
            "requirement_source": {"type": "string", "enum": list(requirements)},
            "requirement_quote": {"type": "string", "minLength": 1},
            "observation": {"type": "string", "minLength": 1},
            "evidence": {"type": "array", "items": {"type": "string", "enum": list(evidence)}, "minItems": 1},
            "repair_hint": {"type": "string"},
            "repair_scope": {"type": "string", "enum": ["runtime", "scene", "evidence", "human_decision"]},
            "evidence_state": {
                "type": "string",
                "enum": ["implementation_defect", "genuinely_absent", "existing_not_supplied", "resolved"],
            },
            "needed_evidence": {"type": "array", "items": {"type": "string"}},
            "validation_check": {"type": ["string", "null"]},
            "explicit_verification_quote": {"type": ["string", "null"]},
            "defect_assessment": assessment_schema(evidence),
            "investigation": investigation_schema(evidence),
            "basic_contract": {"type": ["string", "null"], "enum": [None, *BASIC_CLAIMS]},
        },
        "required": [
            "id",
            "domain",
            "status",
            "requirement_source",
            "requirement_quote",
            "observation",
            "evidence",
            "repair_hint",
            "repair_scope",
            "evidence_state",
            "needed_evidence",
            "basic_contract",
            "validation_check",
            "explicit_verification_quote",
            "defect_assessment",
            "investigation",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "domains": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "domain": {"type": "string", "enum": list(domains)},
                        "status": status,
                        "summary": {"type": "string", "minLength": 1},
                    },
                    "required": ["domain", "status", "summary"],
                    "additionalProperties": False,
                },
            },
            "findings": {"type": "array", "items": finding},
            "optional_notes": {"type": "array", "items": {"type": "string"}},
            "evidence_requests": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "minLength": 1, "maxLength": 2048},
                        "selector": {"type": "string", "pattern": "^(#.+)?$", "maxLength": 2048},
                    },
                    "required": ["source", "selector"],
                    "additionalProperties": False,
                },
                "maxItems": 16,
            },
        },
        "required": ["domains", "findings", "optional_notes", "evidence_requests"],
        "additionalProperties": False,
    }


def _validate_envelope(value, requirements, evidence, domains):
    from jsonschema import validate

    validate(value, review_schema(requirements, evidence, domains))
    actual_domains = [item["domain"] for item in value["domains"]]
    if len(actual_domains) != len(domains) or set(actual_domains) != set(domains):
        raise ValueError("Task critic must cover each domain exactly once")
    ids = [finding["id"] for finding in value["findings"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Task critic finding identities must be unique")


def _finding_issue(finding, requirements):
    mandate = finding.get("explicit_verification_quote")
    if mandate is not None and (
        not mandate.strip()
        or finding["requirement_source"] in {"platform_contract", "review_policy"}
        or mandate not in requirements[finding["requirement_source"]]
    ):
        return "Explicit verification must quote an exact input mandate"

    if finding["requirement_quote"] not in requirements[finding["requirement_source"]]:
        return "invalid_requirement_quotation"
    allowed = {
        "satisfied": {"resolved"},
        "unmet": {"implementation_defect"},
        "insufficient_evidence": {"existing_not_supplied", "genuinely_absent"},
    }
    if finding["evidence_state"] not in allowed[finding["status"]]:
        return "contradictory_evidence_classification"
    return None


def _validate_outcomes(value, coverage, *, previous):
    for domain in value["domains"]:
        if domain["status"] == "satisfied" and any(
            domain["domain"] in item["domains"] for item in (coverage or {}).get("material_omissions", [])
        ):
            raise ValueError("Task critic cannot pass a domain with unread essential material")
        remaining = [f for f in value["findings"] if f["domain"] == domain["domain"] and f["status"] != "satisfied"]
        retained_prior = domain["status"] != "satisfied" and any(
            f.get("domain") == domain["domain"] and f.get("status") != "satisfied" for f in previous
        )
        if (domain["status"] == "satisfied") == bool(remaining) and not (retained_prior and not remaining):
            raise ValueError("Task critic domain outcome contradicts its actionable findings")


def _evaluated(value):
    return {
        **value,
        "status": review_summary(value["findings"], value["domains"])["status"],
        "scope": "task_quality_advice_for_exact_qualified_version",
        "human_designation": "not_decided_by_critic",
    }


def evaluate_batch(value, requirements, evidence, coverage=None, *, domains=DOMAINS, previous=()):
    """Isolate known finding errors after strict envelope/outcome validation.

    Only a unique contiguous span with identical non-whitespace tokens can
    restore a wrapped quotation. Neither approximate matches nor ambiguous
    spans are accepted. The caller retains the original inference unchanged.
    """
    _validate_envelope(value, requirements, evidence, domains)
    accepted, issues, normalizations = [], [], []
    missing = []
    for domain in value["domains"]:
        if domain["status"] != "satisfied" and not any(
            f["domain"] == domain["domain"] and f["status"] != "satisfied" for f in [*value["findings"], *previous]
        ):
            # An incomplete conclusion is a critic protocol gap, not a task
            # defect or a reason to discard the already completed domains.
            source = "platform_contract" if "platform_contract" in requirements else next(iter(requirements))
            placeholder = {
                "id": "domain-outcome:" + domain["domain"],
                "domain": domain["domain"],
                "status": "insufficient_evidence",
                "requirement_source": source,
                "requirement_quote": requirements[source],
                "observation": domain["summary"],
                "evidence": list(evidence)[:1],
                "repair_scope": "evidence",
                "evidence_state": "existing_not_supplied",
                "needed_evidence": [],
                "repair_hint": "Clarify the incomplete critic conclusion.",
            }
            missing.append(placeholder)
            issues.append(
                {
                    "finding_id": placeholder["id"],
                    "domain": domain["domain"],
                    "reason": "nonpassing_domain_without_actionable_finding",
                    "host_generated_protocol_placeholder": True,
                    "rejected_finding": placeholder,
                }
            )
    _validate_outcomes({**value, "findings": [*value["findings"], *missing]}, coverage, previous=previous)
    for index, original in enumerate(value["findings"]):
        finding = dict(original)
        source = requirements[finding["requirement_source"]]
        quote = finding["requirement_quote"]
        if quote not in source:
            tokens = re.findall(r"\S+", quote)
            pattern = r"\s+".join(re.escape(token) for token in tokens)
            matches = list(re.finditer(r"(?<!\w)" + pattern + r"(?!\w)", source)) if tokens else []
            if len(matches) == 1:
                match = matches[0]
                finding["requirement_quote"] = match.group()
                normalizations.append(
                    {
                        "finding_id": finding["id"],
                        "requirement_source": finding["requirement_source"],
                        "method": "unique_contiguous_span_whitespace_only",
                        "original_quote": quote,
                        "exact_quote": match.group(),
                        "source_span": [match.start(), match.end()],
                    }
                )
        reason = _finding_issue(finding, requirements)
        if reason:
            issues.append(
                {
                    "finding_id": original["id"],
                    "domain": original["domain"],
                    "reason": reason,
                    "finding_index": index,
                    "rejected_finding": original,
                }
            )
        else:
            accepted.append(finding)
    rejected_domains = {item["domain"] for item in issues}
    outcomes = []
    for domain in value["domains"]:
        if domain["domain"] in rejected_domains:
            status = (
                "unmet"
                if any(f["domain"] == domain["domain"] and f["status"] == "unmet" for f in accepted)
                else "insufficient_evidence"
            )
            domain = {
                **domain,
                "status": status,
                "summary": "Host quarantined invalid critic findings; review protocol correction is pending.",
            }
        outcomes.append(domain)
    return _evaluated(
        {
            **value,
            "findings": accepted,
            "domains": outcomes,
            "protocol_issues": issues,
            "quotation_normalizations": normalizations,
        }
    )


def triage_findings(findings, *, available_files=(), delivered_files=(), delivered_units=(), review_policy=None):
    """Transport never becomes a task-author repair or an author no-progress vote."""
    available_files, delivered_files = set(available_files), set(delivered_files)
    delivered_units = set(delivered_units)
    result = []
    for finding in findings:
        item = dict(finding)
        if item["status"] == "satisfied":
            item["triage"] = "resolved"
        elif item.get("recheck_status") == "not_rechecked":
            item.update(triage="platform_evidence_delivery", next_action="recheck_prior_finding_on_originals")
        elif confirmed_defect(item):
            item.update(
                triage="implementation_defect", next_action="retained_author_isolated_candidate_and_affected_check"
            )
        else:
            requested = set(item.get("needed_evidence", ()))
            withheld = any(
                name.split("#", 1)[0] in available_files
                and name not in delivered_units
                and name.split("#", 1)[0] not in delivered_files
                for name in requested
            )
            # A relocated, uncaptured or misspelled reference is still a host
            # delivery investigation. Absence from this catalog cannot prove
            # that the author never produced the underlying measurement.
            existing_recheck = item["evidence_state"] == "existing_not_supplied"
            # Delivery in an earlier independent call does not establish that
            # this finding was rechecked. Never turn that review-context gap
            # into an author request to recreate an already existing original.
            if withheld or existing_recheck:
                item.update(
                    triage="platform_evidence_delivery",
                    next_action="supply_existing_originals_and_recheck_affected_finding",
                )
            else:
                classification = finding_status(item, review_policy)
                item.update(
                    triage=classification,
                    next_action=(
                        "selected_verification_only"
                        if classification == "validation_pending"
                        else "disclose_unverified_no_experiment"
                        if classification == "not_verified"
                        else "complete_review_without_assuming_defect"
                    ),
                )
        result.append(item)
    return result
