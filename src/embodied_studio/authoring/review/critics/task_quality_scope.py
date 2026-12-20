"""Reuse completed quality judgments only across unchanged immutable dependencies.

This is a conservative invalidation policy, not Python side-effect analysis.
Unknown files and executable/configuration changes affect every domain. A
receipt's identity is retained even when its bookkeeping fields are excluded
from semantic comparison; no old inference is relabelled as a new inference.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from embodied_studio.authoring.checks.task_qualification import require_qualified_review
from embodied_studio.authoring.review.critics.task_quality_critic import PLATFORM_REQUIREMENTS
from embodied_studio.authoring.review.critics.task_quality_cursor import load_receipt
from embodied_studio.authoring.review.evidence.evidence_reader import IMAGE_SUFFIXES, encode, json_pointer
from embodied_studio.authoring.review.evidence.sources import NATIVE_RECEIPT
from embodied_studio.authoring.review.quality_policy import (
    COMPLETED_STATUSES,
    DOMAINS,
    optional_physics_proof,
    policy_scope,
    review_summary,
)
from embodied_studio.tasks.core import content_hash, file_hash, safe_path
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review

ALL = frozenset(DOMAINS)
SCORING = frozenset(("scoring", "control_and_budget"))
OBSERVATIONS = frozenset(("observations",))
# These identify a run or its storage, not the outcome of any check. Source,
# artifact and log hashes and the platform version are deliberately NOT excluded.
RUN_IDENTITY = {
    "id",
    "review_id",
    "review_digest",
    "task_digest",
    "candidate_id",
    "directory",
    "package_directory",
    "elapsed_seconds",
}
CAMERA_RESULTS = {
    "initial_cameras",
    "held_cameras",
    "restored_cameras",
    "camera_qualification",
    "recordings",
}
SCORING_RESULTS = {"initial_scoring", "held_scoring", "restored_scoring", "scoring_reset_passed"}


def bound_bookkeeping(review, key, value):
    """Remove only redundant identities already bound to validated originals.

    Mismatched or unknown fields stay in the comparison. This never removes
    measured outcomes, a source hash or an implementation dependency.
    """
    value = copy.deepcopy(value)
    native = review.get("runtime_verification", {})
    behavior = review.get("behavior_verification", {})
    if key == "basic_contract" and isinstance(value, dict):
        if value.get("task_digest") == review["task"]["digest"]:
            value.pop("task_digest")
        for check in value.get("checks", []):
            result = check.get("result")
            if not isinstance(result, dict):
                continue
            if check.get("id") == "native_runtime" and result == {
                "native_id": native.get("report", {}).get("id"),
                "receipt_sha256": native.get("receipt_sha256"),
            }:
                check["result"] = {"bound_original": NATIVE_RECEIPT}
            elif check.get("id") == "scoring_interface" and result == {
                "receipt_sha256": behavior.get("receipt_sha256")
            }:
                check["result"] = {"bound_original": "evidence/rule-checks/report.json"}
    elif key == "runtime_obligations" and isinstance(value, dict):
        for row in value.values():
            if not isinstance(row, dict):
                continue
            for field, expected in (
                ("native_operation_id", native.get("report", {}).get("id")),
                ("rule_check_id", behavior.get("report", {}).get("id")),
            ):
                if expected is not None and row.get(field) == expected:
                    row.pop(field)
    return value


def dependencies(directory, review):
    """Return exact content hashes and the explicit domains they can invalidate."""
    result = {}

    def add(name, value, domains=ALL):
        result[name] = (content_hash(value), domains)

    for key, value in review.items():
        if key not in {"id", "digest", "created_at", "files", "task", "runtime_verification"}:
            add(
                "review.json#/" + key,
                bound_bookkeeping(review, key, value),
                SCORING if key == "behavior_verification" else ALL,
            )
    for key, value in review["task"].items():
        if key != "digest":
            add("review.json#/task/" + key, value, frozenset(("portability",)) if key == "version" else ALL)
    native = json.loads(safe_path(directory, NATIVE_RECEIPT).read_text()) if NATIVE_RECEIPT in review["files"] else None
    verification = review.get("runtime_verification", {})
    if (
        verification.get("report") != native
        or verification.get("receipt_sha256") != review["files"].get(NATIVE_RECEIPT)
        or set(verification) - {"report", "receipt_sha256"}
    ):
        # Unknown or mismatched host metadata cannot inherit a scoped PASS.
        add("review.json#/runtime_verification", verification)
    for name, digest in review["files"].items():
        if name == "task/task.json":
            manifest = json.loads(safe_path(directory, name).read_text())
            # inspect_review has validated digest/files against actual originals.
            # Compare each original below instead of invalidating all domains
            # merely because the package's derived digest has changed.
            for key, value in manifest.items():
                if key not in {"digest", "files"}:
                    add(name + "#/" + key, value, frozenset(("portability",)) if key == "version" else ALL)
        elif name == NATIVE_RECEIPT:
            receipt = json.loads(safe_path(directory, name).read_text())
            for key, value in receipt.items():
                if key in RUN_IDENTITY:
                    continue
                if key == "result" and isinstance(value, dict):
                    for field, item in value.items():
                        domains = (
                            OBSERVATIONS if field in CAMERA_RESULTS else SCORING if field in SCORING_RESULTS else ALL
                        )
                        add(name + "#/result/" + field, item, domains)
                else:
                    add(name + "#/" + key, value)
        else:
            path = Path(name)
            domains = (
                SCORING
                if name.startswith("evidence/rule-checks/")
                else OBSERVATIONS
                if name.startswith("evidence/task-runtime/output/")
                and (
                    path.name == "camera-motion.json"
                    # Frames are named {label}-camera-{index}.png by the task-runtime worker.
                    or "-camera-" in path.name
                    and path.suffix.lower() in IMAGE_SUFFIXES
                )
                else ALL
            )
            result[name] = (digest, domains)
    return result


def _scopes(receipt, domain, origin, origin_directory):
    """Read only hash-bound requests of completed calls, not author declarations."""
    scopes = []
    for batch in receipt["batches"]:
        if batch["domain"] != domain:
            continue
        if batch["status"] not in COMPLETED_STATUSES:
            raise ValueError("Quality reuse requires completed critic calls")
        result = load_receipt(batch["receipt"], batch["receipt_sha256"])
        request = load_receipt(Path(batch["receipt"]).with_name("request.json"), result["request_sha256"], "request")
        if (
            result["status"] != batch["status"]
            or result["review_id"] != receipt["review_id"]
            or result["task_digest"] != receipt["task_digest"]
            or request["domains"] != [domain]
            or request["review_digest"] != origin["digest"]
            or request["task_digest"] != origin["task"]["digest"]
        ):
            raise ValueError("Prior critic request has another scope or version")
        for entry in request["evidence_index"].values():
            if entry["sha256"] != origin["files"].get(entry["file"]):
                if entry["file"].startswith("additional/video/"):
                    from embodied_studio.authoring.review.critics.review_video import verify_retained_video

                    scopes.append(
                        verify_retained_video(
                            entry,
                            output=Path(batch["receipt"]).parent.parent,
                            domain=domain,
                            origin=origin,
                            origin_directory=origin_directory,
                        )
                    )
                    scopes.append(entry)
                    continue
                # Bounded late retrieval stores installed robot configurations and
                # indexed originals beside this critic's batches, not in the frozen
                # review. Revalidate those bytes, and an indexed original's binding.
                output = Path(batch["receipt"]).parent.parent
                robot, indexed = "additional/qualified-robot-config/", "additional/indexed-originals/"
                binding = entry.get("binding") or {}
                if (
                    entry["file"].startswith(robot)
                    and entry.get("role") == "qualified_robot_configuration"
                    and entry.get("qualification_binding") == "support_only_not_qualification_or_execution_proof"
                    and not binding
                ):
                    original = safe_path(output / "robot-runtime-originals/robot-assets", entry["file"][len(robot) :])
                elif (
                    entry["file"].startswith(indexed)
                    and entry.get("role") == "indexed_supporting_original"
                    and entry.get("qualification_binding") == "hash_bound_original"
                    and binding.get("file") in origin["files"]
                ):
                    bound = safe_path(origin_directory, binding["file"])
                    if (
                        file_hash(bound) != origin["files"][binding["file"]]
                        or json_pointer(json.loads(bound.read_text()), binding["json_pointer"]) != entry["sha256"]
                    ):
                        raise ValueError("Supplemental source no longer matches its immutable binding")
                    original = safe_path(output / "indexed-originals", entry["file"][len(indexed) :])
                    # Invalidation follows the index entry as well as the supplied
                    # original; a changed index entry forbids reuse.
                    scopes.append(
                        {
                            "file": binding["file"],
                            "json_pointer": binding["json_pointer"],
                            "sha256": origin["files"][binding["file"]],
                        }
                    )
                else:
                    raise ValueError("Cannot verify prior supplied evidence against this immutable origin")
                if file_hash(original) != entry["sha256"]:
                    raise ValueError("Retained supplemental source changed")
            scopes.append(entry)
    if not scopes:
        raise ValueError("Quality reuse lacks completed original-evidence requests")
    return scopes


def _overlaps(source, entry):
    name, separator, pointer = source.partition("#")
    if name != entry["file"]:
        return False
    other = entry.get("json_pointer")
    return (
        not separator
        or other is None
        or pointer == other
        or pointer.startswith(other + "/")
        or other.startswith(pointer + "/")
    )


def _reviewed_physics_notes(findings, domain):
    """An unchanged missing-proof judgment can be reused without becoming PASS."""
    if domain != "physical_capabilities":
        return None
    notes = [f for f in findings if f["domain"] == domain and f["status"] != "satisfied"]
    if not notes or any(
        not optional_physics_proof(f)
        or f.get("needed_evidence")
        or f.get("recheck_status") != "completed_on_supplied_evidence"
        for f in notes
    ):
        return None
    keys = (
        "id",
        "domain",
        "status",
        "requirement_source",
        "requirement_quote",
        "observation",
        "evidence",
        "evidence_state",
        "basic_contract",
        "needed_evidence",
        "defect_assessment",
        "validation_check",
        "explicit_verification_quote",
    )
    return sorted(encode({key: f.get(key) for key in keys}) for f in notes)


def plan_review(directory, request_text, prior_domains, findings, *, review_policy=None):
    directory = Path(directory)
    current = inspect_review(directory)
    require_qualified_review(current)
    now = dependencies(directory, current)
    request_hash = content_hash(
        {
            "original_request": request_text,
            "platform_contract": PLATFORM_REQUIREMENTS,
            "dependency_policy_version": 1,
            "review_policy": policy_scope(review_policy),
        }
    )
    unresolved = {f["domain"] for f in findings if f["status"] != "satisfied"}
    reused, reasons, origins, receipts, affected_sources = {}, {}, {}, {}, {}
    for domain in DOMAINS:
        prior = prior_domains.get(domain, {})
        reason = "no_completed_domain_review"
        notes = _reviewed_physics_notes(findings, domain)
        reusable_notes = prior.get("status") == "insufficient_evidence" and notes is not None
        if (prior.get("status") == "satisfied" and domain not in unresolved) or reusable_notes:
            reason = "request_changed"
            if prior.get("request_sha256") == request_hash:
                try:
                    origin_id = prior["source_review_id"]
                    if origin_id not in origins:
                        origin_path = safe_path(directory.parent, origin_id)
                        origin = inspect_review(origin_path)
                        require_qualified_review(origin)
                        origins[origin_id] = (origin, dependencies(origin_path, origin))
                    origin, before = origins[origin_id]
                    if (
                        origin["digest"] != prior["source_review_digest"]
                        or origin["task"]["digest"] != prior["source_task_digest"]
                    ):
                        raise ValueError("Prior quality origin changed")
                    key = (prior["receipt"], prior["receipt_sha256"])
                    if key not in receipts:
                        receipts[key] = load_receipt(*key)
                    receipt = receipts[key]
                    outcome = next(d for d in receipt["domains"] if d["domain"] == domain)
                    outcome_ok = (
                        outcome["status"] == "insufficient_evidence"
                        and _reviewed_physics_notes(receipt["findings"], domain) == notes
                        if reusable_notes
                        else outcome["status"] == "satisfied"
                        and not any(f["domain"] == domain and f["status"] != "satisfied" for f in receipt["findings"])
                    )
                    if (
                        receipt["review_id"] != origin_id
                        or receipt["review_digest"] != origin["digest"]
                        or receipt["task_digest"] != origin["task"]["digest"]
                        or receipt["status"] not in {*COMPLETED_STATUSES, "failed", "repair_ready"}
                        or not outcome_ok
                        or outcome.get("pending_unit_count", 0)
                        or domain in receipt.get("delivery", {}).get("pending_domains", [])
                    ):
                        raise ValueError("Prior receipt does not pass this domain")
                    changed = {
                        name: (before.get(name, (None, frozenset()))[1] | now.get(name, (None, frozenset()))[1])
                        for name in before.keys() | now.keys()
                        if before.get(name) != now.get(name)
                    }
                    scopes = _scopes(receipt, domain, origin, directory.parent / origin_id)
                    # Explicitly scoped evidence may also have been used in a
                    # different domain. Actual supplied scope widens invalidation.
                    affected = [
                        name
                        for name, domains in changed.items()
                        if domain in domains or any(_overlaps(name, entry) for entry in scopes)
                    ]
                    if not affected:
                        reused[domain] = {**prior, "reused_for_review_id": current["id"]}
                        continue
                    affected_sources[domain] = sorted(affected)
                    reason = "changed_or_unknown_dependencies"
                except (OSError, ValueError, KeyError, TypeError, StopIteration):
                    # A missing old receipt is a reason to review, never a PASS.
                    reason = "unverifiable_prior_review"
        if domain in unresolved:
            reason = "unresolved_findings"
        reasons[domain] = reason
    return {
        "requested_domains": [d for d in DOMAINS if d not in reused],
        "reused_domains": list(reused),
        "reused": reused,
        "reasons": reasons,
        "affected_sources": affected_sources,
        "review_id": current["id"],
        "review_digest": current["digest"],
        "task_digest": current["task"]["digest"],
        "request_sha256": request_hash,
    }


def merge_review(plan, reviewed, previous):
    """Merge scoped advice with proven unchanged domain passes, never a partial PASS."""
    selected = set(plan["requested_domains"])
    outcomes = reviewed.get("domains", [])
    if (
        reviewed["status"] not in COMPLETED_STATUSES
        or reviewed["task_digest"] != plan["task_digest"]
        or reviewed["review_id"] != plan["review_id"]
        or reviewed["review_digest"] != plan["review_digest"]
        or set(reviewed["requested_domains"]) != selected
        or len(outcomes) != len(selected)
        or {d["domain"] for d in outcomes} != selected
        or any(f["domain"] not in selected for f in reviewed["findings"])
    ):
        raise ValueError("Scoped quality result belongs to another version or domain")
    # The original receipt remains unmodified and stores the scoped status.
    stored = load_receipt(reviewed["receipt"], reviewed["receipt_sha256"])
    if stored != {k: v for k, v in reviewed.items() if k not in {"receipt", "receipt_sha256"}}:
        raise ValueError("Returned quality advice differs from its receipt")
    domains = dict(plan["reused"])
    for outcome in outcomes:
        domains[outcome["domain"]] = {
            **outcome,
            "source_review_id": plan["review_id"],
            "source_review_digest": plan["review_digest"],
            "source_task_digest": plan["task_digest"],
            "request_sha256": plan["request_sha256"],
            "receipt": reviewed["receipt"],
            "receipt_sha256": reviewed["receipt_sha256"],
        }
    from embodied_studio.authoring.review.quality_claims import merge_open_findings

    findings = merge_open_findings(previous, reviewed["findings"], reviewed.get("resolved_findings", []))
    delivery = reviewed.get("delivery", {})
    summary = review_summary(
        findings,
        list(domains.values()),
        policy=reviewed.get("review_policy"),
        delivery=delivery,
        complete=set(domains) == ALL,
    )
    return {
        **reviewed,
        "status": summary["status"],
        "review_summary": summary,
        "delivery": {**delivery, "reused_domains": list(plan["reused"])},
        "scoped_status": reviewed["status"],
        "findings": findings,
        "domain_reviews": domains,
    }


def retain_unreviewed_finding(previous, incoming):
    """Keep the prior finding when a checkpoint added provisional host routing."""
    ignored = {"recheck_status"}
    provisional = (
        incoming.get("recheck_status") == "not_rechecked"
        and incoming.get("triage") == "platform_evidence_delivery"
        and incoming.get("next_action") == "recheck_prior_finding_on_originals"
    )
    if provisional:
        ignored |= {"triage", "next_action"}

    def stable(finding):
        return {k: v for k, v in finding.items() if k not in ignored}

    if previous is None or stable(incoming) != stable(previous):
        raise ValueError("Partial findings have no completed original-evidence request")
    # Routing changes in an unreviewed domain cannot replace its prior defect,
    # requirement, evidence classification or actual independent observation.
    return {**previous, "recheck_status": "not_rechecked"}


def merge_partial_review(directory, plan, notice, previous):
    """Retain verified work from a failed or repair-ready bounded review.

    Reuse still requires ordinary immutable-source checks.
    """
    directory = Path(directory)
    origin = inspect_review(directory)
    require_qualified_review(origin)
    if (
        notice.get("partial") is not True
        or notice.get("review_id") != plan["review_id"]
        or notice.get("review_digest") != plan["review_digest"]
        or notice.get("task_digest") != plan["task_digest"]
        or set(notice.get("requested_domains", ())) != set(plan["requested_domains"])
        or origin["id"] != plan["review_id"]
        or origin["digest"] != plan["review_digest"]
        or origin["task"]["digest"] != plan["task_digest"]
    ):
        raise ValueError("Partial critic checkpoint belongs to another scope or version")
    receipt = load_receipt(notice["path"], notice["sha256"])
    if receipt.get("status") not in {"failed", "repair_ready"} or any(
        receipt.get(key) != notice[key] for key in ("review_id", "review_digest", "task_digest", "requested_domains")
    ):
        raise ValueError("Critic checkpoint does not retain its original aggregate status")
    selected = set(plan["requested_domains"])
    findings = copy.deepcopy(receipt.get("findings", []))
    outcomes = receipt.get("domains", [])
    if (
        any(f.get("domain") not in selected for f in findings)
        or any(d.get("domain") not in selected for d in outcomes)
        or len({d["domain"] for d in outcomes}) != len(outcomes)
    ):
        raise ValueError("Partial critic checkpoint has invalid domains")
    # Validate each completed request/result and the exact originals it supplied.
    # An interrupted batch supplies no judgment, even if it has a raw response.
    complete = {**receipt, "batches": [b for b in receipt.get("batches", []) if b.get("status") in COMPLETED_STATUSES]}
    verified = set()
    for domain in {b["domain"] for b in complete["batches"]}:
        _scopes(complete, domain, origin, directory)
        verified.add(domain)
    old_findings = {f["id"]: f for f in previous}
    routing_retained = []
    for index, finding in enumerate(findings):
        if finding["domain"] not in verified:
            # The critic initializes its checkpoint with unresolved prior
            # findings, including domains it has not reached before failure.
            old = old_findings.get(finding["id"])
            findings[index] = retain_unreviewed_finding(old, finding)
            if findings[index] != finding:
                routing_retained.append(finding["id"])
    completed_paths = {b["receipt"]: b for b in complete["batches"]}
    resolved = receipt.get("resolved_findings", [])
    for closure in resolved:
        recheck = closure.get("recheck", {})
        prior = closure.get("prior", {})
        batch = completed_paths.get(closure.get("receipt"))
        if (
            batch is None
            or recheck.get("domain") not in verified
            or recheck.get("domain") != batch["domain"]
            or recheck.get("status") != "satisfied"
            or recheck.get("evidence_state") != "resolved"
            or any(recheck.get(k) != prior.get(k) for k in ("id", "domain", "requirement_source", "requirement_quote"))
        ):
            raise ValueError("Partial closure has no matching completed original recheck")
        actual = load_receipt(batch["receipt"], batch["receipt_sha256"])
        if recheck not in actual.get("findings", []):
            raise ValueError("Partial closure changed its completed original recheck")
    domains = dict(plan["reused"])
    for outcome in outcomes:
        if outcome["domain"] not in verified:
            raise ValueError("Partial domain has no completed original-evidence request")
        domains[outcome["domain"]] = {
            **outcome,
            "source_review_id": origin["id"],
            "source_review_digest": origin["digest"],
            "source_task_digest": origin["task"]["digest"],
            "request_sha256": plan["request_sha256"],
            "receipt": notice["path"],
            "receipt_sha256": notice["sha256"],
        }
    for domain in selected - {d["domain"] for d in outcomes}:
        domains[domain] = {"domain": domain, "status": "not_rechecked", "review_id": origin["id"]}
    from embodied_studio.authoring.review.quality_claims import merge_open_findings

    merged = merge_open_findings(previous, findings, resolved)
    return {
        "findings": merged,
        "domain_reviews": domains,
        "unreviewed_prior_routing_retained": routing_retained,
        "resolved_findings": resolved,
        "delivery": {
            **receipt.get("delivery", {}),
            "status": "pending",
            "review_interrupted": receipt.get("status") != "repair_ready",
            "yielded_for_repair": receipt.get("status") == "repair_ready",
            "unreviewed_domains": sorted(selected - {d["domain"] for d in outcomes}),
        },
        "receipt": notice["path"],
    }


def domain_summary(domains):
    """Portable provenance; private receipts and their bindings stay in the host cycle state."""
    private = {"receipt", "receipt_sha256", "request_sha256", "source_review_digest", "source_task_digest"}
    return [{k: v for k, v in domains[d].items() if k not in private} for d in DOMAINS if d in domains]
