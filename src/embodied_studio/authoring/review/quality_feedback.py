"""Version-bound author handoff and independently confirmed repair outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from embodied_studio.authoring.review.evidence.evidence_reader import json_pointer
from embodied_studio.authoring.review.evidence.quality_evidence import AUTHOR_INDEX
from embodied_studio.authoring.review.quality_policy import confirmed_defect, finding_status
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import content_hash, safe_path


def author_work(findings, *, include_validation=False, policy=None):
    """Only confirmed defects are repairs; selected proof has a separate work path."""
    eligible = [
        f
        for f in findings
        if f.get("owner") != "platform"
        and f.get("triage") != "platform_evidence_delivery"
        and f.get("recheck_status") != "not_rechecked"
    ]
    repairs = [f for f in eligible if confirmed_defect(f)]
    if repairs:
        return repairs
    return [f for f in eligible if include_validation and finding_status(f, policy) == "validation_pending"]


def prepare_feedback(
    workspace,
    review_directory,
    destination,
    findings,
    *,
    round_number,
    include_validation=False,
    policy=None,
):
    """Stage cited originals where the author can actually read them.

    The host receipt remains outside the writable workspace. This is evidence
    availability, not a claim that the author read every staged source.
    """
    review_directory, destination = Path(review_directory), Path(destination)
    review = json.loads((review_directory / "review.json").read_text())
    destination.mkdir(parents=True, exist_ok=False)
    relative = "evidence/quality-feedback/" + destination.parent.name + "/" + destination.name
    writable = safe_path(workspace.root, relative)
    writable.mkdir(parents=True, exist_ok=False)
    work = author_work(findings, include_validation=include_validation, policy=policy)
    report = {
        "round": round_number,
        "review_id": review["id"],
        "findings": work,
        "prior_findings": findings,
        "sources": [],
        "unavailable_sources": [],
        "supporting_evidence_index": {
            "path": AUTHOR_INDEX,
            "entries": "project_relative_file and sha256",
            "instruction": "Record new supporting originals here, outside runtime. "
            "Keep existing runtime indexes unchanged for evidence-only additions. "
            "Index entries do not establish execution, applicability or PASS.",
        },
        "semantics": "Source bytes available to author; not proof of reading or repair success.",
    }
    references = sorted(
        {
            name
            for f in work
            for name in (f.get("evidence", []) + f.get("needed_evidence", []) + [f["requirement_source"]])
        }
    )
    total = 0
    for reference in references:
        name, _, fragment = reference.partition("#")
        if name not in review["files"]:
            report["unavailable_sources"].append({"source": reference, "reason": "not_in_snapshot"})
            continue
        data = safe_path(review_directory, name).read_bytes()
        if content_hash(data) != review["files"][name]:
            raise ValueError("Feedback source differs from the immutable review")
        if fragment.startswith("/") and "@" not in fragment:
            data = json.dumps(json_pointer(json.loads(data), fragment), ensure_ascii=False).encode()
            coverage = "exact_json_value"
        elif fragment:
            # Keep whole originals when a projection syntax is not implemented;
            # never label a whole file as an extracted fragment.
            coverage = "whole_file_including_requested_fragment"
        else:
            coverage = "whole_file"
        if len(data) > 2 * 1024**2 or total + len(data) > 16 * 1024**2:
            report["unavailable_sources"].append({"source": reference, "reason": "handoff_size_limit"})
            continue
        filename = f"source-{len(report['sources']):03d}" + Path(name).suffix
        (destination / filename).write_bytes(data)
        (writable / filename).write_bytes(data)
        report["sources"].append(
            {
                "source": reference,
                "file": relative + "/" + filename,
                "coverage": coverage,
            }
        )
        total += len(data)
    write_json(destination / "feedback.json", report, durable=True)
    # Preserve all prior findings in the host audit, but do not hand speculative
    # repair hints or optional verification demands to the modifying author.
    author_report = {k: v for k, v in report.items() if k != "prior_findings"}
    author_report["deferred_findings"] = [
        {"id": f["id"], "status": finding_status(f, policy), "action": "host_deferred_do_not_modify"}
        for f in findings
        if f not in work
    ]
    write_json(writable / "feedback.json", author_report, durable=True)
    return {
        **report,
        "author_manifest": relative + "/feedback.json",
        "host_receipt": str(destination / "feedback.json"),
    }


def author_prompt(work_kind, findings, *, request, manifest, history):
    """The host's instruction for one repair or validation round of the modifying author."""
    if work_kind == "validation":
        return (
            "Collect only the selected missing verification evidence listed below. This is a "
            "validation round, NOT a repair. Preserve task source, rules, scoring, assets, budgets "
            "and cadence. Use minimal separate diagnostic fixtures and record their tested scope. "
            "Do not change the task to make a test pass or attempt a full policy solution. "
            "If an experiment reveals a defect, retain its measured evidence for independent "
            "review; do not repair it in this round. Reuse existing evidence. Do not save/confirm.\n"
            + json.dumps(findings)
            + "\nFeedback originals: "
            + manifest
            + "\nOriginal request: "
            + request
        )
    return (
        "Apply one consolidated task-quality repair in this editable working copy. "
        "The host retained a separate basic-runtime-qualified fallback. Preserve the selected "
        "input, task definition, budgets, cadence, observation permissions and official scoring. "
        "Fix only the assigned demonstrated defects, reusing unchanged "
        "evidence. Do not alter host checks, old snapshots, receipts or invent a full-solution gate. "
        "Use an explicit human clarification for a consequential requirement/geometry change. "
        "Do not confirm/save. The host will recheck the candidate and may return the earlier version."
        "\n\nOriginal request:\n"
        + request
        + "\n\nIndependent findings requiring author work:\n"
        + json.dumps(findings)
        + "\n\nRead the version-bound feedback and cited originals available in your workspace: "
        + manifest
        + "\nFor each assigned finding preserve its ID and report the exact changed files, "
        "the affected check/result, and what remains unverified. These statements are an "
        "author handoff, not independent acceptance. Missing cited originals are a platform "
        "delivery problem; do not fabricate evidence or rewrite code to satisfy missing context."
        + "\nRepair and check the assigned bugs first. Do not perform unrelated physical validation, "
        "appearance improvements, or evidence collection. Only evidence needed to diagnose or "
        "check an assigned bug belongs in this repair. The host will independently recheck "
        "these targets before optional work. Unproven premises and disputed rules are not "
        "repair instructions. Platform transport gaps remain host work."
        + "\n\nLatest candidate failures:\n"
        + json.dumps([item for item in history if item["phase"] == "candidate_rejected"][-1:])
    )


def round_outcome(plan, reviewed, current, *, rejected=None):
    """Only explicit independent rechecks can close a finding; counts cannot."""
    resolutions = reviewed.get("resolved_findings", []) if reviewed else []
    target_ids = {f["id"] for f in plan["findings"]}
    closed = [
        item["prior"]["id"]
        for item in resolutions
        if item["prior"]["id"] in target_ids and item["recheck"]["status"] == "satisfied"
    ]
    remaining = reviewed.get("findings", []) if reviewed else []
    prior = {f["id"]: f for f in plan["prior_findings"]}
    open_findings = [f for f in remaining if f["status"] != "satisfied"]
    return {
        "round": plan["round"],
        "work_kind": plan["work_kind"],
        "from_review_id": plan["review_id"],
        "candidate_review_id": current["task_review"]["id"] if current else None,
        "status": "candidate_rejected" if rejected else "independently_rechecked",
        "assigned_findings": sorted(target_ids),
        "resolved_findings": sorted(set(closed)),
        "remaining_findings": [f["id"] for f in remaining if f["status"] != "satisfied"],
        "unconfirmed_assigned_findings": sorted(target_ids - set(closed)),
        "new_findings": [f["id"] for f in open_findings if f["id"] not in prior],
        "persisted_findings": [f["id"] for f in open_findings if f["id"] in prior],
        "reclassified_findings": [
            {"id": f["id"], "before": prior[f["id"]].get("triage"), "after": f.get("triage")}
            for f in open_findings
            if f["id"] in prior and f.get("triage") != prior[f["id"]].get("triage")
        ],
        "recheck_receipt": reviewed.get("receipt") if reviewed else None,
        "rejection": rejected,
    }
