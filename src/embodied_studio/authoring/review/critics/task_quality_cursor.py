"""Resume delivery from original completed requests, never from an inventory."""

from __future__ import annotations

import json
from pathlib import Path

from embodied_studio.authoring.review.critics.review_catalog import request_name
from embodied_studio.authoring.review.quality_policy import COMPLETED_STATUSES, policy_scope
from embodied_studio.tasks.core import file_hash


def load_receipt(path, digest, kind="receipt"):
    """A critic receipt or request, verified against its recorded hash."""
    path = Path(path)
    if file_hash(path) != digest:
        raise ValueError(f"Critic {kind} changed")
    return json.loads(path.read_text())


def completed_scope_advice(review, verified_batches, domain):
    """Point a later domain to originals actually read earlier in this review.

    These are discovery hints, not transferred judgments. Validate the request
    and result identity again before exposing even an index of their evidence.
    """
    advice = {}
    for batch in verified_batches:
        if batch.get("domain") == domain or batch.get("status") not in COMPLETED_STATUSES:
            continue
        path = Path(batch["receipt"])
        result = load_receipt(path, batch["receipt_sha256"])
        request = load_receipt(path.with_name("request.json"), result["request_sha256"], "request")
        if (
            result.get("review_id") != review["id"]
            or result.get("task_digest") != review["task"]["digest"]
            or request.get("review_digest") != review["digest"]
            or request.get("task_digest") != review["task"]["digest"]
            or request.get("domains") != [batch["domain"]]
            or result.get("status") != batch["status"]
        ):
            raise ValueError("Completed scope advice belongs to another immutable version")
        for finding in result.get("findings", ()):
            key = (batch["domain"], finding["id"])
            advice.pop(key, None)
            sources = finding.get("evidence", ())
            if (
                finding.get("domain") != batch["domain"]
                or not sources
                or any(name not in request["evidence_index"] for name in sources)
                or finding.get("evidence_state") not in {"resolved", "genuinely_absent", "implementation_defect"}
            ):
                continue
            advice[key] = {
                **{k: finding[k] for k in ("id", "domain", "status", "evidence_state")},
                "observation": finding.get("observation", "")[:1200],
                "original_source_ids": list(sources)[:16],
                "receipt": str(path),
                "semantics": "Earlier completed independent scope in this immutable review. "
                "Request relevant originals for your own comparison; this is not "
                "native proof, read coverage or acceptance for the current domain.",
            }
    return list(advice.values())[-8:]


def prior_scope_advice(previous, verified_batches, domains):
    """Expose confirmed same-version adjacent scope as lookup advice, not proof."""
    wanted = {
        f["id"]: f for f in previous if f.get("domain") not in domains and f.get("evidence_state") == "genuinely_absent"
    }
    advice = {}
    for batch in verified_batches:
        path = Path(batch["receipt"])
        result = load_receipt(path, batch["receipt_sha256"])
        request = load_receipt(path.with_name("request.json"), result["request_sha256"], "request")
        for finding in result.get("findings", ()):
            old = wanted.get(finding.get("id"))
            if not old or any(
                finding.get(k) != old.get(k)
                for k in ("domain", "status", "evidence_state", "requirement_source", "requirement_quote")
            ):
                continue
            if any(name not in request["evidence_index"] for name in finding.get("evidence", ())):
                continue
            advice[finding["id"]] = {
                **{k: finding[k] for k in ("id", "domain", "status", "evidence_state")},
                "observation": finding.get("observation", "")[:1200],
                "original_source_ids": finding.get("evidence", [])[:16],
                "receipt": str(path),
                "semantics": "Same-version independent scope advice. Request relevant originals "
                "for a new comparison; this is not native proof or a verdict for this domain.",
            }
    return list(advice.values())[:8]


def related_counterevidence(previous, verified_batches):
    """Route originals from an exact related requirement; never reuse its verdict.

    Call only with batches validated by delivery_cursor for this immutable
    version. Another domain's finding still requires its own independent
    response, including when both findings quoted the same requirement.
    """
    wanted = {}
    for finding in previous:
        if finding.get("status") == "satisfied":
            continue
        identity = (finding.get("requirement_source"), finding.get("requirement_quote"))
        if all(identity):
            wanted.setdefault(identity, []).append(finding)
    routed, audit = {}, []
    for batch in verified_batches:
        path = Path(batch["receipt"])
        result = load_receipt(path, batch["receipt_sha256"])
        request = load_receipt(path.with_name("request.json"), result["request_sha256"], "request")
        for closed in result.get("findings", ()):
            if closed.get("status") != "satisfied" or closed.get("evidence_state") != "resolved":
                continue
            identity = (closed.get("requirement_source"), closed.get("requirement_quote"))
            sources = closed.get("evidence", ())
            if not sources or any(name not in request["evidence_index"] for name in sources):
                continue
            for finding in wanted.get(identity, ()):
                if finding["id"] == closed["id"]:
                    continue
                routed.setdefault(finding["id"], set()).update(sources)
                audit.append(
                    {
                        "finding_id": finding["id"],
                        "related_finding_id": closed["id"],
                        "receipt": str(path),
                        "sources": list(sources),
                        "semantics": "Resupply exact originals; no verdict transfer.",
                    }
                )
    return routed, audit


def delivery_cursor(notice, review, files, request_text, *, review_policy=None):
    """Validate a same-version receipt and recover only actually read units.

    New critic sessions must still receive originals needed for comparisons.
    This cursor avoids rescanning completed delivery; it does not transfer model
    memory, accept findings, or refund prior failed/successful requests.
    """
    if notice is None:
        return {}, [], None
    prior = load_receipt(notice["path"], notice["sha256"])
    expected = {"review_id": review["id"], "review_digest": review["digest"], "task_digest": review["task"]["digest"]}
    if any(notice.get(key) != value or prior.get(key) != value for key, value in expected.items()):
        raise ValueError("Delivery recovery belongs to another immutable version")
    if review_policy is not None and policy_scope(prior["review_policy"]) != policy_scope(review_policy):
        raise ValueError("Review policy changed; start a new review instead of relabelling earlier evidence")
    cursors, batches, skipped = {}, [], []
    for batch in prior["batches"]:
        domain = batch["domain"]
        cursor = cursors.setdefault(
            domain,
            {
                "consumed": set(),
                "next_batch": 0,
                "catalog_seen": -1,
                "catalog_page_count": None,
                "requests": set(),
            },
        )
        cursor["next_batch"] = max(cursor["next_batch"], batch["batch"] + 1)
        if batch["status"] not in COMPLETED_STATUSES:
            continue  # Failed/dispatched calls are retained, not read coverage.
        result = load_receipt(batch["receipt"], batch["receipt_sha256"])
        request = load_receipt(Path(batch["receipt"]).with_name("request.json"), result["request_sha256"], "request")
        if (
            result["status"] != batch["status"]
            or result["review_id"] != review["id"]
            or result["task_digest"] != review["task"]["digest"]
            or request["domains"] != [domain]
            or request["review_digest"] != review["digest"]
            or request["task_digest"] != review["task"]["digest"]
            or request["requirements"]["original_request"] != request_text
        ):
            raise ValueError("Delivery recovery request has another scope")
        entries = request["evidence_index"]
        if any(entry["file"] not in files for entry in entries.values()):
            # Derived video frames need their original materialization binding.
            # Do not count unavailable external originals as consumed.
            skipped.append({"receipt": batch["receipt"], "reason": "external_original_not_bound"})
            continue
        if any(entry["sha256"] != files[entry["file"]] for entry in entries.values()):
            raise ValueError("Delivery recovery source changed")
        cursor["consumed"].update(entries)
        catalog = request["evidence_catalog"]
        cursor["consumed"].add(catalog["source"])
        cursor["catalog_seen"] = max(cursor["catalog_seen"], catalog["page"])
        cursor["catalog_page_count"] = catalog["page_count"]
        cursor["requests"] = {request_name(value) for value in result.get("evidence_requests", ())}
        batches.append(dict(batch))
    return (
        cursors,
        batches,
        {
            "path": notice["path"],
            "review_id": review["id"],
            "verified_completed_batches": len(batches),
            "skipped": skipped,
            "semantics": "Prior actual delivery only; no new inference, usage refund or quality acceptance.",
        },
    )
