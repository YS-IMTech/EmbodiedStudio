"""Capture explicitly indexed workspace originals without trusting author verdicts."""

from __future__ import annotations

import json
from pathlib import Path
import re

from embodied_studio.authoring.review.evidence.evidence_reader import IMAGE_SUFFIXES, TEXT_SUFFIXES
from embodied_studio.authoring.tools.media import VIDEO_SUFFIXES
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import content_hash, safe_path
from embodied_studio.tasks.packages.lifecycle.task_setting import RECEIPT_FILES

MAX_FILES = 256
MAX_BYTES = 64 * 1024**2
# Workspace receipts scanned, and the largest author index or receipt read.
MAX_RECEIPTS = 128
MAX_RECORD_BYTES = 1024 * 1024
ALLOWED_ROOTS = {"inputs", "authoring", "runtime", "scratch", "evidence"}
# The author's index of supporting originals in the workspace, and its captured copy in a review.
AUTHOR_INDEX = "evidence/quality-evidence.json"
CAPTURED_INDEX = "evidence/quality-indexed/index.json"
# Why capture refuses an indexed original, by check.
CAPTURE_REASONS = {
    "unsupported": "unsupported_source",
    "suffix": "binary_not_directly_consumable",
    "missing": "not_found",
    "capacity": "capture_limit",
    "hash": "hash_mismatch",
}


def refusal(error):
    """The recorded reason of a refused read: a ValueError's own reason, else the error type."""
    return str(error) if isinstance(error, ValueError) else type(error).__name__


def read_original(root, name, digest, *, suffixes, count, used, reasons):
    """The bytes of one hash-bound original under root, within the capture limits.

    count originals of used bytes are already copied. A refused original raises
    ValueError with the caller's reason for the failed check.
    """
    path = Path(name)
    if (
        not path.parts
        or path.parts[0] not in ALLOWED_ROOTS
        or any(part.startswith(".") for part in path.parts)
        or not isinstance(digest, str)
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError(reasons["unsupported"])
    if path.suffix.lower() not in suffixes:
        raise ValueError(reasons["suffix"])
    source = safe_path(root, name)
    if not source.is_file():
        raise ValueError(reasons["missing"])
    if count >= MAX_FILES or source.stat().st_size + used > MAX_BYTES:
        raise ValueError(reasons["capacity"])
    data = source.read_bytes()
    if content_hash(data) != digest:
        raise ValueError(reasons["hash"])
    if used + len(data) > MAX_BYTES:
        raise ValueError(reasons["capacity"])
    return data


def capture_workspace_evidence(workspace, destination, *, selected=()):
    """Discover finite platform receipts even when the author omitted an index.

    This catalogs existing outputs, including failures. It neither executes a
    task nor accepts the receipt's claims. All copied bytes retain their source
    and hash; an independent reviewer must still assess applicability.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    root = Path(workspace.root)
    record = {
        "schema_version": 1,
        "captured": [],
        "unavailable": [],
        "discovery": {"receipt_limit": MAX_RECEIPTS, "scanned_receipts": [], "omitted_receipts": []},
        "scope": "Existing hash-bound originals, including failed and earlier runs; "
        "discovery is not native qualification, current-version applicability or PASS.",
    }
    used, seen = 0, set()

    def capture(name, expected, provenance):
        nonlocal used
        if (name, expected) in seen:
            return
        seen.add((name, expected))
        row = {"project_relative_file": name, "sha256": expected, "provenance": provenance}
        try:
            data = read_original(
                root,
                name,
                expected,
                suffixes=TEXT_SUFFIXES | IMAGE_SUFFIXES | VIDEO_SUFFIXES,
                count=len(record["captured"]),
                used=used,
                reasons=CAPTURE_REASONS,
            )
            target_name = "originals/" + name
            target = safe_path(destination, target_name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            used += len(data)
            record["captured"].append({**row, "file": target_name, "bytes": len(data)})
        except (OSError, ValueError) as error:
            record["unavailable"].append({**row, "reason": refusal(error)})

    indexed = []

    def visit(value, provenance):
        if isinstance(value, list):
            for item in value:
                visit(item, provenance)
        elif isinstance(value, dict):
            name, digest = value.get("project_relative_file"), value.get("sha256")
            if isinstance(name, str) and isinstance(digest, str):
                indexed.append((name, digest, provenance))
            for item in value.values():
                visit(item, provenance)

    record["author_indexes"] = []
    name = AUTHOR_INDEX
    path = root / name
    if path.exists() or path.is_symlink():
        try:
            path = safe_path(root, name)
            if path.stat().st_size > MAX_RECORD_BYTES:
                raise ValueError("author_index_size_limit")
            data = path.read_bytes()
            if len(data) > MAX_RECORD_BYTES:
                raise ValueError("author_index_size_limit")
            filename = "indexes/workspace.json"
            target = destination / filename
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
            record["author_indexes"].append(
                {
                    "kind": "workspace",
                    "file": filename,
                    "bytes": len(data),
                    "scope": "Locator only; not a validation result",
                }
            )
            try:
                visit(json.loads(data), {"kind": "author_index", "location": "workspace"})
            except (ValueError, TypeError):
                raise ValueError("malformed_author_index") from None
        except (OSError, ValueError) as error:
            record["unavailable"].append({"index": "workspace", "reason": refusal(error)})
    evidence = root / "evidence"
    receipt_paths = sorted(
        {
            p
            for pattern in ("native-*.json", "task-runtime-*.json", "rule-check-*.json", "blender-*.json")
            for p in evidence.glob(pattern)
        },
        key=lambda p: (p.name not in selected, -p.stat().st_mtime_ns, p.name),
    )
    record["discovery"]["omitted_receipts"] = [p.name for p in receipt_paths[MAX_RECEIPTS:]]
    # First retain receipt metadata, then the associated output originals. A
    # large early array cannot hide later reports identifying useful evidence.
    outputs = []
    for receipt_path in receipt_paths[:MAX_RECEIPTS]:
        name = receipt_path.relative_to(root).as_posix()
        record["discovery"]["scanned_receipts"].append(name)
        try:
            source = safe_path(root, name)
            if source.stat().st_size > MAX_RECORD_BYTES:
                raise ValueError("receipt_size_limit")
            data = source.read_bytes()
            receipt = json.loads(data)
            if not isinstance(receipt, dict):
                raise ValueError("receipt_not_object")
            provenance = {
                "kind": "workspace_receipt",
                "file": name,
                "recorded_status": receipt.get("status"),
                "operation": receipt.get("operation"),
            }
            capture(name, content_hash(data), provenance)
            directory = receipt.get("directory")
            if isinstance(directory, str) and directory.startswith("scratch/"):
                # Earlier build plans can be absent from the selected build's
                # source tree. Preserve the original source snapshot named by
                # each build receipt; never substitute today's authoring file.
                sources = receipt.get("sources", {})
                if receipt_path.name.startswith("blender-") and isinstance(sources, dict):
                    for artifact, digest in sources.items():
                        if isinstance(artifact, str) and isinstance(digest, str):
                            outputs.append(
                                (
                                    directory.rstrip("/") + "/source/" + artifact,
                                    digest,
                                    {**provenance, "artifact_field": "sources"},
                                )
                            )
                kind = next((k for k in RECEIPT_FILES if receipt_path.name.startswith(k + "-")), None)
                for filename, field in RECEIPT_FILES.get(kind, ()):
                    digest = receipt.get(field)
                    if isinstance(digest, str):
                        outputs.append(
                            (directory.rstrip("/") + "/" + filename, digest, {**provenance, "artifact_field": field})
                        )
                for field in ("artifacts", "failure_artifacts"):
                    artifacts = receipt.get(field, {})
                    if isinstance(artifacts, dict):
                        for artifact, digest in artifacts.items():
                            if isinstance(artifact, str) and isinstance(digest, str):
                                outputs.append(
                                    (
                                        directory.rstrip("/") + "/output/" + artifact,
                                        digest,
                                        {**provenance, "artifact_field": field},
                                    )
                                )
        except (OSError, ValueError, TypeError) as error:
            record["unavailable"].append({"project_relative_file": name, "reason": refusal(error)})
    # Current receipt metadata has already been captured. Prioritize exact
    # selected-run outputs and small reports/images before optional raw arrays
    # from the author index; one large array cannot consume the entire allowance.
    for name, digest, provenance in sorted(
        [*outputs, *indexed],
        key=lambda row: (
            Path(row[2].get("file", "")).name not in selected,
            Path(row[0]).name not in {"report.json", "initial.png", "final.png"},
            Path(row[0]).suffix.lower() not in IMAGE_SUFFIXES,
            row[0],
        ),
    ):
        capture(name, digest, provenance)
    record["bytes"] = used
    write_json(destination / "index.json", record)
    return record
