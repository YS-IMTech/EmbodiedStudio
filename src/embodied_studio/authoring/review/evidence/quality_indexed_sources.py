"""Read requested, hash-bound originals omitted by finite snapshot capture."""

import json
from pathlib import Path
import re

from embodied_studio.authoring.review.evidence.evidence_reader import IMAGE_SUFFIXES, TEXT_SUFFIXES
from embodied_studio.authoring.review.evidence.quality_evidence import (
    CAPTURE_REASONS,
    CAPTURED_INDEX,
    read_original,
    refusal,
)
from embodied_studio.tasks.core import content_hash, safe_path

# Why retrieval refuses an indexed original, by check.
RETRIEVAL_REASONS = {
    "unsupported": "unsupported_indexed_original",
    "suffix": "unsupported_indexed_original",
    "missing": "indexed_original_not_found",
    "capacity": "indexed_retrieval_capacity",
    "hash": "indexed_original_hash_mismatch",
}


class IndexedOriginals:
    """A frozen index permits exact reads, never discovery in the live workspace.

    Copies live beside the critic receipt. The reviewed snapshot stays immutable;
    each copy binds to the hash already recorded in that snapshot. Large line
    logs require a bounded selector instead of automatically reviewing every row.
    """

    def __init__(self, directory, review, output):
        self.directory, self.output = Path(directory), Path(output)
        self.review = review
        self.index_name = CAPTURED_INDEX
        self.entries, self.captured, self.failed = {}, {}, {}
        self.rows, self.audit = [], []
        self.used = 0
        # Normal project layout only; standalone imported reviews have no
        # implicit access to arbitrary sibling directories.
        self.workspace = self.directory.parent.parent / "scene"
        if (
            self.directory.parent.name != "reviews"
            or self.directory.name != review.get("id")
            or self.index_name not in review["files"]
        ):
            return
        raw = safe_path(self.directory, self.index_name).read_bytes()
        if content_hash(raw) != review["files"][self.index_name]:
            raise ValueError("Indexed evidence binding changed")
        index = json.loads(raw)
        for position, row in enumerate(index.get("unavailable", ())):
            name, digest = row.get("project_relative_file"), row.get("sha256")
            if (
                row.get("reason") != CAPTURE_REASONS["capacity"]
                or not isinstance(name, str)
                or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
            ):
                continue
            self.entries.setdefault(name, []).append((digest, position))

    def retrieve(self, request, domain):
        name, separator, fragment = request.partition("#")
        prefix = "additional/indexed-originals/"
        original = name[len(prefix) :] if name.startswith(prefix) else name
        if original not in self.entries:
            return None
        identities = set(digest for digest, _ in self.entries[original])
        if len(identities) != 1:
            return {"request": request, "status": "ambiguous_indexed_original"}
        digest, position = self.entries[original][0]
        source_id = prefix + original
        key = (original, digest)
        if key in self.failed:
            return {"request": request, **self.failed[key]}
        row = self.captured.get(key)
        if row is None:
            try:
                raw = read_original(
                    self.workspace,
                    original,
                    digest,
                    suffixes=TEXT_SUFFIXES | IMAGE_SUFFIXES,
                    count=len(self.rows),
                    used=self.used,
                    reasons=RETRIEVAL_REASONS,
                )
                target = safe_path(self.output, original)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(raw)
                row = {
                    "source_id": source_id,
                    "path": str(target.absolute()),
                    "sha256": digest,
                    "role": "indexed_supporting_original",
                    "domains": [domain],
                    "binding": {"file": self.index_name, "json_pointer": f"/unavailable/{position}/sha256"},
                    "provenance": {
                        "project_relative_file": original,
                        "capture_reason": CAPTURE_REASONS["capacity"],
                        "scope": "Existing original, not new execution or acceptance",
                    },
                }
                self.used += len(raw)
                self.rows.append(row)
                self.captured[key] = row
                self.audit.append({"source": source_id, "bytes": len(raw), "status": "copied_hash_bound_original"})
            except (OSError, ValueError) as error:
                failure = {"status": "indexed_original_unavailable", "reason": refusal(error)}
                self.failed[key] = failure
                self.audit.append({"source": original, **failure})
                return {"request": request, **failure}
        if domain not in row["domains"]:
            row["domains"].append(domain)
        path = Path(row["path"])
        if not separator and path.suffix.lower() in {".jsonl", ".log"} and path.stat().st_size > 256 * 1024:
            count = len(path.read_bytes().splitlines())
            return {
                "request": request,
                "status": "requires_bounded_selector",
                "source": source_id,
                "bytes": path.stat().st_size,
                "line_count": count,
                "suggested_request": {"source": source_id, "selector": f"#L1-L{min(3, count)}"},
                "semantics": "Availability metadata only. Request exact relevant line ranges; "
                "the whole log has not been supplied or reviewed.",
            }
        return {
            "request": request,
            "status": "retrieved_indexed_original",
            "source": source_id + (separator + fragment if separator else ""),
        }

    def retrieve_resolved(self, request, domain, resolution):
        """Apply the same admission rule to catalog aliases and canonical paths.

        A content hash or suffix may resolve to an already captured large log.
        Its alias must not bypass the bounded-selector requirement.
        """
        canonical = resolution.get("source", "")
        name = canonical if canonical.startswith("additional/indexed-originals/") else request
        result = self.retrieve(name, domain)
        return {**result, "request": request} if result is not None else None
