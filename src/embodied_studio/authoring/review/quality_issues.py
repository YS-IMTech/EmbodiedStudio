"""Host-owned issue history outside author rollback copies."""

import json
from pathlib import Path

from embodied_studio.authoring.review.quality_claims import merge_open_findings
from embodied_studio.authoring.review.quality_policy import confirmed_defect
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import safe_path


class KnownIssues:
    def __init__(self, reviews, task_id):
        self.path = safe_path(Path(reviews) / ".quality", "issues-" + task_id + ".json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.value = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"schema_version": 1, "task_id": task_id, "versions": {}}
        )

    def findings(self, review):
        existing = self.value["versions"].get(review["task"]["digest"], {}).get("findings", [])
        return merge_open_findings([], existing, [])

    def record(self, review, findings, *, receipt=None, resolved=()):
        previous = self.findings(review)
        merged = merge_open_findings(previous, findings, resolved)
        self.value["versions"][review["task"]["digest"]] = {
            "review_id": review["id"],
            "findings": merged,
            "receipt": receipt,
        }
        write_json(self.path, self.value, durable=True)
        return merged


def require_no_known_basic_defect(reviews, review):
    findings = KnownIssues(reviews, review["task"]["id"]).findings(review)
    blocking = [f["id"] for f in findings if confirmed_defect(f)]
    if blocking:
        label = (
            "Known basic evaluation defect"
            if any(f.get("basic_contract") for f in findings if confirmed_defect(f))
            else "Known implementation defect"
        )
        raise ValueError(label + ": " + ", ".join(blocking))
