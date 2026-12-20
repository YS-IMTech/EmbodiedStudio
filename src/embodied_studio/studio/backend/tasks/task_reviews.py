"""Read retained task state and reviews without an authoring model or new workspace."""

import json
from pathlib import Path

from embodied_studio.authoring.tools.native import PROBERS, identity
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.models.token_accounting import construction_ledger
from embodied_studio.studio.backend.state import project_operation
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review, scene_selection


class TaskReviewService:
    def __init__(self, studio):
        self.studio = studio

    def workspace(self, project):
        directory = self.studio.project_directory(project) / "scene"
        # A fixed imported task need not have an editable scene workspace.
        return SceneWorkspace.open(directory) if directory.exists() else SceneWorkspace(directory)

    @project_operation
    def task_state(self, project):
        workspace = self.workspace(project)
        candidates = _candidates(workspace)
        directory = self.studio.project_directory(project) / "reviews"
        reviews = [
            self.review(project, p.parent.name, include_source=False) for p in sorted(directory.glob("*/review.json"))
        ]
        from embodied_studio.studio.backend.tasks.task_lifecycle import group_reviews
        from embodied_studio.tasks.core import inventory

        current_files = inventory(workspace.root / "runtime")
        current = []
        for review in reviews:
            path = directory / review["id"] / "review.json"
            record = json.loads(path.read_text())
            review["created_at"] = record["created_at"]
            review["matches_draft"] = record["runtime_files"] == current_files
            if review["matches_draft"]:
                current.append(review)
        grouped = group_reviews(reviews)
        previous_files = {}
        for version in reversed(grouped):
            files = json.loads((directory / version["id"] / "task/task.json").read_text())["files"]
            version["changed_files"] = sorted(
                name for name in files.keys() | previous_files.keys() if files.get(name) != previous_files.get(name)
            )
            version["first_retained_version"] = not previous_files
            previous_files = files
        current.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
        # A failed later attempt may have identical runtime bytes but a newer
        # incomplete review. Prefer the cycle's explicitly returned, qualified
        # review only when it still matches the actual editable runtime.
        pointer = workspace.root / "quality-review.json"
        if pointer.is_file():
            cycle = identity(json.loads(pointer.read_text())["cycle_id"])
            state_path = directory / ".quality" / cycle / "state.json"
            if state_path.is_file():
                state = json.loads(state_path.read_text())
                returned = state.get("returned_result", {}).get("task_review", {}).get("id")
                finished = state.get("finished_at")
                later_review = isinstance(finished, (int, float)) and any(r["created_at"] > finished for r in current)
                # A subsequent prepared review is a new user-visible draft.
                # Runtime code alone can stay identical while its scene changes;
                # an old completed cycle must not hide that newer review.
                if state.get("phase") in {"complete", "awaiting_user"} and not later_review:
                    current.sort(
                        key=lambda r: (
                            r["id"] == returned and r.get("qualification", {}).get("status") == "passed",
                            r["created_at"],
                            r["id"],
                        ),
                        reverse=True,
                    )
        lifecycle = self.studio.lifecycle.state(project)
        state = {
            **lifecycle,
            # "versions" below lists grouped reviews; the saved versions that task edit starts from stay here.
            "saved_versions": lifecycle.get("versions", []),
            "candidates": candidates,
            "token_accounting": construction_ledger(workspace).report(),
            "reviews": reviews,
            "versions": grouped,
            "current_review": current[0]["id"] if current else None,
            "runtime_present": (workspace.root / "runtime/task.json").is_file(),
        }
        from embodied_studio.studio.backend.tasks.draft_view import current_draft

        state["draft_view"] = current_draft(self, project, state)
        return state

    @project_operation
    def review(self, project, review_id, *, include_source=True):
        directory = self.studio.project_directory(project) / "reviews" / identity(review_id)
        review = inspect_review(directory)
        public = {k: review[k] for k in ("id", "digest", "status", "task", "rules", "construction")}
        public["behavior_verification"] = review["behavior_verification"]
        public["runtime_verification"] = review["runtime_verification"]
        public["runtime_obligations"] = review.get("runtime_obligations", {})
        public["basic_contract"] = review["basic_contract"]
        from embodied_studio.authoring.checks.task_qualification import require_qualified_review
        from embodied_studio.authoring.review.quality_issues import require_no_known_basic_defect

        try:
            require_qualified_review(review)
            require_no_known_basic_defect(directory.parent, review)
            public["qualification"] = {"status": "passed"}
        except ValueError as error:
            public["qualification"] = {"status": "pending", "reason": str(error)}
        public["policy_context"] = review.get("policy_context")
        saved = self.studio.project_directory(project) / "tasks" / review["task"]["id"] / review["task"]["version"]
        if saved.exists():
            from embodied_studio.tasks.packages.lifecycle.task_setting import saved_confirmation

            confirmation = saved_confirmation(saved) or {}
            public["status"] = (
                "saved_private" if confirmation.get("review_digest") == review["digest"] else "version_already_exists"
            )
            quality = confirmation.get("quality_review")
            if (
                public["status"] == "saved_private"
                and quality
                and quality.get("selected_review_id") == review["id"]
                and quality.get("selected_task_digest") == review["task"]["digest"]
            ):
                public["quality_review"] = quality
        else:
            from embodied_studio.authoring.review.task_quality import saved_quality_summary

            quality = saved_quality_summary(self.workspace(project), directory.parent, review)
            if quality is not None:
                public["quality_review"] = quality
        if include_source:
            from embodied_studio.tasks.execution_budget import task_definition

            public["execution_budget"] = task_definition(directory / "task")
            if review.get("task_input_revision"):
                from embodied_studio.tasks.packages.task_bundle import reviewed_task_input

                public["task_input_yaml"] = reviewed_task_input(directory).source_text
            public["source"] = {
                name[5:]: (directory / name).read_text()
                for name in review["files"]
                if name.startswith("task/")
                and Path(name).suffix in {".py", ".yml", ".yaml", ".json"}
                and not name.startswith("task/assets/")
            }
        return public


def _candidates(workspace):
    """Each scene candidate with an observation that still selects it."""
    candidates = []
    for path in sorted((workspace.root / "evidence").glob("native-*.json")):
        record = json.loads(path.read_text())
        observation_ready = (record.get("operation") in PROBERS and record.get("status") == "observed") or (
            record.get("operation") == "probe-reset" and record.get("status") == "reset_checked"
        )
        if observation_ready:
            try:
                scene_selection(workspace, record["arguments"]["candidate_id"], record["id"])
            except (OSError, ValueError, KeyError):
                continue
            candidates.append({"candidate_id": record["arguments"]["candidate_id"], "probe_id": record["id"]})
    return candidates
