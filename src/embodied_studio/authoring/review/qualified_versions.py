"""Host-owned rollback snapshots; authoring never writes the qualified copy."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from uuid import uuid4

from embodied_studio.authoring.checks.task_qualification import require_qualified_review
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import file_hash, inventory
from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review, scene_selection


class QualifiedVersions:
    def __init__(self, workspace, directory, reviews):
        self.workspace = workspace
        self.directory, self.reviews = Path(directory), Path(reviews)
        if self.directory.resolve().is_relative_to(workspace.root.resolve()):
            raise ValueError("Qualified versions must be outside the author's writable workspace")
        self.directory.mkdir(parents=True, exist_ok=True)

    def check(self, result):
        review = inspect_review(self.reviews / result["task_review"]["id"])
        require_qualified_review(review)
        if review["digest"] != result["task_review"]["digest"]:
            raise ValueError("Returned review differs from the exact qualified version")
        if inventory(self.workspace.root / "runtime") != review["runtime_files"]:
            raise ValueError("Current draft differs from the qualified review")
        scene_selection(self.workspace, **result["task_selection"])
        return review

    def retain(self, result):
        review = self.check(result)
        version = uuid4().hex
        target = self.directory / version
        target.mkdir()
        try:
            # These are private recovery files, NOT the clean task distribution.
            # Copy bytes, not hard links to the mutable authoring draft. Retain
            # native source/measurement dependencies needed for ordinary save.
            def ignore_ephemeral(directory, names):
                return {".model-runtime"} & set(names)

            shutil.copytree(
                self.workspace.root,
                target / "workspace",
                symlinks=True,
                ignore=ignore_ephemeral,
            )
            self.check(result)
            if inventory(target / "workspace/runtime") != review["runtime_files"]:
                raise ValueError("Runtime changed while retaining the qualified version")
            write_json(target / "result.json", result)
            write_json(
                target / "binding.json",
                {
                    "review_id": review["id"],
                    "review_digest": review["digest"],
                    "runtime_files": review["runtime_files"],
                    "result_sha256": file_hash(target / "result.json"),
                },
            )
        except BaseException:
            # Failed snapshots cannot become the selected fallback.
            shutil.rmtree(target)
            raise
        return version

    def result(self, version):
        target = self.directory / version
        binding = json.loads((target / "binding.json").read_text())
        if file_hash(target / "result.json") != binding["result_sha256"]:
            raise ValueError("Qualified version result changed")
        if inventory(target / "workspace/runtime") != binding["runtime_files"]:
            raise ValueError("Qualified version runtime changed")
        review = inspect_review(self.reviews / binding["review_id"])
        require_qualified_review(review)
        if review["digest"] != binding["review_digest"]:
            raise ValueError("Qualified version review changed")
        result = json.loads((target / "result.json").read_text())
        # Public job results contain a compact review projection. Populate the
        # display contract from the verified immutable review, not that summary.
        # The retained result bytes and receipt remain unchanged.
        return {**result, "task_review": {**result["task_review"], "basic_contract": review["basic_contract"]}}

    def activate(self, version, *, preserve_attempt=False):
        """Restore only after owned author/model/native operations have drained.

        Keep rejected work in a separate attempt directory. The same model home
        is moved, never copied, so retained account-bound history is not reset.
        """
        result = self.result(version)
        source = self.directory / version / "workspace"
        current = self.workspace.root
        if not preserve_attempt:
            try:
                self.check(result)
                if all(inventory(current / area) == inventory(source / area) for area in ("authoring", "inputs")):
                    return result, None
            except (OSError, ValueError, KeyError):
                pass
        staging = current.parent / (".quality-restore-" + uuid4().hex)
        rejected = self.directory.parent / ("retained-attempt-" + uuid4().hex)
        shutil.copytree(source, staging, symlinks=True)
        # Keep the actual author chain, including failed attempts, readable from
        # the original context after returning to an earlier runtime version.
        for pattern in ("author-*-request.json", "author-*-result.json", "author-*-library"):
            for old in (current / "evidence").glob(pattern):
                destination = staging / "evidence" / old.name
                if destination.exists():
                    continue
                if old.is_dir():
                    shutil.copytree(old, destination)
                else:
                    shutil.copy2(old, destination)
        model_home = current / ".model-runtime"
        if model_home.is_symlink():
            shutil.rmtree(staging)
            raise ValueError("Model home must remain a real project directory")
        current.rename(rejected)
        try:
            if (rejected / ".model-runtime").exists():
                (rejected / ".model-runtime").rename(staging / ".model-runtime")
            staging.rename(current)
        except BaseException:
            if (staging / ".model-runtime").exists():
                (staging / ".model-runtime").rename(rejected / ".model-runtime")
            if not current.exists():
                rejected.rename(current)
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        self.workspace = SceneWorkspace.open(current)
        self.check(result)
        return result, str(rejected)

    def resume_pending(self, attempt):
        """A human answer may restore a retained UNQUALIFIED working attempt."""
        attempt = Path(attempt)
        if (
            attempt.parent != self.directory.parent
            or not attempt.name.startswith("retained-attempt-")
            or attempt.is_symlink()
        ):
            raise ValueError("Pending attempt must be retained by this exact quality cycle")
        SceneWorkspace.open(attempt)
        current = self.workspace.root
        saved = self.directory.parent / ("returned-version-" + uuid4().hex)
        current.rename(saved)
        try:
            if (saved / ".model-runtime").exists():
                (saved / ".model-runtime").rename(attempt / ".model-runtime")
            attempt.rename(current)
        except BaseException:
            if (attempt / ".model-runtime").exists():
                (attempt / ".model-runtime").rename(saved / ".model-runtime")
            saved.rename(current)
            raise
        self.workspace = SceneWorkspace.open(current)
