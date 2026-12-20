"""Project task imports, fixed-version lineage and review presentation."""

from __future__ import annotations

import base64
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from uuid import uuid4
import zipfile

from embodied_studio.json_files import write_json
from embodied_studio.studio.backend.state import MAX_TITLE_CHARS
from embodied_studio.task_api import DAMAGED_FULL_PACKAGE
from embodied_studio.tasks.core import file_hash, inspect_task, safe_path
from embodied_studio.tasks.packages.task_bundle import MAX_BYTES, inspect_bundle, restore_editable, unpack_bundle

CHUNK_BYTES = 2 * 1024**2


def version_key(version):
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"([0-9]+)", version))


def next_patch_version(versions):
    """The patch release after the highest major.minor.patch version, or None when there is none."""
    numeric = [tuple(map(int, v.split("."))) for v in versions if re.fullmatch(r"\d+\.\d+\.\d+", v)]
    if not numeric:
        return None
    major, minor, patch = max(numeric)
    return f"{major}.{minor}.{patch + 1}"


def group_reviews(reviews):
    """One content version, multiple retained checks; newest check always wins."""
    groups = {}
    for review in reviews:
        key = (review["task"]["id"], review["task"]["version"], review["task"]["digest"])
        groups.setdefault(key, []).append(review)
    result = []
    for checks in groups.values():
        checks.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
        primary = dict(checks[0])
        # A saved confirmation remains individually reachable even when a later check exists.
        primary["checks"] = [
            {k: r[k] for k in ("id", "created_at", "status", "behavior_verification", "runtime_verification")}
            for r in checks
        ]
        primary["check_count"] = len(checks)
        result.append(primary)
    result.sort(key=lambda r: (r["task"]["id"], version_key(r["task"]["version"]), r["created_at"]), reverse=True)
    identities = {}
    for r in result:
        identity = (r["task"]["id"], r["task"]["version"])
        identities[identity] = identities.get(identity, 0) + 1
    for r in result:
        r["version_conflict"] = identities[(r["task"]["id"], r["task"]["version"])] > 1
    return result


class TaskLifecycle:
    def __init__(self, studio):
        self.studio = studio
        self.uploads = studio.directory / "bundle-imports"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def upload_path(self, identity):
        if not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{32}", identity):
            raise ValueError("Invalid import session")
        return self.uploads / identity

    def start(self, body):
        if (
            not isinstance(body, dict)
            or set(body) != {"name", "size", "title"}
            or type(body["size"]) is not int
            or not 0 < body["size"] <= MAX_BYTES
        ):
            raise ValueError(f"Select a complete task ZIP under {MAX_BYTES // 1024**3} GiB and a project title")
        if any(
            not isinstance(body[k], str) or not 1 <= len(body[k].strip()) <= MAX_TITLE_CHARS for k in ("name", "title")
        ):
            raise ValueError(f"Provide a file name and project title up to {MAX_TITLE_CHARS} characters")
        identity = uuid4().hex
        path = self.upload_path(identity)
        path.mkdir()
        state = {**body, "id": identity, "offset": 0, "status": "uploading", "chunk_bytes": CHUNK_BYTES}
        (path / "archive.zip").touch()
        write_json(path / "state.json", state)
        return state

    def upload(self, identity, body=None):
        with self.lock, self.studio.store.project_access():
            path = self.upload_path(identity)
            state = json.loads((path / "state.json").read_text())
            if body is None:
                return state
            if set(body) != {"offset", "data"} or type(body["offset"]) is not int:
                raise ValueError("Provide chunk offset and base64 data")
            data = base64.b64decode(body["data"], validate=True)
            offset = body["offset"]
            if not 0 < len(data) <= CHUNK_BYTES or not 0 <= offset <= state["offset"]:
                raise ValueError("Invalid upload chunk; resume at the server offset")
            if offset + len(data) > state["size"]:
                raise ValueError("Upload exceeds declared archive size")
            with (path / "archive.zip").open("r+b") as stream:
                stream.seek(offset)
                if offset < state["offset"]:
                    if offset + len(data) > state["offset"] or stream.read(len(data)) != data:
                        raise ValueError("Retried chunk differs from retained bytes")
                    return state
                if state["status"] != "uploading":
                    raise ValueError("Import session is already complete")
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                stream.truncate(offset + len(data))
            state["offset"] += len(data)
            write_json(path / "state.json", state)
            return state

    def cancel(self, identity):
        with self.lock:
            path = self.upload_path(identity)
            state = json.loads((path / "state.json").read_text())
            if state.get("project"):
                raise ValueError("Imported project exists; use its project menu")
            shutil.rmtree(path)
            return {"status": "cancelled"}

    def finish(self, identity):
        with self.lock, self.studio.store.project_access():
            path = self.upload_path(identity)
            state = json.loads((path / "state.json").read_text())
            if state.get("project"):
                self.studio.project_directory(state["project"]["id"])
                return state
            if state["offset"] != state["size"]:
                raise ValueError("Upload is incomplete; select the same ZIP to resume")
            try:
                bundle = inspect_bundle(path / "archive.zip")
            except (zipfile.BadZipFile, KeyError, OSError) as error:
                raise ValueError(DAMAGED_FULL_PACKAGE) from error
            # Commit receipt precedes publication. Retry reuses the same project identity.
            project_id = state.get("project_id") or uuid4().hex
            state["project_id"] = project_id
            write_json(path / "state.json", state)
            directory = self.studio.directory / "projects" / project_id
            if not directory.exists():
                staging = Path(tempfile.mkdtemp(prefix=".import-", dir=self.uploads))
                try:
                    self._restore_editable_bundle(path / "archive.zip", staging, bundle)
                    directory.parent.mkdir(parents=True, exist_ok=True)
                    staging.rename(directory)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            project = self.studio.store.publish_project(state["title"], project_id)
            draft = json.loads((directory / "lifecycle.json").read_text())["active_draft"]
            state.update(
                status="imported",
                project=project,
                task=bundle["task"],
                draft={"id": draft["task_id"], "version": draft["version"]},
                compatibility=self.compatibility(directory / "scene/runtime"),
                editable_draft=True,
                native_qualified=False,
            )
            write_json(path / "state.json", state)
            return state

    def import_file(self, path, title):
        """Import a Full ZIP on this host into a new project, as Import Full ZIP does after its upload."""
        path = Path(path)
        state = self.start({"name": path.name, "size": path.stat().st_size, "title": title})
        upload = self.upload_path(state["id"])
        try:
            shutil.copyfile(path, upload / "archive.zip")
            write_json(upload / "state.json", {**state, "offset": state["size"]})
            return self.finish(state["id"])
        except BaseException:
            # Nothing resumes a local import: discard its upload, as Discard does in Studio.
            with suppress(ValueError, OSError):
                self.cancel(state["id"])
            raise

    @staticmethod
    def _restore_editable_bundle(archive, staging, bundle):
        """Load an unqualified Full draft without inventing a saved review."""
        from embodied_studio.authoring.workspace import SceneWorkspace
        from embodied_studio.task_api import DRAFT_FILE, import_task

        imported = import_task(archive, staging / "imported")
        workspace = SceneWorkspace.create(staging / "scene")
        shutil.copytree(staging / "imported/task", workspace.root / "runtime", dirs_exist_ok=True)
        from embodied_studio.tasks.input_binding import restore_task_input

        editable = safe_path(staging / "imported", imported["editable_directory"])
        has_input = restore_task_input(workspace, editable, bundle["task"]["id"])
        shutil.copytree(editable, workspace.root / "authoring", dirs_exist_ok=True)
        if (staging / "imported/resources").exists():
            shutil.move(staging / "imported/resources", staging / "resources")
        else:
            (staging / "resources").mkdir()
        (staging / "bundles").mkdir()
        shutil.copyfile(archive, staging / "bundles" / "imported.zip")
        marker = {
            key: value
            for key, value in imported.items()
            if key not in {"directory", "task", "assets_root", "code_executed"}
        }
        marker.update(
            task_directory="scene/runtime", assets_directory="resources", editable_directory="scene/authoring"
        )
        write_json(staging / DRAFT_FILE, marker)
        source_version = bundle["task"]["version"]
        next_version = next_patch_version([source_version]) or "0.1.0"
        runtime = workspace.root / "runtime/task.json"
        task = json.loads(runtime.read_text())
        task["version"] = next_version
        write_json(runtime, task)
        active = {
            "id": uuid4().hex,
            "task_id": bundle["task"]["id"],
            "version": next_version,
            "parent_version": source_version,
            "portable_task_input": has_input,
            "created_at": time.time(),
            "native_qualified": False,
            "recovery": {
                "scene_ready": False,
                "checks": "required_for_new_draft",
                "editable_project": {"entrypoint": imported["entrypoint"]},
            },
        }
        write_json(workspace.root / "recovery.json", active["recovery"])

        write_json(
            staging / "lifecycle.json",
            {
                "schema_version": 1,
                "imported_at": time.time(),
                "source_task": {"id": bundle["task"]["id"], "version": bundle["task"]["version"]},
                "active_draft": active,
                "editable_draft": True,
                "native_qualified": False,
            },
        )
        shutil.rmtree(staging / "imported")

    def compatibility(self, task):
        from embodied_studio.tasks.core import runtime_for_task

        try:
            runtime_for_task(task, self.studio.root)
            return {"runtime": "compatible", "detail": "Package format and contents are valid for this installation"}
        except (ValueError, OSError) as error:
            return {"runtime": "mismatch", "detail": str(error)}

    def state(self, project):
        from embodied_studio.tasks.packages.lifecycle.task_setting import saved_confirmation

        directory = self.studio.project_directory(project)
        path = directory / "lifecycle.json"
        data = json.loads(path.read_text()) if path.exists() else {"active_draft": None}
        versions = []
        for manifest_path in (directory / "tasks").glob("*/*/task.json"):
            task = inspect_task(manifest_path.parent)
            versions.append(
                {
                    **{k: task[k] for k in ("id", "version")},
                    "confirmation": saved_confirmation(manifest_path.parent),
                    "compatibility": self.compatibility(manifest_path.parent),
                }
            )
        versions.sort(key=lambda t: (t["id"], version_key(t["version"])), reverse=True)
        return {**data, "versions": versions}

    def begin_edit(self, project, body):
        with self.lock, self.studio.store.project_access():
            directory = self.studio.project_directory(project)
            if (
                not isinstance(body, dict)
                or set(body) != {"id", "version", "expected_draft"}
                or self.state(project).get("active_draft") != body["expected_draft"]
            ):
                raise ValueError("The draft changed. Refresh before starting another version")
            if self.studio.store.has_active_jobs(project):
                raise ValueError("Wait for active project runs before starting a new draft")
            task_path = self.studio.project_task(project, {k: body[k] for k in ("id", "version")})
            if not (task_path / "task.json").is_file():
                raise ValueError(
                    f"{body['id']} {body['version']} is not a saved version of this project: continue its open "
                    "draft, or begin a new edition from a saved version"
                )
            task = inspect_task(task_path)
            from embodied_studio.tasks.packages.lifecycle.task_setting import saved_confirmation

            confirmation = saved_confirmation(task_path)
            if confirmation is None:
                raise ValueError("Select a confirmed task before beginning a new edition")
            review_id = confirmation["review_id"]
            archive = self.studio.require_authoring().task_bundle(project, review_id, create=True, for_edit=True)
            versions = [p.parent.name for p in (directory / "tasks" / task["id"]).glob("*/task.json")]
            for review in (directory / "reviews").glob("*/review.json"):
                record = json.loads(review.read_text())
                if record["task"]["id"] == task["id"]:
                    versions.append(record["task"]["version"])
            next_version = next_patch_version(versions)
            if next_version is None:
                raise ValueError("Use a semantic version such as 0.1.0 for editable task versions")
            staging = Path(tempfile.mkdtemp(prefix=".edit-", dir=directory))
            try:
                unpack_bundle(archive, staging / "bundle")
                recovered = restore_editable(staging / "bundle", staging / "scene", next_version)
                existing = directory / "scene"
                history = directory / "draft-history" / uuid4().hex
                if existing.exists():
                    history.parent.mkdir(exist_ok=True)
                    existing.rename(history)
                try:
                    (staging / "scene").rename(existing)
                except BaseException:
                    if history.exists():
                        history.rename(existing)
                    raise
                active = {
                    "id": uuid4().hex,
                    "task_id": task["id"],
                    "version": next_version,
                    "parent_version": task["version"],
                    "portable_task_input": recovered.get("portable_task_input", False),
                    "created_at": time.time(),
                    "recovery": recovered,
                }
                state = self.state(project)
                state.pop("versions", None)
                if history.exists():
                    mapping = state.setdefault("job_workspaces", {})
                    _, all_jobs, _ = self.studio.store.deletion_records(project)
                    for job in all_jobs:
                        if job["project_id"] == project and job["kind"] == "authoring":
                            mapping.setdefault(job["id"], str(history.relative_to(directory)))
                state["active_draft"] = active
                write_json(directory / "lifecycle.json", state)
                return active
            finally:
                shutil.rmtree(staging)

    def scene_directory(self, project, review_id):
        from embodied_studio.authoring.tools.native import identity
        from embodied_studio.tasks.packages.lifecycle.task_setting import inspect_review

        directory = self.studio.project_directory(project) / "reviews" / identity(review_id)
        # Only reviewer-bound native snapshots, never arbitrary project files.
        inspect_review(directory, files=False)
        return directory / "evidence/task-runtime/output/_scene3d"

    def scene(self, project, review_id, name=None):
        directory = self.scene_directory(project, review_id)
        if name is None:
            return (
                [{"id": review_id, "url": f"/api/projects/{project}/review-scene/{review_id}/"}]
                if (directory / "scene.json").is_file()
                else []
            )
        from embodied_studio.simulation.scene_view import SNAPSHOT_FILES

        if not SNAPSHOT_FILES.fullmatch(name):
            raise ValueError("Invalid scene resource")
        path = safe_path(directory, name)
        if not path.is_file():
            raise FileNotFoundError(name)
        review = json.loads((directory.parents[3] / "review.json").read_text())
        expected = review["files"].get("evidence/task-runtime/output/_scene3d/" + name)
        if not expected or file_hash(path) != expected:
            raise ValueError("Retained scene preview changed")
        return path
