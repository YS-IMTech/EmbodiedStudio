"""Permanent cleanup of positively owned Studio data; never a recycle bin."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat

from embodied_studio.evaluation.evaluation import EvaluationConfig
from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_backend
from embodied_studio.models.connection_discovery import aws_files
from embodied_studio.models.connections import ConnectionStore
from embodied_studio.studio.backend.state import ACTIVE_STATES, StateError
from embodied_studio.studio.workers.evaluation import RESULT_DIRECTORIES
from embodied_studio.studio.workers.supervisor import SupervisorError, has_quiescence_evidence, quiescent_worker_lock
from embodied_studio.tasks.core import content_hash


class DeletionError(StateError):
    def __init__(self, message, code="deletion_blocked"):
        super().__init__(message)
        self.code = code


def _inside(path, parent):
    return path == parent or path.is_relative_to(parent)


def _paths(value):
    """Only absolute filesystem references; never treat text or URLs as paths."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _paths(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _paths(item)
    elif isinstance(value, str) and value.startswith("/") and "\x00" not in value:
        yield Path(value)


def _check_parents(path):
    for parent in reversed(path.parents):
        if parent.is_symlink():
            raise DeletionError(f"Move data off the linked directory before deleting: {parent}")
    if path.exists() and path.is_dir() and not path.is_symlink():
        for root, dirs, _ in os.walk(path, followlinks=False):
            for name in dirs:
                child = Path(root) / name
                if not child.is_symlink() and os.path.ismount(child):
                    raise DeletionError(f"Unmount the nested filesystem before deleting: {child}")
        if os.path.ismount(path):
            raise DeletionError(f"Unmount the filesystem before deleting: {path}")


def _remove(path):
    """Pin ancestors with O_NOFOLLOW; rmtree's fd walker never follows links."""
    if not shutil.rmtree.avoids_symlink_attacks:
        raise DeletionError("Safe permanent deletion requires a POSIX filesystem.")
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                return
            os.close(fd)
            fd = next_fd
        try:
            mode = os.stat(path.name, dir_fd=fd, follow_symlinks=False).st_mode
        except FileNotFoundError:
            return
        if stat.S_ISDIR(mode):
            shutil.rmtree(path.name, dir_fd=fd)
        else:
            os.unlink(path.name, dir_fd=fd)
    finally:
        os.close(fd)


class ProjectDeletion:
    def __init__(self, studio):
        self.studio = studio

    def _plan(self, identity):
        if not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise DeletionError("Invalid project identity")
        studio = self.studio

        def records():
            project, all_jobs, events = studio.store.deletion_records(identity, include_other_results=True)
            jobs = [job for job in all_jobs if job["project_id"] == identity]
            if any(job["state"] in ACTIVE_STATES for job in jobs):
                raise DeletionError("Stop all queued or running jobs before deleting this project.", "active_jobs")
            return project, all_jobs, events, jobs

        project, all_jobs, events, jobs = records()
        if not has_quiescence_evidence(jobs, events):
            try:
                with quiescent_worker_lock(studio.store):
                    pass
            except SupervisorError as error:
                raise DeletionError(
                    "This project's interrupted execution has no verified cleanup record. "
                    "Let current work finish, then restart Studio to verify that the previous "
                    "worker and its children have exited, and refresh the deletion details.",
                    "execution_cleanup_required",
                ) from error
            project, all_jobs, events, jobs = records()
            if not has_quiescence_evidence(jobs, events):
                raise DeletionError("Execution cleanup could not be verified.", "execution_cleanup_required")
        starts = {}
        for event in events:
            if event["kind"] == "progress.evaluation_started":
                starts.setdefault(event["job_id"], []).append(event["details"])
        retained = studio.store.project_deletion(identity)
        if retained:
            plan = retained
            for job in jobs:
                if job["kind"] == "evaluation":
                    pending = {
                        Path(path) / "_result.json"
                        for path in plan["result_directories"]
                        if Path(path).name == job["id"]
                    }
                    self._owned_results(job, starts, retained_paths=pending)
        else:
            plan = self._build_plan(project, jobs, starts)
        self._validate(plan, all_jobs, starts)
        return plan

    @staticmethod
    def _validate_result_path(job, result):
        root, path = Path(job["request"]["config"]["results_root"]), Path(result)
        if not root.is_absolute() or ".." in root.parts:
            raise DeletionError("Invalid retained results root")
        if not path.is_absolute() or ".." in path.parts:
            raise DeletionError("Invalid recorded result path")
        if not path.is_relative_to(root):
            raise DeletionError("A recorded result is outside its configured output root.")
        # <benchmark>/<task>/<environment>/<seed>/<run id>/_result.json
        parts = path.relative_to(root).parts
        if len(parts) != 6 or parts[-2:] != (job["id"], "_result.json"):
            raise DeletionError(f"Result path does not match this run: {path}")

    def _result_records(self, job, starts):
        """Read worker-recorded paths without reconstructing benchmark names."""
        job_id = job["id"]
        receipt = self.studio.directory / "jobs" / job_id / RESULT_DIRECTORIES
        outcome = job["result"] or {}
        records = []
        try:
            for detail in starts.get(job_id, []):
                records.append((detail.get("run_id", job_id), detail["results"]))
            if "evaluations" in outcome:
                records.append(
                    (outcome.get("run_id", job_id), [item["result_file"] for item in outcome["evaluations"]])
                )
            from_database = bool(records)
            if receipt.exists() or receipt.is_symlink():
                if receipt.is_symlink() or not receipt.is_file():
                    raise ValueError("expected a regular receipt file")
                records.append((job_id, json.loads(receipt.read_text())))
            groups = []
            for owner, paths in records:
                if not isinstance(paths, list) or not all(
                    isinstance(path, str) and Path(path).is_absolute() and "\x00" not in path for path in paths
                ):
                    raise ValueError("invalid result path list")
                groups.append((owner, {Path(path) for path in paths}))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise DeletionError(f"Cannot verify output records for run {job_id}: {error}") from error
        return groups, from_database

    def _owned_results(self, job, starts, *, retained_paths=None):
        groups, from_database = self._result_records(job, starts)
        if retained_paths is not None:
            groups.append((job["id"], retained_paths))
        if not groups:
            return set()
        expected = groups[0][1]
        for owner, paths in groups:
            for path in paths:
                self._validate_result_path(job, path)
            if owner != job["id"] or paths != expected:
                disputed = ", ".join(map(str, sorted(paths ^ expected or paths)))
                raise DeletionError(f"Conflicting output records for run {job['id']}: {disputed}")
        for path in expected:
            directory = path.parent
            if not directory.exists() and not directory.is_symlink():
                continue
            manifest = directory / "experiment.json"
            if directory.is_symlink() or manifest.is_symlink():
                raise DeletionError(f"Cannot verify linked result directory or manifest: {directory}")
            if from_database and not manifest.exists():
                continue
            # A receipt precedes execution. By itself it cannot establish who
            # owns an existing directory. The runner writes its own plan there.
            try:
                if not manifest.is_file():
                    raise ValueError("missing regular experiment manifest")
                plan = json.loads(manifest.read_text())["plan"]
                if plan["run_id"] != job["id"] or Path(plan["result_file"]) != path:
                    raise ValueError("run ID or result path differs")
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise DeletionError(f"Cannot verify result ownership at {directory}: {error}") from error
        return {str(path.parent) for path in expected}

    def _build_plan(self, project, jobs, starts):
        studio = self.studio
        directories = {str(studio.directory / "projects" / project["id"])}
        result_dirs = set()
        for job in jobs:
            if not re.fullmatch(r"[a-f0-9]{32}", job["id"]):
                raise DeletionError("Invalid retained job identity")
            directories.add(str(studio.directory / "jobs" / job["id"]))
            if job["kind"] != "evaluation":
                continue
            result_dirs.update(self._owned_results(job, starts))
        directories.update(result_dirs)
        return {
            "project": project,
            "jobs": [{"id": j["id"], "updated_at": j["updated_at"]} for j in jobs],
            "directories": sorted(directories),
            "result_directories": sorted(result_dirs),
        }

    def _validate(self, plan, all_jobs, starts):
        directories = self._validate_directories(plan, all_jobs)
        self._check_protected(directories, self._protected(plan["project"]["id"], all_jobs, starts))

    def _validate_directories(self, plan, all_jobs):
        """The plan's directories, each one owned by this project and outside source and metadata."""
        studio = self.studio
        identity = plan["project"]["id"]
        project_dir = studio.directory / "projects" / identity
        directories = [Path(value) for value in plan["directories"]]
        owned_jobs = {job["id"]: job for job in all_jobs if job["project_id"] == identity}
        results = set(plan["result_directories"])
        for path in directories:
            is_project = path == project_dir
            is_attempt = path.parent == studio.directory / "jobs" and path.name in owned_jobs
            is_result = str(path) in results and path.name in owned_jobs
            if not path.is_absolute() or ".." in path.parts or not (is_project or is_attempt or is_result):
                raise DeletionError("Invalid retained deletion plan")
            if is_result:
                job = owned_jobs[path.name]
                if job["kind"] != "evaluation":
                    raise DeletionError("Invalid retained result owner")
                self._validate_result_path(job, path / "_result.json")
            # Allow only the default output subtree inside source; configured
            # roots such as code/models never authorize source deletion.
            if _inside(path, studio.root) and not (
                is_project or is_attempt or (is_result and path.is_relative_to(studio.root / "results"))
            ):
                raise DeletionError("Results overlap the source checkout; move them before deleting.")
            if is_result and _inside(path, studio.directory):
                if not path.is_relative_to(studio.directory / "results"):
                    raise DeletionError("Results overlap Studio metadata; move them before deleting.")
            _check_parents(path)
        return directories

    def _protected(self, identity, all_jobs, starts):
        """Locations a deletion must neither touch nor contain, each with the reason it is kept."""
        studio = self.studio
        account = agent_backend(ACCOUNT_BACKEND)
        # What Studio itself reads: its database, the Codex sign-in, every model connection with its
        # per-connection client homes, and the AWS files of the Bedrock route. The Claude, agy, Kimi
        # and Grok homes are inside the project's own workspace and go with it.
        protected = [
            (studio.store.database, "Studio database"),
            (account.account_home(), f"{account.display_name} sign-in"),
            (ConnectionStore().root, "model connections"),
            *((path, "AWS credentials") for path in aws_files()),
        ]
        if os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT"):
            protected.append((Path(os.environ["EMBODIED_STUDIO_ASSETS_ROOT"]), "EMBODIED_STUDIO_ASSETS_ROOT"))
        for _, config in studio.profiles.values():
            data = asdict(config)
            # An output root is a parent, not a shared input.
            data.pop("results_root", None)
            protected.extend((path, "configured shared resource") for path in _paths(data))
        for project_id in {j["project_id"] for j in all_jobs} - {identity}:
            reserved = studio.store.project_deletion(project_id)
            if reserved:
                protected.extend(
                    (Path(path), "another project's pending deletion") for path in reserved["result_directories"]
                )
        for job in all_jobs:
            data = job["request"]
            if job["kind"] == "evaluation":
                # An evaluation record names places in the state folder relative to it.
                data = {**data, "config": EvaluationConfig.record_paths(data.get("config", {}), studio.directory)}
            if job["project_id"] != identity:
                data = {**data, "config": {k: v for k, v in data.get("config", {}).items() if k != "results_root"}}
                protected.extend((path, "another project's task or resource") for path in _paths(data))
                if job["kind"] == "evaluation":
                    groups, _ = self._result_records(job, starts)
                    for path in {path for _, paths in groups for path in paths}:
                        protected.append((path.parent, "another project's recorded output"))
                        if path.is_symlink():
                            protected.append((path, "another project's linked result"))
            else:
                # A job must never own the shared weights, Python, or assets it used.
                config = data.get("config", {})
                agent = config.get("agent") if isinstance(config.get("agent"), dict) else {}
                protected.extend(
                    (path, "shared model or environment")
                    for value in (
                        *(config.get(key) for key in ("assets_root", "sim_python", "blender_binary")),
                        agent.get("executable"),
                    )
                    for path in _paths(value)
                )
        # The local task catalog lives in Studio's state directory; registering a task creates it.
        if studio.catalog.exists():
            protected.extend(
                (path, f"catalog {studio.catalog.name}") for path in _paths(json.loads(studio.catalog.read_text()))
            )
        # Other private projects may contain symlinks to this project's data.
        parent = studio.directory / "projects"
        if parent.exists():
            for other in parent.iterdir():
                if other.name == identity:
                    continue
                if other.is_symlink():
                    protected.append((other.resolve(), "another project's linked resource"))
                    continue
                for root, dirs, files in os.walk(other, followlinks=False):
                    for name in dirs + files:
                        path = Path(root) / name
                        if path.is_symlink():
                            protected.append((path.resolve(), "another project's linked resource"))
        return protected

    @staticmethod
    def _check_protected(directories, protected):
        for target, label in protected:
            target = target.resolve()
            for directory in directories:
                # Deleting a leaf symlink removes only the link, not its target.
                if not directory.is_symlink() and (_inside(target, directory) or _inside(directory, target)):
                    raise DeletionError(
                        f"Files are still referenced by {label}: {target}. "
                        "Copy them to an independent location and update the reference before deleting.",
                        "shared_reference",
                    )

    def preview(self, identity):
        with self.studio.store.project_access():
            plan = self._plan(identity)
            return {
                "project": plan["project"],
                "job_count": len(plan["jobs"]),
                "result_count": len(plan["result_directories"]),
                "directories": plan["directories"],
                "token": content_hash(plan),
                "incomplete": self.studio.store.project_deletion(identity) is not None,
            }

    def delete(self, identity, body):
        if (
            not isinstance(body, dict)
            or set(body) != {"confirm", "token"}
            or body["confirm"] != identity
            or not re.fullmatch(r"[a-f0-9]{64}", str(body["token"]))
        ):
            raise DeletionError("Confirm the project and its deletion preview before deleting.")
        with self.studio.store.project_access():
            if identity not in {p["id"] for p in self.studio.store.list_projects()}:
                return {"deleted": True, "already_deleted": True, "project_id": identity}
            preview = self.preview(identity)
            if body["token"] != preview["token"]:
                raise DeletionError("The project changed. Review the deletion details again.", "project_changed")
            plan = self._plan(identity)
            self.studio.store.begin_project_deletion(identity, plan)
            try:
                for value in plan["directories"]:
                    _remove(Path(value))
                self.studio.store.finish_project_deletion(identity)
            except (OSError, sqlite3.Error) as error:
                raise DeletionError(
                    "Deletion is incomplete. Some files may already be removed. "
                    f"Check permissions and retry deletion: {getattr(error, 'filename', None) or value}",
                    "deletion_incomplete",
                ) from error
            return {"deleted": True, "project_id": identity}
