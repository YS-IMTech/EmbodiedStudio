"""Studio's scene authoring: queue builds of a Task Input, prepare and save task reviews, and export bundles."""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tempfile
import threading

from embodied_studio.authoring.config import AuthoringConfig
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.models.token_accounting import construction_ledger
from embodied_studio.studio.backend.artifacts import authoring_artifacts
from embodied_studio.studio.backend.state import project_operation
from embodied_studio.tasks.core import inspect_task, inventory
from embodied_studio.tasks.packages.lifecycle.task_setting import (
    CONFIRM_REVIEW_MESSAGE,
    confirm_task,
    prepare_review,
    scene_selection,
)


class AuthoringService:
    def __init__(self, studio, config):
        self.studio = studio
        self.config = AuthoringConfig(**config)
        self.lock = threading.RLock()

    @project_operation
    def workspace(self, project):
        parent = self.studio.project_directory(project)
        with self.lock:
            parent.mkdir(parents=True, exist_ok=True)
            directory = parent / "scene"
            return SceneWorkspace.open(directory) if directory.exists() else SceneWorkspace.create(directory)

    def models(self, connection=None, provider=None, model=None, effort=None):
        """The connection's catalogue of the families authoring runs; with ``model``, verify it once.

        Each family runs on its own runtime (GPT on Codex, Claude on the Claude Agent SDK), so every
        model of those families the connection lists is offered, each with its status.
        """
        from embodied_studio.models.agents.registry import family_runtimes, runtime_names
        from embodied_studio.models.service.catalog import capabilities, connection_capabilities

        config = self.config.with_selection(connection=connection, provider=provider) if connection else self.config
        workspace = self.studio.directory / "authoring-model-catalog"
        if model is not None:
            if not isinstance(effort, str) or not effort:
                raise ValueError("Choose the Thinking effort to verify")
            # The model's family selects the runtime whose client verifies it.
            settings = config.with_selection(model=model, effort=effort).with_model_runtime().catalog_settings()
            result = connection_capabilities(
                settings.get("connection"),
                provider=settings.get("provider"),
                settings=settings,
                workspace=workspace,
                model=model,
                effort=effort,
                verify=True,
            )
        else:
            result = capabilities(config.catalog_settings(), workspace)
        families = family_runtimes()
        rows = [row for row in result["models"] if row["model_family"] in families]
        if model is None and result["models"] and not rows:
            raise ValueError(
                f"This connection lists no model of a family Build runs ({runtime_names()}). Choose another connection."
            )
        return {**result, "models": rows}

    @project_operation
    def queue(self, project, body):
        """Queue a build of a Task Input, or the continuation of a retained authoring run."""
        self._checked_body(body)
        workspace = self.workspace(project)
        resume = body.get("resume")
        previous, previous_result = self._previous_run(workspace, resume)
        active_draft = self.studio.lifecycle.state(project).get("active_draft")
        fresh_portable_edit, selected_input, task_request, prompt = self._task_input(
            project, workspace, active_draft, body, previous
        )
        config = self._bound_models(body, previous)
        from embodied_studio.tasks.task_request import request_references

        selected = request_references(workspace, task_request)
        request = {
            "prompt": prompt if prompt is not None else task_request.author_prompt(),
            "images": selected["images"],
            "references": selected,
            "resume": resume,
            "config": asdict(config),
        }
        options, new_scene_edit = self._review_options(
            project, workspace, body, active_draft, task_request, previous, previous_result
        )
        request.update(options)
        owners = self._restored_session(project, workspace, active_draft, request, previous)
        request["task_request"] = selected_input
        request["original_task_prompt"] = task_request.author_prompt()
        editing_task_setting = bool(
            prompt
            and resume
            and active_draft
            and active_draft.get("portable_task_input")
            and body.get("task_selection") is not None
        )
        if fresh_portable_edit or (new_scene_edit and prompt) or editing_task_setting:
            request["revise_task_input"] = True
            request["original_task_prompt"] += (
                "\n\nLatest user edit (takes precedence over conflicting original task text):\n" + prompt
            )
        elif resume and prompt and owners and owners[0]["request"].get("revise_task_input"):
            request["revise_task_input"] = True
            request["original_task_prompt"] = (
                owners[0]["request"]["original_task_prompt"] + "\n\nUser clarification:\n" + prompt
            )
        self._task_selection(workspace, body, request, active_draft, previous)
        request = _route_task_edit(self.studio.store, project, body, request)
        return self.studio.store.submit(project, "authoring", request)

    @staticmethod
    def _checked_body(body):
        if not isinstance(body, dict) or set(body) - {
            "prompt",
            "resume",
            "model",
            "effort",
            "critic_model",
            "critic_effort",
            "connection",
            "provider",
            "task_selection",
            "task_request",
            "appearance_refinement",
            "quality_review",
            "workflow",
        }:
            raise ValueError("Provide a Task Input or continue its retained conversation")

    def _task_input(self, project, workspace, active, body, previous):
        """Whether this edits an imported portable task, the Task Input it builds from, and the user's prompt."""
        from embodied_studio.tasks.task_request import construction_input

        resume = body.get("resume")
        fresh_portable_edit = bool(
            active
            and active.get("portable_task_input")
            and not resume
            and "prompt" in body
            and body.get("task_selection", False) is None
        )
        input_selection = body.get("task_request")
        if fresh_portable_edit:
            if input_selection is not None:
                raise ValueError("Use the validated input retained with the editable Full bundle")
            input_selection = json.loads((workspace.root / "inputs/instruction-selection.json").read_text())[
                "selection"
            ]
        selected_input, task_request = construction_input(workspace, input_selection, previous=previous)
        prompt = body.get("prompt")
        if prompt is not None and (
            not (resume or fresh_portable_edit) or not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 20000
        ):
            raise ValueError("Use a Task Input for new builds; prompt text is for continuing its conversation")
        if active and (workspace.root / "runtime/task.json").exists():
            draft = json.loads((workspace.root / "runtime/task.json").read_text())
            if (self.studio.project_directory(project) / "tasks" / draft["id"] / draft["version"]).exists():
                raise ValueError("This version is already saved. Choose Edit from this version to create a new draft")
        return fresh_portable_edit, selected_input, task_request, prompt

    def _bound_models(self, body, previous):
        """The build's configuration, its models bound to the connection's route and verified."""
        if previous:
            original = {k: previous[k] for k in ("connection", "provider") if previous.get(k) is not None}
            if "connection" in body and any(body.get(k, v) != v for k, v in original.items()):
                raise ValueError("Continue with the original build connection")
            # The build's model and effort carry over unless chosen again; its runtime holds the conversation.
            carried = {k: previous[k] for k in ("model", "effort") if previous.get(k) is not None}
            body = {**original, **carried, **body}
        config = (
            self.studio.environment.authoring_config(self.config)
            .with_selection(
                **{
                    key: body[key]
                    for key in ("model", "effort", "critic_model", "critic_effort", "connection", "provider")
                    if key in body
                }
            )
            .with_model_runtime()
        )
        from embodied_studio.models.agents.registry import bind_agent_model
        from embodied_studio.models.service.catalog import is_verified, validate_selection

        catalog = (self.models(config.connection, config.provider) if config.connection else self.models())["models"]
        route = {"connection": config.connection, "provider": config.provider}
        model, critic = bind_agent_model(config.model, **route), bind_agent_model(config.critic_model, **route)
        validate_selection(catalog, model, config.effort)
        validate_selection(catalog, critic, config.critic_effort)
        for chosen, chosen_effort in dict.fromkeys(((model, config.effort), (critic, config.critic_effort))):
            row = next((item for item in catalog if item["model"] == chosen), None)
            # The first build with a model and Thinking level, or with a new client release, qualifies them.
            if row is not None and row.get("validation_status") is not None and not is_verified(row, chosen_effort):
                self.models(config.connection, config.provider, model=chosen, effort=chosen_effort)
        # The job runs exactly the native models validated on this connection's route.
        return config.with_selection(model=model, **({"critic_model": critic} if config.critics.get("model") else {}))

    @staticmethod
    def _previous_run(workspace, resume):
        """The retained request and result of the authoring run that ``resume`` continues."""
        if resume is None:
            return {}, {}
        if not isinstance(resume, str) or not re.fullmatch(r"[a-f0-9]{32}", resume):
            raise ValueError("Select an authoring run in this project")
        if not (workspace.root / "evidence" / f"author-{resume}-result.json").is_file():
            raise ValueError("No retained authoring run to continue")
        return (
            json.loads((workspace.root / "evidence" / f"author-{resume}-request.json").read_text()),
            json.loads((workspace.root / "evidence" / f"author-{resume}-result.json").read_text()),
        )

    def _review_options(self, project, workspace, body, active, task_request, previous, previous_result):
        """The quality review, workflow and appearance settings of the build, and whether it starts a scene edit."""
        from embodied_studio.authoring.review.quality_budget import QualityOptions

        resume = body.get("resume")
        options = {"quality_review": QualityOptions.parse(body.get("quality_review")).document()}
        from embodied_studio.authoring.workflow import WorkflowOptions

        inherited_workflow = previous.get("workflow") if resume else None
        options["workflow"] = WorkflowOptions.parse(body.get("workflow", inherited_workflow)).document()
        if resume and inherited_workflow is not None and options["workflow"] != inherited_workflow:
            raise ValueError("Resume must preserve the original workflow options")
        if resume:
            from embodied_studio.authoring.review.task_quality import pending_cycle

            reviews = self.studio.project_directory(project) / "reviews"
            cycle = pending_cycle(workspace, reviews, resume)
            if cycle is not None:
                options["quality_cycle"] = cycle
                state = json.loads((reviews / ".quality" / cycle / "state.json").read_text())
                options["quality_review"] = state["options"]
        new_scene_edit = bool((resume or active) and "task_selection" in body and body["task_selection"] is None)
        if new_scene_edit and previous_result.get("status") == "needs_user":
            raise ValueError("Answer the pending question before starting a new scene edit")
        new_standard_build = not resume
        if "appearance_refinement" in body and not (new_scene_edit or new_standard_build):
            raise ValueError("Change appearance settings when submitting a new scene edit")
        from embodied_studio.authoring.construction.appearance.appearance import resolve_refinement

        effective = resolve_refinement(
            previous if resume else None,
            task_request.appearance_options,
            body.get("appearance_refinement"),
            new_scene_edit=new_scene_edit or new_standard_build,
        )
        if effective is not None:
            options["appearance_refinement"] = effective
        if new_scene_edit and resume:
            options["new_scene_edit"] = True
        return options, new_scene_edit

    def _restored_session(self, project, workspace, imported_draft, request, previous):
        """Bind the build to the imported task it edits; returns the jobs that own the continued run."""
        # Imported versions deliberately start fresh model sessions. The fixed
        # parent and checked scene remain available without restoring old auth.
        resume = request["resume"]
        parent = imported_draft and f"{imported_draft['task_id']}@{imported_draft['parent_version']}"
        owners = []
        if resume:
            # Imported-task provenance belongs to the host job, not the model's
            # raw author request. Cancellation can retain only ledger ownership.
            jobs = [job for job in self.studio.store.list_jobs(project) if job["kind"] == "authoring"]
            owners = [job for job in jobs if (job.get("result") or {}).get("id") == resume]
            if not owners:
                owner_ids = {row.get("job_id") for row in construction_ledger(workspace).rows(author_run_id=resume)}
                owners = [job for job in jobs if job["id"] in owner_ids]
            origins = {job["request"]["restored_task"] for job in owners if job["request"].get("restored_task")}
            if len(origins) > 1:
                raise ValueError("Cannot identify one original imported task for this authoring run")
            if origins:
                origin = origins.pop()
                if not imported_draft or parent != origin:
                    raise ValueError("Continue within the original imported task draft")
                request["restored_task"] = origin
            elif imported_draft and previous.get("scene_revision"):
                raise ValueError("Cannot identify the imported task that owns this authoring run")
        if imported_draft and not resume:
            request["restored_task"] = parent
            request["prompt"] = (
                f"Continue editing the recovered task {imported_draft['task_id']} "
                f"at new draft version {imported_draft['version']}. "
                "Read recovery.json and runtime/rules.json, keep original requirements except for the user's "
                "explicit changes below. Inputs and Blender sources are retained. Do not overwrite or copy a "
                "fixed version, or claim imported checks validate modified content.\n\n" + request["prompt"]
            )
        return owners

    @staticmethod
    def _task_selection(workspace, body, request, imported_draft, previous):
        """The scene candidate the build selects and the scene revision it continues from."""
        resume = request["resume"]
        selection = body.get("task_selection", previous.get("task_selection"))
        revision = previous.get("scene_revision")
        if imported_draft and not resume:
            revision = imported_draft["recovery"].get("selection")
        if "task_selection" in body and selection is None:
            # A new scene edit uses the current selection as its baseline. A
            # question answer preserves both the phase and any in-progress edit.
            revision = previous.get("task_selection") or revision
        if revision is not None:
            request["scene_revision"] = revision
        if selection is not None:
            scene_selection(workspace, **_scene_choice(selection))
            request["task_selection"] = selection

    @project_operation
    def queue_package(self, project, body):
        """Submit the same input package from Python, CLI or the Studio route."""
        from embodied_studio.tasks.task_request import (
            ARCHIVE_SIZE_MESSAGE,
            MAX_ARCHIVE_BYTES,
            check_archive_size,
            import_task_archive,
            import_task_request,
        )

        if (
            not isinstance(body, dict)
            or set(body)
            - {
                "source",
                "archive",
                "model",
                "effort",
                "critic_model",
                "critic_effort",
                "appearance_refinement",
                "quality_review",
                "workflow",
                "connection",
                "provider",
            }
            or len(set(body) & {"source", "archive"}) != 1
        ):
            raise ValueError("Provide a server-side source or a base64 task ZIP, and optional model/effort")
        if "appearance_refinement" in body:
            from embodied_studio.authoring.construction.appearance.appearance import AppearanceOptions

            AppearanceOptions.parse(body["appearance_refinement"])
        from embodied_studio.authoring.review.quality_budget import QualityOptions

        QualityOptions.parse(body.get("quality_review"))
        from embodied_studio.authoring.workflow import WorkflowOptions

        WorkflowOptions.parse(body.get("workflow"))
        workspace = self.workspace(project)
        if "archive" in body:
            encoded = body["archive"]
            if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_ARCHIVE_BYTES + 2) // 3):
                raise ValueError(ARCHIVE_SIZE_MESSAGE)
            receipt = import_task_archive(workspace, base64.b64decode(encoded, validate=True))
        else:
            if not isinstance(body["source"], str) or not Path(body["source"]).is_absolute():
                raise ValueError("Task package source must be an absolute path on the Studio server")
            path = Path(body["source"])
            if path.suffix.lower() == ".zip":
                check_archive_size(path)
                receipt = import_task_archive(workspace, path.read_bytes())
            else:
                receipt = import_task_request(workspace, path)
        return self.queue(
            project,
            {
                "task_request": {"id": receipt["id"], "digest": receipt["request"]["digest"]},
                **{
                    key: body[key]
                    for key in (
                        "model",
                        "effort",
                        "critic_model",
                        "critic_effort",
                        "quality_review",
                        "workflow",
                        "connection",
                        "provider",
                        "appearance_refinement",
                    )
                    if key in body
                },
            },
        )

    @project_operation
    def prepare_task(self, project, selection):
        _scene_choice(selection)
        active = self.studio.lifecycle.state(project).get("active_draft") or {}
        if active.get("portable_task_input"):
            for job in self.studio.store.list_jobs(project):
                result = job.get("result") or {}
                review = result.get("task_review")
                if (
                    job["created_at"] >= active["created_at"]
                    and job["state"] == "succeeded"
                    and job["request"].get("revise_task_input")
                    and result.get("status") == "ready_for_review"
                    and result.get("task_selection") == selection
                    and review
                ):
                    return self.studio.task_reviews.review(project, review["id"])
            raise ValueError("Complete the edit and its revised Task Input before preparing review")
        parent = self.studio.project_directory(project)
        review = prepare_review(self.workspace(project), **selection, reviews=parent / "reviews")
        return self.studio.task_reviews.review(project, review["id"])

    @project_operation
    def save_task(self, project, body):
        if (
            not isinstance(body, dict)
            or set(body) != {"review_id", "digest", "confirm_rules"}
            or body["confirm_rules"] is not True
        ):
            raise ValueError("Explicitly confirm the displayed rules and task content")
        review = self.studio.task_reviews.review(project, body["review_id"], include_source=False)
        if body["digest"] != review["digest"]:
            raise ValueError(CONFIRM_REVIEW_MESSAGE)
        parent = self.studio.project_directory(project)
        destination = parent / "tasks" / review["task"]["id"] / review["task"]["version"]
        if review["qualification"]["status"] != "passed":
            raise ValueError(review["qualification"]["reason"])
        if review["status"] == "saved_private":
            return inspect_task(destination)
        if destination.exists():
            raise ValueError("This version already has different content. Continue editing as a new version")
        if self.studio.lifecycle.state(project).get("active_draft"):
            if (
                review["runtime_verification"].get("report", {}).get("status") != "passed"
                or review["behavior_verification"].get("report", {}).get("status") != "passed"
            ):
                raise ValueError("Run fresh scoring tests and native loading checks for this new draft before saving")
        return confirm_task(self.workspace(project), parent / "reviews" / review["id"], body["digest"], destination)

    def shared_asset_root(self, explicit=None):
        if explicit is not None:
            if not isinstance(explicit, str) or not Path(explicit).is_absolute():
                raise ValueError("Select an absolute shared-assets directory")
            return Path(explicit)
        roots = {
            Path(config.assets_root).resolve() for _, config in self.studio.profiles.values() if config.assets_root
        }
        if len(roots) == 1:
            return roots.pop()
        if len(roots) > 1:
            raise ValueError(
                "Profiles use different asset directories; use one assets root for all profiles"
                " (CLI export also accepts --assets-root)"
            )
        shared = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT")
        return Path(shared) if shared else None

    @project_operation
    def task_bundle(self, project, review_id, *, create=False, assets_root=None, for_edit=False):
        from embodied_studio.tasks.packages.task_bundle import export_task_bundle, inspect_bundle

        review = self.studio.task_reviews.review(project, review_id, include_source=False)
        if review["status"] != "saved_private":
            raise ValueError("Confirm and save the exact review before exporting it")
        parent = self.studio.project_directory(project)
        review_directory = parent / "reviews" / review["id"]
        path = parent / "bundles" / f"{review['id']}.zip"
        task = parent / "tasks" / review["task"]["id"] / review["task"]["version"]
        if not for_edit and review["qualification"]["status"] != "passed":
            raise ValueError(review["qualification"]["reason"])
        if create and not path.exists():
            imported_assets = parent / "resources"
            export_task_bundle(
                self.workspace(project),
                review_directory,
                task,
                path,
                shared_root=(
                    imported_assets
                    if imported_assets.is_dir() and assets_root is None
                    else self.shared_asset_root(assets_root)
                ),
            )
        inspect_bundle(path)
        from embodied_studio.tasks.packages.package_input import resolve_task_input
        from embodied_studio.tasks.packages.public_payload import stage_public_task

        with tempfile.TemporaryDirectory(prefix=".verify-export-", dir=parent) as temporary:
            stage_public_task(task, Path(temporary) / "task")
            resolved = resolve_task_input(path, cache=parent / "bundle-cache")
            if inventory(Path(temporary) / "task") != inventory(Path(resolved["package"])):
                raise ValueError("Export does not match the saved task")
        return path

    def bundle(self, project, review_id, profile="full", **options):
        """The saved review's Full or Runtime ZIP."""
        if profile not in ("full", "runtime"):
            raise ValueError("Select Full or Runtime export")
        export = self.runtime_bundle if profile == "runtime" else self.task_bundle
        return export(project, review_id, **options)

    @project_operation
    def runtime_bundle(self, project, review_id, *, create=False, assets_root=None):
        from embodied_studio.tasks.packages.package_input import pack_runtime, resolve_task_input

        full = self.task_bundle(project, review_id, create=create, assets_root=assets_root)
        path = full.with_name(full.stem + "-runtime.zip")
        cache = full.parent.parent / "bundle-cache"
        if create and not path.exists():
            with tempfile.TemporaryDirectory(prefix=".runtime-export-", dir=full.parent) as temporary:
                staged = Path(temporary) / path.name
                pack_runtime(full, staged, cache=cache)
                staged.rename(path)
        expected = resolve_task_input(full, cache=cache)
        actual = resolve_task_input(path, cache=cache)
        if inventory(Path(actual["package"])) != inventory(Path(expected["package"])):
            raise ValueError("Runtime export does not match the saved Full ZIP")
        return path

    @project_operation
    def export_task(self, project, body):
        if not isinstance(body, dict) or "review_id" not in body or set(body) - {"review_id", "assets_root", "profile"}:
            raise ValueError("Select the saved review")
        review = self.studio.task_reviews.review(project, body["review_id"], include_source=False)
        profile = body.get("profile", "full")
        path = self.bundle(project, review["id"], profile, create=True, assets_root=body.get("assets_root"))
        suffix = "&profile=runtime" if profile == "runtime" else ""
        return {
            "bytes": path.stat().st_size,
            "url": f"/api/projects/{project}/task-bundle?review={review['id']}{suffix}",
        }

    def artifacts(self, job):
        from embodied_studio.studio.backend.tasks.draft_view import retained_artifacts

        return retained_artifacts(self, job, authoring_artifacts(self, job))


def _scene_choice(selection):
    """The scene candidate and physical observation a build or review selects, checked for shape."""
    if not isinstance(selection, dict) or set(selection) != {"candidate_id", "probe_id"}:
        raise ValueError("Select a scene candidate and its physical observation")
    return selection


def _route_task_edit(store, project, body, request):
    """Route a task edit relative to the current scene revision.

    A completed scene edit is consumed; every unfinished scene guard is kept.
    """
    if not request.get("scene_revision"):
        return request

    result = dict(request)
    scene_edit = "task_selection" in body and body["task_selection"] is None
    resume = request.get("resume")
    if not scene_edit and request.get("restored_task") and not resume and request.get("task_selection") is not None:
        # A recovered scene is the input to Step 2, not a request to change it.
        result.pop("scene_revision")
        return result

    if resume:
        # Author result files precede host checks. Only a successful host result
        # proves that the previous scene revision reached a checked task review.
        latest = next(
            (job for job in store.list_jobs(project) if (job.get("result") or {}).get("id") == resume),
            None,
        )
        completed = (latest or {}).get("result") or {}
        if (
            latest
            and latest["state"] == "succeeded"
            and completed.get("status") == "ready_for_review"
            and (completed.get("scene_revision") or {}).get("status") == "applied_to_review"
        ):
            if scene_edit:
                # A further Step 1 edit must change the latest checked scene.
                selection = completed.get("task_selection")
                if selection:
                    result["scene_revision"] = selection
            else:
                result.pop("scene_revision")
    return result
