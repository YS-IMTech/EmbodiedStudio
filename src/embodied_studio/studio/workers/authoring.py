"""Run a queued scene build in the same persistent authoring session as the CLI, then record its public result."""

from __future__ import annotations

import json
from pathlib import Path

from embodied_studio.authoring.checks.checkers import CHECKERS, result_key
from embodied_studio.authoring.config import AuthoringConfig
from embodied_studio.authoring.construction.agent import author_scene
from embodied_studio.authoring.workflow import construction_deadline
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.json_files import write_json
from embodied_studio.models.agents.runtime import MESSAGE_COMPLETED, TOOL_COMPLETED, TOOL_STARTED
from embodied_studio.models.token_accounting import account_construction_job, construction_ledger
from embodied_studio.studio.workers.supervisor import JobOutcome
from embodied_studio.tasks.core import file_hash, safe_path


class AuthoringJob:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    @construction_deadline
    @account_construction_job
    async def __call__(self, job, context):
        request = job["request"]
        inputs = self._inputs(job)
        if isinstance(inputs, JobOutcome):
            return inputs
        workspace, config, images, attempt = inputs
        context.progress("authoring_started", {"model": config.model, "effort": config.effort})
        options = self._author_options(job, context, workspace, config, images)
        if request.get("quality_cycle") or request.get("task_selection") is not None:
            previous = (
                json.loads((workspace.root / "evidence" / f"author-{request['resume']}-result.json").read_text())
                if request.get("resume")
                else {
                    "id": None,
                    "status": "not_started",
                    "builds": [],
                    "native_operations": [],
                    "native_physics": "not_run",
                }
            )
            result = await self._complete_task_request(
                job,
                context,
                workspace,
                options,
                previous,
                request["prompt"],
                draft_prompt=request["prompt"],
                selection=request.get("task_selection"),
            )
        else:
            result = await author_scene(workspace, request["prompt"], **options)
        self._checked_scene_change(context, workspace, request, result)
        if (
            ("task_request" in request or request.get("restored_task"))
            and request.get("task_selection") is None
            and not request.get("quality_cycle")
            and result["status"] == "ready_for_review"
            and not context.cancel.is_set()
        ):
            result = await self._complete_task_request(
                job, context, workspace, options, result, request["original_task_prompt"]
            )
        self._applied_scene_change(context, workspace, request, result)
        public = self._public_result(context, workspace, result, job["id"])
        context.progress("authoring_result", public)
        write_json(attempt / "result.json", public)
        if context.cancel.is_set() or result["status"] == "stopped":
            return JobOutcome(
                "cancelled" if context.cancel.is_set() else "failed",
                public,
                None if context.cancel.is_set() else "Authoring time limit reached; progress retained",
            )
        if result["status"] not in {"turn_completed", "ready_for_review", "needs_user"}:
            if result.get("runtime_error"):
                return JobOutcome("failed", public, result["runtime_error"]["message"])
            if result.get("scene_revision", {}).get("error"):
                return JobOutcome("failed", public, result["scene_revision"]["error"])
            return JobOutcome("failed", public, "Authoring turn failed; inspect retained project evidence")
        return JobOutcome("succeeded", public)

    def _inputs(self, job):
        """The workspace, models, reference images and attempt folder, or the JobOutcome that refuses the job."""
        request = job["request"]
        workspace = SceneWorkspace.open(self.directory / "projects" / job["project_id"] / "scene")
        from embodied_studio.tasks.task_request import require_task_request

        try:
            require_task_request(workspace, request.get("task_request"))
        except (OSError, ValueError) as exc:
            return JobOutcome("failed", error=f"Task Input rejected before authoring: {exc}")
        config = AuthoringConfig(**request["config"])
        images = []
        for name, expected in request.get("references", {}).get("files", {}).items():
            if file_hash(safe_path(workspace.root / "inputs", name)) != expected:
                return JobOutcome("failed", error="Reference source, metadata or frame changed after submission")
        for name, expected in request["images"].items():
            path = safe_path(workspace.root / "inputs", name)
            if file_hash(path) != expected:
                return JobOutcome("failed", error="Reference image changed after submission")
            images.append(path)
        attempt = self.directory / "jobs" / job["id"]
        attempt.mkdir(parents=True, exist_ok=False)
        write_json(attempt / "authoring.json", request)
        return workspace, config, images, attempt

    @staticmethod
    def _author_options(job, context, workspace, config, images):
        """The scene author's options for this request; its events become job progress."""
        request = job["request"]

        def progress(event):
            method, params = event.get("method"), event.get("params", {})
            if method in {TOOL_STARTED, TOOL_COMPLETED}:
                context.progress("scene_tool", {"tool": params.get("tool"), "state": method.split("/")[1]})
            if method == MESSAGE_COMPLETED:
                context.progress("scene_message", {"text": params.get("text", "")})
            if method == "construction/continuing":
                context.progress("scene_continuing", event["params"])
            if method == "construction/artifacts":
                context.progress("authoring_artifacts", event["params"])

        options = dict(
            agent_executable=Path(config.executable),
            agent_runtime=config.backend,
            blender_binary=Path(config.blender_binary),
            timeout=config.timeout,
            build_timeout=config.build_timeout,
            model=config.model,
            effort=config.effort,
            critic_model=config.critic_model,
            critic_effort=config.critic_effort,
            image_paths=images,
            connection=config.connection,
            provider=config.provider,
            reference_records=request.get("references", {}).get("records", []),
            resume=request.get("resume"),
            native_settings=config.native_settings(),
            cancel=context.cancel,
            on_progress=progress,
            inherited_fds=context.inherited_fds,
            task_selection=request.get("task_selection"),
            task_request=request.get("task_request"),
            workflow=request.get("workflow"),
        )
        if request.get("revise_task_input"):
            folder = workspace.root / "task-input-revisions"
            folder.mkdir(exist_ok=True)
            options["task_input_revision"] = f"task-input-revisions/{job['id']}.yaml"
        if request.get("scene_revision"):
            options["scene_revision"] = request["scene_revision"]
            context.progress(
                "scene_revision_started",
                {
                    "previous_candidate_id": request["scene_revision"]["candidate_id"],
                    "text": (
                        "Checking the task draft against the revised scene."
                        if request.get("task_selection")
                        else "Scene editing reopened. The changed scene must pass review "
                        "before it replaces the task scene."
                    ),
                },
            )
        if "appearance_refinement" in request:
            options["appearance_refinement"] = request["appearance_refinement"]
        if request.get("new_scene_edit"):
            options["new_scene_edit"] = True
        return options

    async def _complete_task_request(
        self, job, context, workspace, options, previous, prompt, draft_prompt=None, selection=None
    ):
        """Check the task on top of a scene result inside the request's quality cycle."""
        from embodied_studio.authoring.review.task_quality import run_quality_cycle

        request = job["request"]
        return await run_quality_cycle(
            workspace,
            previous,
            author_options=options,
            prompt=prompt,
            draft_prompt=draft_prompt,
            selection=selection,
            reviews=self.directory / "projects" / job["project_id"] / "reviews",
            progress=context.progress,
            quality_review=request["quality_review"],
            cycle_id=request.get("quality_cycle", job["id"]),
        )

    @staticmethod
    def _checked_scene_change(context, workspace, request, result):
        """Compare a reopened scene's new delivery with the task scene it would replace."""
        if (
            not request.get("quality_cycle")
            and request.get("scene_revision")
            and request.get("task_selection") is None
            and result["status"] == "ready_for_review"
        ):
            from embodied_studio.authoring.tools.native import changed_scene

            try:
                change = changed_scene(
                    workspace,
                    request["scene_revision"],
                    (result.get("completion", {}).get("delivery") or {})["candidate_id"],
                )
                result["scene_revision"] = {**change, "status": "scene_checked"}
            except (ValueError, KeyError) as error:
                _refused_scene_change(context, result, error)

    @staticmethod
    def _applied_scene_change(context, workspace, request, result):
        """Bind a reopened scene's change to the checked task that now reviews it."""
        if request.get("scene_revision") and result["status"] == "ready_for_review" and result.get("task_review"):
            from embodied_studio.authoring.tools.native import changed_scene

            try:
                # Task Setting may have refreshed the robot layout; verify its
                # final selection, rather than assuming the first delivery won.
                change = changed_scene(
                    workspace,
                    request["scene_revision"],
                    result["task_selection"]["candidate_id"],
                )
                result["scene_revision"] = {**change, "status": "applied_to_review"}
                context.progress(
                    "scene_revision_applied",
                    {
                        **result["scene_revision"],
                        "text": "Updated scene and task loading checks passed. Review "
                        "the new task version before saving.",
                    },
                )
            except (ValueError, KeyError) as error:
                _refused_scene_change(context, result, error)

    @staticmethod
    def _public_result(context, workspace, result, job_id):
        """The result fields the job records, with the job's own token usage.

        `studio status` prints them; the GUI and the artifact list read them.
        """
        public = {
            key: result[key]
            for key in (
                "id",
                "status",
                "builds",
                "native_operations",
                "native_physics",
                "task_acceptance",
                "benchmark_admission",
            )
        }
        public.update({result_key(kind): result.get(result_key(kind), []) for kind in CHECKERS})
        public["token_accounting"] = construction_ledger(workspace).report(job_id=job_id)
        public["completion"] = result.get("completion")
        public["turn_count"] = len(result.get("turns", []))
        public["continuation_mode"] = result.get("continuation_mode", "single_turn")
        if result.get("runtime_error"):
            public["runtime_error"] = result["runtime_error"]
            context.progress(
                "scene_message",
                {
                    "text": result["runtime_error"]["message"] + " " + result["runtime_error"]["recovery"],
                },
            )
        for key in (
            "phase_runs",
            "construction_run_id",
            "task_review",
            "task_runtime",
            "task_selection",
            "construction_completion",
            "construction_readiness",
            "construction_metrics",
            "verification_phase",
            "runtime_obligations",
            "scene_revision",
            "appearance_options",
            "quality_review",
        ):
            if key in result:
                public[key] = result[key]
        return public


def _refused_scene_change(context, result, error):
    """Keep the task scene when the changed scene cannot replace it."""
    result["status"] = "change_not_applied"
    result["scene_revision"] = {"status": "not_applied", "error": str(error)}
    context.progress("scene_message", {"text": str(error)})
