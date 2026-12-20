"""Studio recovery for construction prerequisites discovered during Task Setting.

No approval is inferred: normal Critic receipts remain mandatory.
"""

import json

from embodied_studio.authoring.construction import pipeline
from embodied_studio.authoring.construction.appearance.critic import (
    CRITIC_NOT_PASSED,
    CRITIC_NOT_RUN,
    latest_critic_bundle,
)
from embodied_studio.authoring.tools.native import identity
from embodied_studio.authoring.tools.process import blocking_checkpoint

# The construction pipeline reports host prerequisite errors through its progress callback.
# Translate only these exact prerequisite failures, never arbitrary model prose.
APPEARANCE_PREREQUISITES = {CRITIC_NOT_RUN, CRITIC_NOT_PASSED}


class ConstructionReviewRequired(Exception):
    def __init__(self, run_id, issue):
        self.run_id, self.issue = identity(run_id), issue
        super().__init__(issue)


def _retained_run(workspace, run_id):
    result = json.loads((workspace.root / "evidence" / f"author-{identity(run_id)}-result.json").read_text())
    if result.get("id") != run_id:
        raise ValueError("Construction recovery must resume the actual retained author run")
    return result


def _defaults(result):
    """Studio's starting result for a task-only request has no task_acceptance or benchmark_admission."""
    value = dict(result)
    for key, default in (
        ("builds", []),
        ("native_operations", []),
        ("native_physics", "not_run"),
        ("task_acceptance", False),
        ("benchmark_admission", "not_requested"),
    ):
        value.setdefault(key, default)
    return value


def _blocked(result, issue, selection):
    value = _defaults(result)
    value.pop("task_review", None)
    value.pop("construction_readiness", None)
    value.update(
        status="interrupted_or_failed",
        task_selection=selection,
        runtime_error={
            "message": "The required independent appearance review is still unavailable.",
            "recovery": "Build review stopped; preserve the draft and inspect its retained evidence. "
            "Do not retry Task Setting or treat this as passed. " + str(issue),
        },
    )
    return value


async def route_task_setting(
    workspace,
    result,
    *,
    author_options,
    prompt,
    reviews,
    progress,
    selection=None,
    draft_prompt=None,
):
    current = _defaults(result)
    selected = selection
    recovered_candidates = set()
    recovery_phases = []
    feedback = draft_prompt

    def retain_history(value):
        value = _defaults(value)
        for key in ("construction_run_id", "construction_completion", "construction_metrics", "scene_revision"):
            if key in result:
                value.setdefault(key, result[key])
        if result.get("appearance_refinement"):
            value["appearance_refinement"] = result["appearance_refinement"]
        return value

    def routed_progress(kind, data):
        progress(kind, data)
        if kind == "task_setting_continuing" and data.get("issue") in APPEARANCE_PREREQUISITES:
            # This leaves the Task Setting repair loop before it starts another
            # Task Setting turn whose construction callbacks are disabled.
            raise ConstructionReviewRequired(data["run_id"], data["issue"])

    while True:
        try:
            final = await pipeline.run_task_setting(
                workspace,
                current,
                author_options=author_options,
                prompt=prompt,
                reviews=reviews,
                progress=routed_progress,
                selection=selected,
                draft_prompt=feedback,
            )
            from embodied_studio.authoring.workflow import WorkflowOptions

            controls = WorkflowOptions.parse(author_options.get("workflow"))
            marker = workspace.root / "evidence" / "author-self-review.json"
            cycle = json.loads((workspace.root / "construction-budget.json").read_text())["job_id"]
            prior_self_review = json.loads(marker.read_text()) if marker.exists() else {}
            if (
                controls.author_self_review
                and final.get("status") == "ready_for_review"
                and final.get("task_review")
                and prior_self_review.get("construction_cycle") != cycle
            ):
                # The same author gets a distinct explicit self-review stage.
                # This is not an independent critic and cannot forge approval.
                feedback_self = (
                    "EXPLICIT AUTHOR SELF-REVIEW: inspect your complete scene and task against the original "
                    "input, retained native evidence and scorer code. Fix confirmed errors and run affected "
                    "checks. Reuse unchanged artifacts. Do not add requirements or claim independent critic "
                    "approval. Preserve budgets/cadence and input scope. Original request: " + prompt
                )
                # Self-review may retain the scene or change runtime/scoring only.
                # Only an explicit user scene edit requires a changed scene asset.
                scene = await pipeline.author_scene(
                    workspace,
                    feedback_self,
                    **{
                        **author_options,
                        "resume": final["id"],
                        "task_selection": None,
                        "scene_revision": None,
                        "new_scene_edit": True,
                        "image_paths": [],
                        "appearance_refinement": {"rounds": 0},
                    },
                )
                if scene.get("status") != "ready_for_review":
                    return retain_history(scene)
                final = await pipeline.run_task_setting(
                    workspace,
                    scene,
                    author_options=author_options,
                    prompt=prompt,
                    reviews=reviews,
                    progress=routed_progress,
                    selection=pipeline.task_selection_from_delivery(workspace, scene),
                    draft_prompt=feedback_self + " Complete runtime self-review and basic requalification.",
                )
                if final.get("status") == "ready_for_review" and final.get("task_review"):
                    from embodied_studio.json_files import write_json

                    write_json(
                        marker,
                        {"status": "completed", "construction_cycle": cycle, "author_run_id": final["id"]},
                        durable=True,
                    )
                    progress("author_self_review_completed", json.loads(marker.read_text()))
            if recovery_phases:
                final["phase_runs"] = recovery_phases + final.get("phase_runs", [])
            return retain_history(final)
        except ConstructionReviewRequired as missing:
            current = _defaults(await blocking_checkpoint(_retained_run, workspace, missing.run_id))
            selected = selected or pipeline.task_selection_from_delivery(workspace, result)
            cancel = author_options.get("cancel")
            if cancel is not None and cancel.is_set():
                return retain_history({**current, "status": "stopped", "task_selection": selected})
            candidate_id = selected["candidate_id"]
            if candidate_id in recovered_candidates:
                progress(
                    "construction_review_blocked",
                    {
                        **selected,
                        "issue": missing.issue,
                        "reason": "repeated_missing_appearance_review",
                    },
                )
                return retain_history(_blocked(current, missing.issue, selected))
            recovered_candidates.add(candidate_id)
            progress(
                "construction_review_reopened",
                {
                    "resume": current["id"],
                    **selected,
                    "reason": "independent_appearance_review",
                },
            )
            options = {
                **author_options,
                "resume": current["id"],
                "task_selection": None,
                "scene_revision": None,
                "image_paths": [],
                "new_scene_edit": False,
                # The review-only entry point preserves the dynamic tool
                # contract and suppresses a new optional refinement cycle.
                "required_layout_review": True,
            }
            reopened = await pipeline.author_scene(
                workspace,
                "The host has reopened CONSTRUCTION REVIEW in this same conversation because "
                "the selected candidate lacks a passing independent appearance Critic receipt. "
                "Task Setting callbacks could not satisfy this prerequisite; repeating them is not a repair. "
                "This is required appearance review of the retained scene, not a request to change "
                "the robot layout or start optional refinement rounds. Reuse the selected geometry, "
                "physics, native/reset images and robot-layout evidence; record a valid current "
                "construction plan/delivery and submit it through the normal independent Critic. "
                "Preserve runtime/, current scoring code, budgets, policy context and the latest "
                "explicit user amendments. Do not restore superseded operation prohibitions. "
                "Correct geometry only if actual review evidence establishes a defect. "
                "Never forge a receipt, waive the Critic, confirm, save or evaluate the task."
                "\n\nSelected scene:\n"
                + json.dumps(selected)
                + "\n\nLatest user request (takes precedence over older conflicting task text):\n"
                + prompt,
                **options,
            )
            recovery_phases.extend(
                [
                    {"phase": "task_setting", "run_id": current["id"], "status": current["status"]},
                    {"phase": "construction_review", "run_id": reopened["id"], "status": reopened["status"]},
                ]
            )
            if reopened["status"] != "ready_for_review":
                return retain_history({**reopened, "task_selection": selected, "phase_runs": recovery_phases})
            try:
                checked_selection = pipeline.task_selection_from_delivery(workspace, reopened)
                await blocking_checkpoint(latest_critic_bundle, workspace, checked_selection["candidate_id"])
            except (OSError, ValueError, KeyError) as error:
                # A model's "ready" status is not approval. Stop immediately if
                # the normal receipt verifier cannot verify the recovered scene.
                progress(
                    "construction_review_blocked",
                    {
                        **selected,
                        "issue": str(error),
                        "reason": "appearance_receipt_not_verified",
                    },
                )
                return retain_history({**_blocked(reopened, error, selected), "phase_runs": recovery_phases})
            selected = checked_selection
            current = _defaults(reopened)
            feedback = (
                "The host verified the required independent appearance receipt. Resume the existing "
                "Task Setting draft in this same conversation. Preserve the latest user amendments, "
                "scene and scoring work; rerun current scorer tests and return for native loading and "
                "the unconfirmed review. Do not confirm or save.\n\nLatest user request:\n" + prompt
            )
