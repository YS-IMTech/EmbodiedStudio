"""Continue a standard task request into Task Setting in the same conversation."""

import json

from embodied_studio.authoring.checks.qualification.policy_control_check import ACTION_PATH_PASSED
from embodied_studio.authoring.checks.rule_checks import latest_rule_check
from embodied_studio.authoring.checks.task_runtime import probe_task_runtime, reusable_task_runtime
from embodied_studio.authoring.construction.agent import author_scene
from embodied_studio.authoring.construction.robot_layout import LAYOUT_REVIEW_RECOVERY
from embodied_studio.authoring.tools.native import PROBERS, inspect_native
from embodied_studio.authoring.tools.process import blocking_checkpoint
from embodied_studio.tasks.packages.lifecycle.task_setting import prepare_review

# The progress issue of a Task Setting turn that ended with its time slice, not with a failed check.
TIME_SLICE_ISSUE = "model_turn_time_slice"


def task_selection_from_delivery(workspace, result):
    delivery = result.get("completion", {}).get("delivery") or {}
    candidate = delivery.get("candidate_id")
    probes = [*delivery.get("physical_evidence", {}).values()]
    if delivery.get("reload_evidence"):
        probes.append(delivery["reload_evidence"]["operation_id"])
    for probe_id in dict.fromkeys(probes):
        probe = inspect_native(workspace, probe_id)
        if probe["operation"] in {*PROBERS, "probe-reset"} and probe["arguments"].get("candidate_id") == candidate:
            return {"candidate_id": candidate, "probe_id": probe_id}
    raise ValueError("The completed scene has no matching retained observation for Task Setting")


async def run_task_setting(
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
    """No aggregate repair cap; explicit questions, cancellation and faults stop it.

    This creates unconfirmed review artifacts only. The user still confirms the
    exact proposed rules and fixed version through the existing review UI.
    """
    continuing_draft = selection is not None
    selection = selection or task_selection_from_delivery(workspace, result)
    phases = [] if continuing_draft else [{"phase": "construction", "run_id": result["id"], "status": result["status"]}]
    construction = result
    expected_context = None
    if author_options.get("task_request") and not (author_options.get("cancel") and author_options["cancel"].is_set()):
        from embodied_studio.policies.policy_context import prepare_policy_context, validate_context

        expected_context = await blocking_checkpoint(prepare_policy_context, workspace, author_options["task_request"])
        progress(
            "policy_context_prepared",
            await blocking_checkpoint(validate_context, workspace.root / "runtime", expected_context),
        )
    feedback = draft_prompt or (
        "The host verified the scene and its configured review requirements. Continue into Task Setting "
        "in this same conversation using the original complete task request below. Configure the actual "
        "robot/controller/cameras; robot operation is not validated. Implement runtime/, rules.json, "
        "and executable scorer tests; use studio_verify_task_rules. The host will load the unconfirmed "
        "draft natively and check robot/camera/reset readiness before offering user review. Do not confirm "
        "or save on behalf of the user.\n\nOriginal task request:\n" + prompt
    )
    pending = (construction.get("completion") or {}).get("pending_runtime_obligations", [])
    if pending:
        progress("task_runtime_obligations", {"status": "pending", "verification": pending})
        feedback += "\n\nRetained obligations assigned to this phase (not appearance failures):\n" + json.dumps(pending)
    while True:
        cancel = author_options.get("cancel")
        if cancel is not None and cancel.is_set():
            result = {**result, "status": "stopped"}
            break
        progress("task_setting_started", {"resume": result["id"], **selection})
        result = await author_scene(
            workspace,
            feedback,
            **{
                **author_options,
                "resume": result["id"],
                "task_selection": selection,
                "image_paths": [],
                "new_scene_edit": False,
                "appearance_refinement": None,
            },
        )
        phases.append({"phase": "task_setting", "run_id": result["id"], "status": result["status"]})
        if result["status"] == "draft_in_progress":
            feedback = (
                "Continue the unfinished Task Setting draft in this same conversation. The model turn's "
                "time slice ended; there is no new user decision or change of requirements. Read the "
                "retained runtime files, finish the task code and rerun its scorer tests."
            )
            progress("task_setting_continuing", {"run_id": result["id"], "issue": TIME_SLICE_ISSUE})
            continue
        if result["status"] not in {"turn_completed", "ready_for_review"}:
            break
        try:
            if (
                expected_context is not None
                and json.loads((workspace.root / "runtime/policy_context.json").read_text()) != expected_context
            ):
                raise ValueError("Preserve the host-prepared policy_context.json from the explicit input selection")
            proposed_input = None
            if author_options.get("task_input_revision"):
                from embodied_studio.tasks.input_binding import stage_task_input_revision

                proposed_input = await blocking_checkpoint(
                    stage_task_input_revision, workspace, author_options["task_input_revision"]
                )
            if author_options.get("task_request"):
                from embodied_studio.tasks.execution_budget import verify_request_limits
                from embodied_studio.tasks.task_request import open_task_request

                selection_input = proposed_input or author_options["task_request"]
                retained_input = await blocking_checkpoint(
                    open_task_request, workspace, selection_input["id"], selection_input["digest"]
                )
                await blocking_checkpoint(verify_request_limits, workspace.root / "runtime", retained_input)
            revision_options = {"input_revision": proposed_input} if proposed_input else {}
            behavior = await blocking_checkpoint(latest_rule_check, workspace)
            if behavior.get("report", {}).get("status") != "passed":
                raise ValueError("The current runtime draft needs passing nonempty scorer tests")
            if cancel is not None and cancel.is_set():
                result = {**result, "status": "stopped"}
                break
            review = await blocking_checkpoint(
                prepare_review, workspace, **selection, reviews=reviews, **revision_options
            )
            if cancel is not None and cancel.is_set():
                result = {**result, "status": "stopped"}
                break
            native = await blocking_checkpoint(
                reusable_task_runtime,
                workspace,
                reviews / review["id"],
                author_options["native_settings"],
            )
            if native is None:
                progress("task_runtime_started", {"review_id": review["id"]})
                native = await probe_task_runtime(
                    workspace,
                    reviews / review["id"],
                    author_options["native_settings"],
                    inherited_fds=author_options.get("inherited_fds", ()),
                )
                progress("task_runtime_completed", {"id": native["id"], "status": native["status"]})
            else:
                progress(
                    "task_runtime_reused",
                    {
                        "id": native["id"],
                        "status": native["status"],
                        "scope": "Current complete native qualification; no new native execution",
                    },
                )
            if native["status"] != "passed" and native.get("recovery") == LAYOUT_REVIEW_RECOVERY:
                # Construction callbacks are intentionally disabled in Task
                # Setting. Repeating that phase cannot refresh a reviewed mount.
                if cancel is not None and cancel.is_set():
                    result = {**result, "status": "stopped"}
                    break
                progress(
                    "construction_review_reopened",
                    {
                        "resume": result["id"],
                        "native_check": native["id"],
                        "reason": LAYOUT_REVIEW_RECOVERY["reason"],
                    },
                )
                reopened = await author_scene(
                    workspace,
                    "The native task check requires a new construction review for the current robot "
                    "mounting layout. The host has reopened construction callbacks in this SAME "
                    "conversation; this is a routine phase transition, not a new user decision. "
                    "Preserve the original task requirements, existing runtime/, scorer, budgets, "
                    "robot preset joint pose, scene and physics. Reuse the corrected layout and its "
                    "retained native images when they match the actual runtime. Submit the updated "
                    "construction delivery for the normal independent appearance Critic. Do not "
                    "bypass layout matching, loosen checks or repeat unrelated construction work. "
                    "If evidence instead shows a real layout defect, correct that specific defect. "
                    "Do not confirm, save or evaluate; return the reviewed construction so the host "
                    "can resume Task Setting. This required layout review does not start another "
                    "optional appearance-refinement cycle or replace its completed round count."
                    "\n\nNative finding:\n" + str(native.get("error", "")),
                    **{
                        **author_options,
                        "resume": result["id"],
                        "task_selection": None,
                        "image_paths": [],
                        "required_layout_review": True,
                        "new_scene_edit": False,
                        "appearance_refinement": None,
                    },
                )
                phases.append({"phase": "construction_review", "run_id": reopened["id"], "status": reopened["status"]})
                result = reopened
                if reopened["status"] != "ready_for_review":
                    # A genuine question, cancellation or failed review remains
                    # visible. Never proceed to native loading without review.
                    break
                selection = task_selection_from_delivery(workspace, reopened)
                construction = dict(construction)
                construction["completion"] = reopened.get("completion")
                construction["construction_completion"] = reopened.get("completion")
                for key in ("builds", "native_operations"):
                    retained = {item["id"]: item for item in construction.get(key, [])}
                    retained.update({item["id"]: item for item in reopened.get(key, [])})
                    construction[key] = list(retained.values())
                feedback = (
                    "The host refreshed the changed robot layout through construction review and "
                    "the independent Critic. Continue the retained Task Setting in this SAME "
                    "conversation. Preserve existing scene, scoring, budgets and policy context; "
                    "ensure the draft uses the newly reviewed mount, rerun its scorer tests, and "
                    "return for complete native control/camera/reset qualification. No new user "
                    "approval is required for this routine correction; actual control checks must pass."
                )
                continue
            if native["status"] != "passed":
                if native.get("recovery", {}).get("phase") == "platform":
                    # Keep the failed native receipt and let Stage B retain its
                    # qualified fallback. Rewriting task code cannot repair a
                    # changed host/input boundary, and must not consume another
                    # author round through the ordinary task-repair loop.
                    raise RuntimeError(
                        "Native qualification requires host recovery: "
                        + json.dumps(
                            {
                                "id": native["id"],
                                "error": native.get("error"),
                                "recovery": native["recovery"],
                            }
                        )
                    )
                raise ValueError(
                    "The native task loading check needs correction:\n"
                    + json.dumps(
                        {
                            **{key: native.get(key) for key in ("id", "status", "error", "log_tail")},
                            "control_findings": [
                                {key: item.get(key) for key in ("phase", "passed", "metrics", "error")}
                                for item in native.get("result", {}).get("control_checks", [])
                            ],
                            "camera_findings": native.get("result", {}).get("camera_qualification"),
                        }
                    )
                )
            # The final immutable review retains the native evidence. Its task
            # payload must still be the exact bytes checked by the native worker.
            if cancel is not None and cancel.is_set():
                result = {**result, "status": "stopped"}
                break
            review = await blocking_checkpoint(
                prepare_review, workspace, **selection, reviews=reviews, **revision_options
            )
            if cancel is not None and cancel.is_set():
                result = {**result, "status": "stopped"}
                break
            if review["task"]["digest"] != native["task_digest"]:
                raise ValueError("Runtime draft changed after the native loading check")
            if any(item["status"] != "satisfied" for item in review.get("runtime_obligations", {}).values()):
                raise ValueError(
                    "Deferred runtime obligations are not yet evidenced:\n" + json.dumps(review["runtime_obligations"])
                )
            result["task_review"] = {key: review[key] for key in ("id", "digest", "task", "status")}
            result["task_runtime"] = {"id": native["id"], "status": native["status"]}
            result["status"] = "ready_for_review"
            result["construction_readiness"] = {
                "runtime": "independently_restored_package_controls_cameras_scoring_reset_passed",
                "appearance": (
                    "not_requested"
                    if (author_options.get("workflow") or {}).get("appearance_critic") is False
                    else "independent_critic_passed"
                ),
                "required_interactions": "see_construction_evidence_and_explicit_validation_scope",
                "save_reload": "scene_reload_and_task_runtime_reset_checked",
                "robot_operation_validation": ACTION_PATH_PASSED,
                "task_acceptance": False,
            }
            result["verification_phase"] = "task_review"
            result["runtime_obligations"] = review.get("runtime_obligations", {})
            progress("task_review_ready", result["task_review"])
            break
        except (OSError, ValueError, KeyError, SyntaxError) as error:
            feedback = (
                "Continue Task Setting in the same conversation. Correct this concrete draft/loading "
                "failure, preserve the original task requirements, and rerun scorer tests after edits. "
                "Do not weaken tests, alter platform code or forge evidence. Use the clarification tool "
                "only for a consequential unresolved user decision.\n\n" + str(error)
            )
            progress("task_setting_continuing", {"run_id": result["id"], "issue": str(error)[:12000]})
    result["phase_runs"] = phases
    if not continuing_draft:
        result["construction_run_id"] = construction["id"]
        result["construction_completion"] = construction.get("completion")
        result["construction_metrics"] = construction.get("construction_metrics")
    else:
        # Public resume retains phase provenance rather than relabeling the
        # latest Task Setting author as the construction run.
        for key in ("construction_run_id", "construction_completion", "construction_metrics"):
            if key in construction:
                result[key] = construction[key]
    result["task_selection"] = selection
    if construction.get("scene_revision"):
        result["scene_revision"] = construction["scene_revision"]
    # Keep construction artifacts discoverable in the same job after phase changes.
    for key, value in construction.items():
        if key in {"builds", "native_operations"} or key.endswith("_checks"):
            result[key] = value + result.get(key, [])
    if construction.get("native_physics") != "not_run":
        result["native_physics"] = construction["native_physics"]
    if construction.get("appearance_refinement"):
        result["appearance_refinement"] = construction["appearance_refinement"]
    return result
