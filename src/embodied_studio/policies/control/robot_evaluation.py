"""One MLLM evaluation loop for every robot setup: one model session decides each robot's action on one clock."""

from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import uuid

from embodied_studio.policies.control.shared_execution import execute_shared
from embodied_studio.policies.decisions import prompt
from embodied_studio.policies.decisions.team_policy import (
    MAX_INVALID_REPLIES,
    DecisionBudgetExhausted,
    TeamBudget,
    TeamPolicy,
)
from embodied_studio.policies.failures import CapabilityFailure, InfrastructureFailure, InvalidReply
from embodied_studio.policies.planning.native.planner_runtime import planner_runtime
from embodied_studio.simulation.episode_guard import EpisodeWallGuardExpired


def own_camera_names(identity, *, team):
    prefix = identity + "_" if team else ""
    return tuple(prefix + name for name in prompt.CAMERAS)


def camera_images(raw, identity, *, team):
    """The robot's own camera images as JPEG data URIs, in prompt.CAMERAS order."""
    images = []
    for camera in own_camera_names(identity, team=team):
        view = raw.get("vision", {}).get(camera)
        if not isinstance(view, dict) or "color" not in view:
            raise ValueError(f"Required robot camera is missing: {camera}")
        images.append(prompt.jpeg_data_uri(view["color"]))
    return images


def _limits(evaluation, settings):
    from embodied_studio.tasks.optional_budget import episode_limits

    limits = episode_limits(evaluation, require_actions=True)
    calls = [value for value in (limits["vlm"]["max_calls"], settings["max_calls"]) if value is not None]
    return {
        "max_cycles": limits["max_decision_cycles"],
        "max_calls": min(calls, default=None),
        "max_simulation_seconds": limits["max_simulation_seconds"],
    }


def check_cadence(env):
    """Read the saved scene timebase and verify its explicit declarations."""
    dt = float(env.sim.sim.get_physics_dt())
    actions = float(env.obs_manager.collect_freq)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(actions) or actions <= 0:
        raise ValueError("Invalid saved scene cadence")
    hz, stride = 1 / dt, 1 / dt / actions
    if not math.isclose(stride, round(stride), abs_tol=1e-7) or stride < 1:
        raise ValueError("Scene cadence must use an integer number of physics steps per action")
    evaluation = getattr(env, "task_evaluation", {})
    from embodied_studio.tasks.optional_budget import episode_limits

    budget = episode_limits(evaluation, require_actions=True)["max_action_steps"]
    actual = {
        "physics_frequency_hz": hz,
        "control_frequency_hz": actions,
        "physics_steps_per_action": stride,
        "physics_dt_seconds": dt,
    }
    for key, value in actual.items():
        if key in evaluation and (
            type(evaluation[key]) not in (int, float) or not math.isclose(value, evaluation[key], rel_tol=1e-7)
        ):
            raise ValueError(f"Saved scene cadence differs from declared {key}")
    if env.step_lim != budget:
        raise ValueError("Loaded action budget differs from the saved task")
    return {
        "physics_hz": hz,
        "action_hz": actions,
        "physics_steps_per_action": round(stride),
        "action_budget": budget,
        "counting": "one executed scene interval",
    }


def _instruction(raw):
    instruction = raw["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The saved task must provide its evaluation instruction")
    return instruction.strip()


def robot_executor(task_env, group, output, settings, *, dt):
    """The physical executor of one saved robot group."""
    if group.preset == prompt.ARX:
        from embodied_studio.policies.control.desktop_group import DesktopGroupExecutor

        return DesktopGroupExecutor(task_env, group, output, settings)
    from embodied_studio.policies.control.mobile_execution import MobileExecutor
    from embodied_studio.simulation.geometry.static_support import support_world

    manager = task_env.robot_manager
    robot = manager.robot_list[group.arm_indices[0]]
    # A floor above the mount (a rug) would refuse every arm move before the base first settles onto it.
    support = support_world(task_env, robot, max_height=robot.entity_origin_pose[2])
    world = getattr(task_env, "planning_world", None) if settings["use_task_planning_world"] else None
    if world is None and support is not None:
        world = support["world"]
    left, right = (manager.process_name(manager.robot_list[i].gripper_name) for i in group.arm_indices)
    return MobileExecutor(
        manager.robot_key[group.arm_indices[0]],
        Path(robot.robot_file),
        output,
        dt=dt,
        origin=list(robot.entity_origin_pose),
        max_motion_seconds=settings["max_motion_seconds"],
        world=world,
        motion_mode=settings["planning_mode"],
        history=(manager.control_manager, {"left": left, "right": right}),
    )


def eval_one_episode(task_env):
    presets = [group.preset for group in task_env.robot_manager.embodiment_groups]
    with planner_runtime(presets) as planning_runtime:
        return _eval_one_episode(task_env, planning_runtime=planning_runtime)


def _eval_one_episode(task_env, *, planning_runtime):
    from embodied_studio.models.service.remote import RemoteModelClient
    from embodied_studio.policies.decisions.vlm import VLMClient, load_settings
    from embodied_studio.policies.observations.recorded_observation import (
        RecordedObservation,
        RecordedObservationError,
    )
    from embodied_studio.policies.policy_context import context_for_policy
    from embodied_studio.policies.selection import validate_robot_selection
    from embodied_studio.tasks.execution_budget import max_wait_steps

    if task_env.num_envs != 1:
        raise ValueError("MLLM evaluation requires one simulation environment")
    route = os.environ["EMBODIED_STUDIO_VLM_ROUTE"]
    groups = tuple(task_env.robot_manager.embodiment_groups)
    validate_robot_selection(SimpleNamespace(vlm_route=route), groups)
    team = len(groups) == 2
    settings = load_settings(os.environ["EMBODIED_STUDIO_POLICY_CONFIG"])
    video = getattr(task_env, "recorded_observation", None)
    if video is not None and (not isinstance(video, RecordedObservation) or team):
        raise ValueError("A recorded observation must be a RecordedObservation of a single-robot task")
    output = Path(os.environ["EMBODIED_STUDIO_POLICY_TRACE"]) / ("episode-" + uuid.uuid4().hex)
    output.mkdir(parents=True)
    dt = 1.0 / float(task_env.obs_manager.collect_freq)
    cadence = check_cadence(task_env)
    evaluation = getattr(task_env, "task_evaluation", {})
    budget = TeamBudget(**_limits(evaluation, settings))
    step_limit = task_env.step_lim

    def remaining_seconds():
        # The action ledger belongs to the whole team; an optional task time bound may shorten it.
        remaining = max(0, step_limit - task_env.take_action_cnt[0]) * dt
        if budget.max_simulation_seconds is not None:
            remaining = min(remaining, max(0, budget.max_simulation_seconds - budget.simulation_seconds))
        return remaining

    executors = {}
    policy = None
    termination = failure_kind = None
    try:
        for group in groups:
            executors[group.identity] = robot_executor(task_env, group, output / group.identity, settings, dt=dt)
        robots = [
            (
                group.identity,
                group.preset,
                executors[group.identity].mount_poses if group.preset == prompt.ARX else None,
            )
            for group in groups
        ]
        tools = prompt.robot_tools(
            robots,
            motion_mode=settings["planning_mode"],
            max_motion_seconds=settings["max_motion_seconds"],
            max_wait_steps=max_wait_steps(evaluation),
            give_up=not settings["disable_give_up"],
            extra=(video.inspection_tool(),) if video is not None else (),
        )
        system = prompt.system_prompt(robots, tools, max_calls=budget.max_calls)
        context = context_for_policy(os.environ.get("EMBODIED_STUDIO_TASK_PACKAGE") or None)

        def client():
            client_type = RemoteModelClient if "endpoint" in settings else VLMClient
            return client_type(settings, output / "session-team")

        policy = TeamPolicy(tools, client, system, output / "decisions", budget=budget)
        (output / "system-prompt.txt").write_text(system)
        (output / "configuration.json").write_text(
            json.dumps(
                {
                    "layout_id": int(task_env.env_seeds[0]),
                    "route": route,
                    "robots": [
                        {
                            "id": rid,
                            "embodiment": kind,
                            "actions": [tool["name"] for tool in tools[rid]],
                        }
                        for rid, kind, _ in robots
                    ],
                    "model": settings,
                    "budget": budget.report(),
                    "task_reference_parts": len(context),
                    "max_invalid_replies": MAX_INVALID_REPLIES,
                    "grasping": "physical",
                    "model_wait_advances_physics": False,
                    "planning_runtime": planning_runtime,
                    "motion_backend": settings["planning_mode"],
                    "cadence": cadence,
                    "collision_scope": "same-robot planner geometry and basic support world; "
                    "native contacts active; no joint multi-robot guarantee",
                    "observation_scope": "own cameras and state; common instruction and declared goal context",
                },
                indent=2,
            )
            + "\n"
        )

        def stop():
            task_env.admit_control_interval()
            if task_env.end_flag[0]:
                return task_env.policy_termination_reason or "task_ended"
            return None

        def before_physics():
            # Only the desktop executor interpolates its targets per physics step.
            for executor in executors.values():
                callback = getattr(executor, "before_physics", None)
                if callback:
                    callback()

        def prepare(decisions):
            """Check every robot's action before any physics; InvalidReply asks the model to correct it."""
            prepared = {}
            for rid, decision in decisions.items():
                tool, arguments = decision["tool"], decision["arguments"]
                try:
                    if tool in ("move_eef", "move_eef_mobile"):
                        prepared[rid] = executors[rid].prepare(arguments)
                    elif tool == "inspect_recorded_observation":
                        try:
                            prepared[rid] = video.inspect(arguments)
                        except (RecordedObservationError, subprocess.SubprocessError, OSError) as error:
                            raise InfrastructureFailure(
                                "The recorded RGB source or decoder failed; this is not a model task failure"
                            ) from error
                    else:
                        prepared[rid] = arguments.get("steps")  # wait; give_up carries no action
                except InvalidReply as error:
                    raise InvalidReply(f"{rid}: {error}") from None
            return prepared

        raw = task_env.get_obs()
        instruction = _instruction(raw)
        feedback = dict.fromkeys(executors)
        # Text-only next message when nothing moved: the scene and camera images are unchanged.
        unchanged = None
        while not task_env.end_flag[0]:
            if remaining_seconds() + 1e-8 < dt:
                termination = "action_budget" if task_env.take_action_cnt[0] >= step_limit else "simulation_time_budget"
                break
            content = unchanged or prompt.observation_message(
                instruction,
                max(0, step_limit - task_env.take_action_cnt[0]),
                step_limit,
                [
                    (rid, feedback[rid], prompt.robot_state(executor.observation()), camera_images(raw, rid, team=team))
                    for rid, executor in executors.items()
                ],
                context,
            )
            episode_guard = getattr(task_env, "_episode_budget_guard", None)
            try:
                if episode_guard is not None:
                    termination = episode_guard.begin_decision()
                    if termination:
                        break
                with episode_guard.model_wait() if episode_guard is not None else nullcontext():
                    decisions, prepared = policy.decide(content, prepare)
            except EpisodeWallGuardExpired:
                termination = "wall_guard"
                break
            except DecisionBudgetExhausted as error:
                termination = str(error)
                break
            except CapabilityFailure as error:
                print(f"[policy] {error}", flush=True)
                termination, failure_kind = "policy_error", "capability"
                break
            chosen = {rid: decision["tool"] for rid, decision in decisions.items()}
            if "give_up" in chosen.values():
                termination = "give_up"
                break
            if "inspect_recorded_observation" in chosen.values():
                # Only single-robot setups offer inspection: it returns recorded frames and runs no physics.
                (rid,) = chosen
                feedback = {rid: prompt.previous_action(chosen[rid], {"status": "completed"}, 0)}
                unchanged = prompt.unchanged_message(feedback, prepared[rid])
                continue
            streams = {
                rid: executors[rid].wait(prepared[rid]) if tool == "wait" else executors[rid].run(prepared[rid])
                for rid, tool in chosen.items()
            }
            result = execute_shared(
                streams,
                {rid: executor.hold for rid, executor in executors.items()},
                lambda: task_env.step_native_targets(decisions, before_physics=before_physics),
                dt=dt,
                remaining_seconds=remaining_seconds(),
                budget=budget,
                should_stop=stop,
                after_execution={rid: executor.after_execution for rid, executor in executors.items()},
                stop_holds={rid: executor.safe_hold for rid, executor in executors.items()},
            )
            feedback = {
                rid: prompt.previous_action(
                    tool,
                    result["robots"].get(rid, {"status": result["termination"] or "interrupted"}),
                    result["robot_steps"][rid],
                )
                for rid, tool in chosen.items()
            }
            with (output / "actions.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "cycle": budget.cycles,
                            "requested": decisions,
                            "execution": result,
                            "feedback": feedback,
                            "budget": budget.report(),
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
            if result["termination"]:
                termination = result["termination"]
                break
            if any(action["env_steps"] for action in feedback.values()):
                unchanged, raw = None, task_env.get_obs()
            else:
                unchanged = prompt.unchanged_message(feedback)
        if not task_env.end_flag[0]:
            task_env.policy_termination_reason = termination or "policy_budget"
            task_env.success[0] = False
            task_env.is_episode_end()
    except InfrastructureFailure:
        failure_kind = "infrastructure"
        raise
    finally:
        try:
            if policy:
                policy.close()
        finally:
            for executor in executors.values():
                executor.safe_hold()
                close = getattr(executor, "close", None)
                if close:
                    close()
            (output / "summary.json").write_text(
                json.dumps(
                    {
                        "layout_id": int(task_env.env_seeds[0]),
                        "route": route,
                        "budget": budget.report(),
                        "termination": termination,
                        "failure_kind": failure_kind,
                        "task_ended": bool(task_env.end_flag[0]),
                    },
                    indent=2,
                )
                + "\n"
            )
