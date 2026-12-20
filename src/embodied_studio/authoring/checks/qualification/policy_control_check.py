"""Exercise the production action parser/planner/actuators without a model call.

These bounded engineering motions qualify the execution system; they do not
claim that a policy can solve the task or alter its scoring thresholds.
"""

from contextlib import ExitStack
from copy import deepcopy
import math
from pathlib import Path
import time
import traceback

import numpy as np

from embodied_studio.json_files import write_json
from embodied_studio.policies.planning.motion_backend import DEFAULT_MODE

PHASES = ("left_arm", "right_arm", "grippers", "mobile_base", "mobile_torso")
TERMINAL_SOURCES = ("episode_termination_reason", "reward", "action_counter")
UNSAFE_CONTROL = "Unsafe control execution or settle report"
# The robot_operation_validation of a task whose model-free control checks all passed.
ACTION_PATH_PASSED = "model_free_policy_action_path_passed"


def group_roster(env):
    """Each embodiment group with the arm sides that are not parked."""
    return [
        dict(
            id=g.identity,
            preset=g.preset,
            arms=list(g.arm_indices),
            active_sides=[
                side
                for side, index in zip(("left", "right"), g.arm_indices)
                if not getattr(env.robot_manager.robot_list[index], "parked", False)
            ],
        )
        for g in env.robot_manager.embodiment_groups
    ]


def required_phases(roster):
    required = set()
    for group in roster:
        required.update(side + "_arm" for side in group["active_sides"])
        required.add("grippers")
        if group["preset"] == "r1pro":
            required.update(("mobile_base", "mobile_torso"))
    return [phase for phase in PHASES if phase in required]


def lawful_terminal(env, scoring):
    """Use task hook or measured completion/budget, never end_flag alone.

    A task hook identifies a task outcome; it does not make a controller error
    or a failed measurement pass. Infrastructure failures are never retried.
    """
    if not env.end_flag[0]:
        raise ValueError("No native terminal boundary")
    if getattr(env, "policy_termination_reason", None):
        raise ValueError("Infrastructure/policy stop is not a task terminal boundary")
    if int(env.take_action_cnt[0]) <= 0:
        raise ValueError("Task ended without an executed action")
    hook = getattr(env, "episode_termination_reason", None)
    reason = hook(0) if callable(hook) else None
    if isinstance(reason, str) and reason.strip() and reason not in ("task_ended", "task_or_policy_stop"):
        source = "episode_termination_reason"
    elif scoring["reward"][0] >= 1 - 1e-3:
        source, reason = "reward", "task_completion"
    elif int(env.take_action_cnt[0]) >= env.step_lim:
        source, reason = "action_counter", "action_budget"
    else:
        raise ValueError("Unaccounted native episode stop")
    if len(scoring["score"]) != 1 or not math.isfinite(scoring["score"][0]) or not 0 <= scoring["score"][0] <= 100:
        raise ValueError("Invalid terminal score")
    return dict(
        source=source, reason=reason, scoring=deepcopy(scoring), action_index=int(env.take_action_cnt[0]), end_flag=True
    )


def control_reports_safe(row, *, stream_names=None, require_completed=True):
    """Check scheduler evidence, including idle peers and the settle interval."""
    execution = row.get("execution", {})
    names = set(execution.get("robots", {})) if stream_names is None else set(stream_names)
    requested = row.get("requested", {})
    terminal = row.get("terminal") or {}
    lawful = (
        terminal.get("source") in TERMINAL_SOURCES
        and bool(terminal.get("reason"))
        and terminal.get("end_flag") is True
        and type(terminal.get("action_index")) is int
        and terminal["action_index"] > 0
    )

    def safe(result):
        robots = result.get("robots", {})
        termination = result.get("termination")
        return bool(
            names
            and set(robots) == names
            and not result.get("error")
            and not result.get("execution_feedback")
            and termination in (None, "task_ended")
            and (termination is None or lawful)
            and all(
                v.get("status") == "completed"
                or (
                    v.get("status") == "interrupted" and termination == "task_ended" and v.get("reason") == "task_ended"
                )
                for v in robots.values()
            )
        )

    settle = row.get("settle", {})
    settle_safe = bool(lawful) if settle == {"skipped": "native_task_terminal"} else safe(settle)
    return bool(
        not row.get("error")
        and requested
        and set(requested) <= names
        and safe(execution)
        and settle_safe
        and (not require_completed or all(execution["robots"][name].get("status") == "completed" for name in requested))
    )


# The model-free check drives the production action path, with the default motion mode of evaluations.
CONTROL_SETTINGS = {
    "max_motion_seconds": 10.0,
    "gripper_dwell_step": 0.18,
    "use_task_planning_world": False,
    "planning_mode": DEFAULT_MODE,
}


def qualify_policy_controls(env, output, *, phases=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    from embodied_studio.policies.control.robot_evaluation import camera_images, own_camera_names, robot_executor
    from embodied_studio.policies.control.shared_execution import execute_shared
    from embodied_studio.policies.planning.native.planner_runtime import planner_runtime

    groups = tuple(env.robot_manager.embodiment_groups)
    settings = dict(CONTROL_SETTINGS)
    report["model_calls"] = 0
    report["control_checks"] = []
    report["group_roster"] = group_roster(env)
    active_sides = {row["id"]: row["active_sides"] for row in report["group_roster"]}
    report["execution_settings"] = {
        k: settings[k] for k in ("max_motion_seconds", "gripper_dwell_step", "use_task_planning_world")
    }
    report["phase"] = "executor_initialization"

    def checkpoint():
        write_json(output / "control-progress.json", report)

    checkpoint()
    executors = {}
    with ExitStack() as stack:
        report["planning_runtime"] = stack.enter_context(planner_runtime([g.preset for g in groups]))
        dt = 1.0 / env.obs_manager.collect_freq
        for group in groups:
            executor = robot_executor(env, group, output / group.identity, settings, dt=dt)
            executors[group.identity] = executor
            if hasattr(executor, "close"):
                stack.callback(executor.close)
        raw = env.get_obs()
        camera_checks = {}
        for name in executors:
            camera_checks[name] = {
                "names": own_camera_names(name, team=len(groups) == 2),
                "images_encoded": len(camera_images(raw, name, team=len(groups) == 2)),
            }
        report["policy_camera_mapping"] = camera_checks

        def observed():
            return {name: deepcopy(e.observation()) for name, e in executors.items()}

        def before_physics():
            for e in executors.values():
                cb = getattr(e, "before_physics", None)
                if cb:
                    cb()

        def stop():
            return (env.policy_termination_reason or "task_ended") if env.end_flag[0] else None

        def run_streams(streams, actions, seconds):
            return execute_shared(
                streams,
                {name: e.hold for name, e in executors.items()},
                lambda: env.step_native_targets(actions, before_physics=before_physics),
                dt=dt,
                remaining_seconds=seconds,
                should_stop=stop,
                after_step=lambda elapsed: env.get_obs(),
            )

        def position(value):
            return np.asarray([value[k] for k in ("x", "y", "z")], dtype=float)

        for phase in phases or PHASES:
            report["phase"] = phase
            env.camera_manager.qualification_phase = phase
            checkpoint()
            start = observed()
            args_by_name = {}
            for group in groups:
                name = group.identity
                state = start[name]
                if phase.endswith("_arm"):
                    side = phase.split("_")[0]
                    robot = env.robot_manager.robot_list[group.arm_indices[("left", "right").index(side)]]
                    if getattr(robot, "parked", False):
                        continue
                    args_by_name[name] = {
                        "targets": {side + "_z": state["hands"][side]["z"] + 0.01},
                        "note": "model-free 10mm check",
                    }
                elif phase == "grippers" and active_sides[name]:
                    args_by_name[name] = {
                        "targets": {
                            side + "_gripper": max(
                                0.0,
                                min(
                                    1.0,
                                    state["hands"][side]["gripper"]
                                    + (-0.10 if state["hands"][side]["gripper"] > 0.5 else 0.10),
                                ),
                            )
                            for side in active_sides[name]
                        },
                        "note": "model-free jaw check",
                    }
                elif phase == "mobile_base" and group.preset == "r1pro":
                    args_by_name[name] = {"base": {"dx_m": 0.01}, "note": "model-free 10mm base check"}
                elif phase == "mobile_torso" and group.preset == "r1pro":
                    args_by_name[name] = {
                        "torso": {"joint1_rad": state["torso"]["joint1_rad"] + 0.01},
                        "note": "model-free torso check",
                    }
            if not args_by_name:
                continue
            streams = {
                name: e.run(e.prepare(args_by_name[name])) if name in args_by_name else e.wait(1)
                for name, e in executors.items()
            }
            row = {"phase": phase, "requested": args_by_name, "start": start, "wall_started": time.time()}
            try:
                row["execution"] = run_streams(streams, args_by_name, settings["max_motion_seconds"] + dt)
                # Never submit another stream after native task termination.
                row["settle"] = (
                    {"skipped": "native_task_terminal"}
                    if env.end_flag[0]
                    else run_streams(
                        {name: e.wait(round(0.6 / dt)) for name, e in executors.items()},
                        {"qualification": "settle"},
                        0.6 + dt,
                    )
                )
                if env.end_flag[0]:
                    from embodied_studio.resources.runtime.runtime_config import task_reward_values

                    row["terminal"] = lawful_terminal(env, task_reward_values(env))
                end = observed()
                row["end"] = end
                metrics = {}
                for name, arguments in args_by_name.items():
                    success = row["execution"]["robots"].get(name, {}).get("status") == "completed"
                    if phase.endswith("_arm"):
                        side = phase.split("_")[0]
                        initial_xyz = position(start[name]["hands"][side])
                        target = initial_xyz + [0, 0, 0.01]
                        xyz = position(end[name]["hands"][side])
                        displacement = float(np.linalg.norm(xyz - initial_xyz))
                        error = float(np.linalg.norm(xyz - target))
                        metrics[name] = {
                            "displacement_m": displacement,
                            "goal_error_m": error,
                            "passed": bool(success and 0.004 < displacement < 0.025 and error < 0.006),
                        }
                    elif phase == "grippers":
                        changes = {
                            side: float(end[name]["hands"][side]["gripper"] - start[name]["hands"][side]["gripper"])
                            for side in active_sides[name]
                        }
                        metrics[name] = {
                            "normalized_changes": changes,
                            "passed": bool(success and all(abs(v) > 0.015 for v in changes.values())),
                        }
                    elif phase == "mobile_base":
                        a = start[name]["base"]
                        b = end[name]["base"]
                        distance = float(np.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]))
                        metrics[name] = {
                            "displacement_m": distance,
                            "passed": bool(success and 0.004 < distance < 0.025),
                        }
                    else:
                        delta = float(end[name]["torso"]["joint1_rad"] - start[name]["torso"]["joint1_rad"])
                        metrics[name] = {"joint_delta_rad": delta, "passed": bool(success and 0.004 < delta < 0.025)}
                row["metrics"] = metrics
                row["passed"] = bool(
                    metrics
                    and all(v["passed"] for v in metrics.values())
                    and control_reports_safe(row, stream_names=executors)
                )
            except Exception as exc:
                row.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
                traceback.print_exc()
            row["wall_seconds"] = time.time() - row.pop("wall_started")
            report["control_checks"].append(row)
            checkpoint()
            if env.end_flag[0]:
                report["early_termination"] = env.policy_termination_reason
                break
        report["phase"] = "recording_and_reset"
        checkpoint()
    return report
