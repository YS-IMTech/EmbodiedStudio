"""Read-only budget inspection and evaluation-owned budget resolution.

No task Python is imported. Saved task limits take precedence over host policy
defaults; the resulting snapshot belongs to one evaluation, never to its input.
"""

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path

from embodied_studio.tasks.optional_budget import episode_limits, positive

# The longest single wait a policy may request unless its task declares vlm.max_wait_steps.
DEFAULT_MAX_WAIT_STEPS = 25


def _mapping(value):
    # A run passes the task's evaluation block as the runtime config: a Mapping, not a dict.
    return value if isinstance(value, Mapping) else {}


def _yaml(package, name):
    import yaml

    from embodied_studio.tasks.core import safe_path

    path = safe_path(package, name)
    return _mapping(yaml.safe_load(path.read_text())) if path.is_file() else {}


def _limit(value, source="task"):
    if value is None and source == "task":
        source = "not_set"
    return {"value": value, "source": source, "enforced": value is not None}


def saved_rates(package, manifest):
    """The saved control frequency (Hz) and physics dt (s) of a task package; None where not set."""
    env = _yaml(package, f"env_cfg/{manifest['environment']}.yml")
    sim_name = _mapping(env.get("config")).get("sim")
    sim = _yaml(package, f"env_cfg/sim/{sim_name}.yml") if sim_name else {}
    frequency = positive(_mapping(env.get("observation")).get("collect_freq"), "collect_freq", nullable=True)
    return frequency, positive(sim.get("dt"), "physics dt", nullable=True)


def max_wait_steps(evaluation):
    """The longest single wait the task allows: its vlm.max_wait_steps, else the platform default."""
    evaluation = _mapping(evaluation)
    value = positive(
        _mapping(evaluation.get("vlm")).get("max_wait_steps"), "vlm.max_wait_steps", integer=True, nullable=True
    )
    actions = evaluation.get("max_action_steps")
    if value is not None and type(actions) is int and value > actions:
        raise ValueError("vlm.max_wait_steps cannot exceed max_action_steps")
    return DEFAULT_MAX_WAIT_STEPS if value is None else value


def task_definition(package):
    """Read numeric declarations without editing or confirming a task."""
    package = Path(package)
    manifest = json.loads((package / "task.json").read_text())
    evaluation = _mapping(_yaml(package, "task.yml").get("evaluation"))

    limits = episode_limits(evaluation, require_actions=True)
    vlm = _mapping(evaluation.get("vlm"))
    environment = manifest["environment"]
    from embodied_studio.simulation.robot_groups import saved_robot_groups

    groups = saved_robot_groups(package, manifest)
    robot_count = len(groups) if groups else 1
    frequency, dt = saved_rates(package, manifest)
    declared = evaluation.get("control_frequency_hz")
    declared = declared if type(declared) in (int, float) and math.isfinite(declared) else None
    warnings = []
    if frequency and declared and not math.isclose(frequency, declared):
        warnings.append({"code": "control_frequency_mismatch", "declared": declared, "actual": frequency})
    actions = limits["max_action_steps"]
    seconds = limits["max_simulation_seconds"]
    cycles = limits["max_decision_cycles"]
    calls = limits["vlm"]["max_calls"]
    motion = positive(vlm.get("max_motion_seconds"), "vlm.max_motion_seconds", nullable=True)
    wait = max_wait_steps(evaluation)
    wall = limits["episode_wall_time_s"]

    def source(value):
        return "task_unlimited" if value is None else "task"

    return {
        "schema_version": 1,
        "scope": "episode",
        "task": {k: manifest.get(k) for k in ("id", "version")},
        "environment": environment,
        "robot_count": robot_count,
        "common": {
            "actions": _limit(actions),
            "simulation_seconds": _limit(seconds, source(seconds)),
            "wall_seconds": _limit(wall, "task" if wall is not None else "not_set"),
            "wall_guard_scope": "ready_observation_through_termination" if wall is not None else None,
            "control_frequency_hz": frequency,
            "physics_frequency_hz": 1 / dt if dt else None,
            "declared_control_frequency_hz": declared,
            "action_seconds_equivalent": actions / frequency if actions and frequency else None,
        },
        "vlm": {
            "decision_cycles": _limit(cycles, source(cycles)),
            "policy_calls": _limit(calls, source(calls)),
            "motion_seconds": _limit(motion, "task" if motion is not None else "policy_profile"),
            "wait_steps": _limit(wait, "task" if "max_wait_steps" in vlm else "platform_default"),
            "tokens": _limit(None, "not_set"),
            "request_attempts": _limit(None, "not_set"),
        },
        "warnings": warnings,
    }


def bind_policy_settings(package, settings):
    """Apply task-owned VLM limits while retaining model/account selection."""
    result = dict(settings)
    if not package:
        return result
    definition = task_definition(package)
    for field, key in (("policy_calls", "max_calls"), ("motion_seconds", "max_motion_seconds")):
        value = definition["vlm"][field]["value"]
        if value is not None or definition["vlm"][field]["source"] == "task_unlimited":
            result[key] = value
    return result


def effective_budget(package, route, settings=None):
    definition = task_definition(package)
    result = deepcopy(definition)
    result.update(family="vlm", route=route, provenance="evaluation_snapshot")
    limits = deepcopy(definition["vlm"])
    for field, key in (("policy_calls", "max_calls"), ("motion_seconds", "max_motion_seconds")):
        if limits[field]["source"] == "policy_profile" and settings and key in settings:
            limits[field] = _limit(settings[key], "policy_profile")
    result["limits"] = limits
    return result


def budget_for_config(config):
    if not config.task_package:
        return None
    return effective_budget(config.task_package, config.vlm_route, config.resolved_policy_settings())


def verify_runtime_budget(task, snapshot):
    """Refuse misleading action/cadence snapshots instead of changing task rules."""
    common = snapshot["common"]
    actions = common["actions"]["value"]
    if actions is not None and task.step_lim != actions:
        raise ValueError(
            "Task max_action_steps differs from its runtime step_lim; edit and save a consistent task version"
        )
    frequency = common["control_frequency_hz"]
    if frequency is not None and not math.isclose(float(task.obs_manager.collect_freq), frequency):
        raise ValueError("Saved control frequency differs from the loaded runtime observation cadence")
    physics = common["physics_frequency_hz"]
    if physics is not None:
        dt = float(task.sim.sim.get_physics_dt())
        if not math.isfinite(dt) or dt <= 0 or not math.isclose(1 / dt, physics):
            raise ValueError("Saved physics frequency differs from the loaded native runtime")


def policy_call_counts(directory):
    """Policy calls of each layout: the highest call number, less the HTTP 429 attempts the budget did not count.

    Missing evidence remains unknown.
    """
    from embodied_studio.evaluation.records.evaluation_results import read_json, read_lines

    counts = {}
    for path in Path(directory).glob("policy/**/calls.jsonl"):
        data = read_json(path.parent.parent / "configuration.json", {}) or {}
        layout = data.get("layout_id")
        rows = [row for row in read_lines(path) if type(row.get("call")) is int]
        if type(layout) is int and rows:
            exempt = {
                row["call"]
                for row in rows
                if row.get("budget_counted") is False and (row.get("failure") or {}).get("http_status") == 429
            }
            counts[layout] = max(counts.get(layout, 0), max(row["call"] for row in rows) - len(exempt))
    return counts


def verify_request_limits(package, request):
    """Reject changed or missing declarations from the selected Task Input."""

    expected = request.defaults
    package = Path(package)
    evaluation = _mapping(_yaml(package, "task.yml").get("evaluation"))
    actual = episode_limits(evaluation, require_actions=True)
    for key in ("max_action_steps", "max_simulation_seconds", "max_decision_cycles", "episode_wall_time_s"):
        if actual[key] != expected[key]:
            raise ValueError(
                f"Task Setting must preserve explicit input {key}={expected[key]!r}; no fallback or sentinel"
            )
    actual_vlm = actual["vlm"]
    if actual_vlm["max_calls"] != expected["vlm"]["max_calls"]:
        raise ValueError("Task Setting must preserve explicit vlm.max_calls, including null/unlimited")
    # Formal execution checks the native rates again when the saved task loads.
    manifest = json.loads((package / "task.json").read_text())
    _check_request_robot_selection(package, manifest, request.resolved_spec)
    frequency, dt = saved_rates(package, manifest)
    measured = {
        "control_frequency_hz": frequency,
        "physics_dt_seconds": dt,
        "physics_frequency_hz": 1 / dt if dt else None,
        "physics_steps_per_action": 1 / dt / frequency if dt and frequency else None,
    }
    for key, value in measured.items():
        declared = expected.get(key)
        if type(declared) in (int, float) and (
            type(value) not in (int, float) or not math.isclose(value, declared, rel_tol=1e-9)
        ):
            raise ValueError(f"Task Setting must preserve input {key}={declared!r} in its saved runtime configuration")
    return {
        "status": "passed",
        "input_digest": request.digest,
        "episode_wall_time_s": actual["episode_wall_time_s"],
        "max_calls": actual_vlm["max_calls"],
        "max_decision_cycles": actual["max_decision_cycles"],
    }


def _check_request_robot_selection(package, manifest, spec):
    from embodied_studio.simulation.robot_groups import robot_groups, saved_robot_configuration

    if manifest["id"] != spec["task"]["id"]:
        raise ValueError("Task Setting must preserve task.id from the resolved input")
    configs = saved_robot_configuration(package, manifest)
    if configs is None:
        raise ValueError("Task Setting must select a concrete robot configuration")
    groups = robot_groups(configs)
    required = [(row["id"], row["preset"]) for row in spec["robots"]]
    if [(group.identity, group.preset) for group in groups] != required:
        raise ValueError("The saved robot identities and presets must match the resolved input, in order")
    for group, row in zip(groups, spec["robots"], strict=True):
        choices = {"left", "right"} if row["active_arms"] == "both" else {row["active_arms"]}
        entries = [configs[int(name.removeprefix("robot"))] for name in group.scene_names]
        if group.preset == "arx_x5":
            enabled = {
                side for side, cfg in zip(("left", "right"), entries, strict=True) if not cfg.get("parked", False)
            }
        else:
            cfg = entries[0]
            selected = cfg.get("active_arms", "both")
            enabled = {"left", "right"} if selected == "both" else {selected}
            if cfg.get("parked", False):
                enabled = set()
        if enabled != choices:
            raise ValueError(f"Task Setting must preserve active_arms={row['active_arms']} for {group.identity}")
