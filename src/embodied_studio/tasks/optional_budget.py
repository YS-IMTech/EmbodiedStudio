"""Task-owned limits; optional bounds use null rather than a platform cap."""

from collections.abc import Mapping
import math


def positive(value, name, *, integer=False, nullable=False):
    """value when it is a positive finite number (an integer with integer=True); None too when nullable."""
    if value is None and nullable:
        return None
    if type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value) or value <= 0:
        kind = "integer" if integer else "number"
        raise ValueError(f"{name} must be a positive {kind}{' or null' if nullable else ''}")
    return value


def valid_limit(value):
    return value is None or (type(value) is int and value > 0)


def within_ceiling(value, ceiling):
    return valid_limit(value) and valid_limit(ceiling) and (ceiling is None or (value is not None and value <= ceiling))


def episode_limits(episode, *, require_actions=False):
    """Read task-owned episode limits without inventing budgets.

    Input task.yaml nests these fields under evaluation.episode; saved task.yml
    places them directly under evaluation. Both use this same resolver.
    """
    if not isinstance(episode, Mapping) or not isinstance(episode.get("vlm", {}), Mapping):
        raise ValueError("Episode limits and vlm must be mappings")
    vlm = episode.get("vlm", {})
    actions = positive(episode.get("max_action_steps"), "max_action_steps", integer=True, nullable=True)
    if require_actions and actions is None:
        raise ValueError("Declare a positive max_action_steps in the task package; there is no global action budget")
    calls = positive(vlm.get("max_calls"), "vlm.max_calls", integer=True, nullable=True)
    return {
        "max_action_steps": actions,
        "max_simulation_seconds": positive(
            episode.get("max_simulation_seconds"), "max_simulation_seconds", nullable=True
        ),
        "max_decision_cycles": positive(
            episode.get("max_decision_cycles"), "max_decision_cycles", integer=True, nullable=True
        ),
        "episode_wall_time_s": positive(episode.get("episode_wall_time_s"), "episode_wall_time_s", nullable=True),
        "vlm": {"max_calls": calls},
    }
