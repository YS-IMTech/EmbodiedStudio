"""Resolve the fixed public Task Input fields before authoring starts."""

from copy import deepcopy
import math
from uuid import uuid4

from embodied_studio.simulation.robot_groups import MAX_EMBODIMENTS, ROBOT_ID, TEAM_PRESETS


def _fields(value, path, allowed, required=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    for name in value:
        if name not in allowed:
            raise ValueError(f"Unknown field {path}.{name}")
    for name in required:
        if name not in value:
            raise ValueError(f"Missing required field {path}.{name}")
    return value


def _list(value, path, *, minimum=0, maximum=None):
    if not isinstance(value, list) or len(value) < minimum or (maximum is not None and len(value) > maximum):
        count = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{path} must be a list with {count} entries")
    return value


def _choice(value, path, choices):
    if value not in choices:
        raise ValueError(f"{path} must be one of {', '.join(choices)}")


def _unique(items, path):
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} ids must be unique after applying defaults")


def resolve(document, *, text, identifier, positive, file_path, video_suffixes, task_id=None):
    """Return the effective specification and only the values supplied by Studio."""
    spec = deepcopy(document)
    provided_by_studio = {}

    def default(obj, key, value, path, source="platform_default"):
        if key not in obj:
            obj[key] = value
            provided_by_studio[f"{path}.{key}"] = source

    _fields(
        spec,
        "task.yaml",
        ("task", "scene", "robots", "references", "attachments", "evaluation"),
        ("task", "scene", "robots", "references", "evaluation"),
    )
    task = _fields(spec["task"], "task", ("title", "id"), ("title",))
    text(task["title"], "task.title")
    default(task, "id", task_id or uuid4().hex, "task", "platform_assigned")
    identifier(task["id"], "task.id")

    refs = _list(spec["references"], "references", minimum=1)
    for index, item in enumerate(refs):
        path = f"references[{index}]"
        _fields(item, path, ("id", "file", "role", "frame_time_s", "description"), ("file",))
        if len(refs) == 1:
            default(item, "id", "initial", path)
            default(item, "role", "initial", path)
        else:
            if "id" not in item:
                raise ValueError(f"Missing required field {path}.id for multiple references")
            default(item, "role", "initial" if item["id"] == "initial" else "detail", path)
        identifier(item["id"], f"{path}.id")
        _choice(item["role"], f"{path}.role", ("initial", "detail", "goal", "demonstration"))
        media = file_path(item["file"], f"{path}.file")
        if (len(refs) == 1 or item["id"] == "initial" or item["role"] == "initial") and (
            media.suffix.lower() in video_suffixes and "frame_time_s" not in item
        ):
            raise ValueError(f"Missing required field {path}.frame_time_s for an initial video")
        if "description" in item:
            text(item["description"], f"{path}.description")
    _unique(refs, "references")
    if len(refs) > 1 and not any(item["id"] == "initial" or item["role"] == "initial" for item in refs):
        raise ValueError("references must identify at least one initial scene reference")
    for index, item in enumerate(_list(spec.get("attachments", []), "attachments")):
        path = f"attachments[{index}]"
        _fields(item, path, ("file", "description"), ("file", "description"))
        file_path(item["file"], f"{path}.file")
        text(item["description"], f"{path}.description")

    scene = _fields(spec["scene"], "scene", ("description", "interactions"), ("description",))
    text(scene["description"], "scene.description")
    interactions = _list(scene.get("interactions", []), "scene.interactions")
    for index, item in enumerate(interactions):
        path = f"scene.interactions[{index}]"
        _fields(item, path, ("id", "description"), ("description",))
        default(item, "id", f"interaction{index}", path)
        identifier(item["id"], f"{path}.id")
        text(item["description"], f"{path}.description")
    _unique(interactions, "scene.interactions")

    robots = _list(spec["robots"], "robots", minimum=1, maximum=MAX_EMBODIMENTS)
    for index, item in enumerate(robots):
        path = f"robots[{index}]"
        _fields(item, path, ("id", "preset", "active_arms", "setup"), ("preset",))
        default(item, "id", f"robot{index}", path)
        if not isinstance(item["id"], str) or not ROBOT_ID.fullmatch(item["id"]):
            raise ValueError(f"{path}.id must start with a letter and use up to 48 letters, digits or underscores")
        _choice(item["preset"], f"{path}.preset", TEAM_PRESETS)
        default(item, "active_arms", "both", path)
        _choice(item["active_arms"], f"{path}.active_arms", ("left", "right", "both"))
        if "setup" in item:
            text(item["setup"], f"{path}.setup")
    _unique(robots, "robots")

    evaluation = _fields(
        spec["evaluation"],
        "evaluation",
        ("goal", "rules", "scoring", "episode", "policy_inputs"),
        ("goal", "episode", "policy_inputs"),
    )
    text(evaluation["goal"], "evaluation.goal")
    if "rules" in evaluation:
        text(evaluation["rules"], "evaluation.rules")
    default(evaluation, "scoring", {"description": "Score 100 on success and 0 otherwise."}, "evaluation")
    scoring = _fields(evaluation["scoring"], "evaluation.scoring", ("description",), ("description",))
    text(scoring["description"], "evaluation.scoring.description")
    path = "evaluation.episode"
    step = "max_action_steps"
    frequencies = ("control_frequency_hz", "physics_frequency_hz")
    limits = {"max_decision_cycles": True, "max_simulation_seconds": False, "episode_wall_time_s": False}
    episode = _fields(evaluation["episode"], path, (step, *limits, *frequencies, "vlm"), (step,))
    positive(episode[step], f"{path}.{step}", integer=True)
    for key, integer in limits.items():
        default(episode, key, None, path)
        if episode[key] is not None:
            positive(episode[key], f"{path}.{key}", integer=integer)
    motion_frequencies = (30, 120) if any(item["preset"] == "r1pro" for item in robots) else (25, 250)
    for key, hz in zip(frequencies, motion_frequencies):
        default(episode, key, hz, path, "robot_preset")
        positive(episode[key], f"{path}.{key}")
    steps_per_action = episode["physics_frequency_hz"] / episode["control_frequency_hz"]
    if steps_per_action < 1 or not math.isclose(steps_per_action, round(steps_per_action), rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{path}.physics_frequency_hz must be an integer multiple of control_frequency_hz")
    vlm_path = f"{path}.vlm"
    default(episode, "vlm", {}, path)
    vlm = _fields(episode["vlm"], vlm_path, ("max_calls",))
    default(vlm, "max_calls", None, vlm_path)
    if vlm["max_calls"] is not None:
        positive(vlm["max_calls"], f"{vlm_path}.max_calls", integer=True)

    path = "evaluation.policy_inputs"
    inputs = _fields(evaluation["policy_inputs"], path, ("instruction", "vlm_context"), ("instruction",))
    text(inputs["instruction"], f"{path}.instruction")
    default(inputs, "vlm_context", {}, path)
    path += ".vlm_context"
    media_keys = ("goal_reference_ids", "demonstration_reference_ids")
    context = _fields(inputs["vlm_context"], path, media_keys)
    ref_ids = {item["id"] for item in refs}
    for key in media_keys:
        default(context, key, [], path)
        selected = _list(context[key], f"{path}.{key}")
        if any(not isinstance(item, str) or item not in ref_ids for item in selected):
            raise ValueError(f"{path}.{key} must select existing reference ids")
        if len(set(selected)) != len(selected):
            raise ValueError(f"{path}.{key} must not contain duplicate ids")
    return spec, provided_by_studio
