"""The two MLLM motion modes, eef_step and curobo_continuous, and the one an evaluation uses."""

# Each motion mode with the title Studio shows for it.
MODE_TITLES = {"eef_step": "EEF step (default)", "curobo_continuous": "Continuous (CuRobo)"}
PUBLIC_MODES = tuple(MODE_TITLES)
DEFAULT_MODE = "eef_step"
# The feedback reason of a motion that eef_step shortened to its step limit.
STEP_LIMIT_REASON = "EEF_STEP step limit"


def validate_mode(mode):
    if not isinstance(mode, str) or mode not in PUBLIC_MODES:
        raise ValueError("Choose motion mode eef_step or curobo_continuous")
    return mode


def resolve_mode(config, settings):
    explicit = config.vlm_planning_mode
    return validate_mode(explicit if explicit is not None else settings["planning_mode"])
