"""Environment assembly shared by evaluation and the native draft-load check.

Import after AppLauncher and after selecting EMBODIED_STUDIO_TASK_PACKAGE.
"""

from collections.abc import Mapping, Sequence
import math
from pathlib import Path

# The ordinary dome of a task without scene_lighting; a dome scene_lighting fills omitted fields from it.
DEFAULT_DOME = {"type": "dome", "intensity": 600.0, "color": [1.0, 1.0, 1.0]}


def task_lighting(value=None):
    """Resolve the same ordinary dome used by native construction previews."""
    if value is None:
        value = DEFAULT_DOME
    if not isinstance(value, Mapping):
        raise ValueError("scene_lighting must be a mapping")
    if dict(value) == {"type": "none"}:
        return {"type": "none"}
    if value.get("type") != "dome" or set(value) - {"type", "intensity", "color"}:
        raise ValueError("Select dome lighting, or type: none to retain only authored lights")
    intensity = value.get("intensity", DEFAULT_DOME["intensity"])
    color = value.get("color", DEFAULT_DOME["color"])
    if not isinstance(color, Sequence) or isinstance(color, (str, bytes)):
        raise ValueError("Use a three-component light color")
    color = list(color)
    if (
        type(intensity) not in (int, float)
        or not math.isfinite(intensity)
        or intensity < 0
        or len(color) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in color)
    ):
        raise ValueError("Use finite nonnegative light intensity and three color values in [0, 1]")
    return {"type": "dome", "intensity": float(intensity), "color": [float(v) for v in color]}


def assemble_environment(eval_cfg, *, device):
    """Use the device resolved by AppLauncher in every native entry point.

    Task packages retain physics settings, while the launcher selects the
    execution device (including CUDA_VISIBLE_DEVICES remapping for this host).
    """
    from omegaconf import OmegaConf

    from embodied_studio.simulation.environment.io.load_file import load_yaml
    from embodied_studio.simulation.environment.paths import ENV_CONFIG_PATH
    from embodied_studio.tasks.loading import task_config_path

    root = Path(ENV_CONFIG_PATH)
    selected = eval_cfg["config"]
    sections = {
        name: load_yaml(str(root / name / (selected[name] + ".yml"))) for name in ("sim", "scene", "camera", "robot")
    }
    sections["task_env"] = load_yaml(str(task_config_path()))
    config = OmegaConf.create({**sections, "eval_cfg": eval_cfg})
    config.sim.device = device
    return config


def prepare_task_scoring(task):
    """Run the same authored scoring setup before a check or policy episode."""
    if not callable(getattr(task, "run_reward", None)):
        raise TypeError("Task must implement run_reward() for evaluation scoring setup")
    task.run_reward()
    task.get_score()


def episode_score_fraction(success, scores, env_idx):
    """Keep task-defined points independent of the binary completion result."""
    if scores is None:
        return 1.0 if success else 0.0
    value = float(scores[env_idx])
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Task episode score must be finite points in [0, 100]")
    return value / 100.0


def task_reward_values(task):
    """Read the evaluator's reward interface without advancing the simulation."""
    manager = validate_task_reward_manager(task)
    result = {}
    for key, values in (
        ("reward", manager.get_reward(final_check=False)),
        ("score", manager.get_score()),
    ):
        values = [float(value) for value in values]
        if len(values) != task.num_envs or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Task {key} must contain one finite value per environment")
        result[key] = values
    return result


def validate_task_reward_manager(task):
    """The platform owns the fixed hook contract; the task supplies its real scorer."""
    manager = getattr(task, "reward_manager", None)
    for name in ("init_state", "step", "get_reward", "get_score"):
        if not callable(getattr(manager, name, None)):
            raise TypeError(f"Task reward_manager must implement {name}()")
    return manager


def native_tensor_device(task_config, requested):
    """Select declared CPU contact tensors before AppLauncher/asset allocation.

    Rendering and GPU dynamics remain configured by the existing native scene
    bridge. This does not change physics cadence, task payload or model device.
    """
    import yaml

    path = Path(task_config)
    if path.is_file():
        task = yaml.safe_load(path.read_text()) or {}
        if task.get("contact_observations"):
            from embodied_studio.simulation.state.native_contact_reports import BACKEND

            backend = task.get("contact_readback", {})
            if backend.get("backend") == BACKEND:
                device = backend.get("tensor_device", requested)
                if not isinstance(device, str) or not device.startswith("cuda:"):
                    raise ValueError("Native report contacts require an explicit CUDA tensor device")
                return device
            asset = task.get("scene_asset")
            if isinstance(asset, str):
                from embodied_studio.tasks.core import safe_path

                physics_path = safe_path(path.parent, asset).parent / "physics.yml"
                if physics_path.is_file():
                    physics = yaml.safe_load(physics_path.read_text()) or {}
                    if physics.get("surface_bodies") or physics.get("volume_bodies"):
                        if not isinstance(requested, str) or not requested.startswith("cuda:"):
                            raise ValueError("Deformable contact tasks require CUDA tensors")
                        return requested
            return "cpu"
    return requested
