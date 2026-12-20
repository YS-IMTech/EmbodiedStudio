"""Evaluation environment configuration: task-index overrides and robot action dimensions."""

import os

from embodied_studio.simulation.environment.io.load_file import load_yaml
from embodied_studio.simulation.environment.paths import ENV_CONFIG_PATH


def get_robot_action_dim_info(env_cfg):
    """The joint and gripper action sizes of every arm, in arm order, from the presets of the robot groups."""
    from embodied_studio.simulation.robot_groups import TEAM_PRESETS, robot_groups

    groups = robot_groups(env_cfg.get("robot", {}).get("robots", []))
    if any(group.preset not in TEAM_PRESETS for group in groups):
        raise ValueError("Unsupported robot action specification")
    arms = [size for group in groups for size in ([7, 7] if group.preset == "r1pro" else [6, 6])]
    return {"arm_dim": arms, "ee_dim": [1] * len(arms)}


def _task_setting(task_info, common_info, key, default):
    return task_info.get(key, common_info.get(key, default))


def process_config(env_cfg, task_name):
    from embodied_studio.simulation.robot_groups import DEFAULT_ROBOT_CONFIG, task_robot_config
    from embodied_studio.tasks.loading import task_package

    task_index_path = str(task_package() / "task_index.yml")
    info = load_yaml(task_index_path)
    task_info = info["tasks"].get(task_name, {})
    common_info = info.get("common", {})

    env_cfg["sim"]["render_interval"] = _task_setting(task_info, common_info, "render_interval", 10)

    default_scene = "default"
    scene_config = _task_setting(task_info, common_info, "scene_config", default_scene)
    if scene_config != default_scene:
        env_cfg.scene = load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", scene_config + ".yml"))

    default_camera = "camera_config"
    camera_config = _task_setting(task_info, common_info, "camera_config", default_camera)
    if camera_config != default_camera:
        env_cfg.camera = load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", camera_config + ".yml"))

    robot_config = task_robot_config(info, task_name)
    if robot_config != DEFAULT_ROBOT_CONFIG:
        env_cfg.robot = load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", robot_config + ".yml"))

    eval_num = task_info.get("eval_nums", common_info.get("eval_nums", 50))
    return env_cfg, eval_num
