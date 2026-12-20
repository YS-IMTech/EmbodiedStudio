import os

import numpy as np

from embodied_studio.simulation.environment.io.load_file import load_yaml
from embodied_studio.simulation.environment.paths import ROBOTS_PATH

# Finger speed (arx5-sdk opens the jaw at 0.3 m/s, 0.15 m/s per finger).
GRIPPER_SPEED_M_S = 0.15


class X5:
    def __init__(self, cfg: dict):
        self.robot_type = cfg.get("robot_type", None)
        self.robot_name = cfg.get("robot_name", None)
        self.default_root_pos = cfg.get("default_root_pos", None)
        self.default_root_rot = cfg.get("default_root_rot", None)
        self.SceneCfg = None
        self.robot_file = os.path.join(ROBOTS_PATH, self.robot_name)
        self.robot_args = load_yaml(os.path.join(self.robot_file, "robot_config.yml"))

        self.urdf_path = os.path.join(self.robot_file, self.robot_args.get("urdf_path"))
        self.curobo_yml_path = os.path.join(self.robot_file, "curobo_tmp.yml")
        self.ee_link_name = self.robot_args["ee_link"]
        self.arm_joints_name = self.robot_args["arm_joints_name"]
        self.gripper_move = self.robot_args["gripper_move"]
        self.gripper_joints_name = self.robot_args["gripper_joints_name"]
        self.gripper_scale = self.robot_args["gripper_scale"]
        # Finger speed, m/s of the primary jaw joint; the evaluation limits each commanded jaw step to it.
        self.gripper_speed = GRIPPER_SPEED_M_S
        self.base_link = self.robot_args.get("base_link", "base_link")
        self.delta_matrix = np.array(self.robot_args.get("delta_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.ee_type = self.robot_args.get("ee_type", "gripper")

        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.camera = self.robot_args.get("camera", None)
