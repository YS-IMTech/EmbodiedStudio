"""Two arm views backed by one R1 Pro articulation."""

from pathlib import Path

import numpy as np

from embodied_studio.simulation.environment.paths import ROBOTS_PATH
from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import (
    ARM_JOINTS,
    CUROBO_PRESET,
    GRIPPER_JOINTS,
    GRIPPER_TRAVEL_M,
)


class R1ProArm:
    side = None

    def __init__(self, cfg):
        self.robot_type = "arm"
        self.robot_name = "r1pro"
        self.default_root_pos = list(cfg.get("default_root_pos", [0.0, 0.0, 0.0]))
        self.default_root_rot = list(cfg.get("default_root_rot", [1.0, 0.0, 0.0, 0.0]))
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.robot_file = str(Path(ROBOTS_PATH) / "r1pro")
        self.urdf_path = str(Path(self.robot_file) / "urdf/r1pro.urdf")
        self.curobo_yml_path = str(Path(self.robot_file) / CUROBO_PRESET)
        self.SceneCfg = None
        self.ee_link_name = f"{self.side}_eef_link"
        self.arm_joints_name = list(ARM_JOINTS[self.side])
        self.gripper_joints_name = list(GRIPPER_JOINTS[self.side])
        self.gripper_move = {"sign": 1, "mimic": [0, 1, 0]}
        self.gripper_scale = [0.0, GRIPPER_TRAVEL_M]
        self.base_link = "base_link"
        self.delta_matrix = np.eye(3)
        self.ee_type = "gripper"
        self.camera = [
            {
                "name": "cam_wrist",
                "link": f"{self.side}_realsense_link",
                "source_camera": f"{self.side}_realsense_link/Camera",
                "pos": [0.0, 0.0, 0.0],
                "ori": [1.0, 0.0, 0.0, 0.0],
                # The BEHAVIOR R1 Pro observation uses square images. Preserve its
                # aspect and optical pose while rendering at a lower pixel count.
                "resolution": [640, 640],
            }
        ]
        if self.side == "left":
            self.camera.insert(
                0,
                {
                    "name": "cam_head",
                    "link": "zed_link",
                    "source_camera": "zed_link/Camera",
                    "pos": [0.0, 0.0, 0.0],
                    "ori": [1.0, 0.0, 0.0, 0.0],
                    "resolution": [640, 640],
                },
            )


class R1ProLeft(R1ProArm):
    side = "left"


class R1ProRight(R1ProArm):
    side = "right"
