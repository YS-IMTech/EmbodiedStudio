from typing import Any, List

from embodied_studio.simulation.environment.base_env import DEFAULT_SIM_DEVICE, BaseEnv
from embodied_studio.simulation.environment.camera_manager.camera_manager import CameraManager
from embodied_studio.simulation.environment.robot_manager.control_manager import ControlSeq
from embodied_studio.simulation.environment.robot_manager.robot_manager import RobotManager


class TaskEnv(BaseEnv):
    def __init__(self, config, app, **kwargs):
        self.num_envs = config.sim.scene.num_envs
        self.env_spacing = config.sim.scene.env_spacing
        self.device = config.sim.get("device", DEFAULT_SIM_DEVICE)
        self.dt = config.sim.dt

        # RobotManager must be created before BaseEnv.__init__ because it
        # provides the InteractiveSceneCfg used to launch the simulation.
        self.robot_manager = RobotManager(num_envs=self.num_envs, config=config.robot, dt=self.dt)
        super().__init__(
            config.sim,
            app=app,
            interactiveSceneCfg=self.robot_manager._get_SceneCfg(num_envs=self.num_envs, env_spacing=self.env_spacing),
            **kwargs,
        )

        self.robot_manager._load_camera_cfg(config.camera)
        self.camera_manager = CameraManager(
            self.num_envs,
            config.camera,
            self.device,
            seeds_per_env=self.env_seeds,
        )
        from embodied_studio.simulation.environment.camera_manager.capture.tiled_capture_manager import (
            TiledCaptureManager,
        )

        self.capture_manager = TiledCaptureManager(self.num_envs, config.camera, self.camera_manager)

    def _setup_scene(self, sim):
        self.robot_manager.initialize(sim)
        super()._setup_scene(sim)

    def update_seed(self, seed: Any | None = None):
        super().update_seed(seed)
        self.camera_manager.update_env_seeds(self.env_seeds)

    def step(self, meta_control_list: List[ControlSeq]):
        self.robot_manager.control_robot(meta_control_list=meta_control_list)

    def close(self):
        self.capture_manager.destroy()
        self.camera_manager.destroy()
        self.robot_manager.close()
        super().close()
