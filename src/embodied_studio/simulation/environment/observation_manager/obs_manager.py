import numpy as np

from embodied_studio.simulation.environment.seeding import env_seed_list, seed_env


def gripper_fraction(robot, value):
    """A gripper joint value as the fraction of the gripper range that the observation reports."""
    low, high = robot.gripper_scale
    return (value - low) / (high - low) if robot.gripper_move["sign"] == 1 else (high - value) / (high - low)


class ObsManager:
    ANNOTATORS_TO_COLLECT = {"rgb": "color"}

    def __init__(
        self,
        obs_config,
        num_envs,
        dt,
        seeds_per_env=None,
        decimation: int = 1,
    ):
        if type(decimation) is not int or decimation < 1:
            raise ValueError("Simulation decimation must be a positive integer")
        self.obs_config = obs_config
        self.num_envs = num_envs
        self.dt = dt
        self.decimation = decimation
        self._seeds_per_env = env_seed_list(seeds_per_env, num_envs)
        self.robot_cfg = obs_config.get("robot", {})
        self.collect_freq = self.obs_config.get("collect_freq", 0)
        if self.collect_freq > 0:
            # One backend sim_step advances decimation physics steps. The
            # action loop must count backend calls, not repeat that factor.
            self.collect_interval = 1.0 / (self.dt * self.collect_freq * self.decimation)
        else:
            self.collect_interval = 0.0
        if not self.collect_interval.is_integer():
            raise ValueError("Collect Interval must be integer!")
        if self.collect_freq > 0 and self.collect_interval < 1:
            raise ValueError("Control cadence requires at least one complete backend step")

    def initialize(self, env):
        self.env = env
        self.robot_manager = env.robot_manager
        self.capture_manager = env.capture_manager
        self.camera_manager = env.camera_manager

        # gen_instruction checks the saved instruction and raises when it is unusable; the policy always
        # receives task.yml evaluation.instruction.
        for env_idx in range(self.num_envs):
            env.gen_instruction(env_idx=env_idx)
        self.reset()

    def reset(self):
        instruction = self.env.task_evaluation["instruction"]
        self.instruction = []
        for env_idx in range(self.num_envs):
            # Replays depend on this reseed (construction-time seeds).
            seed_env(self._seeds_per_env, env_idx)
            self.instruction.append(instruction)

    def render_for_capture(self):
        """Render until the camera buffers hold the current physics state.

        Call this instead of a bare ``env.render()`` right before ``get_obs``. The SDG dispatcher must deliver one
        frame after the physics step before images are read; that is exact with the zero-delay Kit settings that
        the entrypoints enable, and render_sync requires one more if they are absent.
        """
        from embodied_studio.simulation.environment.camera_manager.capture.render_sync import wait_for_latest_cameras
        from embodied_studio.simulation.environment.camera_manager.mounted_cameras import render_calibrated_cameras

        def render():
            wait_for_latest_cameras(self.env)

        render_calibrated_cameras(self.camera_manager, self.robot_manager, self.capture_manager, render)

    def get_obs(self, env_idx_list=None):  # batch
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)
        obs = dict()
        for env_idx in env_idx_list:
            obs[env_idx] = dict()
            obs[env_idx]["vision"] = dict()
            obs[env_idx]["state"] = dict()
            obs[env_idx]["action"] = dict()
            obs[env_idx]["instruction"] = self.instruction[env_idx]
        data = self.capture_manager.step(env_ids=env_idx_list)
        for ith, cam_data in enumerate(data):
            for annotator_name, env_list in cam_data.items():
                collect_name = self.ANNOTATORS_TO_COLLECT[annotator_name]
                for idx, env_idx in enumerate(env_idx_list):
                    camera_name = self.camera_manager.camera_names[env_idx][ith]
                    if camera_name not in obs[env_idx]["vision"]:
                        obs[env_idx]["vision"][camera_name] = dict()
                    obs[env_idx]["vision"][camera_name][collect_name] = env_list[idx]["data"]

                    if annotator_name == "rgb":
                        obs[env_idx]["vision"][camera_name][collect_name] = obs[env_idx]["vision"][camera_name][
                            collect_name
                        ][:, :, :3]

        for robot in self.robot_manager.robot_list:
            if robot.type != "target":
                continue
            if self.robot_cfg["joint_states"]:
                if robot.robot_type == "arm":
                    joints = self.robot_manager.get_joint(robot=robot, env_idx_list=env_idx_list)
                for env_idx in env_idx_list:
                    if robot.robot_type == "arm":
                        obs[env_idx]["state"][f"{robot.arm_name}_joint_state"] = joints[env_idx]
                        obs[env_idx]["action"][f"{robot.arm_name}_joint_state"] = joints[env_idx]

            if self.robot_cfg["world_ee_state"]:
                endpose = self.robot_manager.get_real_endpose(robot=robot, env_idx_list=env_idx_list)
                for env_idx in env_idx_list:
                    if self.robot_manager.target_arm_nums == 1:
                        obs[env_idx]["state"]["ee_pose"] = endpose[env_idx]
                    else:
                        name = robot.arm_name.split("_")[0]
                        obs[env_idx]["state"][f"{name}_ee_pose"] = endpose[env_idx]

        for env_idx in env_idx_list:
            for key, control in self.robot_manager.control_manager.prev_control[env_idx].items():
                robot = self.robot_manager.gripper_robot(key)
                if robot is None:
                    continue
                obs[env_idx]["action"][key] = [gripper_fraction(robot, control["position"][0])]
                if self.robot_cfg["joint_states"]:
                    # Proprioception is measured state, not the previous target.
                    actual = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx][0]
                    measured = gripper_fraction(robot, actual)
                    if not np.isfinite(measured):
                        raise ValueError("Nonfinite native gripper observation")
                    obs[env_idx]["state"][key] = [float(measured)]
        return obs
