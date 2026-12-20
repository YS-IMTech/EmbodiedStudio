from copy import deepcopy

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveSceneCfg
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from embodied_studio.simulation.environment.isaac_rl_env import IsaacRLEnv
from embodied_studio.simulation.environment.robot_manager.control_manager import ControlManager, MetaControl
from embodied_studio.simulation.environment.robot_manager.robot_class.r1pro import R1ProLeft, R1ProRight
from embodied_studio.simulation.environment.robot_manager.robot_class.x5 import X5
from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import get_robot_config as r1pro_config
from embodied_studio.simulation.environment.robot_manager.robot_config.x5 import get_robot_config as x5_config
from embodied_studio.simulation.robot_groups import articulation_configs, articulation_names, robot_groups

ENV_REGEX_NAMESPACE = "{ENV_REGEX_NS}"
#: Each robot name's arm classes (two for a coupled robot) and its articulation configuration.
ROBOTS = {"r1pro": ((R1ProLeft, R1ProRight), r1pro_config), "x5": ((X5,), x5_config)}


class ParkedArm:
    """Keep selected joints at their saved initial positions.

    Install after native articulation initialization, including each task reset.
    Equal physical limits prevent external contact from driving a parked arm;
    hold() also replaces policy targets so its motors do not fight the lock.
    This writes limits/targets, never joint positions during an episode.
    """

    def __init__(self, articulation, joint_ids):
        self.articulation = articulation
        self.joint_ids = list(joint_ids)
        if not self.joint_ids or len(set(self.joint_ids)) != len(self.joint_ids):
            raise ValueError("A parked arm requires distinct, nonempty joint indices")
        if any(type(i) is not int or i < 0 or i >= articulation.num_joints for i in self.joint_ids):
            raise ValueError("Parked joint index is outside this articulation")
        self.positions = articulation.data.default_joint_pos[:, self.joint_ids].clone()
        if not self.positions.isfinite().all():
            raise ValueError("Parked joint positions must be finite")
        limits = articulation.data.joint_pos_limits[:, self.joint_ids].clone()
        limits[..., 0] = self.positions
        limits[..., 1] = self.positions
        articulation.write_joint_position_limit_to_sim(limits, joint_ids=self.joint_ids)
        self.hold()

    def hold(self, env_ids=None):
        positions = self.positions if env_ids is None else self.positions[env_ids]
        self.articulation.set_joint_position_target(positions, joint_ids=self.joint_ids, env_ids=env_ids)
        self.articulation.set_joint_velocity_target(
            positions.new_zeros(positions.shape), joint_ids=self.joint_ids, env_ids=env_ids
        )


class RobotManager:
    def __init__(self, num_envs: int, config: DictConfig, dt):
        self.sim: IsaacRLEnv = None
        self.control_manager = ControlManager(num_envs=num_envs, robot_manager=self)
        self.num_envs = num_envs
        self.robots_cfg = config.get("robots", [])
        self.embodiment_groups = robot_groups(self.robots_cfg)
        self.group_for_arm = {index: group for group in self.embodiment_groups for index in group.arm_indices}
        self.dt = dt

        self.robot_list = []
        self.robot_key = []
        self.target_arm_nums = 0
        self.use_scene_cfg = []
        self.parked_arms = {}
        for idx, cfg in enumerate(self.robots_cfg):
            parked = cfg.get("parked", False)
            if type(parked) is not bool:
                raise ValueError("Robot parked must be a boolean")
            if not cfg.get("coupled", False):
                robot = self._get_robot(cfg, idx)
                robot.parked = parked
                self.robot_list.append(robot)
                self.use_scene_cfg.append(True)
                robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if robot.type == "target" else 0
            else:
                left_robot, right_robot = self._get_robot(cfg, idx)
                active = cfg.get("active_arms", "both")
                if active not in ("left", "right", "both"):
                    raise ValueError("Coupled robot active_arms must be left, right or both")
                left_robot.parked = parked or active == "right"
                right_robot.parked = parked or active == "left"
                self.robot_list.append(left_robot)
                self.use_scene_cfg.append(True)
                self.robot_list.append(right_robot)
                self.use_scene_cfg.append(False)
                left_robot.type = cfg.get("type", "target")
                right_robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if left_robot.type == "target" else 0
                self.target_arm_nums += 1 if right_robot.type == "target" else 0

        self._set_robot_obs_name()

    def get_robot_obs_name(self):
        obs_list = []
        for idx, robot in enumerate(self.robot_list):
            obs_list.append(self.process_name(robot.arm_name))
            obs_list.append(self.process_name(robot.gripper_name))
        return obs_list

    def initial_jaw_goal(self, robot, key):
        """The jaw's drive goal at reset: fully open, unless it starts short of open on what it holds.

        A jaw that starts short of open (``initial_joints``) is closed from the first step, so it
        clamps the held object with the drive's force cap.
        """
        low, high = robot.gripper_scale
        opened, closed = (high, low) if robot.gripper_move["sign"] == 1 else (low, high)
        start = float(key.data.default_joint_pos[0, robot.gripper_joint_indices[0]])
        primary = opened if abs(start - opened) <= 1e-6 else closed
        mimic = robot.gripper_move["mimic"]
        return [primary, primary * mimic[1] + mimic[2]]

    def set_robot_init_pose(self):
        for idx, robot in enumerate(self.robot_list):
            key = self.robot_key[idx]
            if robot.robot_type == "arm":
                target_joints = key.data.default_joint_pos.clone()
                target_joints[:, robot.gripper_joint_indices] = torch.tensor(
                    self.initial_jaw_goal(robot, key), device=target_joints.device, dtype=target_joints.dtype
                )
                target_vel = key.data.default_joint_vel.clone()
                key.set_joint_position_target(target_joints)
                key.set_joint_velocity_target(target_vel)

    def set_robot_init_state(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)

        state_dict = [{} for _ in range(len(env_idx_list))]
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "arm":
                joint_list = self.get_joint(robot=robot)
                goal = self.initial_jaw_goal(robot, self.robot_key[idx])
                gripper_list = [list(goal) for _ in range(len(joint_list))]
                for env_idx in env_idx_list:
                    state_dict[env_idx][self.process_name(robot.arm_name)] = {
                        "position": joint_list[env_idx],
                        "velocity": [0.0] * len(joint_list[env_idx]),
                    }
                    state_dict[env_idx][self.process_name(robot.gripper_name)] = {
                        "position": gripper_list[env_idx],
                        "velocity": [0.0] * len(gripper_list[env_idx]),
                    }

        for env_idx in env_idx_list:
            self.control_manager.update_prev_control(env_idx, MetaControl(state_dict[env_idx]))

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        link_name = robot.ee_link_name
        return self.get_link_pose(
            robot,
            link_name=link_name,
            env_idx_list=env_idx_list,
            is_relative=is_relative,
        )

    def get_link_pose(self, robot, link_name, env_idx_list=None, is_relative=False):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        entity_link = key.body_names
        env_origin_pos = deepcopy(self.scene.env_origins)
        link_pose = key.data.body_link_pose_w.clone()

        if link_name not in entity_link:
            raise ValueError(f"Link name {link_name} not found in robot {robot.robot_name}")

        link_idx = entity_link.index(link_name)
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                pose = deepcopy(link_pose[env_idx][link_idx])
                if not is_relative:
                    results[env_idx] = np.array(pose.cpu())
                else:
                    origin_pos = env_origin_pos[env_idx]
                    # pose: [x, y, z, qw, qx, qy, qz] in world frame
                    # origin_pos: [x, y, z] of env origin in world frame
                    # relative position = world_pos - origin_pos (origin has translation only)
                    rel_pose = pose.clone()
                    rel_pose[:3] = rel_pose[:3] - origin_pos
                    results[env_idx] = np.array(rel_pose.cpu())

            else:
                results[env_idx] = None
        return results

    def get_joint(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        arm_indices = robot.arm_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][arm_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        gripper_indices = robot.gripper_joint_indices
        joint_state = key.data.joint_pos.clone()
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                joints = deepcopy(joint_state[env_idx][gripper_indices])
                results[env_idx] = np.array(joints.cpu())
            else:
                results[env_idx] = None
        return results

    def process_name(self, name):
        if name.endswith("_state"):
            return name
        else:
            return name + "_joint_state"

    def gripper_robot(self, key):
        """The robot whose gripper the control or observation key names, or None for any other key."""
        for robot in self.robot_list:
            if self.process_name(robot.gripper_name) == key:
                return robot
        return None

    def control_robot(
        self,
        meta_control_list=None,
    ):
        sim = self.sim.sim
        scene = self.scene
        num_envs = scene.num_envs
        plan_num, plan_lst = 0, []
        for env_idx in range(num_envs):
            if isinstance(meta_control_list[env_idx], MetaControl):
                plan_num += 1
                plan_lst.append(env_idx)
        for robot in self.robot_list:
            if robot.robot_type == "arm":
                action_dim = len(robot.arm_joint_indices)
                gripper_dim = len(robot.gripper_joint_indices)
                arm = self.robot_key[self.robot_list.index(robot)]
                lock = self.parked_arms.get(self.robot_list.index(robot))
                if lock is not None:
                    # Keep the dual-arm observation/action contract, but consume
                    # no policy targets for the task-declared inactive arm.
                    lock.hold()
                    continue
                arm_position = torch.zeros((plan_num, action_dim), device=sim.device, dtype=torch.float32)
                arm_velocity = torch.zeros((plan_num, action_dim), device=sim.device, dtype=torch.float32)
                gripper_position = torch.zeros((plan_num, gripper_dim), device=sim.device, dtype=torch.float32)

                for id, env_idx in enumerate(plan_lst):
                    meta_control = meta_control_list[env_idx].get_action(
                        self,
                        env_idx=env_idx,
                    )  # get action dict
                    arm_position[id] = torch.tensor(
                        meta_control[self.process_name(robot.arm_name)]["position"],
                        device=sim.device,
                        dtype=torch.float32,
                    )
                    arm_velocity[id] = torch.tensor(
                        meta_control[self.process_name(robot.arm_name)]["velocity"],
                        device=sim.device,
                        dtype=torch.float32,
                    )
                    gripper_position[id][:] = torch.tensor(
                        meta_control[self.process_name(robot.gripper_name)]["position"],
                        device=sim.device,
                        dtype=torch.float32,
                    )

                env_ids = torch.tensor(plan_lst, dtype=torch.int32, device=arm_velocity.device)
                arm.set_joint_position_target(arm_position, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
                arm.set_joint_velocity_target(arm_velocity, joint_ids=robot.arm_joint_indices, env_ids=env_ids)  # arm
                arm.set_joint_position_target(
                    gripper_position,
                    joint_ids=robot.gripper_joint_indices,
                    env_ids=env_ids,
                )  # gripper

    def reset(self, *, restore_state: bool = False):
        self.control_manager.reset()
        if self.robot_key is None or len(self.robot_key) == 0:
            self._setup_robot_key()
        if restore_state:
            # Fixed tasks restore the declared preset directly at the episode
            # boundary. Driving toward it for hidden settling steps changes
            # nearby cloth, liquid and articulated mechanisms.
            restored = set()
            for key in self.robot_key:
                if id(key) in restored:
                    continue
                restored.add(id(key))
                key.reset()
                if not key.is_fixed_base:
                    state = key.data.default_root_state.clone()
                    state[:, :3] += self.scene.env_origins
                    key.write_root_pose_to_sim(state[:, :7])
                    key.write_root_velocity_to_sim(state[:, 7:])
                key.write_joint_state_to_sim(key.data.default_joint_pos.clone(), key.data.default_joint_vel.clone())
                key.set_joint_effort_target(torch.zeros_like(key.data.default_joint_pos))
        self.set_robot_init_pose()
        self.parked_arms = {}
        for idx, robot in enumerate(self.robot_list):
            if robot.parked:
                if robot.robot_type != "arm":
                    raise ValueError("Parked control supports robot arms only")
                self.parked_arms[idx] = ParkedArm(
                    self.robot_key[idx], list(robot.arm_joint_indices) + list(robot.gripper_joint_indices)
                )

    def _load_camera_cfg(self, config: DictConfig):
        was_struct = OmegaConf.is_struct(config)
        OmegaConf.set_struct(config, False)

        def _apply_camera_cfg(camera_cfg: dict, target_cfg: dict, robot_mount_name: str):
            target_cfg["mount_link"] = f"{robot_mount_name}/{camera_cfg['link']}"
            if camera_cfg.get("source_camera"):
                target_cfg["source_camera"] = f"{robot_mount_name}/{camera_cfg['source_camera']}"
                target_cfg["resolution"] = list(camera_cfg["resolution"])
            pos = camera_cfg.get("pos", None)
            if pos is not None:
                target_cfg["pos"] = pos
            ori = camera_cfg.get("ori", None)
            if ori is not None:
                target_cfg["ori"] = ori
            type = camera_cfg.get("type", None)
            if type is not None:
                target_cfg["type"] = type
            mesh = camera_cfg.get("mesh", None)
            if mesh is not None:
                target_cfg["mesh"] = mesh

        try:
            if len(self.embodiment_groups) > 1:
                from embodied_studio.simulation.robot_groups import desktop_head_camera

                # An unprefixed head camera is a calibration template for ARX
                # members. Explicit per-robot head cameras remain untouched.
                head_template = config.pop("cam_head", None)
                if head_template is not None:
                    head_template = OmegaConf.to_container(head_template, resolve=True)
                for group in self.embodiment_groups:
                    name = group.identity + "_cam_head"
                    if group.preset == "arx_x5" and name not in config:
                        robot = self.robot_list[group.arm_indices[0]]
                        config[name] = desktop_head_camera(list(robot.entity_origin_pose), head_template)
            # wrist camera
            scene_names = articulation_names(self.use_scene_cfg)
            for i, robot in enumerate(self.robot_list):
                if robot.type != "target":
                    continue
                robot_mount_name = scene_names[i]
                camera_cfg = getattr(robot, "camera", None)
                if camera_cfg is None:
                    continue

                for camera in camera_cfg:
                    name = camera.get("name", None)
                    if name.endswith("_wrist"):
                        if len(self.embodiment_groups) > 1:
                            group = self.group_for_arm[i]
                            side = "left" if group.arm_indices.index(i) == 0 else "right"
                            camera_name = f"{group.identity}_cam_{side}_wrist"
                        elif self.target_arm_nums == 1:
                            camera_name = name
                        elif self.target_arm_nums == 2:
                            camera_name = (
                                name.replace("cam_", "cam_left_", 1)
                                if i == 0
                                else name.replace("cam_", "cam_right_", 1)
                            )
                        else:
                            camera_name = f"{name}{i}"
                    elif not self.use_scene_cfg[i]:
                        continue
                    else:
                        camera_name = (
                            f"{self.group_for_arm[i].identity}_{name}" if len(self.embodiment_groups) > 1 else name
                        )

                    config[camera_name] = {
                        "camera": {},
                    }
                    _apply_camera_cfg(
                        camera,
                        config[camera_name]["camera"],
                        robot_mount_name,
                    )
        finally:
            OmegaConf.set_struct(config, was_struct)

    def _setup_robot_key(self):
        self.robot_key = [self.scene[name] for name in articulation_names(self.use_scene_cfg)]
        for idx, robot in enumerate(self.robot_list):
            robot.gripper_joint_indices, gripper_names = self.robot_key[idx].find_joints(robot.gripper_joints_name)
            robot.gripper_joints_name = gripper_names

            if robot.robot_type == "arm":
                robot.arm_joint_indices, arm_names = self.robot_key[idx].find_joints(robot.arm_joints_name)
                robot.arm_joints_name = arm_names

    def initialize(self, sim: IsaacRLEnv):
        self.sim = sim
        self.scene = sim.scene
        for idx, cfg in enumerate(self.robots_cfg):
            if cfg["robot_name"] == "r1pro":
                from pathlib import Path

                from embodied_studio.simulation.environment.paths import ROBOTS_PATH
                from embodied_studio.simulation.environment.robot_manager.robot_config.r1pro import (
                    configure_native_collisions,
                )

                for env_id in range(self.num_envs):
                    prim_path = f"/World/envs/env_{env_id}/robot{idx}"
                    # Before cloning, only the source environment may exist.
                    if sim.sim.stage.GetPrimAtPath(prim_path):
                        configure_native_collisions(sim.sim.stage, prim_path, Path(ROBOTS_PATH) / "r1pro/r1pro.yaml")

    def close(self):
        self.control_manager.reset()
        self.parked_arms.clear()
        self.robot_key.clear()

    def _get_SceneCfg(self, num_envs, env_spacing):
        scene_cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=False)
        for name, robot_cfg in articulation_configs(self.robot_list, self.use_scene_cfg).items():
            setattr(scene_cfg, name, robot_cfg)
        return scene_cfg

    def _set_robot_obs_name(self):
        if self.target_arm_nums == 1:
            other_idx = 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = "arm"
                    robot.gripper_name = "ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        elif self.target_arm_nums == 2:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    if target_idx == 0:
                        robot.arm_name = "left_arm"
                        robot.gripper_name = "left_ee"
                        target_idx += 1
                    elif target_idx == 1:
                        robot.arm_name = "right_arm"
                        robot.gripper_name = "right_ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        else:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = f"arm{target_idx}"
                    robot.gripper_name = f"ee{target_idx}"
                    target_idx += 1
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1

    def _attach_scene_cfg(self, scene_cfg, robots, idx: int, cfg: dict):
        """
        Attach IsaacLab SceneCfg to robot instances.

        For single robot:
            robots[0] is the robot itself.

        For dual robots:
            robots[0] is left_robot.
            The scene init pose uses left_robot.entity_origin_pose by default.
        """
        if not isinstance(robots, tuple):
            robots = (robots,)

        # Default rule:
        # - single robot: use robot.entity_origin_pose
        # - dual robot: use left_robot.entity_origin_pose
        base_pose = robots[0].entity_origin_pose
        if cfg is not None and "enabled_self_collisions" in cfg:
            scene_cfg = scene_cfg.replace(
                spawn=scene_cfg.spawn.replace(
                    articulation_props=scene_cfg.spawn.articulation_props.replace(
                        enabled_self_collisions=cfg["enabled_self_collisions"]
                    )
                )
            )

        joint_pos = dict(scene_cfg.init_state.joint_pos)
        if cfg is not None and "initial_joints" in cfg:
            robot_name = cfg["robot_name"]
            initial = {str(name): float(value) for name, value in dict(cfg["initial_joints"]).items()}
            unknown = sorted(set(initial) - set(joint_pos))
            if unknown or not all(np.isfinite(list(initial.values()))):
                raise ValueError(f"{robot_name} initial_joints must give finite values for its own joints: {unknown}")
            joint_pos.update(initial)
            # The second finger mirrors the first in the engine (a PhysX mimic joint), so both start alike.
            for robot in robots:
                first, second = robot.gripper_joints_name
                _, gain, offset = robot.gripper_move["mimic"]
                if abs(joint_pos[second] - (joint_pos[first] * gain + offset)) > 1e-9:
                    raise ValueError(
                        f"{robot_name} fingers are coupled: initial_joints must give {second} the {first} opening"
                    )
        scene_cfg = scene_cfg.replace(
            prim_path=f"{ENV_REGEX_NAMESPACE}/robot{idx}",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=base_pose[:3],
                rot=base_pose[-4:],
                joint_pos=joint_pos,
            ),
        )

        for robot in robots:
            robot.SceneCfg = scene_cfg

        return robots[0] if len(robots) == 1 else robots

    def _get_robot(self, cfg: dict, idx: int):
        robot_name = cfg.get("robot_name", None)
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        if robot_name not in ROBOTS:
            raise ValueError(f"No such robot: {robot_name}")

        robot_classes, robot_config = ROBOTS[robot_name]
        if bool(cfg.get("coupled", False)) != (len(robot_classes) == 2):
            raise ValueError(f"{robot_name} coupled configuration does not match its articulation preset")

        robots = tuple(robot_class(cfg=cfg) for robot_class in robot_classes)

        return self._attach_scene_cfg(robot_config(), robots=robots, idx=idx, cfg=cfg)
