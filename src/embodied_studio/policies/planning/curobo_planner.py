"""cuRobo v2 pose planning, joint-space planning and IK for a robot preset, in the robot's base frame."""

from copy import deepcopy

from embodied_studio.policies.planning.native.mesh_sdf_compat import install_mesh_query_bound

install_mesh_query_bound()

from curobo.batch_motion_planner import MotionPlannerCfg
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.motion_planner import MotionPlanner
import curobo.runtime as _curobo_runtime
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
import numpy as np
import torch
import transforms3d as t3d

from embodied_studio.policies.planning.native.curobo_compat import (
    install_collision_batching,
    interpolation_capacity,
    load_robot_planner_config,
    relocated_robot_kinematics,
)
from embodied_studio.policies.planning.planning_diagnostics import capture_ik_attempts, planning_diagnostics
from embodied_studio.simulation.geometry.rotations import calculate_target_pose

_curobo_runtime.cuda_graph_reset = True
install_collision_batching()


class CuroboPlanner:
    # Seeds of the standalone IK solver; MobilePlanner._solve compares the solutions of all of them.
    IK_SEEDS = 32

    def __init__(
        self,
        robot_origin_pose,
        active_joints_name,
        dt=None,
        yml_path=None,
        table_height=0.74,
        scene_model=None,
        native_robot_geometry=None,
        held_joints=None,
        num_trajopt_seeds=4,
        native_fixed_base=False,
        native_root_link=None,
    ):
        if yml_path is not None:
            self.yml_path = yml_path
        else:
            raise ValueError("CuroboPlanner yml_path is None")
        if type(num_trajopt_seeds) is not int or num_trajopt_seeds < 1:
            raise ValueError("Trajectory seed count must be a positive integer")
        self.num_trajopt_seeds = num_trajopt_seeds
        self.dt = dt
        self.robot_origin_pose = robot_origin_pose
        self.active_joints_name = active_joints_name
        # translate from baselink to arm's base
        yml_data = load_robot_planner_config(self.yml_path)
        self.frame_bias = yml_data["planner"]["frame_bias"]

        self.robot_cfg, self.scene_model = self._build_robot_and_scene_cfg(yml_data, table_height)
        self.robot_geometry = None
        if native_robot_geometry is not None:
            from embodied_studio.simulation.geometry.robot_collision import (
                apply_robot_geometry,
                collision_exclusions,
                refine_robot_sphere_cover,
            )

            kinematics = self.robot_cfg["robot_cfg"]["kinematics"]
            snapshot, poses = native_robot_geometry
            links = {entry["body"].rsplit("/", 1)[-1] for entry in snapshot["entries"]}
            self.robot_geometry = refine_robot_sphere_cover(snapshot, poses, collision_exclusions(kinematics, links))
            apply_robot_geometry(kinematics, self.robot_geometry, held_joints or {})
        if scene_model is not None:
            self.scene_model = deepcopy(scene_model)
        cspace_cfg = self.robot_cfg["robot_cfg"]["kinematics"].get("cspace", {})
        self.cspace_joint_names = list(cspace_cfg.get("joint_names", list(self.active_joints_name)))
        default_position = cspace_cfg.get("default_joint_position", None)
        if default_position is None:
            self.cspace_default_position = np.zeros(len(self.cspace_joint_names), dtype=np.float32)
        else:
            self.cspace_default_position = np.asarray(default_position, dtype=np.float32).reshape(-1)
        if self.cspace_default_position.shape[0] != len(self.cspace_joint_names):
            raise ValueError(
                "curobo cspace config mismatch: "
                f"{self.cspace_default_position.shape[0]} default joint positions for "
                f"{len(self.cspace_joint_names)} joints in {self.yml_path}"
            )
        self._active_to_cspace_idx = []
        for joint_name in self.active_joints_name:
            if joint_name not in self.cspace_joint_names:
                raise ValueError(
                    f"Active joint {joint_name} not found in curobo cspace joints {self.cspace_joint_names}"
                )
            self._active_to_cspace_idx.append(self.cspace_joint_names.index(joint_name))

        self.device_cfg = DeviceCfg()

        self.motion_planner = MotionPlanner(self._build_motion_planner_cfg())
        self.fixed_root_world_filter = None
        if native_fixed_base:
            if native_root_link != self.robot_cfg["robot_cfg"]["kinematics"]["base_link"]:
                raise ValueError("Native articulation root and planning root must agree")
            from embodied_studio.policies.planning.native.fixed_base_collision import install_fixed_root_world_filter

            self.fixed_root_world_filter = install_fixed_root_world_filter(
                self.motion_planner,
                self.robot_cfg["robot_cfg"]["kinematics"]["base_link"],
                native_fixed_base=native_fixed_base,
            )
        # Warm a nearby joint-space problem. FK-to-pose warmup may pick a distant
        # equivalent revolute branch and overflow interpolation buffers at small
        # physics timesteps before any user goal exists. No timing/limits change.
        self._warmup_single_cspace()

        planner_joint_names = list(self.motion_planner.joint_names)
        if planner_joint_names != self.cspace_joint_names:
            new_default = np.zeros(len(planner_joint_names), dtype=np.float32)
            for i, name in enumerate(planner_joint_names):
                if name in self.cspace_joint_names:
                    new_default[i] = self.cspace_default_position[self.cspace_joint_names.index(name)]
            self.cspace_joint_names = planner_joint_names
            self.cspace_default_position = new_default
            self._active_to_cspace_idx = [planner_joint_names.index(n) for n in self.active_joints_name]

        self.tool_frames = list(self.motion_planner.tool_frames)
        if not self.tool_frames:
            raise ValueError("No tool_frames found in curobo robot configuration.")

        self.ee_link = self.tool_frames[0]
        self._prewarm_pose_planning()

    def __del__(self):
        try:
            if hasattr(self, "ik_solver"):
                self.ik_solver.destroy()
            if hasattr(self, "motion_planner"):
                self.motion_planner.destroy()
        except Exception:
            pass

    def attach_ik_solver(self):
        """Build the standalone IK solver on this planner's robot and world, and return it."""
        self.ik_solver = InverseKinematics(self._build_ik_cfg())
        return self.ik_solver

    def _build_cspace_joint_values(self, active_joint_values):
        active_joint_values = np.asarray(active_joint_values, dtype=np.float32).reshape(-1)
        if active_joint_values.shape[0] != len(self.active_joints_name):
            raise ValueError(
                f"Joint state size {active_joint_values.shape[0]} does not match the "
                f"{len(self.active_joints_name)} active joints of the planner."
            )
        full_joint_values = self.cspace_default_position.copy()
        for src_idx, dst_idx in enumerate(self._active_to_cspace_idx):
            full_joint_values[dst_idx] = active_joint_values[src_idx]
        return full_joint_values

    def joint_state(self, joint_pos):
        """The cuRobo joint state of active joint positions, other cspace joints at their default."""
        cspace_pos = self._build_cspace_joint_values(joint_pos)
        device = self.device_cfg.device
        joint_pos_tensor = torch.as_tensor(cspace_pos, dtype=torch.float32, device=device).reshape(1, -1)
        return JointState.from_position(joint_pos_tensor, joint_names=self.cspace_joint_names)

    def _build_goal_pose(self, target_pose_p, target_pose_q):
        device = self.device_cfg.device
        pos = torch.as_tensor(target_pose_p, dtype=torch.float32, device=device).reshape(1, 3)
        quat = torch.as_tensor(target_pose_q, dtype=torch.float32, device=device).reshape(1, 4)
        return GoalToolPose.from_poses(
            {self.ee_link: Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=self.tool_frames,
            num_goalset=1,
        )

    def _goal_in_base(self, target_ee_pose, real_robot_pose):
        """The goal of a world-frame target in the arm base frame, frame bias included."""
        target_pose = deepcopy(target_ee_pose)
        target_pose = calculate_target_pose(real_robot_pose, self.robot_origin_pose, target_pose)
        # transformation from world to arm's base
        world_base_pose = np.array(self.robot_origin_pose, dtype=np.float32)
        world_target_pose = np.array(target_pose, dtype=np.float32)
        target_pose_p, target_pose_q = self.world_to_base(world_base_pose, world_target_pose)
        target_pose_p[0] += self.frame_bias[0]
        target_pose_p[1] += self.frame_bias[1]
        target_pose_p[2] += self.frame_bias[2]
        return self._build_goal_pose(target_pose_p, target_pose_q)

    def plan_path(
        self,
        curr_joint_pos,
        target_ee_pose,
        real_robot_pose,
    ):
        goal_tool_poses = self._goal_in_base(target_ee_pose, real_robot_pose)
        start_joint_states = self.joint_state(curr_joint_pos)

        # plan
        max_attempts = 5
        with capture_ik_attempts(self.motion_planner.ik_solver) as ik_attempts:
            result = self.motion_planner.plan_pose(
                goal_tool_poses=goal_tool_poses,
                current_state=start_joint_states,
                max_attempts=max_attempts,
                enable_graph_attempt=max_attempts,
            )

        # output
        res_result = {"diagnostics": planning_diagnostics(result, ik_attempts=ik_attempts)}
        if result is None or not self.succeeded(result.success):
            res_result["status"] = "Fail"
            return res_result
        res_result["status"] = "Success"
        res_result["position"] = self.active_trajectory(result.get_interpolated_plan())
        return res_result

    def plan_joint(
        self,
        start_joint_pos,
        goal_joint_pos,
    ):
        start_joint_state = self.joint_state(start_joint_pos)
        goal_joint_state = self.joint_state(goal_joint_pos)

        max_attempts = 5
        result = self.motion_planner.plan_cspace(
            current_state=start_joint_state,
            goal_state=goal_joint_state,
            max_attempts=max_attempts,
            enable_graph_attempt=0,
        )

        res_result = {"diagnostics": planning_diagnostics(result)}
        if result is None or not self.succeeded(result.success):
            res_result["status"] = "Fail"
            return res_result
        res_result["status"] = "Success"
        res_result["position"] = self.active_trajectory(result.get_interpolated_plan())
        return res_result

    def solve_ik_to_joint(
        self,
        curr_joint_pos,
        target_ee_pose,
        real_robot_pose,
    ):
        goal_tool_poses = self._goal_in_base(target_ee_pose, real_robot_pose)
        current_state = self.joint_state(curr_joint_pos)
        ik_result = self.ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            return_seeds=1,
        )

        if not self.succeeded(ik_result.success):
            return {
                "status": "Fail",
                "joint_names": self.active_joints_name,
            }
        joint_solution = self.active_joints(ik_result.js_solution)
        while joint_solution.ndim > 1:
            joint_solution = joint_solution[0]
        return {
            "status": "Success",
            "joint_names": self.active_joints_name,
            "joint_value": joint_solution,
        }

    def world_to_base(self, base_pose, target_pose):
        """
        transform target pose from world frame to base frame
        base_pose: np.array([x, y, z, qw, qx, qy, qz])
        target_pose: np.array([x, y, z, qw, qx, qy, qz])
        """
        base_p, base_q = base_pose[0:3], base_pose[3:]
        target_p, target_q = target_pose[0:3], target_pose[3:]
        rel_p = target_p - base_p
        wRb = t3d.quaternions.quat2mat(base_q)
        wRt = t3d.quaternions.quat2mat(target_q)
        result_p = wRb.T @ rel_p
        result_q = t3d.quaternions.mat2quat(wRb.T @ wRt)
        return result_p, result_q

    def _build_robot_and_scene_cfg(self, yml_data, table_height):
        """Translate a robot planning YAML into the cuRobo robot_cfg and the default table scene_model."""
        kinematics = relocated_robot_kinematics(
            yml_data.get("robot_cfg", {}).get("kinematics", {}),
            self.yml_path,
        )
        ee_link = kinematics.get("ee_link", None)
        tool_frames = kinematics.get("tool_frames", None)
        if tool_frames is None:
            if ee_link is None:
                raise ValueError(f"robot_cfg.kinematics in {self.yml_path} requires ee_link or tool_frames.")
            tool_frames = [ee_link]
        kinematics["tool_frames"] = list(tool_frames)
        kinematics["format_version"] = 2.0

        cspace = deepcopy(kinematics.get("cspace", {}))
        cspace_allowed = {
            "joint_names",
            "default_joint_position",
            "cspace_distance_weight",
            "null_space_weight",
            "null_space_maximum_distance",
            "max_acceleration",
            "max_jerk",
            "velocity_scale",
            "acceleration_scale",
            "jerk_scale",
            "position_limit_clip",
        }
        cspace = {k: v for k, v in cspace.items() if k in cspace_allowed}
        if "joint_names" not in cspace:
            cspace["joint_names"] = list(self.active_joints_name)
        if "default_joint_position" not in cspace:
            cspace["default_joint_position"] = [0.0 for _ in cspace["joint_names"]]
        kinematics["cspace"] = cspace

        kinematics_allowed = {
            "format_version",
            "base_link",
            "tool_frames",
            "collision_link_names",
            "collision_spheres",
            "collision_sphere_buffer",
            "extra_collision_spheres",
            "self_collision_ignore",
            "self_collision_buffer",
            "asset_root_path",
            "mesh_link_names",
            "lock_joints",
            "extra_links",
            "cspace",
            "urdf_path",
            "use_global_cumul",
            "grasp_contact_link_names",
        }
        kinematics = {k: v for k, v in kinematics.items() if k in kinematics_allowed}
        robot_cfg = {
            "robot_cfg": {"kinematics": kinematics},
            "load_dynamics": bool(yml_data.get("load_dynamics", False)),
        }

        # Default: 5cm-thick table; pose[2] is the cuboid centre, so the *top*
        # surface sits at table_height when centre = table_height - 0.025.
        scene_model = {
            "cuboid": {
                "table": {
                    "dims": [3.0, 3.0, 0.05],
                    "pose": [
                        0.0,
                        0.0,
                        float(table_height) - 0.025,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                },
            }
        }
        return robot_cfg, scene_model

    def _build_motion_planner_cfg(self):
        cfg = MotionPlannerCfg.create(
            robot=self.robot_cfg,
            scene_model=self.scene_model,
            device_cfg=self.device_cfg,
            num_ik_seeds=32,
            num_trajopt_seeds=self.num_trajopt_seeds,
            self_collision_check=True,
            use_cuda_graph=True,
            max_batch_size=1,
            multi_env=False,
            max_goalset=1,
        )
        if self.dt is not None:
            cfg.trajopt_solver_config.interpolation_dt = float(self.dt)
            # The pinned solver captures metric tensors at the initial buffer
            # shape. Its dynamic growth path does not resize every captured
            # field. Reserve the configured trajectory's entire possible time
            # span before capture. The vendor's 10,000 limit only guards dynamic
            # allocation; it is not a limit on an explicitly configured buffer.
            # This changes storage only, not timestep, speed limits or duration.
            from curobo._src.types.control_space import ControlSpace

            traj = cfg.trajopt_solver_config
            transition = traj.optimizer_rollout_configs[0].transition_model_cfg
            maximum_interval_dt = traj.maximum_trajectory_dt
            if transition.control_space in ControlSpace.bspline_types():
                intervals = ControlSpace.spline_total_knots(transition.control_space, transition.n_knots)
                # The optimizer dt is per interpolation step; exported knots
                # are separated by interpolation_steps of those timesteps.
                maximum_interval_dt *= transition.interpolation_steps
            else:
                intervals = transition.horizon - 1
            capacity = interpolation_capacity(intervals, maximum_interval_dt, float(self.dt))
            traj.interpolation_buffer_size = max(traj.interpolation_buffer_size, capacity)
        cfg.graph_planner_config = None
        return cfg

    def _build_ik_cfg(self):
        return InverseKinematicsCfg.create(
            robot=self.robot_cfg,
            scene_model=self.scene_model,
            device_cfg=self.device_cfg,
            num_seeds=self.IK_SEEDS,
            seed_solver_num_seeds=32,
            position_tolerance=0.001,
            orientation_tolerance=0.02,
            self_collision_check=True,
            use_cuda_graph=True,
            max_batch_size=1,
            multi_env=False,
            max_goalset=1,
        )

    def _warmup_single_cspace(self):
        current = self.motion_planner.default_joint_state.clone().unsqueeze(0)
        goal = current.clone()
        goal.position[..., 0] += 0.05
        self.motion_planner.plan_cspace(goal_state=goal, current_state=current, max_attempts=1)
        self.motion_planner.reset_seed()

    def _prewarm_pose_planning(self):
        """Capture the pose-planning CUDA graphs, which the joint-space warm-up does not exercise.

        Otherwise the first pose plan resets the graphs at run time (100-500 ms). Failures are best
        effort: the live planner reports its own error if pose planning is broken.
        """
        try:
            single_retract = self.motion_planner.default_joint_state.clone().unsqueeze(0)
            single_js = JointState.from_position(
                single_retract.position,
                joint_names=list(self.motion_planner.joint_names),
            )
            kin = self.motion_planner.compute_kinematics(single_js)
            goal = GoalToolPose.from_poses(
                kin.tool_poses.to_dict(), ordered_tool_frames=self.tool_frames, num_goalset=1
            )
            self.motion_planner.plan_pose(
                goal_tool_poses=goal,
                current_state=single_js,
                max_attempts=1,
            )
        except Exception:
            pass

    def succeeded(self, success):
        """Whether a cuRobo success flag, tensor or array reports any success."""
        if success is None:
            return False
        if isinstance(success, torch.Tensor):
            return bool(success.any().item())
        return bool(np.asarray(success).any())

    def active_joints(self, state):
        """The active-joint columns of a cuRobo joint state or trajectory, located by its joint names.

        cuRobo v2 returns every robot joint, locked gripper joints included, in
        its own order. A result whose names do not label each column or miss an
        active joint is refused; columns are never matched by their count.
        """
        values = np.asarray(state.position.detach().cpu())
        names = list(state.joint_names or [])
        if len(names) != values.shape[-1] or set(self.active_joints_name) - set(names):
            raise ValueError(
                f"cuRobo joint_names {names} do not label all {values.shape[-1]} columns "
                f"including the active joints {self.active_joints_name}"
            )
        return values[..., [names.index(name) for name in self.active_joints_name]]

    def active_trajectory(self, plan):
        """The active-joint samples of an interpolated cuRobo plan, one row per sample."""
        samples = self.active_joints(plan)
        while samples.ndim > 2:
            samples = samples[0]
        return samples.reshape(1, -1) if samples.ndim == 1 else samples
