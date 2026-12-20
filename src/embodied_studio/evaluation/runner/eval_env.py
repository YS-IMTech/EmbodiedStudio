"""The evaluation environment: a saved task's class extended with layouts, recordings, scoring and records."""

from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np
import transforms3d as t3d

from embodied_studio.evaluation.runner.seed_manager import SeedManager
from embodied_studio.policies.control.gripper_command import drive_pair, drive_positions
from embodied_studio.simulation.environment.env_config import get_robot_action_dim_info
from embodied_studio.simulation.environment.io.video_writer import VideoStreamWriter, format_video_saved_message
from embodied_studio.simulation.environment.observation_manager.obs_manager import ObsManager


def create_eval_env(config, app, *, runtime_check=False, **kwargs):
    task_name = config.eval_cfg.get("task_name", None)
    if task_name is None:
        raise ValueError("Task name must be specified in eval_cfg!")

    from embodied_studio.tasks import loading as task_registry

    task_name, task_class = task_registry.load_task_class(task_name)
    config.eval_cfg["task_name"] = task_name

    class EvalEnv(task_class):
        def __init__(self, config, app, **kwargs):
            super().__init__(config, app, **kwargs)
            self.eval_cfg = config.eval_cfg
            self.config_name = self.eval_cfg.get("config_name", None)
            self.task_name = self.eval_cfg.get("task_name", None)
            self.eval_seed = self.eval_cfg.get("seed", 0)
            self.physx_monitor_enabled = bool(self.eval_cfg.get("physx_monitor_enabled", False))
            if self.physx_monitor_enabled:
                from embodied_studio.evaluation.runner.physx_warning_monitor import (
                    PhysXBrokenError,
                    PhysXFatalError,
                    get_monitor,
                )

                self._physx_get_monitor = get_monitor
                self._PhysXBrokenError = PhysXBrokenError
                self._PhysXFatalError = PhysXFatalError

            run_id = os.environ.get("EMBODIED_STUDIO_RUN_ID")
            if not run_id:
                run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                os.environ["EMBODIED_STUDIO_RUN_ID"] = run_id
            self.run_id = run_id
            from embodied_studio.evaluation.records.evaluation_results import run_directory

            self.save_dir = run_directory(self.task_name, self.config_name, self.eval_seed, run_id)

            # Temp dir for in-progress streaming videos.
            self._stream_dir = os.path.join(self.save_dir, "_stream")
            from embodied_studio.policies.observations.observations import ObservationPreview

            self._observation_preview = ObservationPreview(Path(self.save_dir) / "_live")
            self._preview_error_reported = False
            from embodied_studio.evaluation.records.execution_trace import ExecutionTrace

            self._execution_trace = ExecutionTrace(Path(self.save_dir) / "_actions")

            self.obs_config = deepcopy(self.eval_cfg.get("observation", {}))
            self.obs_manager = ObsManager(
                obs_config=self.obs_config,
                num_envs=self.num_envs,
                dt=self.dt,
                seeds_per_env=self.env_seeds,
                decimation=config.sim.decimation,
            )
            self._execution_budget_snapshot = None
            self._episode_budget_guard = None
            budget_path = os.environ.get("EMBODIED_STUDIO_EXECUTION_BUDGET")
            if budget_path and not runtime_check:
                with open(budget_path, encoding="utf-8") as stream:
                    self._execution_budget_snapshot = json.load(stream)

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            self.policy_termination_reason = None
            # Per-env streaming video writers: {env_idx: {camera_key: writer}}.
            # Only vision frames are streamed to disk, as they arrive.
            self.video_writers: dict[int, dict[str, VideoStreamWriter]] = {}
            # The physics step each stream last recorded: {(env_idx, camera_key): step}.
            self._recorded_steps: dict[tuple[int, str], int | None] = {}
            self.episode_nums = self.num_envs
            self.success_nums = 0
            self.fail_nums = 0
            self.total_score = 0

            self.current_env_seed_map: dict[int, int] = {}
            self.eval_result = {
                "success_rate": 0.0,
                "eval_time": 0,
                "score": 0.0,
                "details": {},
            }

            self.seed_manager = SeedManager(config.eval_cfg)

            self.seed_manager.init_eval()

            self.robot_action_dim_info = get_robot_action_dim_info(
                env_cfg={**self.eval_cfg, "robot": config.robot},
            )

        def close(self):
            self._abort_video_writers()
            self.obs_manager.reset()
            super().close()

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            self.obs_manager.initialize(self)

        def reset(self, seed=None, options=None):
            self._episode_budget_guard = None
            seed = list(seed)
            if len(seed) < self.num_envs:
                seed = seed + [None] * (self.num_envs - len(seed))

            real_indices = [i for i, s in enumerate(seed) if s is not None]
            safe_seed = seed[real_indices[0]] if real_indices else 0
            # Fill None positions with safe_seed: every environment needs a seed and a saved layout to check
            self.env_seeds = [s if s is not None else safe_seed for s in seed]

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            self.policy_termination_reason = None
            # Discard any writers left open by a previous (e.g. crashed)
            # batch before starting a fresh one.
            self._abort_video_writers()
            self.episode_nums = len(real_indices)

            self.current_env_seed_map = {}
            for idx in range(self.num_envs):
                self.seed_manager.check_layout(self.env_seeds[idx])
                if seed[idx] is None:
                    self.success[idx] = False
                    self.end_flag[idx] = True
                else:
                    self.current_env_seed_map[idx] = seed[idx]

            super().reset(seed=self.env_seeds, options=options)
            self.obs_manager.reset()  # Reset observation manager for the next episode
            self.setup_scene()
            self.robot_manager.set_robot_init_state()
            self.finalize_task_reset()
            self.reward_manager.init_state()

            # The native simulation is created by the first reset. Check its
            # measured cadence after setup, on every reset, before policy access.
            if self._execution_budget_snapshot is not None:
                from embodied_studio.tasks.execution_budget import verify_runtime_budget

                verify_runtime_budget(self, self._execution_budget_snapshot)

        def setup_scene(self):
            self.prepare_fixed_evaluation()
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()

        def get_obs(self):
            return self.get_obs_batch(env_idx_list=[0])[0]

        def get_obs_batch(self, env_idx_list=None, last_frame=False):
            guard = self._episode_budget_guard
            if guard is not None:
                guard.ready()
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            if self.physx_monitor_enabled:
                self._check_endpose_finite(env_idx_list)
            self.obs_manager.render_for_capture()
            data = self.obs_manager.get_obs(env_idx_list=env_idx_list)
            data_list = []
            for env_idx in env_idx_list:
                if not self.end_flag[env_idx] or last_frame:
                    self._stream_vision(env_idx, data[env_idx])
                env_data = deepcopy(data[env_idx])
                env_data["env_idx"] = env_idx
                data_list.append(env_data)
            return data_list

        def eval_one_episode(self):
            from embodied_studio.policies.control.robot_evaluation import eval_one_episode

            eval_one_episode(self)

        def take_action(self, action):
            self.validate_action_dict(action)
            self.take_action_batch([action], env_idx_list=[0])

        def admit_control_interval(self):
            """Settle an expired boundary without executing or counting a new action.

            Observation capture and planning can cross the deadline after the
            previous interval's end check. Reuse normal settlement, including
            eligible full-score precedence; never reset or force a zero score.
            """
            guard = self._episode_budget_guard
            if guard is not None and any(
                not self.end_flag[index]
                and guard.reason(actions=self.take_action_cnt[index], frequency=self.obs_manager.collect_freq)
                for index in range(self.num_envs)
            ):
                self.is_episode_end()
            return not all(self.end_flag)

        def step_native_targets(self, requested, *, before_physics=lambda: None):
            """Advance one control interval for already-written native goals.

            Mobile and team executors write named robot targets together before
            calling this method. Bookkeeping, scoring, previews, recordings and
            execution evidence remain on the same evaluation path as desktop
            policies. This method never invokes a model or a planner.
            """
            if self.num_envs != 1:
                raise ValueError("Shared robot execution requires one environment")
            if self.end_flag[0] or self.take_action_cnt[0] >= self.step_lim:
                raise RuntimeError("Cannot execute targets after the episode has ended")
            if not self.admit_control_interval():
                return False
            from embodied_studio.evaluation.records.execution_trace import native_robot_state

            before = int(self.sim.sim.current_time_step_index)
            controls = []
            interval = int(self.obs_manager.collect_interval)
            if interval < 1:
                raise ValueError("Native execution requires a positive observation/control interval")
            self.take_action_cnt[0] += 1
            for _ in range(interval):
                before_physics()
                for lock in getattr(self.robot_manager, "parked_arms", {}).values():
                    lock.hold()
                current, seen = {}, set()
                for asset in self.robot_manager.robot_key:
                    if id(asset) in seen:
                        continue
                    seen.add(id(asset))
                    current[asset.cfg.prim_path] = {
                        "joint_names": list(asset.joint_names),
                        "positions": asset.data.joint_pos_target[0].detach().cpu().tolist(),
                        "velocities": asset.data.joint_vel_target[0].detach().cpu().tolist(),
                    }
                controls.append(current)
                self.sim.scene.write_data_to_sim()
                self.sim_step(render=False)
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
                self._check_endpose_finite([0])
            self.reward_manager.step(env_idx_list=[0])
            self.is_episode_end()
            self._execution_trace.action(
                0,
                self.take_action_cnt[0],
                requested,
                controls,
                before,
                native_robot_state(self, 0),
                float(self.reward_manager.get_score()[0]),
                self.end_flag[0],
            )
            # Capture every control interval, not only the intervals that end with a model decision.
            # is_episode_end already captured the final frame when it changed.
            if not self.end_flag[0]:
                self.get_obs()
            return True

        def take_action_batch(self, actions_list, env_idx_list=None):
            if not self.admit_control_interval():
                return False
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            control_info_list = []
            trace = self._execution_trace
            trace_actions = []
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            for idx, env_idx in enumerate(env_idx_list):
                action = actions_list[idx]
                self.validate_action_dict(action)
                targets = [robot for robot in self.robot_manager.robot_list if robot.type == "target"]
                if not any(self.robot_manager.process_name(robot.arm_name) in action for robot in targets):
                    raise ValueError(f"The action names no robot arm: {list(action)}")
                if self.take_action_cnt[env_idx] == self.step_lim or self.end_flag[env_idx]:
                    continue

                self.take_action_cnt[env_idx] += 1
                print(
                    f"env{env_idx} step: \033[92m{self.take_action_cnt[env_idx]} / {self.step_lim}\033[0m",
                    end="\r",
                )
                control_info = dict()
                for robot in targets:
                    key_name = self.robot_manager.process_name(robot.arm_name)
                    control_info[key_name] = {
                        "position": action[key_name],
                    }

                    key_name = self.robot_manager.process_name(robot.gripper_name)
                    if robot.ee_type == "gripper":
                        control_info[key_name] = {
                            "position": drive_positions(robot, np.clip(action[key_name][0], 0, 1))
                        }
                control_seq = self.process_control_info(control_info, env_idx)
                control_info_list.append(control_seq)
                trace_actions.append(
                    (
                        env_idx,
                        self.take_action_cnt[env_idx],
                        deepcopy(action),
                        deepcopy(control_seq),
                        self.sim.sim.current_time_step_index,
                    )
                )

            if len(control_info_list) > 0:
                execution_indices = env_idx_list
                self.robot_manager.control_manager.push(execution_indices, control_info_list)
                while not self.have_empty(execution_indices):
                    self.step(env_idx_list=execution_indices)
                    if self.physx_monitor_enabled:
                        self._check_physx_broken_envs()
                        self._check_endpose_finite(execution_indices)

            self.reward_manager.step(env_idx_list=env_idx_list)
            self.is_episode_end()
            from embodied_studio.evaluation.records.execution_trace import native_robot_state

            scores = self.reward_manager.get_score()
            for env_idx, index, requested, controls, before_step in trace_actions:
                trace.action(
                    env_idx,
                    index,
                    requested,
                    controls,
                    before_step,
                    native_robot_state(self, env_idx),
                    float(scores[env_idx]),
                    self.end_flag[env_idx],
                )

        def process_control_info(self, control_info, env_idx):
            """Expand one-step `control_info` into a per-step control sequence.

            This method returns a list with `interpolation_nums` control dicts
            (deep copies of the input), then overwrites arm/gripper positions
            frame by frame:

            - Arm joints: the first 80% (floor) steps interpolate linearly in
                joint space from the last executed target to the target; the
                last 20% hold the target. A repeated target is therefore held
                throughout the interval. The measured joints start the path
                only when no target has been executed since the reset.
            - Grippers: the primary scalar opening advances towards the goal by
                at most `robot.gripper_speed` times the step's duration per step,
                then holds the goal; mimic joints follow. It continues from the
                last executed target while that target is ahead of the measured
                opening towards the goal, and starts from the measured opening
                otherwise. Repeated last-executed drive goals retain their
                setpoint throughout the interval, including under load.
            - Gripper values are clamped to `robot.gripper_scale` to avoid
                out-of-range commands.

            Args:
                    control_info: One-step target control dict for a single env.
                    env_idx: Environment index used to read current robot states.

            Returns:
                    List[dict]: A control sequence of length `interpolation_nums`.
            """
            interpolation_nums = int(self.obs_manager.collect_interval)
            if interpolation_nums <= 0:
                return [deepcopy(control_info)]

            control_info_list = [deepcopy(control_info) for _ in range(interpolation_nums)]
            for robot in self.robot_manager.robot_list:
                key_name = self.robot_manager.process_name(robot.arm_name)
                if key_name in control_info.keys():
                    position = control_info[key_name]["position"]
                    # A loaded, pressing or blocked arm lags its drive target. Restarting every action
                    # from the measured joints would unload it at the start of each action, so the path
                    # continues from the last executed target.
                    previous = self.robot_manager.control_manager.prev_control[env_idx].get(key_name)
                    start = previous.get("position") if previous else None
                    if start is None or len(start) != len(position) or not np.all(np.isfinite(start)):
                        start = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if start is not None:
                        interp_count = int(np.floor(interpolation_nums * 0.8))

                        start_arr = np.array(start)
                        target_arr = np.array(position)

                        for i in range(interp_count):
                            alpha = (i + 1) / (interp_count + 1)
                            interp_pos = start_arr + alpha * (target_arr - start_arr)
                            control_info_list[i][key_name]["position"] = interp_pos.tolist()

                        for i in range(interp_count, interpolation_nums):
                            control_info_list[i][key_name]["position"] = target_arr.tolist()

                key_name = self.robot_manager.process_name(robot.gripper_name)
                if key_name in control_info.keys() and robot.ee_type == "gripper":
                    position = control_info[key_name]["position"][0]
                    current_position = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[
                        env_idx
                    ][0]
                    if current_position is not None:
                        scale = robot.gripper_scale
                        # A loaded jaw can deflect away from its finite drive goal.
                        # Reissuing that same goal must not unload it by restarting
                        # from the deflected measurement every action. Use only the
                        # last executed drive target; reset clears this cache.
                        previous = self.robot_manager.control_manager.prev_control[env_idx].get(key_name)
                        previous_position = previous.get("position") if previous else None
                        target = np.clip(position, scale[0], scale[1])
                        held = (
                            previous_position is not None
                            and len(previous_position) > 0
                            and np.isfinite(previous_position[0])
                            and np.isfinite(target)
                            and np.float32(previous_position[0]) == np.float32(target)
                        )
                        # New goals advance at the finger speed. They continue from the last
                        # executed target while it is ahead of the measured opening towards the
                        # goal, so a moving or blocked jaw's target stays continuous and a blocked
                        # jaw keeps pressing with its force cap; otherwise, as on a reversal, they
                        # start from the measured opening, so opening starts at once.
                        start = current_position
                        if (
                            previous_position is not None
                            and len(previous_position) > 0
                            and np.isfinite(previous_position[0])
                            and (previous_position[0] - current_position) * (target - current_position) > 0
                        ):
                            start = previous_position[0]
                        step = robot.gripper_speed * self.obs_manager.dt * self.obs_manager.decimation
                        for i in range(interpolation_nums):
                            reach = step * (i + 1)
                            value = target
                            if not held and abs(target - start) > reach:
                                value = np.clip(start + np.copysign(reach, target - start), scale[0], scale[1])
                            control_info_list[i][key_name]["position"] = drive_pair(robot, value)

            return control_info_list

        def validate_action_dict(self, action_dict: dict) -> None:
            """Validate that a policy action dict uses the expected per-arm keys
            and per-key dimensions for this robot.

            Args:
                action_dict: action mapping returned by the policy. Single-arm
                    robots use unprefixed keys (e.g. ``arm_joint_state``,
                    ``ee_joint_state``); bi-manual robots use ``left_``/``right_`` prefixes.

            Raises:
                ValueError: unexpected keys, forbidden prefixes, or wrong dimensions.
                TypeError: a value is not array-like.
            """
            arm_dims = deepcopy(self.robot_action_dim_info["arm_dim"])
            ee_dims = deepcopy(self.robot_action_dim_info["ee_dim"])

            if len(arm_dims) != len(ee_dims):
                raise ValueError(
                    f"robot_action_dim_info mismatch: len(arm_dim)={len(arm_dims)} != len(ee_dim)={len(ee_dims)}"
                )

            arm_count = len(arm_dims)

            if arm_count == 1:
                expected = {
                    "arm_joint_state": arm_dims[0],
                    "ee_joint_state": ee_dims[0],
                }
                forbidden_prefixes = ("left_", "right_")

            elif arm_count == 2:
                expected = {
                    "left_arm_joint_state": arm_dims[0],
                    "left_ee_joint_state": ee_dims[0],
                    "right_arm_joint_state": arm_dims[1],
                    "right_ee_joint_state": ee_dims[1],
                }
                forbidden_prefixes = ()
            else:
                raise ValueError(f"Unsupported arm count: {arm_count}")

            if forbidden_prefixes:
                bad_prefixed_keys = [k for k in action_dict.keys() if k.startswith(forbidden_prefixes)]
                if bad_prefixed_keys:
                    raise ValueError(f"Single-arm robot should not contain prefixed keys, but got: {bad_prefixed_keys}")
            unexpected_keys = [k for k in action_dict if k not in expected]
            if unexpected_keys:
                raise ValueError(f"Unexpected state keys: {unexpected_keys}")

            for key, expected_dim in expected.items():
                if key not in action_dict.keys():
                    continue
                value = action_dict[key]

                if not isinstance(value, (np.ndarray, list, tuple)):
                    raise TypeError(f"action_dict['{key}'] must be array-like, got {type(value)}")

                arr = np.asarray(value)

                if arr.ndim != 1:
                    raise ValueError(f"action_dict['{key}'] must be 1D, got shape {arr.shape}")

                if arr.shape[0] != expected_dim:
                    raise ValueError(
                        f"action_dict['{key}'] dim mismatch: expected {expected_dim}, got shape {arr.shape}"
                    )

        def step(self, env_idx_list):
            meta_control_list = self.robot_manager.control_manager.pop(env_idx_list)
            super().step(meta_control_list=meta_control_list)
            self.sim_step(render=False)

        def _check_physx_broken_envs(self):
            if not self.physx_monitor_enabled:
                return
            # Fatal kernel-failure short-circuit: the GPU solver has died and
            # nothing inside this process can recover. Surface immediately
            # so main.py can stop the run.
            monitor = self._physx_get_monitor()
            if monitor.is_fatal():
                raise self._PhysXFatalError(monitor.get_fatal_message())
            bad = monitor.get_broken_envs()
            new_bad = {i for i in bad if i < self.num_envs and not self.end_flag[i]}
            if new_bad:
                raise self._PhysXBrokenError(new_bad)

        def _check_endpose_finite(self, env_idx_list):
            """NaN backstop for the end-effector poses that get_obs reads.

            Carb's PhysX warnings are captured by PhysXWarningMonitor via fd
            interception. Kit/Carb rebinds its logger fd across
            env.close()/recreate cycles, so the monitor occasionally misses
            warnings.

            This method rechecks each robot's end-effector pose, and its
            rotation through delta_matrix, with np.isfinite. Any env that
            fails the check is treated as PhysX-broken and we raise
            PhysXBrokenError, so main.py stops the run as an invalid native
            state.
            """
            if not self.physx_monitor_enabled:
                return
            bad = set()
            for robot in self.robot_manager.robot_list:
                poses = self.robot_manager.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
                for env_idx in env_idx_list:
                    if env_idx >= self.num_envs or self.end_flag[env_idx]:
                        continue
                    ee_pose = poses.get(env_idx)
                    if ee_pose is None:
                        continue
                    if not np.isfinite(ee_pose).all():
                        bad.add(env_idx)
                        continue
                    try:
                        rot_3x3 = t3d.quaternions.quat2mat(ee_pose[-4:]) @ robot.delta_matrix
                    except Exception:
                        bad.add(env_idx)
                        continue
                    if not np.isfinite(rot_3x3).all():
                        bad.add(env_idx)
            if bad:
                self._physx_get_monitor().add_broken_envs(bad)
                raise self._PhysXBrokenError(bad)

        def run_eval(self):
            from embodied_studio.resources.runtime.runtime_config import prepare_task_scoring

            prepare_task_scoring(self)
            exist_envs = self.get_running_env_idx_list()
            # Allocate stable result identities before a batch can end out of
            # order. Invalid samples may leave gaps; they must not cause a
            # later episode to overwrite a durable terminal record.
            used_indices = [self.success_nums + self.fail_nums - 1]
            used_indices.extend(int(key) for key in self.eval_result["details"] if str(key).isdigit())
            used_indices.extend(
                int(path.stem[8:])
                for path in (Path(self.save_dir) / "_terminal").glob("episode-*.json")
                if path.stem[8:].isdigit()
            )
            first_index = max(used_indices) + 1
            self._terminal_indices = {env: first_index + offset for offset, env in enumerate(exist_envs)}
            self._confirmed_terminal_details = {}
            trace = self._execution_trace
            from embodied_studio.evaluation.records.execution_trace import native_robot_state

            for env_idx in exist_envs:
                trace.start(env_idx, int(self.env_seeds[env_idx]), native_robot_state(self, env_idx))
            from embodied_studio.simulation.episode_guard import EpisodeGuard

            self._episode_budget_guard = EpisodeGuard(self._execution_budget_snapshot)
            self.eval_one_episode()
            success = 0
            process_scores = self.reward_manager.get_score()
            self._commit_terminal_outcomes(exist_envs, process_scores)
            pending_finalization = []
            for env_idx in exist_envs:
                index = self._terminal_indices[env_idx]
                self.eval_result["details"][index] = deepcopy(self._confirmed_terminal_details[env_idx])
                episode_score = self.eval_result["details"][index]["score"]
                self.success[env_idx] = self.eval_result["details"][index]["success"]
                self.total_score += episode_score
                tag = "fail"
                if self.success[env_idx]:
                    success += 1
                    tag = "success"

                metrics = getattr(self, "episode_metrics", None)
                if callable(metrics):
                    detail = metrics(env_idx)
                    if not isinstance(detail, dict):
                        raise ValueError("Task episode metrics must be a JSON object")
                    json.dumps(detail, allow_nan=False)
                    self.eval_result["details"][index]["task_metrics"] = detail
                grasps = getattr(self, "surface_grasps", None)
                if grasps is not None:
                    self.eval_result["details"][index]["grasp_attachments"] = grasps.record()
                pending_finalization.append((index, env_idx, tag))

            fail = self.episode_nums - success
            self.success_nums += success
            self.fail_nums += fail
            eval_time = self.success_nums + self.fail_nums
            if eval_time > 0:
                self.eval_result["success_rate"] = self.success_nums / eval_time
                self.eval_result["score"] = self.total_score / eval_time * 100
            self.eval_result["eval_time"] = eval_time
            from embodied_studio.json_files import write_json

            result_path = Path(self.save_dir) / "_result.json"
            write_json(result_path, self.eval_result, ensure_ascii=False)
            # The task outcome is already durable. An encoder/trace failure
            # remains an infrastructure failure, but cannot erase that outcome.
            for index, env_idx, tag in pending_finalization:
                try:
                    self.eval_result["details"][index]["execution_trace"] = trace.finish(
                        env_idx, int(self.take_action_cnt[env_idx]), native_robot_state(self, env_idx)
                    )
                    write_json(result_path, self.eval_result, ensure_ascii=False)
                    video_path = os.path.join(self.save_dir, f"episode_{index:07d}.mp4")
                    self.eval_result["details"][index]["recordings"] = self.save_video(env_idx, video_path, tag)
                    write_json(result_path, self.eval_result, ensure_ascii=False)
                except BaseException as error:
                    self.eval_result["details"][index]["finalization_error"] = type(error).__name__
                    write_json(result_path, self.eval_result, ensure_ascii=False)
                    raise
            # Drop streams for envs not saved this batch.
            self._abort_video_writers()

        def _commit_terminal_outcomes(self, env_indices, process_scores):
            """Freeze actual normal outcomes before optional final sensing."""
            # Native qualification/control probes do not create eval records.
            indices = getattr(self, "_terminal_indices", None)
            if indices is None:
                return
            from embodied_studio.evaluation.records.evaluation_records import persist_terminal_outcome
            from embodied_studio.resources.runtime.runtime_config import episode_score_fraction

            for env_idx in env_indices:
                if env_idx in self._confirmed_terminal_details:
                    continue
                score = episode_score_fraction(self.success[env_idx], process_scores, env_idx)
                full_score = score == 1.0
                if full_score:
                    self.success[env_idx] = True
                detail = {
                    "layout_id": int(self.env_seeds[env_idx]),
                    "success": bool(self.success[env_idx]),
                    "score": score,
                    "executed_actions": int(self.take_action_cnt[env_idx]),
                    "control_frequency_hz": float(self.obs_manager.collect_freq),
                    "termination_reason": (
                        "success"
                        if self.success[env_idx]
                        else "action_budget"
                        if self.take_action_cnt[env_idx] >= self.step_lim
                        else self.policy_termination_reason or "task_or_policy_stop"
                    ),
                }
                reason = getattr(self, "episode_termination_reason", None)
                if callable(reason) and not full_score:
                    task_reason = reason(env_idx)
                    if task_reason is not None and (not isinstance(task_reason, str) or not task_reason.strip()):
                        raise ValueError("Task termination reason must be nonempty text")
                    if task_reason is not None:
                        detail["termination_reason"] = task_reason
                guard = self._episode_budget_guard
                if guard is not None:
                    detail["episode_guard"] = guard.report()
                    if guard.wall_fired and not self.success[env_idx]:
                        detail["task_termination_reason"] = detail["termination_reason"]
                        detail["termination_reason"] = "wall_guard"
                detail["terminal_outcome"] = persist_terminal_outcome(
                    self.save_dir, indices[env_idx], detail, ended=bool(self.end_flag[env_idx])
                )
                self._confirmed_terminal_details[env_idx] = detail

        def is_episode_end(self):
            guard = self._episode_budget_guard
            if guard is not None:
                for env_idx in range(self.num_envs):
                    if self.end_flag[env_idx]:
                        continue
                    reason = guard.reason(
                        actions=self.take_action_cnt[env_idx], frequency=self.obs_manager.collect_freq
                    )
                    if reason:
                        self.policy_termination_reason = reason
                        self.success[env_idx] = False
            pre_end_flag = deepcopy(self.end_flag)
            final_check = False
            for env_idx in range(self.num_envs):
                if self.take_action_cnt[env_idx] >= self.step_lim or (
                    not self.success[env_idx] and not self.end_flag[env_idx]
                ):
                    final_check = True
                    break
            reward_list = self.reward_manager.get_reward(final_check=final_check)
            scores = self.reward_manager.get_score()
            from embodied_studio.resources.runtime.runtime_config import episode_score_fraction

            for env_idx in range(self.num_envs):
                if self.end_flag[env_idx]:
                    continue
                full_score = episode_score_fraction(False, scores, env_idx) == 1.0
                if full_score or reward_list[env_idx] > 1 - 1e-3:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = True
                    if full_score and self.num_envs == 1:
                        self.policy_termination_reason = "success"
                    continue
                if self.take_action_cnt[env_idx] >= self.step_lim or not self.success[env_idx]:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = False

            end_flag_changed_list = [
                env_idx for env_idx in range(self.num_envs) if self.end_flag[env_idx] != pre_end_flag[env_idx]
            ]
            if guard is not None and all(self.end_flag):
                guard.finish()
            if len(end_flag_changed_list) > 0:
                self._commit_terminal_outcomes(end_flag_changed_list, scores)
                self.get_obs_batch(env_idx_list=end_flag_changed_list, last_frame=True)
            return all(self.end_flag)

        def get_running_env_idx_list(self):
            return [idx for idx in range(self.num_envs) if not self.end_flag[idx]]

        def _stream_vision(self, env_idx, frame):
            """Append this env's per-camera RGB frames to its ffmpeg streams.

            Only the vision ("color") data is recorded; writers are created
            lazily on the first frame (when the resolution is known) and write
            to temporary files until the episode outcome decides the name.
            """
            vision = frame.get("vision") if isinstance(frame, dict) else None
            if not vision:
                return
            if env_idx == 0:
                self._publish_scene_view()
                try:
                    self._observation_preview.publish(
                        vision,
                        action_step=self.take_action_cnt[env_idx],
                        simulation_time_s=self.sim.sim.current_time,
                    )
                except Exception as exc:
                    # A display failure must not change task execution/scoring.
                    if not self._preview_error_reported:
                        print(f"[Embodied Studio] Observation preview unavailable: {type(exc).__name__}: {exc}")
                        self._preview_error_reported = True
            writers = self.video_writers.setdefault(env_idx, {})
            fps = self.obs_manager.collect_freq
            physics_step = int(self.sim.sim.current_time_step_index)
            for cam_key, cam_data in vision.items():
                color = cam_data.get("color") if isinstance(cam_data, dict) else None
                if color is None:
                    continue
                color = np.ascontiguousarray(color)
                if color.ndim != 3 or color.shape[2] not in (3, 4):
                    continue
                if cam_key not in writers:
                    height, width, channels = color.shape
                    tmp_path = os.path.join(self._stream_dir, f"env{env_idx}_{cam_key}.tmp.mp4")
                    writers[cam_key] = VideoStreamWriter(tmp_path, height, width, channels, fps=fps)
                    self._recorded_steps[env_idx, cam_key] = None
                    from embodied_studio.json_files import write_json

                    write_json(
                        Path(tmp_path).with_suffix(".json"),
                        {
                            "file": str(Path(tmp_path).relative_to(self.save_dir)),
                            "env_index": env_idx,
                            "layout_id": int(self.env_seeds[env_idx]),
                            "camera": cam_key,
                            "encoder_pid": writers[cam_key].proc.pid,
                        },
                        ensure_ascii=False,
                    )
                writer = writers[cam_key]
                # Taking another observation while physics is paused must not
                # add video time. Keep publishing previews above, but record
                # each native state only once per camera. A new episode has
                # new writers, so resetting the physics clock is also safe.
                if self._recorded_steps[env_idx, cam_key] != physics_step:
                    writer.append(color)
                    self._recorded_steps[env_idx, cam_key] = physics_step

        def _publish_scene_view(self):
            """Human-only spectator data; never added to policy observations."""
            if getattr(self, "_scene_view_failed", False):
                return
            try:
                if not hasattr(self, "_scene_view"):
                    import omni.usd

                    from embodied_studio.simulation.scene_view import SceneViewPublisher

                    self._scene_view = SceneViewPublisher(
                        omni.usd.get_context().get_stage(),
                        Path(self.save_dir) / "_scene3d",
                        robots=self.robot_manager.robot_key,
                        authored=getattr(self, "authored_scene", None),
                    )
                self._scene_view.publish(
                    action_step=self.take_action_cnt[0],
                    simulation_time_s=self.sim.sim.current_time,
                )
            except Exception as exc:
                self._scene_view_failed = True
                print(f"[Embodied Studio] 3D spectator unavailable: {type(exc).__name__}: {exc}")

        def _abort_video_writers(self, env_idx_list=None):
            """Close partial videos and preserve their verified fragments."""
            if env_idx_list is None:
                env_idx_list = list(self.video_writers.keys())
            for env_idx in list(env_idx_list):
                writers = self.video_writers.pop(env_idx, {})
                for writer in writers.values():
                    try:
                        writer.close()
                    except Exception:
                        pass
            from embodied_studio.evaluation.records.partial_recordings import preserve_partial_recordings

            preserve_partial_recordings(self.save_dir, env_indices=list(env_idx_list))

        def save_video(self, env_idx, video_path, tag):
            writers = self.video_writers.pop(env_idx, {})
            pending = dict(writers)
            expected = set(self.camera_manager.camera_names[env_idx])
            recordings = []
            try:
                if not expected or set(writers) != expected:
                    raise RuntimeError("Fixed task recording is missing a configured camera")
                for cam_key, writer in writers.items():
                    tmp_path = writer.out_path
                    final_path = video_path.replace(".mp4", f"_{cam_key}_{tag}.mp4")
                    try:
                        writer.close()
                    except Exception as e:
                        print(f"[EvalEnv] Failed to finalize video for env {env_idx} cam {cam_key}: {e}")
                        raise RuntimeError(f"Could not finalize required camera recording: {cam_key}") from e
                    os.makedirs(os.path.dirname(final_path), exist_ok=True)
                    os.replace(tmp_path, final_path)
                    Path(tmp_path).with_suffix(".json").unlink(missing_ok=True)
                    if writer.n_frames < 1 or os.path.getsize(final_path) < 1:
                        raise RuntimeError(f"Required camera recording is empty: {cam_key}")
                    recordings.append(
                        {
                            "camera": cam_key,
                            "file": os.path.basename(final_path),
                            "frames": int(writer.n_frames),
                            "width": int(writer.width),
                            "height": int(writer.height),
                            "fps": float(writer.fps),
                            "bytes": Path(final_path).stat().st_size,
                        }
                    )
                    pending.pop(cam_key)
                    print(
                        format_video_saved_message(
                            final_path,
                            writer.n_frames,
                            writer.width,
                            writer.height,
                            writer.fps,
                        )
                    )
                return recordings
            finally:
                for writer in pending.values():
                    try:
                        writer.close()
                    except Exception:
                        pass
                if pending:
                    from embodied_studio.evaluation.records.partial_recordings import preserve_partial_recordings

                    preserve_partial_recordings(self.save_dir, env_indices=[env_idx])

        def have_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return len(self.get_control_empty(env_idx_list=env_idx_list)) != 0

        def get_control_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return self.robot_manager.control_manager.get_empty(env_idx_list=env_idx_list)

    return EvalEnv(config, app, **kwargs)
