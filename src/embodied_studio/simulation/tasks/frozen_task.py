"""TaskEnv bridge for fixed scenes across the current general physics adapters.

Import after AppLauncher. Scoring and observations belong to the task subclass.
The bridge does not run Blender, re-author physics, or add settling actions.
"""

from copy import deepcopy

from embodied_studio.resources.runtime.runtime_config import task_lighting
from embodied_studio.simulation.environment.task_env import TaskEnv
from embodied_studio.simulation.physics.physics import parse_physics_config
from embodied_studio.simulation.physics.simulation_settings import apply_simulation_settings, inspect_scene_settings
from embodied_studio.simulation.state.particle_reset import enable_particle_readback
from embodied_studio.simulation.tasks.frozen_scene import FrozenPhysicsScene, validate_saved_config
from embodied_studio.tasks.core import active_task, safe_path


class FrozenPhysicsTask(TaskEnv):
    def __init__(self, config, app, **kwargs):
        config = deepcopy(config)
        package = active_task()
        if package is None:
            raise ValueError("FrozenPhysicsTask requires a saved task package")
        if config.sim.scene.num_envs != 1:
            raise ValueError("FrozenPhysicsTask supports one environment")
        if any(key != "Background" for key in config.scene):
            raise ValueError("Keep task collision geometry in its fixed scene asset")
        from embodied_studio.policies.planning.preset_planner import basic_planning_world

        self.planning_world = basic_planning_world(config.task_env.get("planning_world"))
        self.scene_asset = safe_path(package, config.task_env.scene_asset)
        self.physics_config = validate_saved_config(
            parse_physics_config((self.scene_asset.parent / "physics.yml").read_text())
        )
        from embodied_studio.simulation.physics.rigid.static_collision_surfaces import prepare_surfaces

        mobile_mounts = [
            list(robot.get("default_root_pos", (0, 0, 0)))
            for robot in config.robot.get("robots", [])
            if robot.get("robot_name") == "r1pro"
        ]
        self.static_collision_surfaces = prepare_surfaces(
            self.scene_asset, self.physics_config, mobile_mounts=mobile_mounts
        )
        self.authored_scene = None
        self.last_reset_report = None
        self.task_contacts = None
        self.native_contact_reports = None
        self.surface_grasps = None
        self.task_contact_config = deepcopy(config.task_env.get("contact_observations"))
        if self.task_contact_config is not None:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(self.task_contact_config):
                self.task_contact_config = OmegaConf.to_container(self.task_contact_config, resolve=True)
        self.use_native_contact_reports = bool(
            self.task_contact_config
            and (self.physics_config.get("surface_bodies") or self.physics_config.get("volume_bodies"))
        )
        if self.task_contact_config:
            from embodied_studio.simulation.state.contact_readback import prepare_contact_config

            # TaskEnv constructs robot/camera tensor managers in its constructor.
            # This shared bridge covers direct tasks, native qualification and
            # formal create_eval_env, before any of those managers are created.
            if self.use_native_contact_reports:
                if not str(config.sim.device).startswith("cuda:"):
                    raise ValueError("Deformable contacts require CUDA tensors before native allocation")
                config.sim.use_fabric = True
            else:
                prepare_contact_config(config)
        self.task_evaluation = deepcopy(config.task_env.get("evaluation", {}))
        # The saved task's evaluation config owns the action budget.
        self.step_lim = self.task_evaluation.get("max_action_steps")
        if type(self.step_lim) is not int or self.step_lim < 1:
            raise ValueError("Fixed task action budget must be a positive integer")
        # BaseEnv keeps self.config as the simulation subsection. Retain the
        # resolved task lighting before entering that base constructor.
        self.scene_lighting = task_lighting(config.task_env.get("scene_lighting"))
        super().__init__(config, app, **kwargs)

    def gen_instruction(self, env_idx=0):
        from embodied_studio.tasks.runtime_instruction import policy_instruction

        instruction = policy_instruction(self.task_evaluation)
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Provide task.yml evaluation.instruction")
        return [instruction]

    def run_reward(self):
        """Default setup for an already installed task scorer; never resets progress."""
        from embodied_studio.resources.runtime.runtime_config import validate_task_reward_manager

        validate_task_reward_manager(self)

    def get_score(self):
        return self.reward_manager.get_score()

    def setup_sim_cfg(self, config):
        super().setup_sim_cfg(config)
        apply_simulation_settings(self.sim_cfg.sim.physx, self.physics_config)
        if self.task_contact_config and not self.use_native_contact_reports:
            from embodied_studio.simulation.state.contact_readback import enable_contact_readback

            enable_contact_readback()
            if self.device != "cpu" or self.sim_cfg.sim.device != "cpu":
                raise RuntimeError("Contact task tensor device must be selected before native initialization")

    def _post_setup_scene(self, sim):
        # All scene objects and surroundings are already in the saved USD.
        self.authored_scene = FrozenPhysicsScene.mount(
            self.scene_asset,
            self.stage,
            root="/World/envs/env_0/Authored",
            simulation_owner=sim.sim.cfg.physics_prim_path,
        )
        from embodied_studio.simulation.physics.rigid.static_collision_surfaces import install_surfaces

        self.static_collision_report = install_surfaces(
            self.stage, self.authored_scene.root, self.static_collision_surfaces, self.scene_asset
        )
        inspect_scene_settings(sim.sim, self.physics_config)
        if self.task_contact_config:
            if self.use_native_contact_reports:
                from embodied_studio.simulation.state.native_contact_reports import NativeContactReports

                self.native_contact_reports = NativeContactReports(
                    self.stage, self.task_contact_config, root=self.authored_scene.root, device=str(sim.sim.device)
                )
            else:
                from embodied_studio.simulation.tasks.task_state import TaskContacts

                self.task_contacts = TaskContacts(self.stage, self.task_contact_config, root=self.authored_scene.root)
        from embodied_studio.simulation.physics.deformable.surface_grasp import SurfaceGrasps, declared_surfaces

        grasped = declared_surfaces(self.physics_config)
        if grasped:
            self.surface_grasps = SurfaceGrasps(self, grasped)
        import isaaclab.sim as sim_utils

        lighting = self.scene_lighting
        if lighting["type"] == "dome":
            light = sim_utils.DomeLightCfg(intensity=lighting["intensity"], color=tuple(lighting["color"]))
            light.func("/World/TaskLighting", light)
        self.camera_manager.initialize(sim)
        self.capture_manager.initialize(sim)
        self.camera_manager.post_init()
        from embodied_studio.simulation.simulation_profiles import apply_selected_profile

        apply_selected_profile(self.stage)

    def _restart_native_world(self, write_stopped):
        import omni.timeline

        self.capture_manager.retire_captures()
        native = self.sim.sim
        previous = native._disable_app_control_on_stop_handle
        native._disable_app_control_on_stop_handle = True
        try:
            native.stop()
            write_stopped(omni.timeline.get_timeline_interface())
            if self.authored_scene.liquid_paths:
                enable_particle_readback()
            native.reset()
        finally:
            native._disable_app_control_on_stop_handle = previous

    def reset(self, seed=None, options=None):
        # Grasp attachments are runtime prims; they go before the native world is restored.
        if self.surface_grasps is not None:
            self.surface_grasps.release_all()
        # BaseEnv resets framework bookkeeping; the frozen scene is restored below without settling steps.
        super().reset(seed=seed, options=options)
        self.last_recorded_environment_phase = None
        native = self.sim.sim
        before = native.current_time_step_index
        first = not self.authored_scene.initialized
        if first:
            self.authored_scene.capture_initial_state()
            restored = {"hard_restart": False, "initial_capture": True}
        else:
            restored = self.authored_scene.restore(restart_liquid=self._restart_native_world)
        after_native_reset = native.current_time_step_index
        self.robot_manager.reset(restore_state=True)
        self.sim.scene.write_data_to_sim()
        native.forward()
        self.sim.scene.update(0.0)
        self.camera_manager.reset()
        # Restored poses must not retain the previous episode's capture history.
        # Recreate only owned render products/annotators; keep native cameras and physics.
        self.capture_manager.reset(rebuild=not first)
        native.render()
        if native.current_time_step_index != after_native_reset:
            raise RuntimeError("Robot/camera reset unexpectedly advanced native physics")
        if not restored["hard_restart"] and after_native_reset != before:
            raise RuntimeError("Fixed-scene state restoration unexpectedly advanced physics")
        self.last_reset_report = {
            "scene": restored,
            "before_step_index": before,
            "after_step_index": native.current_time_step_index,
            "robot_and_camera_physics_steps": 0,
            "settling_control_actions": 0,
            "native_initialization_step_index": after_native_reset if restored["hard_restart"] or first else None,
        }
        if self.task_contacts is not None:
            if str(native.device) != "cpu":
                raise RuntimeError("Contact task initialized with an inconsistent tensor device")
            self.task_contacts.initialize(self.authored_scene.simulation_view)
        if self.native_contact_reports is not None:
            self.native_contact_reports.reset(native.current_time_step_index, str(native.device))

    def sim_step(self, render=True):
        result = super().sim_step(render=render)
        if self.native_contact_reports is not None:
            native = self.sim.sim
            self.native_contact_reports.capture(native.current_time_step_index, native.get_physics_dt())
        if self.surface_grasps is not None:
            self.surface_grasps.after_physics_step()
        return result

    def read_task_state(self):
        """Private native detector input, with no simulation advancement."""
        from embodied_studio.simulation.tasks.task_state import sample_scene

        native = self.sim.sim
        before = native.current_time_step_index
        result = sample_scene(self.authored_scene)
        if self.task_contacts is not None:
            result["contacts"] = self.task_contacts.sample(native.get_physics_dt())
        if self.native_contact_reports is not None:
            result["contacts"] = self.native_contact_reports.sample(native.current_time_step_index)
        if native.current_time_step_index != before:
            raise RuntimeError("Task state reads must not advance physics")
        return result

    def prepare_fixed_evaluation(self):
        """Evaluator hook after reset: refresh and render the frozen scene without advancing physics."""
        if self.last_reset_report is None:
            raise RuntimeError("Reset the fixed task before preparing policy observations")
        native = self.sim.sim
        before = native.current_time_step_index
        native.forward()
        for _ in range(10):
            native.render()
        if native.current_time_step_index != before:
            raise RuntimeError("Preparing fixed-task observations advanced physics")

    def finalize_task_reset(self):
        """Check the whole evaluator reset path before its first policy input."""
        if self.sim.sim.current_time_step_index != self.last_reset_report["after_step_index"]:
            raise RuntimeError("Evaluation advanced fixed-task physics between reset and the first observation")
        # Scene initialization is lazy: BaseEnv launches it on the first reset.
        # All subclass setup/reset appearance hooks have completed at this point.
        from embodied_studio.authoring.construction.appearance.visual_materials import validate_visual_materials

        self.visual_material_report = validate_visual_materials(self.stage, self.authored_scene.root)
