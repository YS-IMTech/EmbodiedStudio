from typing import Any

import gymnasium as gym
from isaaclab.envs import DirectRLEnvCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaacsim.core.utils.stage import get_current_stage
from omegaconf import DictConfig, OmegaConf
from omni.physx import acquire_physx_interface
from pxr import PhysxSchema

from embodied_studio.simulation.environment.isaac_rl_env import ENV_ID, IsaacRLEnv
from embodied_studio.simulation.environment.seeding import env_seed_list, seed_everywhere

DEFAULT_SIM_DEVICE = "cpu"
DEFAULT_USE_FABRIC = False

DEFAULT_PHYSX_CONFIG = {
    "solver_type": 1,
    "min_position_iteration_count": 1,
    "max_position_iteration_count": 255,
    "min_velocity_iteration_count": 0,
    "max_velocity_iteration_count": 255,
    "enable_ccd": False,
    "enable_stabilization": False,
    "enable_enhanced_determinism": False,
    "bounce_threshold_velocity": 0.5,
    "friction_offset_threshold": 0.04,
    "friction_correlation_distance": 0.025,
    "gpu_max_rigid_contact_count": 8388608,
    "gpu_max_rigid_patch_count": 163840,
    "gpu_found_lost_pairs_capacity": 2097152,
    "gpu_found_lost_aggregate_pairs_capacity": 33554432,
    "gpu_total_aggregate_pairs_capacity": 2097152,
    "gpu_collision_stack_size": 100000000,
    "gpu_heap_capacity": 67108864,
    "gpu_temp_buffer_capacity": 16777216,
    "gpu_max_num_partitions": 8,
    "gpu_max_soft_body_contacts": 1048576,
    "gpu_max_particle_contacts": 1048576,
}

# Isaac Lab 2.3.2's PhysxCfg has no field for this buffer, so _setup_scene authors it on the physics scene. PhysX's
# default of 1,048,576 stops the simulation once a sheet of tens of thousands of nodes is folded into layers.
GPU_MAX_DEFORMABLE_SURFACE_CONTACTS = 4194304

DEFAULT_RENDER_CONFIG = {
    "enable_translucency": True,
    "enable_reflections": True,
    "enable_global_illumination": True,
    # FXAA filters each frame on its own; DLAA's temporal history leaves ghosts of moving cloth for about 20 actions.
    "antialiasing_mode": "FXAA",
    "enable_dlssg": None,
    "enable_dl_denoiser": None,
    "dlss_mode": 2,
    "enable_direct_lighting": None,
    "samples_per_pixel": None,
    "enable_shadows": None,
    "enable_ambient_occlusion": None,
    "rendering_mode": "quality",
    "carb_settings": None,
}

DEFAULT_FREQUENCY_SETTINGS = {
    "/app/runLoops/main/rateLimitFrequency": 125,
}

_RENDER_KEYS = tuple(k for k in DEFAULT_RENDER_CONFIG if k != "carb_settings")


def _resolve_sim_section(defaults, overrides):
    merged = dict(defaults)
    if overrides is None:
        return merged
    if isinstance(overrides, DictConfig):
        overrides = OmegaConf.to_container(overrides, resolve=True)
    merged.update(dict(overrides))
    return merged


def _apply_physx_settings(physx_cfg, config):
    for key, value in config.items():
        setattr(physx_cfg, key, value)


def _apply_render_settings(render_cfg, render_config, frequency_settings):
    for key in _RENDER_KEYS:
        setattr(render_cfg, key, render_config[key])

    carb_settings = render_config.get("carb_settings") or {}
    if isinstance(carb_settings, DictConfig):
        carb_settings = OmegaConf.to_container(carb_settings, resolve=True)
    carb_settings = dict(carb_settings)
    carb_settings.update(frequency_settings)
    render_cfg.carb_settings = carb_settings


class BaseEnv(gym.Env):
    def __init__(self, config: DictConfig, app, **kwargs):
        """
        Args:
            config (DictConfig): The simulation section of the task configuration.
        """
        self.app = app
        self.config = config
        self.device = self.config.get("device", DEFAULT_SIM_DEVICE)
        self.use_fabric = self.config.get("use_fabric", DEFAULT_USE_FABRIC)
        self._global_seed: int | None = None
        self.env_seeds: list[int] | None = None
        if self.config.seed is not None:
            self._set_seed(self.config.seed)
        if self.device != DEFAULT_SIM_DEVICE and not self.use_fabric:
            self.use_fabric = True
        self.sim = None
        self.stage = get_current_stage()
        self.interactiveSceneCfg = kwargs.get("interactiveSceneCfg", None)

    def launch_sim(self, config):
        """
        This function will launch the isaaclab simulation with the given configuration.

        Args:
            config (DictConfig): The simulation section of the task configuration.
        """
        self.sim_cfg: DirectRLEnvCfg = parse_env_cfg(ENV_ID, device=self.device, use_fabric=self.use_fabric)

        self.sim_cfg.decimation = config.decimation
        self.sim_cfg.sim.dt = config.get("dt", 1 / 60)
        self.sim_cfg.sim.render_interval = config.render_interval
        self.sim_cfg.seed = self._global_seed
        self.sim_cfg.scene = self.interactiveSceneCfg

        self.setup_sim_cfg(config)

        self.sim: IsaacRLEnv = gym.make(
            ENV_ID,
            cfg=self.sim_cfg,
            render_mode="rgb_array",
            func={
                "_setup_scene": self._setup_scene,
                "_reset_idx": self._reset_idx,
                "_post_setup_scene": self._post_setup_scene,
            },
        )

    def render(self):
        """
        Render the simulation. This will call the render function of the simulation backend.
        """
        if self.sim is not None:
            self.sim.sim.render()

    def setup_sim_cfg(self, config):
        """
        Apply the PhysX, render and frequency settings of ``self.config`` to ``self.sim_cfg``.
        Called before the simulation launches. Tasks may override it to change ``self.sim_cfg`` further.

        Args:
            config (DictConfig): The simulation section of the task configuration. This method reads the same
                section through ``self.config``; overrides receive it as an argument.
        """
        physx_config = _resolve_sim_section(DEFAULT_PHYSX_CONFIG, self.config.get("physx"))
        render_config = _resolve_sim_section(DEFAULT_RENDER_CONFIG, self.config.get("render"))
        frequency_settings = _resolve_sim_section(
            DEFAULT_FREQUENCY_SETTINGS,
            self.config.get("frequency_settings"),
        )

        _apply_render_settings(self.sim_cfg.sim.render, render_config, frequency_settings)
        _apply_physx_settings(self.sim_cfg.sim.physx, physx_config)

    def sim_step(self, render: bool = True):
        """
        Advance the simulation backend by one environment step (``decimation`` physics steps), rendering when asked.
        """
        self.sim.sim_step(render=render)

    def close(self):
        try:
            import omni.timeline

            tl = omni.timeline.get_timeline_interface()
            tl.stop()
            tl.set_current_time(0.0)
        except Exception as e:
            print("[close] timeline stop/set failed:", e)

        if self.sim is not None:
            self.sim.close()
            self.sim = None

        try:
            import omni.usd

            ctx = omni.usd.get_context()
            ctx.close_stage()
            ctx.new_stage()
        except Exception as e:
            print("[close] close_stage failed:", e)

    def update_seed(self, seed: Any | None = None):
        if seed is not None:
            self._set_seed(seed)
            seed_everywhere(self._global_seed)  # Set seed for all envs

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None):
        """
        Reset every environment through the Isaac Lab soft reset.
        The first call launches the simulation backend; later calls keep it running.
        """
        self.update_seed(seed)
        if self.sim is None:
            self.launch_sim(self.config)
        self.sim.reset(options=options)

    def _setup_scene(self, sim: IsaacRLEnv):
        acquire_physx_interface().overwrite_gpu_setting(1)  # CPU garment/deformable
        # Before the first reset, so the native scene is created with this capacity.
        scene = PhysxSchema.PhysxSceneAPI.Apply(get_current_stage().GetPrimAtPath(sim.sim.cfg.physics_prim_path))
        scene.CreateGpuMaxDeformableSurfaceContactsAttr(GPU_MAX_DEFORMABLE_SURFACE_CONTACTS)

    def _reset_idx(self, env, env_ids=None):
        pass

    def _post_setup_scene(self, sim: IsaacRLEnv):
        pass

    def _set_seed(self, seeds):
        """Store the per-environment seed list; its first seed seeds the global generators."""
        self.env_seeds = env_seed_list(seeds, int(self.config.scene.num_envs))
        self._global_seed = self.env_seeds[0]
