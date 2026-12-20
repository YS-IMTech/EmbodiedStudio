# IsaacRLEnv.sim_step is adapted from Isaac Lab (DirectRLEnv.step in isaaclab/envs/direct_rl_env.py):
# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Sequence

import gymnasium as gym
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass


@configclass
class IsaacRLEnvCfg(DirectRLEnvCfg):
    decimation: int = 3
    episode_length_s: float = 2000 * (1 / 60) * decimation
    observation_space: int = 0
    action_space: int = 0
    state_space: int = 0

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=4.0,
    )
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(),
    )


ENV_ID = "IsaacRLEnv"


class IsaacRLEnv(DirectRLEnv):
    cfg: IsaacRLEnvCfg

    def __init__(self, cfg: IsaacRLEnvCfg, render_mode: str | None = None, **kwargs):
        self.func = kwargs.get("func", None)
        super().__init__(cfg, render_mode, **kwargs)

    def sim_step(self, render: bool = True):
        """DirectRLEnv.step's physics loop and counters, without actions, rewards, resets, events or observations.

        Changes from Isaac Lab: it renders only when ``render`` is true and ``render_interval`` is positive.
        """
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if (
                self.cfg.sim.render_interval > 0
                and self._sim_step_counter % self.cfg.sim.render_interval == 0
                and is_rendering
                and render
            ):
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        return self.extras

    def _setup_scene(self):
        self.func["_setup_scene"](self)
        self.scene.clone_environments(copy_from_source=True)
        self.func["_post_setup_scene"](self)

    def _get_observations(self):
        pass

    def _get_dones(self):
        pass

    def _get_states(self):
        pass

    def _get_rewards(self):
        pass

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        self.func["_reset_idx"](self, env_ids)

    def _apply_action(self):
        pass

    def _pre_physics_step(self, actions, env_ids):
        pass


# Registered on import, before BaseEnv calls parse_env_cfg and gym.make with ENV_ID.
gym.register(
    id=ENV_ID,
    entry_point=f"{__name__}:IsaacRLEnv",
    disable_env_checker=True,
    order_enforce=False,
    kwargs={"env_cfg_entry_point": f"{__name__}:IsaacRLEnvCfg"},
)
