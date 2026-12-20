# seed_everywhere is adapted from Isaac Lab (DirectRLEnv.seed and isaaclab.utils.seed.configure_seed):
# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Seed the random generators for a run and for each environment."""

import os
import random

import numpy as np
import torch
import warp as wp


def seed_everywhere(seed: int) -> None:
    """Seed Replicator, random, NumPy, torch (CPU and CUDA) and Warp with one seed.

    It also sets PYTHONHASHSEED, which only child processes read, and keeps cuDNN in its non-deterministic benchmark
    mode. Changes from Isaac Lab: the seed is required (no random seed for None or -1), nothing is returned, and the
    deterministic torch mode is not offered.
    """
    try:
        import omni.replicator.core as rep

        rep.set_global_seed(seed)
    except ModuleNotFoundError:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wp.rand_init(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def env_seed_list(seeds, num_envs: int) -> list[int] | None:
    """Copy per-environment seeds as ints; None keeps per-environment reseeding off."""
    if seeds is None:
        return None
    seed_list = [int(seed) for seed in seeds]
    if len(seed_list) != num_envs:
        raise ValueError(f"Seed list length {len(seed_list)} does not match num_envs {num_envs}.")
    return seed_list


def seed_env(seeds: list[int] | None, env_id: int) -> None:
    """Reseed every global generator with one environment's seed, if per-environment seeds are set."""
    if seeds is None:
        return
    if not 0 <= env_id < len(seeds):
        raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(seeds)}).")
    seed_everywhere(seeds[env_id])
