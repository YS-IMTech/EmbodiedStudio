# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correct the pinned CuRobo mesh search bound before Warp registers kernels.

Adapted from CuRobo geom/data/data_mesh.py. Its half-bounding-box
search radius can be smaller than a querying robot sphere. A missed nearest
point then becomes a false collision at arbitrary distance from a small mesh.

Distance to any mesh surface vertex is an upper bound on nearest-surface
distance. Use that bound, with floating-point slack, without changing vertices,
faces, sphere radii, collision margins or ignored pairs. The upstream checkout
and existing environments remain unchanged.

Re-review this module whenever the cuRobo submodule pin changes.
"""

import sys

from curobo._src.geom.data import data_mesh
from curobo._src.geom.data.data_mesh import MeshDataWarp
from curobo._src.geom.data.helper_pose import get_obs_idx
import warp as wp

_REGISTERING_MODULES = (
    "curobo._src.geom.collision.wp_collision_kernel",
    "curobo._src.geom.collision.wp_sweep_collision_kernel",
)


def compute_local_sdf(obs_set: MeshDataWarp, env_idx: wp.int32, local_idx: wp.int32, local_pt: wp.vec3) -> wp.float32:
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    mesh_id = obs_set.mesh_ids[flat_idx]
    vertex = wp.mesh_eval_position(mesh_id, 0, 1.0, 0.0)
    vertex_distance = wp.length(vertex - local_pt)
    max_distance = vertex_distance + wp.max(0.0001, vertex_distance * 0.00001)
    result = wp.mesh_query_point(mesh_id, local_pt, max_distance)
    if not result.result:
        return max_distance
    closest = wp.mesh_eval_position(mesh_id, result.face, result.u, result.v)
    return wp.length(closest - local_pt) * result.sign


def compute_local_sdf_with_grad(
    obs_set: MeshDataWarp, env_idx: wp.int32, local_idx: wp.int32, local_pt: wp.vec3
) -> wp.vec4:
    flat_idx = get_obs_idx(env_idx, local_idx, obs_set.max_n)
    mesh_id = obs_set.mesh_ids[flat_idx]
    vertex = wp.mesh_eval_position(mesh_id, 0, 1.0, 0.0)
    vertex_distance = wp.length(vertex - local_pt)
    max_distance = vertex_distance + wp.max(0.0001, vertex_distance * 0.00001)
    result = wp.mesh_query_point(mesh_id, local_pt, max_distance)
    if not result.result:
        return wp.vec4(max_distance, 0.0, 0.0, 0.0)
    closest = wp.mesh_eval_position(mesh_id, result.face, result.u, result.v)
    delta = closest - local_pt
    distance = wp.length(delta)
    gradient = wp.vec3(0.0, 0.0, 0.0)
    if distance > 1.0e-6:
        gradient = -delta / distance
    return wp.vec4(distance * result.sign, gradient[0], gradient[1], gradient[2])


def install_mesh_query_bound():
    """Bind the reviewed functions before any discrete/swept kernel imports."""
    if getattr(data_mesh, "_embodied_surface_query_bound", None):
        return data_mesh._embodied_surface_query_bound
    if any(name in sys.modules for name in _REGISTERING_MODULES):
        raise RuntimeError("Mesh SDF compatibility must be installed before CuRobo collision kernels are imported")
    data_mesh.compute_local_sdf = compute_local_sdf
    data_mesh.compute_local_sdf_with_grad = compute_local_sdf_with_grad
    record = {
        "kind": "surface_vertex_upper_bound",
        "scope": "Nearest-mesh query bound only; native geometry and collision constraints retained",
    }
    data_mesh._embodied_surface_query_bound = record
    return record
