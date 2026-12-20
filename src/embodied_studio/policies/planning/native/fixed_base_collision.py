"""Exclude a native fixed root from its own world-motion collision queries.

The complete root geometry stays in kinematics, self-collision and other-arm
scene snapshots. Only this robot's immutable root is masked in world queries;
the moving links, including locked fingers, keep their original geometry.
"""

from copy import copy
from functools import wraps


def _world_query(original, scale, bias, sphere_count):
    @wraps(original)
    def query(state, *args, **kwargs):
        if state.robot_spheres.shape[-2:] != (sphere_count, 4):
            raise ValueError("Fixed-root collision mask no longer matches robot geometry")
        world_state = copy(state)
        # The pinned discrete AND swept Warp kernels explicitly skip r < 0.
        # Never edit the shared state: self-collision consumes that same state.
        # Prepare masks before capture; advanced-index scalar assignment during
        # capture can trigger a forbidden host-to-device synchronization.
        world_state.robot_spheres = state.robot_spheres * scale + bias
        return original(world_state, *args, **kwargs)

    return query


def install_fixed_root_world_filter(planner, base_link, *, native_fixed_base):
    """Install before CUDA capture, only after native fixed-base verification."""
    if native_fixed_base is not True:
        raise ValueError("World-motion root filtering requires a native fixed-base articulation")
    checker = planner.scene_collision_checker
    if hasattr(checker, "_embodied_fixed_root"):
        raise ValueError("Fixed-root filter is already installed")
    kinematics = planner.kinematics.config.kinematics_config
    indices = kinematics.get_sphere_index_from_link_name(base_link)
    sphere_count = kinematics.link_spheres.shape[-2]
    if not len(indices) or len(indices) >= sphere_count:
        raise ValueError("Fixed-root filtering must retain moving-link collision geometry")
    scale = kinematics.link_spheres[0] * 0 + 1
    bias = scale * 0
    scale[indices, 3] = 0
    bias[indices, 3] = -1
    for name in (
        "get_sphere_distance",
        "get_sphere_collision",
        "get_swept_sphere_distance",
        "get_swept_sphere_collision",
    ):
        setattr(checker, name, _world_query(getattr(checker, name), scale, bias, sphere_count))
    record = {
        "base_link": base_link,
        "root_spheres": len(indices),
        "total_spheres": sphere_count,
        "native_fixed_base": True,
        "scope": (
            "Immutable root omitted only from this robot's world-motion queries; "
            "complete self-collision, other-robot obstacles and native physics retained"
        ),
    }
    checker._embodied_fixed_root = record
    return record
