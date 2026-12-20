"""Adapters for the pinned cuRobo runtime and relocated robot resources.

High-rate trajectories x full robot covers x scene meshes can exceed int32
launch indexing. Split independent point queries without omitting any sphere,
obstacle, timestep or gradient. The upstream checkout stays unchanged.
"""

from copy import deepcopy
import math
from pathlib import Path


def load_robot_planner_config(config_path):
    """Read a robot planning preset, the curobo_tmp.yml at the robot's resource root."""
    import yaml

    with Path(config_path).open() as stream:
        return yaml.safe_load(stream)


def interpolation_capacity(intervals, maximum_interval_dt, interpolation_dt):
    """Reserve storage including the pinned interpolator's per-knot rounding.

    calculate_traj_steps quantizes each waypoint interval before multiplying by
    the interval count, and adds one final sample. Its nearest_int branch adds
    an interpolation timestep even at an exact grid boundary. Rounding the
    total duration instead can therefore underallocate high-rate trajectories.
    This upper bound changes allocation only, never trajectory sample values.
    """
    if (
        not isinstance(intervals, int)
        or intervals < 1
        or not math.isfinite(maximum_interval_dt)
        or maximum_interval_dt <= 0
        or not math.isfinite(interpolation_dt)
        or interpolation_dt <= 0
    ):
        raise ValueError("Interpolation dimensions must be positive and finite")
    return intervals * (math.ceil(maximum_interval_dt / interpolation_dt) + 1) + 1


def relocated_robot_kinematics(kinematics, config_path):
    """Bind a robot preset to its selected resource directory without editing it.

    Robot presets keep curobo_tmp.yml at their resource root.
    Absolute paths and the upstream ASSETS_PATH template are rebased by their
    suffix under asset_root_path; no ambient variable is evaluated and no
    unrelated same-named file is substituted.
    """
    result = deepcopy(kinematics)
    root = Path(config_path).absolute().parent
    declared_root = Path(result.get("asset_root_path") or root)

    def resource(value):
        path = Path(value)
        template_path = path.parts and path.parts[0] in ("${ASSETS_PATH}", "$ASSETS_PATH")
        if path.is_absolute() or template_path:
            try:
                relative = path.relative_to(declared_root)
            except ValueError as error:
                raise ValueError("Robot resource is outside the declared asset_root_path") from error
        else:
            relative = path
        if not relative.parts or ".." in relative.parts:
            raise ValueError("Robot resource must remain under its selected resource directory")
        selected = root / relative
        if not selected.is_file():
            raise FileNotFoundError(f"Missing selected robot resource: {selected}")
        return str(selected)

    result["urdf_path"] = resource(result["urdf_path"])
    if isinstance(result.get("collision_spheres"), str):
        result["collision_spheres"] = resource(result["collision_spheres"])
    result["asset_root_path"] = str(root)
    return result


# Also keeps the kernel's four-component gradient index within int32.
MAX_KERNEL_LANES = (1 << 29) - 1


def chunk_horizon(batch, horizon, spheres, obstacles):
    if min(batch, horizon, spheres, obstacles) < 1:
        raise ValueError("Collision dimensions must be positive")
    if spheres * max(obstacles, 4) > MAX_KERNEL_LANES:
        raise ValueError("One collision timestep exceeds the supported kernel allocation")
    return max(1, min(horizon, MAX_KERNEL_LANES // (spheres * max(obstacles, 4))))


def bounded_sphere_query(
    original,
    buffer_type,
    checker,
    scene,
    query_sphere,
    collision_buffer,
    weight,
    activation_distance,
    env_query_idx=None,
    return_loss=False,
):
    import torch

    b, h, n, _ = query_sphere.shape
    obstacles = max((data.max_n for data in scene.get_valid_data()), default=1)
    if b * h * n * max(obstacles, 4) <= MAX_KERNEL_LANES:
        return original(
            checker, scene, query_sphere, collision_buffer, weight, activation_distance, env_query_idx, return_loss
        )
    length = chunk_horizon(b, h, n, obstacles)
    batches = []
    for batch in range(b):
        pieces = []
        for start in range(0, h, length):
            end = min(h, start + length)
            distance = collision_buffer.distance[batch : batch + 1, start:end]
            gradient = collision_buffer.gradient[batch : batch + 1, start:end]
            part = buffer_type(distance=distance, gradient=gradient, device_cfg=collision_buffer.device_cfg)
            environment = None if env_query_idx is None else env_query_idx[batch : batch + 1]
            pieces.append(
                original(
                    checker,
                    scene,
                    query_sphere[batch : batch + 1, start:end],
                    part,
                    weight,
                    activation_distance,
                    environment,
                    return_loss,
                )
            )
        batches.append(torch.cat(pieces, dim=1))
    return torch.cat(batches, dim=0)


def install_collision_batching():
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo._src.geom.collision.checker_collision import CollisionChecker

    original = CollisionChecker.get_sphere_distance
    if getattr(original, "_embodied_bounded", False):
        return

    def query(
        self, scene, query_sphere, collision_buffer, weight, activation_distance, env_query_idx=None, return_loss=False
    ):
        return bounded_sphere_query(
            original,
            CollisionBuffer,
            self,
            scene,
            query_sphere,
            collision_buffer,
            weight,
            activation_distance,
            env_query_idx,
            return_loss,
        )

    query._embodied_bounded = True
    CollisionChecker.get_sphere_distance = query
