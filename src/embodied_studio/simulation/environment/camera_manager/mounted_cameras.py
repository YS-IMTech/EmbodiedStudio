"""Compose calibrated cameras from live articulation poses, not stale USD poses."""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import pose_matrix
from embodied_studio.simulation.state.tensor_reset import host_copy

RENDER_ATTEMPTS = 3


class MountedCameraPoseError(RuntimeError):
    """A captured camera has not reached its calibrated native pose."""


def mounted_camera_matrix(body_pose, mount_position, mount_orientation, optical_local):
    mount = pose_matrix([*host_copy(mount_position, float), *host_copy(mount_orientation, float)])
    return pose_matrix(host_copy(body_pose, float)) @ mount @ np.asarray(optical_local, dtype=float)


def sync_mounted_cameras(cameras, robots):
    """Update only owned sensor transforms; never move a robot or advance physics."""
    import torch
    from transforms3d.quaternions import mat2quat

    entities = {entity.cfg.prim_path.rsplit("/", 1)[-1]: entity for entity in robots.robot_key}
    records = [[] for _ in range(cameras.num_envs)]
    for env_index, names in enumerate(cameras.camera_names):
        for camera_index, name in enumerate(names):
            cfg = cameras.camera_config[name].camera
            mount = cfg.get("mount_link")
            if not mount:
                continue
            scene_name, link_name = str(mount).split("/", 1)
            entity = entities.get(scene_name)
            if entity is None:
                raise ValueError(f"Camera {name} does not identify a live articulation")
            indices, _ = entity.find_bodies(link_name)
            if len(indices) != 1:
                raise ValueError(f"Camera {name} must identify one native body: {link_name}")
            body_pose = entity.data.body_link_pose_w[env_index, indices[0]]
            position, orientation = cameras.camera_poses[env_index][camera_index]
            expected = mounted_camera_matrix(
                body_pose, position, orientation, cameras.optical_local[env_index][camera_index]
            )
            camera = cameras.cameras[env_index][camera_index]
            camera.set_world_pose(
                torch.tensor(expected[:3, 3], device=entity.device, dtype=torch.float32),
                torch.tensor(mat2quat(expected[:3, :3]), device=entity.device, dtype=torch.float32),
                camera_axes="usd",
            )
            actual_position, actual_orientation = camera.get_world_pose(camera_axes="usd")
            actual = pose_matrix([*host_copy(actual_position, float), *host_copy(actual_orientation, float)])
            position_error, rotation_error = pose_errors(actual, expected)
            records[env_index].append(
                {
                    "name": name,
                    "mount": str(mount),
                    "native_body_pose": host_copy(body_pose, float).tolist(),
                    "expected_world": expected.tolist(),
                    "camera_world": actual.tolist(),
                    "authoring_position_error_m": position_error,
                    "authoring_rotation_matrix_error": rotation_error,
                }
            )
    cameras.last_native_sync = records
    return records


def pose_errors(actual, expected):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if (
        actual.shape != (4, 4)
        or expected.shape != (4, 4)
        or not (np.isfinite(actual).all() and np.isfinite(expected).all())
    ):
        raise ValueError("Mounted camera transform is missing or nonfinite")
    return (
        float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])),
        float(np.max(np.abs(actual[:3, :3] - expected[:3, :3]))),
    )


def verify_rendered_mounted_cameras(cameras, capture):
    """Check delivered render/Fabric poses after rendering, for every capture.

    A setter followed by its own USD getter cannot prove the camera rendered at
    that pose. The Fabric view handles every environment; single-environment
    qualification additionally checks the exact RGB render product's matrix.
    """
    for camera_index, view in enumerate(capture.tiled_cameras):
        positions, orientations = view.get_world_poses(usd=False)
        positions, orientations = host_copy(positions, float), host_copy(orientations, float)
        for env_index, names in enumerate(cameras.camera_names):
            name = names[camera_index]
            record = next((r for r in cameras.last_native_sync[env_index] if r["name"] == name), None)
            if record is None:
                continue
            expected = record["expected_world"]
            fabric = pose_matrix([*positions[env_index], *orientations[env_index]])
            position_error, rotation_error = pose_errors(fabric, expected)
            record.update(
                fabric_world=fabric.tolist(),
                position_error_m=position_error,
                rotation_matrix_error=rotation_error,
                pose_source="fabric_after_render",
            )
            if cameras.num_envs == 1:
                params = capture.camera_params[camera_index].get_data()
                view_matrix = np.asarray(params["cameraViewTransform"], dtype=float).reshape(4, 4)
                try:
                    rendered = np.linalg.inv(view_matrix).T
                except np.linalg.LinAlgError:
                    rendered = None
                if rendered is None or not np.isfinite(rendered).all():
                    # The render product has not delivered this camera's transform yet: render again.
                    raise MountedCameraPoseError(f"Mounted camera {name} has no rendered view transform yet")
                render_position_error, render_rotation_error = pose_errors(rendered, expected)
                record.update(
                    renderer_world=rendered.tolist(),
                    renderer_position_error_m=render_position_error,
                    renderer_rotation_matrix_error=render_rotation_error,
                    pose_source="render_product_and_fabric_after_render",
                )
                position_error = max(position_error, render_position_error)
                rotation_error = max(rotation_error, render_rotation_error)
            record["passed"] = position_error < 1e-4 and rotation_error < 1e-3
            if not record["passed"]:
                raise MountedCameraPoseError(
                    f"Mounted camera {name} rendered outside its native calibration: "
                    f"position error {position_error:.6g} m, rotation error {rotation_error:.6g}"
                )
    # Record only complete, verified observations; unconsumed render attempts
    # are retained separately by render_calibrated_cameras.
    if cameras.qualification_history is not None:
        for env_index, records in enumerate(cameras.last_native_sync):
            for record in records:
                cameras.qualification_history.append(
                    {"phase": cameras.qualification_phase, "environment": env_index, **record}
                )
    return cameras.last_native_sync


def render_calibrated_cameras(cameras, robots, capture, render):
    """Deliver only a frame whose renderer and Fabric readback have converged.

    Fabric's transform readback can trail an authored camera update by one
    render, notably after reset. No physics or policy action is advanced while
    waiting, and a persistent mismatch remains a hard error.
    """
    from copy import deepcopy

    sync_mounted_cameras(cameras, robots)
    cameras.last_capture_retries = []
    for attempt in range(RENDER_ATTEMPTS):
        render()
        try:
            return verify_rendered_mounted_cameras(cameras, capture)
        except MountedCameraPoseError as error:
            cameras.last_capture_retries.append(
                {
                    "attempt": attempt + 1,
                    "error": str(error),
                    "records": deepcopy(cameras.last_native_sync),
                }
            )
            if attempt + 1 >= RENDER_ATTEMPTS:
                raise
