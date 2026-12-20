"""Exact bounds of retained mesh vertices and analytic native spheres."""

import numpy as np

from embodied_studio.simulation.geometry.collision_world import pose_matrix


def validate_geometry(geometry):
    points = np.asarray(geometry["vertices"], dtype=float)
    if points.size == 0:
        points = np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid physical collision vertices")
    spheres = geometry.get("spheres", [])
    if not isinstance(spheres, list):
        raise ValueError("Invalid physical collision spheres")
    for sphere in spheres:
        center = np.asarray(sphere["center"], dtype=float)
        radius = sphere["radius"]
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid physical collision sphere")
    if not len(points) and not spheres:
        raise ValueError("No physical collision geometry")
    return points, spheres


def geometry_bounds(geometry, pose):
    points, spheres = validate_geometry(geometry)
    matrix = pose_matrix(pose)
    lows, highs = [], []
    if len(points):
        world = points @ matrix[:3, :3].T + matrix[:3, 3]
        lows.append(world.min(0))
        highs.append(world.max(0))
    for sphere in spheres:
        center = np.asarray(sphere["center"]) @ matrix[:3, :3].T + matrix[:3, 3]
        lows.append(center - sphere["radius"])
        highs.append(center + sphere["radius"])
    return np.min(lows, axis=0), np.max(highs, axis=0)


def body_geometry(snapshot, body, body_pose):
    """Extract a body's world-frame snapshot into its native rigid frame."""
    if (
        not snapshot["ready"]
        or snapshot["robot_pose_wxyz"] != [0, 0, 0, 1, 0, 0, 0]
        or snapshot["frame_bias_m"] != [0, 0, 0]
    ):
        raise ValueError("Require complete world-coordinate collision geometry")
    matrix = pose_matrix(body_pose)
    vertices, spheres = [], []
    for entry in snapshot["entries"]:
        if entry["body"] != body:
            continue
        for name in entry["planner_meshes"]:
            points = np.asarray(snapshot["scene_model"]["mesh"][name]["vertices"])
            vertices.extend(((points - matrix[:3, 3]) @ matrix[:3, :3]).tolist())
        for name in entry.get("planner_spheres", []):
            sphere = snapshot["scene_model"]["sphere"][name]
            center = (np.asarray(sphere["pose"][:3]) - matrix[:3, 3]) @ matrix[:3, :3]
            spheres.append({"center": center.tolist(), "radius": sphere["radius"]})
    geometry = {"vertices": vertices, "spheres": spheres}
    validate_geometry(geometry)
    return geometry
