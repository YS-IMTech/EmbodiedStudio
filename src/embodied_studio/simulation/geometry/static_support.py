"""Read the robot's actual static support surface for basic-world planning.

The support height is measured from the static collider under the robot mount.
It does not export moving task objects, infer goals, or modify native contacts.
"""

import numpy as np

#: How far above a robot mount its support may lie.
SUPPORT_TOLERANCE_M = 0.025


def horizontal_support(vertices, faces, point):
    """Highest horizontal triangle below a robot mount, including its XY footprint."""
    vertices = np.asarray(vertices, dtype=float)
    point = np.asarray(point, dtype=float)
    hits = []
    for face in faces:
        tri = vertices[face]
        if np.ptp(tri[:, 2]) > 1e-6:
            continue
        matrix = np.column_stack((tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]))
        if abs(np.linalg.det(matrix)) < 1e-12:
            continue
        uv = np.linalg.solve(matrix, point[:2] - tri[0, :2])
        if min(uv) >= -1e-7 and sum(uv) <= 1 + 1e-7 and tri[0, 2] <= point[2] + SUPPORT_TOLERANCE_M:
            hits.append(float(tri[0, 2]))
    return max(hits) if hits else None


def may_support(vertices, point):
    """Whether support below the point can lie in these bounds: XY inside, lowest vertex at most 25 mm above it."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    point = np.asarray(point, dtype=float)
    return bool(
        np.all(point[:2] >= low[:2] - 1e-7)
        and np.all(point[:2] <= high[:2] + 1e-7)
        and low[2] <= point[2] + SUPPORT_TOLERANCE_M
    )


def mesh_support(vertices, counts, indices, point):
    """Only inspect meshes whose bounds can contain support below this mount."""
    from embodied_studio.simulation.geometry.collision_world import triangle_faces

    vertices, point = np.asarray(vertices, dtype=float), np.asarray(point, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Native support has invalid mesh points")
    if not may_support(vertices, point):
        return None
    return horizontal_support(vertices, triangle_faces(vertices, counts, indices), point)


def support_world(task_env, robot, *, max_height=None):
    """Return a world-frame support slab from declared, static collision geometry.

    max_height caps the slab top. A passive mobile base stands at its mount until physics first runs, even on a
    raised support such as a rug, and a floor above the mount would put its wheels inside the slab.
    """
    scene = getattr(task_env, "authored_scene", None)
    if scene is None:
        return None
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from embodied_studio.simulation.geometry.collision_world import owning_body
    from embodied_studio.simulation.state.reset_bindings import remap_path

    point = list(map(float, robot.entity_origin_pose[:3]))
    cache = UsdGeom.XformCache()
    candidates = []
    for path in scene.config["colliders"]:
        prim = scene.stage.GetPrimAtPath(remap_path(path, scene.root))
        if owning_body(prim) is not None:
            continue
        for mesh_prim in Usd.PrimRange(prim):
            if not mesh_prim.IsA(UsdGeom.Mesh):
                continue
            if (
                not mesh_prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(mesh_prim).GetCollisionEnabledAttr().Get()
            ):
                continue
            mesh = UsdGeom.Mesh(mesh_prim)
            local = mesh.GetPointsAttr().Get()
            if not local:
                continue
            transform = cache.GetLocalToWorldTransform(mesh_prim)
            vertices = np.asarray([transform.Transform(Gf.Vec3d(*p)) for p in local])
            height = mesh_support(
                vertices, mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get(), point
            )
            if height is not None:
                candidates.append((height, str(mesh_prim.GetPath())))
    if not candidates:
        raise ValueError("No horizontal native static support was found under the robot mount")
    height, path = max(candidates)
    if max_height is not None:
        height = min(height, float(max_height))
    # The basic world approximates the support as an infinite slab at the measured collider height.
    return {
        "world": {
            "cuboid": {
                "support": {
                    "dims": [100.0, 100.0, 0.1],
                    "pose": [point[0], point[1], height - 0.05, 1, 0, 0, 0],
                }
            }
        },
        "source": "native static support",
        "collider": path,
        "height_m": height,
    }
