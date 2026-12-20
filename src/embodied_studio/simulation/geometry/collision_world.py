"""Collision geometry in the same coordinate frame as robot planning.

Convex approximations come from the runtime cooking API, never a visual-mesh
substitute. Unsupported geometry is reported and prevents planner installation.
This represents a single pose snapshot, not future motion or contact permission.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from embodied_studio.simulation.geometry.rotations import rotation_matrix

# Geometry origins that come from the native cooker or the PhysX sphere parser.
NATIVE_GEOMETRY_ORIGINS = frozenset({"native_recooked_parent_mesh", "native_cooked_convex", "native_property_sphere"})
# Each collision snapshot's number; every planner mesh and sphere name of the snapshot carries it.
_SNAPSHOTS = itertools.count(1)


def pose_matrix(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError("Pose must contain finite xyz and wxyz")
    w, x, y, z = p[3:]
    if abs(np.linalg.norm(p[3:]) - 1) > 1e-5:
        raise ValueError("Pose quaternion must be normalized")
    m = np.eye(4)
    m[:3, :3] = rotation_matrix(w, x, y, z)
    m[:3, 3] = p[:3]
    return m


def wxyz_pose(state):
    """The xyz + wxyz pose of a native rigid state that stores its quaternion as xyzw."""
    return [*state[:3], state[6], *state[3:6]]


def owning_body(prim):
    """The prim itself or its nearest ancestor with RigidBodyAPI, else None."""
    from pxr import UsdPhysics

    body = prim
    while body and not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
        body = body.GetParent()
    return body if body and not body.IsPseudoRoot() else None


def rigid_frame(transform):
    """Divide a rigid body's 4x4 world transform by its column scale, in place.

    Shear and reflection cannot be a native rigid pose and are rejected.
    """
    scale = np.linalg.norm(transform[:3, :3], axis=0)
    if (scale <= 0).any():
        raise ValueError("Degenerate rigid body scale")
    transform[:3, :3] /= scale
    if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6):
        raise ValueError("Sheared rigid body transform is not a native pose")
    if np.linalg.det(transform[:3, :3]) < 0:
        raise ValueError("Reflected rigid body frame; apply transforms in Blender")
    return transform


def planner_vertices(vertices_world, robot_pose, frame_bias):
    """Match CuroboPlanner's world target -> robot base -> arm bias conversion."""
    points = np.asarray(vertices_world, dtype=float)
    bias = np.asarray(frame_bias, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid world-space vertices")
    if bias.shape != (3,) or not np.isfinite(bias).all():
        raise ValueError("Invalid planner frame bias")
    base = pose_matrix(robot_pose)
    return (points - base[:3, 3]) @ base[:3, :3] + bias


def triangle_faces(points, counts, indices):
    """Accept convex planar polygons only; never fill a concave opening by fan."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid mesh points")
    if any(int(n) != n or n < 3 for n in counts) or sum(counts) != len(indices):
        raise ValueError("Invalid polygon counts")
    if any(int(i) != i or i < 0 or i >= len(points) for i in indices):
        raise ValueError("Invalid mesh indices")
    faces, start = [], 0
    for n in counts:
        ids = list(map(int, indices[start : start + int(n)]))
        start += int(n)
        polygon = points[ids]
        edges = np.roll(polygon, -1, axis=0) - polygon
        normal = np.cross(polygon, np.roll(polygon, -1, axis=0)).sum(axis=0)
        length = np.linalg.norm(normal)
        extent = float(np.linalg.norm(np.ptp(polygon, axis=0)))
        if extent == 0 or length <= 1e-12 * extent**2:
            raise ValueError("Degenerate polygon")
        normal /= length
        if np.max(np.abs((polygon - polygon[0]) @ normal)) > 1e-6 * extent:
            raise ValueError("Nonplanar polygon; triangulate evaluated geometry in Blender")
        # Every vertex must be inside each directed edge half-plane. Unlike a
        # consecutive-turn test this also rejects self-intersecting polygons.
        for vertex, edge in zip(polygon, edges):
            if np.min(np.cross(edge, polygon - vertex) @ normal) < -1e-9 * extent**2:
                raise ValueError("Nonconvex polygon; triangulate evaluated geometry in Blender")
        for i in range(1, len(ids) - 1):
            if np.linalg.norm(np.cross(polygon[i] - polygon[0], polygon[i + 1] - polygon[0])) > 1e-12 * extent**2:
                faces.append([ids[0], ids[i], ids[i + 1]])
    if not faces:
        raise ValueError("Mesh has no nondegenerate triangles")
    return faces


def edge_counts(triangles):
    """Each undirected edge of a triangle mesh, as a sorted vertex pair, and the number of triangles that use it."""
    triangles = np.asarray(triangles)
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)


def convex_boundary(vertices):
    """Triangulate the convex set of native cooked vertices, preserving points.

    PhysX cooked polygon records can be nonplanar; a fan can then introduce
    inward triangles even though the collision support set is convex. Qhull
    reconstructs that same vertex hull, not a hull of the original visual mesh.
    """
    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Require finite native cooked convex vertices")
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("Native cooked vertices do not enclose a convex volume") from exc
    faces = hull.simplices.copy()
    a, b, c = (points[faces[:, i]] for i in range(3))
    reversed_faces = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reversed_faces] = faces[reversed_faces, ::-1]
    return sorted(faces.tolist())


def cooked_convexes(stage, prim):
    """PhysX 107.3 synchronous request, identical authored approximation."""
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from pxr import PhysicsSchemaTools, UsdUtils

    result = []

    def receive(status, convexes):
        if status != PhysxCollisionRepresentationResult.RESULT_VALID:
            result.append(ValueError(f"Native collision cooking returned {status}"))
            return
        try:
            parts = []
            for convex in convexes:
                vertices = [[p.x, p.y, p.z] for p in convex.vertices]
                faces = []
                # Native cooked polygons are convex by contract. Quantization
                # can make their stored vertices slightly nonplanar; preserve
                # their actual boundary rather than applying source-mesh QA.
                for polygon in convex.polygons:
                    ids = list(convex.indices[polygon.index_base : polygon.index_base + polygon.num_vertices])
                    if len(ids) < 3 or any(i < 0 or i >= len(vertices) for i in ids):
                        raise ValueError("Invalid native cooked polygon indices")
                    faces.extend([[ids[0], ids[i], ids[i + 1]] for i in range(1, len(ids) - 1)])
                if not faces or not np.isfinite(vertices).all():
                    raise ValueError("Empty or nonfinite native cooked geometry")
                parts.append({"vertices": vertices, "faces": convex_boundary(vertices)})
            result.append(parts)
        except Exception as exc:
            # Pybind callbacks may otherwise print and swallow Python errors.
            result.append(exc)

    get_physx_cooking_interface().request_convex_collision_representation(
        stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt(),
        collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
        run_asynchronously=False,
        on_result=receive,
    )
    if len(result) != 1 or isinstance(result[0], Exception) or not result[0]:
        raise ValueError(str(result[0]) if result else "Collision cooking returned no synchronous result")
    return sorted(result[0], key=lambda part: json.dumps(part, sort_keys=True))


def parent_mesh_convexes(stage, prim):
    """Recook a parent-Xform collider (collision API on the Xform) without editing the live stage.

    Preserve PhysX schemas as well as authored attributes: schema defaults can
    change convex decomposition even when there are no authored tuning values.
    Results are independent native recooking, not live mesh readback.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

    if not prim.IsA(UsdGeom.Xform):
        raise ValueError("A parent collider must be an Xform")
    approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
    if approximation not in ("convexHull", "convexDecomposition"):
        raise ValueError("A parent collider requires explicit convex approximation")
    children = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))[1:]
    meshes = [p for p in children if p.IsA(UsdGeom.Mesh)]
    if len(meshes) != 1 or any(
        p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI) for p in children
    ):
        raise ValueError("A parent collider needs one unambiguous mesh without nested physics")
    child = meshes[0]
    source = UsdGeom.Mesh(child)
    if list(source.GetHoleIndicesAttr().Get() or []):
        raise ValueError("A parent collider mesh cannot contain USD hole faces")
    cache = UsdGeom.XformCache()
    relative = cache.GetLocalToWorldTransform(child) * cache.GetLocalToWorldTransform(prim).GetInverse()
    shadow = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(shadow, 1)
    UsdGeom.SetStageUpAxis(shadow, "Z")
    stage_cache = UsdUtils.StageCache.Get()
    identity = stage_cache.Insert(shadow)
    try:
        mesh = UsdGeom.Mesh.Define(shadow, "/Collision")
        mesh.CreatePointsAttr([relative.Transform(Gf.Vec3d(*v)) for v in source.GetPointsAttr().Get()])
        mesh.CreateFaceVertexCountsAttr(source.GetFaceVertexCountsAttr().Get())
        mesh.CreateFaceVertexIndicesAttr(source.GetFaceVertexIndicesAttr().Get())
        mesh.CreateOrientationAttr(source.GetOrientationAttr().Get())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(approximation)
        for schema in prim.GetAppliedSchemas():
            if schema.startswith("Physx") and not mesh.GetPrim().ApplyAPI(schema):
                raise ValueError(f"Cannot preserve the parent collider cooking schema: {schema}")
        for attribute in prim.GetAttributes():
            if attribute.GetName().startswith(("physx", "physics:")) and attribute.HasAuthoredValueOpinion():
                value = attribute.Get()
                if value is not None:
                    mesh.GetPrim().CreateAttribute(
                        attribute.GetName(), attribute.GetTypeName(), custom=attribute.IsCustom()
                    ).Set(value)
        return cooked_convexes(shadow, mesh.GetPrim())
    finally:
        stage_cache.Erase(identity)


def collision_snapshot(stage, root, robot_pose, frame_bias, *, body_poses=None):
    """Export scene colliders; measured body poses override stale USD transforms.

    With body_poses=None this is explicitly authored/reset geometry only. Runtime
    callers must supply every dynamic body's current native xyz/wxyz pose.
    """
    number = next(_SNAPSHOTS)
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from embodied_studio.simulation.geometry.sphere_geometry import native_sphere

    pose_matrix(robot_pose)
    planner_vertices([[0, 0, 0]], robot_pose, frame_bias)
    root_prim = stage.GetPrimAtPath(root)
    if not root_prim or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Select an existing scene root in metre/Z-up coordinates")
    cache = UsdGeom.XformCache()
    entries, issues, disabled, meshes, spheres = [], [], [], {}, {}
    collider_count = 0
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if any(("Deformable" in s or "Particle" in s) and "MaterialAPI" not in s for s in prim.GetAppliedSchemas()):
            issues.append({"prim": path, "code": "nonrigid_collision_unsupported"})
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            disabled.append(path)
            continue
        collider_count += 1
        label = path.strip("/").replace("/", "__")
        try:
            body = owning_body(prim)
            body_path = str(body.GetPath()) if body is not None else None
            world = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            if body_path and body_poses is not None:
                if body_path not in body_poses:
                    raise ValueError("Missing current native body pose; stale USD pose is not usable")
                # Keep authored scale in the local geometry, outside native pose. The shear
                # check runs on a C-order copy here; BLAS rounding depends on memory order.
                rigid_old = rigid_frame(np.asarray(cache.GetLocalToWorldTransform(body)).T.copy())
                world = pose_matrix(body_poses[body_path]) @ np.linalg.inv(rigid_old) @ world
            mesh = UsdGeom.Mesh(prim)
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none"
            if prim.IsA(UsdGeom.Sphere) or (mesh and approximation == "boundingSphere"):
                sphere = native_sphere(stage, prim)
                if sphere["body"] != body_path:
                    raise ValueError("Native sphere owning body differs from collision hierarchy")
                center = np.asarray(sphere["center"], dtype=float)
                radius = float(sphere["radius"])
                if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
                    raise ValueError("Invalid native sphere geometry")
                if body_path:
                    if body_poses is not None:
                        frame = pose_matrix(body_poses[body_path])
                    else:
                        frame = rigid_frame(np.asarray(cache.GetLocalToWorldTransform(body)).T)
                    center = center @ frame[:3, :3].T + frame[:3, 3]
                center = planner_vertices([center], robot_pose, frame_bias)[0].tolist()
                name = f"sphere_{number}_{label}"
                spheres[name] = {"pose": center + [1, 0, 0, 0], "radius": radius}
                entries.append(
                    {
                        "prim": path,
                        "body": body_path,
                        "approximation": "sphere" if prim.IsA(UsdGeom.Sphere) else approximation,
                        "geometry_origin": sphere["source"],
                        "planner_meshes": [],
                        "planner_spheres": [name],
                    }
                )
                continue
            if prim.IsA(UsdGeom.Xform):
                parts = parent_mesh_convexes(stage, prim)
                origin = "native_recooked_parent_mesh"
            elif not mesh:
                raise ValueError(f"Unsupported collision primitive {prim.GetTypeName()}")
            elif approximation in ("convexHull", "convexDecomposition"):
                parts = cooked_convexes(stage, prim)
                origin = "native_cooked_convex"
            elif approximation == "none" and not body_path:
                if list(mesh.GetHoleIndicesAttr().Get() or []):
                    raise ValueError("USD hole faces need explicit exported collision topology")
                vertices = list(map(list, mesh.GetPointsAttr().Get()))
                faces = triangle_faces(
                    vertices, list(mesh.GetFaceVertexCountsAttr().Get()), list(mesh.GetFaceVertexIndicesAttr().Get())
                )
                if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                    faces = [f[::-1] for f in faces]
                parts = [{"vertices": vertices, "faces": faces}]
                origin = "authored_static_triangles"
            else:
                raise ValueError(f"Unsupported collision approximation {approximation}; no visual mesh fallback")
            emitted = []
            for index, part in enumerate(parts):
                points = np.asarray(part["vertices"], dtype=float)
                vertices_world = points @ world[:3, :3].T + world[:3, 3]
                vertices = planner_vertices(vertices_world, robot_pose, frame_bias)
                faces = part["faces"]
                if np.linalg.det(world[:3, :3]) < 0:
                    faces = [f[::-1] for f in faces]
                # The pinned CuRobo mesh cache reuses vertices by mesh name. Every snapshot names its meshes afresh,
                # so a moved body never keeps a stale shape.
                name = f"collider_{number}_{label}_{index}"
                meshes[name] = {"vertices": vertices.tolist(), "faces": faces, "pose": [0, 0, 0, 1, 0, 0, 0]}
                emitted.append(name)
            entries.append(
                {
                    "prim": path,
                    "body": body_path,
                    "approximation": approximation,
                    "geometry_origin": origin,
                    "planner_meshes": emitted,
                }
            )
        except (ValueError, RuntimeError, TypeError) as exc:
            issues.append({"prim": path, "code": "collision_geometry_unavailable", "detail": str(exc)})
    if not collider_count:
        issues.append({"prim": root, "code": "no_enabled_colliders"})
    names = set()
    for entry in entries:
        for name in entry["planner_meshes"] + entry.get("planner_spheres", []):
            if name in names:
                raise ValueError(f"Collider name repeats in one collision snapshot: {name}")
            names.add(name)
    report = {
        "schema_version": 1,
        "root": str(Sdf.Path(root)),
        "robot_pose_wxyz": list(robot_pose),
        "frame_bias_m": list(frame_bias),
        "pose_source": "native" if body_poses is not None else "authored_initial",
        "collider_count": collider_count,
        "entries": entries,
        "disabled_colliders": disabled,
        "issues": issues,
        "ready": not issues,
        "scene_model": {"mesh": meshes, **({"sphere": spheres} if spheres else {})},
        "scope": "Single-pose geometry; no contact-skin, grasp exemption, future motion or reachability acceptance",
        "task_acceptance": False,
    }
    return report


def install_collision_snapshot(planner, snapshot):
    """Replace the motion and IK planner worlds together; never append the preset table."""
    if snapshot.get("ready") is not True or snapshot.get("issues"):
        raise ValueError("Cannot plan against an incomplete collision snapshot")
    from curobo.scene import Scene

    scene = Scene.create(snapshot["scene_model"])
    for name in ("motion_planner", "ik_solver"):
        solver = getattr(planner, name, None)
        if solver is not None:
            solver.update_world(scene)
    planner.scene_model = snapshot["scene_model"]
