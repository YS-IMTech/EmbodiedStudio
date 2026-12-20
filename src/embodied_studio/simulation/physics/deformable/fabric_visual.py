"""Optional fabric render shell driven by native deformable skinning.

Simulation triangles stay unchanged. The existing body path becomes an Xform,
preserving tensor identities. No point writes or grasp constraints are added.
"""

from embodied_studio.simulation.physics.physics import require_fields, require_number


def validate_render_surface(spec):
    require_fields(spec, "thickness_m", "render surface", optional=("smooth",))
    require_number(spec["thickness_m"], "render thickness", minimum=0)
    if spec["thickness_m"] <= 0:
        raise ValueError("Render thickness must be positive")
    if "smooth" in spec and type(spec["smooth"]) is not bool:
        raise ValueError("Render smooth must be a boolean")
    return spec


def shell_layers(points, triangles, thickness):
    """The shell's two offset layers (shell_geometry's points): each vertex moved half the thickness along its
    summed face normal, to either side."""
    import numpy as np

    xyz = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    face_normals = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    normals = np.zeros_like(xyz)
    for corner in range(3):
        np.add.at(normals, tri[:, corner], face_normals)
    magnitude = np.linalg.norm(normals, axis=1)
    if (magnitude < 1e-15).any():
        raise ValueError("Render shell needs consistently oriented, nondegenerate surface faces")
    normals /= magnitude[:, None]
    return np.concatenate([xyz + normals * thickness / 2, xyz - normals * thickness / 2])


def shell_geometry(points, triangles, thickness, *, local_to_world=None):
    """Offset both sides and close only boundary edges, preserving eyelet holes."""
    import numpy as np

    xyz = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(xyz) < 3 or len(tri) < 1 or not np.isfinite(xyz).all():
        raise ValueError("Render shell requires a finite triangle surface")
    if local_to_world is not None:
        frame = np.asarray(local_to_world, dtype=np.float64)
        if (
            frame.shape != (4, 4)
            or not np.isfinite(frame).all()
            or not np.allclose(frame[:, 3], [0, 0, 0, 1], atol=1e-12)
        ):
            raise ValueError("Render shell requires a finite affine transform")
        try:
            inverse = np.linalg.inv(frame)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Render shell requires an invertible transform") from exc
        # Translation and orthogonal transforms preserve the original path
        # exactly. A scaled parent must not scale a thickness expressed in metres.
        linear = frame[:3, :3]
        if not np.allclose(linear @ linear.T, np.eye(3), rtol=1e-7, atol=1e-7):
            world = (np.column_stack((xyz, np.ones(len(xyz)))) @ frame)[:, :3]
            shell, faces, face_source, corners = shell_geometry(world, tri, thickness)
            local = (np.column_stack((shell, np.ones(len(shell)))) @ inverse)[:, :3]
            return local, faces, face_source, corners
    n = len(xyz)
    shell_points = shell_layers(xyz, tri, thickness)
    shell_triangles = [*tri.tolist(), *(tri[:, [2, 1, 0]] + n).tolist()]
    face_source = list(range(len(tri))) * 2
    corner_source = [
        *np.arange(len(tri) * 3).reshape(-1, 3).tolist(),
        *np.arange(len(tri) * 3).reshape(-1, 3)[:, [2, 1, 0]].tolist(),
    ]
    edges = {}
    for face, vertices in enumerate(tri):
        for corner in range(3):
            a, b = int(vertices[corner]), int(vertices[(corner + 1) % 3])
            edges.setdefault(tuple(sorted((a, b))), []).append((a, b, face, corner))
    for occurrences in edges.values():
        if len(occurrences) != 1:
            continue
        a, b, face, corner = occurrences[0]
        shell_triangles.extend([[a, a + n, b + n], [a, b + n, b]])
        face_source.extend([face, face])
        ca, cb = face * 3 + corner, face * 3 + (corner + 1) % 3
        corner_source.extend([[ca, ca, cb], [ca, cb, cb]])
    return (shell_points, np.asarray(shell_triangles), np.asarray(face_source), np.asarray(corner_source).reshape(-1))


def surface_body_path(sim_prim):
    """Resolve single meshes and explicit hierarchies to their body key."""
    candidate = sim_prim
    while candidate and not candidate.IsPseudoRoot():
        if candidate.HasAPI("OmniPhysicsDeformableBodyAPI"):
            return str(candidate.GetPath())
        candidate = candidate.GetParent()
    raise ValueError(f"Surface simulation mesh has no deformable body: {sim_prim.GetPath()}")


def create_render_hierarchy(stage, path, spec):
    """Convert unconfigured Blender geometry into explicit native components."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    validate_render_surface(spec)
    prim = stage.GetPrimAtPath(path)
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    shell_points, shell_triangles, face_source, corner_source = shell_geometry(
        points,
        indices,
        spec["thickness_m"],
        local_to_world=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
    )
    # A temporary layer avoids recursively copying a prim into its own subtree.
    scratch = Sdf.Layer.CreateAnonymous()
    if not Sdf.CopySpec(stage.GetRootLayer(), path, scratch, "/RenderMesh"):
        raise ValueError("Cannot snapshot the authored surface appearance")
    render_path, sim_path = path + "/RenderMesh", path + "/SimulationMesh"
    for child in (render_path, sim_path):
        if stage.GetPrimAtPath(child):
            raise ValueError(f"Reserved fabric hierarchy path already exists: {child}")
    stage.DefinePrim(render_path, "Mesh")
    if not Sdf.CopySpec(scratch, "/RenderMesh", stage.GetRootLayer(), render_path):
        raise ValueError("Cannot preserve the authored surface appearance")
    render = UsdGeom.Mesh(stage.GetPrimAtPath(render_path))
    render_prim = render.GetPrim()
    for attribute in list(render_prim.GetAttributes()):
        if attribute.GetName().startswith("xformOp"):
            render_prim.RemoveProperty(attribute.GetName())
    render.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(shell_points.astype(np.float32)))
    render.CreateFaceVertexCountsAttr([3] * len(shell_triangles))
    render.CreateFaceVertexIndicesAttr(shell_triangles.reshape(-1).tolist())
    render.CreateSubdivisionSchemeAttr("none")
    render.CreateDoubleSidedAttr(False)
    render_prim.RemoveProperty("normals")
    render_prim.RemoveProperty("extent")
    render.CreatePurposeAttr("render")
    for pv in UsdGeom.PrimvarsAPI(render).GetPrimvars():
        if not pv.HasValue():
            continue
        values = pv.ComputeFlattened()
        interpolation = pv.GetInterpolation()
        if interpolation in ("vertex", "varying"):
            remap = list(range(len(points))) * 2
        elif interpolation == "faceVarying":
            remap = corner_source
        elif interpolation == "uniform":
            remap = face_source
        else:
            continue
        if values is None:
            continue
        if pv.IsIndexed():
            pv.BlockIndices()
        pv.Set(type(values)([values[int(index)] for index in remap]))
    for subset in UsdGeom.Subset.GetAllGeomSubsets(render):
        original = set(subset.GetIndicesAttr().Get())
        subset.CreateIndicesAttr([i for i, source in enumerate(face_source) if int(source) in original])
    if spec.get("smooth", True):
        normals = np.zeros_like(shell_points)
        normals_face = np.cross(
            shell_points[shell_triangles[:, 1]] - shell_points[shell_triangles[:, 0]],
            shell_points[shell_triangles[:, 2]] - shell_points[shell_triangles[:, 0]],
        )
        for corner in range(3):
            np.add.at(normals, shell_triangles[:, corner], normals_face)
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-15)
        render.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        render.SetNormalsInterpolation("vertex")
    sim = UsdGeom.Mesh.Define(stage, sim_path)
    sim.CreatePointsAttr(points)
    sim.CreateFaceVertexCountsAttr([3] * (len(indices) // 3))
    sim.CreateFaceVertexIndicesAttr(indices)
    sim.CreateSubdivisionSchemeAttr("none")
    sim.CreatePurposeAttr("guide")
    sim_prim = sim.GetPrim()
    prim.SetTypeName("Xform")
    prim.ApplyAPI("OmniPhysicsDeformableBodyAPI")
    sim_prim.ApplyAPI("OmniPhysicsSurfaceDeformableSimAPI")
    sim_prim.GetAttribute("omniphysics:restShapePoints").Set(points)
    sim_prim.GetAttribute("omniphysics:restTriVtxIndices").Set(
        [Gf.Vec3i(*indices[i : i + 3]) for i in range(0, len(indices), 3)]
    )
    UsdPhysics.CollisionAPI.Apply(sim_prim)
    for target, bind_points in ((sim_prim, points), (render_prim, render.GetPointsAttr().Get())):
        if not target.ApplyAPI("OmniPhysicsDeformablePoseAPI", "custom"):
            raise ValueError("Installed runtime lacks native deformable render binding")
        target.GetAttribute("deformablePose:custom:omniphysics:purposes").Set(["bindPose"])
        target.GetAttribute("deformablePose:custom:omniphysics:points").Set(bind_points)
    for attribute in list(prim.GetAttributes()):
        name = attribute.GetName()
        if name in {
            "points",
            "faceVertexCounts",
            "faceVertexIndices",
            "normals",
            "extent",
            "subdivisionScheme",
            "doubleSided",
        } or name.startswith("primvars:"):
            prim.RemoveProperty(name)
    for child in list(prim.GetChildren()):
        if child.IsA(UsdGeom.Subset):
            stage.RemovePrim(child.GetPath())
    return sim_prim
