"""Correct native mobile-robot support without replacing task-object contacts.

Thin cooked convexes can be queried but fail to contact GPU articulations. Static
triangle meshes use the same cooked hull boundary without replacing it by visual
geometry or a bounding box. Only support surfaces beneath mobile mounts are
adapted; furniture and task-object contact representations stay as authored.
"""

from pathlib import Path

import numpy as np

SOURCE_ATTRIBUTE = "embodied:sourceCollider"
PROXY_NAME = "__native_static_contact"
#: The version of the installed-surfaces report that task qualification reads.
SURFACE_REPORT_VERSION = 1


def validate_surface(part):
    """Require a closed, consistently oriented native convex boundary."""
    vertices = np.asarray(part["vertices"], dtype=float)
    faces = np.asarray(part["faces"])
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 4
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Invalid native static convex surface")
    edges = {}
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            key = tuple(sorted((int(a), int(b))))
            edges.setdefault(key, []).append((int(a), int(b)))
    if any(len(pair) != 2 or pair[0] != pair[1][::-1] for pair in edges.values()):
        raise ValueError("Native static convex surface must be closed and consistently oriented")
    centered = vertices - vertices.mean(axis=0)
    a, b, c = (centered[faces[:, i]] for i in range(3))
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) <= 0:
        raise ValueError("Native static convex surface must face outward")


def support_hits(vertices, faces, mounts):
    """Identify actual horizontal support beneath the selected mobile mounts."""
    from embodied_studio.simulation.geometry.static_support import horizontal_support

    hits = []
    for index, point in enumerate(mounts):
        point = np.asarray(point, dtype=float)
        height = horizontal_support(vertices, faces, point)
        if height is not None:
            hits.append({"mount_index": index, "height_m": height})
    return hits


def prepare_surfaces(asset, config, *, mobile_mounts=()):
    """Cook before creating SimulationContext, while the native cooker is ready."""
    mounts = [np.asarray(point, dtype=float).tolist() for point in mobile_mounts]
    if any(np.asarray(point).shape != (3,) or not np.isfinite(point).all() for point in mounts):
        raise ValueError("Mobile support requires finite three-dimensional mount positions")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

    from embodied_studio.simulation.geometry.collision_world import cooked_convexes, owning_body
    from embodied_studio.simulation.geometry.static_support import may_support

    asset = Path(asset).resolve(strict=True)
    before = asset.stat()
    source = Usd.Stage.Open(str(asset))
    if source is None:
        raise ValueError("Cannot open the fixed collision asset")
    cache = UsdUtils.StageCache.Get()
    identity = cache.Insert(source)
    records = {}
    transforms = UsdGeom.XformCache()
    try:
        for path in config["colliders"]:
            if not mounts:
                break
            prim = source.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Mesh):
                continue
            if (
                owning_body(prim) is not None
                or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull"
            ):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                raise ValueError(f"Declared static collider is disabled: {path}")
            transform = transforms.GetLocalToWorldTransform(prim)
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not points:
                raise ValueError(f"Static collider has no geometry: {path}")
            world = np.asarray([transform.Transform(Gf.Vec3d(*v)) for v in points])
            # A broad geometric filter avoids cooking unrelated furniture.
            if not any(may_support(world, point) for point in mounts):
                continue
            parts = cooked_convexes(source, prim)
            if len(parts) != 1:
                raise ValueError("A static convex hull must produce exactly one native convex")
            part = parts[0]
            world = np.asarray([transform.Transform(Gf.Vec3d(*v)) for v in part["vertices"]])
            hits = support_hits(world, part["faces"], mounts)
            if hits:
                validate_surface(part)
                records[path] = {**part, "support_hits": hits}
    finally:
        cache.Erase(identity)
    after = asset.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError("Native cooking changed the saved collision asset")
    return {"asset": asset, "surfaces": records, "mobile_mounts": mounts}


def install_surfaces(stage, root, prepared, asset):
    """Mount invisible native contact surfaces; preserve visual and physical values."""
    from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

    from embodied_studio.simulation.state.reset_bindings import remap_path

    if Path(asset).resolve(strict=True) != prepared["asset"]:
        raise ValueError("Prepared collision surfaces refer to a different saved asset")
    aliases, records = {}, []
    for original_path, part in prepared["surfaces"].items():
        path = remap_path(original_path, root)
        prim = stage.GetPrimAtPath(path)
        proxy_path = path + "/" + PROXY_NAME
        if not prim or stage.GetPrimAtPath(proxy_path):
            raise ValueError(f"Static contact surface mount is absent or occupied: {path}")
        validate_surface(part)
        mesh = UsdGeom.Mesh.Define(stage, proxy_path)
        mesh.CreatePointsAttr(part["vertices"])
        mesh.CreateFaceVertexCountsAttr([3] * len(part["faces"]))
        mesh.CreateFaceVertexIndicesAttr([i for face in part["faces"] for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateOrientationAttr("rightHanded")
        proxy = mesh.GetPrim()
        UsdGeom.Imageable(proxy).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(proxy).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(proxy).CreateApproximationAttr("none")
        PhysxSchema.PhysxCollisionAPI.Apply(proxy)
        for attribute in prim.GetAttributes():
            if attribute.GetName().startswith("physxCollision:") and attribute.HasAuthoredValueOpinion():
                proxy.CreateAttribute(attribute.GetName(), attribute.GetTypeName(), custom=attribute.IsCustom()).Set(
                    attribute.Get()
                )
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")
        if material:
            UsdShade.MaterialBindingAPI.Apply(proxy).Bind(material, materialPurpose="physics")
        owner = UsdPhysics.CollisionAPI(prim).GetSimulationOwnerRel().GetTargets()
        if owner:
            UsdPhysics.CollisionAPI(proxy).CreateSimulationOwnerRel().SetTargets(owner)
        proxy.CreateAttribute(SOURCE_ATTRIBUTE, Sdf.ValueTypeNames.String, custom=True).Set(path)
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        aliases[path] = proxy_path
        vertices = np.asarray(part["vertices"])
        records.append(
            {
                "source_collider": original_path,
                "native_collider": proxy_path,
                "vertices": len(vertices),
                "triangles": len(part["faces"]),
                "local_bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
                "support_hits": part["support_hits"],
                "representation": "Exact native cooked convex boundary as static triangles",
            }
        )
    # Preserve explicit pair exclusions when a collider path now has a proxy.
    for prim in list(stage.Traverse()):
        if not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            continue
        targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
        destination = stage.GetPrimAtPath(aliases.get(str(prim.GetPath()), str(prim.GetPath())))
        UsdPhysics.FilteredPairsAPI.Apply(destination).CreateFilteredPairsRel().SetTargets(
            [Sdf.Path(aliases.get(str(p), str(p))) for p in targets]
        )
    return {
        "status": "installed",
        "version": SURFACE_REPORT_VERSION,
        "source_asset_unchanged": True,
        "colliders": records,
        "mobile_mounts": prepared["mobile_mounts"],
        "scope": "Mobile support surfaces only; other authored collider representations unchanged",
    }
