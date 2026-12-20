"""Read-only checks for visual materials on the composed simulation stage.

A material can be addressable in USD while absent from renderer traversal when
one of its ancestors is an undefined ``over``. Do not repair saved scenes here:
report the authoring error before policy observations are collected.
"""

from pathlib import Path


class VisualMaterialError(ValueError):
    pass


def material_problem(prim):
    """Return the bound surface/shader or a concrete renderability problem."""
    from pxr import Sdf, UsdShade

    material, binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        if binding and binding.GetTargets():
            return None, None, f"Unresolved visual material binding at {prim.GetPath()}"
        return None, None, None

    def renderable(node):
        return node and node.IsDefined() and node.IsActive() and node.IsLoaded() and not node.IsAbstract()

    if not renderable(material.GetPrim()):
        return material, None, f"Undefined or inactive visual material: {material.GetPath()}"
    # RTX uses the MDL terminal when present; a universal surface is the fallback.
    shader = None
    for context in ("mdl", ""):
        output = material.GetSurfaceOutput(context)
        if output and output.HasConnectedSource():
            shader, _, _ = material.ComputeSurfaceSource(context)
            break
        if output and output.GetAttr().GetConnections():
            return material, None, f"Unresolved surface shader: {material.GetPath()}"
    if not shader:
        return material, None, f"Missing surface shader: {material.GetPath()}"
    stage = prim.GetStage()
    pending, seen = [shader.GetPrim()], set()
    while pending:
        node = pending.pop()
        path = str(node.GetPath())
        if path in seen:
            continue
        seen.add(path)
        if not renderable(node):
            return material, shader, f"Undefined or inactive shader: {path}"
        for attr in node.GetAttributes():
            if not attr.GetName().startswith(("inputs:", "outputs:")):
                continue
            for connection in attr.GetConnections():
                source = stage.GetPropertyAtPath(connection)
                if not source:
                    return material, shader, f"Unresolved shader connection: {connection}"
                pending.append(source.GetPrim())
            value = attr.Get()
            if (
                isinstance(value, Sdf.AssetPath)
                and value.path
                and (attr.GetBaseName() == "file" or attr.GetBaseName().endswith("_texture"))
            ):
                # Resolved URI resources are owned by the configured USD resolver.
                # Local texture paths must exist in the composed asset context.
                resolved = value.resolvedPath
                if not resolved or ("://" not in resolved and not Path(resolved).is_file()):
                    return material, shader, f"Unresolved material texture: {attr.GetPath()}"
    return material, shader, None


def validate_visual_materials(stage, root):
    """Validate visible authored geometry; leave third-party robot assets alone."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(root)
    if not prim:
        raise VisualMaterialError(f"Missing authored scene: {root}")
    checked, materials, issues = 0, set(), []
    for item in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not (item.IsA(UsdGeom.Gprim) or item.IsA(UsdGeom.Subset)):
            continue
        imageable = UsdGeom.Imageable(item if item.IsA(UsdGeom.Gprim) else item.GetParent())
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() in ("guide", "proxy"):
            continue
        checked += 1
        material, _, problem = material_problem(item)
        if material:
            materials.add(str(material.GetPath()))
        if problem:
            issues.append(f"{item.GetPath()}: {problem}")
    if issues:
        raise VisualMaterialError(
            "Visual material validation failed. Repair the material hierarchy/bindings and "
            "revalidate a new task version before evaluation. " + "; ".join(dict.fromkeys(issues))[:3000]
        )
    return {
        "status": "passed",
        "geometry_checked": checked,
        "materials_checked": len(materials),
        "scope": "Composed visual material hierarchy, shader connections and texture resources; "
        "native RGB appearance must also be inspected",
    }
