"""Conservative composed-USD comparison for appearance edits.

All geometry is retained in the comparison, including render meshes. Only
explicit shading data is ignored. Equality is content equivalence in the loaded
USD world, not task acceptance, robot validation or a simulation trial.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from embodied_studio.json_files import write_json


def physical_content(asset: Path) -> dict:
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

    asset = Path(asset).resolve(strict=True)
    stage = Usd.Stage.Open(str(asset))
    if not stage:
        raise ValueError("Cannot open USD for physical-content comparison")
    layers, resources, unresolved = UsdUtils.ComputeAllDependencies(str(asset))
    if unresolved:
        raise ValueError(f"Unresolved USD dependencies: {unresolved}")
    for path in [*(Path(layer.realPath) for layer in layers), *(Path(r) for r in resources)]:
        if not path.is_file():
            raise ValueError(f"Missing USD dependency: {path}")
    contents = {}

    def value(item):
        if isinstance(item, Sdf.AssetPath):
            path = Path(item.resolvedPath) if item.resolvedPath else asset.parent / item.path
            if not path.is_file():
                raise ValueError(f"Unresolved physical asset: {item.path}")
            # Compare referenced bytes directly, reading each resolved file once.
            resolved = path.resolve()
            if resolved not in contents:
                contents[resolved] = resolved.read_bytes()
            return {"asset_content": contents[resolved]}
        if isinstance(item, dict):
            return {str(k): value(v) for k, v in item.items()}
        if type(item).__name__ == "AssetPathArray":
            return [value(v) for v in item]
        if item is None or isinstance(item, (str, bool, int, float)):
            return item
        # Typed USD values have deterministic representations including order.
        return str(item)

    def has_physics(prim):
        return "physics" in str(prim.GetMetadata("apiSchemas")).lower() or any(
            "physics" in p.GetName().lower() for p in prim.GetProperties()
        )

    def schema_tokens(prim):
        operation = prim.GetMetadata("apiSchemas")
        if operation is None:
            return {}
        result = {
            name: [v for v in getattr(operation, name) if v != "MaterialBindingAPI"]
            for name in (
                "explicitItems",
                "addedItems",
                "prependedItems",
                "appendedItems",
                "deletedItems",
                "orderedItems",
            )
        }
        return {**result, "is_explicit": operation.isExplicit} if any(result.values()) else {}

    ignored = set()
    for prim in stage.TraverseAll():
        if (
            prim.IsA(UsdShade.Material)
            or prim.IsA(UsdShade.Shader)
            or prim.IsA(UsdGeom.Camera)
            or prim.GetTypeName().endswith("Light")
        ) and not has_physics(prim):
            ignored.add(str(prim.GetPath()))
    # Pure shader organization scopes are not world geometry. Never ignore a
    # transform-bearing parent, a physical material, or a non-shader child.
    for prim in reversed(list(stage.TraverseAll())):
        if (
            prim.IsA(UsdGeom.Scope)
            and not prim.GetAuthoredProperties()
            and prim.GetChildren()
            and all(str(child.GetPath()) in ignored for child in prim.GetChildren())
        ):
            ignored.add(str(prim.GetPath()))

    prims = {}
    for prim in stage.TraverseAll():
        path = str(prim.GetPath())
        if path in ignored:
            continue
        if prim.IsInstance() or prim.IsInstanceable():
            raise ValueError("Instanced geometry needs an expanded physical comparison; no equality claim is made")
        attrs = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            # st is the USD interchange texture coordinate. Unknown primvars
            # are conservatively retained (may drive a physical adapter).
            if name in {"primvars:st", "primvars:st:indices", "primvars:displayColor", "primvars:displayOpacity"}:
                continue
            attrs[name] = {
                "type": str(attr.GetTypeName()),
                "default": value(attr.Get()),
                "samples": [(t, value(attr.Get(t))) for t in attr.GetTimeSamples()],
                "metadata": value(
                    {
                        k: v
                        for k, v in attr.GetAllMetadata().items()
                        if k not in {"default", "timeSamples", "documentation", "displayName", "displayGroup"}
                    }
                ),
                "connections": [str(p) for p in attr.GetConnections()],
            }
        rels = {}
        for rel in prim.GetRelationships():
            name = rel.GetName()
            if name.startswith("material:binding") and "physics" not in name.lower():
                continue
            rels[name] = [str(v) for v in rel.GetTargets()]
        prims[path] = {
            "type": prim.GetTypeName(),
            "active": prim.IsActive(),
            "instanceable": prim.IsInstanceable(),
            "schemas": sorted(s for s in prim.GetAppliedSchemas() if s != "MaterialBindingAPI"),
            # Preserve unknown vendor schema tokens even in a USD-only process
            # where PhysX/OmniPhysics schema plugins have not been registered.
            "authored_schema_tokens": schema_tokens(prim),
            "attributes": attrs,
            "relationships": rels,
            "custom_data": value(prim.GetCustomData()),
        }
    world = {
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "time_codes_per_second": stage.GetTimeCodesPerSecond(),
        "start_time": stage.GetStartTimeCode(),
        "end_time": stage.GetEndTimeCode(),
        "prims": prims,
    }
    return {"asset": str(asset), "world": world}


def compare_physical_content(before: Path, after: Path) -> dict:
    a, b = physical_content(before), physical_content(after)
    prims_a, prims_b = a["world"]["prims"], b["world"]["prims"]
    changed = sorted(p for p in prims_a.keys() | prims_b.keys() if prims_a.get(p) != prims_b.get(p))
    equal = a["world"] == b["world"]

    def summary(content):
        return {
            "asset": content["asset"],
            "world_settings": {k: v for k, v in content["world"].items() if k != "prims"},
            "scope": "composed USD geometry/physics equality; no task acceptance or simulation outcome",
        }

    return {
        "schema_version": 1,
        "physical_content_unchanged": equal,
        "required_followup": "native_appearance_and_independent_reload" if equal else "affected_native_physical_checks",
        "changed_prims": changed,
        "before": summary(a),
        "after": summary(b),
        "evidence_relabeling_allowed": False,
    }


def apply_material_export(configured: Path, exported: Path, output: Path) -> dict:
    """Transfer Blender shading onto a COPY of an unchanged configured world.

    Geometry edits are rejected, not ignored. This produces a new native asset
    and a content comparison; old candidate receipts are never relabeled.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

    configured, exported = Path(configured).resolve(strict=True), Path(exported).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise ValueError("Appearance output must be a new directory")
    base = Usd.Stage.Open(str(configured))
    look = Usd.Stage.Open(str(exported))
    if not base or not look:
        raise ValueError("Both configured and Blender USD must open")
    mesh_names = {str(p.GetPath()) for p in base.Traverse() if p.IsA(UsdGeom.Mesh)}
    source_names = {str(p.GetPath()) for p in look.Traverse() if p.IsA(UsdGeom.Mesh)}
    if mesh_names != source_names:
        raise ValueError("Geometry membership changed; use the native adapter and affected checks")
    a_cache, b_cache = UsdGeom.XformCache(), UsdGeom.XformCache()
    for name in sorted(mesh_names):
        a, b = base.GetPrimAtPath(name), look.GetPrimAtPath(name)
        for field in ["points", "faceVertexCounts", "faceVertexIndices", "orientation", "subdivisionScheme"]:
            if str(a.GetAttribute(field).Get()) != str(b.GetAttribute(field).Get()):
                raise ValueError(f"Geometry {field} changed at {name}; reconfigure/recheck affected physics")
        if a_cache.GetLocalToWorldTransform(a) != b_cache.GetLocalToWorldTransform(b):
            raise ValueError(f"Transform changed at {name}; reconfigure/recheck affected physics")
    # Retain the entire configured payload, including authored physics.yml and
    # local resources. Require contained dependencies before and after copying.
    layers, resources, missing = UsdUtils.ComputeAllDependencies(str(configured))
    paths = {Path(layer.realPath).resolve() for layer in layers} | {Path(r).resolve() for r in resources}
    if missing or any(not p.is_relative_to(configured.parent) for p in paths):
        raise ValueError("Configured assets must have resolved, contained dependencies")
    shutil.copytree(configured.parent, output)
    stage = Usd.Stage.Open(str(output / configured.name))
    root = stage.GetRootLayer()
    default = stage.GetDefaultPrim()
    if not default:
        raise ValueError("Configured scene must define a portable default prim")
    material_root = default.GetPath().AppendChild("AppearanceMaterials")
    if stage.GetPrimAtPath(material_root):
        raise ValueError("Select an unrefined source or a fresh material namespace")
    UsdGeom.Scope.Define(stage, material_root)
    flat = look.Flatten()
    material_map, textures = {}, {}
    for index, material in enumerate(p for p in look.Traverse() if p.IsA(UsdShade.Material)):
        if any("physics" in s.lower() for s in material.GetAppliedSchemas()):
            raise ValueError("Blender appearance export must not replace a physical material")
        path = material_root.AppendChild(f"Material_{index:03d}")
        Sdf.CopySpec(flat, material.GetPath(), root, path)
        material_map[str(material.GetPath())] = path
        # Flattened exports retain resolved texture provenance; copy each texture once
        # into a numbered resource and author portable relative paths.
        for prim in Usd.PrimRange(material):
            dest = prim.GetPath().ReplacePrefix(material.GetPath(), path)
            for attr in prim.GetAttributes():
                value = attr.Get()
                if isinstance(value, Sdf.AssetPath) and value.path:
                    source = Path(value.resolvedPath) if value.resolvedPath else exported.parent / value.path
                    source = source.resolve(strict=True)
                    if not source.is_relative_to(exported.parent):
                        raise ValueError("Texture resources must belong to the retained Blender export")
                    if source not in textures:
                        textures[source] = Path("appearance_textures") / f"texture-{len(textures):03d}{source.suffix}"
                        (output / textures[source]).parent.mkdir(exist_ok=True)
                        shutil.copyfile(source, output / textures[source])
                    relative = textures[source]
                    stage.GetPrimAtPath(dest).GetAttribute(attr.GetName()).Set(Sdf.AssetPath(str(relative)))
    binding_count = 0
    for prim in look.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
            continue
        target = stage.GetPrimAtPath(prim.GetPath())
        if prim.IsA(UsdGeom.Subset):
            # Blender names material face groups after their material. A shader
            # rename therefore changes subset names although the faces are the
            # same. Match the exact partition, preserve the configured paths.
            parent = stage.GetPrimAtPath(prim.GetParent().GetPath())
            fields = ("indices", "familyName", "elementType")
            matches = [
                child
                for child in parent.GetChildren()
                if child.IsA(UsdGeom.Subset)
                and all(str(child.GetAttribute(f).Get()) == str(prim.GetAttribute(f).Get()) for f in fields)
            ]
            if len(matches) != 1:
                raise ValueError(f"Material face partition changed at {prim.GetPath()}; rebuild/check the candidate")
            target = matches[0]
        if not target:
            raise ValueError(f"Missing matching configured geometry: {prim.GetPath()}")
        for attr in prim.GetAttributes():
            if attr.GetName() in {"primvars:st", "primvars:st:indices"}:
                Sdf.CopySpec(flat, attr.GetPath(), root, target.GetPath().AppendProperty(attr.GetName()))
        for rel in prim.GetRelationships():
            if rel.GetName() != "material:binding":
                continue
            targets = rel.GetTargets()
            if len(targets) != 1 or str(targets[0]) not in material_map:
                raise ValueError("Expected one exported visual material binding")
            UsdShade.MaterialBindingAPI.Apply(target).Bind(
                UsdShade.Material(stage.GetPrimAtPath(material_map[str(targets[0])]))
            )
            binding_count += 1
    root.Save()
    # Validate exactly how task loaders compose the saved default prim.
    referenced = Usd.Stage.CreateInMemory()
    reference_root = referenced.DefinePrim("/World/LoadedScene")
    reference_root.GetReferences().AddReference(str(output / configured.name))
    for prim in referenced.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
            continue
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
        if binding and binding.GetMaterialPath():
            material = UsdShade.Material(referenced.GetPrimAtPath(binding.GetMaterialPath()))
            if not material or not material.ComputeSurfaceSource()[0]:
                raise ValueError(f"Material is unavailable after default-prim composition: {prim.GetPath()}")
    from embodied_studio.authoring.construction.appearance.visual_materials import validate_visual_materials

    material_report = validate_visual_materials(referenced, "/World/LoadedScene")
    comparison = compare_physical_content(configured, output / configured.name)
    if not comparison["physical_content_unchanged"]:
        raise ValueError("Material transfer changed physical content; output is not eligible for visual-only use")
    result = {
        "status": "appearance_transferred",
        "bindings": binding_count,
        "configured_source": str(configured),
        "blender_export": str(exported),
        "comparison": comparison,
        "visual_materials": material_report,
        "native_appearance": "not_run",
        "independent_reload": "not_run",
    }
    write_json(output / "appearance-transfer.json", result)
    return result
