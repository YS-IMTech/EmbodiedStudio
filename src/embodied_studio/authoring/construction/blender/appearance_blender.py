"""Blender-only material helpers for portable USD: image materials, procedural fabric
detail and selected-object base-color baking.

No object recipes and no physical changes. The author supplies the shader and
chooses the objects. This module is copied into each immutable Blender build.
"""

import json
from pathlib import Path
import time

import bpy


def image_material(
    name, texture, *, roughness=0.5, metallic=0.0, roughness_texture=None, normal_texture=None, normal_strength=1.0
):
    """Open-ended image material; texture content is supplied by the author."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    color = tree.nodes.new("ShaderNodeTexImage")
    color.image = bpy.data.images.load(str(texture), check_existing=True)
    color.extension = "REPEAT"
    tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
    if roughness_texture:
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(roughness_texture), check_existing=True)
        node.image.colorspace_settings.name = "Non-Color"
        node.extension = "REPEAT"
        tree.links.new(node.outputs["Color"], shader.inputs["Roughness"])
    if normal_texture:
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(normal_texture), check_existing=True)
        node.image.colorspace_settings.name = "Non-Color"
        node.extension = "REPEAT"
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = normal_strength
        tree.links.new(node.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    return material


def fabric_detail(material, *, style="plain_weave", repeats=(96, 96), strength=0.25, resolution=1024, roughness=None):
    """Add a packed tangent-space textile normal map without changing base color.

    The caller selects the style and texture scale to match the reference.
    This is render detail, not yarn geometry, collision thickness or a fabric
    physics preset. Existing UVs, colors, labels and material regions are kept.
    """
    import math

    import numpy as np

    if style not in {"plain_weave", "canvas", "terry"}:
        raise ValueError("Choose plain_weave, canvas or terry")
    if (
        type(resolution) is not int
        or resolution not in {256, 512, 1024, 2048}
        or len(repeats) != 2
        or any(not math.isfinite(v) or v <= 0 for v in repeats)
        or not math.isfinite(strength)
        or not 0 <= strength <= 1
    ):
        raise ValueError("Provide positive repeats, a supported texture size and strength within 0..1")
    material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    if shader is None:
        raise ValueError("Fabric detail requires a Principled shader")
    grid = (np.arange(resolution, dtype=np.float32) + 0.5) / resolution
    u, v = np.meshgrid(grid * repeats[0], grid * repeats[1])
    if style == "terry":
        height = 0.65 * np.cos(2 * np.pi * u) * np.cos(2 * np.pi * v)
        height += 0.2 * np.sin(4 * np.pi * u + 1.3 * np.sin(2 * np.pi * v))
    else:
        cross = np.cos(np.pi * np.floor(u)) * np.cos(np.pi * np.floor(v))
        warp, weft = np.cos(2 * np.pi * u), np.cos(2 * np.pi * v)
        height = np.where(cross > 0, 0.75 * warp + 0.12 * weft, 0.75 * weft + 0.12 * warp)
        if style == "canvas":
            height += 0.12 * np.cos(6 * np.pi * u) * np.cos(6 * np.pi * v)
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    # Bake the strength into the normal RGB; USD export need not reproduce a
    # Blender-only NormalMap strength operation.
    normal = np.stack([-dx * strength, -dy * strength, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    rgba = np.ones((resolution, resolution, 4), dtype=np.float32)
    rgba[:, :, :3] = 0.5 * normal + 0.5
    image = bpy.data.images.new("FabricDetail_" + material.name, width=resolution, height=resolution, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.name = "Fabric detail normal"
    texture.image = image
    texture.extension = "REPEAT"
    node = tree.nodes.new("ShaderNodeNormalMap")
    node.inputs["Strength"].default_value = 1.0
    tree.links.new(texture.outputs["Color"], node.inputs["Color"])
    tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])
    if roughness is not None:
        if not math.isfinite(roughness) or not 0 <= roughness <= 1:
            raise ValueError("Roughness must be within 0..1")
        shader.inputs["Roughness"].default_value = roughness
    return image


def bake_selected_colors(output):
    raw = bpy.context.scene.get("embodied_appearance_export")
    if raw is None:
        return {"enabled": False, "objects": [], "elapsed_seconds": 0}
    config = json.loads(raw)
    if (
        not isinstance(config, dict)
        or set(config) - {"objects", "resolution"}
        or not isinstance(config.get("objects"), list)
        or not config["objects"]
        or any(not isinstance(n, str) for n in config["objects"])
        or len(set(config["objects"])) != len(config["objects"])
    ):
        raise ValueError("embodied_appearance_export must select distinct mesh object names")
    resolution = config.get("resolution", 512)
    if type(resolution) is not int or resolution not in {256, 512, 1024, 2048}:
        raise ValueError("Select a color-bake resolution of 256, 512, 1024 or 2048")
    started = time.monotonic()
    scene = bpy.context.scene
    saved = (
        scene.render.engine,
        scene.cycles.samples,
        scene.render.bake.use_pass_direct,
        scene.render.bake.use_pass_indirect,
        scene.render.bake.use_pass_color,
    )
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    records = []
    try:
        for index, name in enumerate(config["objects"]):
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH" or obj.hide_render or obj.hide_get():
                raise ValueError(f"Select a visible mesh for appearance baking: {name}")
            if not obj.data.uv_layers or not obj.material_slots:
                raise ValueError(f"Author UVs and materials before baking: {name}")
            # Per-object material copies prevent one object's baked UV map from
            # replacing another object's shared shader.
            obj.data = obj.data.copy()
            for slot in obj.material_slots:
                if slot.material is None or not slot.material.use_nodes:
                    raise ValueError(f"Baking requires authored node materials: {name}")
                slot.material = slot.material.copy()
                if not slot.material.node_tree.nodes.get("Principled BSDF"):
                    raise ValueError(f"Base-color bake requires a Principled shader: {name}")
            image = bpy.data.images.new(f"Appearance_{index:03d}", width=resolution, height=resolution, alpha=False)
            image.colorspace_settings.name = "sRGB"
            nodes = []
            for slot in obj.material_slots:
                tree = slot.material.node_tree
                node = tree.nodes.new("ShaderNodeTexImage")
                node.image = image
                tree.nodes.active = node
                outputs = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output]
                if len(outputs) != 1:
                    raise ValueError("Color bake requires one active material output")
                surface = outputs[0].inputs["Surface"]
                original_links = [link.from_socket for link in surface.links]
                shader = tree.nodes.get("Principled BSDF")
                emission = tree.nodes.new("ShaderNodeEmission")
                base = shader.inputs["Base Color"]
                if base.is_linked:
                    tree.links.new(base.links[0].from_socket, emission.inputs["Color"])
                else:
                    emission.inputs["Color"].default_value = base.default_value
                tree.links.new(emission.outputs["Emission"], surface)
                nodes.append((tree, node, emission, surface, original_links))
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            try:
                # Route Base Color through emission so metallic weighting,
                # lighting and shadows cannot leak into the retained color map.
                bpy.ops.object.bake(type="EMIT", use_clear=True, margin=8)
            finally:
                for tree, node, emission, surface, links in nodes:
                    tree.nodes.remove(emission)
                    for socket in links:
                        tree.links.new(socket, surface)
            texture = Path(output) / "textures" / f"appearance-{index:03d}.png"
            texture.parent.mkdir(parents=True, exist_ok=True)
            image.filepath_raw = str(texture)
            image.file_format = "PNG"
            image.save()
            for tree, node, *_ in nodes:
                shader = tree.nodes.get("Principled BSDF")
                tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
            records.append(
                {
                    "object": name,
                    "channel": "base_color",
                    "resolution": resolution,
                    "texture": str(texture.relative_to(output)),
                    "scope": "unlit color only; roughness/normal export must be checked separately",
                }
            )
    finally:
        (
            scene.render.engine,
            scene.cycles.samples,
            scene.render.bake.use_pass_direct,
            scene.render.bake.use_pass_indirect,
            scene.render.bake.use_pass_color,
        ) = saved
    return {"enabled": True, "objects": records, "elapsed_seconds": time.monotonic() - started}
