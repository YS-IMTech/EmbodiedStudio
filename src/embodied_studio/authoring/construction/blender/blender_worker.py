"""Blender-only worker: execute editable code, retain .blend and export geometry.

No Isaac physics schema is inferred here. This worker is also retained per build.
"""

import json
import os
from pathlib import Path
import runpy
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from appearance_blender import bake_selected_colors


def main():
    if bpy.app.version < (4, 2, 0):
        raise RuntimeError(f"Blender 4.2 or newer is required, not {bpy.app.version_string}")
    request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    output = Path(request["output"])
    os.environ["EMBODIED_INPUTS"] = request["inputs"]
    # Start without factory objects. The authored script supplies the scene.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    sys.path.insert(0, str(Path(request["script"]).parent))
    sys.dont_write_bytecode = True
    started = time.perf_counter()
    runpy.run_path(request["script"], run_name="__main__")
    timings = {"authoring_script_seconds": time.perf_counter() - started}
    started = time.perf_counter()
    scene = bpy.context.scene
    if scene.unit_settings.scale_length != 1.0:
        raise ValueError("Author in metres with unit scale 1.0")
    meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Authored scene contains no mesh objects")
    appearance = bake_selected_colors(output)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))
    # Hidden editable boolean operands must not become visible/native colliders.
    # Still evaluate the modifiers in render mode before serializing the meshes.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if not obj.hide_render and not obj.hide_get():
            obj.select_set(True)
    options = {
        "filepath": str(output / "scene.usdc"),
        "relative_paths": True,
        "export_materials": True,
        "export_custom_properties": True,
        "root_prim_path": "/Scene",
        "selected_objects_only": True,
        "evaluation_mode": "RENDER",
        # USD consumers need explicit triangles for concave n-gons with holes.
        "triangulate_meshes": True,
        "export_textures_mode": "NEW",
        "meters_per_unit": 1.0,
    }
    bpy.ops.wm.usd_export(**options)
    timings["save_bake_export_seconds"] = time.perf_counter() - started
    if request["render"]:
        if scene.camera is None:
            raise ValueError("Preview requested; author a camera for the scene")
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(output / "preview.png")
        started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        timings["beauty_render_seconds"] = time.perf_counter() - started
        if request["structure_review"]:
            # Transient comparison only, after saving the editable beauty asset.
            # Material override keeps the actual camera and evaluated geometry.
            clay = bpy.data.materials.new("TemporaryStructureReview")
            clay.use_nodes = True
            bsdf = clay.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Base Color"].default_value = (0.45, 0.45, 0.45, 1)
            bsdf.inputs["Roughness"].default_value = 0.8
            previous = [(layer, layer.material_override) for layer in scene.view_layers]
            beauty_path = scene.render.filepath
            beauty_samples = scene.cycles.samples if scene.render.engine == "CYCLES" else None
            started = time.perf_counter()
            try:
                if beauty_samples is not None:
                    scene.cycles.samples = min(8, beauty_samples)
                for layer, _ in previous:
                    layer.material_override = clay
                scene.render.filepath = str(output / "structure.png")
                bpy.ops.render.render(write_still=True)
            finally:
                for layer, material in previous:
                    layer.material_override = material
                scene.render.filepath = beauty_path
                if beauty_samples is not None:
                    scene.cycles.samples = beauty_samples
                bpy.data.materials.remove(clay)
            timings["structure_render_seconds"] = time.perf_counter() - started
    (output / "scene.json").write_text(
        json.dumps(
            {
                "blender_version": bpy.app.version_string,
                "units": "metre",
                "up_axis": "Z",
                "native_physics": "not_run",
                "component_seconds": timings,
                "appearance_export": appearance,
                "objects": [
                    {
                        "name": obj.name,
                        "type": obj.type,
                        "parent": obj.parent.name if obj.parent else None,
                        "matrix_world": [list(row) for row in obj.matrix_world],
                        "dimensions": list(obj.dimensions),
                        "vertices": len(obj.data.vertices) if obj.type == "MESH" else None,
                        "materials": [slot.material.name if slot.material else None for slot in obj.material_slots],
                    }
                    for obj in sorted(scene.objects, key=lambda item: item.name)
                ],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
