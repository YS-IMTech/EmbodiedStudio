"""Optional Blender mesh organization; the caller supplies the actual appearance.

No fixed silhouette, material, resolution or physics is selected here. A simple
triangle sheet differs from a volumetric sponge or rope. Recheck changed geometry
and every contact combination in the native runtime.
"""

import bpy


def triangle_sheet(name, vertices_m, triangles, collection, *, visual_material=None):
    """Create an editable, explicitly named single surface from input-specific data."""
    if not name.startswith("SM_") or any(len(face) != 3 for face in triangles):
        raise ValueError("Use an SM_ name and already triangulated faces")
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(vertices_m, [], triangles)
    mesh.update()
    if mesh.validate():
        raise ValueError("Invalid source mesh; repair it explicitly instead of accepting silent Blender changes")
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if visual_material is not None:
        mesh.materials.append(visual_material)
    obj["physical_model"] = "surface_deformable_beta candidate; not a calibrated fabric"
    return obj
