"""Small editable fixture for geometric and native opening checks, not a task."""

import bmesh
import bpy
from mathutils import Vector
from rigid_openings import box
from rigid_openings import check_clear_ray
from rigid_openings import open_box
from rigid_openings import round_opening

scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1.0


def collection(name):
    result = bpy.data.collections.new(name)
    scene.collection.children.link(result)
    return result


geometry = collection("COL_Geo")
cutters = collection("COL_BooleanTools")
preview = collection("COL_Preview")


def material(name, color):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*color, 1)
    result.use_nodes = True
    result.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1)
    return result


wood = material("Warm surface", (0.45, 0.23, 0.08))
blue = material("Blue receiver", (0.02, 0.18, 0.6))
red = material("Red sphere", (0.7, 0.03, 0.02))
plate = box("SM_Plate", (0, 0, 0.2), (0.24, 0.18, 0.016), geometry, material=wood)
round_opening(plate, "Passage", (0, 0, 0.2), 0.02, 0.06, cutters)
for x in (-0.10, 0.10):
    box("SM_Support" + str(x), (x, 0, 0.096), (0.02, 0.12, 0.192), geometry, material=wood)
receiver = open_box("Receiver", (0, 0, 0.09), (0.07, 0.07, 0.044), 0.006, geometry, material=blue)
box("SM_ReceiverSupport", (0, 0, 0.031), (0.07, 0.07, 0.062), geometry, material=wood)
box("SM_Ground", (0, 0, -0.01), (0.5, 0.5, 0.02), geometry, material=wood)
ball = bpy.data.objects.new("Ball", None)
geometry.objects.link(ball)
ball.location = (0, 0, 0.28)
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=0.01, location=(0, 0, 0.28))
sphere = bpy.context.object
sphere.name = "SM_Ball"
sphere.data.name = "SM_Ball_Mesh"
sphere.parent = ball
sphere.location = (0, 0, 0)
sphere.data.materials.append(red)
for previous in list(sphere.users_collection):
    previous.objects.unlink(sphere)
geometry.objects.link(sphere)

# The visible opening must exist in evaluated mesh, with manifold solid walls.
check_clear_ray(plate, (0, 0, 0.3), (0, 0, -1), 0.2)
try:
    check_clear_ray(plate, (0.08, 0, 0.3), (0, 0, -1), 0.2)
except ValueError:
    pass
else:
    raise AssertionError("Solid portion unexpectedly passed the clear-ray check")
for obj in [plate, *receiver]:
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert all(edge.is_manifold for edge in bm.edges), obj.name
    bm.free()
    obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()

bpy.ops.object.camera_add(location=(0.5, -0.6, 0.52))
camera = bpy.context.object
camera.name = "PreviewCamera"
camera.rotation_euler = (Vector((0, 0, 0.12)) - camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 0.65
scene.camera = camera
bpy.ops.object.light_add(type="AREA", location=(0.1, -0.2, 0.6))
bpy.context.object.data.energy = 30
bpy.context.object.data.size = 0.5
scene.world.color = (0.25, 0.25, 0.25)
scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.render.resolution_x = 640
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
