"""Example scene: ground, table, robot mount and a triangulated soft payload block; geometry only."""
import bpy
from mathutils import Vector
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 24
scene.render.resolution_x = 800
scene.render.resolution_y = 640
scene.render.resolution_percentage = 100

def block(name, center, size, color):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = "SM_" + name
    obj.data.name = name + 'Mesh'
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    material = bpy.data.materials.new(name + '_material')
    material.diffuse_color = (*color, 1); material.use_nodes=True; material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=material.diffuse_color
    obj.data.materials.append(material)
    return obj

block('Ground',(0,-.15,-.02),(1.,1.,.04),(.23,.25,.27))
block('Table',(0,0,.05),(.4,.35,.1),(.42,.35,.28))
block('RobotMount',(0,-.38,.05),(.15,.15,.1),(.32,.34,.38))
block('Payload',(0,0,.126),(.05,.05,.05),(.85,.36,.12))
obj=bpy.data.objects['SM_Payload']
bpy.context.view_layer.objects.active=obj
mod=obj.modifiers.new('Triangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.ops.object.camera_add(location=(.8,-.9,.8))
cam=bpy.context.object
cam.rotation_euler=(Vector((0,-.05,.27))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=45
scene.camera=cam
bpy.ops.object.light_add(type='AREA', location=(0,-.5,1.4))
bpy.context.object.data.energy=200
bpy.context.object.data.shape='DISK'
bpy.context.object.data.size=2
scene.world.color=(.3,.3,.3)
