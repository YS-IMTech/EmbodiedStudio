"""Example scene: ground, mount, carrier, two jaws and a free payload cube; geometry only."""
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
    obj.name = name
    obj.data.name = 'Mesh'
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    material = bpy.data.materials.new(name + '_material')
    material.diffuse_color = (*color, 1); material.use_nodes=True; material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=material.diffuse_color
    obj.data.materials.append(material)
    return obj

block('Ground',(0,0,-.02),(.5,.4,.04),(.25,.27,.3))
block('Mount',(0,.12,.08),(.08,.03,.16),(.3,.35,.4))
block('Carrier',(0,.075,.035),(.15,.025,.035),(.2,.45,.6))
block('LeftJaw',(-.05,0,.032),(.014,.1,.06),(.8,.5,.1))
block('RightJaw',(.05,0,.032),(.014,.1,.06),(.8,.5,.1))
block('Payload',(0,0,.026),(.05,.05,.05),(.45,.1,.6))
bpy.ops.object.camera_add(location=(.55,-.65,.55))
cam=bpy.context.object
cam.rotation_euler=(Vector((0,0,.12))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=45
scene.camera=cam
bpy.ops.object.light_add(type='AREA', location=(0,-.5,1.4))
bpy.context.object.data.energy=200
bpy.context.object.data.shape='DISK'
bpy.context.object.data.size=2
scene.world.color=(.3,.3,.3)
