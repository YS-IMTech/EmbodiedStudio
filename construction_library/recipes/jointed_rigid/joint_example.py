"""Example scene: independent hinge and slider, geometry only."""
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

block('Ground', (0,0,-0.03), (1.2,0.8,0.06), (.20,.24,.28))
block('HingeBase', (-.25,0,.08), (.10,.10,.16), (.5,.27,.1))
block('HingeLeaf', (-.12,0,.18), (.26,.09,.025), (.1,.4,.7))
block('SliderBase', (.20,-.10,.08), (.15,.30,.16), (.5,.27,.1))
block('SliderCarriage', (.20,-.10,.185), (.09,.09,.035), (.65,.2,.3))
bpy.ops.object.camera_add(location=(.9,-1.1,.9))
cam=bpy.context.object
cam.rotation_euler=(Vector((0,0,.12))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens=45
scene.camera=cam
bpy.ops.object.light_add(type='AREA', location=(0,-.5,1.4))
bpy.context.object.data.energy=200
bpy.context.object.data.shape='DISK'
bpy.context.object.data.size=2
scene.world.color=(.3,.3,.3)
