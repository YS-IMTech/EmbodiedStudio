"""Input-specific Blender volume/contact example geometry, not calibrated foam."""
import bpy
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=24
scene.render.resolution_x=800
scene.render.resolution_y=640
scene.render.resolution_percentage=100

def material(name,rgb):
 m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;return m
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.025))
floor=bpy.context.object;floor.name='Ground';floor.data.name='GroundMesh'
floor.dimensions=(.8,.8,.05)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
floor.data.materials.append(material('Slate',(.16,.20,.24)))
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,.08))
block=bpy.context.object;block.name='SoftBlock';block.data.name='SoftBlockMesh'
block.dimensions=(.18,.16,.15)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
bevel=block.modifiers.new('RoundedCorners','BEVEL');bevel.width=.008;bevel.segments=3
bpy.ops.object.modifier_apply(modifier=bevel.name)
triangulate=block.modifiers.new('PhysicalTriangles','TRIANGULATE')
bpy.ops.object.modifier_apply(modifier=triangulate.name)
block.data.materials.append(material('GreenFoam',(.18,.55,.30)))
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,.179))
bpy.context.object.dimensions=(.16,.14,.04)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
load=bpy.context.object;load.name='Load';load.data.name='LoadMesh'
load.data.materials.append(material('LoadGrey',(.5,.5,.5)))
bpy.ops.object.camera_add(location=(.6,-.7,.45))
cam=bpy.context.object;cam.rotation_euler=(Vector((0,0,.1))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=48
scene.camera=cam
bpy.ops.object.light_add(type='AREA',location=(0,-.4,1))
bpy.context.object.data.energy=150;bpy.context.object.data.size=1.5
scene.world.color=(.3,.3,.3)
