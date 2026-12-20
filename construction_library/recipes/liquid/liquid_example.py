"""Blender source volume and open catch vessel; example geometry only."""
import bpy
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=24
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100

def box(name,location,size,color):
 bpy.ops.mesh.primitive_cube_add(size=1,location=location)
 obj=bpy.context.object;obj.name=name;obj.data.name=name+'Mesh';obj.dimensions=size
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 m=bpy.data.materials.new(name+'Material');m.diffuse_color=(*color,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;obj.data.materials.append(m)
 return obj
box('Ground',(0,0,-.03),(.7,.7,.06),(.19,.23,.28))
box('BasinFloor',(0,0,.015),(.34,.34,.03),(.8,.65,.35))
box('BasinLeft',(-.16,0,.105),(.02,.34,.15),(.8,.65,.35))
box('BasinRight',(.16,0,.105),(.02,.34,.15),(.8,.65,.35))
box('BasinBack',(0,.16,.105),(.3,.02,.15),(.8,.65,.35))
box('BasinFront',(0,-.16,.105),(.3,.02,.15),(.8,.65,.35))
box('FluidSeed',(0,0,.32),(.12,.12,.12),(.02,.35,.65))
bpy.ops.object.camera_add(location=(.65,-.75,.65))
c=bpy.context.object;c.rotation_euler=(Vector((0,0,.12))-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=45;scene.camera=c
bpy.ops.object.light_add(type='AREA',location=(0,-.3,1.2));bpy.context.object.data.energy=180;bpy.context.object.data.size=1.5
scene.world.color=(.3,.3,.3)
