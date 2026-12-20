"""Example rope geometry: input-specific Blender capsule segments and a support."""
import bpy
from mathutils import Vector
from math import pi
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=24
s.render.resolution_x=900;s.render.resolution_y=640;s.render.resolution_percentage=100

def finish(o,name,color):
 o.name=name;o.data.name=name+'Mesh';bpy.ops.object.transform_apply(location=False,rotation=True,scale=True)
 mat=bpy.data.materials.new(name+'Material');mat.diffuse_color=(*color,1); mat.use_nodes=True; mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=mat.diffuse_color;o.data.materials.append(mat)
 for f in o.data.polygons:f.use_smooth=True
 return o
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.025));o=bpy.context.object;o.dimensions=(1.1,.65,.05);finish(o,'Ground',(.14,.18,.22))
bpy.ops.mesh.primitive_cylinder_add(vertices=40,radius=.045,depth=.32,location=(0,0,.12),rotation=(pi/2,0,0));finish(bpy.context.object,'Support',(.7,.66,.48))
for x in [-.15,.15]:
 bpy.ops.mesh.primitive_cube_add(size=1,location=(0,x,.06));o=bpy.context.object;o.dimensions=(.07,.03,.12);finish(o,'Foot'+('L' if x<0 else 'R'),(.45,.43,.33))
for i in range(40):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=.008,location=((i-19.5)*.02,0,.24))
 o=bpy.context.object
 for v in o.data.vertices:v.co.x+=.010 if v.co.x>1e-8 else (-.010 if v.co.x< -1e-8 else 0)
 finish(o,f'Link{i:03}',(.85,.18,.06))
bpy.ops.object.camera_add(location=(.75,-.9,.8));c=bpy.context.object;c.rotation_euler=(Vector((0,0,.1))-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=48;s.camera=c
bpy.ops.object.light_add(type='AREA',location=(0,-.3,1.5));bpy.context.object.data.energy=220;bpy.context.object.data.size=1.5;s.world.color=(.3,.3,.3)
