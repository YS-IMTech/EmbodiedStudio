"""Continuum-cord example geometry; no calibrated material claim."""
import bpy
import math
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=24
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1

def mat(name,rgb):
 m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;return m

def block(name,center,size,color):
 bpy.ops.mesh.primitive_cube_add(size=1,location=center)
 o=bpy.context.object;o.name='SM_'+name;o.data.name=name+'Mesh';o.dimensions=size
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 o.data.materials.append(mat(name+'Material',color));return o
block('Ground',(0,0,-.02),(.6,.55,.04),(.55,.55,.50))
block('Mount',(0,.23,.18),(.12,.04,.36),(.23,.26,.3))
block('LeftJaw',(-.0165,0,.329),(.010,.050,.035),(.85,.38,.09))
block('RightJaw',(.0165,0,.329),(.010,.050,.035),(.85,.38,.09))
block('Tray',(0,0,.315),(.080,.32,.010),(.17,.32,.45))
# Connected closed tube, flat capped ends, dense enough for a smooth visible outline.
verts=[];faces=[];rings=57;around=16
for i in range(rings):
 y=-.14+.28*i/(rings-1)
 for j in range(around):
  a=2*math.pi*j/around;verts.append((.006*math.cos(a),y,.006*math.sin(a)))
for i in range(rings-1):
 for j in range(around):
  a=i*around+j;b=i*around+(j+1)%around;c=(i+1)*around+(j+1)%around;d=(i+1)*around+j
  faces.extend([(a,b,c),(a,c,d)])
faces.append(tuple(reversed(range(around))));faces.append(tuple((rings-1)*around+j for j in range(around)))
mesh=bpy.data.meshes.new('CordMesh');mesh.from_pydata(verts,[],faces);mesh.update()
o=bpy.data.objects.new('SM_Cord',mesh);scene.collection.objects.link(o);o.location=(0,0,.328)
bpy.context.view_layer.objects.active=o;o.select_set(True)
# Recalculate explicitly; triangulated closed mesh required by the volume adapter.
for ob in bpy.context.selected_objects:
 if ob!=o:ob.select_set(False)
bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.mesh.normals_make_consistent(inside=False);bpy.ops.object.mode_set(mode='OBJECT')
m=o.modifiers.new('PhysicalTriangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=m.name)
o.data.materials.append(mat('TealCord',(.02,.55,.46)))
for p in o.data.polygons:p.use_smooth=True
bpy.ops.object.camera_add(location=(.48,-.57,.44));cam=bpy.context.object
cam.rotation_euler=(Vector((0,0,.23))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=48;scene.camera=cam
bpy.ops.object.light_add(type='AREA',location=(0,-.5,1.3));bpy.context.object.data.energy=200;bpy.context.object.data.size=1.5
scene.world.color=(.3,.3,.3)
