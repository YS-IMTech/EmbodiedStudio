"""Blender hexagonal volume pad, press plate and world-mounted support for a compression contact test."""

import bpy
import bmesh
import math
from mathutils import Vector
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
s=bpy.context.scene;s.unit_settings.system='METRIC';s.render.engine='CYCLES';s.cycles.samples=24;s.render.resolution_x=960;s.render.resolution_y=800;s.render.resolution_percentage=100
final=bpy.data.collections.new('FinalGeometry');s.collection.children.link(final)
def mat(n,c):
 m=bpy.data.materials.new(n);m.diffuse_color=(*c,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;return m
purple=mat('Purple',(.37,.09,.63));ivory=mat('Ivory',(.87,.83,.71));turquoise=mat('Turquoise',(.025,.62,.57));steel=mat('Support',(.16,.23,.28))
def finish(o,n,m):
 o.name=n;o.data.name=n+'Mesh';o.data.materials.append(m)
 for c in list(o.users_collection):c.objects.unlink(o)
 final.objects.link(o)
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 return o
def box(n,loc,size,m):
 bpy.ops.mesh.primitive_cube_add(size=1,location=loc);o=bpy.context.object;o.dimensions=size;return finish(o,n,m)
box('Ground',(0,0,-.025),(.9,.8,.05),ivory)
bpy.ops.mesh.primitive_cylinder_add(vertices=6,radius=.12,depth=.15,location=(0,0,.077),rotation=(0,0,0));pad=finish(bpy.context.object,'Pad',purple)
b=bpy.context.object.modifiers.new('SoftCorners','BEVEL');b.width=.008;b.segments=4;bpy.ops.object.modifier_apply(modifier=b.name)
t=pad.modifiers.new('Triangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=t.name)
box('Plate',(0,0,.1825),(.18,.16,.025),turquoise)
box('Mount',(0,.20,.21),(.07,.055,.414),steel)
box('Arm',(0,.10,.39),(.07,.20,.04),steel)
box('Guide',(0,0,.31),(.045,.045,.12),steel)
# The moving shaft is a child visual mesh of the plate; its motion follows that rigid assembly.
shaft=box('Shaft',(0,0,.235),(.022,.022,.08),turquoise)
shaft.parent=bpy.data.objects['Plate'];shaft.matrix_parent_inverse=bpy.data.objects['Plate'].matrix_world.inverted()
# Executable evaluated geometry checks.
bm=bmesh.new();bm.from_mesh(pad.data);assert all(e.is_manifold for e in bm.edges);assert bm.calc_volume()>0;bm.free()
vs=[pad.matrix_world@v.co for v in pad.data.vertices];assert abs(max(v.z for v in vs)-.152)<1e-6;assert abs(min(v.z for v in vs)-.002)<1e-6
assert sum(1 for p in pad.data.polygons if p.normal.z>.999)>0
assert bpy.data.objects['Plate'].location.z-.0125>.152+.01
assert bpy.data.objects['Mount'].location.y-.0275>.12
bpy.ops.object.camera_add(location=(.60,-.76,.49));cam=bpy.context.object;cam.rotation_euler=(Vector((0,.03,.18))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=.68;s.camera=cam
bpy.ops.object.light_add(type='AREA',location=(.1,-.3,.9));bpy.context.object.data.energy=100;bpy.context.object.data.size=.8;s.world.color=(.3,.3,.3)
