"""Blender-authored source cup, physical pivot mount, receiver and fill volume."""
import bpy
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=24
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100

def box(name,center,size,color,parent=None):
 bpy.ops.mesh.primitive_cube_add(size=1,location=center)
 obj=bpy.context.object;obj.name=name;obj.data.name=name+'_Mesh';obj.dimensions=size
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 mat=bpy.data.materials.new(name+'_Material');mat.diffuse_color=(*color,1); mat.use_nodes=True; mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=mat.diffuse_color;obj.data.materials.append(mat)
 if parent:
  world=obj.matrix_world.copy();obj.parent=parent;obj.matrix_world=world
 return obj
box('SM_Ground',(0,0,-.03),(1,.8,.06),(.17,.20,.24))
box('SM_Mount',(-.18,.205,.21),(.05,.05,.42),(.32,.34,.38))
root=bpy.data.objects.new('SM_Cup',None);bpy.context.collection.objects.link(root);root.location=(-.18,0,.39)
box('SM_CupFloor',(-.18,0,.285),(.20,.20,.02),(.9,.45,.08),root)
for name,x in [('Left',-.275),('Right',-.085)]:
 box('SM_Cup'+name,(x,0,.39),(.01,.20,.19),(.9,.45,.08),root)
for name,y in [('Front',-.095),('Back',.095)]:
 box('SM_Cup'+name,(-.18,y,.39),(.18,.01,.19),(.9,.45,.08),root)
box('SM_ReceiverFloor',(.15,0,.025),(.55,.42,.05),(.12,.42,.47))
for name,x in [('Left',-.12),('Right',.42)]:
 box('SM_Receiver'+name,(x,0,.10),(.01,.42,.10),(.12,.42,.47))
for name,y in [('Front',-.205),('Back',.205)]:
 box('SM_Receiver'+name,(.15,y,.10),(.53,.01,.10),(.12,.42,.47))
box('SM_Fill',(-.18,0,.365),(.12,.12,.12),(.03,.3,.8))
bpy.ops.object.camera_add(location=(.85,-1.05,.85));camera=bpy.context.object
camera.rotation_euler=(Vector((0,0,.2))-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.lens=45;scene.camera=camera
bpy.ops.object.light_add(type='AREA',location=(0,-.4,1.4));bpy.context.object.data.energy=240;bpy.context.object.data.size=1.8
scene.world.color=(.3,.3,.3)
