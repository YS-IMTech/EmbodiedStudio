"""Blender pin, true open socket and lowering support for a physical connection test."""
import bpy
import math
from mathutils import Vector
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=24
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100

def finish(obj,name,color):
    obj.name=name;obj.data.name=name+'Mesh'
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    material=bpy.data.materials.new(name+'Color');material.diffuse_color=(*color,1); material.use_nodes=True; material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=material.diffuse_color;obj.data.materials.append(material)
    return obj

def box(name,center,size,color,parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=center)
    obj=bpy.context.object;obj.dimensions=size;finish(obj,name,color)
    if parent:
        world=obj.matrix_world.copy();obj.parent=parent;obj.matrix_world=world
    return obj

def frame(name,x,z,outer,inner,color):
    root=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(root);root.location=(x,0,z)
    width=(outer-inner)/2
    for sign,label in [(-1,'Minus'),(1,'Plus')]:
        box(name+'Y'+label,(x,sign*(outer-width)/2,z),(.012,width,outer),color,root)
        box(name+'Z'+label,(x,0,z+sign*(outer-width)/2),(.012,inner,width),color,root)
    return root

box('Ground',(0,0,-.01),(.5,.3,.02),(.24,.27,.3))
box('Mount',(-.18,.07,.06),(.035,.025,.12),(.3,.35,.4))
box('Tray',(.015,0,.0385),(.010,.074,.001),(.1,.35,.7))
frame('Socket',.015,.079,.08,.06,(.85,.4,.1))
frame('Bearing',-.04,.08,.12,.024,(.5,.55,.6))
for sign in (-1,1):box('BearingFoot'+str(sign).replace('-','Minus'),(-.04,sign*.05,.01),(.012,.02,.02),(.5,.55,.6))
bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=.007,depth=.10,location=(-.115,0,.08),rotation=(0,math.pi/2,0))
pin=finish(bpy.context.object,'Pin',(.15,.65,.5))
bpy.ops.object.transform_apply(location=False,rotation=True,scale=False)
bpy.ops.object.camera_add(location=(.4,-.55,.32))
cam=bpy.context.object;cam.rotation_euler=(Vector((-.02,0,.06))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=48;scene.camera=cam
bpy.ops.object.light_add(type='AREA',location=(0,-.5,1));bpy.context.object.data.energy=150;bpy.context.object.data.size=1.5
scene.world.color=(.3,.3,.3)

for name,x in [('GuideFront',.002),('GuideBack',.028)]:frame(name,x,.08,.16,.02,(.42,.48,.54))
