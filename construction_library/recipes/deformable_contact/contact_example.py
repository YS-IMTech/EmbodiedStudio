"""Blender geometry for a finite-force joint/sheet contact example."""
import bpy
from mathutils import Vector

scene=bpy.context.scene
scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
col=bpy.data.collections.new('COL_Geo');scene.collection.children.link(col)
nx,ny=16,40
verts=[(0,-.08+.16*i/nx,.08+.32*j/ny) for j in range(ny+1) for i in range(nx+1)]
faces=[]
for j in range(ny):
    for i in range(nx):
        k=j*(nx+1)+i
        faces += [(k,k+1,k+nx+2),(k,k+nx+2,k+nx+1)]
mesh=bpy.data.meshes.new('SM_Sheet_Mesh');mesh.from_pydata(verts,[],faces);mesh.update()
assert not mesh.validate()
obj=bpy.data.objects.new('SM_Sheet',mesh);col.objects.link(obj)
mat=bpy.data.materials.new('MAT_TealFabric');mat.diffuse_color=(.05,.5,.55,1); mat.use_nodes=True; mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=mat.diffuse_color;obj.data.materials.append(mat)
for name,center,size in [
    ('SM_JawLeft',(-.006,0,.32),(.01,.18,.06)),
    ('SM_JawRight',(.006,0,.32),(.01,.18,.06)),
    ('SM_Mount',(0,.15,.35),(.06,.04,.04)),
    ('SM_Base',(0,0,-.025),(.6,.6,.05))]:
    bpy.ops.mesh.primitive_cube_add(size=1,location=center);o=bpy.context.object
    o.name=name;o.data.name=name+'_Mesh';o.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    for c in list(o.users_collection):c.objects.unlink(o)
    col.objects.link(o)
    m=bpy.data.materials.new('MAT_'+name);m.diffuse_color=(.7,.4,.16,1) if 'Jaw' in name else (.5,.5,.5,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;o.data.materials.append(m)
bpy.ops.object.camera_add(location=(.65,-.7,.5));scene.camera=bpy.context.object
scene.camera.name='CAM_Overview';scene.camera.rotation_euler=(Vector((0,0,.2))-scene.camera.location).to_track_quat('-Z','Y').to_euler()
scene.camera.data.type='ORTHO';scene.camera.data.ortho_scale=.65
bpy.ops.object.light_add(type='AREA',location=(.2,-.4,1));bpy.context.object.name='LGT_Key';bpy.context.object.data.energy=90;bpy.context.object.data.size=1
scene.world.color=(.2,.2,.2);scene.render.engine='CYCLES';scene.cycles.samples=16
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100
