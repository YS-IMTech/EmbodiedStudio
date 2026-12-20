"""Blender geometry for a finite-force joint/sheet contact example."""
import bpy
from mathutils import Vector

scene=bpy.context.scene
scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
col=bpy.data.collections.new('COL_Geo');scene.collection.children.link(col)
nx,ny=20,32
verts=[]
for j in range(ny+1):
    z=.10+.25*j/ny
    half=.10-max(0,.125-z)
    for i in range(nx+1):
        verts.append((0,-half+2*half*i/nx,z))
faces=[]
for j in range(ny):
    for i in range(nx):
        k=j*(nx+1)+i
        faces += [(k,k+1,k+nx+2),(k,k+nx+2,k+nx+1)]
mesh=bpy.data.meshes.new('SM_Sheet_Mesh');mesh.from_pydata(verts,[],faces);mesh.update()
assert not mesh.validate()
obj=bpy.data.objects.new('SM_Sheet',mesh);col.objects.link(obj)
mat=bpy.data.materials.new('MAT_MagentaFabric');mat.diffuse_color=(.65,.012,.28,1); mat.use_nodes=True; mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=mat.diffuse_color;obj.data.materials.append(mat)
for name,center,size in [
    ('SM_JawLeft',(-.006,0,.32),(.01,.24,.06)),
    ('SM_JawRight',(.006,0,.32),(.01,.24,.06)),
    ('SM_Mount',(0,.14,.335),(.075,.04,.03)),
    ('SM_Base',(0,0,-.025),(.6,.6,.05))]:
    bpy.ops.mesh.primitive_cube_add(size=1,location=center);o=bpy.context.object
    o.name=name;o.data.name=name+'_Mesh';o.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    for c in list(o.users_collection):c.objects.unlink(o)
    col.objects.link(o)
    m=bpy.data.materials.new('MAT_'+name);m.diffuse_color=(.85,.38,.035,1) if 'Jaw' in name else (.035,.042,.05,1); m.use_nodes=True; m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=m.diffuse_color;o.data.materials.append(m)
bpy.ops.object.camera_add(location=(.8,-.55,.48));scene.camera=bpy.context.object
scene.camera.name='CAM_Overview';scene.camera.rotation_euler=(Vector((0,0,.2))-scene.camera.location).to_track_quat('-Z','Y').to_euler()
scene.camera.data.type='ORTHO';scene.camera.data.ortho_scale=.65
bpy.ops.object.light_add(type='AREA',location=(.2,-.4,1));bpy.context.object.name='LGT_Key';bpy.context.object.data.energy=90;bpy.context.object.data.size=1
scene.world.color=(.2,.2,.2);scene.render.engine='CYCLES';scene.cycles.samples=16
scene.render.resolution_x=800;scene.render.resolution_y=640;scene.render.resolution_percentage=100

# Evaluated-geometry checks, including actual clearances and mesh topology.
bpy.context.view_layer.update()
deps=bpy.context.evaluated_depsgraph_get()
def world_points(name):
    o=bpy.data.objects[name].evaluated_get(deps)
    return [o.matrix_world @ v.co for v in o.data.vertices]
p=world_points('SM_Sheet')
assert abs(max(v.y for v in p)-min(v.y for v in p)-.20)<1e-6
assert abs(max(v.z for v in p)-min(v.z for v in p)-.25)<1e-6
assert abs(min(v.z for v in p)-.10)<1e-6
bottom=[v for v in p if v.z<.10001]
assert abs(max(v.y for v in bottom)-.075)<1e-6
assert all(len(poly.vertices)==3 and poly.area>1e-10 for poly in mesh.polygons)
edges={}
for poly in mesh.polygons:
    for a,b in poly.edge_keys: edges[tuple(sorted((a,b)))]=edges.get(tuple(sorted((a,b))),0)+1
assert all(n in (1,2) for n in edges.values())
left=world_points('SM_JawLeft');right=world_points('SM_JawRight')
assert abs(min(v.x for v in right)-max(v.x for v in left)-.002)<1e-6
assert max(v.y for v in left)>.10 and min(v.y for v in left)<-.10
assert abs(max(v.z for v in world_points('SM_Base')))<1e-6
assert min(v.y for v in world_points('SM_Mount'))>.119
