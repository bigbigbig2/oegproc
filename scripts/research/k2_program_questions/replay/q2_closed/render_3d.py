"""Actual Blender Cycles CPU optical specimen. Same full native PBR source/candidate, fixed 3D UV sphere and light conditions."""
import bpy,sys,json,time
from mathutils import Vector
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--')+1]);bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=24;sc.cycles.use_denoising=True;sc.cycles.seed=177;sc.render.threads_mode='FIXED';sc.render.threads=2
sc.render.resolution_x=sc.render.resolution_y=640;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB';sc.view_settings.view_transform='Standard';sc.view_settings.exposure=0;sc.view_settings.gamma=1;sc.render.film_transparent=False
sc.world=bpy.data.worlds.new('neutral');sc.world.use_nodes=True;sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.16,.16,.16,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.35
bpy.ops.mesh.primitive_uv_sphere_add(segments=96,ring_count=64,radius=1);ob=bpy.context.object
for p in ob.data.polygons:p.use_smooth=True
def material(arm):
 m=bpy.data.materials.new(arm);m.use_nodes=True;ns=m.node_tree.nodes;lk=m.node_tree.links;p=ns.get('Principled BSDF');p.inputs['IOR'].default_value=1.5
 def image(k,cs):
  n=ns.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(root/f'{arm}_{k}.png'));n.image.colorspace_settings.name=cs;n.interpolation='Linear';return n
 c=image('color','sRGB');n=image('normal','Non-Color');a=image('arm','Non-Color');sep=ns.new('ShaderNodeSeparateColor');lk.new(a.outputs['Color'],sep.inputs[0]);mix=ns.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1;lk.new(c.outputs['Color'],mix.inputs[1]);lk.new(sep.outputs['Red'],mix.inputs[2]);lk.new(mix.outputs['Color'],p.inputs['Base Color']);lk.new(sep.outputs['Green'],p.inputs['Roughness']);lk.new(sep.outputs['Blue'],p.inputs['Metallic']);nm=ns.new('ShaderNodeNormalMap');nm.space='TANGENT';lk.new(n.outputs['Color'],nm.inputs['Color']);lk.new(nm.outputs['Normal'],p.inputs['Normal']);return m
mats={x:material(x) for x in ('source','candidate')};ob.data.materials.append(mats['source'])
def look(o,at=(0,0,0)):o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()
def area(name,pos,energy,size,ys):
 d=bpy.data.lights.new(name,'AREA');d.energy=energy;d.shape='RECTANGLE';d.size=size;d.size_y=ys;o=bpy.data.objects.new(name,d);sc.collection.objects.link(o);o.location=pos;look(o);return o
camd=bpy.data.cameras.new('fixed camera');camd.type='ORTHO';cam=bpy.data.objects.new('fixed camera',camd);sc.collection.objects.link(cam);sc.camera=cam
key=area('key',(-2,-3,3),180,1.4,1.1);fill=area('fill',(2,-3,1),30,2,1);rim=area('rim',(1,2,2),45,1,.6)
views={'ordinary':dict(cam=(3,-4,2),target=(0,0,0),scale=2.55,key=(-2,-3,3),power=200,size=1.5,ys=1.15),'near':dict(cam=(3,-4,2),target=(.45,-.6,.25),scale=1.15,key=(-2,-3,3),power=180,size=.8,ys=.7),'near_alt_light':dict(cam=(3,-4,2),target=(.45,-.6,.25),scale=1.15,key=(3,0,1),power=150,size=.25,ys=1.5)}
rows=[]
for name,v in views.items():
 cam.location=v['cam'];camd.ortho_scale=v['scale'];look(cam,v['target']);key.location=v['key'];look(key);key.data.energy=v['power'];key.data.size=v['size'];key.data.size_y=v['ys']
 for arm in ('source','candidate'):
  ob.data.materials[0]=mats[arm];p=root/f'{name}_{arm}.png';sc.render.filepath=str(p);t=time.perf_counter();bpy.ops.render.render(write_still=True);rows.append(dict(view=name,arm=arm,seconds=time.perf_counter()-t,path=str(p)))
(root/'actual_render_config.json').write_text(json.dumps(dict(blender=bpy.app.version_string,engine='Cycles CPU',threads=2,samples=24,views=views,geometry='Identical actual UV sphere 96 segments 64 rings, fixed controlled optical specimen. Anonymous author graph benchmark has no source scene geometry.',resolution=[640,640],source_and_candidate_texture_native=[2048,2048],normal='actual tangent normal map',physical_fields='sRGB albedo, linear rough/metal, AO color modulation diagnostic, alpha constant1',renders=rows),indent=2),'utf8')
