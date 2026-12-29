"""Run inside unmodified Blender 4.5.3 portable, CPU Cycles. Real authored glTF TBN, not a planar synthetic texture."""
import bpy, numpy as np, math, json, sys,time
from pathlib import Path
from mathutils import Vector
ROOT=Path('D:\\oegproc');W=Path('D:\\oegproc\\artifacts\\tmp_probes\\k2_physical_semantic_regions_20261229\\window_rod\\mesh_render');R=Path('D:\\oegproc\\artifacts\\gate_reports\\k2_physical_semantic_regions_20261229\\window_rod\\mat15_mesh_render');mid=71;R.mkdir(exist_ok=True);a=np.load(W/f'source_mesh{mid}.npz');pos=a['position'].astype(np.float64);center=(pos.min(0)+pos.max(0))/2;scale=float(np.max(pos.max(0)-pos.min(0)));pos=(pos-center)/scale
bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;mesh=bpy.data.meshes.new(f'actual_Bistro_mesh{mid}');mesh.from_pydata(pos.tolist(),[],a['triangles'].tolist());mesh.update();mesh.normals_split_custom_set_from_vertices(a['normal'].tolist());mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),dtype=bool));ob=bpy.data.objects.new(f'actual_Bistro_curtain_mesh{mid}',mesh);scene.collection.objects.link(ob)
uv=mesh.uv_layers.new(name='actual_source_UV');li=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',li);q=a['uv'][li].copy();q[:,1]=1-q[:,1];uv.data.foreach_set('uv',q.ravel())
for name,val in [('source_normal',a['normal']),('source_tangent',a['tangent'][:,:3])]:
 x=mesh.attributes.new(name,type='FLOAT_VECTOR',domain='POINT');x.data.foreach_set('vector',np.ascontiguousarray(val,dtype=np.float32).ravel())
x=mesh.attributes.new('source_handedness',type='FLOAT',domain='POINT');x.data.foreach_set('value',np.ascontiguousarray(a['tangent'][:,3],dtype=np.float32))

# Transform the literal source tangent basis, not a Blender-estimated tangent sign.
def material(which):
 m=bpy.data.materials.new(which);m.use_nodes=True;nt=m.node_tree;nd=nt.nodes;lk=nt.links
 p=nd.get('Principled BSDF');p.inputs['IOR'].default_value=1.5;uvn=nd.new('ShaderNodeUVMap');uvn.uv_map='actual_source_UV'
 def tex(s,noncolor=False):
  o=nd.new('ShaderNodeTexImage');o.image=bpy.data.images.load(str(W/f'{which}_{s}.png'),check_existing=False);o.image.colorspace_settings.name='Non-Color' if noncolor else 'sRGB';o.extension='REPEAT';o.interpolation='Linear';lk.new(uvn.outputs['UV'],o.inputs['Vector']);return o.outputs['Color']
 def sep(sock):
  q=nd.new('ShaderNodeSeparateColor');q.mode='RGB';lk.new(sock,q.inputs['Color']);return list(q.outputs)[:3]
 def attrs(s,k):
  n=nd.new('ShaderNodeAttribute');n.attribute_name=s;return n.outputs[k]
 def mathop(op,a,b=None):
  q=nd.new('ShaderNodeMath');q.operation=op
  for i,v in enumerate((a,b)):
   if v is None:continue
   if isinstance(v,(float,int)):q.inputs[i].default_value=v
   else:lk.new(v,q.inputs[i])
  return q.outputs[0]
 def vec(op,a,b=None):
  q=nd.new('ShaderNodeVectorMath');q.operation=op;lk.new(a,q.inputs[0]);
  if b is not None:lk.new(b,q.inputs['Scale'] if op=='SCALE' else q.inputs[1])
  return q.outputs['Value'] if op=='DOT_PRODUCT' else q.outputs['Vector']
 rgb=tex('color');rr=sep(tex('arm',True));lr=sep(tex('normal',True));nx,ny,nz=[mathop('SUBTRACT',mathop('MULTIPLY',s,2.),1.) for s in lr]
 # Orthogonalize interpolated source T to authored normal exactly as glTF tangent basis.
 nn=vec('NORMALIZE',attrs('source_normal','Vector'));tt0=attrs('source_tangent','Vector');tt=vec('NORMALIZE',vec('SUBTRACT',tt0,vec('SCALE',nn,vec('DOT_PRODUCT',tt0,nn))));sign=mathop('SUBTRACT',mathop('MULTIPLY',mathop('GREATER_THAN',attrs('source_handedness','Fac'),0.),2.),1.);bb=vec('SCALE',vec('CROSS_PRODUCT',nn,tt),sign)
 norm=vec('NORMALIZE',vec('ADD',vec('ADD',vec('SCALE',tt,nx),vec('SCALE',bb,ny)),vec('SCALE',nn,nz)))
 # AO is 1 in ordinary canonical source if available; if not, retain explicit documented albedo modulation diagnostic.
 mul=nd.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;lk.new(rgb,mul.inputs[1]);lk.new(rr[0],mul.inputs[2]);lk.new(mul.outputs[0],p.inputs['Base Color']);lk.new(rr[1],p.inputs['Roughness']);lk.new(rr[2],p.inputs['Metallic']);lk.new(norm,p.inputs['Normal']);a=sep(tex('alpha',True))[0];lk.new(mathop('GREATER_THAN',a,0.5),p.inputs['Alpha']);return m
mats={n:material(n) for n in ('source','reconstruction')};ob.data.materials.append(mats['source'])
scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=24;scene.cycles.use_denoising=True;scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;scene.render.threads_mode='FIXED';scene.render.threads=4;scene.cycles.seed=177;scene.render.resolution_x=768;scene.render.resolution_y=768;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8';scene.render.film_transparent=False;scene.view_settings.view_transform='Standard';scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.world=bpy.data.worlds.new('neutral');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.15,.15,.15,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.35

def look(o,at=(0,0,0)):o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()
def area(name,pos,energy,size,size_y):
 d=bpy.data.lights.new(name,'AREA');d.energy=energy;d.shape='RECTANGLE';d.size=size;d.size_y=size_y;ob=bpy.data.objects.new(name,d);scene.collection.objects.link(ob);ob.location=pos;look(ob);return ob
camd=bpy.data.cameras.new('fixed source geometry camera');camd.type='ORTHO';cam=bpy.data.objects.new('camera',camd);scene.collection.objects.link(cam);scene.camera=cam
key=area('key',(-1.5,-2.0,2.3),180,1.3,.9);fill=area('fill',(1.9,-.7,.5),60,1.3,1.2);rim=area('rim',(0.1,1.1,2.1),70,1.4,.6)
views={'ordinary':dict(cam=(2.5,-2.4,1.2),scale=1.27,key=(-1.5,-2,2.3),key_power=180,key_size=1.3,key_y=.9,fill_power=60,rim_power=70),'challenge':dict(cam=(3.1,-.25,.6),scale=1.22,key=(.2,-.4,2.2),key_power=125,key_size=.25,key_y=1.7,fill_power=12,rim_power=25)}
target=(0,.16,.07)
views["detail"]=dict(views["challenge"],cam=(3.1+target[0],-.25+target[1],.6+target[2]),scale=.55,target=target)
views={'ordinary': {'cam': [0.38329944317248466, -2.9695619963278537, 0.1865022434958844], 'scale': 1.27, 'target': [0, 0, 0], 'key': [0.7194162026437372, -2.674634996939878, 0.8554185362465703], 'key_power': 180, 'key_size': 1.3, 'key_y': 0.9, 'fill_power': 60, 'rim_power': 70}, 'detail': {'cam': [0.2455210335040503, -2.965251759728682, -0.23547018629270133], 'scale': 0.12363134118575497, 'target': [-0.13777840966843435, 0.004310236599171831, -0.42197242978858573], 'key': [0.5816377929753029, -2.6703247603407063, 0.43344610645798454], 'key_power': 160, 'key_size': 0.5, 'key_y': 1.4, 'fill_power': 30, 'rim_power': 40}, 'challenge': {'cam': [0.2455210335040503, -2.965251759728682, -0.23547018629270133], 'scale': 0.12363134118575497, 'target': [-0.13777840966843435, 0.004310236599171831, -0.42197242978858573], 'key': [-2.296198989920941, -1.2403820188001868, -0.3622917118699027], 'key_power': 150, 'key_size': 0.25, 'key_y': 0.8, 'fill_power': 12, 'rim_power': 25}};detail_only=False
renders=[]
for name,v in views.items():
 cam.location=v['cam'];camd.ortho_scale=v['scale'];look(cam,v.get("target",(0,0,0)));key.location=v['key'];look(key,v.get('target',(0,0,0)));key.data.energy=v['key_power'];key.data.size=v['key_size'];key.data.size_y=v['key_y'];fill.data.energy=v['fill_power'];rim.data.energy=v['rim_power']
 for arm in ('source','reconstruction'):
  ob.data.materials[0]=mats[arm];out=R/f'{name}_{arm}.png';scene.render.filepath=str(out);t=time.perf_counter();bpy.ops.render.render(write_still=True);renders.append(dict(view=name,arm=arm,path=str(out),seconds=time.perf_counter()-t));print('RENDER_DONE',renders[-1],flush=True)
(R/('render_config_detail.json' if detail_only else 'render_config.json')).write_text(json.dumps(dict(blender=bpy.app.version_string,device=scene.cycles.device,engine=scene.render.engine,samples=scene.cycles.samples,denoise=True,seed=177,resolution=[768,768],threads=4,view_transform='Standard',camera_views=views,lights={'fill_position':list(fill.location),'rim_position':list(rim.location),'world_strength':.35},geometry={'center':center.tolist(),'uniform_scale':scale,'vertices':len(mesh.vertices),'triangles':len(mesh.polygons),'source_tangent':True,'source_local_to_display':'translation and uniform scale only, original world rigid uniform matrix retained in source NPZ'},material_scope='Same canonical sRGB base color, tangent slope using authored interpolated TBN with orthogonalized T, glTF dielectric IOR1.5, AO modulates base color (diagnostic; source canonical AO reported), rough and metal linear, MASK Aux alpha cutoff 0.5, 16-bit PNG source/actual paid source rod program physical textures, no edits to production.',renders=renders),indent=2),'utf-8');print('ALL_DONE',flush=True)
