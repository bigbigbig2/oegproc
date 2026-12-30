"""Corrected canonical nine-field SG2MR static full-scene optical research evaluator.
Derived mechanically from the actual completed Blender 4.5.3/Cycles OSL renderer.
Not an absolute author BRDF truth, product ABI, BC/Halo/GPU/Mip or dynamic acceptance.
Local independent contract paths/data remain outside tracked source.
"""
from pathlib import Path
import bpy,numpy as np,json,math,sys,time,hashlib,types,os,argparse,OpenImageIO as oiio
from mathutils import Matrix,Vector
from io_scene_gltf2.blender.imp.light import BlenderLight
sys.path.insert(0,str(Path(__file__).resolve().parent))
from canonical_optics_contract import sha,read,verify_inputs,mask_node
p=argparse.ArgumentParser()
p.add_argument('--contract',type=Path,required=True)
p.add_argument('--arm',choices=['source','candidate'],required=True)
z=p.parse_args(sys.argv[sys.argv.index('--')+1:])
requested_arm=z.arm
args=['ordinary']
cfg=read(z.contract)
g,pair,table,emit,osl,validation=verify_inputs(cfg,requested_arm,oiio)
GEO_SHA=cfg['source_geometry']['sha256']
SCENE_SHA=cfg['actual_scene_pack']['sha256']
SCENE_B=pair['actual_scene_pack_B']
MATERIAL_COUNT=pair['actual_scene_materials']
MESH_COUNT=len(g['meshes'])
INSTANCE_COUNT=len(g['instances'])
TRIANGLE_COUNT=g['actual_instance_triangles']
LIGHT_COUNT=len(g['lights'])
ep=Path(cfg['common_emissive']['path'])
arms={requested_arm:table}
arm_hash={requested_arm:cfg['mips'][requested_arm]['sha256']}
# Use the original qualified shader itself, simply 3 calls for original fields + optional alpha.
bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.shading_system=True;scene.cycles.samples=24;scene.cycles.use_denoising=True;scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;scene.render.threads_mode='FIXED';scene.render.threads=int(os.environ['OEG_FULL_SCENE_CPU_THREADS']);assert 2<=scene.render.threads<=8;scene.cycles.seed=177
scene.render.resolution_x=1280;scene.render.resolution_y=720;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8';scene.render.film_transparent=False
# Source-only frozen display: AgX avoids luminance clipping in the actual source directional light scene; same both arms.
scene.view_settings.view_transform='AgX';scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.world=bpy.data.worlds.new('Common neutral source-only sky illumination');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.30,.30,.30,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.35
mats={};file_inputs={}
def material(md):
    mi=md['mi'];m=bpy.data.materials.new(f"{mi:03d}_{md['name']}");m.use_nodes=True;nt=m.node_tree;nd=nt.nodes;lk=nt.links
    p=nd.get('Principled BSDF');p.inputs['IOR'].default_value=1.5;p.inputs['Transmission Weight'].default_value=float(md['transmission'])
    uvn=nd.new('ShaderNodeUVMap');uvn.uv_map='actual_source_UV'
    emuv=nd.new('ShaderNodeUVMap');emuv.uv_map='actual_source_EM_UV'
    file_inputs[mi]=[]
    def tex(path,chan,uv,swappable=True):
        o=nd.new('ShaderNodeScript');o.mode='EXTERNAL';o.filepath=str(osl);o.update();assert 'filename' in o.inputs and 'FirstChannel' in o.inputs
        o.inputs['filename'].default_value=str(path);o.inputs['FirstChannel'].default_value=chan;lk.new(uv.outputs['UV'],o.inputs['UV'])
        if swappable:file_inputs[mi].append(o.inputs['filename'])
        return o.outputs['Value']
    def sep(sock):
        q=nd.new('ShaderNodeSeparateColor');q.mode='RGB';lk.new(sock,q.inputs['Color']);return list(q.outputs)[:3]
    def attrs(s,k):
        q=nd.new('ShaderNodeAttribute');q.attribute_name=s;return q.outputs[k]
    def mathop(op,a,b=None):
        q=nd.new('ShaderNodeMath');q.operation=op
        for i,v in enumerate((a,b)):
            if v is None:continue
            if isinstance(v,(float,int)):q.inputs[i].default_value=v
            else:lk.new(v,q.inputs[i])
        return q.outputs[0]
    def vec(op,a,b=None):
        q=nd.new('ShaderNodeVectorMath');q.operation=op;lk.new(a,q.inputs[0])
        if b is not None:lk.new(b,q.inputs['Scale'] if op=='SCALE' else q.inputs[1])
        return q.outputs['Value'] if op=='DOT_PRODUCT' else q.outputs['Vector']
    def trans(v,kind):
        o=nd.new('ShaderNodeVectorTransform');o.vector_type=kind;o.convert_from='OBJECT';o.convert_to='WORLD';lk.new(v,o.inputs['Vector']);return o.outputs['Vector']
    path=arms[requested_arm][mi]['actual_texture']['path']
    rgb=tex(path,0,uvn);lr=sep(tex(path,3,uvn));rr=sep(tex(path,6,uvn))
    nx,ny,nz=[mathop('SUBTRACT',mathop('MULTIPLY',s,2.),1.) for s in lr]
    # Original qualified authored local TBN, transformed correctly for all actual positive determinant instance matrices.
    nn=vec('NORMALIZE',trans(attrs('source_normal','Vector'),'NORMAL'));tt0=trans(attrs('source_tangent','Vector'),'VECTOR')
    tt=vec('NORMALIZE',vec('SUBTRACT',tt0,vec('SCALE',nn,vec('DOT_PRODUCT',tt0,nn))))
    sign=mathop('SUBTRACT',mathop('MULTIPLY',mathop('GREATER_THAN',attrs('source_handedness','Fac'),0.),2.),1.)
    bb=vec('SCALE',vec('CROSS_PRODUCT',nn,tt),sign)
    norm=vec('NORMALIZE',vec('ADD',vec('ADD',vec('SCALE',tt,nx),vec('SCALE',bb,ny)),vec('SCALE',nn,nz)))
    # Same existing canonical original mesh optical consumer AO multiplication diagnostic.
    mul=nd.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;lk.new(rgb,mul.inputs[1]);lk.new(rr[0],mul.inputs[2]);lk.new(mul.outputs[0],p.inputs['Base Color'])
    lk.new(rr[1],p.inputs['Roughness']);lk.new(rr[2],p.inputs['Metallic']);lk.new(norm,p.inputs['Normal'])
    if md['alpha_mode']!='OPAQUE':
        assert md['alpha_mode'] in ('MASK','BLEND')
        a=sep(tex(path,9,uvn))[0];a=mask_node(mathop,a,md['alpha_cutoff']) if md['alpha_mode']=='MASK' else a
        lk.new(a,p.inputs['Alpha'])
    ef=md['emissive_factor'];ei=md['emissive_source_image']
    if any(ef):
        p.inputs['Emission Strength'].default_value=1.
        if ei is None:p.inputs['Emission Color'].default_value=(*ef,1.)
        else:
            # Shared original emissive source outside nine-field contract, explicitly same both arms.
            q=nd.new('ShaderNodeMixRGB');q.blend_type='MULTIPLY';q.use_clamp=False;q.inputs[0].default_value=1.;q.inputs[2].default_value=(*ef,1.);lk.new(tex(emit[ei]['actual_texture']['path'],0,emuv,False),q.inputs[1]);lk.new(q.outputs[0],p.inputs['Emission Color'])
    # Respect original material sidedness: single-sided backside transparent; both arms identical.
    if not md['double_sided']:
        geo=nd.new('ShaderNodeNewGeometry');transparent=nd.new('ShaderNodeBsdfTransparent');mix=nd.new('ShaderNodeMixShader');lk.new(geo.outputs['Backfacing'],mix.inputs[0]);lk.new(p.outputs[0],mix.inputs[1]);lk.new(transparent.outputs[0],mix.inputs[2]);lk.new(mix.outputs[0],nd.get('Material Output').inputs['Surface'])
    return m
for md in g['materials']:
    mi=md['mi'];mats[mi]=material(md)
    if mi%25==0:print('ACTUAL_MATERIAL_CREATED',mi,flush=True)
assert len(mats)==MATERIAL_COUNT
meshes={}
for r in g['meshes']:
    path=Path(r['path']);assert sha(path)==r['sha256'];a=np.load(path)
    mid=r['mesh'];p=a['position'];n=a['normal'];t=a['tangent'];tri=a['triangles'];me=bpy.data.meshes.new(f'actual_Bistro_mesh{mid}')
    me.from_pydata(p.tolist(),[],tri.tolist());me.update();me.normals_split_custom_set_from_vertices(n.tolist());me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),dtype=bool))
    assert len(me.polygons)==r['triangles'] and len(me.vertices)==r['vertices']
    li=np.empty(len(me.loops),np.int32);me.loops.foreach_get('vertex_index',li)
    for name,field in [('actual_source_UV','uv'),('actual_source_EM_UV','emuv')]:
        lay=me.uv_layers.new(name=name);q=a[field][li].copy();q[:,1]=1.-q[:,1];lay.data.foreach_set('uv',q.ravel())
    for name,val in [('source_normal',n),('source_tangent',t[:,:3])]:
        x=me.attributes.new(name,type='FLOAT_VECTOR',domain='POINT');x.data.foreach_set('vector',np.ascontiguousarray(val,dtype=np.float32).ravel())
    x=me.attributes.new('source_handedness',type='FLOAT',domain='POINT');x.data.foreach_set('value',np.ascontiguousarray(t[:,3],dtype=np.float32))
    me.materials.append(mats[r['material']]);meshes[mid]=me;a.close()
    if mid%50==0:print('ACTUAL_AUTHORED_MESH_CREATED',mid,flush=True)
actual_tri=0
for r in g['instances']:
    ob=bpy.data.objects.new(f"actual_node{r['node']}_{r['name']}",meshes[r['mesh']]);scene.collection.objects.link(ob);ob.matrix_world=Matrix(r['matrix']);actual_tri+=len(ob.data.polygons)
assert len(meshes)==MESH_COUNT and actual_tri==TRIANGLE_COUNT and sum(o.type=='MESH' for o in scene.objects)==INSTANCE_COUNT
# Original Blender glTF importer SPEC light energy conversion and exact original transforms.
# Its original importer omits glTF finite point range (document common approximation).
settings=types.SimpleNamespace(import_settings={'export_import_convert_lighting_mode':'SPEC'})
for row in g['lights']:
    l=row['original_light'];typ=l['type'];ld=bpy.data.lights.new(l.get('name',str(row['node'])),type='SUN' if typ=='directional' else 'POINT');ld.color=l.get('color',(1,1,1))
    if typ=='directional':
        ld.energy=BlenderLight.calc_energy_directional(settings,float(l.get('intensity',1.)));ld.angle=0.
    else:
        assert typ=='point';ld.energy=BlenderLight.calc_energy_pointlike(settings,float(l.get('intensity',1.)));ld.shadow_soft_size=0.
    ob=bpy.data.objects.new(f"source_light{row['node']}",ld);scene.collection.objects.link(ob);ob.matrix_world=Matrix(row['matrix'])
assert sum(o.type=='LIGHT' for o in scene.objects)==LIGHT_COUNT
c=g['ordinary_camera'];persp=c['original_camera']['perspective'];camd=bpy.data.cameras.new('author_camera');camd.type='PERSP';camd.sensor_fit='VERTICAL';camd.lens_unit='FOV';camd.angle_y=float(persp['yfov']);camd.clip_start=float(persp['znear']);camd.clip_end=float(persp['zfar']);cam=bpy.data.objects.new('author_full_scene_camera',camd);scene.collection.objects.link(cam);scene.camera=cam
out_dir=Path(cfg['new_output_directory']);out_dir.mkdir(parents=True,exist_ok=True)
rendered=[]
for view in args:
    assert view=='ordinary'
    cam.matrix_world=Matrix(c['matrix'])
    for arm in (requested_arm,):
        for mi,sockets in file_inputs.items():
            filename=arms[arm][mi]['actual_texture']['path']
            for i in sockets:i.default_value=filename
        file=out_dir/f'{view}_{arm}.png';assert not file.exists(),file
        scene.render.filepath=str(file);t=time.monotonic();print('ACTUAL_FULL_RENDER_BEGIN',view,arm,actual_tri,flush=True);bpy.ops.render.render(write_still=True);elapsed=time.monotonic()-t
        assert file.exists();rendered.append(dict(view=view,arm=arm,path=str(file),sha=sha(file),seconds=elapsed));print('ACTUAL_FULL_RENDER_DONE',rendered[-1],flush=True)
        # Safe progress, no partially successful frame is represented as complete.
        (out_dir/f'actual_full_progress_{requested_arm}_{args[0]}.json').write_text(json.dumps(rendered,indent=2),'utf8')
receipt=dict(status='ACTUAL_CANONICAL_RESEARCH_FULL_SCENE_OPTICS_V2_ONE_ARM',arm=requested_arm,source_geometry_SHA=GEO_SHA,actual_selected_scene_pack_SHA=SCENE_SHA,actual_selected_scene_pack_B=SCENE_B,actual_unique_meshes=len(meshes),actual_mesh_instances=sum(o.type=='MESH' for o in scene.objects),actual_instance_triangles=actual_tri,actual_all_materials=len(mats),actual_source_lights=LIGHT_COUNT,actual_texture_arm_directory_SHA=arm_hash,actual_outside9_emissive_directory_SHA=sha(ep),rendered=rendered,blender=bpy.app.version_string,device='CPU',engine='CYCLES_OSL_PRECOMPUTED_NATIVE_MIPS_CANONICAL_V2',input_validation=validation,samples=24,threads=scene.render.threads,display_resolution=[1280,720],view_transform='AgX',scope='Actual authored static geometry with canonical guarded SG2MR-derived nine fields and actual paid reconstruction; not absolute original author optical truth. Common original outside-nine emissive/transmission retained both arms, omitted finite point range, neutral sky, AO multiplied into base diagnostic, normalized mean normal and ordinary straight-alpha box mip, no product BC/Halo/Mip/GPU/dynamic claim. Correct glTF MASK >= boundary and full-axis actual stored Mip chain checked. All native scratch for evaluation only.')
(out_dir/f'actual_full_scene_render_receipt_{requested_arm}_{args[0]}.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),'utf8')
print('ACTUAL_FULL_SCENE_COMPLETE',len(rendered),flush=True)
