from pathlib import Path
import sys,json,numpy as np,cv2
from window_rod import ROOT,W,R,cc,sha,write_json
import prepare_mesh as pm
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
sc=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
sr=W/'mesh_render';sr.mkdir(exist_ok=True);tex={}
for label,fn in [('source','source_native_u8.npy'),('reconstruction','reconstructed_u8.npy')]:
 u=np.load(W/fn,mmap_mode='r');m=cc.to_maps(u);tex[label]=pm.export(m,sr,label);p=sr/f'{label}_alpha.png';a=np.rint(m['aux']*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.repeat(a[:,:,None],3,axis=-1),[cv2.IMWRITE_PNG_COMPRESSION,1]);tex[label]['alpha']=dict(path=str(p),sha=sha(p));del m,a,u
for mi,mid in [(15,71),(40,146)]:
 rr=R/f'mat{mi}_mesh_render';rr.mkdir(exist_ok=True)
 node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid)
 pp=sc.read_primitive(mid,tangents=True);uv=sc.material(mi).bindings['nm'].sampled_uv(pp.uv_sets);assert pp.authored and all(np.array_equal(b.sampled_uv(pp.uv_sets),uv) for b in sc.material(mi).bindings.values())
 fn=sr/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node))
 vi=pm.views_for(np.load(fn));views=vi['views'];detail=views['detail'];target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target;axis=np.cross(delta,[0.,0.,1.])
 if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
 axis/=np.linalg.norm(axis)
 views['challenge']=dict(detail,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
 # Actual source alpha cutoff and identical canonical physical/TBN consumer.
 src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8');a=code.index('ROOT=');b=code.index('R.mkdir',a);code=code[:a]+f'ROOT=Path({str(ROOT)!r});W=Path({str(sr)!r});R=Path({str(rr)!r});mid={mid};'+code[b:]
 cut=float(sc.gltf['materials'][mi].get('alphaCutoff',.5));assert sc.gltf['materials'][mi]['alphaMode']=='MASK'
 code=code.replace("lk.new(norm,p.inputs['Normal']);return m",f"lk.new(norm,p.inputs['Normal']);a=sep(tex('alpha',True))[0];lk.new(mathop('GREATER_THAN',a,{cut!r}),p.inputs['Alpha']);return m")
 code=code.replace('scene.cycles.max_bounces=4;','scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;')
 code=code.replace('detail_only=False',f'views={views!r};detail_only=False').replace("key.location=v['key'];look(key);","key.location=v['key'];look(key,v.get('target',(0,0,0)));").replace('OPAQUE Aux not shading',f'MASK Aux alpha cutoff {cut}').replace('actual C10 corrected physical textures','actual paid source rod program physical textures')
 (sr/f'render_mat{mi}.py').write_text(code,'utf8')
 write_json(rr/'inputs.json',dict(material=mi,mesh=mid,node=node,actual_source_geometry_sha=sha(fn),source_texture_files=tex['source'],decoded_texture_files=tex['reconstruction'],source_views=vi,source_alpha_mode='MASK',source_alpha_cutoff=cut,actual_packet_sha=sha(W/'actual.oegrod'),actual_native_sha=sha(W/'reconstructed_u8.npy'),source_native_sha=sha(W/'source_native_u8.npy'),source_only_view_selection=True))
 print('MESH_READY',mi,mid,views,flush=True)
