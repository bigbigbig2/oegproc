from pathlib import Path
import sys,json,numpy as np,cv2
from joint_motif_program import ROOT,W,R,maps,canonical_source,sha,write_json
import prepare_mesh as pm
sr=W/'mesh_render';rr=R/'mesh_render';sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
sc,md,ss=canonical_source(199);mid=456;node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid)
pp=sc.read_primitive(mid,tangents=True);uv=sc.material(199).bindings['nm'].sampled_uv(pp.uv_sets);assert pp.authored and all(np.array_equal(b.sampled_uv(pp.uv_sets),uv) for b in sc.material(199).bindings.values())
fn=sr/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node))
p=pp.position.astype(np.float64);q=(p-(p.min(0)+p.max(0))/2)/np.ptp(p,axis=0).max();tri=pp.triangles;e=q[tri[:,1]]-q[tri[:,0]];f=q[tri[:,2]]-q[tri[:,0]];ar=np.linalg.norm(np.cross(e,f),axis=1)
for j in np.argsort(ar)[::-1]:
 idx=tri[j];u=e[j]/np.linalg.norm(e[j]);n=np.cross(e[j],f[j]);n/=np.linalg.norm(n);nn=pp.normal[idx].mean(0);n*=np.sign(n@nn);v=np.cross(n,u)
 T=np.array([[e[j]@u,f[j]@u],[e[j]@v,f[j]@v]]);U=(uv[idx[1:]]-uv[idx[0]]).T*2048.;sv=np.linalg.svd(U@np.linalg.inv(T),compute_uv=False)
 if sv.min()>1e-6:break
tar=q[idx].mean(0);origin=np.zeros(3);sf=float(2.5*768/np.sqrt(sv.prod()))
# Full source object normal orientation, plus source-only closer view: one-half asset extent if 2.5 tpp is wider than object.
ordinary=dict(cam=(3*n).tolist(),target=origin.tolist(),scale=1.16,key=(2.5*n+1.2*u).tolist(),key_power=150,key_size=.9,key_y=.8,fill_power=18,rim_power=24)
focus=dict(cam=(tar+3*n).tolist(),target=tar.tolist(),scale=min(sf,.62),key=(tar+2.5*n+.4*u).tolist(),key_power=160,key_size=.55,key_y=.9,fill_power=18,rim_power=24)
views=dict(ordinary=ordinary,focus=focus,focus_challenge=dict(focus,key=(tar+.7*n+2.3*u).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25))
res={}
for label,m in [('source',ss),('reconstruction',maps(np.load(W/'reconstructed_u8.npy')))]:
 res[label]=pm.export(m,sr,label);ap=sr/f'{label}_alpha.png';a=np.rint(np.clip(m['aux'],0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(ap),np.repeat(a[:,:,None],3,axis=2),[cv2.IMWRITE_PNG_COMPRESSION,1]);res[label]['alpha']=dict(path=str(ap),sha256=sha(ap))
src=ROOT/'scripts/research/k2_chart_3d/render_curtain.py';code=src.read_text('utf8')
a=code.index('ROOT=');b=code.index('R.mkdir',a);code=code[:a]+f'ROOT=Path({str(ROOT)!r});W=Path({str(sr)!r});R=Path({str(rr)!r});mid=456;'+code[b:]
code=code.replace("lk.new(norm,p.inputs['Normal']);return m","lk.new(norm,p.inputs['Normal']);a=sep(tex('alpha',True))[0];lk.new(mathop('GREATER_THAN',a,.5),p.inputs['Alpha']);return m")
code=code.replace('scene.cycles.max_bounces=4;','scene.cycles.max_bounces=4;scene.cycles.transparent_max_bounces=16;')
code=code.replace('detail_only=False',f'views={views!r};detail_only=False').replace('key.location=v[\'key\'];look(key);',"key.location=v['key'];look(key,v.get('target',(0,0,0)));")
code=code.replace('OPAQUE Aux not shading','MASK Aux alpha cutoff0.5').replace('actual C10 corrected physical textures','actual Q1-C paid coupled-program physical textures')
(sr/'render_actual.py').write_text(code,'utf8')
write_json(rr/'inputs.json',dict(mesh=mid,node=node,source_geometry_sha256=sha(fn),source_texture_sha256=res['source'],actual_decoded_texture_hashes=res['reconstruction'],views=views,source_focus_triangle=int(j),source_singular_texels=sv.tolist(),actual_focus_texel_per_pixel=float(min(sf,.62)*np.sqrt(sv.prod())/768),source_only_no_image_score=True,alpha_mode='MASK >0.5',actual_packet_sha=sha(W/'actual.oegmhq1c'),actual_full_native_sha=sha(W/'reconstructed_u8.npy')))
print('MESH READY',views,flush=True)
