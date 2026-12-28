"""C36 actual original-source seven-field base and original geometry; no new algorithm."""
from pathlib import Path
import sys,json,subprocess,hashlib
import codec as cc,prepare_mesh as pm
from common import canonical_source,sha,write_json,restrict_cpu
import numpy as np,cv2
restrict_cpu();cv2.setNumThreads(2)
Q=cc.W/'C36_artist_graph';R=cc.R/'C36_artist_graph';REG='77b0b24'
def prep(mi):
    assert mi in (197,35,122)
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/cc.audit.DOC).read_bytes().startswith(old)
    w=Q/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(parents=True,exist_ok=True);r.mkdir(parents=True,exist_ok=True)
    sr=w/'mesh_render';rr=r/'mesh_render';sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
    (R/'preregistered_protocol.md').write_bytes(old)
    sc,md,src=canonical_source(mi);h,ww=src['nx'].shape
    b=cc.canvas(src,ww,h,w);rows=[]
    for name,blob in b:
        f=w/f'paid_base_{name}.dat';f.write_bytes(blob);rows.append(dict(name=name,B=len(blob),sha=sha(f),path=str(f)))
    write_json(r/'actual_paid_sevenfield_base.json',dict(material=mi,native_hw=[h,ww],actual_fields=rows,actual_B=sum(x['B'] for x in rows)))
    mats=json.loads((cc.ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
    m=next(a for a in mats if a['mat']==mi);mid=m['max_cost_mesh'];node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid)
    pp=sc.read_primitive(mid,tangents=True);uv=sc.material(mi).bindings['nm'].sampled_uv(pp.uv_sets)
    assert pp.authored and all(np.array_equal(x.sampled_uv(pp.uv_sets),uv) for x in sc.material(mi).bindings.values())
    fn=sr/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node))
    a=np.load(fn);views=pm.views_for(a)['views'];detail=views['detail'];target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target
    axis=np.cross(delta,[0.,0.,1.])
    if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
    axis/=np.linalg.norm(axis)
    views['challenge']=dict(detail,key=(target+delta*.32+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
    # Same established source-only actual footprint focus as C31; no candidate or score access.
    p=a['position'].astype(np.float64);q=(p-(p.min(0)+p.max(0))/2)/np.ptp(p,axis=0).max();tri=a['triangles'];e=q[tri[:,1]]-q[tri[:,0]];f=q[tri[:,2]]-q[tri[:,0]];ar=np.linalg.norm(np.cross(e,f),axis=1)
    for j in np.argsort(ar)[::-1]:
        idx=tri[j];u=e[j]/np.linalg.norm(e[j]);n=np.cross(e[j],f[j]);n/=np.linalg.norm(n);nn=a['normal'][idx].mean(0);n*=np.sign(n@nn);v=np.cross(n,u)
        T=np.array([[e[j]@u,f[j]@u],[e[j]@v,f[j]@v]]);U=(uv[idx[1:]]-uv[idx[0]]).T*np.array([[ww],[h]])
        sv=np.linalg.svd(U@np.linalg.inv(T),compute_uv=False)
        if sv.min()>1e-6:break
    scale=2.5*768/np.sqrt(sv.prod());tar=q[idx].mean(0)
    focus=dict(cam=(tar+3*n).tolist(),target=tar.tolist(),scale=float(scale),key=(tar+2.5*n+np.array([.2,-.1,.35])).tolist(),key_size=.55,key_y=.9,key_power=160,fill_power=18,rim_power=24)
    views['focus']=focus;views['focus_challenge']=dict(focus,key=(tar+.7*n+2.3*u).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
    info=dict(mesh=mid,node=node,source_geometry_sha256=sha(fn),source_texture_sha256=pm.export(src,sr,'source'),views=views,actual_source_focus_triangle=int(j),source_focus_texel_per_pixel=2.5,actual_source_singular_texels=sv.tolist(),source_only_no_image_score=True,old_source_exclusive_B=m['exclusively_removable_B'])
    write_json(rr/'inputs.json',info)
    print('C36_SOURCE_READY',mi,h,ww,sum(x['B'] for x in rows),mid,sv.tolist(),flush=True)
if __name__=='__main__':
    for mi in map(int,sys.argv[1:]):prep(mi)
