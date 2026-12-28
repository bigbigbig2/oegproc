"""Real source mesh for each actual independently decoded material alias; source-only cameras."""
from pathlib import Path
import sys,json,numpy as np
import prepare_mesh as pm
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();C=json.loads((pm.ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
def run(a,b):
    w=pm.W/f'shared_{a}_{b}';r=pm.R/f'shared_{a}_{b}';work=w/'mesh_render';rep=r/'mesh_render';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
    assert (w/'actual.oegshr').is_file();sc,md,src=canonical_source(b);m=next(j for j in C if j['mat']==b);mid=m['max_cost_mesh'];node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid);pp=sc.read_primitive(mid,tangents=True);uv=sc.material(b).bindings['nm'].sampled_uv(pp.uv_sets);assert pp.authored and all(np.array_equal(v.sampled_uv(pp.uv_sets),uv) for v in sc.material(b).bindings.values())
    fn=work/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node));views=pm.views_for(np.load(fn))['views']
    if b==106:
        # Narrow source-only bark detail; largest true source triangle chosen, no candidate data.
        p=pp.position.astype(np.float64);q=(p-(p.min(0)+p.max(0))/2)/np.ptp(p,axis=0).max();tri=pp.triangles;ar=np.linalg.norm(np.cross(q[tri[:,1]]-q[tri[:,0]],q[tri[:,2]]-q[tri[:,0]]),axis=1)/2;k=int(np.argmax(ar));target=q[tri[k]].mean(0);n=pp.normal[tri[k]].mean(0);n/=np.linalg.norm(n)
        views['detail']=dict(cam=(target+3*n).tolist(),target=target.tolist(),scale=.075,key=(target+2.5*n+np.array([.2,-.1,.35])).tolist(),key_size=.55,key_y=.9,key_power=160,fill_power=18,rim_power=24)
    detail=views['detail'];target=np.array(detail.get('target',[0,0,0]));cam=np.array(detail['cam']);delta=cam-target;axis=np.cross(delta,[0.,0.,1.])
    if np.linalg.norm(axis)<.001:axis=np.cross(delta,[1.,0.,0.])
    axis/=np.linalg.norm(axis);views['challenge']=dict(detail,key=(target+.32*delta+2.3*axis).tolist(),key_size=.25,key_y=.8,key_power=150,fill_power=12,rim_power=25)
    x=np.load(w/'reconstructed_u8.npy');info=dict(material=b,shared_from=a,mesh=mid,node=node,source_mesh_sha256=sha(fn),actual_packet_sha256=sha(w/'actual.oegshr'),source_texture_hashes=pm.export(src,work,'source'),actual_decoded_texture_hashes=pm.export(pm.c.to_maps(x),work,'reconstruction'),views=views)
    write_json(rep/'inputs.json',info);print('C20_MESH_PREP',a,b,flush=True)
if __name__=='__main__':
    for a,b in ((5,87),(202,203),(105,106)):run(a,b)
