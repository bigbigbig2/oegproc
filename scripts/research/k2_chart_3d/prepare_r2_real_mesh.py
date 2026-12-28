"""Use actual original R2-MS2 decoded float32 maps, source real geometry, identical 16-bit export and fixed source camera."""
from pathlib import Path
import sys,json,shutil,hashlib
import numpy as np,cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields')]
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_r2_real_mesh_20261228';R=ROOT/'artifacts/gate_reports/k2_r2_real_mesh_20261228';C=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
def export(m,work,tag):
    nx,ny=m['nx'],m['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
    views={'color':m['albedo'],'normal':np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5,'arm':np.stack([m['ao'],m['rough'],m['metal']],axis=-1)}
    result={}
    for n,v in views.items():
        p=work/f'{tag}_{n}.png';a=np.rint(np.clip(v,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);result[n]=dict(path=str(p),sha256=sha(p))
    return result
def views_for(a):
    p=a['position'].astype(np.float64);tri=a['triangles'];center=(p.min(0)+p.max(0))/2;scale=float(np.ptp(p,axis=0).max());p=(p-center)/scale
    u,inv=np.unique(p,axis=0,return_inverse=True);ts=inv[tri];edges=np.concatenate([ts[:,[0,1]],ts[:,[1,2]],ts[:,[2,0]]]);_,lab=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(u),len(u))).tocsr(),directed=False)
    ww=.5*np.linalg.norm(np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]]),axis=1);tl=lab[ts[:,0]];area=np.bincount(tl,weights=ww);k=int(np.argmax(area));q=p[tri[tl==k].ravel()];target=(q.min(0)+q.max(0))/2;size=float(np.ptp(q,axis=0).max());nn=a['normal'][tri[tl==k]].mean(axis=1);cov=np.einsum('ni,nj,n->ij',nn,nn,ww[tl==k]);_,ev=np.linalg.eigh(cov);d=ev[:,-1];avg=np.sum(nn*ww[tl==k,None],axis=0);prev=np.array([2.5,-2.4,1.2]);prev/=np.linalg.norm(prev)
    if np.linalg.norm(avg)>1e-10 and abs(np.dot(d,avg))>.1*np.linalg.norm(avg):
        if np.dot(d,avg)<0:d=-d
    elif np.dot(d,prev)<0:d=-d
    v=.82*d+.18*prev;v/=np.linalg.norm(v);key=target+2.5*v+np.array([.4,-.2,.7])
    ordinary=dict(cam=(3*v).tolist(),scale=1.27,target=[0,0,0],key=(2.5*v+np.array([.4,-.2,.7])).tolist(),key_power=180,key_size=1.3,key_y=.9,fill_power=60,rim_power=70)
    detail=dict(cam=(target+3*v).tolist(),scale=size*.85,target=target.tolist(),key=key.tolist(),key_power=160,key_size=.5,key_y=1.4,fill_power=30,rim_power=40)
    return dict(source_component_triangles=int((tl==k).sum()),source_component_area_fraction=float(area[k]/area.sum()),views={'ordinary':ordinary,'detail':detail})
for mi in (5,19,202):
    work=W/f'mat{mi}';rep=R/f'mat{mi}';p=work/'actual_float32.npz';assert p.is_file();data=np.load(p);actual={k:data[k] for k in data.files}
    if mi==5:
        oldw=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228/mat5';oldr=ROOT/'artifacts/gate_reports/k2_correspondence_20261228/mat5'
        source=next(oldw.glob('source_mesh*.npz'));shutil.copyfile(source,work/source.name);meta=json.loads((oldr/'inputs.json').read_text('utf8'))
        for n in ('color','normal','arm'):shutil.copyfile(oldw/f'source_{n}.png',work/f'source_{n}.png')
        for v in ('ordinary','detail'):shutil.copyfile(oldr/f'{v}_source.png',rep/f'{v}_source.png')
        fixed=json.loads((oldr/'render_config.json').read_text('utf8'));write_json(rep/'views_source.json',dict(views={k:fixed['camera_views'][k] for k in ('ordinary','detail')},same_source_configuration_sha256=sha(oldr/'render_config.json')))
        info=dict(mesh=meta['mesh'],node=meta['node'],mesh_sha256=sha(work/source.name),actual_source_texture_hashes={k:sha(work/f'source_{k}.png') for k in ('color','normal','arm')},reused_exact_C12_source_images=True)
    else:
        sc,md,src=canonical_source(mi);assert md['alpha_mode']=='OPAQUE'
        mat=next(q for q in C if q['mat']==mi);mid=mat['max_cost_mesh'];node=next(i for i,n in enumerate(sc.gltf['nodes']) if n.get('mesh')==mid)
        pp=sc.read_primitive(mid,tangents=True);uv=sc.material(mi).bindings['nm'].sampled_uv(pp.uv_sets);assert pp.authored and all(np.array_equal(b.sampled_uv(pp.uv_sets),uv) for b in sc.material(mi).bindings.values())
        fn=work/f'source_mesh{mid}.npz';np.savez(fn,position=pp.position,normal=pp.normal,tangent=pp.tangent,uv=uv,triangles=pp.triangles,world=sc.world_mat(node));info=dict(mesh=mid,node=node,vertices=len(pp.position),triangles=len(pp.triangles),mesh_sha256=sha(fn),actual_source_texture_hashes=export(src,work,'source'))
        write_json(rep/'views_source.json',views_for(np.load(fn)));del src
    info['actual_decoded_float32_sha256']=sha(p);info['actual_reconstruction_texture_hashes']=export(actual,work,'reconstruction');write_json(rep/'inputs.json',info);print('Prepared original R2',mi,flush=True);del actual,data
