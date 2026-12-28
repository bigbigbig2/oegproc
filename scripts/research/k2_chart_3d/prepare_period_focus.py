"""One source-only near observation per actual shared wood consumer; reuse C13 exact source textures and authored mesh."""
from pathlib import Path
import sys,json,shutil
import numpy as np,cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'));import chart_codec as c
W=ROOT/'artifacts/tmp_probes/k2_period_fold_20261228';R=ROOT/'artifacts/gate_reports/k2_period_fold_20261228'
oldW=ROOT/'artifacts/tmp_probes/k2_texton_20261228';oldR=ROOT/'artifacts/gate_reports/k2_texton_20261228'
m=c.to_maps(np.load(W/'reconstructed_u8.npy',mmap_mode='r'));nx=m['nx'];ny=m['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
rec={'color':m['albedo'],'normal':np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5,'arm':np.stack([m['ao'],m['rough'],m['metal']],axis=-1)}
for mi in (46,66):
    work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);source=oldW/f'mat{mi}'
    fp=next(source.glob('source_mesh*.npz'));shutil.copyfile(fp,work/fp.name)
    shutil.copyfile(oldR/f'mat{mi}'/'inputs.json',rep/'inputs.json')
    for k,v in rec.items():
        shutil.copyfile(source/f'source_{k}.png',work/f'source_{k}.png');shutil.copyfile(source/f'reconstruction_{k}.png',work/f'c13_{k}.png')
        q=np.rint(np.clip(v,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(work/f'reconstruction_{k}.png'),np.ascontiguousarray(q[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1])
    a=np.load(fp);p=a['position'].astype(np.float64);tri=a['triangles'];center=(p.min(0)+p.max(0))/2;scale=float(np.ptp(p,axis=0).max());p=(p-center)/scale
    u,inv=np.unique(p,axis=0,return_inverse=True);ts=inv[tri];edges=np.concatenate([ts[:,[0,1]],ts[:,[1,2]],ts[:,[2,0]]],axis=0);_,lab=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(u),len(u))).tocsr(),directed=False)
    weights=.5*np.linalg.norm(np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]]),axis=1);tl=lab[ts[:,0]];area=np.bincount(tl,weights=weights);k=int(np.argmax(area));q=p[tri[tl==k].ravel()];target=(q.min(0)+q.max(0))/2;size=float(np.ptp(q,axis=0).max())
    nn=a['normal'][tri[tl==k]].mean(axis=1);cov=np.einsum('ni,nj,n->ij',nn,nn,weights[tl==k]);_,ev=np.linalg.eigh(cov);d=ev[:,-1];prev=np.array([2.5,-2.4,1.2]);prev/=np.linalg.norm(prev)
    if np.dot(d,prev)<0:d=-d
    d=.8*d+.2*prev;d/=np.linalg.norm(d);key=target+2.5*d+np.array([.4,-.2,.7])
    view=dict(cam=(target+3*d).tolist(),scale=size*1.18,target=target.tolist(),key=key.tolist(),key_power=180,key_size=.7,key_y=.95,fill_power=60,rim_power=40)
    c.write_json(rep/'focus_source_config.json',dict(material=mi,source_component_triangle_count=int((tl==k).sum()),source_component_area_fraction=float(area[k]/area.sum()),view=view,actual_shared_packet_sha256=c.sha(W/'actual.oegperiod')))
