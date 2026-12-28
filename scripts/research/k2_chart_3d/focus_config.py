"""C11 source-only exact-position mesh connected components for fair near-view framing."""
from pathlib import Path
import json,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228'
R=ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228'
for mi in (246,18,51):
    work=W/f'mat{mi}';rep=R/f'mat{mi}'
    a=np.load(next(work.glob('source_mesh*.npz')));p=a['position'].astype(np.float64);t=a['triangles'];center=(p.min(0)+p.max(0))/2;scale=float(np.ptp(p,axis=0).max());p=(p-center)/scale
    u,inv=np.unique(p,axis=0,return_inverse=True);ts=inv[t];edges=np.concatenate([ts[:,[0,1]],ts[:,[1,2]],ts[:,[2,0]]],axis=0)
    _,lab=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(u),len(u))).tocsr(),directed=False)
    weights=.5*np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1);tl=lab[ts[:,0]];area=np.bincount(tl,weights=weights);k=int(np.argmax(area));q=p[t[tl==k].ravel()];target=(q.min(0)+q.max(0))/2;size=float(np.ptp(q,axis=0).max())
    nn=a['normal'][t[tl==k]].mean(axis=1);cov=np.einsum('ni,nj,n->ij',nn,nn,weights[tl==k]);_,ev=np.linalg.eigh(cov);d=ev[:,-1]
    prev=np.array({246:[2.5,-2.4,1.2],18:[1.4,-3,1.4],51:[-2.6,-2.2,1]}[mi],np.float64);prev/=np.linalg.norm(prev)
    if np.dot(d,prev)<0:d=-d
    d=.8*d+.2*prev;d/=np.linalg.norm(d)
    # Source camera-facing light with explicit fixed same exposure and source mesh. No candidate selection.
    key=target+2.5*d+np.array([.4,-.2,.7])
    view=dict(cam=(target+3*d).tolist(),scale=size*1.18,target=target.tolist(),key=key.tolist(),key_power=180,key_size=.7,key_y=.95,fill_power=60,rim_power=40)
    cfg=dict(material=mi,component_id=k,source_component_triangle_count=int((tl==k).sum()),source_component_area_fraction=float(area[k]/area.sum()),source_exact_position_count=len(u),component_bbox=q.min(0).tolist()+q.max(0).tolist(),view=view)
    (rep/'focus_source_config.json').write_text(json.dumps(cfg,indent=2),'utf8');print(mi,cfg)
