"""Offline anonymous multi-field proposal retrieval. No author truth or Judge used."""
from pathlib import Path
import argparse, hashlib, json, time, math
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
import cv2
import torch
from oegproc.judge.dists_metric import dists_evaluator

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'artifacts/tmp_probes/k2_multifield_proposals_20261229'
CORPUS=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
FIELDS=('albedo','normal','rough','metal','ao','aux')
SCALARS=FIELDS[2:]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
    assert not p.exists(),p
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8')
def load(p):
    with np.load(p,allow_pickle=False) as z:
        d={k:z[k].astype(np.float32) for k in ('albedo','nx','ny','rough','metal','ao','aux')}
    n=d['nx'].shape
    assert d['albedo'].shape==n+(3,) and all(v.shape==n for k,v in d.items() if k!='albedo')
    assert all(np.isfinite(v).all() for v in d.values())
    return d
def field_rgb(m,f):
    if f=='albedo':return m['albedo']
    if f=='normal':
        x,y=m['nx'],m['ny'];return np.stack((x*.5+.5,y*.5+.5,np.sqrt(np.maximum(1-x*x-y*y,0))*.5+.5),axis=-1)
    return np.repeat(m[f][...,None],3,axis=-1)
def exact_scalar(m,f):
    if f not in SCALARS:return None
    z=m[f];return float(z.flat[0]) if np.all(z==z.flat[0]) else None
def desc(model,m):
    # Explicit search resolution only. No DISTS score on data channels.
    z=np.stack([cv2.resize(field_rgb(m,f),(128,128),interpolation=cv2.INTER_AREA) for f in FIELDS])
    t=torch.from_numpy(z).permute(0,3,1,2).contiguous()
    with torch.inference_mode():
        feat=model.forward_once(t)
        v=[torch.cat((x.mean((2,3)),x.std((2,3),unbiased=False)),1).numpy() for x in feat]
    return np.concatenate(v,axis=1),[x.shape[1] for x in v]
def get_dev(allowed):
    rows=[]
    for p in sorted((BASE/'development/observations').glob('sample_*.npz')):
        meta=BASE/'development/metadata'/p.with_suffix('.json').name
        if not meta.is_file():continue
        d=json.loads(meta.read_bytes());i=int(d['original_id'])
        if i not in allowed:continue
        g=CORPUS/f'author_graph_{i}.ptex'
        assert g.is_file() and sha(g)==d['original_source_sha']
        rows.append({'path':p,'id':i,'author':d['original_author'],'graph':g,'metadata':meta})
    if 1099 in allowed and not any(r['id']==1099 for r in rows):
        d=BASE/'candidate_execution/public_development_1099_256'
        p=d/'native_fields.npz';g=CORPUS/'author_graph_1099.ptex'
        if p.is_file():
            rows.append(dict(path=p,id=1099,author='UnamiFox',graph=g,metadata=d/'candidate_receipt.json'))
    return sorted(rows,key=lambda r:r['id'])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--eligible',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    assert a.out.resolve().is_relative_to(BASE.resolve()) and not a.out.exists()
    elig=json.loads(a.eligible.read_bytes());allowed=set(elig['eligible_original_ids']);dev=get_dev(allowed)
    assert len(dev)>=2 and len({r['author'] for r in dev})>=2, 'Insufficient independent authors for meaningful retrieval'
    observations=sorted((BASE/'holdout/observations').glob('H*_512.npz'))
    assert len(observations)==4 and all('issuer_private' not in str(p) for p in observations)
    a.out.mkdir()
    t=time.monotonic()
    features=[];dev_source=[];test_features=[];test_constants=[]
    with dists_evaluator(device='cpu',cpu_threads=2) as e:
        provenance=e.provenance
        for r in dev:
            m=load(r['path']);v,blocks=desc(e.model,m);features.append(v)
            dev_source.append({k:str(v) if isinstance(v,Path) else v for k,v in r.items()}|{'source_npz_sha':sha(r['path']),'graph_sha':sha(r['graph']),'metadata_sha':sha(r['metadata']),'exact_constants':{f:exact_scalar(m,f) for f in SCALARS}})
            print('DEVELOPMENT_FEATURE',r['id'],r['author'],flush=True)
        for p in observations:
            m=load(p);v,_=desc(e.model,m);test_features.append(v)
            test_constants.append({f:exact_scalar(m,f) for f in SCALARS})
            print('ANONYMOUS_FEATURE',p.stem,flush=True)
    x=np.asarray(features);q=np.asarray(test_features)
    # Fixed equal-weight VGG layer blocks, scaling learned solely from development samples.
    distances=np.zeros((len(q),len(dev),len(FIELDS)))
    layers=[]
    for i,f in enumerate(FIELDS):
        off=0;layer=[]
        for n in blocks:
            train=x[:,i,off:off+n];test=q[:,i,off:off+n]
            scaler=StandardScaler().fit(train);mask=scaler.var_>1e-12
            if np.any(mask):
                xx=scaler.transform(train)[:,mask];qq=scaler.transform(test)[:,mask]
                layer.append(pairwise_distances(qq,xx,metric='euclidean')/math.sqrt(np.count_nonzero(mask)))
            off+=n
        distances[:,:,i]=np.mean(layer,axis=0) if layer else 0
        layers.append(len(layer))
    rows=[]
    for j,p in enumerate(observations):
        constants={k:v for k,v in test_constants[j].items() if v is not None}
        participating=[i for i,f in enumerate(FIELDS) if f not in constants]
        w=int(np.argmin(np.mean(distances[j][:,participating],axis=1)))
        m={f:int(np.argmin(distances[j,:,i])) for i,f in enumerate(FIELDS) if f not in constants}
        for arm in ('W','M'):
            assignment={f:{'constant':constants[f]} if f in constants else {'graph':str(dev[w if arm=='W' else m[f]]['graph']), 'field':f} for f in FIELDS}
            idmap={f:None if f in constants else dev[w if arm=='W' else m[f]]['id'] for f in FIELDS}
            out=a.out/f'{p.stem}_{arm}_assignment.json';write(out,assignment)
            row={'sample':p.stem,'arm':arm,'assignment_sha':sha(out),'actual_observation_sha':sha(p),'assignment_original_ids':idmap,'unique_paid_donors':sorted({v for v in idmap.values() if v is not None}),'source_derived_exact_scalars':constants,'whole_search_distances_by_author_id':{str(r['id']):float(np.mean(distances[j,k,participating])) for k,r in enumerate(dev)},'fieldwise_distances_by_id':{f:{str(r['id']):float(distances[j,k,i]) for k,r in enumerate(dev)} for i,f in enumerate(FIELDS)}}
            rows.append(row);print('PROPOSAL',row['sample'],arm,idmap,flush=True)
    np.savez(a.out/'actual_feature_cache.npz',development=x,anonymous=q,distances=distances)
    write(a.out/'frozen_source_only_proposals.json',{'scope':'Offline search descriptors only. Not DISTS quality or visual acceptance. Only anonymous nine fields; no truth program or identity loaded. W and M use same verified original frozen VGG features and complete author source graph donor pool. Resized 128 explicitly for retrieval only.','proposer_sha':sha(Path(__file__)),'actual_eligible_donors_receipt_sha':sha(a.eligible),'actual_development':dev_source,'actual_layer_dimensions':blocks,'actual_layer_counts':layers,'actual_offline_model':provenance,'actual_seconds':time.monotonic()-t,'actual_feature_cache_sha':sha(a.out/'actual_feature_cache.npz'),'proposals':rows})
if __name__=='__main__':main()
