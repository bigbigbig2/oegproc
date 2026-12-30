"""Actual source support only on already-frozen uniform sample coordinates; no quality scoring."""
from pathlib import Path
import hashlib,json,os,numpy as np
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_source_selector_full147_20261230';SHA=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest();J=lambda p:json.loads(Path(p).read_text('utf-8-sig'));P=W/'preregistered.json';assert SHA(P)=='08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad';p=J(P);F=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_all254_native_pair_routes.json';assert SHA(F)==p['pair_SHA'];rr=J(F)['rows'];rows={}
for r in rr:
 mi=str(r['material']);s=p['source_samples'][mi];a=r['source_reference'];mode=s['alpha_mode'];
 if mode not in ('MASK','BLEND'):continue
 path=Path(a['path']);st=path.stat();check=p['native_verified_files'][str(path)];assert st.st_size==check['bytes'] and st.st_mtime_ns==check['mtime_ns'] and a['file_sha256']==check['expected_sha'];m=np.load(path,mmap_mode='r');size=s['patch'];v=[];nz=[]
 for y,x in s['positions']:
  u=m[y:y+size,x:x+size,8];assert np.isfinite(u).all();v.append(float(u.mean()));nz.append(float(np.mean(u>=s['cutoff'])) if mode=='MASK' else float(np.mean(u>0)))
 rows[mi]=dict(source_native_SHA=a['file_sha256'],alpha_mode=mode,source_true_cutoff=s['cutoff'] if mode=='MASK' else None,source_sampled_alpha_mean=float(np.mean(v)),source_sampled_MASK_cutoff_support_fraction=float(np.mean(nz)) if mode=='MASK' else None,source_sampled_BLEND_nonzero_support_fraction=float(np.mean(nz)) if mode=='BLEND' else None,source_sampled_zero_support_patch_count=sum(i==0 for i in nz),source_sampled_patch_count=len(nz),source_sampled_support_min=float(min(nz)),source_sampled_support_max=float(max(nz)),scope='Native frozen uniform windows only, not full texture or mesh visibility/independent view; diagnostic cannot alter source score.')
 print(mi,mode,rows[mi]['source_sampled_MASK_cutoff_support_fraction'],sum(i==0 for i in nz),flush=True)
assert len(rows)==23;p=W/'actual_frozen_source_mask_support_diagnostic.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(source_protocol_SHA='08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad',rows=rows),indent=2),'utf8');os.replace(tmp,p);print('MASK_SUPPORT_DONE',SHA(p),flush=True)
