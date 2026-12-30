"""Fixed source-only visible-support sampler. Mechanically reuse original PhysicalTraining score.
No independent observer/visual inputs; no candidate-dependent source sampling."""
from pathlib import Path
import argparse,copy
self=Path(__file__).resolve();original=Path(r'D:\oegproc\scripts\research\k2_scene_source_selector\actual_all147_source_score.py')
__file__=str(original);exec(compile(original.read_text('utf-8-sig').split("out=W/'material_rows';out.mkdir",1)[0],str(original),'exec'));__file__=str(self)
import cv2
cv2.setNumThreads(2)
CAT=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json'
O=W/'visible_support';O.mkdir(exist_ok=True)
FP=O/'preregistered_visible_support.json'
assert SHA(proto)=='08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad'
PARENT='a79f5febf734baa56c102556828933ad43568e595cc6d5158953b93e74d56b27'
JB=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
H=lambda x:hashlib.sha256(JB(x)).hexdigest()
def meta(q):return {k:q[k] for k in ('id','decoder','groups','materials','slots')}|{'components':[{k:c[k] for k in ('role','sha256','B')} for c in q['components']]}
catalog=J(CAT)['candidate_recipes'];assert len(catalog)==169
by=collections.defaultdict(list)
for q in catalog:
 for m in q['materials']:by[m].append(dict(recipe_id=q['id'],descriptor=H(meta(q))))
targets=sorted(m for m,v in by.items() if len(v)>1 and pr[m]['source_reference']['alpha_mode'] in ('MASK','BLEND'))
def bounds(lo,hi,n,p):
 # For narrow strata unable to contain P pixels, legal window centres in the stratum.
 if hi-lo>=p:return lo,hi-p
 a=max(0,lo-p//2);b=min(n-p,hi-1-p//2)
 if a<=b:return a,b
 x=max(0,min(n-p,(lo+hi-p)//2));return x,x
def integrate_best(a,y0,y1,x0,x1,p):
 # Official OpenCV float64 integral over exactly relevant bounding support.
 v=np.ascontiguousarray(a[y0:y1+p,x0:x1+p],dtype=np.float32)
 t=cv2.integral(v,sdepth=cv2.CV_64F)
 z=t[p:,p:]-t[:-p,p:]-t[p:,:-p]+t[:-p,:-p]
 k=int(z.argmax());yy,xx=divmod(k,z.shape[1]);return y0+yy,x0+xx,float(z[yy,xx])
def freeze():
 assert not FP.exists()
 rows={}
 for m in targets:
  r=pr[m]['source_reference'];h,w,_=r['shape'];p=min(128,h,w);assert p%32==0
  src=load_native(r);assert not isinstance(src,dict) and src.dtype==np.float32
  a=np.array(src[...,8],dtype=np.float32,copy=True);del src
  assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
  mode=r['alpha_mode'];cut=float(r['original_alpha_cutoff']);support=(a>=cut).astype('f4') if mode=='MASK' else a
  chosen=[];seen=set();strata=[]
  for i in range(4):
   for j in range(4):
    y0,y1=bounds(i*h//4,(i+1)*h//4,h,p);x0,x1=bounds(j*w//4,(j+1)*w//4,w,p)
    y,x,s=integrate_best(support,y0,y1,x0,x1,p)
    item=dict(stratum=[i,j],legal_top_left_bounds=[y0,y1,x0,x1],position=[y,x],support_sum=s,support_fraction=s/(p*p),included=s>0 and (y,x) not in seen)
    strata.append(item)
    if item['included']:seen.add((y,x));chosen.append(item)
  key=dict(material_id=m,source_SHA=r['file_sha256'],source_path=r['path'],native_shape=r['shape'],patch=p,alpha_mode=mode,cutoff=cut,positions=[x['position'] for x in chosen],support_fractions=[x['support_fraction'] for x in chosen])
  rows[str(m)]=dict(**key,support_sample_SHA=H(key),actual_source_support_fraction=sum(x['support_fraction'] for x in chosen)/len(chosen) if chosen else None,strata=strata,actual_whole_source_support_fraction=float(support.mean(dtype=np.float64)),actual_competing_descriptors=by[m])
  print('SOURCE_FROZEN',m,mode,len(chosen),rows[str(m)]['actual_source_support_fraction'],flush=True)
  del a,support;gc.collect()
 rec=dict(scope='Source-only fixed 4x4 spatial strata, native patch min(128,h,w); maximize true MASK cutoff count or BLEND opacity sum on all integer placements within each stratum, narrow strata use legal window centers; float64 integral, top-left tie, omit zero-support strata/dedup identical windows. No candidate rays, score, source thresholds beyond original physical cutoff, or independent observations. Actual source support preference only; not visibility on actual geometry.',uniform_protocol_SHA=SHA(proto),source_definition_parent_SHA=PARENT,actual_catalog_SHA=SHA(CAT),actual_original_score_source_SHA=SHA(original),rows=rows)
 dump(FP,rec)
 print('FROZEN_SOURCE_VISIBLE_SUPPORT',SHA(FP),len(rows),flush=True)
def execute(tablepath):
 rec=J(FP);assert rec['actual_catalog_SHA']==SHA(CAT) and rec['uniform_protocol_SHA']==SHA(proto)
 table=J(tablepath);assert table['source_protocol_SHA']==SHA(proto) and table['source_definition_parent_SHA']==PARENT
 ix={(x['recipe_id'],x['recipe_descriptor_SHA'],x['material_id']):x for x in table['rows']}
 assert len(ix)==len(table['rows']);out=[];missing=[]
 for m in targets:
  prg=rec['rows'][str(m)];assert prg['source_SHA']==pr[m]['source_reference']['file_sha256']
  if not prg['positions']:continue
  original_sample=protocol['source_samples'][m];protocol['source_samples'][m]={**original_sample,'positions':prg['positions'],'patch':prg['patch']}
  sr=pr[m]['source_reference'];src=None
  for q in by[m]:
   rid=q['recipe_id'];key=(rid,q['descriptor'],m);r=ix.get(key)
   if r is None:missing.append(dict(recipe_id=rid,recipe_descriptor_SHA=q['descriptor'],material_id=m,reason='uniform source-score/paid proof pending'));continue
   assert r['source_SHA']==sr['file_sha256'] and r['native_shape']==sr['shape'] and Path(r['source_path']).resolve()==Path(sr['path']).resolve()
   p=O/f'{rid}_{m:03d}.json'
   if p.exists():
    row=J(p);assert row['support_sample_SHA']==prg['support_sample_SHA'] and row['native_SHA']==r['native_SHA'] and row['recipe_descriptor_SHA']==q['descriptor'];out.append(row);continue
   path=Path(r['native_path']);assert path.stat().st_size==r['file_B'] and SHA(path)==r['native_SHA']
   if src is None:src=load_native(sr)
   arr=load_native(dict(path=str(path)));s=score(m,src,arr,r['dtype']=='float32');del arr
   row=dict(recipe_id=rid,recipe_descriptor_SHA=q['descriptor'],material_id=m,source_SHA=r['source_SHA'],native_SHA=r['native_SHA'],support_sample_SHA=prg['support_sample_SHA'],support_source_score=s['mean']['existing_PhysicalTraining_total'],support_components=s['mean'],support_p90=s['p90'],actual_source_support_fraction=prg['actual_source_support_fraction'],patches=s['patches'])
   assert s['patches']==len(prg['positions']);dump(p,row);out.append(row);print('SUPPORT_SCORE',m,rid,row['support_source_score'],flush=True)
  protocol['source_samples'][m]=original_sample
  del src;gc.collect()
 f=O/'actual_source_visible_support_shard.json';dump(f,dict(scope='Frozen visible-support axis using same actual original score formula, not optical acceptance',support_protocol_SHA=SHA(FP),source_definition_parent_SHA=PARENT,uniform_protocol_SHA=SHA(proto),score_table_SHA=SHA(tablepath),actual_catalog_SHA=SHA(CAT),actual_targets=targets,rows=out,missing=missing));print('SHARD',SHA(f),len(out),'missing',len(missing),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--score-table',type=Path);a=p.parse_args()
 if a.freeze:freeze()
 if a.score_table:execute(a.score_table)
if __name__=='__main__':main()
