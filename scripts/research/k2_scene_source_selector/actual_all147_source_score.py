"""All actual scene M0 source-only candidate costs and ranking. No independent evaluation.
Reuse exact frozen physical training/objective, fixed native source sampling, and prior actual native file receipts.
"""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time,zlib,struct,collections,ctypes,gc
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
ROOT=Path(__file__).resolve().parents[3];T=ROOT/'artifacts/tmp_probes'; W=T/'k2_scene_source_selector_full147_20261230';W.mkdir(exist_ok=True)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(ROOT/'src'));from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
torch.set_num_threads(2);torch.set_num_interop_threads(1)
SHA=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
J=lambda p:json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,d):
 p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False),'utf8');os.replace(q,p)
def get_def(p,n):
 src=p.read_text('utf-8-sig');cls=next(i for i in ast.parse(src).body if isinstance(i,(ast.ClassDef,ast.FunctionDef)) and i.name==n);exec(compile(ast.Module(body=[cls],type_ignores=[]),str(p),'exec'),globals());return hashlib.sha256(ast.get_source_segment(src,cls).encode()).hexdigest()
phy=ROOT/'scripts/research/k2_hierarchical_tokens/train.py';phsha=get_def(phy,'PhysicalTraining');old=ROOT/'scripts/research/k2_scene_source_selector/actual_source_candidate_ranking.py';tensorsha=get_def(old,'tensor');assert SHA(old)=='a6394215595738687cbe6fb7446755766be50d7fc360885e511a970858e88d1f'
comp=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py';HEAD=struct.Struct('<8sHIIQI');ENTRY=struct.Struct('<32sQQI');MAGIC=b'OEGHSC01';VERSION=1;bundleclasssha=get_def(comp,'IndependentBundle')
B=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair';PAIR=B/'actual_all254_native_pair_routes.json';PACK=B/'actual_rgb_repaired_full147_scene.oegsc';pair=J(PAIR);assert SHA(PAIR)=='e87919cb0d490ce4681c3c86a549444bb9db77396c71ead0ad30ad03e3068c73';assert SHA(PACK)==pair['actual_scene_pack_sha256'] and PACK.stat().st_size==pair['actual_scene_pack_B'];bundle=IndependentBundle(PACK);pr={r['material']:r for r in pair['rows']};assert len(pr)==254
C=T/'k2_heterogeneous_scene_compiler_20261230';catalogp=C/'actual_complete_147_heterogeneous_scene_catalog.json';catalog=J(catalogp);candidates={r['id']:r for r in catalog['candidate_recipes']};assert len(candidates)==162
ledgerp=T/'k2_scene_specialized_compiler_20261229/actual_scene_specialization_source_ledger.json';ledger=J(ledgerp);lg={r['group_id']:r for r in ledger['old_scene_groups_by_fee']};assert len(lg)==147
counts=collections.Counter(c['sha256'] for r in bundle.metadata['recipes'] for c in r['components']);binding=bundle.metadata['binding_sha'];assert len(bundle.blob(binding))==bundle.blobs[binding][1]
oldrec=ROOT/'scripts/research/k2_scene_source_selector/actual_source_candidate_ranking_receipt.json';assert SHA(oldrec)=='a18a2c6259f1e2a18db7b2dc17799575ba9474a9e1d5334f1de6bf8b97b65e57';prior=J(oldrec);oldrows={(r['material'],r['label']):r for r in prior['rows']}
source_rec=Path(pair['actual_source_only_directory']['path']);assert SHA(source_rec)==pair['actual_source_only_directory']['sha256'];candidate_rec=Path(pair['actual_candidate_only_directory']['path']);assert SHA(candidate_rec)==pair['actual_candidate_only_directory']['sha256']
# Receiver cache files only reused if actual verified prior SHA receipt newer than immutable file and exact size. No 49GB full replay; hash any metadata change or unproven mtime.
checks={}
def verified(desc,receipt):
 p=Path(desc['path']);s=p.stat();assert s.st_size==desc['file_B'];t=Path(receipt).stat().st_mtime_ns
 key=str(p);same=s.st_mtime_ns<=t
 if not same:assert SHA(p)==desc['file_sha256']
 checks[key]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,expected_sha=desc['file_sha256'],receipt_mtime_ns=t,verification='reuse previously verified SHA plus size/mtime' if same else 'actual new full SHA');return p
for mi,r in pr.items():
 verified(r['source_reference'],source_rec);verified(r['candidate'],candidate_rec)
# Freeze all uniform source windows (no candidate/evaluator-dependent selection). <=128 native square, no scaling; small64 uses full tile once.
def points(shape):
 h,w,_=shape;p=min(128,h,w);assert p%32==0;v=[]
 for i in range(4):
  for j in range(4):
   y=max(0,min(h-p,((i*h//4+(i+1)*h//4-p)//2)//p*p));x=max(0,min(w-p,((j*w//4+(j+1)*w//4-p)//2)//p*p));v.append([y,x])
 return p,[list(t) for t in sorted(set(map(tuple,v)))]
protocol=dict(scope='All actual scene material source-only scores, original fixed 4x4 native128 lattice; small material full native64, duplicate coordinates collapsed; original uniform definition preserved on >=512 dimensions. MASK actual cutoff, OPAQUE opacity1, BLEND all alpha; no independent views/labels.',physical_training_SHA=SHA(phy),physical_training_class_SHA=phsha,source_tensor_definition_SHA=tensorsha,original_ranker_SHA=SHA(old),angles_radians=[0.,math.pi/2],pair_SHA=SHA(PAIR),pack_SHA=SHA(PACK),catalog_SHA=SHA(catalogp),source_ledger_SHA=SHA(ledgerp),source_dir_receipt_SHA=SHA(source_rec),candidate_dir_receipt_SHA=SHA(candidate_rec),source_samples={},native_verified_files=checks)
for mi,r in pr.items():
 p,xy=points(r['native_shape']);sr=r['source_reference'];protocol['source_samples'][mi]=dict(native_shape=r['native_shape'],patch=p,positions=xy,alpha_mode=sr['alpha_mode'],cutoff=sr['original_alpha_cutoff'])
proto=W/'preregistered.json';
if proto.exists():assert J(proto)==json.loads(json.dumps(protocol)),'frozen protocol mismatch'
else:dump(proto,protocol)
print('FROZEN',SHA(proto),'actual files',len(checks),flush=True)
# Load NPZ each full material only once, mapped NPY for the typical route; no resizing or quantization.
def load_native(desc):
 p=Path(desc['path']);a=np.load(p,mmap_mode='r')
 if p.suffix=='.npz':
  with a as f:
   assert set(f.files)=={'albedo','nx','ny','ao','rough','metal','aux'};keys=['albedo','nx','ny','ao','rough','metal','aux'];out={k:f[k] for k in keys}
  return out
 return a

def crop(a,y,x,p):
 if isinstance(a,dict):return np.concatenate((a['albedo'][y:y+p,x:x+p],*[a[k][y:y+p,x:x+p,None] for k in ['nx','ny','ao','rough','metal','aux']]),axis=-1)
 return a[y:y+p,x:x+p]
loss=PhysicalTraining().eval()
def score(mid,src,arr,is_float):
 m=protocol['source_samples'][mid];P=m['patch'];ms=[];ang=protocol['angles_radians']
 with torch.inference_mode():
  for y,x in m['positions']:
   aa,ar=tensor(crop(src,y,x,P),m['alpha_mode'],m['cutoff'],True);bb,br=tensor(crop(arr,y,x,P),m['alpha_mode'],m['cutoff'],is_float);v={}
   for a in ang:
    loss.lights(a);tot,pred,target,stats=loss(bb,aa);rec={**stats,'existing_PhysicalTraining_total':float(tot)}
    for j,tag in [(0,'ordinary'),(3,'grazing')]:
     pp=pred[:,j:j+3];tt=target[:,j:j+3];rec[tag+'_coarse_render_L1']=sum(float((F.avg_pool2d(pp,k)-F.avg_pool2d(tt,k)).abs().mean()) for k in (4,16))/2;rec[tag+'_local_render_std_L1']=sum(float(((F.avg_pool2d(pp.square(),k)-F.avg_pool2d(pp,k).square()).clamp_min(1e-6).sqrt()-(F.avg_pool2d(tt.square(),k)-F.avg_pool2d(tt,k).square()).clamp_min(1e-6).sqrt()).abs().mean()) for k in (8,32))/2
    for k,val in rec.items():v[k]=v.get(k,0.)+val/len(ang)
   v['raw_aux_L1_diag']=float(np.abs(ar-br).mean());v['cutoff_support_difference_diag']=float(((ar>=m['cutoff'])!=(br>=m['cutoff'])).mean()) if m['alpha_mode']=='MASK' else 0.;ms.append(v)
 return {'patches':len(ms),'mean':{k:float(np.mean([s[k] for s in ms])) for k in ms[0]},'p90':{k:float(np.quantile([s[k] for s in ms],.9)) for k in ms[0]}}

def recipe_cost(r,pack=None):
 p=[{k:c[k] for k in ('role','sha256','B')} for c in r['components']];
 if pack:
  for c in p:assert len(pack.blob(c['sha256']))==c['B']
 else:
  for c,a in zip(p,r['components']):assert SHA(a['path'])==c['sha256'] and Path(a['path']).stat().st_size==c['B']
 return p
out=W/'material_rows';out.mkdir(exist_ok=True);rows=[];start=time.perf_counter()
for i,mid in enumerate(sorted(pr)):
 r=pr[mid];sr=r['source_reference'];cr=r['candidate'];q=bundle.routes[mid];label='scene:'+q['id'];p=out/f'mat_{mid:03d}.json';component={c['role']:c['sha256'] for c in recipe_cost(q,bundle)};assert component==cr['component_sha256']
 if p.exists():
  row=J(p);assert row['preregistration_SHA']==SHA(proto) and row['source_SHA']==sr['file_sha256'] and row['native_SHA']==cr['file_sha256'] and row['recipe']==q['id']
 else:
  if (mid,label) in oldrows:
   orow=oldrows[mid,label];assert orow['source_native_file_SHA']==sr['file_sha256'] and orow['native_file_SHA']==cr['file_sha256'] and orow['strata']['uniform']['patches']==len(protocol['source_samples'][mid]['positions']);sc=orow['strata']['uniform'];reuse=True;active=orow['strata'].get('active_support')
  else:
   src=load_native(sr);arr=load_native(cr);sc=score(mid,src,arr,cr['dtype']=='float32');reuse=False;active=None;del src,arr;gc.collect()
  row=dict(preregistration_SHA=SHA(proto),material=mid,recipe=q['id'],source_SHA=sr['file_sha256'],native_SHA=cr['file_sha256'],actual_scene_pack_SHA=pair['actual_scene_pack_sha256'],component_SHA=component,texels=r['native_shape'][0]*r['native_shape'][1],shape=r['native_shape'],uniform=sc,active_support_additional_noncomparable=active,reused_exact_prior_source_score=reuse,source_cache_check=checks[sr['path']],candidate_cache_check=checks[cr['path']]);dump(p,row)
 rows.append(row)
 if (i+1)%10==0 or i==253:print('MATERIALS',i+1,'/254',round(time.perf_counter()-start,1),flush=True)
assert len(rows)==254

def aggregate(q,rr,parts):
 assert sorted(r['material'] for r in rr)==sorted(q['materials']);tx=sum(r['texels'] for r in rr);assert tx==sum(lg[g]['actual_logical_native_texels'] for g in q['groups']);metrics={k:sum(r['uniform']['mean'][k]*r['texels'] for r in rr)/tx for k in rr[0]['uniform']['mean']};return dict(recipe=q['id'],decoder=q['decoder'],groups=q['groups'],materials=q['materials'],logical_texels=tx,source_score=metrics['existing_PhysicalTraining_total'],source_score_components=metrics,components=parts,actual_payload_union_B=sum({c['sha256']:c['B'] for c in parts}.values()),source_native_SHA_by_material={str(r['material']):r['source_SHA'] for r in rr},decoded_native_SHA_by_material={str(r['material']):r['native_SHA'] for r in rr},all_materials_source_scored=True,assessment='SOURCE_TRAINING_PREFERENCE_ONLY')
current=[]
for q in bundle.metadata['recipes']:
 rr=[r for r in rows if r['recipe']==q['id']];current.append(aggregate(q,rr,recipe_cost(q,bundle)))
assert len(current)==147 and sum(q['logical_texels'] for q in current)==1050988544
# Current exact corrected scene IDs override the pre-RGB catalog's same-ID payloads. Old six changed recipes are separate alternatives only with independent exact caches.
summary=dict(scope='Actual complete source-only uniform M0 ranking; all 147 current recipe groups, all254 consumers. Native prior SHA reuse only if file size/mtime consistent. No final visual/PBR certification.',preregistration_SHA=SHA(proto),scene_pack_SHA=pair['actual_scene_pack_sha256'],source_uniform_score=sum(q['source_score']*q['logical_texels'] for q in current)/1050988544,actual_materials=254,actual_groups=147,actual_scene_B=bundle.size,actual_binding_B=len(bundle.blob(binding)),actual_scene_metadata_header_directory_B=bundle.prefix,rows=current,material_rows=rows,elapsed_s=time.perf_counter()-start);dump(W/'actual_all147_source_score_table.json',summary);print('COMPLETE CURRENT 147',SHA(W/'actual_all147_source_score_table.json'),summary['source_uniform_score'],flush=True)
