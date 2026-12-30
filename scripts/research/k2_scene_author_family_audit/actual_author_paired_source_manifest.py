from pathlib import Path
import numpy as np,json,hashlib,re,collections,sys,ctypes,os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
from PIL import Image
from scipy import ndimage
import cv2
R=Path(r'D:\oegproc');D=R/'datasets/bistro';W=R/'artifacts/tmp_probes/k2_scene_author_family_audit_20261230'
cv2.setNumThreads(2);ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(p.read_text('utf8'))
def dump(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
raw=j(W/'actual_author_family_raw_audit.json');idx={x['id']:x for x in raw['source_rows']};final=j(W/'actual_author_family_final_scope.json')
# Verify actual earlier audited complete scene package, not new frozen source-only selection or independent render result.
P=R/'artifacts/tmp_probes/k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc'
assert P.stat().st_size==9074724 and sha(P)=='2473862b3a1625edc7db308a69e3c2ed1f671de940c5dbcc289910af5c3dd86e';pack=Bundle(P);paid={}
for q in pack.metadata['recipes']:
 for c in q['components']:
  if c['role'].startswith('slot:'):
   paid['slot'+c['role'].split(':')[1]]=c
r=[]
for p in final['actual_strong_cross_group_nonduplicated_current_original_scene_slot_B'],:pass
for k in raw['pairs']:
 if k['a_active'] and k['b_active'] and k['a_group']!=k['b_group'] and k['same_raw_file_SHA']:
  a,b=paid[k['a']],paid[k['b']];pack.verify_blob(a['sha256']);pack.verify_blob(b['sha256'])
  r.append(dict(a=k['a'],b=k['b'],groups=[k['a_group'],k['b_group']],exact_raw_DDS=True,actual_paid_slots=[a,b],actual_prior_scene_blob_already_exactly_shared=a['sha256']==b['sha256'],different_already_paid_codec_payload_sizes=[a['B'],b['B']],optimistic_remove_cheap_side_B=min(a['B'],b['B'])))
ledger=j(R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/actual_full_assessed_quality_scope_ledger_u8.json')
gs={x['group'] for x in idx.values() if x['active']};total=sum(q['actual_private_component_B_no_shared_code_or_model'] for q in ledger['rows'] if q['group'] in gs);coverage=dict(actual_prior_complete_scene_sha=sha(P),actual_prior_complete_scene_B=P.stat().st_size,actual_touched_closed_groups=len(gs),actual_touched_all_private_component_B=total,actual_touched_group_old_unique_B=sum(q['old_unique_B'] for q in ledger['rows'] if q['group'] in gs),scope='Upper opportunity measure for named family closure groups; not savings, includes unrelated fields/consumers within groups, shared runtime omitted here, no double-count individual slots.')
dump(W/'actual_prior_scene_exact_raw_duplicate_component_audit.json',dict(status='ACTUAL_PAID_ORIGINAL_SCENE_SLOT_COMPONENTS',exact_raw_duplicate_pairs=r,actual_prior_scene_coverage=coverage,actual_optimistic_remove_cheap_side_B=sum(x['optimistic_remove_cheap_side_B'] for x in r if not x['actual_prior_scene_blob_already_exactly_shared']),scope='Audited actual original RGB-repaired full scene byte stream only, not current frozen source-quality selection. Component hashes verify exact paid scene payload. Different encoding quality/rate can prevent dedup without re-encoding; no savings claimed.'))
print('ORIGINAL ACTUAL PACK DEDUP',r,coverage,flush=True)
# Source-only material provenance pairs, fixed author sibling convention; no scene evaluation split.
groups=collections.defaultdict(dict)
for a in idx.values():
 if a['family'] not in ('brick','pavement'):continue
 p=Path(a['uri']);s=p.stem.lower();m=re.match(r'(.+)_(ddna|diff|spec)$',s)
 if not m:continue
 root,kind=m.groups();variant='b' if re.search(r'[_]?b$',root) else 'a';base=re.sub(r'[_]?b$','',root);key=(a['family'],p.parent.as_posix(),base)
 groups[key].setdefault(variant,{})[kind]=a
entries=[]
def arr(a,side,role):
 assert sha(Path(a['path']))==a['source_file_SHA']
 with Image.open(a['path']) as im:
  z=np.asarray(im.convert('RGBA').resize((side,side),Image.Resampling.BOX)).astype('f4')
 return z[:,:,:2] if role=='ddna' else z[:,:,:3]
def aff(a,b):
 x=a[::8,::8].reshape(-1,a.shape[2]);y=b[::8,::8].reshape(-1,b.shape[2]);co=[]
 for k in range(a.shape[2]):
  if x[:,k].std()<1e-7:co.append([0,float(y[:,k].mean())])
  else:co.append(np.linalg.lstsq(np.stack([x[:,k],np.ones(len(x),np.float32)],1),y[:,k],rcond=None)[0].tolist())
 p=np.asarray(co,np.float32);res=b-np.clip(a*p[:,0]+p[:,1],0,255)
 v=np.sum((b-b.mean((0,1)))**2,axis=(0,1),dtype='f8');r=1-np.sum(res**2,axis=(0,1),dtype='f8')/np.maximum(v,1e-8)
 return p,res,r
def corr(a,b):
 a=a.ravel().astype('f4');b=b.ravel().astype('f4');a-=a.mean();b-=b.mean();t=float(np.linalg.norm(a)*np.linalg.norm(b));return float(np.dot(a,b)/t) if t>1e-6 else 0.
for (family,folder,base),q in groups.items():
 if set(q)!= {'a','b'}:continue
 # Raw original paths are fixed, explicit unused context not decoder data.
 srcs={v:{k:{x:z[x] for x in ('id','path','uri','active','slot','group','actual_native_wh','source_file_SHA','actual_source_slot_old_B')} for k,z in d.items()} for v,d in q.items()}
 side=min(2048,*[min(z['actual_native_wh']) for d in q.values() for z in d.values()])
 rec={};diffs={}
 for role in ('ddna','diff'):
  if role not in q['a'] or role not in q['b']:continue
  a=arr(q['a'][role],side,role);b=arr(q['b'][role],side,role);p,e,r2=aff(a,b);m=np.linalg.norm(e,axis=-1);diffs[role]=m
  xf=np.linalg.norm(a-127.5,axis=-1) if role=='ddna' else a@np.array([.2126,.7152,.0722],np.float32)
  yf=np.linalg.norm(b-127.5,axis=-1) if role=='ddna' else b@np.array([.2126,.7152,.0722],np.float32)
  lo=lambda z:ndimage.gaussian_filter(z,4,mode='wrap');hi=lambda z:z-ndimage.gaussian_filter(z,1.5,mode='wrap')
  rec[role]=dict(actual_source_only_common_scale=[side,side],same_source_DDS_file_SHA=q['a'][role]['source_file_SHA']==q['b'][role]['source_file_SHA'],actual_common_scale_raw_exact_equal_fraction=float(np.all(a==b,axis=2).mean()),actual_continuous_base_corr_low=corr(lo(xf),lo(yf)),actual_continuous_base_corr_high=corr(hi(xf),hi(yf)),actual_color_or_XY_affine_params=p.tolist(),actual_affine_explained_R2=r2.tolist(),actual_residual_magnitude_mean=float(m.mean()),actual_residual_magnitude_gt5_fraction=float((m>5).mean()),actual_residual_magnitude_gt20_fraction=float((m>20).mean()),actual_residual_top10pct_energy_fraction=float(np.sum(np.sort(m.ravel())[-max(1,m.size//10):]**2,dtype='f8')/max(1e-8,np.sum(m**2,dtype='f8'))))
 rel=None
 if set(diffs)=={'ddna','diff'}:
  rel=dict(actual_source_normal_color_layer_residual_magnitude_corr=corr(diffs['ddna'],diffs['diff']),normal_pressure_change_fraction=float((diffs['ddna']>5).mean()),color_layer_change_fraction=float((diffs['diff']>5).mean()),overlap_fraction=float(((diffs['ddna']>5)&(diffs['diff']>5)).mean()),scope='Descriptive source-only apparent layer support; not a visual threshold or exact authored mask. Equal normal can coexist with distinct tint/dirt color branches.')
 entries.append(dict(family=family,folder=folder,author_base_stem=base,actual_pair_raw_srcs=srcs,actual_source_only_relation=rec,actual_cross_field_variant_residual_relation=rel,scope='Paired author source observations solely for offline graph fitting. No decoder access to unused source; all actual future shared base programs/parameters/weights/residuals must be paid. Same filename family not proof of original graph.'))
 print('AUTHOR_PAIR',base,side,{k:[round(v['actual_continuous_base_corr_low'],4),round(v['actual_continuous_base_corr_high'],4),round(v['actual_residual_magnitude_gt5_fraction'],4)] for k,v in rec.items()},rel,flush=True)
dump(W/'actual_author_paired_source_training_manifest.json',dict(status='ACTUAL_AUTHOR_PAIRED_SOURCE_ONLY_SUPERVISION_MANIFEST',raw_audit_SHA=sha(W/'actual_author_family_raw_audit.json'),actual_native_residual_capacity_SHA=sha(W/'actual_author_native_residual_capacity.json'),actual_entries=entries,scope='True author sibling filenames and actual source hashes/dimensions/closure fees; source-only paid/unused author pairs, no final eval views/labels and no automatic visual approval. Raw exact whole native comparisons in other receipt, here common 2048/less physical structure and color-layer diagnostics. Original author sources are all inputs to offline research, not free decoder data. Distinct active high-cost source slots across author family require separate program instances and fully paid private information.',recommended_joint_program='Shared base structure graph inferred with original DiffMat/MATch graph execution and multi-observation inverse optimization conditioned on true normal invariants and appearance branch difference; original Hu 2022 proceduralization material-layer mask/physical factor modules only if original executable source and genuine paid masks. Nonlinear SG2MR applied only after raw reconstructed fields. Freeze scene source-only multi-observation split by original author family/variant, hide one authored layer for source capacity/fitting qualification; compare single observation vs paired joint inversion, then apply to real distinct active sources at actual scene-average budget, independent full physical visualization. No assumption phase sharing/direct compression.'))
print('TRAINING_MANIFEST',len(entries),sha(W/'actual_author_paired_source_training_manifest.json'),flush=True)
