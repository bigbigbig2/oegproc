from pathlib import Path
import numpy as np,json,hashlib
R=Path(r'D:\oegproc');W=R/'artifacts/tmp_probes/k2_scene_author_family_audit_20261230';S=R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source';C=R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/actual_complete_147_heterogeneous_scene_catalog.json'
def j(p):return json.loads(p.read_text('utf8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
raw=j(W/'actual_author_family_raw_audit.json');native=j(W/'actual_author_native_residual_capacity.json');src={r['id']:r for r in raw['source_rows']};c=j(C);sel=set(c['selected_recipe_ids']);fee={}
for q in c['.candidate_recipes'] if '.candidate_recipes' in c else c['candidate_recipes']:
 if q['id'] in sel:
  for k in q['components']:
   if k['role'].startswith('slot:'):fee['slot'+k['role'].split(':')[1]]=k['B']
cross=[p for p in raw['pairs'] if p['a_active'] and p['b_active'] and p['a_group']!=p['b_group']]
strong=[p for p in cross if p['status']=='ACTUAL_D4_PHASE_ALIGNMENT' and abs(p['corr512'][3])>=.7]
# No double counting of slot85 diffuse pair and already identical raw aliases.
exact=[p for p in strong if p['same_raw_file_SHA']]
ids={p[k] for p in strong for k in ('a','b')};exids={p[k] for p in exact for k in ('a','b')}
out=[dict(a=p['a'],b=p['b'],source_role=p['role'],groups=[p['a_group'],p['b_group']],actual_old_B=[p['a_old_B'],p['b_old_B']],actual_existing_scene_slot_B=[fee.get(p['a']),fee.get(p['b'])],exact_raw_SHA=p['same_raw_file_SHA'],highpass_corr512=p['corr512'][3]) for p in strong]
# True raw source binding identity versus canonical physically converted values.
cases=[('slot67','slot237',12,85),('slot177','slot239',56,85),('slot83','slot119',16,29),('slot229','slot517',79,186),('slot27','slot109',4,25),('slot69','slot239',12,85)]
canon=[]
for x,y,mi,mj in cases:
 a=np.load(S/f'mat_{mi:03}.npy',mmap_mode='r');b=np.load(S/f'mat_{mj:03}.npy',mmap_mode='r')
 if a.shape!=b.shape:
  canon.append(dict(a=x,b=y,materials=[mi,mj],source_shapes=[list(a.shape),list(b.shape)],status='different_native_display_extent_not_exact_canonical'));continue
 H=a.shape[0];mx=np.zeros(9);num=np.zeros(9,'i8');tot=np.zeros(9)
 for i in range(0,H,128):
  d=np.abs(a[i:i+128]-b[i:i+128]);mx=np.maximum(mx,d.max((0,1)));num+=(d!=0).sum((0,1));tot+=d.sum((0,1),dtype='f8')
 canon.append(dict(a=x,b=y,materials=[mi,mj],source_native_shape=list(a.shape),source_file_SHA=[sha(S/f'mat_{i:03}.npy') for i in (mi,mj)],actual_full_canonical_max_abs=mx.tolist(),actual_full_canonical_nonzero_count=num.tolist(),actual_full_canonical_mean_abs=(tot/(a.shape[0]*a.shape[1])).tolist(),scope='Current actual canonical physical SG2MR distinct binding material outputs; field order RGB,NxNy,AO,Rough,Metal,Aux. Same raw source can be tinted or physical-factor changed.' ))
 print('CANONICAL',mi,mj,mx.tolist(),flush=True)
# Exact duplicate theoretical cheap sides counted once via connected component slot fee, no other pair overlap credited.
parent={x:x for x in exids}
def find(x):
 while parent[x]!=x:x=parent[x]
 return x
for p in exact:parent[find(p['b'])]=find(p['a'])
sets={}
for x in exids:sets.setdefault(find(x),[]).append(x)
# Keeping the highest already-paid quality anchor is not an optimization proof, only maximum potential remove other fees (before route changes).
paid_high_anchor_bound=sum(sum(fee[x] for x in s)-max(fee[x] for x in s) for s in sets.values() if all(x in fee for x in s))
old_high_anchor_bound=sum(sum(src[x]['actual_source_slot_old_B'] for x in s)-max(src[x]['actual_source_slot_old_B'] for x in s) for s in sets.values())
summary=dict(status='ACTUAL_RAW_AUTHOR_FAMILY_DIRECT_SHARE_SCOPE_AND_CANONICAL_CHECK',raw_audit_SHA=sha(W/'actual_author_family_raw_audit.json'),native_residual_SHA=sha(W/'actual_author_native_residual_capacity.json'),actual_active_named_family_source_count=sum(r['active'] for r in src.values()),actual_unused_named_family_source_count=sum(not r['active'] for r in src.values()),actual_active_family_unique_old_B=raw['actual_active_family_unique_old_B'],actual_cross_group_pairs=len(cross),actual_cross_group_nonconstant_pairs=sum(p['status']=='ACTUAL_D4_PHASE_ALIGNMENT' for p in cross),actual_cross_group_strong_highpass_pairs=out,actual_strong_cross_group_nonduplicated_old_slot_B=sum(src[x]['actual_source_slot_old_B'] for x in ids),actual_strong_cross_group_nonduplicated_current_original_scene_slot_B=sum(fee[x] for x in ids if x in fee),actual_exact_raw_duplicate_old_slot_B=sum(src[x]['actual_source_slot_old_B'] for x in exids),actual_exact_raw_duplicate_current_original_scene_slot_B=sum(fee[x] for x in exids if x in fee),actual_exact_raw_duplicate_remove_cheap_side_old_B_upper=old_high_anchor_bound,actual_exact_raw_duplicate_remove_cheap_side_current_original_scene_B_upper=paid_high_anchor_bound,actual_current_source_family_fee_reference_scope='Original actual complete scene catalog selected route slot components available, NOT new frozen selection secrets; differing per-slot encoders/factors mean no observed savings claimed.',actual_canonical_crosschecks=canon,actual_metal_active_normal_old_unique_B=src['slot229']['actual_source_slot_old_B']+src['slot517']['actual_source_slot_old_B'],actual_metal_active_normal_current_original_scene_B=fee['slot229']+fee['slot517'],stop_reason='Direct author spatial sharing on distinct active slots limited to small exact duplicates and tiny tint variants; true same group metal normal signal, actual fixed raw numeric joint fee still comparable to original selected paid normal total, no large-scene direct savings. Unused high-fee clean variant must be paid; native anchor+residual generally 1.0-2.03x direct target. This is instead causal paired observations for offline program inversion.',recommended_next='Use true same-folder clean/variant author pairs as joint inverse procedural supervision, not decoder side info: identify shared geometry graph from raw DDNA invariants, fit author diffuse tint/overlay and physical wear branches with actual multiple paired observations. Test heldout author variant generated by shared program from low-dimensional paid parameters after hiding a true branch, then evaluate distinct active family materials with real complete paid packages and independent physical near/changed light. Prior fixed-template and unconstrained CGP failures remain; original DiffMat/MATch and Hu 2022 SVBRDF-Proceduralization original physically layered matting/noise optimization are appropriate only as original executable components. No arbitrary source graph guessed from a single image, no free raw anchor or non-source evaluation signals. At this stage no claim that common graph or low-rate exists across distinct active phases.')
dump(W/'actual_author_family_final_scope.json',summary);print('SCOPE',sha(W/'actual_author_family_final_scope.json'),{k:v for k,v in summary.items() if k.startswith('actual_strong') or k.startswith('actual_exact_raw_duplicate') or k.startswith('actual_cross_group') and not isinstance(v,list)},flush=True)
