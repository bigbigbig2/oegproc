"""Assemble exact descriptor-keyed source-score table from completed checkpoints only.
Do not use independent evaluation; never fill missing rows by cost, old label or other descriptor.
"""
from pathlib import Path
import hashlib,json,struct,zlib,collections,os,sys
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_source_selector_full147_20261230';D=W/'material_rows';A=W/'alternate_scored'
SHA=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest();J=lambda p:json.loads(Path(p).read_text('utf-8-sig'));JB=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8');H=lambda b:hashlib.sha256(b).hexdigest()
P=W/'preregistered.json'; frozen_SHA=SHA(P); assert frozen_SHA=='08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad';p=J(P);old='a79f5febf734baa56c102556828933ad43568e595cc6d5158953b93e74d56b27';protocol_id='physical_training_uniform_native_v1_20261230'
CP=T/'k2_heterogeneous_scene_compiler_20261230/actual_complete_147_heterogeneous_scene_catalog.json';oldcat=J(CP);N=T/'k2_scene_dominance_repair_20261230/actual_scene_candidate_recipe_directory.json';newcat=J(N)
PACK=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc';assert SHA(PACK)==p['pack_SHA'];head=struct.Struct('<8sHIIQI');entry=struct.Struct('<32sQQI')
with PACK.open('rb') as f:
 mg,v,nb,nr,nm,crc=head.unpack(f.read(head.size));d=f.read(nb*entry.size);b=f.read(nm);assert zlib.crc32(d+b)==crc;actual=json.loads(b)
PP=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_all254_native_pair_routes.json';assert SHA(PP)==p['pair_SHA'];pr={r['material']:r for r in J(PP)['rows']}
def meta(q):return {k:q[k] for k in ('id','decoder','groups','materials','slots')}|{'components':[{k:c[k] for k in ('role','sha256','B')} for c in q['components']]}
current={q['id']:q for q in actual['recipes']};catalog={q['id']:meta(q) for q in oldcat['candidate_recipes']};catalog.update(current);catalog.update({q['id']:meta(q) for q in newcat['candidate_recipes']});assert len(catalog)==164
# Add actual new independent source-score shards only if exact descriptor matches new paid directory.
extra_dirs=[(T/'k2_scene_alpha_census_20261230/actual_scene_candidate_recipe_directory.json','candidate_recipes',T/'k2_scene_alpha_census_20261230/actual_source_scored_shard.json'),(T/'k2_scene_mask_sparse_atlas_20261230/actual_new_candidate_recipes_cold_v2.json','actual_alternatives',T/'k2_scene_mask_sparse_atlas_20261230/actual_source_scored_shard_cold_v2.json')]
expanded_native={};external={};newrows={q['id']:q for q in newcat['candidate_recipes']}
for d,key,sh in extra_dirs:
 if not d.exists():continue
 for q in J(d)[key]:newrows[q['id']]=q;catalog[q['id']]=meta(q)
 if sh.exists():
  zz=J(sh);assert zz.get('source_protocol_SHA',zz.get('protocol_SHA'))==frozen_SHA
  for r in zz['rows']:
   rid=r.get('recipe_id',r.get('recipe'));mi=r.get('material_id',r.get('material'));external[(rid,mi)]=r

def alternate_native(rid,mi):
 if rid in newrows:
  q=newrows[rid]
  if 'actual_independent_native_materials' in q:
   a=next(v for v in q['actual_independent_native_materials'] if v['mi']==mi);return a['native_path'],'uint8',a['file_sha256'],a.get('actual_native_u8_SHA')
  else:
   pp=q['actual_native_paths'][str(mi)];return pp,'uint8',None,None
 if rid.startswith('A-group-'):
  a=J(W/'alternate_A_native'/f'mat_{mi:03d}.json');return a['path'],a['dtype'],a['file_sha256'],a['native_code_sha256']
 if rid=='B-shared-formation-six':
  a=next(v for v in J(T/'k2_scene_symbolic_program_20261229/actual_joint6_native_receipt.json')['actual_rows'] if v['material']==mi and v['arm']=='shared');return a['actual_native_path'],'float32',a['actual_native_sha'],None
 if rid=='C-buxus-explicit-shape':
  p=T/'k2_scene_specialized_compiler_20261229/actual_composite_buxus';return str(p/'native_composite_u8.npy'),'uint8',None,J(p/'decode_receipt.json')['actual_native_array_sha']
 if rid=='D-buxus-native-selective-high-budget':
  p=T/'k2_scene_specialized_compiler_20261229/actual_adaptive_buxus_highbudget';a=J(p/'decode_receipt.json');return str(p/'native_u8.npy'),'uint8',a['actual_native_npy_SHA'],a['actual_native_u8_SHA']
 if rid=='E-brick-alias-residual':
  a=next(v for v in next(z for z in J(T/'k2_scene_adaptive_native_normal_20261229/actual_group_independent_native_receipt.json')['actual_arms'] if z['arm']=='residual')['actual_aliases'] if v['material']==mi);return a['actual_full_native_path'],'float32',a['actual_full_native_SHA'],None
 a=J(A/f'{rid}_{mi:03d}_native_receipt.json');return a['path'],a['dtype'],a['file_sha256'],a.get('native_code_sha256')
maskp=W/'actual_frozen_source_mask_support_diagnostic.json'; maskdiag=J(maskp) if maskp.exists() else {'rows':{}};assert not maskdiag['rows'] or maskdiag['source_protocol_SHA']==frozen_SHA
rows=[];missing=[]
for rid,q in sorted(catalog.items()):
 desc=H(JB(q));component={c['role']:c['sha256'] for c in q['components']}
 for mi in sorted(q['materials']):
  if rid in current:f=D/f'mat_{mi:03d}.json'
  else:f=A/f'{rid}_{mi:03d}.json'
  external_row=external.get((rid,mi))
  if not f.exists() and external_row is None:missing.append(dict(recipe_id=rid,recipe_descriptor_SHA=desc,material_id=mi,reason='actual source score/native checkpoint not available; selector must not admit'));continue
  if external_row is not None:
   e=external_row
   if e.get('recipe_descriptor_SHA')!=desc:missing.append(dict(recipe_id=rid,recipe_descriptor_SHA=desc,material_id=mi,reason='external shard exact descriptor not yet current'));continue
   m=e if 'uniform' in e else dict(material=e['material_id'],recipe=e['recipe_id'],component_SHA=e['component_role_SHA'],preregistration_SHA=frozen_SHA,recipe_descriptor_SHA=desc,source_SHA=e['source_SHA'],native_SHA=e['native_SHA'],shape=e['native_shape'],uniform=dict(patches=e['actual_source_native_patches'],mean=e['uniform_components'],p90=e['uniform_p90']))
  else:m=J(f)
  assert m['material']==mi and m['recipe']==rid and m['component_SHA']==component and m['preregistration_SHA']==frozen_SHA
  assert m['source_SHA']==pr[mi]['source_reference']['file_sha256'] and m['shape']==pr[mi]['native_shape']
  if rid in current: assert m['native_SHA']==pr[mi]['candidate']['file_sha256']
  else:assert m['recipe_descriptor_SHA']==desc
  s=m['uniform'];row=dict(recipe_id=rid,recipe_descriptor_SHA=desc,material_id=mi,source_SHA=m['source_SHA'],native_SHA=m['native_SHA'],component_SHA_set=sorted(set(component.values())),component_role_SHA=component,native_shape=m['shape'],uniform_source_score=s['mean']['existing_PhysicalTraining_total'],uniform_components=s['mean'],uniform_p90=s['p90'],actual_source_native_patches=s['patches'],actual_checkpoint_SHA=SHA(f) if f.exists() else H(JB(external_row)),source_score_assessment='SOURCE_TRAINING_PREFERENCE_ONLY',actual_extra_active_support_noncomparable=m.get('active_support_additional_noncomparable'))
  # Cost components are exact descriptor bytes; share once across a chosen cover in actual scene MILP.
  row['component_byte_ledger']=q['components'];sr=pr[mi]['source_reference'];row['source_path']=sr['path'];row['source_dtype']=sr['dtype'];row['source_file_B']=sr['file_B']
  if rid in current:
   cr=pr[mi]['candidate'];row['native_path']=cr['path'];row['dtype']=cr['dtype'];row['file_B']=cr['file_B'];row['decoded_array_SHA']=cr.get('native_code_sha256')
  else:
   npth,dt,expect,code=alternate_native(rid,mi);assert expect is None or expect==m['native_SHA'];row['native_path']=npth;row['dtype']=dt;row['file_B']=Path(npth).stat().st_size;row['decoded_array_SHA']=m.get('decoded_array_SHA',code) or code
   if external_row and external_row.get('native_path'):assert row['native_path']==external_row['native_path']
  row['source_alpha_sample_diagnostic']=maskdiag['rows'].get(str(mi));rows.append(row)
actual_completed=collections.Counter(r['recipe_id'] for r in rows);complete=[k for k,q in catalog.items() if actual_completed[k]==len(q['materials'])];assert set(complete)<=set(catalog)
rec=dict(scope='Source-only actual M0 preference table. Frozen uniform same original physical training formula, per-source dimensions clamp small materials without resizing. Source-only fit cost, no independent visual scores or approval. Exact descriptor+component byte identities and source/candidate file SHA required. No guessed missing values.',source_protocol_id=protocol_id,source_protocol_SHA=frozen_SHA,source_definition_parent_SHA=old,actual_current_scene_pack_SHA=p['pack_SHA'],actual_catalog_recipes=len(catalog),actual_completed_recipe_count=len(complete),actual_complete_recipe_ids=sorted(complete),actual_complete_current_recipe_count=len(set(current)&set(complete)),actual_current_material_rows=sum(r['recipe_id'] in current for r in rows),actual_complete_current_scene=all(k in complete for k in current),actual_complete_table=not missing,actual_source_alpha_sample_diagnostic_SHA=SHA(maskp) if maskp.exists() else None,rows=rows,missing=missing)
f=W/('actual_scene_candidate_source_score_table.json' if not missing else 'actual_scene_candidate_source_score_table_partial.json');tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2,allow_nan=False),'utf8');os.replace(tmp,f);print('SOURCE_TABLE',f.name,SHA(f),'rows',len(rows),'complete recipes',len(complete),'missing material rows',len(missing),flush=True)
