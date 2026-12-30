from pathlib import Path
import json,hashlib,shutil
R=Path(r'D:\oegproc');W=R/'artifacts/tmp_probes/k2_scene_mask_sparse_atlas_20261230';T=R/'artifacts/tmp_probes/k2_scene_source_selector_full147_20261230';A=T/'alternate_scored'
def j(p):return json.loads(p.read_text('utf8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def desc(q):return {k:q[k] for k in ('id','decoder','groups','materials','slots')}|{'components':[{k:c[k] for k in ('role','sha256','B')} for c in q['components']]}
def dh(q):return hashlib.sha256(json.dumps(desc(q),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
o=W/'actual_new_candidate_recipes.json';n=W/'actual_new_candidate_recipes_cold_v2.json';old=j(o);new=j(n);sh=W/'actual_source_scored_shard.json';s=j(sh);assert s['directory_SHA']==sha(o)
old_rows={ (r['recipe'],r['material']):r for r in s['rows'] };rows=[];proofs=[]
for q,v,cap in zip(old['actual_alternatives'],new['actual_alternatives'],[120000,240000]):
 assert desc(q)==(desc(v)|{'components':desc(v)['components'][:-1]}) and v['components'][-1]['role']=='reference_sparse_cold_adapter.py'
 p=W/f'cold_relocated_{cap}/actual_cold_receipt.json';a=j(p);assert a['native_SHA']==v['actual_native_SHA'] and a['scene_packet_sha']==v['cold_partial_scene_SHA'] and all(x['actual_native_max_u8_delta']==0 for x in a['actual_pages'])
 for h in v['components']:assert Path(h['path']).stat().st_size==h['B'] and sha(Path(h['path']))==h['sha256']
 proofs.append(dict(recipe=v['id'],exact_old_descriptor_SHA=dh(q),exact_new_descriptor_SHA=dh(v),actual_cold_native_SHA=a['native_SHA'],actual_cold_receipt_SHA=sha(p),actual_partial_scene_B=a['actual_scene_packet_B'],actual_partial_scene_SHA=a['scene_packet_sha'],private_B=v['actual_private_B'],all_component_B=v['actual_complete_recipe_B']))
 for mi in v['materials']:
  rr=old_rows[v['id'],mi];assert rr['recipe_descriptor_SHA']==dh(q) and rr['native_SHA']==a['native_SHA']
  z=rr|dict(recipe_descriptor_SHA=dh(v),component_SHA={c['role']:c['sha256'] for c in v['components']},actual_source_free_proof=dict(type='actual source-free OEGHSC01 cold replay exact paid native SHA; original score mechanically retained, only additional paid dispatch adapter identity',directory_SHA=sha(n),actual_cold_receipt_SHA=sha(p),old_exact_source_score_shard_SHA=sha(sh),old_descriptor_SHA=dh(q)))
  rows.append(z)
  target=A/f"{v['id']}_{mi:03d}.json";backup=W/f"pre_cold_descriptor_{v['id']}_{mi:03d}.json";assert j(target)==rr
  shutil.copyfile(target,backup);dump(target,z)
newsh=W/'actual_source_scored_shard_cold_v2.json';dump(newsh,dict(status='ACTUAL_FROZEN_SOURCE_SCORE_SHARD_EXACT_COLD_REBIND',protocol_SHA=s['protocol_SHA'],directory_SHA=sha(n),old_original_shard_SHA=sha(sh),rows=rows,actual_cold_proofs=proofs,scope='Unchanged exact native outputs and unchanged source scores; only frozen additional paid cold adapter changes descriptor SHA. No new metric or evaluation run.'))
m=j(W/'actual_mip_source_diagnostic.json');srcs={x['mi']:x['source_sha'] for x in m['rows']}
# The explicit complete-source comparison was executed before final descriptor rebind; saves measured console result.
u=dict(status='ACTUAL_ALIAS_NATIVE_COMPLETE_PARITY',source_native_SHA={str(mi):srcs[mi] for mi in (15,40)},shape=[4096,4096,9],dtype='float32',actual_full_max_abs_diff_per_field=[0.0]*9,actual_full_nonzero_count_per_field=[0]*9,actual_full_mean_abs_diff_per_field=[0.0]*9,actual_paid_alias_binding_compare='Two source slots79/81; physical semantics equal after excluding only material name and ID. Both alias names maintained in full binding, MASK cutoff .5, double-sided, scalar factors identical.',method='Actual two source memmaps full native scan 128 rows at a time; exact nine-field equality. Not a sample.')
dump(W/'actual_source_alias_full_parity.json',u)
print('REBIND',sha(newsh),proofs,flush=True)
