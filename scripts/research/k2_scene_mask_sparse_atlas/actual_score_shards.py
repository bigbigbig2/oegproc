from pathlib import Path
import json
R=Path(r'D:\oegproc')
p=R/'scripts/research/k2_scene_source_selector/score_existing_alternatives.py'
ns={'__file__':str(p)}
# Only import the actual existing source-only score definitions; no other candidate loops or evaluation.
exec(compile(p.read_text('utf-8-sig').split('# New dominance repairs:',1)[0],str(p),'exec'),ns)
c=R/'artifacts/tmp_probes/k2_scene_mask_sparse_atlas_20261230/actual_new_candidate_recipes.json'
j=ns['J'](c);rows=[]
for q in j['actual_alternatives']:
 ns['recipe_cost'](q)
 for mid in q['materials']:
  path=Path(q['actual_native_paths'][str(mid)]);d=ns['dfile'](path,q['actual_native_SHA'],'uint8',mid)
  r=ns['score_alt'](q,mid,d,dict(type='actual independently decoded original paid mask support atlas and original alpha/profile/rough',directory_SHA=ns['SHA'](c),receipt_SHA=q['actual_native_receipt_SHA']))
  assert r is not None;rows.append(r)
out=c.parent/'actual_source_scored_shard.json';ns['dump'](out,dict(status='ACTUAL_FROZEN_SHARED_SOURCE_SCORE_SHARD',protocol_SHA=ns['SHA'](ns['proto']),directory_SHA=ns['SHA'](c),rows=rows,scope='Exact original source-only protocol/functions/angles/patches reused. Independent eval never read. Four actual recipe consumers; no visual acceptance.'))
print('SHARD',ns['SHA'](out),[(r['recipe'],r['material'],r['uniform']['mean']['existing_PhysicalTraining_total']) for r in rows],flush=True)
