"""Minimal compatible standalone OEGHSC01 cold dependency correction.
The immutable current Bistro catalog has precisely one feasible group0 recipe;
all complete exact covers must select it. Put the two existing fixed conversion
source blobs there as actual shared dependencies, regardless of group46 choice.
Only that anchor's descriptor changes. Original source/native scores are not
recomputed; actual standalone cold replay must prove both anchor native hashes
are exactly equal to old frozen source-score native output before rebinding.
No old catalog, score, support, selected pack, production or evaluator modified.
No whole scene portfolio selection here. Future catalogs with no mandatory
anchor must fail closed; use explicit global dependency-aware schema then.
"""
from pathlib import Path
import copy,sys,json,hashlib,runpy,ctypes
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_fixed_dependency_audit_20261230';W.mkdir(exist_ok=True)
sys.path[:0]=[str(R/'scripts/research/k2_scene_source_selector'),str(R/'scripts/research/k2_scene_bundle_replay')]
from actual_scene_quality_compiler import load_scene,descriptor,source_scores,support_quality
from basis_replay import BasisReplay,GLTF_CODE,DDNA_CODE,FAMILIES
from bundle import Bundle,HEAD,ENTRY
from select_catalog import meta,meta_bytes
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
import cv2;cv2.setNumThreads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
def ref(role,p,expected):assert sha(p)==expected;return dict(role=role,path=str(p),B=p.stat().st_size,sha256=expected)
C=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json';S=T/'k2_scene_source_selector_full147_20261230/actual_scene_candidate_source_score_table.json';V=T/'k2_scene_source_selector_full147_20261230/visible_support/actual_source_visible_support_shard.json'
assert sha(C)=='473ad0359c6623a2da39bc362e5809460b19e1c0a149fb39413e5b60eecc326c' and sha(S)=='adb0d7c669d570ac62828b7837092fd45145314e4ec6d27b3d5404fb84538122' and sha(V)=='0cc6de46f539dfcd73930c4c70c78c60ea2f94ac913e5af13a53b6c4f08337fa'
c,pool,bd,g,N=load_scene(C);oldq,missing=source_scores(S,pool,g,N);assert not missing and len(oldq)==169
anchor=[q for q in pool if 0 in q['groups']];assert len(anchor)==1 and anchor[0]['groups']==[0] and anchor[0]['id']=='native_slot_mixed_000' and anchor[0]['decoder'] in FAMILIES and anchor[0]['materials']==[0,229]
a=anchor[0];prior=descriptor(a);deps=[ref('fixed_global_basis_gltf.py',R/'src/oegproc/gltf_io.py',GLTF_CODE),ref('fixed_global_basis_ddna.py',R/'src/oegproc/legacy_ddna.py',DDNA_CODE)]
assert not {d['sha256'] for d in deps}&{d['sha256'] for d in a['components']}
# The historical real source-free package actually paid these same exact functions, solely via group46.
oldpack=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc';ob=Bundle(oldpack);assert meta(a)==ob.routes[0]
for d in deps:assert ob.blob(d['sha256'])==Path(d['path']).read_bytes()
a['components']+=deps;new=descriptor(a);assert new!=prior
writer=T/'k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py';assert sha(writer)=='f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985';ns=runpy.run_path(str(writer),run_name='existing_scene_writer')
pack=W/'actual_group0_fixed_dependency_cold_smoke.oegsc';assert not pack.exists();p=ns['emit'](pack,[a],bd,g,N);b=Bundle(pack)
for h in b.blobs:b.verify_blob(h)
rx=BasisReplay(b,T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc',sha(pack));native=[]
for mi in a['materials']:
 row=rx.native_hash(mi);old=next(x for x in oldq[a['id']]['rows'] if x['material_id']==mi);assert row['actual_native_code_SHA']==old['decoded_array_SHA'] and row['actual_native_shape']==old['native_shape'];native.append({'material_id':mi,'cold_actual_native_array_SHA':row['actual_native_code_SHA'],'old_source_native_array_SHA':old['decoded_array_SHA'],'old_source_file_SHA':old['source_SHA'],'old_native_file_SHA':old['native_SHA'],'unchanged_native_shape':row['actual_native_shape']})
# Clone both original files; no old table overwritten. Preserve exact component role map and original source metrics.
catout=W/'actual_catalog_fixed_global_basis_dependencies.json';dump(catout,c);st=json.loads(S.read_text('utf-8-sig'));changed=[]
for row in st['rows']:
 if row['recipe_id']!=a['id']:continue
 assert row['recipe_descriptor_SHA']==prior and row['component_role_SHA']=={x['role']:x['sha256'] for x in a['components'][:-2]}
 for d in deps:
  row['component_SHA_set'].append(d['sha256']);row['component_role_SHA'][d['role']]=d['sha256'];row['component_byte_ledger'].append({k:d[k] for k in ('role','B','sha256')})
 row['component_SHA_set']=sorted(set(row['component_SHA_set']));row['recipe_descriptor_SHA']=new;changed.append(row['material_id'])
assert changed==a['materials'];st['scope']+=' Mechanical fixed dependency identity rebind, no source re-score, exact old source/native values; see receipt.';st['fixed_dependency_lineage']={'old_source_table_SHA':sha(S),'old_catalog_SHA':sha(C),'new_catalog_SHA':sha(catout),'old_anchor_descriptor_SHA':prior,'new_anchor_descriptor_SHA':new,'unchanged_cold_native':native}
stout=W/'actual_source_score_fixed_dependency_rebind.json';dump(stout,st)
_,pool2,bd2,g2,N2=load_scene(catout);qual,miss=source_scores(stout,pool2,g2,N2);assert not miss and len(qual)==169
for rid in qual:
 assert qual[rid]['scene_weighted_score']==oldq[rid]['scene_weighted_score']
for q in pool2:
 role={x['role']:x['sha256'] for x in q['components']};assert all(r['component_role_SHA']==role for r in qual[q['id']]['rows'])
# Visible support has no anchor rows. Preserve all row identities and protocol; update only actual catalog + score table association.
v=json.loads(V.read_text('utf-8-sig'));assert v['score_table_SHA']==sha(S) and v['actual_catalog_SHA']==sha(C);assert all(r['recipe_id']!=a['id'] for r in v['rows']);v['score_table_SHA']=sha(stout);v['actual_catalog_SHA']=sha(catout);vout=W/'actual_visible_support_fixed_dependency_rebind.json';dump(vout,v)
_,vr=support_quality(vout,qual,pool2,g2,N2,sha(stout),sha(catout))
# Existing selected packs are read only; exact overhead of mandatory anchor refs, not a new solver.
fees=[]
for pp in (T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_cost_only_full147_at_0050_cold_accounted.oegsc',T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc'):
 z=Bundle(pp);assert z.routes[0]['id']==a['id'] and not any(d['sha256'] in z.blobs for d in deps);rs=[r for r in z.metadata['recipes'] if r['id']!=a['id']]+[meta(a)];hs={x['sha256']:x['B'] for r in rs for x in r['components']};hs[z.metadata['binding_sha']]=z.blobs[z.metadata['binding_sha']][1];newcost=HEAD.size+ENTRY.size*len(hs)+len(meta_bytes(rs,bd,True,N))+sum(hs.values());fees.append({'old_pack':str(pp),'old_B':z.size,'corrected_exact_B':newcost,'actual_global_dependency_increment_B':newcost-z.size,'remaining_0050_B':6568678-newcost})
res={'status':'ACTUAL_FIXED_BASIS_DEPENDENCY_ANCHOR_AND_SOURCE_LINEAGE_COLD_SMOKE','scope':'Exact actual group0 mandatory anchor for current complete Bistro catalog. Old source/visible scores unchanged and full native smoke equal. No whole scene selection or serialization. Generic conversion code physical dependencies paid once by SHA.', 'original_catalog_SHA':sha(C),'original_source_score_SHA':sha(S),'original_visible_support_SHA':sha(V),'anchor_recipe':a['id'],'anchor_group':0,'old_descriptor_SHA':prior,'new_descriptor_SHA':new,'actual_fixed_dependencies':deps,'actual_dependency_B':sum(d['B'] for d in deps),'actual_partial_cold_smoke':p,'actual_native_smoke':native,'actual_rebound_source_rows':changed,'actual_requalified_recipes':len(qual),'actual_visible_support_scope':vr,'new_catalog':str(catout),'new_catalog_SHA':sha(catout),'new_source_table':str(stout),'new_source_table_SHA':sha(stout),'new_visible_support':str(vout),'new_visible_support_SHA':sha(vout),'existing_selected_fixed_fee_counterfactual':fees,'future_catalog_policy':'Validation must fail if group0 has alternative recipes dropping dependencies. For generalized future compiler, explicitly constrain common decoder dependencies or choose another mandatory anchor and repeat actual rebind proof; no fake free host source.'}
dump(W/'actual_fixed_basis_dependency_lineage_receipt.json',res);print(json.dumps(res,indent=2,allow_nan=False))
