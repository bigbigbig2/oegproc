"""Actual shared C13 normal-only G4 source-only incremental merge.
Reuse exactly the previously qualified frozen AST scorer and same source/native
identity verification functions. Five changed array scores; seven explicitly
verified exact score reuses. No old 147/171 scoring loop, no independent data,
no whole-scene optimizer/render. All G4 are OPAQUE, so unchanged support axis.
"""
from pathlib import Path
import os,sys,json,ast,hashlib,collections,copy,math,time,ctypes,gc
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';D=Path(__file__).parent;W=T/'k2_scene_texton_source_increment_20261230';W.mkdir(exist_ok=True)
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(R/'src'));from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from actual_scene_quality_compiler import load_scene,source_scores,support_quality,descriptor,meta,actual_files
from fixed_basis_dependency_guard import require_catalog_anchor

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
def txtsha(x):return hashlib.sha256(x.encode()).hexdigest()
def define(p,names):
 s=p.read_text('utf-8-sig');nodes=[n for n in ast.parse(s).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names];assert {n.name for n in nodes}==set(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals());return {n.name:txtsha(ast.get_source_segment(s,n)) for n in nodes}
FRO=T/'k2_scene_source_selector_full147_20261230';frozen=FRO/'preregistered.json';fps=sha(frozen);assert fps=='08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad';protocol=rd(frozen);protocol['source_samples']={int(k):v for k,v in protocol['source_samples'].items()}
P=R/'scripts/research/k2_hierarchical_tokens/train.py';assert sha(P)==protocol['physical_training_SHA'];assert define(P,['PhysicalTraining'])['PhysicalTraining']==protocol['physical_training_class_SHA']
P=D/'actual_source_candidate_ranking.py';assert sha(P)==protocol['original_ranker_SHA'];assert define(P,['tensor'])['tensor']==protocol['source_tensor_definition_SHA']
P=D/'actual_all147_source_score.py';FP=FRO/'visible_support/preregistered_visible_support.json';fp=rd(FP);assert sha(FP)=='dd46a816047e239c85e99b364ab98393b214a774615ca02718789d5d1d4fc711' and sha(P)==fp['actual_original_score_source_SHA'];functions=define(P,['load_native','crop','score']);loss=PhysicalTraining().eval()
B=T/'k2_scene_incremental_source_merge_20261230';C=B/'actual_catalog_171_fixed_dependencies_and_cold_color_glyph.json';S=B/'actual_source_score_table_171_321_cold_color_glyph.json';V=B/'actual_visible_support_171_cold_color_glyph.json'
assert sha(C)=='63084eaedb1baa67baf404e6653baa9c8df7b77531c2305ca850c6f133350083' and sha(S)=='bb64d3a1765e8b65f341012fd6f2f7da3a2f56eb85ef3d36d8f0bb14142d981c' and sha(V)=='a3b38c0738ddf21e33de08ffbd215ec54bf1a06fba5bcdc39d7526572477c0b9'
c,pool,bd,g,N=load_scene(C);oldqual,missing=source_scores(S,pool,g,N);assert not missing and len(oldqual)==171;require_catalog_anchor(pool,g)
old=rd(S);assert len(old['rows'])==321;ix={(r['recipe_id'],r['recipe_descriptor_SHA'],r['material_id']):r for r in old['rows']};assert len(ix)==321;Q={q['id']:q for q in pool};newrows=[];checkpoints=[]
TX=T/'k2_scene_texton_shared_normal_20261230';qp=TX/'actual_scene_candidate_recipe_directory_cold.json';rp=TX/'actual_texton_group4_cold_receipt.json';q=rd(qp)['candidate_recipes'][0];rc=rd(rp)
assert sha(qp)=='163641241d563d55e7ca19b725a72b4d1653dedf5c156cfb51705c87b64ca340' and sha(rp)=='4c8d3c52714375c477d7d87a4dd575316eadc4c7ebe4e9dd6fb91166bf019758'
assert rc['actual_candidate_directory_SHA']==sha(qp) and rc['actual_candidate_descriptor_SHA']==descriptor(q) and q['id'] not in Q
assert q['materials']==sorted({m for k in q['groups'] for m in g[k]['material_ids']}) and q['slots']==sorted({i for k in q['groups'] for i in g[k]['slot_ids']})
assert len({v['role']for v in q['components']})==len(q['components']);actual_files([q],bd);assert sha(rc['actual_partial_group_pack']['path'])==rc['actual_partial_group_pack']['sha256'];assert Path(rc['actual_partial_group_pack']['path']).stat().st_size==rc['actual_partial_group_pack']['actual_B']
from bundle import Bundle
from fixed_basis_dependency_guard import require_bundle_paid_basis_global_resources
require_bundle_paid_basis_global_resources(Bundle(rc['actual_partial_group_pack']['path']))
actual={r['mi']:r for r in rc['actual_native_receipts']};assert set(actual)==set(q['materials']);changed={4,23,236,239,252};assert {mi for mi,r in actual.items() if not r['unchanged_full_nine']}==changed
def old_row(base,mi):
 q=Q[base];r=ix[(base,descriptor(q),mi)];assert r['component_role_SHA']=={d['role']:d['sha256'] for d in q['components']};return r

def source_verified(r):
 # Frozen actual previous source file proof plus unchanged immutable filesystem identity;
 # any changed timestamp triggers actual full-file SHA verification, not guessed identity.
 p=Path(r['source_path']);v=protocol['native_verified_files'][str(p)];st=p.stat();assert st.st_size==r['source_file_B']==v['bytes'] and r['source_SHA']==v['expected_sha'];same=st.st_mtime_ns==v['mtime_ns']
 if not same:assert sha(p)==r['source_SHA']
 return {'source_path':str(p),'source_SHA':r['source_SHA'],'verified_frozen_source_receipt':fps,'actual_source_file_B':st.st_size,'actual_source_mtime_ns':st.st_mtime_ns,'unchanged_frozen_file_identity':same}

def native_verified(path,native_sha,array_sha,shape):
 p=Path(path);assert sha(p)==native_sha;a=np.load(p,mmap_mode='r');assert a.dtype==np.uint8 and list(a.shape)==shape
 h=hashlib.sha256()
 for y in range(0,a.shape[0],128):h.update(np.ascontiguousarray(a[y:y+128]).tobytes())
 assert h.hexdigest()==array_sha;del a
 return p.stat().st_size

def material(q,base,mi,path,native_sha,array_sha,receipt,measured):
 r=copy.deepcopy(old_row(base,mi));oldr=copy.deepcopy(r);sh=r['native_shape'];srcproof=source_verified(r);native_size=native_verified(path,native_sha,array_sha,sh)
 if measured:
  src=load_native({'path':r['source_path']});arr=load_native({'path':str(path)});sc=score(mi,src,arr,False);del src,arr;gc.collect();assert sc['patches']==len(protocol['source_samples'][mi]['positions']);r.update(uniform_source_score=sc['mean']['existing_PhysicalTraining_total'],uniform_components=sc['mean'],uniform_p90=sc['p90'],actual_source_native_patches=sc['patches'],actual_extra_active_support_noncomparable=None)
 else:
  assert r['native_SHA']==native_sha and r['decoded_array_SHA']==array_sha and str(Path(r['native_path']).resolve())==str(Path(path).resolve())
  assert r['actual_source_native_patches']==len(protocol['source_samples'][mi]['positions'])
 comp={x['role']:x['sha256'] for x in q['components']};r.update(recipe_id=q['id'],recipe_descriptor_SHA=descriptor(q),native_path=str(path),native_SHA=native_sha,decoded_array_SHA=array_sha,dtype='uint8',file_B=native_size,component_SHA_set=sorted(set(comp.values())),component_role_SHA=comp,component_byte_ledger=[{k:x[k] for k in ('role','B','sha256')} for x in q['components']])
 mode='ACTUAL_NEW_FROZEN_UNIFORM_SCORE' if measured else 'EXACT_UNCHANGED_NATIVE_ARRAY_SCORE_REUSE';cp={'status':mode,'actual_cold_receipt':str(receipt),'actual_cold_receipt_SHA':sha(receipt),'source_protocol_SHA':fps,'source_identity':srcproof,'previous_recipe_id':oldr['recipe_id'],'previous_descriptor_SHA':oldr['recipe_descriptor_SHA'],'previous_source_score_checkpoint_SHA':oldr['actual_checkpoint_SHA'],'previous_native_SHA':oldr['native_SHA'],'previous_native_array_SHA':oldr['decoded_array_SHA'],'new_recipe_id':q['id'],'new_descriptor_SHA':descriptor(q),'new_native_path':str(path),'new_native_SHA':native_sha,'new_native_array_SHA':array_sha,'material':mi,'component_role_SHA':comp,'uniform_components':r['uniform_components'],'uniform_p90':r['uniform_p90'],'actual_source_native_patches':r['actual_source_native_patches']}
 f=W/f'{q["id"]}_{mi:03d}_source_increment.json';dump(f,cp);r['actual_checkpoint_SHA']=sha(f);r['incremental_source_lineage']=mode;checkpoints.append({'path':str(f),'SHA':sha(f),'mode':mode,'material':mi,'recipe':q['id']});newrows.append(r);print(mode,mi,q['id'],r['uniform_source_score'],flush=True);return r
for mi in q['materials']:
 a=actual[mi];prior=old_row('native_slot_tiled_004',mi);assert a['actual_native_shape']==prior['native_shape'] and a['previous_direct_array_SHA']==prior['decoded_array_SHA'] and a['previous_direct_native_SHA']==prior['native_SHA'] and a['source_SHA']==prior['source_SHA'] and a['all_other_fields_exact_previous_direct'];assert protocol['source_samples'][mi]['alpha_mode']=='OPAQUE' and str(mi) not in fp['rows']
 if mi not in changed:assert a['unchanged_full_nine'] and a['actual_native_u8_SHA']==prior['decoded_array_SHA'] and a['file_sha256']==prior['native_SHA']
 else:assert a['only_canonical_normal_XY_changed'] and not a['unchanged_full_nine']
 material(q,'native_slot_tiled_004',mi,a['native_path'],a['file_sha256'],a['actual_native_u8_SHA'],rp,mi in changed)
assert len(newrows)==12 and sum(x['incremental_source_lineage']=='ACTUAL_NEW_FROZEN_UNIFORM_SCORE' for x in newrows)==5
# Preserve previous rows exactly and retain the same existing formal source visible support.
c['candidate_recipes'].append(q);c['scope']+=' One actual cold C13 normal composition group appended; no scene optimization.';cout=W/'actual_catalog_172_fixed_dependencies_and_texton_g4.json';dump(cout,c)
newtable=copy.deepcopy(old);newtable['rows']+=newrows;newtable['actual_catalog_recipes']=172;newtable['actual_completed_recipe_count']=172;newtable['actual_complete_recipe_ids']=sorted(newtable['actual_complete_recipe_ids']+[q['id']]);assert len(newtable['actual_complete_recipe_ids'])==172 and len(newtable['rows'])==333;newtable['scope']+=' Five actual G4 new uniform scores, seven exact unchanged native rows reused; all OPAQUE; no extra visible-support source selection. No independent eval.';newtable['texton_source_increment_lineage']={'old_table_SHA':sha(S),'old_catalog_SHA':sha(C),'new_catalog_SHA':sha(cout),'source_protocol_SHA':fps,'actual_new_cold_descriptor_SHA':descriptor(q),'checkpoints':checkpoints}
sout=W/'actual_source_score_table_172_333_texton_g4.json';dump(sout,newtable);sv=rd(V);assert sv['score_table_SHA']==sha(S) and sv['actual_catalog_SHA']==sha(C) and sv['support_protocol_SHA']==sha(FP);assert not set(q['materials'])&{x['material_id'] for x in sv['rows']};sv['score_table_SHA']=sha(sout);sv['actual_catalog_SHA']=sha(cout);sv['scope']+=' G4 OPAQUE only; all previous visible-support source rows/coordinates unchanged.';vout=W/'actual_visible_support_172_texton_g4.json';dump(vout,sv)
_,pool2,bd2,g2,N2=load_scene(cout);require_catalog_anchor(pool2,g2);qual,miss=source_scores(sout,pool2,g2,N2);assert len(qual)==172 and not miss
for q2 in pool2:
 role={x['role']:x['sha256'] for x in q2['components']};assert all(r['component_role_SHA']==role for r in qual[q2['id']]['rows'])
for key in oldqual:assert qual[key]['scene_weighted_score']==oldqual[key]['scene_weighted_score']
_,supportdiag=support_quality(vout,qual,pool2,g2,N2,sha(sout),sha(cout));assert not supportdiag['incomplete_support_rows_kept_uniform'] and len(sv['rows'])==32 and sv['rows']==rd(V)['rows'] and newtable['rows'][:321]==old['rows']
res={'status':'ACTUAL_C13_G4_SOURCE_ONLY_INCREMENT_COMPLETE','scope':'Actual fixed source protocol uniform scores; G4 OPAQUE and not in formal support axes. No independent visual data or scene optimizer. Exact previous 321 source/32 visible row identity preserved.','old_catalog_SHA':sha(C),'old_source_table_SHA':sha(S),'old_support_table_SHA':sha(V),'source_protocol_SHA':fps,'frozen_visible_support_SHA':sha(FP),'actual_original_score_code_sha':functions,'actual_qualified_recipes':len(qual),'actual_rows':len(newtable['rows']),'actual_new_uniform_scores':5,'actual_reused_identical_native_rows':7,'actual_support_rows':len(sv['rows']),'actual_new_support_scores':0,'actual_catalog':str(cout),'actual_catalog_SHA':sha(cout),'actual_source_table':str(sout),'actual_source_table_SHA':sha(sout),'actual_support_table':str(vout),'actual_support_table_SHA':sha(vout),'actual_new_uniform_score_summary':[{**{k:r[k] for k in ('recipe_id','recipe_descriptor_SHA','material_id','native_SHA','decoded_array_SHA','uniform_source_score','incremental_source_lineage')},'previous_source_score':old_row('native_slot_tiled_004',r['material_id'])['uniform_source_score']}for r in newrows],'actual_support_qualification':supportdiag,'actual_texton_cold_receipt_SHA':sha(rp),'actual_checkpoints':checkpoints};dump(W/'actual_texton_source_increment_merge_receipt.json',res);print(json.dumps(res,indent=2,allow_nan=False))
