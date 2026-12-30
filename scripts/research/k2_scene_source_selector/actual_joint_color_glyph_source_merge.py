"""Actual source-only incremental merge of two cold qualified candidate routes.
Loads ONLY exact frozen scoring definitions via AST, frozen source protocol and
previous source-only rows. No old 147 scoring loop, no independent evaluation,
no whole-scene solver or renderer. Four actual new uniform scores; one actual
new visible-support score; 12 identical native-array source rows reused with
explicit cold lineage and verified original file identity.
"""
from pathlib import Path
import os,sys,json,ast,hashlib,collections,copy,math,time,ctypes,gc
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';D=Path(__file__).parent;W=T/'k2_scene_incremental_source_merge_20261230';W.mkdir(exist_ok=True)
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
B=T/'k2_scene_fixed_dependency_audit_20261230';C=B/'actual_catalog_fixed_global_basis_dependencies.json';S=B/'actual_source_score_fixed_dependency_rebind.json';V=B/'actual_visible_support_fixed_dependency_rebind.json';assert sha(C)=='7e0e45496919af22a24b17a80cb4f789fa98edfc9ed7fdd53518359213271ef5' and sha(S)=='50a00ae7d4cb0a58b3ff2acc9f645c193f9afdaabd74e33220e316aee1abc3a4' and sha(V)=='9c4eb366a0c6d47163fd3d61bd26a1d25617d113940c1dacd0ce067c0cbeb999'
c,pool,bd,g,N=load_scene(C);oldqual,missing=source_scores(S,pool,g,N);assert not missing and len(oldqual)==169;require_catalog_anchor(pool,g)
old=rd(S);assert len(old['rows'])==305;ix={(r['recipe_id'],r['recipe_descriptor_SHA'],r['material_id']):r for r in old['rows']};assert len(ix)==305
Q={q['id']:q for q in pool};colorD=T/'k2_scene_author_color_layers_20261230';glyphD=T/'k2_scene_semantic_graphics_20261230';colorp=colorD/'actual_scene_candidate_recipe_directory_cold_v2.json';colorr=colorD/'actual_group2_cold_v2_receipt.json';glyphp=glyphD/'actual_glyph_group12_candidate_recipe.json';glyphr=glyphD/'actual_glyph_group12_cold_receipt.json';color=rd(colorp)['candidate_recipes'][0];cr=rd(colorr);glyph=rd(glyphp);gr=rd(glyphr)
assert cr['new_descriptor_SHA']==descriptor(color) and cr['new_directory_SHA']==sha(colorp) and gr['candidate_descriptor_SHA']==descriptor(glyph);assert sha(glyphr)=='d2c10e7f519a4aa36238535d900cc8bb85b1d3c9b0c3b4590b19c76ad7a658be'
for q,proof in ((color,cr),(glyph,gr)):
 assert q['id'] not in Q;assert q['materials']==sorted({m for k in q['groups'] for m in g[k]['material_ids']}) and q['slots']==sorted({i for k in q['groups'] for i in g[k]['slot_ids']})
 assert len({v['role'] for v in q['components']})==len(q['components']);actual_files([q],bd);assert sha(proof['actual_partial_group_pack']['path'])==proof['actual_partial_group_pack']['sha256'];assert Path(proof['actual_partial_group_pack']['path']).stat().st_size==proof['actual_partial_group_pack']['actual_B']
cs={x['material']:x for x in cr['actual_paid_cold_native']};gs={x['material']:x for x in gr['actual_native_all_materials']};assert set(cs)==set(color['materials']) and set(gs)==set(glyph['materials'])
newrows=[];checkpoints=[]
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
for mi in color['materials']:
 a=cs[mi];assert a['actual_native_shape']==old_row('native_slot_tiled_002',mi)['native_shape'] and all(p['max_code_delta']==0 for p in a['actual_cold_pages']);assert protocol['source_samples'][mi]['alpha_mode']=='OPAQUE';material(color,'native_slot_tiled_002',mi,a['native_path'],a['native_file_SHA'],a['actual_native_code_SHA'],colorr,True)
for mi in glyph['materials']:
 a=gs[mi];oldr=old_row('native_slot_mixed_012_mask187_alpha4',mi);assert a['actual_native_shape']==oldr['native_shape'] and a['prior_native_array_SHA']==oldr['decoded_array_SHA']
 if mi==60:
  assert not a['unchanged'] and gr['actual_mat60_other_eight_channels_exact_prior'];nr=material(glyph,'native_slot_mixed_012_mask187_alpha4',mi,glyph['actual_native_u8_file_mat60'],glyph['actual_native_u8_file_SHA_mat60'],a['actual_native_array_SHA'],glyphr,True)
 else:
  assert a['unchanged'] and a['actual_native_array_SHA']==a['prior_native_array_SHA'];material(glyph,'native_slot_mixed_012_mask187_alpha4',mi,oldr['native_path'],oldr['native_SHA'],a['actual_native_array_SHA'],glyphr,False)
assert len(newrows)==16 and sum(x['incremental_source_lineage']=='ACTUAL_NEW_FROZEN_UNIFORM_SCORE' for x in newrows)==4
# Exact original visible-support formula and unchanged frozen source positions for the only new MASK row.
prg=fp['rows']['60'];assert prg['source_SHA']==nr['source_SHA'] and prg['native_shape']==nr['native_shape'];key={k:prg[k] for k in ('material_id','source_SHA','source_path','native_shape','patch','alpha_mode','cutoff','positions','support_fractions')};h=hashlib.sha256(json.dumps(key,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert h==prg['support_sample_SHA'];saved=protocol['source_samples'][60];protocol['source_samples'][60]={**saved,'positions':prg['positions'],'patch':prg['patch']}
src=load_native({'path':nr['source_path']});arr=load_native({'path':nr['native_path']});s=score(60,src,arr,False);del src,arr;gc.collect();protocol['source_samples'][60]=saved;assert s['patches']==len(prg['positions'])
supp=dict(recipe_id=nr['recipe_id'],recipe_descriptor_SHA=nr['recipe_descriptor_SHA'],material_id=60,source_SHA=nr['source_SHA'],native_SHA=nr['native_SHA'],support_sample_SHA=prg['support_sample_SHA'],support_source_score=s['mean']['existing_PhysicalTraining_total'],support_components=s['mean'],support_p90=s['p90'],actual_source_support_fraction=prg['actual_source_support_fraction'],patches=s['patches'])
supp_cp=W/'new_glyph_mat60_visible_support_source_increment.json';dump(supp_cp,supp);print('ACTUAL_NEW_FIXED_VISIBLE_SUPPORT',supp['support_source_score'],flush=True)
# New copied exact catalog/score/support; old parent lineage unchanged.
c['candidate_recipes']+= [color,glyph];c['scope']+=' Two actual cold-adapter-qualified source-scored alternatives appended; no scene optimization.';cout=W/'actual_catalog_171_fixed_dependencies_and_cold_color_glyph.json';dump(cout,c);newtable=copy.deepcopy(old);newtable['rows']+=newrows;newtable['actual_catalog_recipes']=171;newtable['actual_completed_recipe_count']=171;newtable['actual_complete_recipe_ids']=sorted(newtable['actual_complete_recipe_ids']+[color['id'],glyph['id']]);assert len(newtable['actual_complete_recipe_ids'])==171 and len(newtable['rows'])==321;newtable['scope']+=' Four new source uniform scores, twelve exact glyph native rows mechanically re-used, frozen sole MASK visible-support position held. No independent evaluation.';newtable['source_increment_lineage']={'old_table_SHA':sha(S),'old_catalog_SHA':sha(C),'new_catalog_SHA':sha(cout),'source_protocol_SHA':fps,'actual_new_cold_descriptor_SHA':[descriptor(color),descriptor(glyph)],'checkpoints':checkpoints}
sout=W/'actual_source_score_table_171_321_cold_color_glyph.json';dump(sout,newtable);sv=rd(V);assert sv['score_table_SHA']==sha(S) and sv['actual_catalog_SHA']==sha(C) and sv['support_protocol_SHA']==sha(FP);old_support_count=len(sv['rows']);sv['rows'].append(supp);sv['score_table_SHA']=sha(sout);sv['actual_catalog_SHA']=sha(cout);sv['scope']+=' Exact original fixed mat60 support windows and unchanged prior score rows; one new glyph score.';vout=W/'actual_visible_support_171_cold_color_glyph.json';dump(vout,sv)
_,pool2,bd2,g2,N2=load_scene(cout);require_catalog_anchor(pool2,g2);qual,miss=source_scores(sout,pool2,g2,N2);assert len(qual)==171 and not miss
for q in pool2:
 role={x['role']:x['sha256'] for x in q['components']};assert all(r['component_role_SHA']==role for r in qual[q['id']]['rows'])
for key in oldqual:assert qual[key]['scene_weighted_score']==oldqual[key]['scene_weighted_score']
_,supportdiag=support_quality(vout,qual,pool2,g2,N2,sha(sout),sha(cout));assert 60 in supportdiag['support_competition_materials'] and not supportdiag['incomplete_support_rows_kept_uniform'];assert sv['rows'][:-1]==rd(V)['rows'];assert newtable['rows'][:305]==old['rows']
res={'status':'ACTUAL_COLD_COLOR_GLYPH_SOURCE_ONLY_INCREMENT_COMPLETE','scope':'Actual fixed source protocol uniform/visible support. No independent visual data or scene optimizer. Two descriptor-complete cold candidates appended; unchanged previous rows preserved.','old_catalog_SHA':sha(C),'old_source_table_SHA':sha(S),'old_support_table_SHA':sha(V),'source_protocol_SHA':fps,'frozen_visible_support_SHA':sha(FP),'actual_original_score_code_sha':functions,'actual_qualified_recipes':len(qual),'actual_rows':len(newtable['rows']),'actual_new_uniform_scores':4,'actual_reused_identical_native_rows':12,'actual_support_rows':len(sv['rows']),'original_support_rows':old_support_count,'actual_new_support_scores':1,'actual_catalog':str(cout),'actual_catalog_SHA':sha(cout),'actual_source_table':str(sout),'actual_source_table_SHA':sha(sout),'actual_support_table':str(vout),'actual_support_table_SHA':sha(vout),'actual_new_uniform_score_summary':[{k:r[k] for k in ('recipe_id','recipe_descriptor_SHA','material_id','native_SHA','decoded_array_SHA','uniform_source_score','incremental_source_lineage')}for r in newrows],'actual_new_support':supp,'actual_support_qualification':supportdiag,'actual_color_cold_receipt_SHA':sha(colorr),'actual_glyph_cold_receipt_SHA':sha(glyphr),'actual_checkpoints':checkpoints,'actual_support_checkpoint_SHA':sha(supp_cp)};dump(W/'actual_source_increment_merge_receipt.json',res);print(json.dumps(res,indent=2,allow_nan=False))
