"""Lineage requalification of the immutable V1 field supply audit.
Reuse only its already verified true-byte fixed catalog bounds, not new search.
Qualify every source row against the original frozen protocol, full material
coverage, exact recipe descriptor, role-to-SHA map, and source/native identity.
No independent evaluator, no render, no candidate writes, no fresh solver.
"""
from pathlib import Path
import sys,json,hashlib,copy,math
D=Path(__file__).resolve().parent;R=D.parents[2]
sys.path.insert(0,str(R/'scripts/research/k2_scene_source_selector'))
from actual_scene_quality_compiler import load_scene,source_scores,descriptor,PROTOCOL_SHA,PARENT_PROTOCOL_SHA,read

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
V1=D/'actual_field_composition_supply_summary.json';CODE=D/'actual_field_composition_supply_audit.py'
assert sha(V1)=='0016cb12a1e27fc5b2eb142e5d6b846b6a1fdadd241b8cd6544b0e0166b9d71e'
assert sha(CODE)=='dadbe8057c2cf739293d72d53fa06c402a14bb8702fe49eb8a061aebcf47bcca'
old=read(V1);res=copy.deepcopy(old)
paths={}
for key in ('catalog','source_table','minimum_pack','source_quality_pack'):
 a=old[key];p=Path(a['path']);assert p.stat().st_size==a['B'] and sha(p)==a['SHA'],key;paths[key]=p
_,pool,bd,g,N=load_scene(paths['catalog']);qmap={q['id']:q for q in pool}
qual,missing=source_scores(paths['source_table'],pool,g,N)
# source_scores already checks all material coverage, source/native SHA, canonical source identity,
# source/native logical dimensions, recipe SHA and deduplicated component SHA list. Check role map too.
qualified={};rejected={};identity={}
for rid,q in qmap.items():
 if rid not in qual:rejected[rid]={'missing_material_ids':missing[rid]};continue
 role={c['role']:c['sha256'] for c in q['components']};assert len(role)==len(q['components'])
 invalid=[];rows=qual[rid]['rows'];assert sorted(a['material_id'] for a in rows)==q['materials']
 for a in rows:
  mi=a['material_id'];terms=a.get('uniform_components',{});rd={k:v for k,v in a.get('component_role_SHA',{}).items()}
  if rd!=role or not terms or any(type(v) not in (int,float) or not math.isfinite(v) for v in terms.values()) or terms.get('existing_PhysicalTraining_total')!=a['uniform_source_score']:
   invalid.append(mi);continue
  assert all(len(bytes.fromhex(a[k]))==32 for k in ('source_SHA','native_SHA','recipe_descriptor_SHA'))
 if invalid:rejected[rid]={'invalid_role_or_score_material_ids':invalid};continue
 qualified[rid]={a['material_id']:a for a in rows}
 identity[rid]={'descriptor_SHA':descriptor(q),'component_role_SHA':role,'material_identity':[{k:a[k] for k in ('material_id','source_SHA','native_SHA','native_shape')} for a in rows]}

def lawful(rid,mi):
 a=qualified.get(rid,{}).get(mi)
 return None if a is None else {'source_score':a['uniform_source_score'],'source_terms':a['uniform_components']}
changes=[];used=set();same=0
for group in res['targeted_group_details']:
 for option in group['options']:
  rid=option['id'];used.add(rid);q=qmap[rid];assert option['descriptor_SHA']==descriptor(q) and option['components']==[{k:c[k] for k in ('role','B','sha256')} for c in q['components']]
  d={str(mi):lawful(rid,mi) for mi in group['members'] if lawful(rid,mi) is not None}
  if option['source_diagnostic']!=d:changes.append({'recipe':rid,'group':group['group'],'previous':option['source_diagnostic'],'requalified':d})
  else:same+=len(d)
  option['source_diagnostic']=d;option['source_diagnostic_status']='QUALIFIED_EXACT_DESCRIPTOR_AND_ROLES' if rid in qualified else 'WITHHELD_INCOMPLETE_OR_INVALID_SOURCE_LINEAGE'
for row in res['symbolic_actual_material_contexts']:
 mi=row['material'];ar=f'A-group-{mi}';br='B-shared-formation-six';used.update((ar,br));aa=lawful(ar,mi);bb=lawful(br,mi)
 for key,obj in [('A_source_score',aa),('B_source_score',bb)]:
  v=obj['source_score'] if obj else None
  if v!=row[key]:changes.append({'material':mi,'symbolic_key':key,'previous':row[key],'requalified':v})
  row[key]=v
 row['source_comparison_qualified']=aa is not None and bb is not None
 row['B_worse_source_proxy']=bb['source_score']>aa['source_score'] if aa is not None and bb is not None else None
res['source_lineage_requalification']={'scope':'Source-only exact whole candidate coverage and component role identity applied to immutable V1. No new byte search: old cost/CRC/pack receipts retained. No visual or product conclusion.','original_source_code_SHA':sha(CODE),'original_summary_SHA':sha(V1),'source_protocol_SHA':PROTOCOL_SHA,'source_definition_parent_SHA':PARENT_PROTOCOL_SHA,'actual_catalog_recipes':len(pool),'actual_fully_role_qualified_recipes':len(qualified),'unqualified_or_missing_recipes':rejected,'matched_original_targeted_material_score_rows':same,'corrected_or_withheld_source_rows':changes,'targeted_and_symbolic_recipe_identity':{rid:identity[rid] for rid in sorted(used) if rid in identity}}
print(json.dumps(res,indent=2,allow_nan=False))
