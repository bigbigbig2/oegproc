"""Source-only real paid field supply/budget audit. No evaluator/visual receipts accessed.
No new codec, no frozen route modification. Existing bytes are parsed and verified.
Omission of a field from a jointly coded A latent never saves latent bytes.
"""
from pathlib import Path
import sys, json, hashlib, struct, zlib, collections, ctypes
ROOT=Path(__file__).resolve().parents[3]; T=ROOT/'artifacts/tmp_probes'
try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception: pass
sys.path.insert(0,str(ROOT/'scripts/research/k2_scene_source_selector'))
from actual_scene_quality_compiler import load_scene,Portfolio,Bundle,read,descriptor,ENTRY,HEAD,meta,jbytes
C=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json'
S=T/'k2_scene_source_selector_full147_20261230/actual_scene_candidate_source_score_table.json'
Q=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc'
M=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_cost_only_full147_at_0050_cold_accounted.oegsc'
CAP=6568678; GIDS=(5,8,15,25,51,115,196,202,207,215,231)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ident(p):return {'path':str(p),'B':p.stat().st_size,'SHA':sha(p)}
def verified_path(c):
 p=Path(c['path']);assert p.stat().st_size==c['B'] and sha(p)==c['sha256'];return p

def parse_tiled(p,header,expected,fields,meta_B=0):
 b=p.read_bytes();vals=header.unpack_from(b);assert vals[:len(expected)]==expected
 if expected[0]==b'OEGORW01':meta_B=vals[2]
 n=vals[-1];assert n==64*len(fields);st=header.size+meta_B;en=st+n*12;o=en+4;ix=b[st:en];assert zlib.crc32(b[:en])==struct.unpack_from('<I',b,en)[0]
 by=collections.Counter()
 for i,(off,size,crc) in enumerate(struct.iter_unpack('<III',ix)):
  assert off==o and size>0 and zlib.crc32(b[o:o+size])==crc;by[fields[i%len(fields)]]+=size;o+=size
 assert o==len(b)
 return {'file':ident(p),'actual_field_payload_B':dict(by),'actual_header_index_binding_crc_B':en+4,'identity':'payload independently CRC checked; no extracted fragment or new decoder claimed'}

c,pool,bd,g,N=load_scene(C);p=Portfolio(pool,g,bd,N);base=p.min_cost();assert base['actual_B']==M.stat().st_size
min_pack=Bundle(M);qual_pack=Bundle(Q)
for b in (min_pack,qual_pack):
 assert len(b.groups)==147 and len(b.routes)==254 and len(b.slots)==329
 for h in b.blobs:b.verify_blob(h)
assert set(base['selected'])=={q['id'] for q in min_pack.metadata['recipes']}
qmap={x['id']:x for x in pool};ix={q['id']:i for i,q in enumerate(pool)}
scores=read(S);sr=collections.defaultdict(dict)
for row in scores['rows']:
 sr[row['recipe_id']][row['material_id']]=row

def forced(ids):
 rows=[({ix[r]:1.},1.,1.) for r in ids]
 z=p.exact(p.raw(p.cost,rows),'FORCED_ACTUAL_ROUTE')
 assert z['status']=='ACTUAL_PROVEN_HIGHS_OPTIMUM'
 return {'actual_B':z['actual_B'],'actual_bpp':z['actual_bpp'],'remaining_B':CAP-z['actual_B']}
selected=[]
for gid in GIDS:
 opts=[]
 for q in pool:
  if gid not in q['groups']:continue
  for comp in q['components']:verified_path(comp)
  rr={str(mi):{'source_score':sr[q['id']][mi]['uniform_source_score'],'source_terms':sr[q['id']][mi]['uniform_components']} for mi in g[gid]['material_ids'] if mi in sr[q['id']]}
  opts.append({'id':q['id'],'decoder':q['decoder'],'descriptor_SHA':descriptor(q),'components':[{k:x[k] for k in ('role','B','sha256')} for x in q['components']],'source_diagnostic':rr,'whole_scene_forced_minimum':forced([q['id']])})
 selected.append({'group':gid,'members':g[gid]['material_ids'],'slots':g[gid]['slot_ids'],'historical_unique_source_B':g[gid]['actual_old_source_B'],'logical_texels':g[gid]['actual_logical_native_texels'],'minimum_route':min_pack.routes[g[gid]['material_ids'][0]]['id'],'source_quality_route':qual_pack.routes[g[gid]['material_ids'][0]]['id'],'options':opts})
orn=next(x for x in qmap['adaptive_ornament_raw_group8']['components'] if x['role']=='private_full_raw_physical_group_packet')
orn=parse_tiled(verified_path(orn),struct.Struct('<8sHII'),(b'OEGORW01',1),('normal','gloss','diffuse','specular'))
bux=next(x for x in qmap['adaptive_buxus_guarded_background']['components'] if x['role']=='private_full_group_guarded_background_packet')
bux=parse_tiled(verified_path(bux),struct.Struct('<8sHHHHHBBBBI'),(b'OEGADP01',1,207,4096,4096,512,4,255,128,1),('mask','color','normal','rough_metal'))
ves=T/'k2_scene_adaptive_scooter_guarded_20261230';v=read(ves/'recipe_vespa.json');vr=[]
for comp in v['components']:
 pp=verified_path(comp);vr.append({**{k:comp[k] for k in ('role','B','sha256')},'path':str(pp)})
 if not comp['role'].startswith('slot'):continue
 h=struct.Struct('<8sHHHI');bb=pp.read_bytes();mg,w,hh,ts,n=h.unpack_from(bb);assert (mg,w,hh,ts,n)==(b'OEGVES01',4096,4096,512,64);en=h.size+n*12;assert zlib.crc32(bb[:en])==struct.unpack_from('<I',bb,en)[0];o=en+4
 for off,sz,crc in struct.iter_unpack('<III',bb[h.size:en]):
  assert off==o and (sz==0 or zlib.crc32(bb[o:o+sz])==crc);o+=sz
 assert o==len(bb)
vee={x['role']:x['B'] for x in vr};vp=sum(vee.values());assert vp==296839
sym=verified_path(qmap['B-shared-formation-six']['components'][0]);bb=sym.read_bytes();hh=struct.Struct('<8sII');mg,n,crc=hh.unpack_from(bb);en=hh.size+12*n;assert mg==b'OEGSYMB1' and zlib.crc32(bb[hh.size:en])==crc;o=en;symbols=[]
for mi,off,sz in struct.iter_unpack('<III',bb[hh.size:en]):
 assert off==o and sz>0;o+=sz
 if mi==0:program=sz;continue
 a=qmap[f'A-group-{mi}'];ab=a['components'][1]['B'];ascore=sr[a['id']][mi]['uniform_source_score'];bscore=sr['B-shared-formation-six'][mi]['uniform_source_score'];assert sz>ab and bscore>ascore
 symbols.append({'material':mi,'actual_context_B':sz,'A_actual_joint_latent_B':ab,'actual_context_minus_A_B':sz-ab,'A_source_score':ascore,'B_source_score':bscore})
assert o==len(bb)
# Optimistic additive payload bounds retain the entire original A packet;
# omit ALL additional receiver code, metadata/role bytes, directory and route bits.
# Thus infeasibility at this bound disproves feasibility for these exact streams.
F=orn['actual_field_payload_B']; B=bux['actual_field_payload_B']; oc=F['diffuse']+F['specular'];vpcolor=vee['slot361.oegves']+vee['slot365.oegves'];vnormal=vee['slot363.oegves']
plans=[('g8_coupled_diffuse_spec',oc),('g8_normal',F['normal']),('g8_normal_gloss',F['normal']+F['gloss']),('g115_complete_actual_source_DDNA_slot',vnormal),('g115_coupled_diffuse_spec',vpcolor),('g8_coupled_color_and_g115_DDNA',oc+vnormal),('g207_exact_mask',B['mask']),('g207_color',B['color']),('g207_normal',B['normal']),('g207_rough_metal',B['rough_metal']),('g8_coupled_color_and_g207_rough_metal',oc+B['rough_metal']),('g115_DDNA_and_g207_rough_metal',vnormal+B['rough_metal'])]
extra=[{'hypothesis':key,'actual_existing_payload_only_B':b,'optimistic_min_scene_B':base['actual_B']+b,'remaining_B':CAP-base['actual_B']-b,'optimistic_current_quality_scene_B':qual_pack.size+b,'current_remaining_B':CAP-qual_pack.size-b,'scope':'No extra code, directory, index, or newly modified packet credited. Not a complete serialized candidate.'} for key,b in plans]
# Full direct replacement g115 cannot use A shared code savings; other A groups
# still require F16. Give replacement credit for every old group-specific blob,
# its directories AND its full old recipe metadata (even though replacement also needs metadata).
a=qmap['A-group-115'];private=sum(x['B'] for x in a['components'] if x['role']!='shared_receiver_F16');credit=private+(len(a['components'])-1)*ENTRY.size+len(jbytes(meta(a)))+1;veslower=base['actual_B']-credit+vp
res={'scope':'Actual source-only paid stream supply audit and deliberately optimistic budget bounds, no independent score/visual input, no changed production contract or candidate selection. Do not equate source proxies with visual acceptance.', 'catalog':ident(C),'source_table':ident(S),'minimum_pack':ident(M),'source_quality_pack':ident(Q),'scene_logical_texels':N,'actual_groups':147,'actual_materials':254,'actual_slots':329,'budget_B':CAP,'minimum_B':base['actual_B'],'absolute_extra_budget_B':CAP-base['actual_B'],'source_quality_extra_budget_B':CAP-qual_pack.size,'targeted_group_details':selected,'targeted_groups_old_unique_B':sum(g[i]['actual_old_source_B'] for i in GIDS),'selected_group_cost_basis':'Actual current whole scene unique common SHA ledger; forced-route HiGHS objective includes component directory and serialized recipe metadata. No additions to catalog.', 'ornament_actual_full_stream_field_ledger':orn,'buxus_actual_full_stream_field_ledger':bux,'vespa_actual_field_group_streams':vr,'vespa_actual_total_private_B':vp,'vespa_full_direct_optimistic_replacement':{'A_private_B':private,'old_group_entire_metadata_directory_and_private_credit_B':credit,'new_actual_private_B':vp,'optimistic_min_scene_B':veslower,'remaining_B':CAP-veslower,'scope':'Excludes all necessary new runtime code/adapter metadata, so this is a lower bound, not actual candidate.'},'symbolic_actual_shared_program_B':program,'symbolic_actual_context_index_header_B':en,'symbolic_actual_material_contexts':symbols,'optimistic_partial_field_bounds':extra,'decision':'Current exact existing representations cannot jointly repair multiple major source-identity groups under 0.050. A token is all fields, not decomposable. Physical SG2MR closure couples Diffuse/Spec and preserves separate DDNA/gloss semantics. Low-cost scalar-only options have no independent proof of repairing the structural/identity deficiencies, and past scalar-only tests already failed. High-cost exact source optical structures exceed all slack. No new one-field quality claim or parameter sweep. A genuinely new decomposable field representation or substantially reduced scene-wide byte floor is required.'}
print(json.dumps(res,indent=2,allow_nan=False))
