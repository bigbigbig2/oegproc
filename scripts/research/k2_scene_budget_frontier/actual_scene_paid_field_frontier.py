"""Exact selected 171-candidate scene byte frontier from actual paid packet headers.
Reads ONLY actual OEGHSC01 bytes, paid original binding conversion and slot
header/CRC fields. No source images, decoded pixels, evaluator, new encoder,
optimizer or renderer. Every unique digest charged once. 'Zero' cases are
optimistic arithmetic counterfactuals, not feasible or visual candidates.
"""
from pathlib import Path
import sys,hashlib,json,collections,struct,zlib,ctypes
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'))
from bundle import Bundle,HEAD,ENTRY
from basis_replay import BasisReplay
try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except Exception:pass
P=T/'k2_scene_incremental_source_merge_20261230/actual_fixed_171_compilation/actual_primary_source_quality_0050.oegsc';EXPECTED='783f16d124036c0bacc262a37a129681bb9400dd0e323a580e824c0299354378';FAIL={5,8,15,25,51,199,202,207,215,231}
CAP50=6568678;CAP25=3284339;DIRECT={'oeg_hbs_source_slot_v1','oeg_hbs_tiled_source_slot_v1'};BASIS=DIRECT|{'source_glyph_opacity_basis_v1','oeg_hbs_joint_color_layers_v1'}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(P)==EXPECTED;b=Bundle(P);assert b.size==6561178 and len(b.groups)==147 and len(b.routes)==254 and len(b.slots)==329
for h in b.blobs:b.verify_blob(h)
# Paid binding only (no field or native decode).
rx=BasisReplay(b,T/'k2_intrinsic_relief_20261228/C32b_effective_surface/original_lerc/lerc',EXPECTED);md=rx.md;assert len(md)==254
# Channel semantic sets derived from the exact paid binding, not old source inventory.
sem=collections.defaultdict(lambda:collections.defaultdict(set));uses=collections.defaultdict(list)
def put(i,j,tag):sem[i][j].add(tag)
for mi,m in md.items():
 wf=m['workflow'];alpha=m['alpha_mode']
 for role,i in m['slots'].items():
  if role not in ('bc','nm','mr','oc'):continue
  i=int(i);uses[i].append({'material':mi,'role':role,'workflow':wf,'alpha_mode':alpha})
  if role=='bc':
   for j in range(3):put(i,j,'RGB_diffuse_or_basecolor')
   if alpha in ('MASK','BLEND'):put(i,3,'Aux_alpha_coverage')
  elif role=='nm':
   for j in (0,1):put(i,j,'normal_XY')
   if wf=='ddna':put(i,3,'roughness_from_gloss')
  elif role=='mr':
   if wf=='metallic_roughness':put(i,1,'roughness_from_gloss_or_direct');put(i,2,'metallic_direct')
   else:
    for j in range(3):put(i,j,'RGB_specular_linked_SG2MR')
    if wf=='specular_glossiness':put(i,3,'roughness_from_gloss')
  elif role=='oc':put(i,0,'AO')
assert set(sem)==b.slots
# Real reference closure: count actual component SHA once and keep every role consumer.
refs=collections.defaultdict(list)
for q in b.metadata['recipes']:
 for x in q['components']:refs[x['sha256']].append({'recipe':q['id'],'family':q['decoder'],'groups':q['groups'],'role':x['role']})
assert set(refs)==set(b.blobs) and b.metadata['binding_sha'] in refs
S=struct.Struct('<8sHHHBB');F=struct.Struct('<BBI');TIL=struct.Struct('<8sHHHHBB4sI');TE=struct.Struct('<QII');GL=struct.Struct('<8sHHBBH');GE=struct.Struct('<II')
MODES={0:'exact_constant',1:'exact_zstd',2:'exact_png',3:'lerc_native',4:'openjpeg_native',5:'bounded_constant',6:'mask_palette_png'}

def semantic(i,mask):
 if i==65534:return 'RGB_shared_author_color_factors'
 v=set()
 for j in range(4):
  if mask&(1<<j):
   assert j in sem[i],(i,j,dict(sem[i]));v|=sem[i][j]
 if len(v)==1:return next(iter(v))
 return 'mixed_field:'+','.join(sorted(v))

def add(a,k,n):a[k]+=n

def slot(raw,expected_i,expected_mask=None):
 mg,w,h,im,mask,n=S.unpack_from(raw);assert mg==b'OEGHBS01' and im==expected_i and 0<w<=16384 and 0<h<=16384 and 1<=count(mask)<=4 and 1<=n<=4
 if expected_mask is not None:assert expected_mask==mask
 o=S.size;seen=0;rec=[]
 for _ in range(n):
  fm,mode,sz=F.unpack_from(raw,o);o+=F.size;assert sz>0 and o+sz<=len(raw)-4 and mode in MODES and fm&mask==fm and not fm&seen and count(fm) in (1,3);seen|=fm;rec.append({'mask':fm,'mode':MODES[mode],'field':semantic(im,fm),'B':sz});o+=sz
 assert seen==mask and o+4==len(raw) and zlib.crc32(raw[:-4])==struct.unpack_from('<I',raw,o)[0]
 overhead=S.size+n*F.size+4;assert overhead+sum(x['B']for x in rec)==len(raw)
 return (w,h,mask),rec,overhead

def count(i):return int(i).bit_count()

def tiled(raw,expected_i):
 mg,w,h,i,t,live,const,v,n=TIL.unpack_from(raw);assert mg==b'OEGHBT01' and i==expected_i and t==512 and 0<w<=16384 and 0<h<=16384 and count(live)>0 and const&live==const
 var=live&~const;nx=(w+511)//512;ny=(h+511)//512;assert n==(nx*ny if var else 0);ds=TIL.size+n*TE.size;at=ds+4;assert at<=len(raw) and zlib.crc32(raw[:ds])==struct.unpack_from('<I',raw,ds)[0];fs=[];nested=0
 # Constant values sit in fixed header, charge as tile index/header; flag their actual semantics separately.
 for j,(off,size,crc) in enumerate(TE.iter_unpack(raw[TIL.size:ds])):
  assert off==at and size>0 and at+size<=len(raw);rr=raw[at:at+size];assert zlib.crc32(rr)==crc;hw,a,over=slot(rr,i,var);assert hw[:2]==(min(512,w-(j%nx)*512),min(512,h-(j//nx)*512));nested+=over;fs+=a;at+=size
 assert at==len(raw);outer=ds+4;assert outer+nested+sum(x['B']for x in fs)==len(raw)
 return {'physical_fields':fs,'header_index_B':outer,'nested_slot_headers_B':nested,'tiles':n,'native_wh':[w,h],'live_mask':live,'constant_mask':const,'constant_semantics':semantic(i,const) if const else None}

def glyph(raw):
 mg,w,h,bl,rad,n=GL.unpack_from(raw);assert (mg,w,h,bl,rad,n)==(b'OEGGLY01',2048,512,8,2,5);end=GL.size+n*GE.size;at=end+4;assert zlib.crc32(raw[:end])==struct.unpack_from('<I',raw,end)[0]
 labels=('exact_binary_G4_support','exact_edge_alpha','conditional_opacity_means','Mip_repair_block_flags','exact_Mip_repair_blocks');fs=[]
 for label,(sz,crc) in zip(labels,GE.iter_unpack(raw[GL.size:end])):
  v=raw[at:at+sz];assert len(v)==sz and zlib.crc32(v)==crc;fs.append({'field':'Aux_alpha_coverage','mode':label,'B':sz,'mask':8});at+=sz
 assert at==len(raw);return {'physical_fields':fs,'header_index_B':end+4,'nested_slot_headers_B':0}

blobs=[];family=collections.Counter();sum_all=collections.Counter();direct_fields=collections.Counter();direct_group_exclusive=collections.Counter();direct_group_exclusive_remaining=collections.Counter();direct_remaining=collections.Counter();broad_fields=collections.Counter();broad_remaining=collections.Counter();direct_mode=collections.defaultdict(collections.Counter);broad_mode=collections.defaultdict(collections.Counter);group_field=collections.defaultdict(collections.Counter);group_all=collections.Counter();group_field_remaining=collections.defaultdict(collections.Counter);shared_payload=0;exclusive_fail=0;cross_family=0
for h,rr in sorted(refs.items()):
 nb=b.blobs[h][1];fams={v['family']for v in rr};groups={g for v in rr for g in v['groups']};roles={v['role']for v in rr};failed=groups<=FAIL;shared=len(groups)>1;fam=next(iter(fams)) if len(fams)==1 else 'cross_family_shared';family[fam]+=nb
 if failed:exclusive_fail+=nb
 if shared:shared_payload+=nb
 else:group_all[next(iter(groups))]+=nb
 if len(fams)>1:cross_family+=nb
 raw=None;infos=None;i=None;typ=None
 sids={int(k.split(':')[1])for k in roles if k.startswith('slot:') and k.split(':')[1].isdigit()}
 if sids:
  assert len(sids)==1 and all(k.startswith('slot:') for k in roles);i=next(iter(sids));raw=b.blob(h)
  if raw[:8]==b'OEGHBS01':
   (w,hh,mask),f,over=slot(raw,i);infos={'physical_fields':f,'header_index_B':over,'nested_slot_headers_B':0,'native_wh':[w,hh],'live_mask':mask};typ='whole_slot'
  elif raw[:8]==b'OEGHBT01':infos=tiled(raw,i);typ='tiled_slot'
  else:raise RuntimeError((i,raw[:8]))
 elif 'joint_color_factors' in roles:
  assert roles=={'joint_color_factors'};infos=tiled(b.blob(h),65534);typ='tiled_joint_color_factors';i=65534
 elif 'glyph_alpha:187' in roles:
  assert roles=={'glyph_alpha:187'};infos=glyph(b.blob(h));typ='glyph_alpha';i=187
 elif 'joint_color_matrix' in roles:
  assert roles=={'joint_color_matrix'};raw=b.blob(h);assert len(raw)==140 and raw[:8]==b'OEGCLR01' and zlib.crc32(raw[:-4])==struct.unpack_from('<I',raw,136)[0];infos={'physical_fields':[{'field':'RGB_shared_author_color_parameters','mode':'paid_color_matrix','B':140,'mask':7}],'header_index_B':0,'nested_slot_headers_B':0};typ='color_matrix'
 elif h==b.metadata['binding_sha']:typ='fixed_paid_scene_material_binding'
 elif any(k.startswith('reference_') or k.startswith('fixed_global_basis_') for k in roles):typ='paid_reference_code'
 elif all(k=='shared_receiver_F16' for k in roles):typ='shared_joint_nine_field_receiver'
 elif all(k.startswith('material:') for k in roles):typ='private_joint_nine_field_latents'
 elif all(':chart2' in k for k in roles):typ='mixed_chart_private'
 elif all(':crack_profile' in k for k in roles):typ='mixed_crack_profile_private'
 elif roles=={'exact_mask.oegirbt'}:typ='ironwork_exact_mask_private'
 elif roles=={'normal.oegirsa'}:typ='ironwork_normal_atlas_private'
 elif roles=={'rough.oegirs'}:typ='ironwork_roughness_private'
 elif roles=={'group.oegirg'}:typ='ironwork_group_metadata_private'
 else:typ='other_mixed_private_or_shared'
 direct=fam in DIRECT;broad=fams<=BASIS;full_fields=collections.Counter();by_mode=collections.defaultdict(collections.Counter)
 if infos:
  for x in infos['physical_fields']:full_fields[x['field']]+=x['B'];by_mode[x['field']][x['mode']]+=x['B']
  if infos['header_index_B']:full_fields['whole_or_tiled_header_index_crc']+=infos['header_index_B']
  if infos['nested_slot_headers_B']:full_fields['nested_tile_inner_slot_headers']+=infos['nested_slot_headers_B']
 else:full_fields[typ]+=nb
 assert sum(full_fields.values())==nb
 sum_all.update(full_fields)
 if direct:
  direct_fields.update(full_fields)
  if not shared:
   direct_group_exclusive.update(full_fields)
   if not failed:direct_group_exclusive_remaining.update(full_fields)
  if not failed:direct_remaining.update(full_fields)
  for k,v in by_mode.items():direct_mode[k].update(v)
 if broad:
  broad_fields.update(full_fields)
  if not failed:broad_remaining.update(full_fields)
  for k,v in by_mode.items():broad_mode[k].update(v)
 if not shared:
  k=next(iter(groups));group_field[k].update(full_fields)
  if not failed:group_field_remaining[k].update(full_fields)
 blobs.append({'SHA':h,'actual_B':nb,'semantic_type':typ,'slot':i,'group_owners':sorted(groups),'families':sorted(fams),'roles':sorted(roles),'actual_ref_count':len(rr),'field_cost_B':dict(full_fields),'field_stream_mode_B':{k:dict(v) for k,v in by_mode.items()},'slot_layout':{k:v for k,v in infos.items()if k!='physical_fields'} if infos else None,'excluded_by_optimistic_historical_low_visual_zero':failed})
assert sum(sum_all.values())==sum(v[1]for v in b.blobs.values())==6414017 and sum(family.values())==6414017
assert sum(family[x]for x in DIRECT)==sum(direct_fields.values())==3533216
assert sum(direct_group_exclusive.values())==3523888,(sum(direct_group_exclusive.values()),direct_group_exclusive)
assert exclusive_fail==735724
H=HEAD.size;DIR=ENTRY.size*len(b.blobs);META=b.prefix-H-DIR;assert (H,DIR,META)==(30,16952,130179) and H+DIR+META+sum(sum_all.values())==b.size
# Arithmetic after generously zeroing the WHOLE exclusive payload of the 10 historical failures, retaining ALL indices/roles and the shared data.
remaining=b.size-exclusive_fail;gap=remaining-CAP25;assert gap==2541115

def bucket(f):
 out=collections.Counter()
 for k,n in f.items():
  if k.startswith('RGB_'):tag='all_color_RGB_and_color_factors'
  elif k=='normal_XY':tag='normal_XY'
  elif k.startswith('roughness') or k=='metallic_direct':tag='roughness_gloss_metal_direct'
  elif k=='Aux_alpha_coverage' or k=='AO':tag='AO_Aux_alpha'
  elif k.startswith('mixed_field:'):tag='mixed_uncertain_coupled'
  else:tag='headers_index_and_code_or_other'
  out[tag]+=n
 return dict(out)

def cf(f):
 v=bucket(f);r=[]
 choices=[['all_color_RGB_and_color_factors'],['normal_XY'],['AO_Aux_alpha'],['roughness_gloss_metal_direct'],['all_color_RGB_and_color_factors','normal_XY'],['all_color_RGB_and_color_factors','normal_XY','AO_Aux_alpha'],['all_color_RGB_and_color_factors','normal_XY','AO_Aux_alpha','roughness_gloss_metal_direct'],list(v)]
 for a in choices:
  savings=sum(v.get(k,0) for k in a);r.append({'zero_categories':a,'actual_remaining_selected_field_B_assumed_zero':savings,'hypothetical_remaining_scene_B':remaining-savings,'remaining_shortfall_B':remaining-savings-CAP25})
 return r
# The disjoint 147 group partition: exact exclusive payload, shared remains explicitly separate.
assert sum(group_all.values())+shared_payload==6414017
# Additional disjoint optimistic union: all actual A-group joint latents+receiver and known negative groups free.
A_GROUPS={g for q in b.metadata['recipes'] if q['decoder']=='original_group4_pulse9' for g in q['groups']};union=A_GROUPS|FAIL
azero=sum(v['actual_B'] for v in blobs if set(v['group_owners'])<=A_GROUPS);uzero=sum(v['actual_B'] for v in blobs if set(v['group_owners'])<=union);assert (len(A_GROUPS),len(union),azero,uzero)==(28,32,1564919,2006699)
uzremain=b.size-uzero;uzgap=uzremain-CAP25;assert (uzremain,uzgap)==(4554479,1270140)
# Existing direct routes are disjoint from A; only known negative group exclusions affect these direct bytes.
assert not any(set(v['group_owners'])&A_GROUPS for v in blobs if set(v['families'])<=DIRECT)
# Actual group names originate solely in the paid binding. Report high fee field concentration,
# not inferred physical transform fit or free replacement potential.
physical_concentration={}
for field in ('normal_XY','RGB_diffuse_or_basecolor','RGB_specular_linked_SG2MR','Aux_alpha_coverage'):
 ids=[g for g in b.groups if g not in FAIL and b.routes[min(mi for mi in b.routes if g in b.routes[mi]['groups'])]['decoder'] in BASIS]
 z=sorted(((g,group_field[g][field]) for g in ids),key=lambda k:k[1],reverse=True);top=z[:10];total=sum(n for _,n in z);physical_concentration[field]={'top10_B':sum(n for _,n in top),'remaining_broad_basis_group_exclusive_B':total,'top10_fraction':sum(n for _,n in top)/total if total else 0,'top10_groups':[{'group':g,'actual_exclusive_field_B':n,'paid_material_names':[md[mi]['name'] for mi,q in b.routes.items() if g in q['groups']]} for g,n in top]}
out={'status':'ACTUAL_CORRECTED_171_SCENE_SERIALIZED_FIELD_BUDGET_FRONTIER','scope':'Actual paid bytes/headers only; no new algorithms, no source pixels, no independent visual eval. Fee-zero hypotheticals not actual feasible candidates or theory lower bounds. Shared dependencies paid exactly once. Field semantics derived from actual paid bindings; coupled raw SpecGloss RGB separated from diffuse and not mislabeled metallic.', 'actual_pack':{'path':str(P),'SHA':EXPECTED,'B':b.size,'groups':len(b.groups),'materials':len(b.routes),'slots':len(b.slots),'unique_blobs':len(b.blobs)},'actual_reconciliation':{'header_B':H,'directory_B':DIR,'metadata_B':META,'unique_blob_payload_B':sum(sum_all.values()),'total_B':b.size,'cross_family_shared_blob_payload_B':cross_family,'shared_across_groups_payload_B':shared_payload,'exclusive_group_payload_B':sum(group_all.values())},'actual_scene_logical_texels':b.metadata['full_scene_logical_texels'],'target_0050_B':CAP50,'target_0025_B':CAP25,'actual_remaining_0050_B':CAP50-b.size,'actual_shortfall_0025_B':b.size-CAP25,'historical_low_visual_groups':sorted(FAIL),'actual_exclusive_failed_group_payload_B':exclusive_fail,'after_zero_all_that_payload_remaining_B':remaining,'after_zero_all_that_payload_shortfall_0025_B':gap,'optimistic_zero_all_pulse_groups_and_known_negative_union':{'actual_pulse_group_ids':sorted(A_GROUPS),'actual_union_group_ids':sorted(union),'actual_pulse_exclusive_payload_B':azero,'actual_union_exclusive_payload_B':uzero,'after_zero_union_remaining_B':uzremain,'after_zero_union_shortfall_0025_B':uzgap,'additional_required_fraction_of_remaining_direct_normal_if_only_normal':uzgap/direct_remaining['normal_XY'],'remaining_shortfall_if_all_remaining_direct_RGB_also_free_B':uzgap-direct_remaining['RGB_diffuse_or_basecolor']-direct_remaining['RGB_specular_linked_SG2MR']},'remaining_physical_field_concentration':physical_concentration,'actual_decoder_family_exclusive_and_cross_family_payload_B':dict(family),'all_unique_actual_field_or_mixed_payload_B':dict(sum_all),'direct_whole_and_tiled_family_exclusive_actual_B':sum(direct_fields.values()),'direct_field_cost_B':dict(direct_fields),'actual_direct_group_exclusive_B':sum(direct_group_exclusive.values()),'actual_direct_group_exclusive_field_B':dict(direct_group_exclusive),'actual_direct_group_exclusive_remaining_B':dict(direct_group_exclusive_remaining),'actual_direct_family_shared_between_multiple_groups_B':sum(direct_fields.values())-sum(direct_group_exclusive.values()),'direct_mode_by_physical_field_B':{k:dict(v)for k,v in direct_mode.items()},'direct_remaining_after_low_visual_zero_B':dict(direct_remaining),'direct_remaining_buckets_B':bucket(direct_remaining),'direct_remaining_necessary_fraction_if_only_direct_cost_can_drop':gap/sum(direct_remaining.values()),'direct_remaining_optimistic_field_zero_counterfactual':cf(direct_remaining),'broad_basis_family_including_shared_color_glyph_and_shared_code_cost_B':dict(broad_fields),'broad_basis_remaining_after_low_visual_zero_B':dict(broad_remaining),'broad_basis_remaining_buckets_B':bucket(broad_remaining),'broad_basis_remaining_optimistic_field_zero_counterfactual':cf(broad_remaining),'actual_group_exclusive_field_ledgers':[{ 'group':k,'exclusive_B':group_all[k],'historical_low_visual':k in FAIL,'fields':dict(group_field[k]),'direct_or_color_glyph_basis_route':b.routes[min(mi for mi in b.routes if k in b.routes[mi]['groups'])]['decoder'] in BASIS} for k in sorted(b.groups)],'actual_per_unique_blob_field_ledger':blobs,'decision':'Even making all ten known low-visual group-exclusive bytes free leaves a major absolute gap. To reach 0.025, query which real remaining high-fee fields/cross-category mechanisms can remove ~2.54 MB, not just repair current failed groups. Actual fee does not prove replaceability; existing color/normal/alpha cost is a target for genuine physical observability evidence, not a claim that it can vanish.'}
print(json.dumps(out,indent=2,allow_nan=False))
