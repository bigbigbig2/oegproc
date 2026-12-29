"""Q3 exact source-slot accounting, no visual acceptance inferred. Per-material aliases and same source replacement deduplicated."""
from pathlib import Path
import json,collections,hashlib,math
ROOT=Path(__file__).resolve().parents[3];ART=ROOT/'artifacts/gate_reports';Q=ART/'k2_three_questions_20261229';Q.mkdir(exist_ok=True)
C=ART/'k2_chart_coverage_20261228/scene_census.json';I=ART/'k2_intrinsic_relief_20261228'
INV=I/'C35_source_variants/actual_source_slot_inventory.json'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 census=read(C);inventory=read(INV)['rows'];slots={x['im_id']:x for x in inventory}
 assert len(slots)==329 and sum(x['bytes'] for x in slots.values())==census['unique_slot_bytes']==32580564
 old=census['old_scene_B'];tex=census['logical_texels'];goals=census['goal_B'];binding=old-sum(x['bytes'] for x in slots.values())
 def closed(mats):return sorted(i for i,x in slots.items() if set(x['referencing_materials']) and set(x['referencing_materials'])<=set(mats))
 def add(tag,ids,new,old_expected,scope,groups):
  assert ids and all(i in slots for i in ids)
  b=sum(slots[i]['bytes'] for i in ids);assert b==old_expected,(tag,b,old_expected,ids)
  groups.append(dict(label=tag,actual_closed_slots=ids,actual_old_unique_B=b,actual_candidate_B=new,conditional_delta_B=b-new,visual_status=scope))
 oldsum=read(ART/'k2_cross_category_campaign_20261228/summary.json')['scene']
 groups=[]
 for lab,mi,k in [('V2 real hedge',207,0),('C10 mat247 curtain',247,1),('C11 mat246 glossy curtain',246,2),('C11 mat51 main door',51,3)]:
  x=oldsum['conditional_positive_candidate_set'][k];add(lab,closed([mi]),x['new'],x['old'],'prior conditional real candidate only',groups)
 x=oldsum['conditional_positive_candidate_set'][4];add('C13 alias wood', [145],x['new'],x['old'],'prior conditional real candidate only',groups)
 prev=read(I/'campaign_summary.json')
 for x in prev['actual_shared_pairs']:
  m=x['materials'];led=x['ledger']
  # C42 same exactly closed original slots as C20 105/106. Replace previous candidate COST, never subtract old source cost twice.
  if m==[105,106]:
   q=read(I/'C42_artist_bark/actual_pair_packet_ledger.json')
   assert q['actual_old_closed_B']==led['conditional_old_unique_union_B']
   add('C42 bark replaces C20 same group',closed(m),q['actual_bytes'],q['actual_old_closed_B'],'C42 visual conditional; supersedes previous actual C20 28568B only',groups)
  else:add('C20 '+str(m),closed(m),led['actual_bytes'],led['conditional_old_unique_union_B'],'prior hypothesis incl source visual unresolved; not accepted',groups)
 g38=read(I/'C38_source_crack_profiles/mat35/summary.json')['ledger'];add('C38 roof source crack profile',closed([35]),g38['actual_bytes'],398757,'C38 visual conditional, not accepted',groups)
 used=set()
 for g in groups:
  ids=set(g['actual_closed_slots']);assert not used&ids,('Double counted source slots',g,used&ids)
  used|=ids
 replaced=sum(slots[i]['bytes'] for i in used);new=sum(g['actual_candidate_B'] for g in groups);remaining=old-replaced+new
 assert remaining==22479142
 # Actual remaining source field expense by canonical role and original texture family ID.
 roles=collections.defaultdict(lambda:dict(all_B=0,already_conditional_old_B=0,unresolved_old_B=0,slot_count=0,unresolved_slot_count=0))
 families={}
 for i,x in slots.items():
  role=x['role'];r=roles[role];r['all_B']+=x['bytes'];r['slot_count']+=1
  if i in used:r['already_conditional_old_B']+=x['bytes']
  else:
   r['unresolved_old_B']+=x['bytes'];r['unresolved_slot_count']+=1
   f=families.setdefault(x['group'],dict(actual_old_unresolved_B=0,source_slots=[],roles=collections.Counter(),material_users=set()))
   f['actual_old_unresolved_B']+=x['bytes'];f['source_slots'].append(i);f['roles'][role]+=x['bytes'];f['material_users'].update(x['referencing_materials'])
 fam=[]
 for name,f in families.items():
  f.update(group=name,roles=dict(f['roles']),material_users=sorted(f['material_users']));fam.append(f)
 fam.sort(key=lambda f:-f['actual_old_unresolved_B'])
 unr=sum(x['bytes'] for i,x in slots.items() if i not in used)
 def threshold(base,target,k):return (base-target)/(1-1/k)
 # For remaining source groups, only their direct old expense is available to replace; prior conditional packet costs remain fixed.
 model=[]
 for k in (5,10,20,40,100):
  for bpp,target in zip((.025,.050),goals):
   required=threshold(remaining,target,k);oldneed=threshold(old,target,k)
   n=0;s=0
   for f in fam:
    n+=1;s+=f['actual_old_unresolved_B']
    if s>=required:break
   model.append(dict(target_bpp=bpp,k=k,required_old_source_B_from_scratch=oldneed,fraction_of_old_full_B=oldneed/old,required_additional_unresolved_source_B_after_all_conditional=required,fraction_of_actual_unresolved_source_B=required/unr,feasible_even_with_all_unresolved_at_k=required<=unr,number_of_top_remaining_source_families_for_optimistic_model=n if required<=unr else None,top_families_actual_old_B=s,scope='Homogeneous k-fold replacement of actual old source slot expense, no new sharing/Mip or visual guarantee.'))
 q=dict(status='ACTUAL_SCENE_SLOT_COVERAGE_AUDIT_NOT_PRODUCT',actual_source_census_sha=sha(C),actual_inventory_sha=sha(INV),actual_logical_native_texels=tex,actual_old_comparator_B=old,actual_old_binding_B=binding,actual_target_B=goals,
  actual_product_accepted_savings_B=0,conditional_groups=groups,actual_distinct_conditional_source_slots=len(used),actual_conditional_old_unique_B=replaced,actual_conditional_candidate_packets_B=new,actual_corrected_conditional_scene_B=remaining,actual_corrected_conditional_scene_bpp=remaining*8/tex,
  actual_conditional_gap_upper_B=remaining-goals[1],actual_conditional_gap_lower_B=remaining-goals[0],actual_unresolved_source_B=unr,roles=roles,actual_unresolved_source_families=fam,actual_model=model,
  important_correction='Earlier strategic_checkpoint_C44 counted C42 as additive to prior C20 although C20 already included same 105/106 source group. Correct actual replacement removes 28568B old hypothetical candidate and adds 17505B new; no duplicated old source slot charge. Earlier evidence remains historical with explicit correction. None accepted product savings.')
 p=Q/'actual_Q3_scene_slot_coverage.json';p.write_text(json.dumps(q,indent=2,ensure_ascii=False)+'\n','utf8')
 print('Q3_ACTUAL',old,tex,replaced,new,remaining,remaining*8/tex,unr,'sha',sha(p))
 print('ROLES',dict(roles))
 for x in fam[:18]:print('UNRESOLVED',x['group'],x['actual_old_unresolved_B'],x['roles'],x['material_users'])
 for x in model:
  if x['k']==20:print('MODEL',x)
if __name__=='__main__':main()
