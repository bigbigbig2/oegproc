"""Exact original source asset namespace expense, not conjectural algorithm applicability."""
import json,collections,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
A=ROOT/'artifacts/gate_reports'
I=A/'k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json'
Q=A/'k2_three_questions_20261229/actual_Q3_scene_slot_coverage.json'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    inv=read(I)['rows'];q=read(Q);used={x for g in q['conditional_groups'] for x in g['actual_closed_slots']}
    assert len(inv)==329 and sum(x['bytes'] for x in inv)==32580564
    buckets=collections.defaultdict(lambda:dict(old_B=0,remaining_B=0,slots=0,remaining_slots=0,role_bytes=collections.Counter()))
    def namespace(uri):
        x=uri.split('/')
        if x[0]=='objects':return '/'.join(x[:3])
        if x[:3]==['textures','shared','tiling']:return '/'.join(x[:3])
        if x[:3]==['textures','shared','decals'] or x[:2]==['textures','decals']:return 'textures/decals'
        return 'textures/other'
    for x in inv:
        b=buckets[namespace(x['uri'])];b['old_B']+=x['bytes'];b['slots']+=1;b['role_bytes'][x['role']]+=x['bytes']
        if x['im_id'] not in used:b['remaining_B']+=x['bytes'];b['remaining_slots']+=1
    old=q['actual_old_comparator_B'];goals=q['actual_target_B'];base=q['actual_corrected_conditional_scene_B'];unr=q['actual_unresolved_source_B']
    assert sum(x['old_B'] for x in buckets.values())==old-q['actual_old_binding_B']
    assert sum(x['remaining_B'] for x in buckets.values())==unr
    til=buckets['textures/shared/tiling'];obj=sum(x['old_B'] for k,x in buckets.items() if k.startswith('objects/'));objrem=sum(x['remaining_B'] for k,x in buckets.items() if k.startswith('objects/'))
    rows=[]
    for k in (5,10,20,100):
        for t in goals:
            # Optimistic only: make every remaining generic tiling slot entirely free, all prior conditionals accepted, no extra shared/Mip overhead.
            left=base-til['remaining_B'];need=(left-t)/(1-1/k)
            rows.append(dict(k=k,target_B=t,scene_if_all_remaining_tiling_free_B=left,additional_old_non_tiling_B_needed=max(0,need),share_of_remaining_non_tiling_source=max(0,need)/(unr-til['remaining_B']),scope='Assume all earlier conditional evidence accepted and every still-remaining tiling slot free; non-tiling old source homogeneous k-fold rate reduction, not achieved.'))
    r=dict(status='ACTUAL_ASSET_NAMESPACE_COVERAGE_BOUND',actual_inventory_sha=sha(I),actual_Q3_sha=sha(Q),actual_namespaces=dict(buckets),actual_object_source_B=obj,actual_object_remaining_B=objrem,actual_total_tiling_old_B=til['old_B'],actual_tiling_remaining_B=til['remaining_B'],actual_scene_if_all_original_tiling_free_without_other_replacements_B=old-til['old_B'],actual_models=rows,scope='Actual URI namespace charge, not a claim that object textures are unprogrammable or all tiling textures are solvable. The research must eventually cover assets beyond shared tiling; no visual qualification/scene credit.')
    out=Q.with_name('actual_Q3_asset_namespace_coverage.json');out.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
    print('ACTUAL',obj,objrem,til,'ALL_TILING_FREE',old-til['old_B'],'SHA',sha(out))
    for x in rows:
        if x['k']==20:print(x)
if __name__=='__main__':main()
