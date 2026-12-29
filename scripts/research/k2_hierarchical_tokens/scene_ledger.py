"""Conservative whole-scene conditional byte ledger, actual packets only, no visual acceptance."""
from pathlib import Path
import argparse,json,hashlib,math
from prepare_bistro_eval import GROUPS,BASE,EVAL
from packet import Packet
SCENE_OLD=32601747
SCENE_TEXELS=1050988544
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    a=argparse.ArgumentParser();a.add_argument('--prior',type=Path,required=True);a.add_argument('--out',type=Path,required=True);arg=a.parse_args()
    prior=arg.prior.resolve();out=arg.out.resolve();assert prior.is_file() and not out.exists() and out.is_relative_to(BASE.resolve())
    h=sha(prior);global_bytes=prior.stat().st_size;assert global_bytes<=4194304
    seen=set()
    for _,_,slots,_,_ in GROUPS:assert not seen.intersection(slots);seen.update(slots)
    rates=[]
    for rate in (0,64,192):
        groups=[]
        for name,mats,slots,old,hw in GROUPS:
            rows=[];missing=[]
            for mi in mats:
                d=EVAL/str(mi)/f'rate_{rate:03d}';p=d/'candidate.oeght';rc=d/'actual_decode_receipt.json'
                allrc=EVAL/str(mi)/'actual_native_receipt.json'
                if not all(x.is_file() for x in (p,rc,allrc)):
                    missing.append(mi);continue
                s=read(rc);g=read(allrc);actual=p.stat().st_size;ph=sha(p);pack=Packet(p,expected_model_sha=h)
                assert pack.qp_index==(0,64,192).index(rate) and ph==s['source_private_packet_sha'] and actual==s['real_bytes'] and g['shared_prior_sha']==h and g['shared_prior_B']==global_bytes
                assert (pack.height,pack.width)==hw
                checks=s['actual_independent_page_checks']
                rows.append({'mi':mi,'actual_packet_path':str(p),'actual_paid_B':actual,'actual_packet_sha':ph,'source_sha':g['actual_source_canonical_u8_sha'],'all_self_overlap_code_checks':checks,'local_decode_seconds':s['actual_decoder_seconds'],'visual_status':'NOT_REVIEWED'})
            paid=sum(r['actual_paid_B'] for r in rows)
            # Shared source baseline counted once, every independently emitted alias packet counted separately.
            groups.append({'group':name,'unique_original_slots':slots,'actual_group_old_B':old,'logical_native_texels':math.prod(hw),'actual_all_alias_packet_B':paid,'private_bpp_on_conservative_unique_denominator':8*paid/math.prod(hw) if not missing else None,'complete_all_alias_M0_packets':not missing,'actual_alias_packets':rows,'missing_materials':missing,'no_visual_credit':True})
        complete=[r for r in groups if r['complete_all_alias_M0_packets']]
        local=sum(r['actual_all_alias_packet_B'] for r in complete);old=sum(r['actual_group_old_B'] for r in complete);texels=sum(r['logical_native_texels'] for r in complete)
        total=SCENE_OLD-old+local+global_bytes if complete else None
        rates.append({'fine_active':rate,'complete_groups':len(complete),'complete_old_B':old,'actual_aggregate_M0_private_B':local,'actual_conservative_unique_native_texels':texels,'complete_M0_private_bpp':8*local/texels if texels else None,'complete_M0_bpp_with_whole_global_prior':8*(local+global_bytes)/texels if texels else None,'hypothetical_full_scene_M0_B_only_if_all_complete_groups_visually_accepted':total,'hypothetical_full_scene_M0_bpp':8*total/SCENE_TEXELS if complete else None,'actual_product_accepted_savings_B':0,'groups':groups})
    rec={'scope':'Actual verified M0 source-independent packet bytes, one actual shared prior, every material alias charged independently; no automatic visual endorsement. Whole-scene conditional bound holds existing non-replaced baseline plus actual new packets, excludes new Mip/BC and extra scene routing cost not yet implemented. Historical original scene binding charge retained. All product gates unchanged.','actual_shared_prior_path':str(prior),'actual_shared_prior_B':global_bytes,'actual_shared_prior_sha':h,'global_prior_scene_amortized_bpp':8*global_bytes/SCENE_TEXELS,'actual_original_scene_B':SCENE_OLD,'actual_original_scene_logical_native_texels':SCENE_TEXELS,'goal_upper_B':math.floor(.050*SCENE_TEXELS/8),'goal_lower_B':math.floor(.025*SCENE_TEXELS/8),'rates':rates}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rec,indent=2)+'\n','utf8')
    for r in rates:print(r['fine_active'],r['complete_groups'],r['actual_aggregate_M0_private_B'],r['complete_M0_private_bpp'],r['hypothetical_full_scene_M0_B_only_if_all_complete_groups_visually_accepted'])
if __name__=='__main__':main()
