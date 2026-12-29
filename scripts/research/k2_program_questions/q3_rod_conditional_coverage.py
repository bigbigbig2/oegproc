"""Replay exact Q3 no-double-count conditional ironwork source costs in new receipt."""
import argparse,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();p=a.out.resolve()
    assert p.is_relative_to((ROOT/'artifacts/gate_reports').resolve()) and not p.exists()
    R=ROOT/'artifacts/gate_reports/k2_three_questions_20261229'
    q=R/'actual_Q3_scene_slot_coverage.json';b=json.loads(q.read_text('utf8'))
    I=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json'
    rows={r['im_id']:r for r in json.loads(I.read_text('utf8'))['rows']};used={v for g in b['conditional_groups'] for v in g['actual_closed_slots']}
    ids={79,81};assert not ids&used and sum(rows[i]['bytes'] for i in ids)==755886
    rod=ROOT/'artifacts/gate_reports/k2_physical_semantic_regions_20261229/window_rod/actual_visual_decision.json'
    old=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229/window_rod/actual.oegrod'
    rep=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229/window_rod_exact_bitonal_repack/actual_exact_bitonal_receipt.json'
    j=json.loads(rep.read_text('utf8'));assert j['actual_smaller_candidate']['actual_prior_frozen_packet_restored_byte_exact']
    new=Path(j['actual_smaller_candidate']['actual_path']);assert sha(old)==j['old_actual_sha'] and sha(new)==j['actual_smaller_candidate']['actual_new_packet_sha']
    r=dict(status='CONDITIONAL_NEW_REAL_IRONWORK_VISUAL_REVIEW_CANDIDATE_NO_ACCEPTED_CREDIT',source_Q3_sha=sha(q),source_inventory_sha=sha(I),source_unique_slots=sorted(ids),source_old_unique_B=755886,actual_visual_decision_sha=sha(rod),actual_original_candidate=dict(B=old.stat().st_size,sha=sha(old)),actual_exact_alternative_container=dict(B=new.stat().st_size,sha=sha(new),receipt_sha=sha(rep)),actual_accepted_product_credit_B=0,conditional=[],scope='Only if actual original candidate accepted at user visual review and future complete product qualification; previous conditional groups not accepted, no double count. Same original decoded graph by alternative bitonal exact packet restore. Extra product runtime/global/BC/Mip fees not quantified, optimistic fee model only.')
    for name,f in [('original_paid_candidate',old),('exact_same_decoded_candidate_bitonal',new)]:
        nb=f.stat().st_size;save=755886-nb;v=b['actual_corrected_conditional_scene_B']-save
        r['conditional'].append(dict(name=name,candidate_B=nb,conditional_unique_net_saving_B=save,conditional_previous_scene_plus_this_B=v,actual_conditional_bpp=v*8/b['actual_logical_native_texels'],gap_upper_B=v-b['actual_target_B'][1],gap_lower_B=v-b['actual_target_B'][0]))
    p.write_text(json.dumps(r,indent=2)+chr(10),encoding='utf8',newline=chr(10))
if __name__=='__main__':main()
