"""Summarize the fixed independent actual authored-mesh visual qualification."""
from pathlib import Path
import argparse,json
from mesh_cohort import CASES
from prepare_bistro_eval import EVAL,new_run,sha

OBS={
 '5_64':'Original brick pits, smoother slab surfaces and local directional weathering lost; actual reconstructed brick is patterned artificial embossing with weak mortar. Ordinary arrangement preserved, near/challenge noticeably wrong.',
 '5_opt':'Same authored close brick view remains artificial raised grid/texture and missing original edge glints. No convincing qualitative improvement after source-only code search.',
 '215_64':'Actual streetlight hammered sheen changed to large false glossy glints, dark noisy ridges and spurious chromatic texture on stem; original coherent hammered finish not recovered.',
 '215_opt':'Fixed-budget search shows no stable improvement of the authored mesh DISTS comparisons; source-only physical objective barely improved. Prior visible false texture remains a candidate risk, no user approval.',
 '15_192':'Actual iron rod silhouette is severely fragmented and blown into noisy thresholded white alpha/normal fragments; continuous thin authored shapes missing even at the higher token rate.',
 '207_192':'Outer hedge silhouette and general color remain, but real close authored mesh shows severe clustered block-like leaves, changed gaps and lost individual leaf microstructure.'
}
def read(p):return json.loads(Path(p).read_bytes())
def main():
 p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prior=a.prior.resolve();ph=sha(prior);assert not a.out.exists()
 allrows=[]
 for label,(mi,rate) in CASES.items():
  d=EVAL/str(mi)
  if rate=='opt':
   candidate=d/'sourceopt_independent'/'candidate_native.npz';packet=d/'sourceopt_rate064'/'candidate_source_optimized.oeght';src_control=d/'sourceopt_rate064'/'actual_source_optimization_receipt.json'
  else: candidate=d/f'rate_{rate:03d}'/'candidate_native.npz';packet=candidate.parent/'candidate.oeght';src_control=None
  _,h,w=new_run(mi,4,candidate);f=w/'independent_eval_receipt.json';r=read(f);assert r['actual_candidate_sha']==h
  assert r['actual_storage']['actual_local_packet_B']==packet.stat().st_size and r['actual_storage']['packet_files'][0]['sha256']==sha(packet) and r['actual_storage']['shared_static_files'][0]['sha256']==ph
  prep=read(w/'prepare_receipt.json');rr=read(w/'render_receipt.json');assert r['actual_prepare_sha']==sha(w/'prepare_receipt.json') and r['actual_render_sha']==sha(w/'render_receipt.json')
  rows=[]
  for row in r['actual_visual_rows']:
   if row['scope']!='actual_authored_mesh':continue
   for name in ('source','candidate','comparison'):
    q=row[name];assert sha(q['path'])==q['sha256'] and Path(q['path']).stat().st_size==q['actual_B']
   rows.append(row)
  allrows.append(dict(case=label,material=mi,actual_packet_B=packet.stat().st_size,actual_bpp=8*packet.stat().st_size/(prep['actual_native_hw'][0]*prep['actual_native_hw'][1]),actual_packet_sha=sha(packet),actual_receipt_path=str(f),actual_receipt_sha=sha(f),actual_source_control_sha=sha(src_control) if src_control else None,alpha_mode=prep['actual_alpha_mode'],actual_3d_rows=rows,actual_independent_agent_observation=OBS[label],user_visual_verdict='NOT_REVIEWED',accepted_product=False))
 assert sum(len(q['actual_3d_rows']) for q in allrows)==28
 rec=dict(status='STOP_FROZEN_LOCAL_TOKEN_MECHANISM_AFTER_REAL_VISUAL_AND_SAME_RATE_SEARCH',actual_prior_B=prior.stat().st_size,actual_prior_sha=ph,cases=allrows,actual_authored_mesh_image_pairs=28,actual_product_accepted_savings_B=0,scope='Actual authored scene geometry, ordinary and near/alternate lighting, real MASK opacity. All 28 native rendered source/candidate pairs use original source and paid packet output; no full-scene/gating/BC performance claims. DISTS auxiliary only; human visual judgment remains open. These specific failed shared trained decoder and fixed-mask search evidence do not restrict arbitrary different neural/program representation research.')
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n','utf8');print('ACTUAL_MESH_FINAL',a.out,sha(a.out),flush=True)
if __name__=='__main__':main()
