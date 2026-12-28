"""Actual source foliage mesh and old paid V2 material plus author alpha MASK; new real consumer witness only."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'))
from chart_coverage import export_real_mesh,c
W=ROOT/'artifacts/tmp_probes/k2_leaf_pose_20261228/mesh_v2';R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228/mesh_v2';W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
sc,md,m=c.canonical_source(207);assert md['alpha_mode']=='MASK' and md['alpha_cutoff']==.5
C=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials'];old=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228/structural_v2'
out=np.load(old/'decoded.npy',mmap_mode='r');assert out.shape==(4096,4096,10)
export_real_mesh(sc,md,m,out[:,:,:9],W,R,207,next(q for q in C if q['mat']==207))
source_alpha=np.array(Image.open(sc.base_dir/sc.gltf['images'][md['slots']['bc']]['uri']).convert('RGBA'))[:,:,3];Image.fromarray(source_alpha).save(W/'source_alpha.png');Image.fromarray(out[:,:,9]).save(W/'reconstruction_alpha.png')
c.write_json(R/'alpha_contract.json',dict(alpha_cutoff=.5,source_alpha_sha256=c.sha(W/'source_alpha.png'),actual_decoded_alpha_sha256=c.sha(W/'reconstruction_alpha.png'),actual_packet_sha256=c.sha(old/'mat207_structural_v2.oegsprite'),actual_packet_B=(old/'mat207_structural_v2.oegsprite').stat().st_size,physical_source_identity='Same original authored mesh TBN and paid old V2 actual 9+alpha map',source_material_double_sided=md['double_sided']))
