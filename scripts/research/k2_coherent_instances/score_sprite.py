"""Pinned DISTS same-scale source-free rendered observations, no automatic quality thresholds."""
from pathlib import Path
import json,sys
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';R=ROOT/'artifacts/gate_reports/k2_coherent_instances_20261228';sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,sha,write_json
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();r=json.loads((R/'semantic_sprite_result.json').read_text('utf-8'));records=[]
with dists_evaluator(device='cpu',cpu_threads=2) as m:
 for name in ('ordinary','grazing82'):
  a=R/f'{name}_original_display.png';b=R/f'{name}_reconstruction_display.png'
  with Image.open(a) as x,Image.open(b) as y:
   assert x.size==y.size==(1024,1024);rec=m.compare(x,y,view=name,display_scale='Matched 1024x1024 whole native 4096x4096 render with actual glTF MASK alphaCutoff 0.5 and same gray background; explicit Lanczos display reduction')
   rec.update(reference=str(a),reconstruction=str(b),reference_sha256=sha(a),reconstruction_sha256=sha(b));records.append(rec)
  print(name,rec['score'],flush=True)
review=dict(verdict='VISIBLE_DEGRADATION',scope='Assistant observed ordinary and 82-degree grazing source vs sprite reconstruction at complete matched view. Dense canopy appears close in gross color, coverage and outline, but source layered irregular leaf facets, directionally attached branches, and thin standalone bare twigs differ visibly: synthesis has smaller clustered/fragmented repeating leaf patterns, fills some source gaps, thickens stems and adds leaves to otherwise bare twig. This is not a global threshold, pixel identity gate, or human-certified product result.',evidence=[str(R/'ordinary_AB_display.png'),str(R/'grazing82_AB_display.png')]);r['dists_quality']=assess_quality(dists_measurements=records,visual_review=review);write_json(R/'semantic_sprite_result.json',r)
_,md,ref=canonical_source(207);rec=np.load(W/'mat207_decoded_9plus_alpha.npy',mmap_mode='r'); raw=np.array(Image.open(ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds').convert('RGBA'));a=raw[:,:,3]>=128;b=rec[:,:,9]>=128
# Compare actual visible distribution, not paired normal pixels (phase independent).
def stats(x,y,m):
 xx=x[m].astype(np.float32);yy=y[m].astype(np.float32);rad=np.sqrt(xx*xx+yy*yy);return dict(nx_mean=float(xx.mean()),ny_mean=float(yy.mean()),nx_std=float(xx.std()),ny_std=float(yy.std()),xy_length_p50_p95=np.quantile(rad,[.5,.95]).tolist(),xy_outside_unit_fraction=float((rad>1).mean()))
r['normal_visibility_distribution']=dict(source=stats(ref['nx'],ref['ny'],a),reconstruction=stats(rec[:,:,3].astype(np.float32)/127.5-1,rec[:,:,4].astype(np.float32)/127.5-1,b),scope='Source and reconstructed visible masks independently; not a paired pixel loss.')
r['native_files']={k:{p:str(R/f'{k}_{p}_native.png') for p in ('original','reconstruction')} for k in ('albedo','ordinary','grazing82')}
write_json(R/'semantic_sprite_result.json',r); print('normal distribution',r['normal_visibility_distribution'],flush=True)