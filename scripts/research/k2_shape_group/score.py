"""C5 author DISTS and matched-mask visual decision. No new encoding or tuning."""
from pathlib import Path
import sys,json
from PIL import Image
from shape_group import ROOT,R,sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'))
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();s=json.loads((R/'summary.json').read_text('utf-8'));rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for name in ('ordinary','grazing82'):
  a=R/f'{name}_original_display.png';b=R/f'{name}_reconstruction_display.png'
  with Image.open(a) as x, Image.open(b) as y:
   assert x.size==y.size==(1024,1024);q=metric.compare(x,y,view=name,display_scale='Matched whole material 1024x1024 display from native 2048x2048 renders; actual MASK .5 over same background')
  q.update(reference=str(a),reconstruction=str(b),reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(q);print(name,q['score'],flush=True)
s['dists_quality']=assess_quality(dists_measurements=rows,visual_review={'verdict':'VISIBLE_DEGRADATION','scope':'The real periodic crossed lattice frequency/phase and roughly circular silhouette are correctly recovered, including genuine thin specular cross-line structures at grazing. However source asymmetric circular-band/grid domain boundaries, sharp double-ring profiles and authored oxidation are materially blurred; the reconstructed flat annular plate acquires obvious periodic dark dimples due to repeated micro exemplar. These defects are visible at matched whole-material normal and grazing scale. No pixel-equality threshold or DISTS numeric pass was used. Stop the tested radial-gate + repeated-micro mechanism, not all shape-coordinate representations.','evidence':[str(R/n) for n in ('ordinary_AB_display.png','grazing82_AB_display.png','alpha_AB_display.png')]});s['decision']='Negative visual result at real target budget. Actual source-determined periodic and radial geometry useful, but compact global radial gate and repeated source residual failed actual authored asymmetry/micro quality. Do not tune or iterate C5.';s['provenance']['score_code_sha256']=sha(__file__);write_json(R/'summary.json',s)
