"""Real C10 nonmetal curtain mesh544 fixed native Cycles source comparison."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'));from common import sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'));from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat247_scalar';rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for name in ('ordinary','challenge','detail'):
  a=R/f'{name}_source.png';b=R/f'{name}_reconstruction.png';out=R/f'{name}_AB.png'
  with Image.open(a) as x,Image.open(b) as y:
   assert x.size==y.size==(768,768);q=metric.compare(x,y,view=name,display_scale='Actual CPU Cycles native 768x768; source mesh544 identical camera/lights; full asset or fixed detail; no resize');sheet=Image.new('RGB',(1536,794),(18,20,24));ImageDraw.Draw(sheet).text((10,7),'Actual source',fill='white');ImageDraw.Draw(sheet).text((778,7),'Actual C10 corrected material',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(768,26));sheet.save(out)
  q.update(reference=str(a),reconstruction=str(b),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(q);print(name,q['score'],flush=True)
review=dict(verdict='VISIBLE_DEGRADATION',scope='At tested ordinary and off-axis complete asset views the actual source and C10 decoded curtain look closely similar, preserving gross four-panel fold layout, tiebacks, seam color and diffuse shading. The fixed source-side close-up remains comparatively close, while the thin decorative loops/side seams and fabric appearance lose subtle sharpness and color/grazing shading detail, visible in direct comparison. This is encouraging nonmetal geometry consumer evidence, not a numeric acceptance threshold or a product guarantee; actual static 3D geometry carries much of the larger-scale curtain shape. No dynamic lighting, product BC or GPU runtime validation.',evidence=[str(R/f'{n}_AB.png') for n in ('ordinary','challenge','detail')]);write_json(R/'summary.json',dict(inputs=json.loads((R/'inputs.json').read_text('utf-8')),render_config=json.loads((R/'render_config.json').read_text('utf-8')),dists_quality=assess_quality(dists_measurements=rows,visual_review=review),source_code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('prepare_curtain.py','render_curtain.py',Path(__file__).name)},images={p.name:sha(p) for p in R.glob('*.png')}))
