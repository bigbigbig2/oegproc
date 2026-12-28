"""Independent original DISTS on native 768px CPU Cycles image pairs."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'));from common import sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'));from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();R=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat8';W=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat8';rows=[];configs=[json.loads((R/n).read_text('utf-8')) for n in ('render_config.json','render_config_detail.json')]
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for name in ('ordinary','challenge','detail'):
  a=R/f'{name}_source.png';b=R/f'{name}_reconstruction.png';out=R/f'{name}_AB.png'
  with Image.open(a) as x,Image.open(b) as y:
   assert x.size==y.size==(768,768);q=metric.compare(x,y,view=name,display_scale='Actual CPU Cycles 768x768 native render; same source mesh/camera/lights; no resize; '+('fixed source crest close-up' if name=='detail' else 'full asset incl shared background'))
   sheet=Image.new('RGB',(1536,794),(18,20,24));ImageDraw.Draw(sheet).text((10,7),'Actual source',fill='white');ImageDraw.Draw(sheet).text((778,7),'Actual C6 decoded material',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(768,26));sheet.save(out)
  q.update(reference=str(a),reconstruction=str(b),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(q);print(name,q['score'],flush=True)
review=dict(verdict='VISIBLE_DEGRADATION',scope='Full-asset ordinary and off-axis narrow-light views match overall appearance closely: whole geometry, flowerpots, balustrade, metallic ornament and general reflectance retained. Those full views contain much common background and small rendered parts. Real close-up reveals softened author weathering, carved groove normal detail, flower petals and broader/noisy altered highlight shapes. Explicitly distance-conditioned useful quality signal only; cannot declare near-lossless at close viewing. Does not erase prior C6 native UV ordinary/grazing82 sensitivity failure; no dynamic lighting, BC, GPU-runtime, or product certification.',evidence=[str(R/f'{n}_AB.png') for n in ('ordinary','challenge','detail')]);s=dict(inputs=json.loads((R/'inputs.json').read_text('utf-8')),render_config=configs,dists_quality=assess_quality(dists_measurements=rows,visual_review=review),source_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},images={p.name:sha(p) for p in R.glob('*.png')});write_json(R/'summary.json',s)
