from pathlib import Path
import sys,json
from PIL import Image,ImageDraw
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_program_capacity_20261229/mat215_capacity10';R=ROOT/'artifacts/gate_reports/k2_program_capacity_20261229/mat215_capacity10'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'src')]
from common import sha,write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();old=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat215';c10=old.with_name('mat215_scalar');c33=old.parent.parent/'k2_intrinsic_relief_20261228/C33_pptbf';rows=[]
inputs=json.loads((R/'render_inputs.json').read_text())
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for mid in (485,486):
  d=R/f'mesh{mid}';a0=old/f'mesh{mid}';c0=c10/f'mesh{mid}'
  cfg=json.loads((d/'render_config.json').read_text());oldcfg=json.loads((c0/'render_config.json').read_text())
  assert all(cfg[k]==oldcfg[k] for k in ('blender','device','engine','samples','denoise','seed','resolution','threads','view_transform','lights','geometry','camera_views'))
  for v in ('ordinary','detail','challenge'):
   a=a0/f'{v}_source.png';b=d/f'{v}_reconstruction.png';assert sha(a)==inputs['actual_source_refs'][str(mid)]['actual_source_views'][v]
   with Image.open(a) as x,Image.open(b) as y:
    assert x.size==y.size==(768,768);p=d/f'{v}_source_paid_program_AB.png';sheet=Image.new('RGB',(1536,794),(18,20,24));dr=ImageDraw.Draw(sheet)
    for i,(lab,im) in enumerate([('Original authored source',x),('Actual Q1 diagnostic 104,828 B',y)]):dr.text((768*i+10,7),lab,fill='white');sheet.paste(im,(768*i,26))
    sheet.save(p);q=metric.compare(x,y,view=v,display_scale='Actual authored mesh fixed source-only optical views, same native 768 CPU Cycles')
   q.update(mesh=mid,view=v,source_sha=sha(a),candidate_sha=sha(b),comparison=str(p));rows.append(q);print(mid,v,q['score'],flush=True)
write_json(R/'actual_real_quality.json',dict(actual_packet_sha=sha(W/'actual.oegmlp'),measurements=rows,scope='DISTS auxiliary; true fixed source authored meshes and optics; visual not automated veto.'))
