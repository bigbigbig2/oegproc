"""C6 3D wall/standing light and C8 exact same mat8 camera pairs, source DISTS only."""
from pathlib import Path
import sys,json,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'));from common import sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'));from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();BASE=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228';R=BASE/'mat215';C8=BASE/'mat8_micro';OLD=BASE/'mat8';reports={}
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for mid in (485,486):
  rd=R/f'mesh{mid}';rows=[]
  for name in ('ordinary','challenge','detail'):
   a=rd/f'{name}_source.png';b=rd/f'{name}_reconstruction.png';out=rd/f'{name}_AB.png'
   with Image.open(a) as x,Image.open(b) as y:
    assert x.size==y.size==(768,768);q=metric.compare(x,y,view=name,display_scale=f'Actual CPU Cycles 768x768 native render mesh{mid}; fixed source geometry/camera/lights; no resize; '+('fixed lamp upper detail' if name=='detail' else 'whole mesh with shared background'))
    sheet=Image.new('RGB',(1536,794),(18,20,24));ImageDraw.Draw(sheet).text((10,7),'Actual source',fill='white');ImageDraw.Draw(sheet).text((778,7),'Actual C6 decoded material',fill='white');sheet.paste(x,(0,26));sheet.paste(y,(768,26));sheet.save(out)
   q.update(reference=str(a),reconstruction=str(b),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(b));rows.append(q);print(mid,name,q['score'],flush=True)
  review=dict(verdict='VISIBLE_DEGRADATION',scope=('Actual isolated wall lantern: whole asset clearly loses metallic orange-peel/hammered microstructure even in ordinary and narrow-light views. The close-up reveals smooth altered broad highlight, missing fine ridges and oxidation. Geometry remains intact and author shading grossly similar, but not near-lossless at this distance.' if mid==485 else 'Actual isolated standing streetlight: at whole-asset distance gross geometry, painted metal and highlight pattern show encouraging visual similarity, but large common background and very small projected head dilute full-image metric. Actual upper detail reveals smoothed hammered surface and missing authored ridges/ornament grooves with changed specular response. Not near-lossless all distances.'),evidence=[str(rd/f'{n}_AB.png') for n in ('ordinary','challenge','detail')]);reports[str(mid)]=dict(render_config=json.loads((rd/'render_config.json').read_text('utf-8')),dists_quality=assess_quality(dists_measurements=rows,visual_review=review),images={p.name:sha(p) for p in rd.glob('*.png')})
 write_json(R/'summary.json',dict(inputs=json.loads((R/'inputs.json').read_text('utf-8')),meshes=reports,source_code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('prepare_streetlight.py','render_streetlight.py',Path(__file__).name)},scope='Two actual metal geometry meshes only, no separate glass/emission/in-scene lighting claim, no BC/GPU/product certification.'))
 old=json.loads((OLD/'summary.json').read_text('utf-8'));inp=json.loads((C8/'inputs.json').read_text('utf-8'));rows=[];deltas=[]
 for name,prev in zip(('ordinary','challenge','detail'),old['dists_quality']['primary_perceptual_metric']['measurements']):
  a=OLD/f'{name}_source.png';b=OLD/f'{name}_reconstruction.png';c=C8/f'{name}_reconstruction.png';assert sha(a)==inp['source_images'][name];out=C8/f'{name}_source_C6_C8_AB.png'
  with Image.open(a) as x,Image.open(b) as y,Image.open(c) as z:
   assert x.size==y.size==z.size==(768,768);q=metric.compare(x,z,view=name,display_scale='Actual unchanged C6 source CPU Cycles native768 render; same camera and lighting; C8 actual packet slope change only, no resize')
   sheet=Image.new('RGB',(2304,794),(18,20,24));dr=ImageDraw.Draw(sheet)
   for k,(lab,im) in enumerate([('Original source (same hash)',x),('C6 100097 B',y),('C8 103931 B',z)]):dr.text((768*k+10,7),lab,fill='white');sheet.paste(im,(768*k,26))
   sheet.save(out);diff=int(np.count_nonzero(np.any(np.array(y)!=np.array(z),axis=-1)))
  q.update(reference=str(a),reconstruction=str(c),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(c));rows.append(q);deltas.append(dict(view=name,C6=prev['score'],C8=q['score'],delta=q['score']-prev['score'],C6_C8_render_changed_pixels=diff));print('C8',name,deltas[-1],flush=True)
 review=dict(verdict='VISIBLE_DEGRADATION',scope='C8 restored some statistical reflection/speckle of suitable smooth chart surfaces in ordinary and off-axis whole-object views. At the fixed actual heraldic-crest detail the lost author carving/surface color and non-stationary physical groove details remain visibly softened, so cannot declare full near lossless. No DISTS hard threshold; fixed view scene only, multiple background pixels, not product certification.',evidence=[str(C8/f'{n}_source_C6_C8_AB.png') for n in ('ordinary','challenge','detail')]);write_json(C8/'summary.json',dict(inputs=inp,render_config=json.loads((C8/'render_config.json').read_text('utf-8')),dists_quality=assess_quality(dists_measurements=rows,visual_review=review),c6_c8_dists=deltas,source_code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('prepare_micro.py','render_micro.py',Path(__file__).name)},images={p.name:sha(p) for p in C8.glob('*.png')}))
