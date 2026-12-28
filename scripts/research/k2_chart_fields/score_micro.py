"""Measured C8 actual rendered whole same geometry-visible DISTS, no numeric veto."""
import json
from pathlib import Path
from PIL import Image
from chart_micro import REP,R,write_json,sha,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();p=REP/'summary.json';r=json.loads(p.read_text('utf-8'));b=json.loads((R/'mat8/summary.json').read_text('utf-8'));rows=[];comp={}
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for v in r['native_ab']:
  a=Path(v['original_geometry_visible_display']);c=Path(v['reconstruction_geometry_visible_display']);view=v['view']
  with Image.open(a) as im,Image.open(c) as rec:d=model.compare(im,rec,view=view,display_scale=f'Complete native 4096x4096 geometry-visible matched {im.size}; legitimate source geometry only, fixed display scale')
  d.update(reference=str(a),reconstruction=str(c),reference_sha256=sha(a),reconstruction_sha256=sha(c));rows.append(d);before=b['DISTS_matched'][view]['C6_geometry_visible']['score'];comp[view]=dict(C6=before,C8=d['score'],delta=d['score']-before);print(view,comp[view],flush=True)
r['dists_quality']=assess_quality(dists_measurements=rows,visual_review={'verdict':'VISIBLE_DEGRADATION','scope':'Actual complete geometry-visible ordinary and grazing comparison: C8 restores much of original fine metallic slope/specular speckle on eligible mostly-flat chart interiors, especially rings and planar panels, without changing base geometry or structure. Author fine albedo, flower-carving and edge slope/detail remain visibly softened; whole near-lossless not certified. The improved high-frequency component is a meaningful observation not a numeric threshold.','evidence':[v['geometry_visible_AB'] for v in r['native_ab']]});r['same_view_C6_comparison']=comp;r['image_sha256_ledger']=[dict(path=str(f),sha256=sha(f)) for f in REP.glob('*.png')];write_json(p,r)
