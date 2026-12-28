"""Corrected physical scalar code streams, actual matched legitimate source geometry-visible views, no quality threshold."""
import sys,json
from pathlib import Path
from PIL import Image
from chart_data_fix import ROOT,R,c,sha
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
c.restrict_cpu()
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for mi in sys.argv[1:]:
  p=R/f'mat{mi}'/'summary.json';r=json.loads(p.read_text('utf-8'));old=json.loads((c.R/f'mat{mi}'/'summary.json').read_text('utf-8'));rows=[];comparisons={}
  for v in r['native_ab']:
   f=Path(v['original_geometry_visible_display']);b=Path(v['reconstruction_geometry_visible_display']);name=v['view'];oldview=next(x for x in old['native_ab'] if x['view']==name);assert sha(f)==sha(Path(oldview['original_geometry_visible_display'])), 'Real source comparison changed'
   with Image.open(f) as im,Image.open(b) as rec:q=model.compare(im,rec,view=name,display_scale=f'Complete native {v["native_wh"]} to true geometry-visible explicit {im.size}, corrected independent physical fields')
   q.update(reference=str(f),reconstruction=str(b),reference_sha256=sha(f),reconstruction_sha256=sha(b));rows.append(q);previous=old.get('DISTS_matched',{}).get(name,{}).get('C6_geometry_visible',{}).get('score');comparisons[name]=dict(C10=q['score'],old_contaminated_C6=previous,note='Old grouping had measured physical cross-talk; different actual grid density, not an isolated perceptual comparable codec claim');print(mi,name,comparisons[name],flush=True)
  r['dists_quality']=assess_quality(dists_measurements=rows);r['comparison_actual']=comparisons;r['image_hashes']=[dict(path=str(f),sha256=sha(f)) for f in p.parent.glob('*.png')];c.write_json(p,r)
