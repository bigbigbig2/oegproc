"""Actual full-native and legitimate input-geometry visible matched DISTS, compare C4 at identical mask and scale."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image
from chart_codec import ROOT,R,AUD,write_json,sha,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();C4=ROOT/'artifacts/gate_reports/k2_adaptive_atlas_20261228'
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for mi in sys.argv[1:]:
  rep=R/f'mat{mi}';p=rep/'summary.json';s=json.loads(p.read_text('utf-8'));active=np.load(AUD/f'geometry_chart_ids_mat{mi}.npy',mmap_mode='r')!=0;assert s['geometry']['all_role_uv_identical'];assert int(active.sum())==round(s['geometry']['active_fraction']*active.size)
  results={}
  for item in s['native_ab']:
   v=item['view'];src=Path(item['original_geometry_visible_display']);rec=Path(item['reconstruction_geometry_visible_display']);old=C4/f'mat{mi}'/f'{v}_reconstruction_native.png';old_disp=rep/f'{v}_C4_geometry_visible_display.png';full=rep/f'{v}_full_AB_display.png'
   with Image.open(old) as im:a=np.array(im);a[~active]=48;Image.fromarray(a).resize(tuple(item['display_wh']),Image.Resampling.LANCZOS).save(old_disp)
   with Image.open(item['display_ref']) as im,Image.open(item['display_rec']) as re:w,h=im.size;sheet=Image.new('RGB',(w*2,h));sheet.paste(im,(0,0));sheet.paste(re,(w,0));sheet.save(full);item['full_display_AB']=str(full)
   results[v]={}
   for nm,a,b in [('C6_geometry_visible',src,rec),('C4_geometry_visible',src,old_disp),('C6_unmasked',Path(item['display_ref']),Path(item['display_rec']))]:
    with Image.open(a) as im,Image.open(b) as re:q=model.compare(im,re,view=v,display_scale=f'Complete native {item["native_wh"]} to explicit matched {im.size}; {nm}. Geometry mask (if named) from legitimate source geometry, not frozen evaluator.')
    q.update(reference=str(a),reconstruction=str(b),reference_sha256=sha(a),reconstruction_sha256=sha(b));results[v][nm]=q;print(mi,v,nm,q['score'],flush=True)
  s['DISTS_matched']=results;s['image_hashes']=[{'path':str(x),'sha256':sha(x)} for x in rep.glob('*.png')];write_json(p,s)
