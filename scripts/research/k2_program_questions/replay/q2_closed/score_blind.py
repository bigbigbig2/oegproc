"""Independent final blind perceptual diagnostics only. No encoder tuning."""
from pathlib import Path
import sys,json
import blind_encode as b
from PIL import Image,ImageDraw
from oegproc.judge.dists_metric import dists_evaluator
w=b.W
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for tag in 'ABC':
  out=w/tag;rows=[]
  for view,scope in [('ordinary','full_flat'),('grazing82','full_flat'),('ordinary','actual_3d'),('near','actual_3d'),('near_alt_light','actual_3d')]:
   if scope=='full_flat':a=out/'visual'/f'{view}_original_display.png';z=out/'visual'/f'{view}_reconstruction_display.png'
   else:a=out/'actual_3d'/f'{view}_source.png';z=out/'actual_3d'/f'{view}_candidate.png'
   with Image.open(a) as ia,Image.open(z) as ib:
    assert ia.size==ib.size
    q=model.compare(ia,ib,view=view,display_scale='Same fixed full 1024 display' if scope=='full_flat' else 'Same actual Cycles CPU 640 rendered optical specimen')
    rows.append(dict(scope=scope,source_sha=b.sha(a),candidate_sha=b.sha(z),**q))
    ww,hh=ia.size;sheet=Image.new('RGB',(ww*2,hh+24),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,6),'Anonymous original',fill='white');d.text((ww+10,6),'Frozen source-independent candidate',fill='white');sheet.paste(ia.convert('RGB'),(0,24));sheet.paste(ib.convert('RGB'),(ww,24));sheet.save(a.parent/f'{view}_actual_blind_AB.png')
   print(tag,scope,view,q['score'],flush=True)
  b.write_json(out/'independent_dists_final.json',dict(actual_packet_sha=b.sha(out/'frozen_candidate.oegblind'),actual_final_candidate_native_sha=b.sha(out/'cpu_port_native_nine.npz'),actual_perceptual_diagnostics=rows,scope='Always CPU actual frozen official DISTS; auxiliary relative perceptual score, not acceptance. No encoder reads scores. Synthetic author program benchmark has concrete optical specimen but no production scene geometry.'))
