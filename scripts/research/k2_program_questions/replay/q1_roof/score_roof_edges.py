import pathlib,sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=pathlib.Path(r'D:\oegproc');sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv')]
from common import render_native,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();P=pathlib.Path(__file__).parent/'roof13_33';E=P/'one_edge_carrier'
def sha(p):return hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest()
r=json.loads((E/'frozen_edge_manifest.json').read_text());assert sha(E/'actual_edge_decode_4096.npz')==r['native_candidate_sha']
v=E/'visual';v.mkdir(exist_ok=False)
with np.load(E/'actual_edge_decode_4096.npz') as z:m={k:z[k] for k in z.files}
for view,p in zip(('ordinary','grazing82'),render_native(m)):
 im=Image.fromarray(p);im.save(v/f'{view}_reconstruction_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(v/f'{view}_reconstruction_display.png')
del m
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for view,scope in [('ordinary','flat'),('grazing82','flat'),('ordinary','mesh'),('detail','mesh'),('detail_alt_light','mesh'),('true_near','mesh'),('true_near_alt_light','mesh')]:
  if scope=='flat':a=P/'visual'/f'{view}_original_display.png';b=P/'visual'/f'{view}_reconstruction_display.png';c=v/f'{view}_reconstruction_display.png'
  else:
   base=P/('true_near_base' if view.startswith('true_near') else 'actual_mesh');a=base/f'{view}_source.png';b=base/f'{view}_reconstruction.png';c=E/'true_near_and_mesh'/f'{view}_reconstruction.png'
  with Image.open(a) as ia,Image.open(b) as ib,Image.open(c) as ic:
   q1=model.compare(ia,ib,view=view,display_scale='Matched original/base/edge display');q2=model.compare(ia,ic,view=view,display_scale='Matched original/base/edge display')
   rows.append(dict(view=view,scope=scope,source_sha=sha(a),base_sha=sha(b),edge_sha=sha(c),base_DISTS=q1,edge_DISTS=q2))
   w,h=ia.size;sheet=Image.new('RGB',(3*w,h+24),(18,20,24));d=ImageDraw.Draw(sheet)
   for j,(img,label) in enumerate([(ia,'Original source'),(ib,'1,852 B graph'),(ic,'28,058 B graph + 1D edge')]):d.text((j*w+10,6),label,fill='white');sheet.paste(img.convert('RGB'),(j*w,24))
   sheet.save(v/f'{scope}_{view}_original_base_edge_ABC.png')
  print(scope,view,q1['score'],q2['score'],flush=True)
res=dict(scope='Actual source/graph/one edge correction, no further tuning; close-up reveals retained edge motifs but missing original fine slate face structure, visually insufficient despite edge improvement',frozen_manifest_sha=sha(E/'frozen_edge_manifest.json'),packet_sha=r['actual_packet_sha'],native_sha=r['native_candidate_sha'],source_camera_sha=sha(P/'true_near_camera.json'),rows=rows)
(E/'actual_optical_receipt.json').write_text(json.dumps(res,indent=2),encoding='utf8')
