"""Optical comparison after candidate manifest exists; never call from encoder."""
import argparse, pathlib, sys, json, subprocess, hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=pathlib.Path(r'D:\oegproc')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import save_ab,restrict_cpu
from prepare_mesh import export
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
def sha(p): return hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest()
p=argparse.ArgumentParser();p.add_argument('source',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args()
manifest=a.out/'candidate_frozen_manifest.json';rec=json.loads(manifest.read_text());cand=a.out/'actual_decoded_2048.npz'
assert sha(cand)==rec['actual_native_reconstruction_sha256'] and sha(a.out/'actual_program.otg')==rec['packet_sha256']
m=dict(np.load(a.source));c=dict(np.load(cand));assert all(x.shape==c[k].shape for k,x in m.items())
metrics={k:dict(MAE=float(np.mean(np.abs(x-c[k]))),max_abs=float(np.max(np.abs(x-c[k]))),exact_fraction=float(np.mean(x==c[k]))) for k,x in m.items()}
v=a.out/'visual';save_ab(m,c,v)
r=a.out/'actual_3d';r.mkdir(exist_ok=False)
exports={'source':export(m,r,'source'),'candidate':export(c,r,'candidate')}
blender=ROOT/'artifacts/tmp_probes/k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/blender.exe'
script=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/encoder/render_3d.py'
with (r/'render.log').open('wb') as f:
 rc=subprocess.run([str(blender),'-b','-t','2','--python',str(script),'--',str(r)],stdout=f,stderr=subprocess.STDOUT,timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
assert rc.returncode==0
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for view,scope in [('ordinary','flat'),('grazing82','flat'),('ordinary','3d'),('near','3d'),('near_alt_light','3d')]:
  if scope=='flat': pa=v/f'{view}_original_display.png';pb=v/f'{view}_reconstruction_display.png'
  else: pa=r/f'{view}_source.png';pb=r/f'{view}_candidate.png'
  with Image.open(pa) as ia,Image.open(pb) as ib:
   q=model.compare(ia,ib,view=view,display_scale='Same physical native 2048 maps; fixed 1024 display' if scope=='flat' else 'Same actual Cycles CPU 640 optical specimen')
   rows.append(dict(scope=scope,source_sha=sha(pa),candidate_sha=sha(pb),**q))
   w,h=ia.size;sheet=Image.new('RGB',(2*w,h+24),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,6),'Anonymous original',fill='white');d.text((w+10,6),'Frozen candidate',fill='white');sheet.paste(ia.convert('RGB'),(0,24));sheet.paste(ib.convert('RGB'),(w,24));sheet.save(pa.parent/f'{view}_actual_blind_AB.png')
report=dict(scope='Independent optical diagnostics only, controlled UV sphere not actual scene, no product acceptance',manifest_sha=sha(manifest),native_source_sha=sha(a.source),native_candidate_sha=sha(cand),packet_sha=rec['packet_sha256'],metrics=metrics,actual_render_code_sha=sha(script),exports=exports,dists=rows)
(a.out/'independent_optical_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(dict(metrics=metrics,dists=rows),indent=2))
