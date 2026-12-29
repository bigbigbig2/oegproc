"""One same native full/3D cross-API visual qualification, no new parameter fit."""
from pathlib import Path
import os,sys,json,shutil,hashlib,subprocess
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(r'D:\oegproc')
W=ROOT/'artifacts/tmp_probes/k2_open_topology_20261229/D_runtime_source_audit/local_cpu_qualification/cross_api_visual'
D=W.parents[2]/'blind_D';LOCAL=W.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import save_ab,restrict_cpu
from prepare_mesh import export
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=D/'actual_decoded_2048.npz';candidate=LOCAL/'actual_same_backend_native_nine.npz'
original=json.loads((D/'independent_optical_receipt.json').read_bytes())
qualification=json.loads((LOCAL/'actual_local_runtime_receipt.json').read_bytes())
assert sha(source)==original['native_candidate_sha']==qualification['actual_original_native_stock_sha']
assert sha(candidate)==qualification['actual_source_free_generated_native_nine_sha']
assert all(x['exact_fraction']==1.0 for x in original['metrics'].values())
m=dict(np.load(source));c=dict(np.load(candidate));assert all(a.shape==c[k].shape for k,a in m.items())
v=W/'visual';native=save_ab(m,c,v)
# Verify flat originals truly match earlier frozen reference, not just numerical arrays.
for old in original['dists']:
 if old['scope']=='flat':
  f=v/f"{old['view']}_original_display.png";assert sha(f)==old['source_sha'],(str(f),sha(f),old['source_sha'])
r=W/'actual_3d';r.mkdir(exist_ok=True)
for suffix,d in original['exports']['source'].items():
 f=Path(d['path']);assert sha(f)==d['sha256']
 shutil.copyfile(f,r/f.name);assert sha(r/f.name)==d['sha256']
exports=export(c,r,'candidate')
for old in original['dists']:
 if old['scope']=='3d':
  f=D/'actual_3d'/f"{old['view']}_source.png";assert sha(f)==old['source_sha']
  shutil.copyfile(f,r/f.name);assert sha(r/f.name)==old['source_sha']
blender=ROOT/'artifacts/tmp_probes/k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/blender.exe'
src=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/encoder/render_3d.py';assert sha(src)==original['actual_render_code_sha']
s=src.read_text('utf8');old=" for arm in ('source','candidate'):";assert s.count(old)==1
# Reuse original true geometry/camera/light/material shader, execute only candidate arm.
wrapper=W/'actual_candidate_renderer.py';wrapper.write_text(s.replace(old," for arm in ('candidate',):"),'utf8',newline='\n')
with (r/'actual_render.log').open('wb') as f:
 p=subprocess.run([str(blender),'-b','-t','2','--python',str(wrapper),'--',str(r)],stdout=f,stderr=subprocess.STDOUT,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
assert p.returncode==0
cfg=json.loads((r/'actual_render_config.json').read_bytes());oldcfg=json.loads((D/'actual_3d/actual_render_config.json').read_bytes())
assert {k:y for k,y in cfg.items() if k!='renders'}=={k:y for k,y in oldcfg.items() if k!='renders'}
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for view,scope in [('ordinary','flat'),('grazing82','flat'),('ordinary','3d'),('near','3d'),('near_alt_light','3d')]:
  if scope=='flat':pa=v/f'{view}_original_display.png';pb=v/f'{view}_reconstruction_display.png'
  else:pa=r/f'{view}_source.png';pb=r/f'{view}_candidate.png'
  with Image.open(pa) as ia,Image.open(pb) as ib:
   assert ia.size==ib.size
   q=model.compare(ia,ib,view=view,display_scale='Identical native 2048 material shown at 1024' if scope=='flat' else 'Same original Cycles CPU 640 controlled physical specimen')
   w,h=ia.size;sheet=Image.new('RGB',(2*w,h+24),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,6),'A: original stock SwiftShader',fill='white');d.text((w+10,6),'B: Mesa source-free local backend',fill='white');sheet.paste(ia.convert('RGB'),(0,24));sheet.paste(ib.convert('RGB'),(w,24));out=pa.parent/f'{view}_cross_api_AB.png';sheet.save(out)
   rows.append(dict(scope=scope,source=str(pa),source_sha=sha(pa),candidate=str(pb),candidate_sha=sha(pb),comparison=str(out),comparison_sha=sha(out),**q))
   print(scope,view,q['score'],str(out),flush=True)
report=dict(scope='Actual pre-BC 2048 source material on controlled identical UV sphere not authored Bistro geometry; original stock SwiftShader native source visual reused with recorded SHAs, new Mesa same source-free shader raw/physical material backend. No code or parameter change. DISTS only auxiliary, no numeric visual veto or product pass.',actual_stock_native_sha=sha(source),actual_mesa_native_sha=sha(candidate),actual_source_frozen_visual_receipt_sha=sha(D/'independent_optical_receipt.json'),actual_local_qualification_receipt_sha=sha(LOCAL/'actual_local_runtime_receipt.json'),actual_original_render_code_sha=sha(src),actual_mechanical_candidate_only_render_code_sha=sha(wrapper),actual_blender_config=cfg,actual_candidate_texture_exports=exports,actual_native_flat_2048=native,actual_scored_views=rows)
(W/'actual_cross_api_visual_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('VISUAL_RECEIPT',sha(W/'actual_cross_api_visual_receipt.json'),flush=True)
