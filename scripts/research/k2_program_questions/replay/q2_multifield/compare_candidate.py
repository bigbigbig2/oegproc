"""Frozen graph candidate vs independent anonymous observation. CPU DISTS and fixed optical sphere."""
import argparse,pathlib,sys,json,subprocess,hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=pathlib.Path(r'D:\oegproc')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import save_ab,restrict_cpu
from prepare_mesh import export
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
def sha(p):return hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--observation',type=pathlib.Path,required=True);p.add_argument('--candidate-dir',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
 manifest=a.candidate_dir/'candidate_receipt.json';rec=json.loads(manifest.read_text());assert rec['status']=='SUCCESS'
 cand=a.candidate_dir/'native_fields.npz';packet=a.candidate_dir/'candidate.oegcan';assert sha(cand)==rec['native_npz_sha256'] and sha(packet)==rec['packet_sha256']
 m=dict(np.load(a.observation));c=dict(np.load(cand));keys=('albedo','nx','ny','rough','metal','ao','aux')
 assert set(m)==set(c)==set(keys) and all(x.shape==c[k].shape and np.isfinite(x).all() and np.isfinite(c[k]).all() for k,x in m.items())
 assert m['nx'].shape==(2048,2048),'Full independent optical evidence requires native2048 (not 256 preview)'
 a.out.mkdir(parents=True,exist_ok=False)
 metrics={k:dict(MAE=float(np.mean(np.abs(x-c[k]))),max_abs=float(np.max(np.abs(x-c[k]))),exact_fraction=float(np.mean(x==c[k]))) for k,x in m.items()}
 v=a.out/'visual';save_ab(m,c,v)
 r=a.out/'actual_3d';r.mkdir()
 exports={'source':export(m,r,'source'),'candidate':export(c,r,'candidate')}
 blender=ROOT/'artifacts/tmp_probes/k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64/blender.exe'
 script=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/encoder/render_3d.py'
 assert sha(script)=='11c7cb6b0f67c2a013c6f6d4a6edac7085da7dc96ba5265986ce177140bccfa9'
 with (r/'render.log').open('wb') as f:
  rc=subprocess.run([str(blender),'-b','-t','2','--python',str(script),'--',str(r)],stdout=f,stderr=subprocess.STDOUT,timeout=480,creationflags=subprocess.CREATE_NO_WINDOW)
 assert rc.returncode==0 and (r/'actual_render_config.json').is_file(),'Actual optical sphere render failed; see retained log'
 rows=[]
 with dists_evaluator(device='cpu',cpu_threads=2) as model:
  for view,scope in [('ordinary','flat'),('grazing82','flat'),('ordinary','3d'),('near','3d'),('near_alt_light','3d')]:
   if scope=='flat': pa=v/f'{view}_original_display.png';pb=v/f'{view}_reconstruction_display.png'
   else: pa=r/f'{view}_source.png';pb=r/f'{view}_candidate.png'
   with Image.open(pa) as ia,Image.open(pb) as ib:
    assert ia.size==ib.size
    q=model.compare(ia,ib,view=view,display_scale='Same native 2048 maps; fixed 1024 display' if scope=='flat' else 'Same actual Cycles CPU 640 optical specimen')
    rows.append(dict(scope=scope,source_sha=sha(pa),candidate_sha=sha(pb),**q))
    w,h=ia.size;sheet=Image.new('RGB',(w*2,h+24),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,6),'Anonymous original',fill='white');d.text((w+10,6),'Frozen candidate',fill='white');sheet.paste(ia.convert('RGB'),(0,24));sheet.paste(ib.convert('RGB'),(w,24));sheet.save(pa.parent/f'{view}_actual_AB.png')
   print(scope,view,q['score'],flush=True)
   # Save each actual score so interruption never requires prior render or score recomputation.
   (a.out/'actual_dists_incremental.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
 report=dict(scope='Independent optical diagnostic only; fixed controlled UV sphere, not original scene mesh, DISTS auxiliary and not visual verdict',candidate_manifest_sha256=sha(manifest),native_observation_sha256=sha(a.observation),native_candidate_sha256=sha(cand),candidate_packet_sha256=sha(packet),metrics=metrics,actual_render_code_sha256=sha(script),actual_render_config_sha256=sha(r/'actual_render_config.json'),actual_exports=exports,dists=rows)
 (a.out/'independent_optical_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
