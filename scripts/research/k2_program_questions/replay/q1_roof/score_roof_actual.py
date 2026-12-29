"""Final roof optical and source profile diagnostics after actual packet frozen."""
import hashlib,pathlib,sys,json
import numpy as np
from PIL import Image,ImageDraw
ROOT=pathlib.Path(r'D:\oegproc');sys.path.insert(0,str(ROOT/'src'))
from oegproc.judge.dists_metric import dists_evaluator
P=pathlib.Path(__file__).parent/'roof13_33'
def sha(p):return hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest()
r=json.loads((P/'actual_frozen_roof_manifest.json').read_text())
assert sha(P/'actual_roof13_33.otg')==r['packet_sha256'] and sha(P/'actual_decoded_4096.npz')==r['native_sha256']
k=json.loads((ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/Q1_real_roof13_33_source/actual_source_shingle_structure.json').read_text())
c=np.load(P/'actual_decoded_4096.npz');N=4096;y=((np.arange(N)+.5)/N-k['source_y_phase'])*12;bins=np.floor((y%1)*256).astype(int)
q=np.bincount(bins,weights=c['ny'].mean(1),minlength=256)/np.maximum(np.bincount(bins,minlength=256),1)
t=np.array(k['actual_y_profile_256']);prof=dict(source_profile=t.tolist(),candidate_profile=q.tolist(),source_peak=float(t.max()),source_trough=float(t.min()),candidate_peak=float(q.max()),candidate_trough=float(q.min()),correlation=float(np.corrcoef(t,q)[0,1]),candidate_stats={x:{'mean':float(c[x].mean()),'std':float(c[x].std())} for x in ('nx','ny','rough','ao','metal','aux')})
del c
results=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for view,scope in [('ordinary','flat'),('grazing82','flat'),('ordinary','mesh'),('detail','mesh'),('detail_alt_light','mesh')]:
  if scope=='flat':a=P/'visual'/f'{view}_original_display.png';b=P/'visual'/f'{view}_reconstruction_display.png'
  else:a=P/'actual_mesh'/f'{view}_source.png';b=P/'actual_mesh'/f'{view}_reconstruction.png'
  with Image.open(a) as ia,Image.open(b) as ib:
   rr=model.compare(ia,ib,view=view,display_scale='Same full native 4096 material at 1024 display' if scope=='flat' else 'Same actual authored Bistro TBN mesh 768 Cycles CPU')
   results.append(dict(scope=scope,source_sha=sha(a),candidate_sha=sha(b),**rr))
   w,h=ia.size;sheet=Image.new('RGB',(2*w,h+24),(18,20,24));d=ImageDraw.Draw(sheet);d.text((10,6),'Original',fill='white');d.text((w+10,6),'Actual native candidate',fill='white');sheet.paste(ia.convert('RGB'),(0,24));sheet.paste(ib.convert('RGB'),(w,24));sheet.save(a.parent/f'{view}_actual_roof_AB.png')
  print(scope,view,rr['score'],flush=True)
out=dict(scope='Research actual visual comparison, not product pass',native_packet_sha=r['packet_sha256'],native_candidate_sha=r['native_sha256'],manifest_sha=sha(P/'actual_frozen_roof_manifest.json'),physical_profile=prof,dists=results,original_TBN_mesh_config_sha=sha(P/'actual_mesh'/'render_config.json'))
(P/'actual_optical_receipt.json').write_text(json.dumps(out,indent=2),encoding='utf8')
