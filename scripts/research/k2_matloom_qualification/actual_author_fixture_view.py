from pathlib import Path
from matloom.engine.main import LayeredMaterial
import hashlib,cv2,numpy as np,time,json,os
root=Path(r'D:\oegproc\open_source_refs\MatLoom'); out=Path.cwd(); f=root/'tests/data/golden_programs/traj__slate_20260909-133024-853036__program_4.dsl'; raw=f.read_bytes(); text=raw.decode(); print('fixture',len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
cv2.setNumThreads(2); m=LayeredMaterial.deserialize(text); t=time.perf_counter(); m.export(out/'full512_opencv4',width=512,height=512); full_s=time.perf_counter()-t; print('full',full_s,flush=True)
m=LayeredMaterial.deserialize(text); t=time.perf_counter(); m.export(out/'local288_opencv4',x1=112*4/512,x2=400*4/512,y1=(512-400)*4/512,y2=(512-112)*4/512,width=288,height=288); local_s=time.perf_counter()-t
rows=[]
for f2 in sorted((out/'full512_opencv4').iterdir()):
 a=cv2.imread(str(f2),-1); pp=out/'local288_opencv4'/f2.name; b=cv2.imread(str(pp),-1); a=a[128:384,128:384]; b=b[16:272,16:272]; diff=np.abs(a.astype(np.float64)-b.astype(np.float64)); rows.append(dict(name=f2.name,shape=a.shape,max=float(diff.max()),mean=float(diff.mean()),equal=float(np.mean(diff==0)),full_sha256=hashlib.sha256(f2.read_bytes()).hexdigest(),local_sha256=hashlib.sha256(pp.read_bytes()).hexdigest()))
r=dict(commit='00d80e204497770dfbf545c5217c6971aa8db215',case=str(f),program_B=len(raw),program_sha256=hashlib.sha256(raw).hexdigest(),layers=m.n_layers,full_s=full_s,local_s=local_s,native=512,page=288,central=256,scope='original author fixture only; no Bistro quality or product timing claim',maps=rows); (out/'actual_author_fixture_view_receipt.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
