"""Post-replay comparator, separate process permitted to read old paid output, never source."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('replay',type=Path);p.add_argument('old_candidate',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
x=np.load(a.replay,mmap_mode='r');y=np.load(a.old_candidate,mmap_mode='r');assert x.shape==y.shape and x.dtype==y.dtype==np.uint8
mx=np.zeros(9,np.int16);sm=np.zeros(9,np.int64);eq=np.zeros(9,np.int64);gt=np.zeros(9,np.int64);h0=hashlib.sha256();h1=hashlib.sha256()
for r in range(0,x.shape[0],128):
 u=x[r:r+128];v=y[r:r+128];h0.update(u.tobytes());h1.update(v.tobytes());d=np.abs(u.astype(np.int16)-v.astype(np.int16));mx=np.maximum(mx,d.max((0,1)));sm+=d.sum((0,1),dtype=np.int64);eq+=(d==0).sum((0,1));gt+=(d>1).sum((0,1))
n=x.shape[0]*x.shape[1]
out=dict(status='ACTUAL_EXTERNAL_OLD_PAID_GPU_VS_NEW_COLD_CPU',new_CPU_native_code_SHA=h0.hexdigest(),old_GPU_native_code_SHA=h1.hexdigest(),new_CPU_file_SHA=sha(a.replay),old_GPU_file_SHA=sha(a.old_candidate),actual_shape=list(x.shape),max_code=mx.tolist(),mean_code=(sm/n).tolist(),exact_fraction=(eq/n).tolist(),count_gt1=gt.tolist(),scope='Independent after-the-fact comparison of two paid decoders. Old native inaccessible in cold replay process. Not visual/product quality.')
a.output.write_text(json.dumps(out,indent=2)+'\n','utf8');print(json.dumps(out))
