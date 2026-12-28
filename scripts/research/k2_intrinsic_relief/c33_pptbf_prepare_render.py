"""C33 actual real consumer preparation. Reuse C10 same original source geometry and views."""
from pathlib import Path
import sys,json,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import sha,write_json,restrict_cpu
from c33_pptbf_qualify import W,R
restrict_cpu();cv2.setNumThreads(2)
u=np.load(W/'reconstructed_u8.npy',mmap_mode='r')
BW=ROOT/'artifacts/tmp_probes/k2_chart_3d_20261228/mat215';BR=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228/mat215'
C10=BR.with_name('mat215_scalar')
def save(a,n):
    p=W/n;a=np.rint(np.clip(a,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);return sha(p)
nx=u[:,:,3].astype(np.float32)/127.5-1;ny=u[:,:,4].astype(np.float32)/127.5-1;nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));ll=np.sqrt(nx*nx+ny*ny+nz*nz)
normal=np.stack([nx/ll,ny/ll,nz/ll],axis=-1)*.5+.5
files={'color':save(u[:,:,:3].astype(np.float32)/255,'reconstruction_color.png'),'normal':save(normal,'reconstruction_normal.png'),'arm':save(np.stack([u[:,:,6],u[:,:,5],u[:,:,7]],axis=-1).astype(np.float32)/255,'reconstruction_arm.png')}
refs={}
for mid in (485,486):
    od=BR/f'mesh{mid}';b=C10/f'mesh{mid}'
    refs[str(mid)]={'mesh_sha256':sha(BW/f'source_mesh{mid}.npz'),'source_images':{n:sha(od/f'{n}_source.png') for n in ('ordinary','challenge','detail')},'c10_images':{n:sha(b/f'{n}_reconstruction.png') for n in ('ordinary','challenge','detail')},'reference_configs':{p.name:sha(p) for p in od.glob('render_config*.json')}}
write_json(R/'render_inputs.json',dict(source_same=True,packet_sha256=sha(W/'actual.oegppt'),actual_reconstruction_sha256=sha(W/'reconstructed_u8.npy'),texture_sha256=files,refs=refs,scope='Same actual original authored geometry and fixed source C6/C10 camera and optical settings. Only actual serialized C33 normal changes.'))
