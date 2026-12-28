"""C10: actual fixed physical scalar packet; reuse original C6 exact source mesh and prior renders.
No source render repeated; prepare only actual new canonical decoded 16-bit input textures.
"""
from pathlib import Path
import sys,json,cv2,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'));from common import sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2);mi=int(sys.argv[1]);assert mi in (8,215);W=ROOT/f'artifacts/tmp_probes/k2_chart_3d_20261228/mat{mi}_scalar';R=ROOT/f'artifacts/gate_reports/k2_chart_3d_20261228/mat{mi}_scalar';BW=W.with_name(f'mat{mi}');BR=R.with_name(f'mat{mi}');W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
f=ROOT/f'artifacts/tmp_probes/k2_chart_data_fix_20261228/mat{mi}/reconstructed_u8.npy';base=ROOT/f'artifacts/tmp_probes/k2_chart_fields_20261228/mat{mi}/reconstructed_u8.npy';u=np.load(f,mmap_mode='r');v=np.load(base,mmap_mode='r');assert u.shape==v.shape and u.shape[-1]==9;packet=f.with_name('actual.oegchart2');assert packet.stat().st_size<=np.prod(u.shape[:2])*.05/8
count=np.zeros(9,dtype=np.int64)
for y in range(0,u.shape[0],128):count+=np.count_nonzero(u[y:y+128]!=v[y:y+128],axis=(0,1))

def save(a,n):
 p=W/n;a=np.rint(np.clip(a,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);return sha(p)
nx=u[:,:,3].astype(np.float32)/127.5-1;ny=u[:,:,4].astype(np.float32)/127.5-1;nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz);normal=np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5
files={'color':save(u[:,:,:3].astype(np.float32)/255,'reconstruction_color.png'),'normal':save(normal,'reconstruction_normal.png'),'arm':save(np.stack([u[:,:,6],u[:,:,5],u[:,:,7]],axis=-1).astype(np.float32)/255,'reconstruction_arm.png')};refs={}
for mid in ([20] if mi==8 else [485,486]):
 d=BR if mi==8 else BR/f'mesh{mid}';refs[str(mid)]={'mesh_sha256':sha(BW/f'source_mesh{mid}.npz'),'source_images':{n:sha(d/f'{n}_source.png') for n in ('ordinary','challenge','detail')},'c6_images':{n:sha(d/f'{n}_reconstruction.png') for n in ('ordinary','challenge','detail')},'reference_configs':{p.name:sha(p) for p in d.glob('render_config*.json')}}
write_json(R/'inputs.json',dict(material=mi,packet=str(packet),packet_bytes=packet.stat().st_size,packet_sha256=sha(packet),reconstruction_sha256=sha(f),c6_reconstruction_sha256=sha(base),actual_native_hwc=list(u.shape),changed_texels_per_channel=count.tolist(),render_texture_sha256=files,references=refs,prepare_code_sha256=sha(__file__)))
