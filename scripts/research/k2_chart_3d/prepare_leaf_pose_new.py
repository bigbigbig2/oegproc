"""Actual new paid C15 decoded fields on the same original foliage mesh; preserve and reuse original source/V2 renders."""
from pathlib import Path
import sys,json,shutil
import numpy as np,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'));import chart_codec as c
W=ROOT/'artifacts/tmp_probes/k2_leaf_pose_20261228';R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228';work=W/'mesh_pose';rep=R/'mesh_pose';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
old=W/'mesh_v2';oldr=R/'mesh_v2';p=next(old.glob('source_mesh*.npz'));shutil.copyfile(p,work/p.name);shutil.copyfile(oldr/'inputs.json',rep/'inputs.json')
for n in ('color','normal','arm','alpha'):shutil.copyfile(old/f'source_{n}.png',work/f'source_{n}.png')
for view in ('ordinary','challenge','detail'):shutil.copyfile(oldr/f'{view}_source.png',rep/f'{view}_source.png')
out=np.load(W/'reconstructed_u8.npy',mmap_mode='r');m=c.to_maps(out[:,:,:9]);nx,ny=m['nx'],m['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
for n,a in [('color',m['albedo']),('normal',np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5),('arm',np.stack([m['ao'],m['rough'],m['metal']],axis=-1))]:
    q=np.rint(np.clip(a,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(work/f'reconstruction_{n}.png'),np.ascontiguousarray(q[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1])
Image.fromarray(out[:,:,9]).save(work/'reconstruction_alpha.png');c.write_json(rep/'alpha_contract.json',dict(actual_packet_sha256=c.sha(W/'actual.oegpose'),actual_packet_B=(W/'actual.oegpose').stat().st_size,actual_alpha_sha256=c.sha(work/'reconstruction_alpha.png'),original_alpha_shader_contract_sha256=c.sha(oldr/'alpha_contract.json'),original_source_image_hashes={v:c.sha(rep/f'{v}_source.png') for v in ('ordinary','challenge','detail')}))
