"""C27 actual near-reference overage diagnostic native mesh normal export, no raw source fields."""
import numpy as np,cv2,json
import codec
from common import sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
w=codec.W/'mat5';r=codec.R/'mat5';m=w/'mesh_render'
old=np.load(w/'state_micro/ratecontrol/reconstructed_u8.npy',mmap_mode='r')
q=np.load(w/'marked_micro/reconstructed_u8.npy',mmap_mode='r')
assert np.array_equal(q[:,:,:3],old[:,:,:3]) and np.array_equal(q[:,:,5:],old[:,:,5:])
maps=codec.c.to_maps(q);nx,ny=maps['nx'],maps['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
a=np.rint(np.clip(np.stack([nx/l,ny/l,nz/l],axis=-1)*.5+.5,0,1)*65535).astype(np.uint16)
p=m/'marked_normal.png';assert not p.exists();assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1])
write_json(r/'mesh_render/marked_inputs.json',dict(scope='Actual 104,977 B near individual reference diagnostic, no raw source input',native_sha256=sha(w/'marked_micro/reconstructed_u8.npy'),actual_normal_png_sha256=sha(p),actual_packet_sha256=sha(w/'marked_micro/overbudget.oegmmh'),unchanged_C19_color_sha256=sha(m/'micro_color.png'),unchanged_C19_arm_sha256=sha(m/'micro_arm.png'),unchanged_mesh_and_views_sha256=sha(r/'mesh_render/inputs.json')))
print('C27_MESH_PREP',flush=True)
