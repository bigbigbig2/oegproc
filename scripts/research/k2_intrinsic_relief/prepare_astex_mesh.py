"""C28 true paid structural and raw structure diagnostic normal PNG only, other paid fields unchanged."""
import numpy as np,cv2,json
import codec
from astex_structure_encode import source_structural_normal
from common import sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
w=codec.W/'mat5';r=codec.R/'mat5';m=w/'mesh_render'
q=np.load(w/'astex_structural/reconstructed_u8.npy',mmap_mode='r');old=np.load(w/'state_micro/ratecontrol/reconstructed_u8.npy',mmap_mode='r')
assert np.array_equal(q[:,:,:3],old[:,:,:3]) and np.array_equal(q[:,:,5:],old[:,:,5:])
src=codec.c.to_maps(q);nx,ny=src['nx'],src['ny'];nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
def export(v,n):
    q=np.rint(np.clip(v*.5+.5,0,1)*65535).astype(np.uint16);p=m/f'{n}_normal.png';assert not p.exists()
    assert cv2.imwrite(str(p),np.ascontiguousarray(q[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);return sha(p)
paid=export(np.stack([nx/l,ny/l,nz/l],axis=-1),'astex_structure');del src,nx,ny,nz,l
raw=export(source_structural_normal(),'diag_astex_raw_structure')
write_json(r/'mesh_render/astex_structure_inputs.json',dict(actual_paid_packet_sha256=sha(w/'astex_structural/actual.oegrlf'),actual_paid_normal_png_sha256=paid,raw_filtered_normal_DIAGNOSTIC_ONLY_sha256=raw,unchanged_C19_color_sha256=sha(m/'micro_color.png'),unchanged_C19_arm_sha256=sha(m/'micro_arm.png'),unchanged_mesh_and_views_sha256=sha(r/'mesh_render/inputs.json')))
print('C28_ACTUAL_MESH_PREP',flush=True)
