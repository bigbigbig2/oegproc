"""Real C22 color texture only; exact original C19 noncolor PNGs reused by original shader."""
from pathlib import Path
import sys,json,numpy as np,cv2
import codec
from common import sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
for mi in map(int,sys.argv[1:]):
    w=codec.W/f'mat{mi}';r=codec.R/f'mat{mi}/mesh_render';p=w/'mesh_render'/'coloraug_color.png'
    a=np.load(w/'color_micro/reconstructed_u8.npy',mmap_mode='r');old=np.load(w/'micro/reconstructed_u8.npy',mmap_mode='r');assert np.array_equal(a[:,:,3:],old[:,:,3:])
    assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,:3][:,:,::-1].astype(np.uint16)*257),[cv2.IMWRITE_PNG_COMPRESSION,1])
    write_json(r/'coloraug_inputs.json',dict(material=mi,actual_packet_sha256=sha(w/'color_micro/actual.oegcri'),actual_color_png_sha256=sha(p),unchanged_C19_normal_sha256=sha(w/'mesh_render/micro_normal.png'),unchanged_C19_arm_sha256=sha(w/'mesh_render/micro_arm.png'),noncolor_codes_exact=True))
    print('C22_PREP',mi,flush=True)
