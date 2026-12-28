"""C32c actual paid effective mean full native texture export, original source consumer."""
import sys,numpy as np
import codec,prepare_mesh as pm
from common import write_json,sha
for mi in map(int,sys.argv[1:]):
    p=codec.W/'C32c_effective_wavelet'/f'mat{mi}';r=codec.R/'C32c_effective_wavelet'/f'mat{mi}'
    q=np.load(p/'reconstructed_u8.npy',mmap_mode='r')
    h=pm.export(pm.c.to_maps(q),codec.W/f'mat{mi}/mesh_render','effective_mean')
    write_json(r/'mesh_inputs.json',dict(actual_packet_sha=sha(p/'actual.oegvmw'),actual_native_reconstruction_sha=sha(p/'reconstructed_u8.npy'),actual_source_mesh_and_views_sha=sha(codec.R/f'mat{mi}/mesh_render/inputs.json'),actual_decoded_texture_hashes=h))
