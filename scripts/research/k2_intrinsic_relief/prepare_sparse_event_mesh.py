"""Actual C30 full native source-free packet as original mesh textures."""
import sys,json,numpy as np
import codec,prepare_mesh as pm
from common import write_json,sha
for mi in map(int,sys.argv[1:]):
    p=codec.W/'C30_sparse_events'/f'mat{mi}';r=codec.R/'C30_sparse_events'/f'mat{mi}'
    src=codec.W/f'mat{mi}/mesh_render';orig=codec.R/f'mat{mi}/mesh_render'
    q=np.load(p/'reconstructed_u8.npy',mmap_mode='r');h=pm.export(pm.c.to_maps(q),src,'sparse_event')
    write_json(r/'mesh_inputs.json',dict(actual_material_packet_sha=sha(p/'actual.oegcsm'),actual_full_native_sha=sha(p/'reconstructed_u8.npy'),actual_shared_dictionary_sha=sha(p.parent/'actual_shared.oegcsd'),unchanged_source_mesh_and_views_sha=sha(orig/'inputs.json'),actual_decoded_texture_hashes=h))
