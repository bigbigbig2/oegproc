"""Actual C19 packet PNG export; reuse unchanged C18 source meshes and source-only cameras."""
from pathlib import Path
import json,sys,numpy as np
import prepare_mesh as pm
from common import write_json,sha
for mi in map(int,sys.argv[1:]):
    w=pm.W/f'mat{mi}';r=pm.R/f'mat{mi}/mesh_render'
    p=w/'micro/reconstructed_u8.npy';assert p.is_file()
    hashes=pm.export(pm.c.to_maps(np.load(p)),w/'mesh_render','micro')
    write_json(r/'micro_inputs.json',dict(actual_packet_sha256=sha(w/'micro/actual.oegmhr'),actual_reconstructed_native_sha256=sha(p),actual_decoded_texture_hashes=hashes,unchanged_mesh_and_views_sha256=sha(r/'inputs.json')))
    print('C19_MICRO_MESH_PREP',mi,flush=True)
