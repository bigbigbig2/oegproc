"""C37 actual source camera/texture identity reuse, complete decoded research textures."""
from pathlib import Path
import json,shutil
import numpy as np
import codec as cc,prepare_mesh as pm
from common import sha,write_json,restrict_cpu
restrict_cpu();mi=35
w=cc.W/f'C37_source_cells/mat{mi}';r=cc.R/f'C37_source_cells/mat{mi}'
oldw=cc.W/f'C36_artist_graph/mat{mi}/mesh_render';oldr=cc.R/f'C36_artist_graph/mat{mi}/mesh_render'
sr=w/'mesh_render';rr=r/'mesh_render';sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
info=json.loads((oldr/'inputs.json').read_text('utf8'))
def copy(a,b):
    if b.exists():assert sha(a)==sha(b)
    else:shutil.copyfile(a,b);assert sha(a)==sha(b)
    return sha(b)
mid=info['mesh'];assert sha(oldw/f'source_mesh{mid}.npz')==info['source_geometry_sha256']
copy(oldw/f'source_mesh{mid}.npz',sr/f'source_mesh{mid}.npz')
for k,q in info['source_texture_sha256'].items():
    p=oldw/f'source_{k}.png';assert sha(p)==q['sha256'];copy(p,sr/p.name)
raw={}
for v in info['views']:
    p=oldr/f'{v}_source.png';raw[v]=copy(p,rr/p.name)
actual={}
for name in ('template','exceptions'):
    p=w/name/'reconstructed_u8.npy';actual[name]=pm.export(pm.c.to_maps(np.load(p,mmap_mode='r')),sr,name)
write_json(rr/'inputs.json',dict(info,actual_reused_source_views_SHA=raw,actual_reused_source_inputs_SHA=sha(oldr/'inputs.json'),actual_reused_source_render_config_SHA=sha(oldr/'render_config_both.json'),actual_decoded_texture_hashes=actual))
print('C37_EXACT_SOURCE_REFERENCE_REUSE',raw,flush=True)
