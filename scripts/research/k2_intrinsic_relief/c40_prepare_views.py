"""C40 immutable actual source geometry and five C31 matched views."""
import json,shutil
import numpy as np
import codec as cc,prepare_mesh as pm
from common import sha,write_json,restrict_cpu
restrict_cpu();mi=122
w=cc.W/f'C40_real_cell_bank/mat{mi}';r=cc.R/f'C40_real_cell_bank/mat{mi}'
oldw=cc.W/f'C31_coherent_carriers/mat{mi}/mesh_render';oldr=cc.R/f'C31_coherent_carriers/mat{mi}/mesh_render'
sr=w/'mesh_render';rr=r/'mesh_render';sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
info=json.loads((oldr/'inputs.json').read_text('utf8'))
ordinary=json.loads((oldr/'render_config.json').read_text('utf8'));focus=json.loads((oldr/'focus_render_config.json').read_text('utf8'))
assert ordinary['camera_views']==info['views']
assert focus['camera_views']==json.loads((oldr/'source_actual_focus_selection.json').read_text('utf8'))['views']
info['views'].update(focus['camera_views'])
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
for name in ('template','bank'):
 p=w/name/'reconstructed_u8.npy';actual[name]=pm.export(pm.c.to_maps(np.load(p,mmap_mode='r')),sr,name)
write_json(rr/'inputs.json',dict(info,actual_reused_source_views_SHA=raw,actual_reused_source_inputs_SHA=sha(oldr/'inputs.json'),actual_reused_source_render_config_SHA=sha(oldr/'render_config.json'),actual_reused_source_focus_config_SHA=sha(oldr/'focus_render_config.json'),actual_source_focus_selection_SHA=sha(oldr/'source_actual_focus_selection.json'),actual_decoded_texture_hashes=actual))
print('C40_EXACT_SOURCE_REUSE',raw,flush=True)
