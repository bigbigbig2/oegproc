"""C38 actual prior unchanged source geometry and views; prep or auxiliary score."""
import sys,json,shutil
from pathlib import Path
import numpy as np
import codec as cc,prepare_mesh as pm
from common import sha,write_json,restrict_cpu
from score_views import pair,sheet
from material_graph_packet import idle
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();mi=35;w=cc.W/f'C38_source_crack_profiles/mat{mi}';r=cc.R/f'C38_source_crack_profiles/mat{mi}';oldw=cc.W/f'C37_source_cells/mat{mi}/mesh_render';oldr=cc.R/f'C37_source_cells/mat{mi}/mesh_render';sr=w/'mesh_render';rr=r/'mesh_render'
def copy(a,b):
    if b.exists():assert sha(a)==sha(b)
    else:shutil.copyfile(a,b);assert sha(a)==sha(b)
    return sha(b)
def prep():
    sr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True);info=json.loads((oldr/'inputs.json').read_text('utf8'));mid=info['mesh']
    assert sha(oldw/f'source_mesh{mid}.npz')==info['source_geometry_sha256'];copy(oldw/f'source_mesh{mid}.npz',sr/f'source_mesh{mid}.npz')
    raw={}
    for v in info['views']:
        p=oldr/f'{v}_source.png';assert sha(p)==info['actual_reused_source_views_SHA'][v];raw[v]=copy(p,rr/p.name)
    p=w/'reconstructed_u8.npy';actual=pm.export(pm.c.to_maps(np.load(p,mmap_mode='r')),sr,'reconstruction')
    write_json(rr/'inputs.json',dict(info,actual_reused_source_views_SHA=raw,actual_reused_source_inputs_SHA=sha(oldr/'inputs.json'),actual_decoded_texture_hashes=actual,actual_reconstruction_sha=sha(p)))
    print('C38_SOURCE_REFERENCE_REUSED',raw,flush=True)
def score():
    info=json.loads((rr/'inputs.json').read_text('utf8'));s=json.loads((r/'summary.json').read_text('utf8'));out=[];b=s['ledger']['actual_bytes'];dev='cuda' if idle()[0] else 'cpu'
    with dists_evaluator(device=dev,cpu_threads=2) as m:
        for v in ('ordinary','grazing82'):
            q=pair(m,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Actual complete native source and reconstructed source material equal display; native full image retained')
            out.append(dict(q,scope='flat'))
        for v in info['views']:
            q=pair(m,rr/f'{v}_source.png',rr/f'{v}_reconstruction.png',v,'Actual original authored geometry and matching existing source camera, light, original Cycles 768x768')
            out.append(dict(q,scope='actual authored mesh'));print('C38_REAL_VIEW',v,q['score'],dev,flush=True)
            sheet([rr/f'{v}_source.png',rr/f'{v}_reconstruction.png'],['Actual original source',f'Actual complete crack profile {b:,} B'],rr/f'{v}_actual_crack_profile_AB.png')
            sheet([rr/f'{v}_source.png',oldr/f'{v}_template.png',oldr/f'{v}_exceptions.png',rr/f'{v}_reconstruction.png'],['Actual original source','C37 actual template 12,064 B','C37 actual 5 cell exceptions 25,849 B',f'C38 actual all 16 contours {b:,} B'],rr/f'{v}_actual_crack_profile_AB4.png')
    write_json(r/'actual_quality_diagnostic.json',dict(status='ACTUAL_COMPLETE_NATIVE_SOURCE_PROFILE_PACKET_NO_CERTIFICATION',ledger=s['ledger'],dists=out,scope='DISTS auxiliary, same real source views, no acceptance threshold.'))
if sys.argv[1]=='prepare':prep()
else:score()
