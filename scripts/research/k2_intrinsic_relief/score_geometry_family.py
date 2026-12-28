"""C29 actual family material source views, DISTS auxiliary, no certification or guessed savings."""
import json
from pathlib import Path
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu,sha
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=codec.ROOT/'artifacts/gate_reports/k2_geometry_family_20261229';device='cuda' if idle() else 'cpu'
families=json.loads((R/'families.json').read_text('utf8'));rows=[]
with dists_evaluator(device=device,cpu_threads=2) as m:
    for f in families['actual_families']:
        for p in f['actual_packets']:
            mi=p['material'];r=R/f'mat{mi}'
            if 'actual_B' not in p or not (r/'challenge_reconstruction.png').exists():continue
            out=[]
            for v in ('ordinary','detail','challenge'):
                q=pair(m,r/f'{v}_source.png',r/f'{v}_reconstruction.png',v,'Actual original authored source mesh, same physical TBN, full original texture native and same fixed 768 render')
                q.update(consumer='actual_mesh');out.append(q)
                sheet([r/f'{v}_source.png',r/f'{v}_reconstruction.png'],['Original real source + authored geometry',f"C29 actual {p['actual_B']:,} B packet"],r/f'{v}_mesh_AB.png')
                print('C29_REAL',mi,v,q['score'],device,flush=True)
            for v in ('ordinary','grazing82'):
                q=pair(m,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Complete native source comparison matched 1024 display, original full native files retained')
                q.update(consumer='flat');out.append(q)
            write_json(r/'actual_quality_diagnostic.json',dict(status='NO_AUTOMATIC_VISUAL_GATE',actual_dists=out,source_geometry_config_sha=sha(r/'views_source.json')))
            rows.append(dict(material=mi,family=f['family'],actual_B=p['actual_B'],actual_quality=out))
if device=='cuda':
    import torch;torch.cuda.empty_cache()
write_json(R/'family_quality_diagnostics.json',dict(status='ACTUAL_REAL_MATERIAL_DIAGNOSTICS_NO_PRODUCT_OR_SCENE_CREDIT',families=families['actual_families'],actual_3d_rows=rows))
