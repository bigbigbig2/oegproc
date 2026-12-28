"""C22 true incremental source color comparison; original C19 unchanged."""
import sys,json
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=codec.R
for mi in (5,202):
    r=R/f'mat{mi}';m=r/'mesh_render';actual=json.loads((r/'color_micro/summary.json').read_text('utf8'));old=json.loads((r/'micro/summary.json').read_text('utf8'));device='cuda' if idle() else 'cpu';rows=[]
    with dists_evaluator(device=device,cpu_threads=2) as model:
        for v in ('ordinary','grazing82'):
            q=pair(model,r/'color_micro'/f'{v}_original_display.png',r/'color_micro'/f'{v}_reconstruction_display.png',v,'Actual complete native matched rendered 1024 display, original native files kept')
            rows.append(dict(material=mi,scope='flat',**q));print('C22',mi,'flat',v,q['score'],device,flush=True)
        for v in ('ordinary','detail','challenge'):
            q=pair(model,m/f'{v}_source.png',m/f'{v}_coloraug.png',v,'Actual original authored source mesh and unchanged original C19 non-color PNG input; matched Cycles 768')
            rows.append(dict(material=mi,scope='mesh',**q));print('C22',mi,'mesh',v,q['score'],device,flush=True)
    if device=='cuda':
        import torch;torch.cuda.empty_cache()
    labels=['Original source',f"C19 micro-height {old['ledger']['actual_bytes']:,} B",f"C22 color plus {actual['ledger']['actual_bytes']:,} B"]
    for v in ('ordinary','detail','challenge'):
        sheet([m/f'{v}_source.png',m/f'{v}_micro.png',m/f'{v}_coloraug.png'],labels,m/f'{v}_color_AB3.png')
    for v in ('ordinary','grazing82'):
        sheet([r/'micro'/f'{v}_original_display.png',r/'micro'/f'{v}_reconstruction_display.png',r/'color_micro'/f'{v}_reconstruction_display.png'],labels,r/f'{v}_color_AB3.png')
    write_json(r/'scores_C22.json',dict(dists_measurements=rows,original_C19_packet_unchanged=True,noncolor_codes_exact=True,no_automatic_quality_pass=True))
