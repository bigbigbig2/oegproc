"""C25 actual material comparisons, no automatic visual quality declaration."""
import json
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();r=codec.R/'mat5';m=r/'mesh_render';actual=json.loads((r/'state_micro/summary.json').read_text('utf8'));old=json.loads((r/'micro/summary.json').read_text('utf8'))
device='cuda' if idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for arm in ('ratecontrol','state'):
        for v in ('ordinary','grazing82'):
            p=r/'state_micro'/arm
            q=pair(model,p/f'{v}_original_display.png',p/f'{v}_reconstruction_display.png',v,'Actual full native matched rendered 1024 display, original native files preserved')
            rows.append(dict(arm=arm,scope='flat',**q));print('C25',arm,'flat',v,q['score'],device,flush=True)
        for v in ('ordinary','detail','challenge'):
            q=pair(model,m/f'{v}_source.png',m/f'{v}_{arm}.png',v,'Actual original authored source mesh, unchanged original C19 non-normal textures, fixed Cycles 768')
            rows.append(dict(arm=arm,scope='mesh',**q));print('C25',arm,'mesh',v,q['score'],device,flush=True)
if device=='cuda':
    import torch;torch.cuda.empty_cache()
labels=['Original source',f"C19 {old['ledger']['actual_bytes']:,} B",f"Same paid inner control {actual['matched_control']['actual_bytes']:,} B",f"C25 physical states {actual['state']['actual_bytes']:,} B"]
for v in ('ordinary','detail','challenge'):
    sheet([m/f'{v}_source.png',m/f'{v}_micro.png',m/f'{v}_ratecontrol.png',m/f'{v}_state.png'],labels,m/f'{v}_state_AB4.png')
for v in ('ordinary','grazing82'):
    sheet([r/'micro'/f'{v}_original_display.png',r/'micro'/f'{v}_reconstruction_display.png',r/'state_micro/ratecontrol'/f'{v}_reconstruction_display.png',r/'state_micro/state'/f'{v}_reconstruction_display.png'],labels,r/f'{v}_state_AB4.png')
write_json(r/'scores_C25.json',dict(dists_measurements=rows,old_C19_original_unchanged=True,other_seven_fields_exact=True,no_automatic_visual_pass=True))
