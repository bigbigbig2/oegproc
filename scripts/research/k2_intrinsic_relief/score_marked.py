"""Actual C27 near-budget independent decoded material; 120B individual reference overage explicit."""
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();r=codec.R/'mat5';m=r/'mesh_render';p=r/'marked_micro';device='cuda' if idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for v in ('ordinary','grazing82'):
        q=pair(model,p/f'{v}_original_display.png',p/f'{v}_reconstruction_display.png',v,'Actual complete native matched rendered display, actual 104,977 B near individual reference diagnostic')
        rows.append(dict(scope='flat',**q));print('C27_MARKED',v,q['score'],device,flush=True)
    for v in ('ordinary','detail','challenge'):
        q=pair(model,m/f'{v}_source.png',m/f'{v}_marked.png',v,'Actual original same source mesh with actual marked decoded normal and unchanged paid other seven fields')
        rows.append(dict(scope='mesh',**q));print('C27_MARKED',v,q['score'],device,flush=True)
if device=='cuda':
    import torch;torch.cuda.empty_cache()
labels=['Original reference','Same paid inner control 92,267 B','C27 actual marked 104,977 B (120 B over reference)']
for v in ('ordinary','detail','challenge'):
    sheet([m/f'{v}_source.png',m/f'{v}_ratecontrol.png',m/f'{v}_marked.png'],labels,m/f'{v}_marked_AB3.png')
for v in ('ordinary','grazing82'):
    sheet([r/'state_micro/ratecontrol'/f'{v}_original_display.png',r/'state_micro/ratecontrol'/f'{v}_reconstruction_display.png',p/f'{v}_reconstruction_display.png'],labels,r/f'{v}_marked_AB3.png')
write_json(r/'scores_C27_near_budget_DIAGNOSTIC_ONLY.json',dict(status='ACTUAL_NEAR_REFERENCE_OVER_120B_NO_PRODUCT_ACCEPTANCE',dists_measurements=rows))
