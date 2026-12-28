"""Actual source-field swap causal render only; never represent these as valid coded materials."""
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();r=codec.R/'mat5';m=r/'mesh_render';device='cuda' if idle() else 'cpu'
rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for arm in ('diag_source_normal','diag_source_other'):
        for v in ('detail','challenge'):
            q=pair(model,m/f'{v}_source.png',m/f'{v}_{arm}.png',v,'SOURCE CARRIER DIAGNOSTIC ONLY. Exact raw full source one field group, original decoded counterpart; no valid compressed material.')
            rows.append(dict(arm=arm,**q));print('C26_SOURCE_SWAP_DIAGNOSTIC',arm,v,q['score'],device,flush=True)
if device=='cuda':
    import torch;torch.cuda.empty_cache()
for v in ('detail','challenge'):
    sheet([m/f'{v}_source.png',m/f'{v}_ratecontrol.png',m/f'{v}_diag_source_normal.png',m/f'{v}_diag_source_other.png'],['Original reference','Actual 92,267 B control','DIAGNOSTIC: raw original normal','DIAGNOSTIC: raw original color and ARM'],m/f'{v}_source_swap_DIAGNOSTIC_ONLY_AB4.png')
write_json(r/'source_weathering_diagnostic/swap_scores.json',dict(status='RAW_SOURCE_SWAP_DIAGNOSTIC_ONLY_NO_COMPRESSION',dists_measurements=rows,scope='No storage claim, raw source access causal reference only.'))
