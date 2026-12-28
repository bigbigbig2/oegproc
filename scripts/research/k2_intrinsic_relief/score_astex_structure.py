"""C28 actual paid structural candidate, raw S detail diagnostic explicitly separate."""
import codec,json
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();r=codec.R/'mat5';m=r/'mesh_render';p=r/'astex_structural';device='cuda' if idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for v in ('ordinary','grazing82'):
        q=pair(model,p/f'{v}_original_display.png',p/f'{v}_reconstruction_display.png',v,'Actual complete native matched render and true payload')
        rows.append(dict(scope='flat',**q));print('C28_STRUCTURE',v,q['score'],device,flush=True)
    for v in ('ordinary','detail','challenge'):
        q=pair(model,m/f'{v}_source.png',m/f'{v}_astex_structure.png',v,'Actual source mesh with actual paid structural reconstruction; unchanged other physical fields')
        rows.append(dict(scope='mesh',**q));print('C28_STRUCTURE',v,q['score'],device,flush=True)
    diagnostic=pair(model,m/'detail_source.png',m/'detail_diag_astex_raw_structure.png','detail','RAW ORIGINAL AUTHOR STRUCTURE S ONLY DIAGNOSTIC, not a valid compressed packet')
    print('C28_RAW_S_DIAGNOSTIC_ONLY',diagnostic['score'],flush=True)
if device=='cuda':
    import torch;torch.cuda.empty_cache()
labels=['Original reference','Old C19 actual 103,196 B','Same inner actual 92,267 B','C28 actual structure 101,040 B']
for v in ('ordinary','detail','challenge'):
    sheet([m/f'{v}_source.png',m/f'{v}_micro.png',m/f'{v}_ratecontrol.png',m/f'{v}_astex_structure.png'],labels,m/f'{v}_astex_structure_AB4.png')
for v in ('ordinary','grazing82'):
    sheet([r/'micro'/f'{v}_original_display.png',r/'micro'/f'{v}_reconstruction_display.png',r/'state_micro/ratecontrol'/f'{v}_reconstruction_display.png',p/f'{v}_reconstruction_display.png'],labels,r/f'{v}_astex_structure_AB4.png')
sheet([m/'detail_source.png',m/'detail_astex_structure.png',m/'detail_diag_astex_raw_structure.png'],['Original reference','Actual 101,040 B paid structure','RAW S DIAGNOSTIC ONLY NOT COMPRESSED'],m/'detail_astex_raw_S_DIAGNOSTIC_ONLY_AB3.png')
write_json(r/'scores_C28_actual_structural.json',dict(status='TRUE_BUDGET_PAID_CANDIDATE_AND_SEPARATE_RAW_S_DIAGNOSTIC_NO_PRODUCT_ACCEPTANCE',dists_measurements=rows,raw_S_diagnostic_only=diagnostic))
