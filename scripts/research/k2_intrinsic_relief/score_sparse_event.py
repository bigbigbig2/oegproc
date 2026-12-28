"""C30 actual full native and original 3D source-event diagnostic, no automatic gate."""
import json
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu,sha
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();W=codec.W/'C30_sparse_events';R=codec.R/'C30_sparse_events';device='cuda' if idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for mi in (5,105):
        p=R/f'mat{mi}';r=codec.R/f'mat{mi}';m=r/'mesh_render';s=json.loads((p/'summary.json').read_text('utf8'))
        bytes=s['ledger']['actual_material_B'];old='ratecontrol' if mi==5 else 'micro'
        labels=['Original reference',('C25 control' if mi==5 else 'C19 micro'),f'C30 actual {bytes:,} B + once shared 14,181 B']
        out=[]
        for v in ('ordinary','grazing82'):
            q=pair(model,p/f'{v}_original_display.png',p/f'{v}_reconstruction_display.png',v,'Complete source and decoded native render, identical 1024 display')
            q.update(scope='flat');out.append(q)
        for v in (('ordinary','detail','challenge') if mi==5 else ('ordinary','detail','challenge','focus')):
            q=pair(model,m/f'{v}_source.png',m/f'{v}_sparse_event.png',v,'Actual real original authored mesh fixed source render')
            q.update(scope='mesh');out.append(q);print('C30_REAL',mi,v,q['score'],device,flush=True)
            sheet([m/f'{v}_source.png',m/f'{v}_{old}.png',m/f'{v}_sparse_event.png'],labels,m/f'{v}_sparse_event_AB3.png')
        write_json(p/'quality_diagnostics.json',dict(status='ACTUAL_REAL_VIEW_DIAGNOSTIC_NO_AUTOMATIC_GATE',material=mi,actual_dists=out));rows.append(dict(material=mi,actual_material_B=bytes,packet_sha=s['ledger']['actual_material_sha'],actual_dists=out))
if device=='cuda':
    import torch;torch.cuda.empty_cache()
d=(W/'actual_shared.oegcsd').stat().st_size;actual=d+sum(x['actual_material_B'] for x in rows);den=4096**2+2048**2
write_json(R/'aggregate_result.json',dict(status='COMPLETE_ACTUAL_SOURCE_EVENT_RESEARCH_NOT_CERTIFIED',actual_aggregate_B=actual,actual_shared_dictionary_B=d,actual_dictionary_sha=sha(W/'actual_shared.oegcsd'),actual_native_texels=den,bpp=actual*8/den,actual_materials=rows,full_shared_dictionary_counted_once=True))
print('C30_ACTUAL_GROUP',actual,actual*8/den,flush=True)
