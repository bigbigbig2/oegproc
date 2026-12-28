"""Actual C32c complete paid packets only, no raw source diagnostics in result."""
import json,sys
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu,sha
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=codec.R/'C32c_effective_wavelet';device='cuda' if '--cpu' not in sys.argv and idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for mi in (5,105):
        p=R/f'mat{mi}';m=codec.R/f'mat{mi}/mesh_render';s=json.loads((p/'summary.json').read_text('utf8'));z=s['ledger']['actual_bytes'];out=[]
        for v in ('ordinary','grazing82'):
            q=pair(model,p/f'{v}_original_display.png',p/f'{v}_reconstruction_display.png',v,'Full original source native render and source-free effective mean material rendered at identical display scale')
            q.update(scope='flat');out.append(q)
        old='ratecontrol' if mi==5 else 'micro'
        for v in (('ordinary','detail','challenge') if mi==5 else ('ordinary','detail','challenge','focus')):
            q=pair(model,m/f'{v}_source.png',m/f'{v}_effective_mean.png',v,'Actual original real authored source meshes with same fixed original physical renderer')
            q.update(scope='mesh');out.append(q);print('C32C_REAL',mi,v,q['score'],device,flush=True)
            sheet([m/f'{v}_source.png',m/f'{v}_{old}.png',m/f'{v}_effective_mean.png'],['Original actual source',('C25 control 92,267 B' if mi==5 else 'C19 true previous micro'),f'C32c actual {z:,} B'],m/f'{v}_effective_mean_AB3.png')
        write_json(p/'actual_quality_diagnostic.json',dict(status='ACTUAL_PAID_SOURCE_DIAGNOSTIC_NO_AUTOMATIC_GATE',dists=out));rows.append(dict(material=mi,actual_B=z,actual_sha=s['ledger']['actual_packet_sha'],dists=out))
if device=='cuda':
    import torch;torch.cuda.empty_cache()
b=sum(x['actual_B'] for x in rows);n=4096**2+2048**2
write_json(R/'aggregate_result.json',dict(status='ACTUAL_COMPLETE_EFFECTIVE_SOURCE_MATERIAL_NO_CERTIFICATION',actual_materials=rows,actual_aggregate_B=b,actual_bpp=b*8/n,actual_native_texels=n,no_free_source_or_shared_fields=True))
print('C32C_ACTUAL_AGGREGATE',b,b*8/n,flush=True)
