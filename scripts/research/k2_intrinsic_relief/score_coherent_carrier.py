"""C31 true aggregate group quality diagnostics with original real source and paid baseline."""
import json
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu,sha
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=codec.R/'C31_coherent_carriers';device='cuda' if idle() else 'cpu';rows=[]
with dists_evaluator(device=device,cpu_threads=2) as model:
    for mi in (35,121,122):
        p=R/f'mat{mi}';m=p/'mesh_render';s=json.loads((p/'summary.json').read_text('utf8'))
        if s['status']!='ACTUAL_FULL_SOURCE_C31_RESEARCH_NO_CERTIFICATION':continue
        labels=['Original actual source',f"Direct {s['control']['actual_B']:,} B",f"Harmonic {s['harmonic']['actual_B']:,} B"]
        out=[]
        for v in ('ordinary','grazing82'):
            for k in ('control','harmonic'):
                q=pair(model,p/k/f'{v}_original_display.png',p/k/f'{v}_reconstruction_display.png',v,'Full actual native render matched display scale')
                q.update(scope='flat',arm=k);out.append(q)
        for v in ('ordinary','detail','challenge'):
            for k in ('control','harmonic'):
                q=pair(model,m/f'{v}_source.png',m/f'{v}_{k}.png',v,'Actual original source mesh same consumer')
                q.update(scope='mesh',arm=k);out.append(q);print('C31_REAL',mi,v,k,q['score'],device,flush=True)
            sheet([m/f'{v}_source.png',m/f'{v}_control.png',m/f'{v}_harmonic.png'],labels,m/f'{v}_coherent_AB3.png')
        write_json(p/'visual_diagnostics.json',dict(status='ACTUAL_SOURCE_VIEW_DIAGNOSTIC_NO_AUTOMATIC_GATE',material=mi,dists=out));rows.append(dict(material=mi,native_wh=s['native_wh'],actual_control_B=s['control']['actual_B'],actual_harmonic_B=s['harmonic']['actual_B'],actual_sha=s['harmonic']['actual_sha256'],dists=out))
if device=='cuda':
    import torch;torch.cuda.empty_cache()
n=sum(x['native_wh'][0]*x['native_wh'][1] for x in rows);a=sum(q['actual_control_B'] for q in rows);b=sum(q['actual_harmonic_B'] for q in rows)
write_json(R/'aggregate_result.json',dict(status='ACTUAL_ALL_COMPLETE_SOURCE_GROUP_DIAGNOSTIC_NO_CERTIFICATION',actual_materials=rows,actual_control_B=a,actual_harmonic_B=b,actual_texels=n,bpp_control=a*8/n,bpp_harmonic=b*8/n,group_old_B=1078124))
print('C31_AGGREGATE',a,b,a*8/n,b*8/n,flush=True)
