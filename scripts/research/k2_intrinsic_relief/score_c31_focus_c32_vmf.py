"""C31 actual real close repeat witness and C32 explicitly raw source causal diagnostics."""
import subprocess,time,json
import codec
from score_views import pair,sheet
from common import write_json,restrict_cpu,sha
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
def actual_idle():
    try:
        a=[]
        for _ in range(4):
            q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
            a.append((int(q[0]),int(q[1]),float(q[2])));time.sleep(.5)
        ps=subprocess.check_output(['tasklist','/FO','CSV','/NH'],text=True,errors='replace').lower()
        b=any(x in ps for x in ('funsim','blender.exe','unity.exe','unrealeditor.exe'))
        print('ACTUAL_IDLE_EVIDENCE',a,b,flush=True)
        return not b and all(u<=25 and m<2500 and p<=35 for u,m,p in a)
    except Exception:return False
device='cuda' if actual_idle() else 'cpu';R=codec.R
with dists_evaluator(device=device,cpu_threads=2) as m:
    p=R/'C31_coherent_carriers/mat122';q=p/'mesh_render';s=json.loads((p/'summary.json').read_text('utf8'));rows=[]
    for v in ('focus','focus_challenge'):
        for arm in ('control','harmonic'):
            r=pair(m,q/f'{v}_source.png',q/f'{v}_{arm}.png',v,'Actual original real source geometric focus ~2.5 native texel/pixel matched source TBN')
            r.update(arm=arm);rows.append(r);print('C31_TRUE_CLOSE',v,arm,r['score'],device,flush=True)
        sheet([q/f'{v}_source.png',q/f'{v}_control.png',q/f'{v}_harmonic.png'],['Original actual source',f"Direct {s['control']['actual_B']:,} B",f"Harmonic {s['harmonic']['actual_B']:,} B"],q/f'{v}_coherent_AB3.png')
    write_json(p/'actual_focus_diagnostics.json',dict(status='ACTUAL_REAL_FOCUSED_SOURCE_WITNESS_NO_AUTOMATIC_GATE',source_only_focus_selection_sha=sha(q/'source_actual_focus_selection.json'),actual_dists=rows))
    p=R/'mat5/mesh_render';rr=R/'C32_vmf_substitution';rows=[]
    for v in ('ordinary','detail','challenge'):
        for arm in ('diag_vmf_mean','diag_vmf_compensated'):
            r=pair(m,p/f'{v}_source.png',p/f'{v}_{arm}.png',v,'RAW ORIGINAL SOURCE CAUSAL DIAGNOSTIC ONLY, no compression candidate')
            r.update(arm=arm);rows.append(r);print('C32_RAW_SOURCE_DIAGNOSTIC_ONLY',v,arm,r['score'],device,flush=True)
        sheet([p/f'{v}_source.png',p/f'{v}_diag_vmf_mean.png',p/f'{v}_diag_vmf_compensated.png'],['Original actual source','RAW mean normal DIAGNOSTIC ONLY','RAW vMF compensation DIAGNOSTIC ONLY'],rr/f'{v}_raw_source_DIAGNOSTIC_ONLY_AB3.png')
    write_json(rr/'actual_raw_source_optical_diagnostics.json',dict(status='RAW_SOURCE_CAUSAL_DIAGNOSTIC_ONLY_NO_ACTUAL_COMPRESSED_RESULT',actual_original_function_receipt_sha=sha(rr/'actual_original_function_diagnostic.json'),dists=rows))
if device=='cuda':
    import torch;torch.cuda.empty_cache()
