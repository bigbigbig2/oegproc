"""Actual C20 independent variant and source-only bark focus DISTS, visual auxiliary only."""
from pathlib import Path
import json,sys
import codec
from score_views import pair,sheet,idle
from common import write_json,restrict_cpu
from oegproc.judge.dists_metric import dists_evaluator
R=codec.R;restrict_cpu()
def main():
    for a,b in ((5,87),(202,203),(105,106)):
        rr=R/f'shared_{a}_{b}';r=rr/'mesh_render';d=json.loads((rr/'summary.json').read_text('utf8'));device='cuda' if idle() else 'cpu';rows=[]
        with dists_evaluator(device=device,cpu_threads=2) as m:
            for v in ('ordinary','grazing82'):
                q=pair(m,rr/f'{v}_original_display.png',rr/f'{v}_reconstruction_display.png',v,'Complete native matched fixed 1024 display; native files preserved')
                rows.append(dict(material=b,consumer='flat',**q));print('C20',b,'flat',v,q['score'],device,flush=True)
            for v in ('ordinary','detail','challenge'):
                q=pair(m,r/f'{v}_source.png',r/f'{v}_reconstruction.png',v,'Actual original source geometry with independent paid alias, same 768-square Cycles view')
                rows.append(dict(material=b,consumer='mesh',**q));print('C20',b,'mesh',v,q['score'],device,flush=True)
        if device=='cuda':
            import torch;torch.cuda.empty_cache()
        for v in ('ordinary','detail','challenge'):
            sheet([r/f'{v}_source.png',r/f'{v}_reconstruction.png'],['Original source',f'Actual shared {a}/{b} packet {d["ledger"]["actual_bytes"]:,} B, variant {b}'],r/f'{v}_AB.png')
        for v in ('ordinary','grazing82'):
            sheet([rr/f'{v}_original_display.png',rr/f'{v}_reconstruction_display.png'],['Original source',f'Actual shared pair {d["ledger"]["actual_bytes"]:,} B'],rr/f'{v}_display_AB.png')
        write_json(rr/'visual_scores.json',dict(dists_measurements=rows,no_hard_gate=True))
    r=R/'mat105/mesh_render';data=json.loads((R/'mat105/summary.json').read_text('utf8'));micro=json.loads((R/'mat105/micro/summary.json').read_text('utf8'));rows=[]
    with dists_evaluator(device='cpu',cpu_threads=2) as m:
        for arm in ('relief','direct','micro'):
            q=pair(m,r/'focus_source.png',r/f'focus_{arm}.png','source-only tight actual bark surface','Same source mesh largest triangle camera 768-square, no background dilution')
            rows.append(dict(arm=arm,**q));print('BARK_FOCUS',arm,q['score'],flush=True)
    sheet([r/'focus_source.png']+[r/f'focus_{a}.png' for a in ('relief','direct','micro')],['Original source',f"Relief {data['arms']['relief']['ledger']['actual_bytes']:,} B",f"Direct {data['arms']['direct']['ledger']['actual_bytes']:,} B",f"Micro {micro['ledger']['actual_bytes']:,} B"],r/'focus_AB4.png')
    write_json(r/'focus_visual_scores.json',dict(dists_measurements=rows,source_only_camera=True,no_hard_gate=True))
if __name__=='__main__':main()
