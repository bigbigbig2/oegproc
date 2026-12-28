"""Original DISTS auxiliary only; same native source and actual source scene compare."""
from pathlib import Path
import json
import codec as cc
from common import sha,write_json,restrict_cpu
from score_views import pair,sheet
from material_graph_packet import idle
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=cc.R/'C37_source_cells/mat35';m=R/'mesh_render';view=json.loads((m/'inputs.json').read_text('utf8'))
rows={};dev='cuda' if idle()[0] else 'cpu'
with dists_evaluator(device=dev,cpu_threads=2) as model:
    for tag in ('template','exceptions'):
        r=R/tag;s=json.loads((r/'summary.json').read_text('utf8'));out=[]
        for v in ('ordinary','grazing82'):
            q=pair(model,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Actual raw source and paid native 2048² decoded full material, equally viewed at 1024, intact native retained')
            out.append(dict(q,scope='flat'))
        for v in view['views']:
            q=pair(model,m/f'{v}_source.png',m/f'{v}_{tag}.png',v,'Actual same original authored mesh141, source-only camera/light and original Cycles 768²')
            print('C37_REAL_VIEW',tag,v,q['score'],dev,flush=True);out.append(dict(q,scope='actual authored real mesh'))
        rows[tag]=dict(ledger=s['ledger'],dists=out)
for v in view['views']:
    sheet([m/f'{v}_source.png',m/f'{v}_template.png',m/f'{v}_exceptions.png'],['Original actual source',f"Actual template {rows['template']['ledger']['actual_bytes']:,} B",f"Actual exceptions {rows['exceptions']['ledger']['actual_bytes']:,} B"],m/f'{v}_actual_cell_AB3.png')
write_json(R/'actual_quality_diagnostic.json',dict(status='ACTUAL_COMPLETE_SOURCE_CELL_PACKETS_NO_CERTIFICATION',arms=rows,scope='Actual source-native and real source mesh visual comparison; DISTS auxiliary, no numeric threshold.'))
