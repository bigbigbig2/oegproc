"""C36 DISTS auxiliary actual native source and actual authored mesh comparisons."""
import sys,json
import codec as cc
from common import sha,write_json,restrict_cpu
from score_views import pair,sheet
from material_graph_packet import idle
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu()
for mi in map(int,sys.argv[1:]):
    r=cc.R/f'C36_artist_graph/mat{mi}';m=r/'mesh_render';ledger=json.loads((r/'actual_packet_ledger.json').read_text('utf8'))
    geometry=json.loads((m/'inputs.json').read_text('utf8'));device='cuda' if idle()[0] else 'cpu';rows=[];b=ledger['actual_bytes']
    with dists_evaluator(device=device,cpu_threads=2) as model:
        for v in ('ordinary','grazing82'):
            q=pair(model,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Full native original and actual complete paid graph source displayed equally at 1024, full native retained')
            rows.append(dict(q,scope='flat'))
        for v in geometry['views']:
            q=pair(model,m/f'{v}_source.png',m/f'{v}_reconstruction.png',v,'Same actual original authored mesh and original source-only camera/incident light; 768 original Cycles')
            rows.append(dict(q,scope='actual authored mesh'))
            sheet([m/f'{v}_source.png',m/f'{v}_reconstruction.png'],['Original real source',f'Actual C36 complete {b:,} B'],m/f'{v}_actual_paid_graph_AB.png')
            print('C36_REAL_VIEW',mi,v,q['score'],device,flush=True)
    write_json(r/'actual_quality_diagnostic.json',dict(status='ACTUAL_COMPLETE_PAID_GRAPH_SOURCE_RESEARCH_NO_CERTIFICATION',material=mi,actual_B=b,actual_bpp=ledger['actual_bpp'],actual_sha=ledger['actual_packet_sha'],dists=rows,scope='Auxiliary relative perceptual score only, not visual verdict or random access qualification.'))
