"""C45 matched source and actual paid surface programme: complete native and real 3D auxiliary DISTS, no threshold."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_intrinsic_relief'))
from score_views import pair,sheet,dists_evaluator,write_json
from common import sha,restrict_cpu
restrict_cpu()
R=ROOT/'artifacts/gate_reports/k2_three_questions_20261229/C45_capacity_tin'
arms=('lower','upper','smooth_lower','smooth_upper')
views=('ordinary','detail','challenge','focus','focus_challenge')
for arm in arms:
    ledger=json.loads((R/arm/'actual_ledger.json').read_text('utf8'))
    for mi in (5,87):
        mesh=R/arm/f'mat{mi}'/'mesh_render'
        for v in views:
            sheet([mesh/f'{v}_source.png',mesh/f'{v}_reconstruction.png'],['A: Original source',f"B: paid {arm} group {ledger['actual_bytes']:,} B"],mesh/f'{v}_actual_paid_program_AB.png')
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
    for arm in arms:
        for mi in (5,87):
            mesh=R/arm/f'mat{mi}'/'mesh_render'
            for v in views:
                q=pair(model,mesh/f'{v}_source.png',mesh/f'{v}_reconstruction.png',v,'Same complete authored Bistro mesh, camera, TBN, illumination, actual Cycles 768x768')
                rows.append(dict(arm=arm,material=mi,comparison=str(mesh/f'{v}_actual_paid_program_AB.png'),**q))
                print('C45_DISTS',arm,mi,v,q['score'],flush=True)
                write_json(R/'actual_mesh_DISTS.json',dict(rows=rows,scope='Auxiliary; actual same 3D consumer, no automated visual veto; all actual full native outputs preserved, not product acceptance.'))
