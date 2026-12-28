"""Reuse actual C11 source mesh export with C12 independent decoded PBR; no new rendering implementation."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'))
from chart_coverage import export_real_mesh,c
R=ROOT/'artifacts/gate_reports/k2_correspondence_20261228';W=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228'
C=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
for mi in (4,5):
    sc,md,m=c.canonical_source(mi);work=W/f'mat{mi}';rep=R/f'mat{mi}'
    u=np.load(work/'reconstructed_u8.npy',mmap_mode='r')
    export_real_mesh(sc,md,m,u,work,rep,mi,next(q for q in C if q['mat']==mi))
