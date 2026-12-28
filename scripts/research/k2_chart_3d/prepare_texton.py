"""Actual Texton source mesh witness; shared wood material identity independently checked."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_chart_fields'))
from chart_coverage import export_real_mesh,c
R=ROOT/'artifacts/gate_reports/k2_texton_20261228';W=ROOT/'artifacts/tmp_probes/k2_texton_20261228'
C=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf8'))['materials']
hash46=None
for mi in (4,46,66):
    sc,md,m=c.canonical_source(mi);work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
    hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in m.items()}
    if mi==46:hash46=hashes
    if mi==66:
        assert hash46==hashes,'Material variant not exact canonical source identity'
        # Shared exact source canonical field; actual one packet, never duplicate payload.
        c.write_json(rep/'shared_source_identity.json',dict(source_material=46,shared_variant=66,all_canonical_source_float32_hashes=hashes,actual_packet=str(W/'mat46/actual.oegtxn'),actual_packet_sha256=c.sha(W/'mat46/actual.oegtxn'),scope='Exact canonical source identity verified for the two users of actual shared wood colour slot; other NM/MR slot users still remain and their old costs are not removed.'))
    disk=(W/f'mat{46 if mi==66 else mi}'/'reconstructed_u8.npy')
    export_real_mesh(sc,md,m,np.load(disk,mmap_mode='r'),work,rep,mi,next(q for q in C if q['mat']==mi))
