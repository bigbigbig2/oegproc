"""Actual source binding and potential geometry carrier coverage, not visual feasibility."""
from pathlib import Path
import argparse,sys,collections,json
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import sha,write_json
import run_bistro_sg2mr as sg

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    q=a.out.resolve();assert q.is_relative_to((ROOT/'artifacts/gate_reports').resolve()) and not q.exists()
    P=ROOT/'artifacts/tmp_probes/bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg'
    M=sg.decode_bistro_material_bindings_independent(P.read_bytes());assert len(M)==254
    C=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json'
    I=json.loads(C.read_text('utf8'))['rows'];cost={a['im_id']:a['bytes'] for a in I}
    def group(pred):
        m=[a for a in M if pred(a)];ids={a['mat_index'] for a in m}
        touch={s for a in m for s in a['slots'].values() if s in cost}
        closed={a['im_id'] for a in I if set(a['referencing_materials']) and set(a['referencing_materials'])<=ids}
        return dict(materials=len(m),material_ids=sorted(ids),touching_source_B=sum(cost[s] for s in touch),source_closed_group_B=sum(cost[s] for s in closed),source_slot_count=len(touch))
    r=dict(status='ACTUAL_BISTRO_PHYSICAL_GEOMETRY_CARRIER_BINDING_AUDIT',binding_sha=sha(P),slot_inventory_sha=sha(C),actual_material_count=len(M),actual_bindings_roles=dict(collections.Counter(k for a in M for k in a['slots'])),actual_independent_AO_texture=group(lambda a:'oc' in a['slots']),actual_alpha_capable=group(lambda a:a['alpha_mode'] in ('MASK','BLEND')),actual_AO_or_alpha=group(lambda a:'oc' in a['slots'] or a['alpha_mode'] in ('MASK','BLEND')),scope='Actual original material binding metadata and source-slot costs, oc slot means actual supplied independent AO texture, alpha mode denotes possible alpha carrier not proof variable/geometry quality. No claims of source visual representation or free data.')
    write_json(q,r)
if __name__=='__main__':main()
