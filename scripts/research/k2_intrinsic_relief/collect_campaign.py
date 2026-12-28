"""Collect actual C17–C22 evidence, no new algorithm evaluation or product decision."""
from pathlib import Path
import json,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[3];R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228';W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def scores(p):
    s=read(p)['dists_measurements'];return [{k:q[k] for k in ('material','arm','consumer','scope','view','score','device') if k in q} for q in s]
def main():
    audit=read(R/'audit.json');rows=[]
    for mi in (5,202,105):
        m=R/f'mat{mi}';old=read(m/'summary.json');micro=read(m/'micro/summary.json')
        q=dict(mat=mi,C17=ref(R/f'mat{mi}.json'),C18={k:v['ledger'] for k,v in old['arms'].items()},C19=micro['ledger'],C18_DISTS=scores(m/'scores_C18.json'),C19_DISTS=scores(m/'scores_C19.json'),
               source_radiometry_capacity=ref(m/'radiometry_audit.json'),actual_flat_AB4=str(m/'ordinary_flat_AB4.png'),actual_real_detail_AB4=str(m/'mesh_render/detail_AB4.png'),actual_real_challenge_AB4=str(m/'mesh_render/challenge_AB4.png'),
               C18_local_receipts=[dict(arm=k,evidence=ref(m/k/'summary.json')) for k in old['arms']],C19_local_receipt=ref(m/'micro/summary.json'))
        if mi==105:q.update(actual_real_bark_focus_AB4=str(m/'mesh_render/focus_AB4.png'),actual_bark_focus_DISTS=read(m/'mesh_render/focus_visual_scores.json')['dists_measurements'])
        else:
            y=read(m/'color_micro/summary.json');q.update(C22=y['ledger'],C22_DISTS=scores(m/'scores_C22.json'),actual_C22_real_detail_AB3=str(m/'mesh_render/detail_color_AB3.png'),actual_C22_local_receipts=ref(m/'color_micro/summary.json'))
        rows.append(q)
    shared=[]
    for a,b in ((5,87),(202,203),(105,106)):
        p=R/f'shared_{a}_{b}';d=read(p/'summary.json')
        shared.append(dict(materials=[a,b],source_normal=d['source']['source_normal_slot'],same_source_canonical_fields=d['source']['same_canonical_fields'],ledger=d['ledger'],actual_local_receipts=ref(p/'summary.json'),variant_DISTS=scores(p/'visual_scores.json'),variant_real_detail_AB=str(p/'mesh_render/detail_AB.png'),variant_native_AB=str(p/'ordinary_native_AB.png')))
    unique=sum(v['ledger']['conditional_old_unique_union_B'] for v in shared);actual=sum(v['ledger']['actual_bytes'] for v in shared);delta=unique-actual
    prior=5672481;old=32601747;upper=6568678;lower=3284339
    source=W/'multiscale_label_map_author';files=['LICENSE','src/multiscale_extraction.py','src/diffution_system/hierarchical_SLIC.py','src/diffution_system/stochastic_NMF_gpu.py','src/diffution_system/diffusion_graph.py','src/gpu/opencl_tools.py']
    sourceinfo=dict(upstream='https://github.com/ylockerman/multi-scale-label-map-extraction',paper='https://graphics.cs.yale.edu/publications/multi-scale-label-map-extraction-texture-synthesis',pinned_git_commit=subprocess.check_output(['git','-c',f'safe.directory={source.as_posix()}','-C',str(source),'rev-parse','HEAD'],text=True).strip(),files=[ref(source/f) for f in files],status='SOURCE_INSPECTED_NOT_EXECUTED',technical_scope='Original H-SLIC, feature space, diffusion graph, stochastic NMF GPU; real Python2-era OpenCL source, default NMF max 40,000; requires faithful modern dependency and compatibility port, no simplistic replacement. No large training, no runtime claim.')
    whole=dict(old_actual_comparator_B=old,old_logical_texels=1050988544,upper_goal_B=upper,lower_goal_B=lower,previous_C11_C16_conditional_savings_B=prior,C20_actual_shared_pair_total_B=actual,C20_old_actual_unique_source_union_B=unique,C20_conditional_net_savings_if_all_qualify_B=delta,combined_conditional_only_remaining_B=old-prior-delta,combined_conditional_gap_to_upper_B=old-prior-delta-upper,combined_conditional_gap_to_lower_B=old-prior-delta-lower,C20_real_product_accepted_savings_B=0)
    parity=read(R/'official_wavelet_parity.json')
    report=dict(status='REAL_C17_C22_RESEARCH_CHECKPOINT_NOT_PRODUCT_CERTIFIED',baseline='3532985',source_audit=ref(R/'audit.json'),source_audit_unique_normal_B=audit['unique_normal_slot_bytes'],source_projection=[dict(material=r['mat'],source_slot=r['source']['im_id'],true_old_B=r['source']['bytes'],projected_energy_capture=r['native_capture']) for r in audit['rows']],actual_materials=rows,actual_shared_pairs=shared,scene_cost=whole,official_wavelet_parity=ref(R/'official_wavelet_parity.json'),official_all_native_source_reencode_bytes_exact=parity['all_native_reencode_bytes_exact'],official_all_existing_selected_pages_exact=parity['all_existing_selected_pages_exact'],next_nonstationary_author_label_source=sourceinfo,
                technical_limit='Source relief preserves important coherent author layout, scalar micro-height restores real optical granularity for masonry; source-specific mesostructural weathering & moss and nonstationary morphology remain missing. Independent radiometric micro adds bytes without stable visual improvement; no further stationary parameter sweep. C20 shares exactly identical canonical source normals, not approximate free aliases. DISTS relative evidence only. Research decoders actually receive entire bounded material packets; selected logical tile payload is not measured storage I/O. Actual full native files and real 3D TBN views retained. No product Mip/Halo/BC/WGSL/GTX1650Ti dynamic scene acceptance or final scene package; actual saved bytes compare old comparator, all combined credits conditional.')
    out=R/'campaign_summary.json';out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf8');print(out,sha(out));print(whole)
if __name__=='__main__':main()
