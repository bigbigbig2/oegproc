"""Additional actual direct-paid stratum: exact same frozen diagnostics, no changed formula."""
from pathlib import Path
import actual_scene_physical_observability as a
import numpy as np
import sys
R=a.R;T=a.T;W=a.W/'direct_paid_stratum';W.mkdir(exist_ok=True)
# One source per principal high-fee raw normal; shared alias need not be double counted.
MATS=[4,21,61,62,134,2]
sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
P=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';assert a.sha(P)=='0ae37ba45f26f4d322076cdf799925a8e185143b768c8a4c2d3420e2c8553bab';b=Bundle(P)
pr={r['material']:r for r in a.J(a.PAIR)['rows']};source_dirs=a.J(a.PAIR)['actual_source_only_directory'];assert a.sha(source_dirs['path'])==source_dirs['sha256'];groups={r['group_id']:r for r in a.J(a.GL)['old_scene_groups_by_fee']}
# Existing exact raw binding required to disambiguate source normal from alias.
base=T/'k2_scene_heterogeneous_basis_20261229/final_four_groups/frozen_receiver';sys.path.insert(0,str(base));from basis_decoder import ns
bindings={m['mat_index']:m for m in ns['decode_bistro_material_bindings_independent'](b.blob(b.metadata['binding_sha']))}
def main():
 q=[]
 for mi in MATS:
  r=b.routes[mi];co={x['role']:x for x in r['components']};nm=bindings[mi]['slots']['nm'];r0=co[f'slot:{nm}'];b.verify_blob(r0['sha256'])
  q.append(dict(material=mi,group=r['groups'],raw_normal_slot=nm,actual_current_selected_paid_raw_normal_component_B=r0['B'],actual_current_selected_paid_raw_normal_component_SHA=r0['sha256'],slot_component_scope='whole original slot incl possible gloss/header; not XY-only byte estimate',actual_current_route_id=r['id'],actual_old_group_B=sum(groups[i]['actual_old_source_B'] for i in r['groups'])))
 reg=dict(frozen_primary_protocol_SHA=a.sha(a.W/'preregistered_physical_observability.json'),exact_original_diagnostic_script_SHA=a.sha(Path(a.__file__)),actual_current_selected_scene_SHA=a.sha(P),actual_source_representatives=q,scope='Same original function, native Sobol seed, 2048 samples, both fixed lowpass states, same original lights/physical scale, same compensation. Principal current paid normal slot for each direct group; other aliases/materials not evaluated.')
 a.dump(W/'preregistered_direct_stratum.json',reg)
 rows=[]
 for mi in MATS:
  p=W/f'mat_{mi:03d}_observability.json'
  if p.exists():r=a.J(p);assert r['source_file_SHA']==pr[mi]['source_reference']['file_sha256'];rows.append(r);continue
  r=pr[mi]['source_reference'];f=Path(r['path']);assert f.stat().st_size==r['file_B']
  if f.stat().st_mtime_ns>Path(source_dirs['path']).stat().st_mtime_ns:assert a.sha(f)==r['file_sha256']
  src=np.load(f,mmap_mode='r');x,y,z,sp=a.sampling(src,r['alpha_mode'],r['original_alpha_cutoff']);del src
  res=a.analysis(mi,x,y,z,sp);res['source_file_SHA']=r['file_sha256'];rows.append(res);a.dump(p,res)
  d=res['angles']['diverse12'];o=res['angles']['ordinary_single'];print('DIRECT',mi,'weak12',d['full_state_jacobian']['source_highfreq_energy_fraction_in_relative_weak_modes']['0.05'],'roughResid',d['rough_only']['actual_finite_fit_angle_residual_energy_fraction'],'noAO',d['except_AO']['actual_finite_fit_angle_residual_energy_fraction'],'ordcross',o['except_AO']['actual_finite_heldout_diverse_residual_energy_fraction'],flush=True)
 f=W/'actual_direct_paid_observability.json';a.dump(f,dict(preregister_SHA=a.sha(W/'preregistered_direct_stratum.json'),rows=rows));print('DIRECT_COMPLETE',a.sha(f),flush=True)
if __name__=='__main__':main()
