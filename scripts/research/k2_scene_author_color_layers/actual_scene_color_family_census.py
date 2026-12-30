"""Actual global group binding census of multiple diffuse sources sharing same normal."""
from actual_color_capacity import *
sys.path.insert(0,str(BASE/'frozen_receiver'));from basis_decoder import ns
sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
p=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';assert sha(p)=='0ae37ba45f26f4d322076cdf799925a8e185143b768c8a4c2d3420e2c8553bab';b=Bundle(p);ms=ns['decode_bistro_material_bindings_independent'](b.blob(b.metadata['binding_sha']));g=J(R/'datasets/bistro/bistro.gltf');m={x['mat_index']:x for x in ms};import collections
rows=[]
for q in b.metadata['recipes']:
 co={x['role']:x for x in q['components']};groups=collections.defaultdict(list)
 for mi in q['materials']:
  x=m[mi];s=x['slots'];n=s.get('nm');bc=s.get('bc')
  if n is not None and bc is not None:groups[n].append((mi,bc,x['alpha_mode']))
 for nm,uses in groups.items():
  ids=sorted(set(x[1] for x in uses));opa=sorted(set(x[1] for x in uses if x[2]=='OPAQUE'))
  if len(ids)<2:continue
  known=all(f'slot:{i}' in co for i in ids);rows.append(dict(groups=q['groups'],recipe=q['id'],decoder=q['decoder'],normal_slot=nm,uses=uses,distinct_color_slots=ids,opaque_color_slots=opa,actual_raw_color_B=sum(co[f'slot:{i}']['B'] for i in ids) if known else None,actual_opaque_color_B=sum(co[f'slot:{i}']['B'] for i in opa) if known else None,source_uris={str(i):g['images'][i]['uri'] for i in ids}))
dump(W/'actual_scene_color_family_census.json',dict(actual_scene_SHA=sha(p),actual_closed_groups=len(b.groups),rows=rows,scope='Exact active current actual scene binding/route and jointly-consumed normal ID only. Different diffuse slots are not proof of color-layer equivalence or actual savings; no source comparisons in other groups. Learned routes without separable raw color costs are marked null.'))
