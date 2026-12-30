"""Actual catalog/package guard regression, no new scene selection or decode."""
from pathlib import Path
import sys,json,copy,hashlib
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_fixed_dependency_audit_20261230';sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
from fixed_basis_dependency_guard import *
def rd(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
old=T/'k2_scene_ai_joint_compile_20261230/catalog_stage4_cold/actual_merged_candidate_catalog.json';new=W/'actual_catalog_fixed_global_basis_dependencies.json';oc=rd(old)['candidate_recipes'];nc=rd(new)['candidate_recipes'];g={x for q in nc for x in q['groups']};assert len(g)==147
bad=[]
def expect_fail(name,fn):
 try:fn()
 except ValueError as e:bad.append({'case':name,'rejected':True,'reason':str(e)});return
 raise RuntimeError('Unexpected acceptance '+name)
expect_fail('actual Old catalog lost global resources',lambda:require_catalog_anchor(oc,g));require_catalog_anchor(nc,g)
tampered=copy.deepcopy(nc);anchor=next(q for q in tampered if 0 in q['groups']);bad_anchor=copy.deepcopy(anchor);bad_anchor['id']='added_future_unpaid_anchor';bad_anchor['components']=[x for x in bad_anchor['components'] if x['sha256'] not in REQUIRED_BASIS_GLOBAL_RESOURCE_SHA];tampered.append(bad_anchor);expect_fail('new anchor alternative would silently drop fixed dependency',lambda:require_catalog_anchor(tampered,g))
# Independently drop only one newly guarded conversion dependency in each actual anchor alternative.
for h in REQUIRED_BASIS_GLOBAL_RESOURCE_SHA:
 bad_one=copy.deepcopy(anchor);bad_one['id']='future_anchor_missing_'+h[:8];bad_one['components']=[x for x in bad_one['components'] if x['sha256']!=h]
 expect_fail('future actual anchor missing '+h,lambda q=bad_one:require_catalog_anchor(nc+[q],g))
color_path=T/'k2_scene_author_color_layers_20261230/actual_scene_candidate_recipe_directory.json';color=rd(color_path)['candidate_recipes'];assert len(color)==1 and color[0]['decoder']=='oeg_hbs_joint_color_layers_v1'
expect_fail('actual color-layer route without mandatory fixed resources',lambda:require_paid_basis_global_resources(color));require_paid_basis_global_resources(color+[anchor]);print_color={'actual_color_recipe_id':color[0]['id'],'actual_color_catalog_SHA':sha(color_path),'color_only_missing_resources_rejected':True,'color_with_fixed_anchor_passed':True}
a=T/'k2_scene_full_independent_optics_20261230/actual_quality_scene_20261230/actual_primary_source_quality_0050.oegsc';b=Bundle(a);expect_fail('actual original selected paid pack',lambda:require_bundle_paid_basis_global_resources(b))
c=W/'actual_group0_fixed_dependency_cold_smoke.oegsc';bb=Bundle(c);require_bundle_paid_basis_global_resources(bb)
d=T/'k2_scene_semantic_graphics_20261230/actual_closed_group12_glyph_opacity.oegsc';dd=Bundle(d);require_bundle_paid_basis_global_resources(dd)
res={'status':'ACTUAL_FIXED_BASIS_DEPENDENCY_GUARD_REGRESSION','actual_valid_current_catalog_SHA':sha(new),'actual_valid_anchor_partial_SHA':sha(c),'actual_valid_glyph_partial_SHA':sha(d),'actual_rejected_cases':bad,'joint_color_route_guard':print_color,'required_basis_global_resource_SHA':REQUIRED_BASIS_GLOBAL_RESOURCE_SHA,'scope':'Actual catalog and paid package checks, current complete mandatory anchor proof, future per-resource altered-catalog rejection. No full scene optimizer or visual data.'}
print(json.dumps(res,indent=2,allow_nan=False))
