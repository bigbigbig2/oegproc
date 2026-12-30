"""Fail-closed fixed basis global dependency invariant for OEGHSC01 research.
No new container/production ABI fields. Current complete scene uses a mandatory
basis group anchor whose every possible cover must carry actual shared bytes.
Even if any later solver/selector is bypassed, selected and actual paid bundle
must still contain all four immutable global conversion source components.
"""
REQUIRED_BASIS_GLOBAL_RESOURCE_SHA={
 'a45e17c07e5cf32aa48b56866609741fd62ec9df74125f06d2401dc036e6d19d':75212,
 '426dd17bc0a943a85440574153bd09b6a50d5d921d10ecb9389893b94debf252':6218,
 '8b4daf1380113982040c58df49f47031ce4329f76c4e81fbe491b3830bb89434':67099,
 'df3b353ded1d4081ac98f4827a95333b5144c7c9913cbff879bcb9be0a54f699':65983,
}
BASIS_DECODER_IDS=frozenset(('oeg_hbs_source_slot_v1','oeg_hbs_tiled_source_slot_v1','source_glyph_opacity_basis_v1','oeg_hbs_joint_color_layers_v1','oeg_hbs_shared_texton_normal_v1','oeg_hbs_shared_texton_whole_normal_v1'))

def require(c,text):
 if not c:raise ValueError(text)

def components(qs):
 by={}
 for q in qs:
  for x in q['components']:
   h=x['sha256'];n=x['B'];require(h not in by or by[h]==n,'conflicting fixed dependency fee');by[h]=n
 return by

def require_paid_basis_global_resources(qs):
 if not any(q['decoder'] in BASIS_DECODER_IDS for q in qs):return
 by=components(qs)
 for h,n in REQUIRED_BASIS_GLOBAL_RESOURCE_SHA.items():require(by.get(h)==n,'Missing required_basis_global_resource_SHA '+h)

def require_catalog_anchor(pool,groups,anchor_group=0):
 """Complete-cover precondition: every allowable covering choice pays all four SHAs.
 No reliance on a currently selected unrelated route. Reject missing anchor or
 any new competing anchor containing incomplete bytes. Partial future route
 sets instead must satisfy require_paid_basis_global_resources directly.
 """
 if not any(q['decoder'] in BASIS_DECODER_IDS for q in pool):return
 require(anchor_group in groups,'Missing mandatory fixed basis dependency anchor group')
 covers=[q for q in pool if anchor_group in q['groups']]
 require(bool(covers),'No candidate covers mandatory fixed basis dependency anchor')
 for q in covers:
  by=components([q])
  for h,n in REQUIRED_BASIS_GLOBAL_RESOURCE_SHA.items():require(by.get(h)==n,'Missing required_basis_global_resource_SHA in possible anchor '+q['id']+': '+h)

def require_bundle_paid_basis_global_resources(bundle):
 qs=bundle.metadata['recipes'];require_paid_basis_global_resources(qs)
 if not any(q['decoder'] in BASIS_DECODER_IDS for q in qs):return
 for h,n in REQUIRED_BASIS_GLOBAL_RESOURCE_SHA.items():
  require(h in bundle.blobs and bundle.blobs[h][1]==n,'Actual bundle missing fixed basis global dependency '+h);bundle.verify_blob(h)
