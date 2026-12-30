# Canonical full-scene research optics v2

This isolated evaluator is a mechanical descendant of the actual completed
Blender 4.5.3/Cycles CPU OSL full-scene ordinary comparison, not a production
renderer or a new frozen physical reference. Historical render inputs, images,
receipts, Judge, BC and ABI remain unchanged.

Changes: glTF MASK rejects only alpha < cutoff (1 - LESS_THAN); verify actual
stored 10-float OIIO mip chain to 1x1 over both axes, including rectangular
textures; verify actual paid package and source/candidate native routing lineage.
No new scene render was performed to qualify these changes.

The source is the actual original Bistro DDS plus frozen binding and guarded
canonical nine-field SG2MR conversion, not absolute author SpecGloss optics.
The original static geometry/TBN is retained, with known source tangent
degeneracies. The fixed ordinary author camera is private local input. Common
emissive/transmission inputs outside nine fields remain unchanged. Cycles AgX,
24 spp, CPU OSL, original glTF light energy, no finite point range, neutral sky,
AO multiplied into base color, normalized mean normal and straight-alpha box
Mips are shared diagnostic approximations. No BC, target GPU, Halo, production
Mip, complete dynamic optics, or visual acceptance claim.

## Input contract
Local JSON only (never commit camera matrices, source data or observer outputs):
- source_geometry, actual_scene_pack, all_native_pair, common_emissive,
  compiled_osl_shader: each {path, sha256}.
- mips: {source: {path, sha256}, candidate: {path, sha256}}.
- new_output_directory: new explicit evaluator output directory.
The source-only mip receipt may be reused after source-reference SHA equality;
candidate mip receipt must name the exact new paid packet and full native pair.
The compiled OSL shader must match the included original text source.

Use the existing shared CPU lock and RAM guard outside this renderer, with local
Blender 4.5.3, no visible windows, OEG_FULL_SCENE_CPU_THREADS=2..8.
The renderer receives --contract <local JSON> --arm source|candidate only.
New output paths must not overlap historical outputs. Do not send the contract,
camera/observer sample coordinates or source/decoded textures to encoders.

Testing: use original Blender bundled Python/OpenImageIO to run
test_actual_canonical_optics.py --repo <repo> --audit-root <existing evaluator>
--receipt <fresh local aggregate>. Tests inspect all original, prior selected
and RGB-repaired actual native mip files; no additional cache or full scene
render is started. The historical native-only rectangular source file provides
a real failed control, not a fabricated codec. test_blender_mask_graph() also
checks the actual Blender node wiring without rendering. Stored texel counts
are diagnostics, not screen pixel overlap or human quality gates.
