"""Actual stored scene qualifications for corrected canonical evaluator v2; no render.
Run with Blender's original shipped Python/OpenImageIO. No new synthetic textures.
"""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass

from canonical_optics_contract import (
    sha,read,full_axis_extents,mask_node,validate_stored_mips,verify_inputs
)


def test_mask():
    seen = []
    def mathop(op,a,b):
        seen.append(op)
        if op == "LESS_THAN":
            return float(a < b)
        if op == "SUBTRACT":
            return a-b
        raise AssertionError(op)
    values = (0.,math.nextafter(.5,0.),.5,math.nextafter(.5,1.),1.)
    result = [mask_node(mathop,v,.5) for v in values]
    assert result == [0.,0.,1.,1.,1.]
    assert seen == ["LESS_THAN","SUBTRACT"] * 5
    return {"inputs":list(values),"visible":result,"actual_builder_operations":seen[:2]}


def test_blender_mask_graph():
    """Actual Blender node API wiring qualification; no scene data or render."""
    import bpy
    material=bpy.data.materials.new("qualification_only_no_render")
    material.use_nodes=True
    nd=material.node_tree.nodes
    lk=material.node_tree.links
    alpha=nd.new("ShaderNodeValue").outputs[0]
    def mathop(op,x,y):
        node=nd.new("ShaderNodeMath")
        node.operation=op
        for i,v in enumerate((x,y)):
            if isinstance(v,(float,int)):
                node.inputs[i].default_value=v
            else:
                lk.new(v,node.inputs[i])
        return node.outputs[0]
    out=mask_node(mathop,alpha,.5)
    n=out.node
    compare=n.inputs[1].links[0].from_node
    assert n.operation=="SUBTRACT" and n.inputs[0].default_value==1
    assert compare.operation=="LESS_THAN" and compare.inputs[1].default_value==.5
    assert compare.inputs[0].links[0].from_socket==alpha
    return {"blender":bpy.app.version_string,"outer":n.operation,
        "comparison":compare.operation,"subtract_from":n.inputs[0].default_value,
        "cutoff":compare.inputs[1].default_value}


def endpoints_actual(directory, geometry, oiio, np):
    a = {r["material"]:r["actual_texture"] for r in directory["rows"]}
    mask = [m for m in geometry["materials"] if m["alpha_mode"]=="MASK"]
    matched = []
    for m in mask:
        mi = m["mi"]
        q = a[mi]
        im = oiio.ImageInput.open(q["path"])
        assert im
        try:
            for level in (2,4,6):
                if level >= q["actual_mip_levels"]:
                    continue
                assert im.seek_subimage(0,level)
                s = im.spec()
                x = im.read_image(0,level,9,10,oiio.FLOAT)
                assert x.size == s.width*s.height
                cutoff = float(m["alpha_cutoff"])
                old = x > cutoff
                fixed = x >= cutoff
                exact = x == cutoff
                assert int((old!=fixed).sum()) == int(exact.sum())
                matched.append({"material":mi,"level":level,"actual_stored_samples":int(x.size),
                    "old_strict_visible":int(old.sum()),"new_standard_visible":int(fixed.sum()),
                    "exact_cutoff_samples":int(exact.sum())})
        finally:
            im.close()
    return {"actual_mask_materials":len(mask),"actual_mip_samples":sum(r["actual_stored_samples"] for r in matched),
        "actual_mask_equality_texels":sum(r["exact_cutoff_samples"] for r in matched),
        "mip_rows":matched}


def make_ref(path):
    return {"path":str(path),"sha256":sha(path)}


def run(root, r):
    # Use actual OIIO supplied by original Blender, not a substitute codec.
    B = r/'artifacts/tmp_probes/k2_upv_graph_20261228/blender_portable/blender-4.5.3-windows-x64'
    os.add_dll_directory(str(B/'blender.shared'))
    import OpenImageIO as oiio
    import numpy as np
    t0=time.monotonic()
    source = root/'actual_full_precomputed_mips_source_directory.json'
    old = root/'actual_full_precomputed_mips_candidate_directory.json'
    repaired = root/'actual_paid_source_color_repair/actual_full_precomputed_mips_candidate_rgb_repair_directory.json'
    old_pair = r/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/actual_all254_native_pair_routes.json'
    old_pack = r/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/actual_assessed_guarded_full147_scene.oegsc'
    new_pair = root/'actual_paid_source_color_repair/actual_all254_native_pair_routes.json'
    new_pack = root/'actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc'
    paths = {
        "source_geometry":make_ref(root/'authored_scene_geometry_manifest.json'),
        "common_emissive":make_ref(root/'common_emissive_tx/actual_common_emissive_directory.json'),
        "compiled_osl_shader":make_ref(root/'actual_oiio_multifield_cloth191/native_multifield_texture.oso')}
    cfg = {**paths,"actual_scene_pack":make_ref(old_pack),"all_native_pair":make_ref(old_pair),
        "mips":{"source":make_ref(source),"candidate":make_ref(old)}}
    geo, pair, tab, em, osl, src_check = verify_inputs(cfg,"source",oiio)
    _,_,_,_,_,old_check = verify_inputs(cfg,"candidate",oiio)
    new_cfg = {**paths,"actual_scene_pack":make_ref(new_pack),"all_native_pair":make_ref(new_pair),
        "mips":{"source":make_ref(source),"candidate":make_ref(repaired)}}
    _,_,_,_,_,new_check = verify_inputs(new_cfg,"candidate",oiio)
    # Real non-square input and actual prior native level0-only cache are used to confirm
    # the full-axis validator rejects a partial underlying file, not only a changed receipt.
    assert list(full_axis_extents((2,8))) == [(2,8),(1,4),(1,2),(1,1)]
    lazy = read(root/'source_lazy_tx/actual_tiled_native_directory.json')
    row = next(x for x in lazy["rows"] if x["actual_texture"]["actual_native_hw"][0] != x["actual_texture"]["actual_native_hw"][1])
    texture = dict(row["actual_texture"])
    texture["actual_mip_levels"] = len(list(full_axis_extents(texture["actual_native_hw"])))
    rejected = False
    try:
        validate_stored_mips(texture["path"],texture,oiio)
    except ValueError as e:
        rejected = ("Missing mip 1" in str(e))
    assert rejected, "The actual historical native-only cache must reject the full-chain claim"
    # Compare source, old and RGB repair, only actual already-written stored levels.
    mask = {k:endpoints_actual(read(p),geo,oiio,np) for k,p in (("source",source),("old_candidate",old),("rgb_repaired",repaired))}
    return {"status":"ACTUAL_CANONICAL_OPTICS_V2_NO_RENDER_VALIDATION",
        "original_oiio_version":oiio.VERSION_STRING,
        "actual_original_source_and_old_paid_mip_manifests_sha256":[sha(source),sha(old)],
        "actual_rgb_repaired_mip_manifest_sha256":sha(repaired),
        "actual_arms_full_axis_verified":{"source":src_check,"old_candidate":old_check,"rgb_repaired":new_check},
        "actual_historical_non_square_partial_file_rejected":True,
        "actual_partial_material":row["material"],"actual_partial_native_hw":texture["actual_native_hw"],
        "endpoint_operator_test":test_mask(),"actual_mask_stored_boundary":mask,
        "actual_elapsed_seconds":time.monotonic()-t0,
        "scope":"Read-only actual old full-scene render inputs and stored mips. No source/candidate change, no rendered image, no product certification. Legacy renderer used strict > cutoff; the corrected evaluator uses glTF >=. All source/candidate per-pixel threshold comparisons here are diagnostic coverage bounds at stored texels, not screen pixels or quality gates."}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--audit-root",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    assert not a.receipt.exists()
    x=run(a.audit_root,a.repo)
    a.receipt.write_bytes((json.dumps(x,indent=2)+"\n").encode("utf8"))
    print("ACTUAL_V2_NO_RENDER_TEST_COMPLETE",a.receipt,sha(a.receipt),x["actual_elapsed_seconds"])
