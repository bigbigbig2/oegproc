"""K2-UPV source and evidence adapters; no codec or evaluation reinvention."""
from __future__ import annotations
from pathlib import Path
import ast
import gc
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT/"artifacts/tmp_probes/k2_upv_20261228"
REPORT = ROOT/"artifacts/gate_reports/k2_upv_20261228"
DOC = "docs/research/20261228-k2-ultimate-budget-program-vector-competition.md"
PREREG_SHA = "b567d15b80951e379a19da4c498808959086e072779ae0f615d6c2abc22735c4"
PREREG_COMMIT = "e1ab362"
R2DIR = ROOT/"scripts/research/k2_r2_poc"
MS2DIR = ROOT/"scripts/research/k2_r2_ms2"
MS1DIR = ROOT/"scripts/research/k2_r2_ms1"
ARCHIVED = ROOT/"artifacts/tmp_probes"
ORDER = ("albedo", "nx", "ny", "rough", "ao", "metal", "aux")
for p in (ROOT/"src", R2DIR, MS2DIR, MS1DIR,
          ARCHIVED/"bistro_slot_sg2mr_20261226", ARCHIVED/"step1_purified_bistro_20261227",
          ARCHIVED/"step2a_uv_cov2x2_bistro_20261227", ARCHIVED/"structure_perceptual_20261226",
          ARCHIVED/"structure_perceptual_k2b2_20261226"):
    if str(p) not in sys.path:
        sys.path.insert(0,str(p))


def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def setup():
    original = subprocess.check_output(["git","show",f"{PREREG_COMMIT}:{DOC}"],cwd=ROOT)
    if hashlib.sha256(original).hexdigest()!=PREREG_SHA or not (ROOT/DOC).read_bytes().startswith(original):
        raise RuntimeError("Preregistered protocol not intact")
    WORK.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/"preregistered_protocol.md").write_bytes(original)


def write_json(p, data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n","utf-8",newline="\n")


def canonical_source(mi):
    """Invoke original archived R2 full source-loader body, unchanged.
    Isolate it from unrelated historical encoder/legacy gate imports.
    """
    import run_bistro_sg2mr as sg
    import run_step2a_bistro as r_s2a
    from oegproc.gltf_io import UniversalGltfScene
    from oegproc import paths
    scene=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    bind=ARCHIVED/"bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg"
    md=next(m for m in sg.decode_bistro_material_bindings_independent(bind.read_bytes())
            if m["mat_index"]==mi)
    src_path=R2DIR/"run_r2_poc.py"
    tree=ast.parse(src_path.read_text("utf-8"))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_load_full_4k_canonical_maps")
    ns={"np":np,"gc":gc,"r_s2a":r_s2a,"UniversalGltfScene":UniversalGltfScene}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src_path),"exec"),ns)
    maps=ns[node.name](scene,md)
    if set(maps)!=set(ORDER):
        raise RuntimeError("Source loader changed channel ABI")
    return scene,md,maps


def estimate_uv_scale(scene, mi):
    """Measured world triangle / sampled UV area ratio, not fabricated scan scale."""
    mat=scene.material(mi); binding=mat.bindings["nm"]
    ratios=[]
    for ni,node in enumerate(scene.gltf["nodes"]):
        if "mesh" not in node: continue
        m=int(node["mesh"])
        if scene.gltf["meshes"][m]["primitives"][0].get("material")!=mi: continue
        p=scene.read_primitive(m)
        uv=binding.sampled_uv(p.uv_sets)
        wp=p.position @ scene.world_mat(ni)[:3,:3].T
        tri=p.triangles
        w1=wp[tri[:,1]]-wp[tri[:,0]];w2=wp[tri[:,2]]-wp[tri[:,0]]
        u1=uv[tri[:,1]]-uv[tri[:,0]];u2=uv[tri[:,2]]-uv[tri[:,0]]
        wa=np.linalg.norm(np.cross(w1,w2),axis=1);ua=np.abs(u1[:,0]*u2[:,1]-u1[:,1]*u2[:,0])
        valid=(wa>1e-12)&(ua>1e-12)
        ratios.extend(np.sqrt(wa[valid]/ua[valid]).tolist())
    if not ratios: raise RuntimeError("No actual material UV/world scale data")
    q=np.quantile(ratios,[.05,.5,.95])
    return float(q[1]),{"triangles":len(ratios),"q05_m":float(q[0]),"median_m":float(q[1]),"q95_m":float(q[2])}


def rgb8(a):
    return np.rint(np.clip(a,0,1)*255).astype(np.uint8)


def author_inputs(refdir,stem,maps):
    refdir.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb8(maps["albedo"])).save(refdir/f"{stem}_diff_1k.png")
    nx,ny=maps["nx"],maps["ny"]
    nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
    nor=np.stack([nx,ny,nz],axis=-1)
    length=np.maximum(np.linalg.norm(nor,axis=-1,keepdims=True),1e-8)
    Image.fromarray(rgb8(.5*(nor/length)+.5)).save(refdir/f"{stem}_nor_gl_1k.png")
    Image.fromarray(rgb8(maps["rough"])).save(refdir/f"{stem}_rough_1k.png")


def render_native(maps):
    """Existing real unclamped GGX PBR research renderer, all native rows."""
    from eval_r2_diagnostics import render_unclamped_ggx_probes,build_offaxis_and_grazing_probes
    probes=build_offaxis_and_grazing_probes()
    h,w=maps["nx"].shape
    out=[np.empty((h,w,3),np.uint8) for _ in range(2)]
    for y in range(0,h,256):
        result=render_unclamped_ggx_probes({k:v[y:y+256] for k,v in maps.items()},
                                        [probes[6],probes[5]],denom_eps=1e-12)
        for i in range(2): out[i][y:y+256]=rgb8(result[i])
    return out


def save_ab(ref_maps,cand_maps,outdir):
    import cv2
    from PIL import ImageDraw
    outdir.mkdir(parents=True,exist_ok=True)
    if ref_maps["nx"].shape!=cand_maps["nx"].shape:
        raise ValueError("Native dimensions differ")
    results=[]
    for view,ref,rec in zip(("ordinary","grazing82"),render_native(ref_maps),render_native(cand_maps)):
        left=Image.fromarray(ref);right=Image.fromarray(rec)
        full_a=outdir/f"{view}_original_native.png";full_b=outdir/f"{view}_reconstruction_native.png"
        left.save(full_a,compress_level=1);right.save(full_b,compress_level=1)
        w,h=left.size; sheet=Image.new("RGB",(2*w+36,h+54),(18,20,24))
        ImageDraw.Draw(sheet).text((12,8),f"Original {w}x{h}",fill="white")
        ImageDraw.Draw(sheet).text((w+24,8),f"Reconstructed {w}x{h}",fill="white")
        sheet.paste(left,(12,42));sheet.paste(right,(w+24,42))
        full_ab=outdir/f"{view}_native_AB.png";sheet.save(full_ab,compress_level=1)
        scale=min(1,1024/max(w,h));size=(round(w*scale),round(h*scale))
        display_a=outdir/f"{view}_original_display.png";display_b=outdir/f"{view}_reconstruction_display.png"
        Image.fromarray(cv2.resize(ref,size,interpolation=cv2.INTER_AREA)).save(display_a)
        Image.fromarray(cv2.resize(rec,size,interpolation=cv2.INTER_AREA)).save(display_b)
        results.append({"view":view,"native_wh":[w,h],"display_wh":list(size),
                        "original":str(full_a),"reconstruction":str(full_b),"comparison":str(full_ab),
                        "display_ref":str(display_a),"display_rec":str(display_b)})
    return results


def restrict_cpu():
    """Limit our process and inherited author children only, never external work."""
    if os.name=="nt":
        import ctypes
        kernel=ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        pp=ctypes.c_size_t();ss=ctypes.c_size_t();handle=kernel.GetCurrentProcess()
        if kernel.GetProcessAffinityMask(ctypes.c_void_p(handle),ctypes.byref(pp),ctypes.byref(ss)):
            bits=[1<<i for i in range(pp.value.bit_length()) if pp.value&(1<<i)]
            if len(bits)>4: kernel.SetProcessAffinityMask(ctypes.c_void_p(handle),ctypes.c_size_t(sum(bits[:4])))
