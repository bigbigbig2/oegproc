"""Shared data provenance and read-only historical interfaces for K2-IC1."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import importlib.metadata

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
from PIL import Image
from oegproc import paths

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = paths.REPO_ROOT
PROBE = paths.TMP_GPU_PROBES_DIR
REPORTS = paths.GATE_REPORTS_DIR
WORK = PROBE / "k2_ic1_20261227"
REPORT = REPORTS / WORK.name
S2 = PROBE / "step2a_uv_cov2x2_bistro_20261227"
SLOTS = S2 / "bistro_slots_s2a"
ARM = "s2a_uv_only_target"
NREF = REPORTS / "native_reference_20261226/source"
BIND = PROBE / "bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg"
REG = "03d7b7f5fe4449ee3cce2d2d5ff0626e6de740a8"
DOC = "docs/research/20261227-k2-ic1-structure-capacity-direct-uv.md"
LOCK = "39f6ba48776444b7c76e4d0dd8e0b92c6d2a036317ff53dff33300d5946576d6"
sys.path.insert(0, str(S2))
import run_step2a_bistro as previous
import codec_s2a as s2
import codec_k2b3 as c3
import run_k2b as k2
import run_bistro_sg2mr as sg
from oegproc.judge import judge_v3 as judge


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def file_hash(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Finish the entire file before publishing. Refuse to replace prior evidence.
    payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    put(path, payload)


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Different evidence at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).rename(path)


def verify_inputs():
    protocol = subprocess.check_output(["git", "show", REG + ":" + DOC], cwd=ROOT)
    assert sha(protocol) == LOCK and (ROOT / DOC).read_bytes().startswith(protocol)
    frozen = {
        NREF / "manifest.json": "346195cdb55e05fcf3ba230742174c959cb44ec35d2e750b21315b2817f3dcbc",
        previous.REPORT_DIR / "final_decision.json": "bdf9120044f9895b03c895ec8580787cdec2c2b63c543990d2578749a533d948",
        BIND: "d0ad81509e1608971d97eb2d655a19f23a25867ba936a1ba547dcbf7562d17e4",
        Path(s2.__file__): "f1b403ab9f7621567c1c6293353c5ff6abd02c8e1e1d23d45789ebe9262752f3",
        Path(previous.__file__): "df3b353ded1d4081ac98f4827a95333b5144c7c9913cbff879bcb9be0a54f699",
        Path(c3.__file__): "b72a30034b648de75ea260ba1dfd100cb2d149831d7c1648b85220c56831500f",
        Path(k2.__file__): "6c012890212fbf7a781ffea2716da1e0af1b0574644aaf293c1f33cfeb9d6f94",
        c3.CJXL_EXE: "20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97",
        c3.DJXL_EXE: "81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c",
        k2.PHASE1_REF_EXE: "5cd69691eb241a78f6dbe2e20c8870763990babd4aea34f5f1ad417eddb4b876",
        k2.TEXCONV_EXE: "a28bdc9578715f09612507235b55827600599b58e5fcf912d76e5336615d25ad",
        paths.BISTRO_GLTF_PATH: read(previous.REPORT_DIR / "final_decision.json")["bistro_gltf_sha256"],
    }
    for path, expected in frozen.items():
        assert file_hash(path) == expected, path
    versions = {p: importlib.metadata.version(p) for p in
                ("numpy", "opencv-python-headless", "flip-evaluator", "pillow", "zstandard")}
    for mod in (sg, judge):
        frozen[Path(mod.__file__)] = file_hash(Path(mod.__file__))
    put(REPORT / "preregistered_protocol.md", protocol)
    save(REPORT / "inputs.json", dict(protocol=LOCK, commit=REG, versions=versions,
        sha256={p.relative_to(ROOT).as_posix(): h for p, h in frozen.items()}))
    WORK.mkdir(parents=True, exist_ok=True)


def scene_data():
    scene = previous.UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    materials = {m["mat_index"]: m for m in sg.decode_bistro_material_bindings_independent(BIND.read_bytes())}
    meshes, bindings = s2.build_gltf_uv_raster_index(scene)
    return scene, materials, meshes, bindings


def source_mask(scene, meshes, md):
    return s2.rasterize_material_uv_mask_from_gltf(md["mat_index"], *md["display_hw_svbrdf"], meshes, scene)


def slot_meta(i):
    return read(SLOTS / "meta" / f"im_{i:03d}.json")


def original(i):
    data = (SLOTS / ARM / f"im_{i:03d}.oegbs2a").read_bytes()
    pk = slot_meta(i)["packets"][ARM]
    assert sha(data) == pk["sha256"] and len(data) == pk["total_bytes"]
    return data


def bound_ids(md):
    return sorted({i for role, i in md["slots"].items() if role in ("nm", "bc", "oc", "mr")})


def render_slots(md, tmp, replacements, edge):
    slots = {}
    cost = 0
    for i in bound_ids(md):
        blob = replacements[i] if i in replacements else original(i)
        cost += len(blob)
        ctx = s2.DecodedBs2aSlotContext(blob, tmp, f"decode{i}")
        slots[i] = ctx.decode_full_slot_dict()
    maps = previous._eval_bistro_crop_maps(md, slots, 0, 0, edge, edge,
                                           apply_metal_deadzone=True, apply_f0_ringing_guard=True)
    return maps, cost


def c9(maps):
    planes = [*np.moveaxis(maps["albedo"], -1, 0), (maps["nx"] + 1) / 2, (maps["ny"] + 1) / 2]
    planes.extend(maps[k] for k in ("ao", "rough", "metal", "aux"))
    return np.rint(np.clip(np.stack(planes, axis=2), 0, 1) * 255).astype(np.uint8)


def started():
    verify_inputs()
    print("Verified preregistration and input hashes", flush=True)
    return time.monotonic()
