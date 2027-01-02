"""Immutable step-0 and frozen-8192 full spatial bundle qualification, protocol 3ec2c9f.

CPU2 only. The trusted checkpoint is used exclusively by the independent
Torch F64 reference. Paid children prohibit Torch and every external open.
Owner/page/isolation/negative receipts are independently resumable. No source
image, live checkpoint, private evaluation, optimizer or GPU is consumed.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import reference, rss_bytes, writer_lock
from joint_train import json_write
from spatial_model import SpatialG, values_to_groups
import spatial_numpy as reference_math
import spatial_ranges_torch
from joint_numpy import network_to_native

PROTOCOL = "3ec2c9f610e78566d1ad123d3d356c494e8955de"
INITIAL_PROTOCOL = "767f9936102066fc32810add6bc61554c84e8e0b"
INITIAL_SHA = "998baf446a38f48ed3ea6dbd422093eafc6252bb07506b702b5c9216652e1daa"
SELECTION_SHA = "d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9"
CONDITION_QUAL_SHA = "b4abaf68b73a1607243a05171d56a94a3845470e858b42bf5078383ac477ee1d"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
TANH_TOLERANCE = 1e-7
UNORM_TOLERANCE = 2e-6
SIGNED_SCALAR_TOLERANCE = 2e-6
SIGNED_NORMAL_TOLERANCE = 4e-6


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Native comparison shape/finite failure")
    return {"max_abs": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
            "bit_mismatches": int(np.count_nonzero(a.astype(np.float32).view(np.uint32) != b.astype(np.float32).view(np.uint32))),
            "candidate_sha256": digest(a), "reference_sha256": digest(b), "elements": a.size}


def guard(output, started, seconds):
    data = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
            "free_disk_B": shutil.disk_usage(output).free,
            "artifact_B": sum(path.stat().st_size for path in output.rglob("*") if path.is_file())}
    if data["elapsed_s"] > seconds or data["RSS_B"] > 3 * 2**30 or data["free_disk_B"] < 40 * 2**30 or data["artifact_B"] > 64 * 2**20:
        raise RuntimeError("Spatial packet qualification resource bound " + str(data))
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU qualification unexpectedly initialized CUDA")
    return data


def load_paid(manifest_path):
    manifest = json.loads(manifest_path.read_bytes())
    decoder_path = (manifest_path.parent / manifest["decoder"]).resolve()
    if not decoder_path.is_relative_to(manifest_path.parent):
        raise ValueError("Paid decoder path escapes bundle")
    spec = importlib.util.spec_from_file_location("qualified_paid_spatial_decoder", decoder_path)
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    return manifest, module.Decoder(manifest_path, verify_files=False)


def protocol_blob(commit):
    blob = subprocess.check_output(["git", "show", commit + ":docs/research/20261230-k2-scene-capacity.md"],
                                   cwd=REPO_ROOT, timeout=15)
    return {"commit": commit, "sha256": hashlib.sha256(blob).hexdigest()}


def validate(args, manifest, decoder):
    if args.checkpoint.name not in ("initial.pt", "frozen_step_8192.pt"):
        raise ValueError("Only immutable initial.pt or frozen_step_8192.pt checkpoints are accepted")
    expected_step = 0 if args.checkpoint.name == "initial.pt" else 8192
    expected_sha = args.expected_checkpoint_sha256 or (INITIAL_SHA if expected_step == 0 else None)
    if not expected_sha or len(expected_sha) != 64:
        raise ValueError("Explicit 64-hex expected checkpoint SHA is required")
    expected_sha = expected_sha.lower()
    checkpoint_ref = reference(args.checkpoint)
    if checkpoint_ref["sha256"] != expected_sha:
        raise ValueError("Immutable checkpoint SHA mismatch")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state["format"] != "OEG_SPATIAL_COMMON_TRAINING_V1" or state["step"] != expected_step:
        raise ValueError("Expected immutable spatial training checkpoint at registered step")
    if manifest["provenance"]["checkpoint"]["sha256"] != expected_sha or manifest["provenance"]["step"] != expected_step:
        raise ValueError("Paid bundle provenance differs from requested immutable checkpoint")
    allowed_protocols = {protocol_blob(PROTOCOL)["commit"]}
    if expected_step == 0:
        allowed_protocols.add(INITIAL_PROTOCOL)
    if manifest.get("protocol", {}).get("commit") not in allowed_protocols:
        raise ValueError("Paid bundle protocol commit differs from registered protocol")
    for name, item in state["code_identity"].items():
        if reference(Path(__file__).with_name(name))["sha256"] != item["sha256"]:
            raise ValueError("Frozen reference implementation changed " + name)
    source_manifest = json.loads(Path(state["dataset_identity"]["native_manifest"]["path"]).read_bytes())
    wanted = {row["material"]: row for row in source_manifest["materials"]}
    if len(decoder.materials) != 60 or len(decoder.owners) != 58:
        raise ValueError("Complete paid metadata coverage required")
    for material, expected in wanted.items():
        actual = decoder.materials[material]
        if any(actual[key] != expected[key] for key in expected):
            raise ValueError("Paid material/source semantics mismatch")
    expected_condition = state["dataset_identity"]["conditions_manifest"]
    if reference(decoder.conditions.manifest_path)["sha256"] != expected_condition["sha256"]:
        raise ValueError("Paid normalized conditions differ from checkpoint")
    if sorted(decoder.inputs) != sorted(state["owner_inputs"]) or len(decoder.inputs) != 57:
        raise ValueError("Paid style/seed owner coverage differs")
    for owner, item in decoder.inputs.items():
        style = np.asarray(item["style"])
        seeds = np.asarray(item["seeds"])
        expected = state["owner_inputs"][owner]
        if style.shape != (20,) or style.dtype != np.float32 or not np.array_equal(style.view(np.uint32), expected["style"].numpy().view(np.uint32)):
            raise ValueError("Paid style input differs")
        if seeds.shape != (10,) or seeds.dtype != np.uint32 or not np.array_equal(seeds, expected["seeds"].numpy()):
            raise ValueError("Paid seed input differs")
    model32 = SpatialG().cpu().eval().requires_grad_(False)
    model32.load_state_dict(state["model_state"], strict=True)
    exported = model32.numpy_layers()
    if len(decoder.layers) != 4:
        raise ValueError("Expected all four shared model layers")
    for index, expected in enumerate(exported):
        actual = decoder.layers[index]
        for key, value in expected.items():
            if key == "eps":
                if float(actual[key]) != float(value):
                    raise ValueError("Paid original BN epsilon differs")
            else:
                array = np.asarray(actual[key])
                if array.dtype != np.float32 or array.shape != value.shape or not np.array_equal(array.view(np.uint32), value.view(np.uint32)):
                    raise ValueError(f"Paid common layer/BN differs {index}/{key}")
    model64 = SpatialG().cpu().double().eval().requires_grad_(False)
    model64.load_state_dict(state["model_state"], strict=True)
    files = manifest["files"]
    actual_bytes = len(args.manifest.read_bytes())
    for name, item in files.items():
        path = (args.manifest.parent / name).resolve()
        if not path.is_relative_to(args.manifest.parent) or path.stat().st_size != item["bytes"]:
            raise ValueError("Paid file extent/size differs")
        actual_bytes += item["bytes"]
    if actual_bytes != decoder.actual_paid_bytes or actual_bytes != manifest["actual_paid_bytes"]:
        raise ValueError("Complete model bundle byte ledger mismatch")
    selection_path = WORK / "field_scalar_qualification_v4/frozen_inputs.json"
    condition_qual_path = WORK / "spatial_conditions_qualification_full_v1/qualification.json"
    if reference(selection_path)["sha256"] != SELECTION_SHA or reference(condition_qual_path)["sha256"] != CONDITION_QUAL_SHA:
        raise ValueError("Fixed source block qualification identity changed")
    selected = json.loads(selection_path.read_bytes())["selection"]
    qualified_sources = {row["owner"]: row for row in json.loads(condition_qual_path.read_bytes())["source_comparisons"]}
    return state, expected_step, model32, model64, selected, qualified_sources


def freeze(args, state, expected_step, selected):
    record = {"protocol": protocol_blob(PROTOCOL),
              "manifest": reference(args.manifest), "checkpoint": reference(args.checkpoint),
              "step": expected_step, "code": reference(__file__), "training_code": state["code_identity"],
              "selection": reference(WORK / "field_scalar_qualification_v4/frozen_inputs.json"),
              "source_blocks": selected, "window_materials": list(args.window_materials),
              "tolerances": {"Tanh_F32": TANH_TOLERANCE, "UNORM9": UNORM_TOLERANCE,
                             "signed_scalar7": SIGNED_SCALAR_TOLERANCE, "signed_normal2": SIGNED_NORMAL_TOLERANCE},
              "reference": "CPU Torch original SpatialG F64 on exact F32 stored state/input; Tanh rounded F32 then qualified range interface (UNORM9) and final signed-native constants",
              "scope": f"Immutable step{expected_step} paid bundle parity/isolation/negative controls, CPU-only F64 reference. No source fitting, private evaluation or GPU"}
    path = args.output / "frozen_inputs.json"
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError("Qualification resume identity changed")
    else:
        json_write(path, record)
        shutil.copyfile(__file__, args.output / "executed_entry_snapshot.py")
    return reference(path)


def truth_and_paid_stages(model, state, decoder, material, selected):
    owner = selected["owner"]
    mask, native = decoder.conditions.constants(material)
    if bool(mask.all()):
        unorm_const = native.copy()
        unorm_const[3:5] = (unorm_const[3:5] + np.float32(1)) * np.float32(.5)
        signed_const = np.broadcast_to(native, (128, 128, 9)).copy()
        unorm_grid = np.broadcast_to(unorm_const, (128, 128, 9)).copy()
        zeros_tanh = np.zeros((9, 128, 128), dtype=np.float32)
        return (zeros_tanh, unorm_grid, signed_const, zeros_tanh, unorm_grid,
                {"route": "CONST9", "constant_exact": True})
    item = state["owner_inputs"][owner]
    prepared = reference_math.prepare_inputs(decoder.conditions, material, *selected["tile_xy"], item["seeds"].numpy())
    latent = np.concatenate((np.broadcast_to(item["style"].numpy()[:, None, None], (20, 12, 12)), prepared["noise"]), axis=0)
    dtype = next(model.parameters()).dtype
    latent_tensor = torch.from_numpy(latent[None].copy()).to(dtype=dtype)
    conditions = [torch.from_numpy(value[None]).to(dtype=dtype) for value in prepared["conditions"]]
    with torch.inference_mode():
        torch_tanh = model(latent_tensor, conditions).float()[0].numpy()
        heads = values_to_groups(torch.from_numpy(torch_tanh[None]))[0]
        torch_unorm_groups, diag = spatial_ranges_torch.decode(
            heads, torch.from_numpy(prepared["root10"]), prepared["ranges"],
            torch.from_numpy(mask), torch.from_numpy(native))
    torch_unorm = reference_math.groups_to_chw(torch_unorm_groups.numpy()).transpose(1, 2, 0).copy()
    torch_signed = torch_unorm.copy()
    torch_signed[..., 3:5] = torch_signed[..., 3:5] * np.float32(2) - np.float32(1)
    torch_signed[..., mask] = native[mask]

    paid_prep = decoder.math.prepare_inputs(decoder.conditions, material, *selected["tile_xy"], decoder.inputs[owner]["seeds"])
    paid_latent = np.concatenate((np.broadcast_to(decoder.inputs[owner]["style"][:, None, None], (20, 12, 12)), paid_prep["noise"]), axis=0)
    paid_tanh = decoder.math.forward(decoder.layers, paid_latent, paid_prep["conditions"])
    paid_unorm_groups, _ = decoder.range_math.decode(decoder.math.values_to_groups(paid_tanh), paid_prep["root10"], paid_prep["ranges"], mask, native)
    paid_unorm = decoder.math.groups_to_chw(paid_unorm_groups).transpose(1, 2, 0).copy()
    return (torch_tanh, torch_unorm, torch_signed, paid_tanh, paid_unorm,
            {"route": "G_F64" if dtype == torch.float64 else "G_CPU_F32",
             "Tanh_sha256": digest(torch_tanh),
             "unit_DC_max_abs": float(np.max(np.abs(diag["unit_scalars"].numpy().mean(1) - prepared["root10"][:, 3:]))),
             "normal_lambda_min": float(diag["lambda"].min()),
             "read_receipt": prepared["read_receipt"]})


def numeric(args, decoder, state, model32, model64, selected, qualified_sources, frozen_ref, started):
    for picked in selected:
        owner = picked["owner"]
        path = args.output / f"numeric_owner_{owner:03d}.json"
        if path.exists():
            if json.loads(path.read_bytes())["frozen_inputs"] != frozen_ref:
                raise ValueError("Numeric owner resume differs")
            continue
        if time.monotonic() - started > args.seconds - 12:
            return
        guard(args.output, started, args.seconds)
        tick = time.monotonic()
        members = sorted(material for material, row in decoder.materials.items() if row["owner"] == owner)
        material = members[0]
        ref_tanh, ref_unorm, ref_signed, paid_tanh, paid_unorm, reference_diag = truth_and_paid_stages(
            model64, state, decoder, material, picked)
        _, cpu32_unorm, cpu32_signed, _, _, _ = truth_and_paid_stages(model32, state, decoder, material, picked)
        value = np.asarray(decoder.canonical(material, *picked["tile_xy"]))
        if value.shape != (128, 128, 9) or value.dtype != np.float32:
            raise ValueError("Native canonical output must be F32 HWC9")
        expected_from_paid_unorm = paid_unorm.copy()
        mask, native = decoder.conditions.constants(material)
        if not bool(mask.all()):
            expected_from_paid_unorm[..., 3:5] = expected_from_paid_unorm[..., 3:5] * np.float32(2) - np.float32(1)
            expected_from_paid_unorm[..., mask] = native[mask]
        else:
            expected_from_paid_unorm = np.broadcast_to(native, (128, 128, 9)).copy()
        if not np.array_equal(value.view(np.uint32), expected_from_paid_unorm.view(np.uint32)):
            raise ValueError("Decoder canonical output differs from staged paid UNORM->signed conversion")
        tanh_parity = compare(paid_tanh, ref_tanh)
        unorm_parity = compare(paid_unorm, ref_unorm)
        signed_parity = compare(value, ref_signed)
        unorm_per_channel = np.max(np.abs(paid_unorm.astype(np.float64) - ref_unorm.astype(np.float64)), axis=(0, 1)).tolist()
        signed_per_channel = np.max(np.abs(value.astype(np.float64) - ref_signed.astype(np.float64)), axis=(0, 1)).tolist()
        signed_scalar_max = max(signed_per_channel[i] for i in (0, 1, 2, 5, 6, 7, 8))
        signed_normal_max = max(signed_per_channel[3], signed_per_channel[4])
        exact = bool(np.array_equal(np.ascontiguousarray(value[..., mask]).view(np.uint32),
                                    np.broadcast_to(native[mask], value[..., mask].shape).copy().view(np.uint32)))
        aliases = []
        for alias in members[1:]:
            repeated = decoder.canonical(alias, *picked["tile_xy"])
            equal = bool(np.array_equal(value.view(np.uint32), repeated.view(np.uint32)))
            aliases.append({"material": alias, "bit_exact": equal, "sha256": digest(repeated)})
            if not equal:
                raise ValueError("Actual source aliases disagree")
        row = {"frozen_inputs": frozen_ref, "owner": owner, "material": material, "bindings": members,
               "tile_xy": picked["tile_xy"], "source_sha": picked["source_sha"],
               "source_cache_block_sha256": qualified_sources[owner]["source_block_sha256"],
               "source_block_identity_scope": "Previously qualified normalized-condition build, no source pixels read by this qualification",
               "Tanh_F32_parity": tanh_parity,
               "unorm9_F64_parity": unorm_parity,
               "unorm9_per_channel_error": unorm_per_channel,
               "native_F64_parity": signed_parity,
               "native_per_channel_error": signed_per_channel,
               "signed_scalar7_max_abs": signed_scalar_max,
               "signed_normal2_max_abs": signed_normal_max,
               "CPU_F32_eval_to_F64_UNORM9_reference": compare(cpu32_unorm, ref_unorm),
               "CPU_F32_eval_to_F64_capacity_reference": compare(cpu32_signed, ref_signed),
               "reference_diagnostics": reference_diag, "native_constants_bit_exact": exact,
               "aliases": aliases, "paid_native_sha256": digest(value),
               "read_receipt": decoder.last_read, "seconds": time.monotonic() - tick,
               "resources": guard(args.output, started, args.seconds)}
        json_write(path, row)
        if (tanh_parity["max_abs"] > TANH_TOLERANCE or unorm_parity["max_abs"] > UNORM_TOLERANCE
                or signed_scalar_max > SIGNED_SCALAR_TOLERANCE or signed_normal_max > SIGNED_NORMAL_TOLERANCE
                or not exact):
            raise ValueError(f"Registered Tanh/UNORM2e-6/signed4e-6/constant qualification failed owner{owner}; evidence preserved")


def windows(args, decoder, frozen_ref, started):
    for material in args.window_materials:
        path = args.output / f"windows_material_{material:03d}.json"
        if path.exists():
            if json.loads(path.read_bytes())["frozen_inputs"] != frozen_ref:
                raise ValueError("Window resume identity differs")
            continue
        if time.monotonic() - started > args.seconds - 25:
            return
        tick = time.monotonic()
        height, width, unused = decoder.materials[material]["native_shape"]
        first = decoder.bbox(material, -17, -9, 288, 288)
        first_receipt = dict(decoder.last_read)
        guard(args.output, started, args.seconds)
        second = decoder.bbox(material, 239, -9, 288, 288)
        second_receipt = dict(decoder.last_read)
        halo = compare(first[:, 256:], second[:, :32])
        guard(args.output, started, args.seconds)
        periodic = decoder.bbox(material, width - 17, height - 9, 48, 32)
        period = compare(periodic, first[:32, :48])
        periodic_receipt = dict(decoder.last_read)
        row = {"frozen_inputs": frozen_ref, "material": material, "halo": halo, "period": period,
               "first_sha256": digest(first), "second_sha256": digest(second),
               "first_read": first_receipt, "second_read": second_receipt, "periodic_read": periodic_receipt,
               "seconds": time.monotonic() - tick, "resources": guard(args.output, started, args.seconds)}
        json_write(path, row)
        if halo["bit_mismatches"] or period["bit_mismatches"]:
            raise ValueError("Independent canonical288 overlap/period is not bit exact")


ISOLATED = r'''
import argparse,collections,contextlib,ctypes,hashlib,importlib.util,io,json,math,os,pathlib
import shutil,struct,subprocess,sys,time,zipfile,zlib,bz2,lzma,tokenize
import numpy as np
import scipy,scipy.linalg,scipy.linalg.blas
import zstandard
root=pathlib.Path(sys.argv[1]).resolve();items=json.loads(sys.argv[2]);expected=sys.argv[3]
scipy.linalg.blas.dgemm(1.,np.ones((2,2)),np.ones((2,2)))
np.unique(np.array([[0,0],[1,1]],np.int64),axis=0,return_inverse=True)
memory=io.BytesIO();np.savez(memory,value=np.zeros(1,np.float32));memory.seek(0)
with np.load(memory,allow_pickle=False) as warm: warm['value']
b'preload'.decode('cp437')
import builtins
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0]=='torch':raise RuntimeError('Torch forbidden in paid runtime')
    return original(name,*args,**kwargs)
builtins.__import__=checked
attempts=[]
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=pathlib.Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
    writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    if writing or not path.is_relative_to(root):
        attempts.append(str(path));raise RuntimeError('Unpaid filesystem open denied '+str(path))
sys.addaudithook(audit)
manifest_path=root/'manifest.json'
if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=expected:raise RuntimeError('Manifest identity differs')
manifest=json.loads(manifest_path.read_bytes());path=(root/manifest['decoder']).resolve()
if not path.is_relative_to(root):raise RuntimeError('Paid decoder escape')
spec=importlib.util.spec_from_file_location('paid_spatial_decoder',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
d=module.Decoder(manifest_path,verify_files=False);rows=[]
try:
    for item in items:
        material=item['material'];value=d.canonical(material,*item['tile'])
        rows.append({'material':material,'sha256':hashlib.sha256(value.tobytes()).hexdigest(),'shape':list(value.shape),'read_receipt':d.last_read})
    print(json.dumps({'rows':rows,'Torch_loaded':'torch' in sys.modules,'unpaid_attempts':attempts,'actual_paid_bytes':d.actual_paid_bytes,'audit':'All post-preload filesystem opens only inside paid bundle, writes denied'}))
finally:d.close()
'''


def isolate(args, decoder, selected, frozen_ref, started):
    for picked in selected:
        owner = picked["owner"]
        path = args.output / f"isolated_owner_{owner:03d}.json"
        numeric_path = args.output / f"numeric_owner_{owner:03d}.json"
        if not numeric_path.exists():
            continue
        if path.exists():
            if json.loads(path.read_bytes())["frozen_inputs"] != frozen_ref:
                raise ValueError("Isolation resume identity differs")
            continue
        remaining = args.seconds - (time.monotonic() - started)
        if remaining < 25:
            return
        items = [{"material": material, "tile": picked["tile_xy"]} for material, row in sorted(decoder.materials.items()) if row["owner"] == owner]
        tick = time.monotonic()
        process = subprocess.run([sys.executable, "-B", "-I", "-c", ISOLATED, str(args.manifest.parent),
                                  json.dumps(items), reference(args.manifest)["sha256"]],
                                 cwd=args.manifest.parent, capture_output=True, text=True, timeout=min(150, remaining - 5))
        receipt = {"frozen_inputs": frozen_ref, "owner": owner, "returncode": process.returncode,
                   "stdout": process.stdout, "stderr": process.stderr,
                   "script_sha256": hashlib.sha256(ISOLATED.encode()).hexdigest(),
                   "seconds": time.monotonic() - tick}
        if process.returncode:
            json_write(args.output / f"isolated_failure_{owner:03d}_{time.time_ns()}.json", receipt)
            raise RuntimeError("Strict paid-only subprocess failed; original stdout/stderr retained")
        actual = json.loads(process.stdout)
        expected = json.loads(numeric_path.read_bytes())
        if actual["Torch_loaded"] or actual["unpaid_attempts"] or actual["actual_paid_bytes"] != decoder.actual_paid_bytes:
            raise ValueError("Paid-only Torch/source/fee violation")
        if len(actual["rows"]) != len(items) or any(row["sha256"] != expected["paid_native_sha256"] or row["shape"] != [128, 128, 9] for row in actual["rows"]):
            raise ValueError("Strict independent paid-native output differs")
        receipt["actual"] = actual
        json_write(path, receipt)
        guard(args.output, started, args.seconds)


NEGATIVE_CODE = r'''
import importlib.util, json, pathlib, sys
manifest_path = pathlib.Path(sys.argv[1]).resolve()
packet_py = pathlib.Path(sys.argv[2]).resolve()
checkpoint_path = pathlib.Path(sys.argv[3]).resolve()
conditions_path = pathlib.Path(sys.argv[4]).resolve()
scratch_out = pathlib.Path(sys.argv[5]).resolve()

manifest = json.loads(manifest_path.read_bytes())
decoder_path = (manifest_path.parent / manifest["decoder"]).resolve()
spec = importlib.util.spec_from_file_location("neg_paid_decoder", decoder_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

checks = []

def expect_error(label, fn):
    try:
        fn()
    except ValueError as exc:
        checks.append({"check": label, "rejected": True, "error": str(exc)})
        return
    raise RuntimeError(f"Negative control {label} was not rejected under Python -O")

expect_error("wrong_manifest_sha", lambda: mod.Decoder(manifest_path, expected_manifest_sha256="0" * 64))
d = mod.Decoder(manifest_path, verify_files=False)
try:
    expect_error("bbox_exceeds_288", lambda: d.bbox(5, 0, 0, 289, 288))
    expect_error("unknown_material", lambda: d.canonical(999999, 0, 0))
    expect_error("export_exceeds_180s", lambda: mod.export_native(manifest_path.parent, scratch_out, max_seconds=181))
finally:
    d.close()

sys.path.insert(0, str(packet_py.parent))
pspec = importlib.util.spec_from_file_location("neg_spatial_packet", packet_py)
pmod = importlib.util.module_from_spec(pspec)
pspec.loader.exec_module(pmod)
expect_error("wrong_checkpoint_sha", lambda: pmod.build(checkpoint_path, conditions_path, scratch_out, expected_checkpoint_sha256="f" * 64))
print(json.dumps({"optimized_flag": sys.flags.optimize, "checks": checks}))
'''


def negative_controls(args, frozen_ref, started):
    path = args.output / "negative_controls.json"
    if path.exists():
        if json.loads(path.read_bytes())["frozen_inputs"] != frozen_ref:
            raise ValueError("Negative-control resume identity differs")
        return
    remaining = args.seconds - (time.monotonic() - started)
    if remaining < 20:
        return
    tick = time.monotonic()
    packet_py = Path(__file__).with_name("spatial_packet.py").resolve()
    conditions_manifest = WORK / "spatial_conditions_v1/bundle/manifest.json"
    scratch_out = args.output / "_uncreated_negative_control_target"
    process = subprocess.run([sys.executable, "-O", "-B", "-c", NEGATIVE_CODE,
                              str(args.manifest), str(packet_py), str(args.checkpoint),
                              str(conditions_manifest), str(scratch_out)],
                             cwd=REPO_ROOT, capture_output=True, text=True, timeout=min(60, remaining - 2))
    if process.returncode != 0:
        json_write(args.output / f"negative_failure_{time.time_ns()}.json",
                   {"returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr})
        raise RuntimeError("Python -O negative controls failed")
    parsed = json.loads(process.stdout)
    if parsed["optimized_flag"] != 1 or len(parsed["checks"]) != 5 or not all(c["rejected"] for c in parsed["checks"]) or scratch_out.exists():
        raise ValueError("Python -O negative control verification incomplete")
    json_write(path, {"frozen_inputs": frozen_ref, "seconds": time.monotonic() - tick, **parsed,
                      "resources": guard(args.output, started, args.seconds)})


def summarize(args, decoder, expected_step, selected, frozen_ref, started):
    numeric_rows, isolation_rows, window_rows = [], [], []
    for picked in selected:
        owner = picked["owner"]
        for prefix, rows in (("numeric_owner", numeric_rows), ("isolated_owner", isolation_rows)):
            path = args.output / f"{prefix}_{owner:03d}.json"
            if path.exists():
                rows.append(json.loads(path.read_bytes()))
    for material in args.window_materials:
        path = args.output / f"windows_material_{material:03d}.json"
        if path.exists():
            window_rows.append(json.loads(path.read_bytes()))
    neg_path = args.output / "negative_controls.json"
    neg_done = neg_path.exists()
    complete = (len(numeric_rows) == 58 and len(isolation_rows) == 58
                and len(window_rows) == len(args.window_materials) and neg_done)
    status_name = ("INITIAL_FULL_SPATIAL_PAID_PIPELINE_QUALIFIED" if expected_step == 0
                   else "FINAL_STEP8192_FULL_SPATIAL_PAID_BUNDLE_QUALIFIED")
    signed_over_2e6 = [{"owner": row["owner"], "signed_max_abs": row["native_F64_parity"]["max_abs"],
                        "unorm_max_abs": row["unorm9_F64_parity"]["max_abs"],
                        "tanh_bit_mismatches": row["Tanh_F32_parity"]["bit_mismatches"]}
                       for row in numeric_rows if row["native_F64_parity"]["max_abs"] > UNORM_TOLERANCE]
    result = {"status": status_name if complete else "RESUMABLE_SEGMENT",
              "step": expected_step,
              "frozen_inputs": frozen_ref, "numeric_owners": len(numeric_rows),
              "numeric_bindings": sum(len(row["bindings"]) for row in numeric_rows),
              "isolation_owners": len(isolation_rows), "isolation_bindings": sum(len(row["actual"]["rows"]) for row in isolation_rows),
              "independent288_pairs": len(window_rows),
              "window_materials_completed": [row["material"] for row in window_rows],
              "python_O_negative_controls_passed": neg_done,
              "remaining_numeric": sorted(set(row["owner"] for row in selected) - set(row["owner"] for row in numeric_rows)),
              "remaining_isolation": sorted(set(row["owner"] for row in selected) - set(row["owner"] for row in isolation_rows)),
              "maximum_Tanh_F32_error": max((row["Tanh_F32_parity"]["max_abs"] for row in numeric_rows), default=None),
              "total_Tanh_F32_bit_mismatches": sum(row["Tanh_F32_parity"]["bit_mismatches"] for row in numeric_rows),
              "maximum_UNORM9_error": max((row["unorm9_F64_parity"]["max_abs"] for row in numeric_rows), default=None),
              "maximum_signed_native_error": max((row["native_F64_parity"]["max_abs"] for row in numeric_rows), default=None),
              "maximum_signed_scalar7_error": max((row["signed_scalar7_max_abs"] for row in numeric_rows), default=None),
              "maximum_signed_normal2_error": max((row["signed_normal2_max_abs"] for row in numeric_rows), default=None),
              "signed_normal_over_2e6_owners": signed_over_2e6,
              "maximum_CPU_F32_eval_UNORM9_difference": max((row["CPU_F32_eval_to_F64_UNORM9_reference"]["max_abs"] for row in numeric_rows), default=None),
              "maximum_CPU_F32_eval_signed_difference": max((row["CPU_F32_eval_to_F64_capacity_reference"]["max_abs"] for row in numeric_rows), default=None),
              "all_constants_bit_exact": all(row["native_constants_bit_exact"] for row in numeric_rows),
              "actual_paid_bytes": decoder.actual_paid_bytes,
              "cohort_bpp": decoder.manifest["cohort_bpp"],
              "tolerances": {"Tanh_F32": TANH_TOLERANCE, "UNORM9": UNORM_TOLERANCE,
                             "signed_scalar7": SIGNED_SCALAR_TOLERANCE, "signed_normal2": SIGNED_NORMAL_TOLERANCE},
              "resources": guard(args.output, started, args.seconds),
              "scope": f"Step{expected_step} paid bundle, CPU-only F64 reference, strict paid-only isolation and Python -O negative controls. No fitting, GPU, private view/score or visual quality claim."}
    json_write(args.output / "qualification.json", result)
    json_write(args.output / f"segment_{time.time_ns()}.json", result)
    return result


def run(args):
    started = time.monotonic()
    torch.set_num_threads(2)
    if torch.cuda.is_initialized():
        raise RuntimeError("Packet qualification requires CPU only")
    manifest, decoder = load_paid(args.manifest)
    try:
        state, expected_step, model32, model64, selected, qualified_sources = validate(args, manifest, decoder)
        frozen_ref = freeze(args, state, expected_step, selected)
        if args.stage in ("all", "numeric"):
            numeric(args, decoder, state, model32, model64, selected, qualified_sources, frozen_ref, started)
        if args.stage in ("all", "windows") and time.monotonic() - started < args.seconds - 25:
            windows(args, decoder, frozen_ref, started)
        if args.stage in ("all", "isolate") and time.monotonic() - started < args.seconds - 25:
            isolate(args, decoder, selected, frozen_ref, started)
        if args.stage in ("all", "negative") and time.monotonic() - started < args.seconds - 20:
            negative_controls(args, frozen_ref, started)
        return summarize(args, decoder, expected_step, selected, frozen_ref, started)
    finally:
        decoder.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=WORK / "spatial_training_v1/initial.pt")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--window-materials", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("all", "numeric", "windows", "isolate", "negative"), default="all")
    parser.add_argument("--seconds", type=float, default=180.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 180:
        parser.error("Qualification transaction exceeds180 seconds")
    args.checkpoint = args.checkpoint.resolve()
    is_initial = args.checkpoint.name == "initial.pt"
    if args.window_materials is None:
        args.window_materials = [5, 215] if is_initial else [5, 215, 207, 15]
    default_out = WORK / ("spatial_initial_packet_qualification_v2" if is_initial else "spatial_step8192_packet_qualification_v1")
    args.output = (args.output or default_out).resolve()
    args.output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    args.manifest = args.manifest.resolve()
    try:
        with writer_lock(args.output):
            report = run(args)
    except BaseException as exc:
        json_write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(exc), "code": reference(__file__),
                                                                    "committed_owner_receipts_retained": True})
        raise
    print(json.dumps({key: report[key] for key in ("status", "step", "numeric_owners", "isolation_owners",
                                                   "independent288_pairs", "python_O_negative_controls_passed",
                                                   "maximum_Tanh_F32_error", "maximum_UNORM9_error",
                                                   "maximum_signed_native_error", "resources")}))


if __name__ == "__main__":
    main()
