"""Paid range units, Tanh source oracle and native roundtrip qualification.

Protocol8c36b9b. This writes a small range bundle and selected-block operator
evidence only. No complete normalized-root bundle, generator fitting, private
view/score or frozen historical output is consumed.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
from g_dataset import NativeCacheReader, reference
from field_source_scale import physical10_cpu
from joint_numpy import network_to_native
import joint_source
import stereographic_joint
import field_scalar_qualification as helpers
import spatial_ranges as ranges
import spatial_ranges_torch as torch_ranges

WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
SELECTION = WORK / "field_scalar_qualification_v4/frozen_inputs.json"
SELECTION_SHA = "d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9"


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def guard(output, started, gpu=False):
    record = {"elapsed_s": time.monotonic() - started, "RSS_B": helpers.rss_bytes(),
              "output_B": sum(f.stat().st_size for f in output.rglob("*") if f.is_file()),
              "free_disk_B": shutil.disk_usage(output).free}
    if record["elapsed_s"] > 180 or record["RSS_B"] > 2 * 2**30 or record["output_B"] > 32 * 2**20 or record["free_disk_B"] < 40 * 2**30:
        raise RuntimeError("Range qualification resource boundary " + str(record))
    if gpu:
        record.update(GPU_peak_allocated_B=torch.cuda.max_memory_allocated(),
                      GPU_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(record["GPU_peak_allocated_B"], record["GPU_peak_reserved_B"]) > 2 * 2**30:
            raise RuntimeError("Range GPU budget exceeded")
    return record


def freeze(output):
    if reference(SELECTION)["sha256"] != SELECTION_SHA:
        raise ValueError("Fixed source58 selection changed")
    source = json.loads(SELECTION.read_bytes())
    for name, expected in (("scale", ranges.SCALE_SHA), ("native", ranges.NATIVE_SHA), ("constants", ranges.CONSTANT_SHA)):
        path = {"scale": helpers.WORK / "field_source_scale_v2/manifest.json",
                "native": helpers.DATASET, "constants": helpers.CONSTANTS}[name]
        if reference(path)["sha256"] != expected:
            raise ValueError("Frozen physical range input changed " + name)
    blob = subprocess.check_output(["git", "show", ranges.PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                   cwd=REPO_ROOT, timeout=15)
    names = ("spatial_ranges.py", "spatial_ranges_torch.py", "spatial_ranges_qualification.py",
             "field_numpy.py", "field_model.py", "field_scalar.py", "field_scalar_torch.py",
             "field_source_scale.py", "g_physics.py", "stereographic_joint.py")
    fixed = {"protocol": {"commit": ranges.PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
             "selection": reference(SELECTION), "owners": source["selection"],
             "source_scale": reference(WORK / "field_source_scale_v2/manifest.json"),
             "native_manifest": reference(helpers.DATASET), "constants": reference(helpers.CONSTANTS),
             "code": {name: reference(Path(__file__).with_name(name)) for name in names},
             "fixtures": {"seed": 20270102, "epsclip": ranges.EPSCLIP,
                          "normal_source_oracle_bound": .5, "scalar_raw_factor": 2 * ranges.CAP,
                          "source_mean": "source u F64 mean of16 then F32",
                          "synthetic": ["constant", "onehot", "half_endpoints", "interior",
                                         "nextafter_range_physical_mean_collision"],
                          "GPU_owners": [5, 215]}}
    path = output / "frozen_inputs.json"
    if path.exists() and json.loads(path.read_bytes()) != fixed:
        raise ValueError("Qualification code/input identity changed")
    if not path.exists():
        helpers.save(path, fixed)
        for name in ("spatial_ranges.py", "spatial_ranges_torch.py", "spatial_ranges_qualification.py"):
            shutil.copyfile(Path(__file__).with_name(name), output / (name.removesuffix(".py") + "_snapshot.py"))
    return fixed, reference(path)


def group_fields(values):
    height, width, channels = values.shape
    return values.reshape(height // 4, 4, width // 4, 4, channels).transpose(0, 2, 1, 3, 4).reshape(-1, 16, channels)


def source_oracle(tile, bounds):
    # Exact installed g_physics F32 conversion, identical to full-range stats.
    physical = group_fields(physical10_cpu(tile))
    scalars = physical[..., ranges.PHYSICAL_INDICES]
    mu, unit = ranges.normalized_means(scalars, bounds)
    roots = np.empty((len(mu), 10), np.float32)
    roots[:, 3:] = mu
    y = np.empty((len(mu), 16, 9), np.float32)
    y[..., 2:] = ranges.inverse_scalar_y(unit).astype(np.float32)
    # Stereographic geometry consumes unit F64 normals. Normalize the F32
    # physical reference before constructing the already-qualified inverse.
    normals = physical[..., 3:6].astype(np.float64)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    for index, leaves in enumerate(normals):
        inverse = stereographic_joint.encode(leaves)
        roots[index, :2] = inverse["mean"]
        roots[index, 2] = inverse["sigma"]
        q = inverse["raw_q"]
        scale = np.max(np.abs(q))
        y[index, :, :2] = q / (2 * scale) if scale > 0 else q
    return roots, y, scalars, unit, normals, physical


def known_cases(output, frozen_ref):
    rng = np.random.default_rng(20270102)
    lower = np.array([.02, .1, .2, 1., .4, 0., .05], np.float32)
    upper = np.array([.8, .9, .7, 1., .4001, 1., .95], np.float32)
    bounds = np.stack((lower, upper))
    u = np.stack((np.zeros((16, 7)), np.ones((16, 7)),
                  np.tile(np.eye(16)[0, :, None], (1, 7)),
                  np.repeat(np.array([0.] * 8 + [1.] * 8)[:, None], 7, axis=1),
                  rng.uniform(.01, .99, (16, 7))))
    physical = lower.astype(np.float64) + (upper.astype(np.float64) - lower) * u
    mu, actual_u = ranges.normalized_means(physical, bounds)
    roots = np.zeros((len(mu), 10), np.float32)
    roots[:, 3:] = mu
    y = np.zeros((len(mu), 16, 9), np.float32)
    y[..., 2:] = ranges.inverse_scalar_y(actual_u)
    values, diag = ranges.decode(y, roots, bounds)
    ty = torch.tensor(y, requires_grad=True)
    tv, td = torch_ranges.decode(ty, torch.tensor(roots), torch.tensor(bounds))
    (tv.square().mean() + td["linear_scalars"].square().mean()).backward()
    expected_logit = np.log((1 - ranges.EPSCLIP) / ranges.EPSCLIP)
    attainable_logit = ranges.CAP * np.tanh(2.)
    a = np.float32(.4)
    b = np.nextafter(a, np.float32(1.))
    narrow = np.tile(np.array([[a], [b]], np.float32), (1, 7))
    narrow_source = np.full((1, 16, 7), a, np.float32)
    narrow_source[0, 0] = b
    correct_mu, narrow_u = ranges.normalized_means(narrow_source, narrow)
    old_physical_mu = narrow_source.mean(axis=1, dtype=np.float64).astype(np.float32)
    old_unit_mu = (old_physical_mu.astype(np.float64) - narrow[0]) / (narrow[1].astype(np.float64) - narrow[0])
    invalid = []
    for name, candidate in (("reversed", bounds[::-1]), ("nan", np.full((2, 7), np.nan)),
                            ("outside_physical", np.full((2, 7), 2.))):
        try:
            ranges.checked_bounds(candidate)
        except ValueError as exc:
            invalid.append({"case": name, "message": str(exc)})
    receipt = {"frozen_inputs": frozen_ref, "bounds": bounds, "source_physical": physical,
               "source_u": actual_u, "source_mu": mu, "oracle_y": y,
               "probability_clamp_logit_bound": expected_logit, "Tanh_at_y1_softcap_logit_bound": attainable_logit,
               "inverse_y_maxabs": float(np.max(np.abs(y[..., 2:]))),
               "coverage_inequality": bool(expected_logit < attainable_logit),
               "Torch_NumPy_values_error": float(np.max(np.abs(tv.detach().numpy() - values))),
               "physical_error_max": float(np.max(np.abs(diag["linear_scalars"] - physical))),
               "constant_range_physical_exact": bool(np.all(diag["linear_scalars"][..., 3] == 1)),
               "gradients_finite": bool(torch.isfinite(ty.grad).all()),
               "nextafter_counterexample": {"bounds": narrow, "source": narrow_source,
                   "new_mu": correct_mu, "rounded_physical_mu": old_physical_mu, "old_mu_after_division": old_unit_mu},
               "invalid_rejected": invalid}
    helpers.save(output / "known_cases.json", receipt)
    return receipt


def paid_only(output, bundle, frozen_ref):
    script = r'''
import sys,json,hashlib,pathlib,builtins
base=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base/'runtime'))
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name=='torch' or name.startswith('torch.'):
        raise RuntimeError('Torch forbidden in paid-only range decoder')
    return original(name,*args,**kwargs)
builtins.__import__=checked
import numpy as np
import spatial_ranges
attempts=[]
def audit(event,args):
    if event=='open' and isinstance(args[0],str):
        p=pathlib.Path(args[0]).resolve()
        if str(p).lower().startswith('d:'+chr(92)+'oegproc') and not p.is_relative_to(base) and '.venv' not in p.parts:
            attempts.append(str(p))
            raise RuntimeError('Unpaid source access')
sys.addaudithook(audit)
r=spatial_ranges.Reader(base/'manifest.json')
digest=hashlib.sha256()
for material in sorted(r.materials):
    digest.update(r.ranges(material).tobytes())
mask,native=r.constants(10)
value,diag=spatial_ranges.decode(np.zeros((1,16,9),np.float32),np.zeros((1,10),np.float32),r.ranges(10),mask,native)
expected=native.copy();expected[3:5]=(expected[3:5]+1)*.5
print(json.dumps({'materials':len(r.materials),'owners':len(r.owners),'range_sequence_sha256':digest.hexdigest(),'actual_paid_bytes':r.actual_paid_bytes,'constant10_exact':bool(np.array_equal(value,np.broadcast_to(expected,value.shape))),'Torch_loaded':any(k=='torch' or k.startswith('torch.') for k in sys.modules),'unpaid_attempts':attempts}))
'''
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(bundle)],
                            cwd=bundle, capture_output=True, text=True, timeout=30)
    helpers.save(output / "paid_only_process.json", {"frozen_inputs": frozen_ref,
        "script_sha256": hashlib.sha256(script.encode()).hexdigest(), "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr})
    if result.returncode:
        raise RuntimeError("Independent paid-only range process failed")
    return json.loads(result.stdout)


def source_stage(output, fixed, frozen_ref, gpu=False, owners=None):
    started = time.monotonic()
    bundle = output / "bundle"
    if not bundle.exists():
        if gpu:
            raise ValueError("Run CPU packet qualification first")
        ranges.build(WORK / "field_source_scale_v2/manifest.json", helpers.DATASET, helpers.CONSTANTS, bundle)
    reader = ranges.Reader(bundle)
    device = "cuda" if gpu else "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    source_manifest = json.loads(helpers.DATASET.read_bytes())
    rows = []
    for selected in fixed["owners"]:
        owner = selected["owner"]
        if gpu and owner not in (5, 215):
            continue
        if owners is not None and owner not in owners:
            continue
        stage = "gpu" if gpu else "cpu"
        path = output / f"{stage}_owner_{owner:03d}.json"
        if path.exists():
            prior = json.loads(path.read_bytes())
            if prior["frozen_inputs"] != frozen_ref:
                raise ValueError("Source qualification resume identity changed")
            rows.append(prior["result"])
            continue
        guard(output, started, gpu)
        with closing(NativeCacheReader(selected["cache"]["path"])) as source:
            item = source.tile(*selected["tile_xy"])
        members = [row for row in source_manifest["materials"] if row["owner"] == owner]
        material = members[0]["material"]
        bounds = reader.ranges(material)
        if any(not np.array_equal(reader.ranges(row["material"]), bounds) for row in members):
            raise ValueError("Paid alias ranges differ")
        mask, native = reader.constants(material)
        roots, y, scalar, unit, normal, physical10 = source_oracle(item["values"], bounds)
        values, diag = ranges.decode(y, roots, bounds, mask, native)
        tensor_y = torch.tensor(y, device=device, requires_grad=True)
        tv, td = torch_ranges.decode(tensor_y, torch.tensor(roots, device=device), torch.tensor(bounds, device=device),
                                    torch.tensor(mask, device=device), torch.tensor(native, device=device))
        objective = tv.square().mean() + .01 * td["linear_scalars"].square().mean()
        objective.backward()
        candidate = network_to_native(values)
        direct = joint_source.native9(normal, scalar)
        source_native = joint_source.atomic_groups(item["values"]).copy()
        source_native[..., 3:5] = source_native[..., 3:5] * 2 - 1
        expected_bits = np.broadcast_to(native[mask], candidate[..., mask].shape).copy().view(np.uint32)
        candidate_bits = np.ascontiguousarray(candidate[..., mask]).view(np.uint32)
        source_bits = np.ascontiguousarray(source_native[..., mask]).view(np.uint32)
        new_unit_mean = diag["unit_scalars"].mean(axis=1, dtype=np.float64)
        delta64 = bounds[1].astype(np.float64) - bounds[0]
        old_physical_mean = scalar.mean(axis=1, dtype=np.float64).astype(np.float32)
        old_mu = np.divide(old_physical_mean.astype(np.float64) - bounds[0], delta64, out=np.zeros_like(old_physical_mean, dtype=np.float64), where=delta64 != 0)
        restored_physical = np.concatenate((joint_source.srgb_to_linear(candidate[..., :3]), candidate[..., 5:]), axis=-1)
        source_xyz = physical10[..., 3:6].astype(np.float64)
        candidate_xyz = joint_source.physical_normal(candidate[..., 3:5])
        direct_xyz = joint_source.physical_normal(direct[..., 3:5])
        worst = int(np.argmax(np.max(np.abs(diag["linear_scalars"] - scalar), axis=(1, 2))))
        row = {"owner": owner, "bindings": [r["material"] for r in members],
               "source_sha": selected["source_sha"], "source_block_sha256": item["sha256"],
               "tile_xy": selected["tile_xy"], "valid_extent": item["valid_extent"],
               "bounds": bounds, "constant_range7": bounds[0] == bounds[1],
               "normalized_root_sha256": array_sha(roots), "source_oracle_y_sha256": array_sha(y),
               "unit_error7": np.max(np.abs(diag["unit_scalars"] - unit), axis=(0, 1)),
               "physical_error7": np.max(np.abs(diag["linear_scalars"] - scalar), axis=(0, 1)),
               "native9_error": np.max(np.abs(candidate - direct), axis=(0, 1)),
               "normalized_DC_error7": np.max(np.abs(new_unit_mean - roots[:, 3:]), axis=0),
               "physical_DC_error7": np.max(np.abs(diag["linear_scalars"].mean(axis=1, dtype=np.float64) - scalar.mean(axis=1, dtype=np.float64)), axis=0),
               "post_native_physical_DC_error7": np.max(np.abs(restored_physical.mean(axis=1) - scalar.mean(axis=1, dtype=np.float64)), axis=0),
               "old_physical_mu_inverse_unit_error7": np.max(np.abs(old_mu - roots[:, 3:]), axis=0),
               "native_constant_bit_mismatches": int(np.count_nonzero(candidate_bits != expected_bits)),
               "source_constant_bit_mismatches": int(np.count_nonzero(source_bits != expected_bits)),
               "Torch_NumPy_values_error": float(np.max(np.abs(tv.detach().cpu().numpy() - values))),
               "Torch_NumPy_scalar_error": float(np.max(np.abs(td["linear_scalars"].detach().cpu().numpy() - diag["linear_scalars"]))),
               "gradients_finite": bool(torch.isfinite(tensor_y.grad).all()),
               "source_oracle_y_normal_maxabs": float(np.max(np.abs(y[..., :2]))),
               "source_oracle_y_scalar_maxabs": float(np.max(np.abs(y[..., 2:]))),
               "minimum_lambda": float(diag["lambda"].min()),
               "native_XY_error_vs_source_F32_XYZ": float(np.max(np.abs(candidate[..., 3:5] - source_xyz[..., :2]))),
               "native_recovered_XYZ_error_vs_source_F32_XYZ": float(np.max(np.abs(candidate_xyz - source_xyz))),
               "direct_native_recovered_XYZ_error_vs_source_F32_XYZ": float(np.max(np.abs(direct_xyz - source_xyz))),
               "source_F32_to_unit_F64_normal_error": float(np.max(np.abs(normal - source_xyz))),
               "worst_group": {"index": worst, "source_scalar": scalar[worst],
                   "normalized_root": roots[worst], "oracle_y": y[worst],
                   "output_physical_scalar": diag["linear_scalars"][worst]},
               "scope": "mode source oracle, no model or full normalized-root bundle"}
        helpers.save(path, {"frozen_inputs": frozen_ref, "result": row})
        rows.append(row)
        if row["native_constant_bit_mismatches"] or row["source_constant_bit_mismatches"] or not row["gradients_finite"]:
            raise ValueError("Source range constant/gradient branch failed; evidence preserved")
        guard(output, started, gpu)
    result = {"frozen_inputs": frozen_ref, "stage": "gpu" if gpu else "cpu",
              "owners": len(rows), "bindings": sorted(v for row in rows for v in row["bindings"]),
              "paid_manifest": reference(bundle / "manifest.json"), "actual_paid_bytes": reader.actual_paid_bytes,
              "range_payload_B": reader.manifest["range_payload_B"],
              "maximum_native9_channel_error": np.max([row["native9_error"] for row in rows], axis=0),
              "maximum_physical7_error": np.max([row["physical_error7"] for row in rows], axis=0),
              "maximum_unit7_error": np.max([row["unit_error7"] for row in rows], axis=0),
              "maximum_unit_DC_error7": np.max([row["normalized_DC_error7"] for row in rows], axis=0),
              "maximum_physical_DC_error7": np.max([row["physical_DC_error7"] for row in rows], axis=0),
              "maximum_Torch_NumPy_error": max(row["Torch_NumPy_values_error"] for row in rows),
              "maximum_native_recovered_XYZ_error": max(row["native_recovered_XYZ_error_vs_source_F32_XYZ"] for row in rows),
              "maximum_direct_native_recovered_XYZ_error": max(row["direct_native_recovered_XYZ_error_vs_source_F32_XYZ"] for row in rows),
              "all_native_constants_bit_exact": all(row["native_constant_bit_mismatches"] == 0 and row["source_constant_bit_mismatches"] == 0 for row in rows),
              "all_gradients_finite": all(row["gradients_finite"] for row in rows),
              "minimum_lambda": min(row["minimum_lambda"] for row in rows),
              "resources": guard(output, started, gpu),
              "scope": "paid ranges plus fixed58 selected-block operator qualification only, no fitting, visual quality or compression result"}
    if not gpu:
        result["known_cases"] = known_cases(output, frozen_ref)
        result["paid_only"] = paid_only(output, bundle, frozen_ref)
        result["resources"] = guard(output, started)
    summary_name = "gpu_summary.json" if gpu else ("cpu_pilot_summary.json" if owners is not None else "cpu_summary.json")
    helpers.save(output / summary_name, result)
    print(json.dumps(helpers.old_reference.clean({key: value for key, value in result.items() if key not in ("known_cases", "paid_only")})))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--output", type=Path, default=WORK / "spatial_ranges_qualification_v1")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    fixed, frozen_ref = freeze(output)
    try:
        if args.gpu:
            with gpu_lock("k2-spatial-ranges-qualification", timeout_sec=5):
                source_stage(output, fixed, frozen_ref, gpu=True, owners=args.owners)
        else:
            source_stage(output, fixed, frozen_ref, owners=args.owners)
    except BaseException as exc:
        helpers.save(output / f"failure_{time.time_ns()}.json", {"error": repr(exc), "code": reference(__file__),
                                                               "committed_source_records_preserved": True})
        raise


if __name__ == "__main__":
    main()
