"""Frozen CPU/GPU/source operator qualification, protocol 8c12183c.

All source logits are explicit oracle inverses for operator qualification.
No fitting, model capacity claim, private evaluator or material scan is used.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from contextlib import closing
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy.optimize import bisect
from scipy.special import expit
import torch
import torch.nn.functional as functional

from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes, write
import field_scalar as numpy_field
import field_scalar_reference as old_reference
import field_scalar_torch as torch_field
import joint_source
from joint_conditions import Reader
from joint_constants import parse_packet
import stereographic_joint

PROTOCOL = "8c12183cbcf562c7593e6f698a79969ff241dc3d"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
DATASET = WORK / "g_data_full_v1/manifest.json"
CONDITIONS = WORK / "joint_conditions_v1/bundle/manifest.json"
CONSTANTS = WORK / "joint_constants_v1/bundle/constants.bin"
DATASET_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
CONDITIONS_SHA = "433cb86faf46812419f3ab027fbb0de49c397ecbe12c8b3971b4882d37933fb4"
CONSTANTS_SHA = "45f36296db61488c82cd0f9512282d0fb833955be2cd546e9b9f112d7ee334e0"
SCIPY_C_SHA = "0d2539874a05ac8c4ff7cdaf258969b1c418e854309aefd95fe53e40e6187c6d"


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save(path, value):
    def serial(item):
        if isinstance(item, np.generic):
            return serial(item.item())
        if isinstance(item, np.ndarray):
            return serial(item.tolist())
        if isinstance(item, dict):
            return {key: serial(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [serial(child) for child in item]
        return old_reference.clean(item)
    write(path, serial(value))


def guard(output, started, gpu=False):
    result = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
              "artifact_B": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
              "free_disk_B": shutil.disk_usage(output).free}
    if (result["elapsed_s"] > 180 or result["RSS_B"] > 3 * 2**30 or
            result["artifact_B"] > 32 * 2**20 or result["free_disk_B"] < 40 * 2**30):
        raise RuntimeError(f"Field qualification resource bound {result}")
    if gpu:
        result.update(GPU_allocated_peak_B=torch.cuda.max_memory_allocated(),
                      GPU_reserved_peak_B=torch.cuda.max_memory_reserved())
        if max(result["GPU_allocated_peak_B"], result["GPU_reserved_peak_B"]) > 2 * 2**30:
            raise RuntimeError("GPU qualification exceeds 2 GiB")
    return result


def stable_scipy(z, mu):
    """Original SciPy solver, independent full-F64 convergence budget."""
    z = np.asarray(z, dtype=np.float64)
    if mu in (0, 1):
        return np.full(16, mu, dtype=np.float64), np.zeros(16), 0.
    logit = np.log(mu) - np.log1p(-mu)
    margin = 8 * np.finfo(float).eps * (1 + abs(logit) + numpy_field.CAP)
    lo, hi = logit - z.max() - margin, logit - z.min() + margin

    def function(b):
        # Same exact algebra, using original expit and NumPy F64 sum rather
        # than the fixed-budget pairwise production port.
        t = z + b
        tail = expit(-np.abs(t))
        pos = t >= 0
        return float((np.count_nonzero(pos) - 16 * mu) +
                     np.sum(tail[~pos]) - np.sum(tail[pos]))

    b = bisect(function, lo, hi, xtol=np.nextafter(0., 1.),
               rtol=4 * np.finfo(float).eps, maxiter=256)
    t = z + b
    tail = expit(-np.abs(t))
    return np.where(t >= 0, 1 - tail, tail), t, b


def make_inputs():
    original = old_reference.freeze_inputs()
    cases = []
    for name, z in original["patterns"].items():
        raw = np.empty(16, dtype=np.float64)
        capped = np.abs(z) >= numpy_field.CAP
        raw[capped] = np.sign(z[capped]) * 1000.
        raw[~capped] = numpy_field.CAP * np.arctanh(z[~capped] / numpy_field.CAP)
        for mu in original["means"]:
            cases.append({"name": name, "raw": raw, "mu": mu})
    one_z = original["misplaced_onehot_logits"]
    cases.append({"name": "misplaced_onehot_explicit",
                  "raw": numpy_field.CAP * np.arctanh(one_z / numpy_field.CAP), "mu": 1 / 16})
    rng = np.random.default_rng(20261231)
    gp, gt = rng.normal(size=(2, 16))
    resource_raw = rng.uniform(-3, 3, (1024, 7, 16)).astype(np.float32)
    resource_mu = rng.uniform(.01, .99, (1024, 7)).astype(np.float32)
    resource_raw[0] = 0
    resource_mu[1] = 0
    resource_mu[2] = 1
    resource_raw[3] = np.tile([-1000., 1000.], 8)
    resource_mu[3] = .5
    return {"cases": cases, "gp": gp, "gt": gt,
            "permutation": original["permutation"],
            "target_logits": original["correct_mass_target_logits"],
            "resource_seed": 20261231, "resource_shape": [1024, 7, 16],
            "resource_raw_SHA": array_sha(resource_raw), "resource_mu_SHA": array_sha(resource_mu),
            "resource_raw": resource_raw, "resource_mu": resource_mu,
            "source_inverse_epsclip": 2.**-23, "source_selector": joint_source.SELECTOR,
            "operator_steps": 32, "FD_step": 2e-5,
            "source_rows_per_segment": 58}


def selection(manifest):
    result = []
    for cache in sorted(manifest["cache_owners"], key=lambda x: x["owner"]):
        row = next(row for row in manifest["materials"] if row["owner"] == cache["owner"])
        height, width, channels = cache["native_shape"]
        columns = math.ceil(width / 128)
        count = columns * math.ceil(height / 128)
        digest = hashlib.sha256((row["source_sha"] + joint_source.SELECTOR).encode()).hexdigest()
        index = int(digest[:16], 16) % count
        result.append({"owner": cache["owner"], "source_sha": row["source_sha"],
                       "native_shape": cache["native_shape"], "cache": cache,
                       "tile_xy": [index % columns, index // columns], "selector_sha": digest})
    return result


def freeze(output, inputs):
    files = {"dataset": DATASET, "conditions": CONDITIONS, "constants": CONSTANTS}
    expected = {"dataset": DATASET_SHA, "conditions": CONDITIONS_SHA, "constants": CONSTANTS_SHA}
    refs = {key: reference(path) for key, path in files.items()}
    if any(refs[key]["sha256"] != expected[key] for key in refs):
        raise ValueError("Frozen source/condition/constant identity changed")
    c = Path(__file__).parent / "upstream/scipy_bisect/bisect.c"
    if reference(c)["sha256"] != SCIPY_C_SHA:
        raise ValueError("Original SciPy bisect changed")
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                   cwd=REPO_ROOT, timeout=15)
    source = json.loads(DATASET.read_bytes())
    fixed = {"protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
             "code": {name: reference(Path(__file__).parent / (name + ".py"))
                      for name in ("field_scalar", "field_scalar_torch", "field_scalar_qualification")},
             "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "torch", "mpmath")},
             "upstream": {name: reference(c.parent / name) for name in ("bisect.c", "LICENSE.txt", "manifest.json")},
             "source_refs": refs, "selection": selection(source),
             "inputs": {key: value for key, value in inputs.items() if key not in ("resource_raw", "resource_mu")}}
    path = output / "frozen_inputs.json"
    clean = old_reference.clean(fixed)
    if path.exists():
        if json.loads(path.read_bytes()) != clean:
            raise ValueError("Frozen qualification identity changed")
    else:
        save(path, clean)
        for name, item in fixed["code"].items():
            shutil.copyfile(item["path"], output / (name + "_snapshot.py"))
        np.savez_compressed(output / "resource_inputs.npz", raw=inputs["resource_raw"], mu=inputs["resource_mu"])
    return fixed, reference(path)


def exact_mpmath(raw, mu, gp, gt):
    import mpmath as mp
    with mp.workdps(80):
        z = numpy_field.CAP * np.tanh(raw / numpy_field.CAP)
        zm = [mp.mpf(float(v)) for v in z]
        mm = mp.mpf(float(mu))
        logit = mp.log(mm) - mp.log1p(-mm)

        def function(b):
            return mp.fsum(1 / (1 + mp.exp(-(v + b))) for v in zm) - 16 * mm

        b = mp.findroot(function, (logit - max(zm) - 1, logit - min(zm) + 1),
                        solver="bisect", tol=mp.mpf("1e-70"), maxsteps=300, verify=True)
        t = [v + b for v in zm]
        p = [1 / (1 + mp.exp(-v)) for v in t]
        s = [a * (1 - a) for a in p]
        total = mp.fsum(s)
        weighted = mp.fsum(a * mp.mpf(float(g)) for a, g in zip(s, gp))
        plain = mp.fsum(mp.mpf(float(g)) for g in gt)
        gz = [a * (mp.mpf(float(g)) - weighted / total) + mp.mpf(float(h)) - a * plain / total
              for a, g, h in zip(s, gp, gt)]
        gmu = 16 * (weighted + plain) / total
        return {"precision_decimal_digits": 80, "bias_decimal": str(b),
                "p_decimal": [str(v) for v in p], "logits_decimal": [str(v) for v in t],
                "gz_decimal": [str(v) for v in gz], "gmu_decimal": str(gmu),
                "direct_equation_residual_decimal": str(function(b)),
                "p": np.array([float(v) for v in p]), "logits": np.array([float(v) for v in t]),
                "gz": np.array([float(v) for v in gz]), "gmu": float(gmu)}


def numeric_row(case, dtype, inputs, device):
    raw = np.asarray(case["raw"], dtype=dtype)
    mu = np.asarray(case["mu"], dtype=dtype)
    p, logits, diag = numpy_field.calibrate(raw, mu)
    z = dtype(numpy_field.CAP) * np.tanh(raw / dtype(numpy_field.CAP))
    ref_p, ref_logits, ref_bias = stable_scipy(z.astype(float), float(mu))
    gp, gt = inputs["gp"].astype(dtype), inputs["gt"].astype(dtype)
    gz, gmu = numpy_field.implicit_vjp(logits, diag["interior"], gp, gt)
    cap_derivative = 1 - np.tanh(raw / dtype(numpy_field.CAP)) ** 2
    expected_raw = gz * cap_derivative
    raw_t = torch.tensor(raw, device=device, requires_grad=True)
    mu_t = torch.tensor(mu, device=device, requires_grad=True)
    tp, tl, td = torch_field.calibrate(raw_t, mu_t)
    objective = (tp * torch.tensor(gp, device=device)).sum() + (tl * torch.tensor(gt, device=device)).sum()
    raw_gradient, mu_gradient = torch.autograd.grad(objective, (raw_t, mu_t))
    to_numpy = lambda value: value.detach().cpu().numpy()
    row = {"name": case["name"], "mu": float(mu), "dtype": np.dtype(dtype).name,
           "raw": raw, "z": z, "p": p, "logits": logits, "diag": diag,
           "scipy_p": ref_p, "scipy_logits": ref_logits, "scipy_bias": ref_bias,
           "p_reference_error": float(np.max(np.abs(p - ref_p))),
           "logits_reference_error": float(np.max(np.abs(logits - ref_logits))),
           "torch_p_error": float(np.max(np.abs(to_numpy(tp) - p))),
           "torch_logits_error": float(np.max(np.abs(to_numpy(tl) - logits))),
           "numpy_gz": gz, "numpy_gmu": gmu, "torch_raw_gradient": to_numpy(raw_gradient),
           "torch_mu_gradient": to_numpy(mu_gradient),
           "raw_gradient_port_error": float(np.max(np.abs(to_numpy(raw_gradient) - expected_raw))),
           "mu_gradient_port_error": float(abs(to_numpy(mu_gradient) - gmu)),
           "mu_gradient_port_relative_error": abs(float(to_numpy(mu_gradient)) - float(gmu)) / max(abs(float(gmu)), 1e-300),
           "implicit_common_offset_VJP_sum": float(np.sum(gz.astype(float))),
           "shape_gradient_nonzero_count": int(np.count_nonzero(to_numpy(raw_gradient))),
           "gradients_finite": bool(torch.isfinite(raw_gradient).all() and torch.isfinite(mu_gradient))}
    permutation = inputs["permutation"]
    perm_p, perm_l, unused = numpy_field.calibrate(raw[permutation], mu)
    row["permutation_p_error"] = float(np.max(np.abs(perm_p[np.argsort(permutation)] - p)))
    row["permutation_logits_error"] = float(np.max(np.abs(perm_l[np.argsort(permutation)] - logits)))
    if float(mu) not in (0, 1):
        # Continuous derivatives use a full-budget original SciPy root. The
        # separate fixed-32 forward/logit deviations remain visible above.
        def continuous(q):
            a, b, unused = stable_scipy(q, float(mu))
            return float(np.dot(a, gp) + np.dot(b, gt))
        fd = old_reference.finite_difference(continuous, z.astype(float))
        s = expit(ref_logits) * expit(-ref_logits)
        analytic = s * (gp - np.sum(s * gp) / np.sum(s)) + gt - s * np.sum(gt) / np.sum(s)
        shifted_p, shifted_t, unused = stable_scipy(z.astype(float) + 37., float(mu))
        row.update(continuous_FD_z=fd, continuous_analytic_z=analytic,
                   continuous_FD_z_error=float(np.max(np.abs(fd - analytic))),
                   continuous_common_offset_p_error=float(np.max(np.abs(shifted_p - ref_p))),
                   continuous_common_offset_logits_error=float(np.max(np.abs(shifted_t - ref_logits))),
                   implicit_gz_reference_error=float(np.max(np.abs(gz - analytic))))
        if .001 <= float(mu) <= .999:
            # Bound the first-order bias displacement to 1e-3 in saturated
            # rows. A fixed mean step would cross their narrow transition.
            step_mu = min(2e-6, float(np.sum(s)) / 16 * 1e-3)
            def continuous_mu(value):
                pp, tt, unused = stable_scipy(z.astype(float), value)
                return float(np.dot(pp, gp) + np.dot(tt, gt))
            fd_mu = (continuous_mu(float(mu) + step_mu) - continuous_mu(float(mu) - step_mu)) / (2 * step_mu)
            exact_mu = 16 * (np.sum(s * gp) + np.sum(gt)) / np.sum(s)
            row.update(continuous_FD_mu=fd_mu, continuous_FD_mu_step=step_mu, continuous_analytic_mu=float(exact_mu),
                       continuous_FD_mu_error=float(abs(fd_mu - exact_mu)),
                       continuous_FD_mu_relative_error=float(abs(fd_mu - exact_mu) / max(abs(exact_mu), 1e-300)))
        target = stable_scipy(inputs["target_logits"], float(mu))[0]
        losses = {}
        for label, y in (("correct_mass", target), ("mass_mismatch", np.full(16, .25)),
                         ("misplaced_onehot", np.eye(16)[0])):
            y_t = torch.tensor(y, dtype=raw_t.dtype, device=device)
            p2, t2, unused = torch_field.calibrate(raw_t, mu_t)
            loss = functional.binary_cross_entropy_with_logits(t2, y_t, reduction="sum")
            grad_raw, grad_mu = torch.autograd.grad(loss, (raw_t, mu_t))
            error = ref_p - y
            ref_gz = error - s * np.sum(error) / np.sum(s)
            def continuous_bce(q):
                unused, a, unused2 = stable_scipy(q, float(mu))
                return float(np.sum(y * np.logaddexp(0., -a) + (1 - y) * np.logaddexp(0., a)))
            fd_bce = old_reference.finite_difference(continuous_bce, z.astype(float))
            losses[label] = {"target": y, "BCE": float(loss.detach().cpu()),
                             "torch_raw_gradient": to_numpy(grad_raw), "torch_mu_gradient": to_numpy(grad_mu),
                             "continuous_reference_gz": ref_gz, "continuous_FD_gz": fd_bce,
                             "continuous_FD_error": float(np.max(np.abs(fd_bce - ref_gz))),
                             "raw_gradient_reference_error": float(np.max(np.abs(to_numpy(grad_raw) - ref_gz * cap_derivative))),
                             "target_mass_minus_mu": float(np.mean(y) - mu),
                             "naive_p_minus_y_error": float(np.max(np.abs(ref_gz - error)))}
        row["BCE"] = losses
    return row


def invalid_cases(device):
    rejected = []
    cases = [("nan_raw", np.full(16, np.nan, np.float32), .5),
             ("inf_raw", np.full(16, np.inf, np.float32), .5),
             ("bad_mu", np.zeros(16, np.float32), 1.1),
             ("bad_shape", np.zeros(15, np.float32), .5),
             ("underflow", np.tile([-1000., 1000.], 8).astype(np.float32),
              float(np.nextafter(np.float32(0), np.float32(1))))]
    for name, raw, mu in cases:
        for implementation in ("numpy", "torch"):
            try:
                if implementation == "numpy":
                    numpy_field.calibrate(raw, np.float32(mu))
                else:
                    torch_field.calibrate(torch.tensor(raw, device=device), torch.tensor(mu, device=device, dtype=torch.float32))
            except (ValueError, FloatingPointError) as exc:
                rejected.append({"case": name, "implementation": implementation,
                                 "exception": type(exc).__name__, "message": str(exc)})
            else:
                rejected.append({"case": name, "implementation": implementation, "accepted": True})
    return rejected


def numeric_stage(output, inputs, frozen_ref, gpu=False):
    started = time.monotonic()
    device = "cuda" if gpu else "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for case in inputs["cases"]:
        for dtype in (np.float64, np.float32):
            row = numeric_row(case, dtype, inputs, device)
            rows.append(row)
        guard(output, started, gpu)
    # The same exact inputs are recomputed at different row/chunk sizes.
    raw, mu = inputs["resource_raw"], inputs["resource_mu"]
    start_point = time.monotonic()
    p, logits, diag = numpy_field.calibrate(raw, mu)
    a = torch.tensor(raw, device=device, requires_grad=True)
    b = torch.tensor(mu, device=device, requires_grad=True)
    tp, tl, td = torch_field.calibrate(a, b)
    torch.autograd.backward((tp, tl), (torch.ones_like(tp), torch.full_like(tl, .01)))
    if gpu:
        torch.cuda.synchronize()
    point_s = time.monotonic() - start_point
    chunks_p, chunks_l = [], []
    for begin in range(0, len(raw), 13):
        cp, cl, unused = torch_field.calibrate(a.detach()[begin:begin + 13], b.detach()[begin:begin + 13])
        chunks_p.append(cp.detach())
        chunks_l.append(cl.detach())
    chunk_p, chunk_l = torch.cat(chunks_p), torch.cat(chunks_l)
    resource = {"shape": list(raw.shape), "point_seconds": point_s,
                "torch_numpy_p_error": float(np.max(np.abs(tp.detach().cpu().numpy() - p))),
                "torch_numpy_logits_error": float(np.max(np.abs(tl.detach().cpu().numpy() - logits))),
                "same_input_different_batch_p_equal": bool(torch.equal(tp, chunk_p)),
                "same_input_different_batch_logits_equal": bool(torch.equal(tl, chunk_l)),
                "gradient_finite": bool(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()),
                "maximum_mass_error": float(np.max(np.abs(diag["mass_error"]))),
                "maximum_stable_residual": float(np.max(np.abs(diag["stable_residual"]))),
                "resources": guard(output, started, gpu)}
    invalid = invalid_cases(device)
    mp_cases = []
    if not gpu:
        for name, mu in (("random_moderate", 1 - 2.**-24), ("cap_alternating", .5)):
            case = next(item for item in inputs["cases"] if item["name"] == name and item["mu"] == mu)
            witness = exact_mpmath(case["raw"], mu, inputs["gp"], inputs["gt"])
            actual = next(item for item in rows if item["name"] == name and item["mu"] == mu and item["dtype"] == "float64")
            witness.update(name=name, mu=mu,
                           fixed32_p_error=float(np.max(np.abs(actual["p"] - witness["p"]))),
                           fixed32_logits_error=float(np.max(np.abs(actual["logits"] - witness["logits"]))),
                           fixed32_gz_error=float(np.max(np.abs(actual["numpy_gz"] - witness["gz"]))),
                           fixed32_gmu_relative_error=float(abs(actual["numpy_gmu"] - witness["gmu"]) / max(abs(witness["gmu"]), 1e-300)))
            mp_cases.append(witness)
    name = "gpu" if gpu else "cpu"
    save(output / (name + "_vectors.json"), {"frozen_inputs": frozen_ref, "rows": rows,
                                              "resource_point": resource, "invalid": invalid, "mpmath80": mp_cases})
    summary = {"frozen_inputs": frozen_ref, "numeric_rows": len(rows),
               "max_F64_p_error": max(r["p_reference_error"] for r in rows if r["dtype"] == "float64"),
               "max_F32_p_error": max(r["p_reference_error"] for r in rows if r["dtype"] == "float32"),
               "max_F64_logits_error": max(r["logits_reference_error"] for r in rows if r["dtype"] == "float64"),
               "max_F32_logits_error": max(r["logits_reference_error"] for r in rows if r["dtype"] == "float32"),
               "max_continuous_FD_z_error": max(r.get("continuous_FD_z_error", 0) for r in rows),
               "max_continuous_BCE_FD_error": max(v["continuous_FD_error"] for r in rows for v in r.get("BCE", {}).values()),
               "max_continuous_mu_FD_relative_error": max(r.get("continuous_FD_mu_relative_error", 0) for r in rows),
               "max_continuous_common_offset_p_error": max(r.get("continuous_common_offset_p_error", 0) for r in rows),
               "max_continuous_common_offset_logits_error": max(r.get("continuous_common_offset_logits_error", 0) for r in rows),
               "max_mu_gradient_port_relative_error": max(r["mu_gradient_port_relative_error"] for r in rows),
               "all_gradient_finite": all(r["gradients_finite"] for r in rows),
               "invalid_cases": invalid, "mpmath80": mp_cases, "resource_point": resource,
               "resources": guard(output, started, gpu),
               "limitations": ["Continuous implicit gradient and fixed32 forward are reported separately.",
                               "Endpoint logits are placeholders excluded from BCE.",
                               "F32 zero-tail inputs explicitly fail rather than silently clear sensitivity.",
                               "No trained model, physical quality, native production ABI or compression qualification."]}
    save(output / (name + "_summary.json"), summary)
    print(json.dumps(old_reference.clean({"stage": name, "summary": reference(output / (name + "_summary.json")),
                                             "resource": summary["resources"],
                                             "F32_p_error": summary["max_F32_p_error"],
                                             "F32_logits_error": summary["max_F32_logits_error"],
                                             "continuous_FD_error": summary["max_continuous_FD_z_error"],
                                             "continuous_BCE_FD_error": summary["max_continuous_BCE_FD_error"]})))


def source_stage(output, fixed, frozen_ref):
    started = time.monotonic()
    manifest = json.loads(DATASET.read_bytes())
    parsed = parse_packet(CONSTANTS)
    constants = {item["owner"]: item for item in parsed["owners"]}
    owners = []
    with closing(Reader(CONDITIONS, verify_files=False)) as paid:
        for selected in fixed["selection"]:
            path = output / f"source_owner_{selected['owner']:03d}.json"
            if path.exists():
                prior = json.loads(path.read_bytes())
                if prior["frozen_inputs"] != frozen_ref:
                    raise ValueError("Source resume identity changed")
                owners.append(prior["result"])
                continue
            guard(output, started)
            owner = selected["owner"]
            with closing(NativeCacheReader(selected["cache"]["path"])) as cache:
                if cache.header["native_shape"] != selected["native_shape"]:
                    raise ValueError("Source shape changed")
                item = cache.tile(*selected["tile_xy"])
            tile = item["values"]
            normals, scalars = joint_source.physical_groups(tile)
            local_roots = joint_source.root_fields(tile).reshape(-1, 10)
            yy, xx = np.mgrid[0:128:4, 0:128:4]
            origin = np.array(selected["tile_xy"]) * 128
            anchors = np.column_stack((xx.ravel(), yy.ravel())).astype(np.int64) + origin
            members = [row for row in manifest["materials"] if row["owner"] == owner]
            if any(row["source_sha"] != selected["source_sha"] or row["native_shape"] != selected["native_shape"] for row in members):
                raise ValueError("Alias source/shape mismatch")
            root_query = paid.query(members[0]["material"], anchors)
            roots = root_query["root10"]
            if not np.array_equal(roots, local_roots):
                raise ValueError("Paid conditions differ from independent source reduction")
            clipped = np.clip(scalars, 2.**-23, 1 - 2.**-23)
            logits = np.log(clipped) - np.log1p(-clipped)
            raw64 = numpy_field.CAP * np.arctanh(logits / numpy_field.CAP)
            raw = raw64.transpose(0, 2, 1).astype(np.float32)
            scalar_p, calibrated, diag = numpy_field.calibrate(raw, roots[:, 3:])
            generated_scalar = scalar_p.transpose(0, 2, 1)
            # Normal source shape is the already-qualified explicit oracle.
            generated_normal = np.empty_like(normals, dtype=np.float32)
            for index, leaves in enumerate(normals):
                inverse = stereographic_joint.encode(leaves)
                recovered = stereographic_joint.decode(roots[index, :2], roots[index, 2],
                                                       inverse["raw_q"].astype(np.float32), dtype=np.float32)
                generated_normal[index] = recovered["normals"]
            candidate = joint_source.native9(generated_normal, generated_scalar)
            direct = joint_source.native9(normals, scalars)
            mask = np.zeros(9, dtype=bool)
            native_constants = np.zeros(9, dtype=np.float32)
            for field in constants[owner]["fields"]:
                mask[field["channel"]] = True
                native_constants[field["channel"]] = field["value"]
            candidate[..., mask] = native_constants[mask]
            source_native = joint_source.atomic_groups(tile).astype(np.float32)
            source_native[..., 3:5] = source_native[..., 3:5] * 2 - 1
            constant_equal = bool(np.array_equal(candidate[..., mask], np.broadcast_to(native_constants[mask], candidate[..., mask].shape)))
            source_constant_equal = bool(np.array_equal(source_native[..., mask], np.broadcast_to(native_constants[mask], source_native[..., mask].shape)))
            if not constant_equal or not source_constant_equal:
                raise ValueError("Paid native constant route differs from source bits")
            post_scalar = np.concatenate((joint_source.srgb_to_linear(candidate[..., :3]), candidate[..., 5:]), axis=-1)
            channel_error = np.max(np.abs(candidate.astype(float) - direct), axis=(0, 1))
            scalar_error = np.max(np.abs(generated_scalar.astype(float) - scalars), axis=(0, 1))
            worst = int(np.argmax(np.max(np.abs(generated_scalar.astype(float) - scalars), axis=(1, 2))))
            row = {"owner": owner, "bindings": [r["material"] for r in members],
                   "source_sha": selected["source_sha"], "tile_xy": selected["tile_xy"],
                   "source_block_sha256": item["sha256"], "valid_extent": item["valid_extent"],
                   "group_count": len(scalars), "paid_root_equal_source_reduction": True,
                   "paid_root_query": root_query["read_receipt"],
                   "root10_sha256": array_sha(roots), "raw_oracle_sha256": array_sha(raw),
                   "calibrated_logits_sha256": array_sha(calibrated),
                   "output_native9_sha256": array_sha(candidate),
                   "linear_scalar7_error": scalar_error, "native9_channel_error": channel_error,
                   "scalar_DC_error_vs_paid": np.max(np.abs(numpy_field.sum16(scalar_p) / 16 - roots[:, 3:]), axis=0),
                   "post_native_scalar_DC_error_vs_paid": np.max(np.abs(post_scalar.mean(axis=1) - roots[:, 3:]), axis=0),
                   "source_scalar_mean_minus_paid": np.max(np.abs(scalars.mean(axis=1) - roots[:, 3:]), axis=0),
                   "maximum_stable_residual": float(np.max(np.abs(diag["stable_residual"]))),
                   "branch_counts": {str(i): int(np.count_nonzero(diag["branch"] == i)) for i in range(4)},
                   "constant_mask": mask, "native_constants": native_constants,
                   "native_constants_bit_exact": constant_equal, "source_constants_bit_exact": source_constant_equal,
                   "worst_group": {"index": worst, "source_scalar": scalars[worst],
                                   "raw_oracle": raw[worst], "paid_root": roots[worst],
                                   "output_scalar": generated_scalar[worst], "output_native9": candidate[worst]},
                   "scope": "explicit source oracle operator only; source cache padding counted"}
            owners.append(row)
            save(path, {"frozen_inputs": frozen_ref, "result": row})
            guard(output, started)
    bindings = sorted(binding for row in owners for binding in row["bindings"])
    if bindings != sorted(row["material"] for row in manifest["materials"]):
        raise ValueError("Source binding coverage incomplete")
    summary = {"frozen_inputs": frozen_ref, "owners": len(owners), "bindings": bindings,
               "groups_including_padding": sum(row["group_count"] for row in owners),
               "native9_channel_max_error": np.max([row["native9_channel_error"] for row in owners], axis=0),
               "scalar7_max_error": np.max([row["linear_scalar7_error"] for row in owners], axis=0),
               "scalar_DC_max_error_vs_paid": np.max([row["scalar_DC_error_vs_paid"] for row in owners], axis=0),
               "post_native_scalar_DC_max_error": np.max([row["post_native_scalar_DC_error_vs_paid"] for row in owners], axis=0),
               "all_constant_bits_exact": all(row["native_constants_bit_exact"] and row["source_constants_bit_exact"] for row in owners),
               "all_paid_roots_equal_source": all(row["paid_root_equal_source_reduction"] for row in owners),
               "source_cache_decompressed_bytes": len(owners) * 128 * 128 * 9 * 4,
               "resources": guard(output, started),
               "scope": "58 frozen hash-selected source blocks / 60 bindings, all source logits are explicit oracle, no fitting or quality claim"}
    save(output / "source_summary.json", summary)
    print(json.dumps(old_reference.clean(summary), sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("cpu", "gpu", "source"), required=True)
    parser.add_argument("--output", type=Path, default=WORK / "field_scalar_qualification_v4")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    inputs = make_inputs()
    fixed, frozen_ref = freeze(output, inputs)
    if args.stage == "cpu":
        numeric_stage(output, inputs, frozen_ref)
    elif args.stage == "gpu":
        with gpu_lock():
            numeric_stage(output, inputs, frozen_ref, gpu=True)
    else:
        source_stage(output, fixed, frozen_ref)


if __name__ == "__main__":
    main()
