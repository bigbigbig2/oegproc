"""Original GeomLoss/POT qualification and ordered joint10 patch experiments.

Protocols c62c1582 and 6c1bda6f. No learned model, fitting, images or private
evaluation input is read. The only independent transport formula is the
registered two-equal-atom closed form. Mature solvers are called unchanged.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.special import xlogy

from g_dataset import reference, rss_bytes, write

ROOT = Path(__file__).resolve().parents[3]
PROTOCOLS = ("c62c1582bee12f510c7ba973cbb39028420173ea", "6c1bda6fafce0b59e128e2de514677e3ff0489ea",
             "8611290f47824128b304c702c0f657ead1040275")
DEPENDENCY_RECEIPT_SHA = "2081444bf9b0a8a30578152dbc59a9c892909d526358da8a58621d89ae2fac83"
SIZES = (1, 2, 4, 8, 16)
ALTERNATIVES = ("self", "same_A_resampled", "independent_seed", "global_phase",
                "within4_shuffle", "period4_transpose", "crossfield_shift")
FIELDS = ("linear_R", "linear_G", "linear_B", "Nx", "Ny", "Nz", "AO", "roughness", "metallic", "Aux")


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def guard(output, gpu=False):
    record = {"RSS_B": rss_bytes(), "free_disk_B": shutil.disk_usage(output).free,
              "output_including_dependency_cache_B": sum(p.stat().st_size for p in output.rglob("*") if p.is_file())}
    if record["RSS_B"] > 3 * 2**30 or record["free_disk_B"] < 40 * 2**30 or record["output_including_dependency_cache_B"] > 256 * 2**20:
        raise RuntimeError(f"Patch qualification resource bound: {record}")
    if gpu:
        record.update(gpu_peak_allocated_B=torch.cuda.max_memory_allocated(),
                      gpu_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(record["gpu_peak_allocated_B"], record["gpu_peak_reserved_B"]) > 2 * 2**30:
            raise RuntimeError("GPU working set exceeds2GiB")
    return record


def identity(output):
    receipt = output / "dependencies/dependency_receipt.json"
    if reference(receipt)["sha256"] != DEPENDENCY_RECEIPT_SHA:
        raise ValueError("Frozen original-package receipt changed")
    if importlib.metadata.version("geomloss") != "0.2.6" or importlib.metadata.version("POT") != "0.9.7.post1":
        raise ValueError("Requires exact registered packages")
    protocols = []
    for commit in PROTOCOLS:
        blob = subprocess.check_output(["git", "show", commit + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
        protocols.append({"commit": commit, "sha256": hashlib.sha256(blob).hexdigest()})
    modules = ["geomloss.samples_loss", "geomloss.sinkhorn_samples", "geomloss.sinkhorn_divergence", "ot.bregman._sinkhorn"]
    return {"protocols": protocols, "code": reference(__file__), "dependencies": reference(receipt),
            "original_solver_files": {name: reference(importlib.import_module(name).__file__) for name in modules},
            "loss": {"p": 2, "cost": "half_squared_euclidean", "balanced": True, "debias": True,
                     "backend": "tensorized", "scaling": .99, "reach": None},
            "information": {"sizes": list(SIZES), "patch_count_per_side": 256, "per_phase": 16,
                            "fields": list(FIELDS), "blur": .1, "scale": "A-full-field F64 inverse std; exact constants1; divide sqrt(10*area)"}}


def closed_pair(x, y, epsilon):
    costs = .5 * np.sum((x[:, None] - y[None]) ** 2, axis=2)
    contrast = costs[0, 0] + costs[1, 1] - costs[0, 1] - costs[1, 0]
    logit = -contrast / (2 * epsilon)
    t = .5 * np.exp(-np.logaddexp(0., -logit))
    coupling = np.array([[t, .5 - t], [.5 - t, t]])
    return costs, coupling


def full_primal(coupling, costs, epsilon):
    independent = np.full_like(coupling, .25)
    kl = np.sum(xlogy(coupling, coupling / independent) - coupling + independent)
    return float(np.sum(coupling * costs) + epsilon * kl)


def closed_divergence(x, y, epsilon):
    cxy, pxy = closed_pair(x, y, epsilon)
    cxx, pxx = closed_pair(x, x, epsilon)
    cyy, pyy = closed_pair(y, y, epsilon)
    value = full_primal(pxy, cxy, epsilon) - .5 * full_primal(pxx, cxx, epsilon) - .5 * full_primal(pyy, cyy, epsilon)
    gradient = np.sum(pxy[:, :, None] * (x[:, None] - y[None]), axis=1)
    gradient -= np.sum(pxx[:, :, None] * (x[:, None] - x[None]), axis=1)
    return value, gradient


def original_loss(blur, potentials=False, diameter=None):
    from geomloss import SamplesLoss
    return SamplesLoss(loss="sinkhorn", p=2, blur=blur, reach=None, scaling=.99,
                       debias=True, backend="tensorized", potentials=potentials, diameter=diameter)


def numeric(output, frozen, diameter=None):
    from ot.bregman import sinkhorn_log
    directory = output / ("numeric_v2" if diameter is None else "numeric_explicit_diameter2")
    directory.mkdir(exist_ok=True)
    if (directory / "summary.json").exists():
        report = json.loads((directory / "summary.json").read_bytes())
        if report["identity"] != frozen:
            raise ValueError("Numeric resume identity differs")
        return report
    started = time.monotonic()
    base_x = np.array([[-.4, .2], [.8, -.1]], np.float64)
    base_y = np.array([[-.1, .65], [1.1, .3]], np.float64)
    cases = [("distinct", base_x, base_y), ("permuted_y", base_x, base_y[::-1].copy()),
             ("self", base_x, base_x.copy()), ("duplicate_x", np.tile(base_x[0], (2, 1)), base_y),
             ("same_atom_both", np.zeros((2, 2)), np.zeros((2, 2)))]
    rows = []
    arrays = {}
    for epsilon in (.04, .49):
        solver = original_loss(math.sqrt(epsilon), diameter=diameter)
        potential_solver = original_loss(math.sqrt(epsilon), potentials=True, diameter=diameter)
        for name, x, y in cases:
            if time.monotonic() - started > 180:
                raise TimeoutError("CPU numeric segment exceeded180s")
            true_value, true_gradient = closed_divergence(x, y, epsilon)
            costs, analytic_coupling = closed_pair(x, y, epsilon)
            coupling, log = sinkhorn_log(np.full(2, .5), np.full(2, .5), costs, epsilon,
                                        numItermax=100000, stopThr=1.e-13, log=True, warn=False)
            if name == "same_atom_both" and diameter is None:
                try:
                    solver(torch.tensor(x), torch.tensor(y))
                except Exception as error:
                    row = {"case": name, "epsilon": epsilon, "status": "FAILED_ORIGINAL_AUTO_DIAMETER_ZERO",
                           "original_error": repr(error), "closed_debiased": true_value,
                           "POT_coupling": coupling.tolist(), "closed_coupling": analytic_coupling.tolist(),
                           "finite_gradients": False, "note": "Failure retained; no synthetic zero or solver replacement supplied"}
                    rows.append(row)
                    key = f"{name}_{epsilon}"
                    arrays.update({key + "_x": x, key + "_y": y, key + "_closed_coupling": analytic_coupling,
                                   key + "_POT_coupling": coupling})
                    write(directory / (key + ".json"), row)
                    continue
            x_tensor = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            y_tensor = torch.tensor(y, dtype=torch.float64)
            value = solver(x_tensor, y_tensor)
            gradient, = torch.autograd.grad(value, x_tensor)
            potentials = potential_solver(x_tensor, y_tensor)
            potential_value = potentials[0].mean() + potentials[1].mean()
            point32 = torch.tensor(x, dtype=torch.float32, requires_grad=True)
            value32 = solver(point32, torch.tensor(y, dtype=torch.float32))
            gradient32, = torch.autograd.grad(value32, point32)
            fd_geom = np.empty_like(x)
            fd_closed = np.empty_like(x)
            step = 1.e-5
            for index in np.ndindex(x.shape):
                plus, minus = x.copy(), x.copy()
                plus[index] += step
                minus[index] -= step
                fd_geom[index] = (float(solver(torch.tensor(plus), y_tensor)) - float(solver(torch.tensor(minus), y_tensor))) / (2 * step)
                fd_closed[index] = (closed_divergence(plus, y, epsilon)[0] - closed_divergence(minus, y, epsilon)[0]) / (2 * step)
            pot_value = 0.
            pot_terms = []
            for a, b, weight in ((x, y, 1.), (x, x, -.5), (y, y, -.5)):
                c, _ = closed_pair(a, b, epsilon)
                pi = coupling if weight == 1 else sinkhorn_log(np.full(2, .5), np.full(2, .5), c, epsilon,
                                                               numItermax=100000, stopThr=1.e-13, warn=False)
                term = full_primal(pi, c, epsilon)
                pot_value += weight * term
                pot_terms.append({"full_KL_primal": term, "linear_cost_only": float(np.sum(pi * c))})
            row = {"case": name, "epsilon": epsilon, "blur": math.sqrt(epsilon),
                   "closed_debiased": true_value, "GeomLoss_F64": float(value), "POT_full_KL_debiased": pot_value,
                   "GeomLoss_F32": float(value32), "GeomLoss_F64_value_error": abs(float(value) - true_value),
                   "POT_coupling_error": float(np.max(np.abs(coupling - analytic_coupling))),
                   "POT_marginal_error": float(max(np.max(np.abs(coupling.sum(0) - .5)), np.max(np.abs(coupling.sum(1) - .5)))),
                   "POT_iterations": int(log.get("niter", -1)), "POT_last_error": float(log["err"][-1]),
                   "POT_full_KL_value_error": abs(pot_value - true_value), "POT_primal_terms": pot_terms,
                   "GeomLoss_envelope_gradient_error": float(np.max(np.abs(gradient.numpy() - true_gradient))),
                   "GeomLoss_own_FD_gradient_error": float(np.max(np.abs(gradient.numpy() - fd_geom))),
                   "closed_form_FD_gradient_error": float(np.max(np.abs(true_gradient - fd_closed))),
                   "F32_value_bias_vs_F64": float(value32) - float(value),
                   "F32_gradient_bias_vs_F64": float(np.max(np.abs(gradient32.numpy() - gradient.numpy()))),
                   "potential_value_difference": float(potential_value - value),
                   "finite_gradients": bool(torch.isfinite(gradient).all() and torch.isfinite(gradient32).all())}
            key = f"{name}_{epsilon}"
            arrays.update({key + "_x": x, key + "_y": y, key + "_closed_coupling": analytic_coupling,
                           key + "_POT_coupling": coupling, key + "_gradient_truth": true_gradient,
                           key + "_gradient_GeomLoss": gradient.numpy(), key + "_FD_GeomLoss": fd_geom})
            rows.append(row)
            write(directory / (key + ".json"), row)
            guard(output)
    np.savez(directory / "independent_numeric_arrays.npz", **arrays)
    measured = [row for row in rows if "GeomLoss_F64_value_error" in row]
    report = {"status": "ORIGINAL_AUTO_BRANCH_WITH_DEGENERATE_FAILURE" if diameter is None else "ORIGINAL_EXPLICIT_DIAMETER2_BRANCH_MEASURED",
              "diameter": diameter, "identity": frozen, "rows": rows,
              "max_GeomLoss_F64_value_error": max(row["GeomLoss_F64_value_error"] for row in measured),
              "max_envelope_gradient_error": max(row["GeomLoss_envelope_gradient_error"] for row in measured),
              "max_own_FD_gradient_error": max(row["GeomLoss_own_FD_gradient_error"] for row in measured),
              "max_POT_marginal_error": max(row["POT_marginal_error"] for row in measured),
              "failed_original_cases": [row for row in rows if row.get("status", "").startswith("FAILED")],
              "seconds": time.monotonic() - started, "resources": guard(output),
              "scope": "Original finite annealing/last-update errors remain explicit. Closed form and POT full KL are independent reference, not sinkhorn2 linear cost. No solver copied or changed."}
    write(directory / "summary.json", report)
    return report


def fields(family, seed):
    rng = np.random.default_rng(seed)
    if family == "directional_joint":
        u = gaussian_filter(rng.normal(size=(128, 128)), (.8, 3.), mode="wrap")
        v = gaussian_filter(rng.normal(size=(128, 128)), (2.5, .7), mode="wrap")
        u, v = np.tanh(u / u.std()), np.tanh(v / v.std())
    elif family == "connected_waves":
        y, x = np.mgrid[:128, :128]
        phase = rng.uniform(0, 2 * np.pi, 4)
        u = np.sin(2 * np.pi * x / 32 + .7 * np.sin(2 * np.pi * y / 64 + phase[0]) + phase[1])
        v = np.cos(2 * np.pi * y / 16 + .5 * np.sin(2 * np.pi * x / 64 + phase[2]) + phase[3])
    else:
        raise ValueError("Unknown predeclared source family")
    nx, ny = .55 * u, .45 * v
    normal = np.stack((nx, ny, np.sqrt(1 - nx * nx - ny * ny)), axis=2)
    rgb = np.stack((.4 + .22 * u, .45 + .2 * v, .5 + .15 * u * v), axis=2)
    rest = np.stack((.8 + .15 * v, .5 + .25 * u, .4 + .3 * v, np.ones_like(u)), axis=2)
    return np.concatenate((rgb, normal, rest), axis=2).astype(np.float64)


def patch_origins(seed):
    rng = np.random.default_rng(seed)
    result = []
    for py in range(4):
        for px in range(4):
            ids = rng.choice(32 * 32, size=16, replace=False)
            result.extend(np.stack(((ids // 32) * 4 + py, (ids % 32) * 4 + px), axis=1).tolist())
    return np.asarray(result, np.int64)


def permutation_alternative(source, random=False):
    groups = source.reshape(32, 4, 32, 4, 10).transpose(0, 2, 1, 3, 4).reshape(1024, 16, 10)
    if random:
        rng = np.random.default_rng(20261231)
        orders = np.stack([rng.permutation(16) for _ in groups])
        changed = np.take_along_axis(groups, orders[:, :, None], axis=1)
    else:
        order = np.arange(16).reshape(4, 4).T.ravel()
        changed = groups[:, order]
    return changed.reshape(32, 32, 4, 4, 10).transpose(0, 2, 1, 3, 4).reshape(128, 128, 10)


def patches(value, origins, size, scale):
    dy, dx = np.mgrid[:size, :size]
    gathered = value[(origins[:, 0, None, None] + dy) % 128, (origins[:, 1, None, None] + dx) % 128]
    return (gathered * scale).reshape(256, 10 * size * size) / math.sqrt(10 * size * size)


def prepare_case(output, family, frozen):
    directory = output / "information" / family
    directory.mkdir(parents=True, exist_ok=True)
    scale_path = directory / "source_scale_frozen.json"
    if scale_path.exists():
        receipt = json.loads(scale_path.read_bytes())
        if receipt["identity"] != frozen:
            raise ValueError("Case source/scale/code identity changed")
        source = np.load(directory / "source_A.npz", allow_pickle=False)["A"]
    else:
        source = fields(family, 20261230)
        exact_constant = np.all(source == source[0, 0], axis=(0, 1))
        deviation = source.std(axis=(0, 1), dtype=np.float64)
        scale = np.where(exact_constant, 1., 1. / np.where(exact_constant, 1., deviation))
        if np.any(~np.isfinite(scale)):
            raise ValueError("Nonconstant source scale is not finite")
        np.savez_compressed(directory / "source_A.npz", A=source)
        receipt = {"identity": frozen, "family": family, "source_seed": 20261230,
                   "source": reference(directory / "source_A.npz"), "source_raw_sha256": array_sha(source),
                   "std_F64": deviation.tolist(), "exact_constant_axes": exact_constant.tolist(),
                   "scale10": scale.tolist(), "phase_counts": [16] * 16,
                   "flatten": "row-major ordered pixels with10 fields per pixel, then divide sqrt(10*area)",
                   "sequence": "This receipt is published before constructing any alternative values or losses"}
        write(scale_path, receipt)
    alternatives_path = directory / "alternatives.npz"
    if not alternatives_path.exists():
        independent = fields(family, 20271230)
        crossfield = source.copy()
        for columns, shift in ((slice(0, 3), (7, 19)), (6, (9, -13)), (7, (17, 11)), (8, (-21, -5))):
            crossfield[..., columns] = np.roll(source[..., columns], shift, axis=(0, 1))
        alternatives = {"independent_seed": independent, "global_phase": np.roll(source, (13, 7), axis=(0, 1)),
                        "within4_shuffle": permutation_alternative(source, True),
                        "period4_transpose": permutation_alternative(source), "crossfield_shift": crossfield}
        np.savez_compressed(alternatives_path, **alternatives)
        write(directory / "alternative_inputs.json", {"source_scale_receipt": reference(scale_path),
              "alternatives": reference(alternatives_path),
              "raw_sha256": {name: array_sha(value) for name, value in alternatives.items()},
              "same4x4_pixel_multiset": ["within4_shuffle", "period4_transpose"]})
    return directory, source, np.asarray(receipt["scale10"]), receipt


def gpu_information(output, frozen, seconds):
    sys.path.insert(0, str(ROOT / "src"))
    from oegproc.bc_tail import gpu_lock
    prepared = {family: prepare_case(output, family, frozen) for family in ("directional_joint", "connected_waves")}
    started = time.monotonic()
    results = []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with gpu_lock("oegproc-joint-patch-loss-qualification", timeout_sec=5):
        free, total = torch.cuda.mem_get_info()
        if free < 2 * 2**30:
            raise RuntimeError("GPU free memory below2GiB")
        torch.cuda.set_per_process_memory_fraction(min(2 * 2**30 / total, 1.))
        torch.cuda.reset_peak_memory_stats()
        solver = original_loss(.1)
        for family, (directory, source, scale, receipt) in prepared.items():
            with np.load(directory / "alternatives.npz", allow_pickle=False) as stored:
                alternatives = {name: stored[name] for name in stored.files}
            origins_a, origins_b = patch_origins(20261230), patch_origins(20271230)
            for size in SIZES:
                a = patches(source, origins_a, size, scale)
                for alternative in ALTERNATIVES:
                    path = directory / f"size_{size:02d}_{alternative}.json"
                    if path.exists():
                        row = json.loads(path.read_bytes())
                        if row["scale_receipt_sha256"] != reference(directory / "source_scale_frozen.json")["sha256"]:
                            raise ValueError("Information resume input identity changed")
                        results.append(row)
                        continue
                    if time.monotonic() - started >= seconds:
                        write(output / "information_segment.json", {"status": "RESUMABLE", "completed_jobs": len(results),
                              "seconds": time.monotonic() - started, "resources": guard(output, True)})
                        return False
                    b = a.copy() if alternative == "self" else patches(source if alternative == "same_A_resampled" else alternatives[alternative], origins_b, size, scale)
                    input_path = directory / f"inputs_size_{size:02d}_{alternative}.npz"
                    np.savez_compressed(input_path, A=a, B=b, origins_A=origins_a, origins_B=origins_a if alternative == "self" else origins_b)
                    tick = time.monotonic()
                    x = torch.tensor(a, dtype=torch.float32, device="cuda")
                    y = torch.tensor(b, dtype=torch.float32, device="cuda", requires_grad=True)
                    value = solver(x, y)
                    gradient, = torch.autograd.grad(value, y)
                    # This second original call is a genuinely phase-stratified
                    # N16-per-side solve, not a decomposition of the global OT.
                    phase_y = torch.tensor(b.reshape(16, 16, -1), dtype=torch.float32, device="cuda", requires_grad=True)
                    phase_values = solver(x.reshape(16, 16, -1), phase_y)
                    phase_gradient, = torch.autograd.grad(phase_values.sum(), phase_y)
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(value) & torch.isfinite(gradient).all() & torch.isfinite(phase_gradient).all()):
                        raise FloatingPointError("Nonfinite original full-patch OT value/gradient")
                    grad_np = gradient.detach().cpu().numpy()
                    phase_grad_np = phase_gradient.detach().cpu().numpy()
                    row = {"family": family, "size": size, "alternative": alternative,
                           "scale_receipt_sha256": reference(directory / "source_scale_frozen.json")["sha256"],
                           "inputs": reference(input_path), "point_shape": list(a.shape),
                           "global_256_OT": float(value), "phase_16_OT_values": phase_values.detach().cpu().tolist(),
                           "global_gradient_L2": float(gradient.norm()), "global_gradient_maxabs": float(gradient.abs().max()),
                           "global_gradient_sha256": array_sha(grad_np),
                           "global_gradient_L2_by_origin_phase": np.linalg.norm(grad_np.reshape(16, -1), axis=1).tolist(),
                           "phase16_gradient_L2": np.linalg.norm(phase_grad_np.reshape(16, -1), axis=1).tolist(),
                           "phase16_gradient_sha256": array_sha(phase_grad_np),
                           "seconds": time.monotonic() - tick, "resources": guard(output, True)}
                    if size == 16 and family == "directional_joint" and alternative == "independent_seed":
                        cpu_value = solver(torch.tensor(a), torch.tensor(b))
                        row["full256x2560_CPU_F64_value"] = float(cpu_value)
                        row["full256x2560_GPU_F32_value_bias"] = float(value) - float(cpu_value)
                        np.savez_compressed(directory / "full256x2560_GPU_gradient.npz", gradient=grad_np, phase_gradient=phase_grad_np)
                    write(path, row)
                    results.append(row)
                    del x, y, value, gradient, phase_y, phase_values, phase_gradient
    write(output / "information_summary.json", {"status": "COMPLETE", "identity": frozen, "jobs": len(results),
          "rows": results, "segment_seconds": time.monotonic() - started, "resources": guard(output),
          "scope": "Synthetic information signal only. Global256 and phase-stratified16 sampling biases are separate. No real-material quality decision, fitting or rate result."})
    return True


def record_dynamic_diameters(output, frozen):
    """Read recorded patch inputs and replay only the original schedule helper."""
    module = importlib.import_module("geomloss.sinkhorn_divergence")
    summary_path = output / "information_summary.json"
    summary = json.loads(summary_path.read_bytes())
    rows = []
    for result in summary["rows"]:
        path = Path(result["inputs"]["path"])
        if reference(path) != result["inputs"]:
            raise ValueError("Recorded patch tensor changed")
        with np.load(path, allow_pickle=False) as data:
            x = torch.tensor(data["A"], dtype=torch.float32)
            y = torch.tensor(data["B"], dtype=torch.float32)
        diameter, epsilon, schedule, rho = module.scaling_parameters(x[None], y[None], 2, .1, None, None, .99)
        phase_diameter, phase_epsilon, phase_schedule, _ = module.scaling_parameters(
            x.reshape(16, 16, -1), y.reshape(16, 16, -1), 2, .1, None, None, .99)
        rows.append({"family": result["family"], "size": result["size"], "alternative": result["alternative"],
                     "original_dynamic_diameter": float(diameter), "epsilon": epsilon,
                     "epsilon_schedule_length": len(schedule), "epsilon_schedule_sha256": array_sha(np.asarray(schedule)),
                     "phase16_dynamic_diameter": float(phase_diameter), "phase16_epsilon": phase_epsilon,
                     "phase16_schedule_length": len(phase_schedule)})
    report = {"identity": frozen, "original_information_summary": reference(summary_path),
              "original_information_source_snapshot": reference(output / "original_information_entry_snapshot.py"),
              "rows": rows, "scope": "Original scaling_parameters replay on exact saved F32 inputs, no OT rerun or score changes"}
    write(output / "information_dynamic_diameters.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230/patch_distribution_qualification_v1")
    parser.add_argument("--stage", choices=("numeric", "numeric-explicit", "diameters", "information", "all"), default="all")
    parser.add_argument("--seconds", type=float, default=180.)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "artifacts/tmp_probes") or not 0 < args.seconds <= 180:
        raise ValueError("Output or segment duration outside bounds")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    frozen = identity(args.output)
    try:
        if args.stage in ("numeric", "all"):
            report = numeric(args.output, frozen)
            print(json.dumps({"stage": "numeric", "seconds": report["seconds"],
                              "F64_value_error": report["max_GeomLoss_F64_value_error"],
                              "gradient_error": report["max_envelope_gradient_error"]}), flush=True)
        if args.stage in ("information", "all"):
            if not (args.output / "numeric_v2/summary.json").exists():
                raise ValueError("Run independent CPU numeric qualification first")
            complete = gpu_information(args.output, frozen, args.seconds)
            print(json.dumps({"stage": "information", "complete": complete}), flush=True)
        if args.stage == "numeric-explicit":
            report = numeric(args.output, frozen, diameter=2.)
            print(json.dumps({"stage": "numeric-explicit", "seconds": report["seconds"],
                              "F64_value_error": report["max_GeomLoss_F64_value_error"],
                              "gradient_error": report["max_envelope_gradient_error"]}), flush=True)
        if args.stage == "diameters":
            report = record_dynamic_diameters(args.output, frozen)
            print(json.dumps({"stage": "diameters", "jobs": len(report["rows"])}), flush=True)
    except BaseException as error:
        write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(error), "identity": frozen,
              "policy": "Existing scale receipts, original errors and completed cases retained"})
        raise
