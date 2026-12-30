"""Independent F64 reference for fixed-mean sigmoid leaf fields.

Protocol 96403d42. This is CPU synthetic qualification glue, not a production
solver. SciPy bisect/expit and original POT sinkhorn_log are called unchanged.
No model, source material, private evaluation or GPU is accessed.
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
from pathlib import Path
import shutil
import subprocess
import time
import warnings

import numpy as np
from scipy.optimize import bisect
from scipy.special import expit

from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import reference, rss_bytes, write

PROTOCOL = "96403d42df9b0af22d008b1a7c2de8c571d77dff"
COUNT = 16
CAP = float(np.log(2**24 - 1))
EPSCLIP = 2.0**-23
POT_ITERATIONS = 10000
POT_STOP = 1e-13
FD_STEP = 2e-5


def solve(z, mu):
    """Return p[16], shifted logits and the actual SciPy root receipt.

    Endpoint means use exact constants. For finite interior inputs the bracket
    is the mathematical logit(mu)-max/min(z) bracket. No fixed-step solver or
    production accuracy claim is introduced by this reference.
    """
    z = np.asarray(z, dtype=np.float64)
    mu = float(mu)
    if z.shape != (COUNT,) or not np.all(np.isfinite(z)):
        raise ValueError("z must be sixteen finite values")
    if not np.isfinite(mu) or mu < 0 or mu > 1:
        raise ValueError("mu must be finite and in [0,1]")
    if mu == 0 or mu == 1:
        sign = -1.0 if mu == 0 else 1.0
        return {"p": np.full(COUNT, mu), "t": np.full(COUNT, sign * np.inf),
                "b": sign * np.inf, "branch": "exact_endpoint",
                "bracket": None, "iterations": 0, "converged": True}
    logit_mu = np.log(mu) - np.log1p(-mu)
    lo = float(logit_mu - np.max(z))
    hi = float(logit_mu - np.min(z))

    def residual(b):
        return float(np.sum(expit(z + b), dtype=np.float64) - COUNT * mu)

    flo, fhi = residual(lo), residual(hi)
    if lo == hi:
        b = lo
        branch, iterations, converged = "equal_logits", 0, True
    elif flo == 0 or fhi == 0:
        b = lo if flo == 0 else hi
        branch, iterations, converged = "bracket_endpoint", 0, True
    else:
        b, result = bisect(residual, lo, hi, xtol=np.nextafter(0., 1.),
                           rtol=4 * np.finfo(np.float64).eps, maxiter=256,
                           full_output=True, disp=False)
        branch, iterations, converged = "scipy_bisect", int(result.iterations), bool(result.converged)
    t = z + b
    return {"p": expit(t), "t": t, "b": float(b), "branch": branch,
            "bracket": [lo, hi], "bracket_residuals": [flo, fhi],
            "iterations": iterations, "converged": converged}


def sensitivities(result):
    """Stable continuous derivative, including the exact endpoint bypass."""
    if result["branch"] == "exact_endpoint":
        return np.zeros(COUNT), np.zeros((COUNT, COUNT))
    t = result["t"]
    s = expit(t) * expit(-t)
    total = float(np.sum(s))
    if total == 0 or not np.isfinite(total):
        raise FloatingPointError("Interior sigmoid sensitivity is not representable")
    jacobian = np.diag(s) - np.outer(s, s / total)
    return s, jacobian


def vjp(result, cotangent):
    s, jacobian = sensitivities(result)
    g = np.asarray(cotangent, dtype=np.float64)
    if g.shape != (COUNT,) or not np.all(np.isfinite(g)):
        raise ValueError("cotangent must be sixteen finite values")
    return jacobian.T @ g


def bce(result, target):
    y = np.asarray(target, dtype=np.float64)
    if y.shape != (COUNT,) or np.any(~np.isfinite(y)) or np.any((y < 0) | (y > 1)):
        raise ValueError("target must be sixteen values in [0,1]")
    p, t = result["p"], result["t"]
    if result["branch"] == "exact_endpoint":
        value = 0.0 if np.array_equal(p, y) else np.inf
        return {"value": value, "gradient_z": np.zeros(COUNT),
                "mass_difference": float(np.sum(p - y)),
                "endpoint_gradient_scope": "constant forward branch"}
    value = np.sum(y * np.logaddexp(0., -t) + (1 - y) * np.logaddexp(0., t))
    s, unused = sensitivities(result)
    error = p - y
    gradient = error - (s / np.sum(s)) * np.sum(error)
    return {"value": float(value), "gradient_z": gradient,
            "mass_difference": float(np.sum(error)),
            "naive_p_minus_y_error": float(np.max(np.abs(gradient - error)))}


def softcap(raw):
    raw = np.asarray(raw, dtype=np.float64)
    ratio = raw / CAP
    # expit products retain the small derivative after tanh rounds to one.
    derivative = 4 * expit(2 * ratio) * expit(-2 * ratio)
    return CAP * np.tanh(ratio), derivative


def finite_difference(function, vector, step=FD_STEP):
    vector = np.asarray(vector, dtype=np.float64)
    result = np.empty(COUNT)
    for index in range(COUNT):
        offset = np.zeros(COUNT)
        offset[index] = step
        result[index] = (function(vector + offset) - function(vector - offset)) / (2 * step)
    return result


def pot_reference(z, mu, scalar):
    from ot.bregman import sinkhorn_log
    a = np.full(COUNT, 1 / COUNT, dtype=np.float64)
    nu = np.array([mu, 1 - mu], dtype=np.float64)
    costs = np.column_stack((-z, np.zeros(COUNT)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            coupling, log = sinkhorn_log(a, nu, costs, reg=1.,
                                          numItermax=POT_ITERATIONS, stopThr=POT_STOP,
                                          log=True, warn=True)
            actual_rows = np.sum(coupling, axis=1)
            actual_columns = np.sum(coupling, axis=0)
            expected = np.column_stack((scalar["p"], expit(-scalar["t"]))) / COUNT
            finite = bool(np.all(np.isfinite(coupling)))
            error = float(np.linalg.norm(actual_columns - nu))
            return {"status": "measured", "coupling": coupling,
                    "p_from_first_column": coupling[:, 0] * COUNT,
                    "iterations_zero_based": int(log["niter"]),
                    "last_reported_error": float(log["err"][-1]),
                    "finite": finite, "actual_rows": actual_rows,
                    "actual_columns": actual_columns, "nu_actual_F64": nu,
                    "column_error_L2": error,
                    "row_error_Linf": float(np.max(np.abs(actual_rows - a))),
                    "column_relative_errors": np.abs(actual_columns - nu) / np.maximum(nu, np.finfo(float).tiny),
                    "coupling_vs_root_Linf": float(np.max(np.abs(coupling - expected))),
                    "p_vs_root_Linf": float(np.max(np.abs(COUNT * coupling[:, 0] - scalar["p"]))),
                    "converged_at_registered_threshold": finite and error < POT_STOP,
                    "warnings": [str(item.message) for item in caught]}
        except Exception as exc:
            return {"status": "failed", "exception": type(exc).__name__,
                    "message": str(exc), "warnings": [str(item.message) for item in caught]}


def freeze_inputs():
    rng = np.random.default_rng(20261230)
    patterns = {"all_z_zero": np.zeros(COUNT),
                "random_moderate": rng.uniform(-3., 3., COUNT),
                "cap_alternating": np.tile([-CAP, CAP], COUNT // 2)}
    means = [0., 1., .03125, .0625, .5, .9, 2.**-24, 1 - 2.**-24, 1e-30]
    sources = {"all_zero": np.zeros(COUNT), "all_one": np.ones(COUNT),
               "onehot_first": np.eye(COUNT)[0], "onehot_last": np.eye(COUNT)[-1],
               "half_zero_half_one": np.r_[np.zeros(8), np.ones(8)],
               "three_one": np.r_[np.ones(3), np.zeros(13)],
               "interior": rng.uniform(.02, .98, COUNT),
               "constant_interior": np.full(COUNT, .37),
               "near_endpoints": np.r_[np.full(8, 2.**-24), np.full(8, 1 - 2.**-24)]}
    return {"seed": 20261230, "patterns": patterns, "means": means,
            "sources": sources, "permutation": rng.permutation(COUNT),
            "cotangent": rng.normal(size=COUNT),
            "correct_mass_target_logits": rng.uniform(-2., 2., COUNT),
            "mass_mismatch_target": np.full(COUNT, .25),
            "misplaced_onehot_target": np.eye(COUNT)[0],
            "misplaced_onehot_logits": np.r_[np.zeros(15), 3.],
            "cap": CAP, "epsclip": EPSCLIP, "fd_step": FD_STEP,
            "bisect": {"xtol": float(np.nextafter(0., 1.)),
                         "rtol": 4 * np.finfo(float).eps, "maxiter": 256},
            "POT": {"reg": 1., "iterations": POT_ITERATIONS, "stopThr": POT_STOP,
                      "a": "sixteen equal 1/16", "nu": "[mu,1-mu] actual F64",
                      "C": "[-z,0]"},
            "common_offset": 37.,
            "invalid_cases": ["wrong_shape", "nan_z", "inf_z", "mu_negative", "mu_above_one", "nan_mu"]}


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else str(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def save(path, value):
    write(path, clean(value))


def identity():
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                   cwd=REPO_ROOT, timeout=15)
    modules = ["scipy.optimize._zeros_py", "scipy.optimize._zeros",
               "scipy.special._ufuncs", "ot.bregman._sinkhorn"]
    return {"protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
            "code": reference(__file__),
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "POT")},
            "solver_files": {name: reference(importlib.import_module(name).__file__) for name in modules},
            "scope": "synthetic F64 CPU reference; no production solver, fitting, GPU or private inputs"}


def guard(output, started):
    used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    record = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
              "artifact_B": used, "free_disk_B": shutil.disk_usage(output).free}
    if (record["elapsed_s"] > 180 or record["RSS_B"] > 2 * 2**30 or
            used > 8 * 2**20 or record["free_disk_B"] < 40 * 2**30):
        raise RuntimeError(f"Scalar reference resource limit {record}")
    return record


def case_qualification(name, z, mu, inputs):
    result = solve(z, mu)
    s, jacobian = sensitivities(result)
    eigenvalues = np.linalg.eigvalsh(jacobian)
    perm = inputs["permutation"]
    shifted = solve(z + inputs["common_offset"], mu)
    permuted = solve(z[perm], mu)
    g = inputs["cotangent"]
    fd = finite_difference(lambda q: float(np.dot(g, solve(q, mu)["p"])), z)
    targets = {"correct_mass": solve(inputs["correct_mass_target_logits"], mu)["p"],
               "mass_mismatch": inputs["mass_mismatch_target"],
               "misplaced_onehot": inputs["misplaced_onehot_target"]}
    losses = {}
    for label, y in targets.items():
        loss = bce(result, y)
        if result["branch"] != "exact_endpoint":
            fd_loss = finite_difference(lambda q: bce(solve(q, mu), y)["value"], z)
            loss.update(target=y, fd_gradient_z=fd_loss,
                        fd_error_Linf=float(np.max(np.abs(fd_loss - loss["gradient_z"]))))
        else:
            loss["target"] = y
        losses[label] = loss
    # A separate actual raw-head chain point. Its capped z is recorded explicitly.
    raw = z.copy()
    capped, cap_derivative = softcap(raw)
    capped_result = solve(capped, mu)
    chain_loss = bce(capped_result, targets["correct_mass"])
    chain_gradient = chain_loss["gradient_z"] * cap_derivative
    if result["branch"] != "exact_endpoint":
        chain_fd = finite_difference(
            lambda q: bce(solve(softcap(q)[0], mu), targets["correct_mass"])["value"], raw)
    else:
        chain_fd = np.zeros(COUNT)
    return {"name": name, "mu": mu, "z": z, "root": result,
            "mean_error": float(np.mean(result["p"]) - mu),
            "relative_mean_error": float((np.mean(result["p"]) - mu) / mu) if mu else 0.,
            "stable_s": s, "unstable_p_times_one_minus_p": result["p"] * (1 - result["p"]),
            "jacobian": jacobian, "eigenvalues": eigenvalues,
            "numerical_rank": int(np.linalg.matrix_rank(jacobian)),
            "min_eigenvalue": float(eigenvalues[0]),
            "common_offset_jacobian_Linf": float(np.max(np.abs(jacobian @ np.ones(COUNT)))),
            "common_offset_forward_Linf": float(np.max(np.abs(shifted["p"] - result["p"]))),
            "leaf_permutation_forward_Linf": float(np.max(np.abs(permuted["p"][np.argsort(perm)] - result["p"]))),
            "vjp": vjp(result, g), "vjp_FD": fd,
            "vjp_FD_error_Linf": float(np.max(np.abs(vjp(result, g) - fd))),
            "losses": losses,
            "softcap": {"raw": raw, "z": capped, "derivative": cap_derivative,
                        "chain_gradient": chain_gradient, "fd_gradient": chain_fd,
                        "fd_error_Linf": float(np.max(np.abs(chain_gradient - chain_fd)))},
            "POT": pot_reference(z, mu, result)}


def source_inverse(leaves):
    leaves = np.asarray(leaves, dtype=np.float64)
    clipped = np.clip(leaves, EPSCLIP, 1 - EPSCLIP)
    logits = np.log(clipped) - np.log1p(-clipped)
    raw = CAP * np.arctanh(logits / CAP)
    z, derivative = softcap(raw)
    mu = float(np.mean(leaves))
    result = solve(z, mu)
    endpoints = (leaves == 0) | (leaves == 1)
    return {"source": leaves, "source_mu": mu, "clipped": clipped,
            "logits": logits, "raw": raw, "recapped_z": z,
            "softcap_derivative": derivative, "root": result,
            "cap_inverse_z_error_Linf": float(np.max(np.abs(z - logits))),
            "source_error_Linf": float(np.max(np.abs(result["p"] - leaves))),
            "endpoint_error_Linf": float(np.max(np.abs(result["p"][endpoints] - leaves[endpoints]))) if np.any(endpoints) else 0.,
            "mu_error": float(np.mean(result["p"]) - mu),
            "clipped_mu_minus_source_mu": float(np.mean(clipped) - mu),
            "scope": "synthetic inverse with explicit source logits; no model capacity claim"}


def invalid_qualification():
    cases = {"wrong_shape": (np.zeros(15), .5), "nan_z": (np.full(COUNT, np.nan), .5),
             "inf_z": (np.full(COUNT, np.inf), .5), "mu_negative": (np.zeros(COUNT), -.1),
             "mu_above_one": (np.zeros(COUNT), 1.1), "nan_mu": (np.zeros(COUNT), np.nan)}
    results = {}
    for name, (z, mu) in cases.items():
        try:
            solve(z, mu)
            results[name] = {"rejected": False}
        except ValueError as exc:
            results[name] = {"rejected": True, "message": str(exc)}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TMP_GPU_PROBES_DIR /
                        "k2_scene_capacity_20261230/field_scalar_reference_v1")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    inputs = freeze_inputs()
    frozen = {"identity": identity(), "inputs": clean(inputs)}
    input_path = output / "frozen_inputs.json"
    if input_path.exists():
        if json.loads(input_path.read_text(encoding="utf8")) != frozen:
            raise ValueError("Existing frozen inputs have a different identity")
    else:
        save(input_path, frozen)
    # All source vectors and parameters above are frozen before any alternative.
    save(output / "executed_entry_snapshot.py.json", reference(__file__))
    shutil.copyfile(__file__, output / "executed_entry_snapshot.py")
    input_ref = reference(input_path)
    resources = [guard(output, started)]
    rows = []
    for name, z in inputs["patterns"].items():
        for index, mu in enumerate(inputs["means"]):
            row = case_qualification(name, z, mu, inputs)
            path = output / f"case_{name}_{index}.json"
            save(path, {"frozen_inputs": input_ref, "result": row})
            rows.append(row)
            resources.append(guard(output, started))
    misplaced = case_qualification("misplaced_onehot_explicit", inputs["misplaced_onehot_logits"], 1 / 16, inputs)
    save(output / "misplaced_onehot_explicit.json", {"frozen_inputs": input_ref, "result": misplaced})
    rows.append(misplaced)
    inverses = {name: source_inverse(source) for name, source in inputs["sources"].items()}
    save(output / "source_inverse.json", {"frozen_inputs": input_ref, "cases": inverses})
    invalid = invalid_qualification()
    save(output / "invalid_inputs.json", {"frozen_inputs": input_ref, "cases": invalid})
    measured_pot = [row for row in rows if row["POT"]["status"] == "measured"]
    interior = [row for row in rows if row["root"]["branch"] != "exact_endpoint"]
    summary = {"frozen_inputs": input_ref, "case_count": len(rows),
               "max_root_mean_error": max(abs(row["mean_error"]) for row in rows),
               "max_root_relative_mean_error": max(abs(row["relative_mean_error"]) for row in rows),
               "minimum_J_eigenvalue": min(row["min_eigenvalue"] for row in rows),
               "max_common_offset_J_error": max(row["common_offset_jacobian_Linf"] for row in rows),
               "max_common_offset_forward_error": max(row["common_offset_forward_Linf"] for row in rows),
               "max_leaf_permutation_forward_error": max(row["leaf_permutation_forward_Linf"] for row in rows),
               "max_vjp_FD_error": max(row["vjp_FD_error_Linf"] for row in rows),
               "max_BCE_FD_error": max(loss["fd_error_Linf"] for row in interior for loss in row["losses"].values()),
               "max_softcap_FD_error": max(row["softcap"]["fd_error_Linf"] for row in rows),
               "POT_measured": len(measured_pot),
               "POT_failed": [row["name"] for row in rows if row["POT"]["status"] != "measured"],
               "POT_not_converged": [{"pattern": row["name"], "mu": row["mu"],
                                       "column_error": row["POT"]["column_error_L2"],
                                       "p_error": row["POT"]["p_vs_root_Linf"]}
                                      for row in measured_pot if not row["POT"]["converged_at_registered_threshold"]],
               "POT_max_p_error": max(row["POT"]["p_vs_root_Linf"] for row in measured_pot),
               "source_inverse_max_error": max(row["source_error_Linf"] for row in inverses.values()),
               "source_inverse_max_mu_error": max(abs(row["mu_error"]) for row in inverses.values()),
               "all_invalid_rejected": all(row["rejected"] for row in invalid.values()),
               "resources": resources + [guard(output, started)],
               "limitations": ["Continuous implicit derivatives are compared with F64 finite differences only.",
                               "POT convergence is the actual absolute stopping rule, with relative columns separately saved.",
                               "Endpoint inverse clipping changes nonconstant 0/1 source leaves.",
                               "No production F32/fixed-step solver, trained model, physical quality or compression result."]}
    save(output / "summary.json", summary)
    print(json.dumps(clean({key: value for key, value in summary.items() if key != "resources"}), sort_keys=True))
    print(json.dumps({"summary": reference(output / "summary.json"), "resource": guard(output, started)}))


if __name__ == "__main__":
    main()
