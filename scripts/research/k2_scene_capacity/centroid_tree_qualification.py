"""CPU mathematical qualification of the registered centroid construction."""
from __future__ import annotations

import os

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = "2"

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import centroid_tree as tree

PROTOCOL_COMMIT = "816f87c2f56d024c382d1533c170af413b764006"


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def peak_working_set():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak_rss", "rss", "peak_pool_paged", "pool_paged", "peak_pool_nonpaged",
             "pool_nonpaged", "pagefile", "peak_pagefile")]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    query.restype = ctypes.c_int
    if not query(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(value.peak_rss)


def independent_leaves(rng):
    """Directly sample the unit hemisphere, without using the tested decoder."""
    z = rng.uniform(.02, .98, 16)
    angle = rng.uniform(-np.pi, np.pi, 16)
    radial = np.sqrt(1 - z * z)
    return np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z))


def source_cases(rng, count):
    cases = [(f"independent_random_{i:04d}", independent_leaves(rng)) for i in range(count)]
    vertical = np.tile([0., 0., 1.], (16, 1))
    tilted = np.tile(np.ones(3) / np.sqrt(3), (16, 1))
    cases.extend((("vertical_constant", vertical), ("tilted_constant", tilted)))
    angle = np.arange(16) * (2 * np.pi / 16)
    for z in (tree.Z_MIN, tree.Z_MIN + 1.e-12, .999999999999):
        radial = np.sqrt(1 - z * z)
        cases.append((f"constant_z_{z:.16g}", np.column_stack((radial * np.cos(angle), radial * np.sin(angle), np.full(16, z)))))
    for axis in (0, 1):
        leaves = np.zeros((16, 3))
        leaves[:, axis] = np.tile([.8, -.8], 8)
        leaves[:, 2] = .6
        cases.append((f"anisotropic_axis_{axis}", leaves))
    near = np.tile([.3, .4, np.sqrt(.75)], (16, 1)) + rng.normal(0, 1.e-6, (16, 3))
    near /= np.linalg.norm(near, axis=1, keepdims=True)
    cases.append(("near_unit_mean", near))
    for exponent in range(2, 9):
        amplitude = 10. ** -exponent
        leaves = np.zeros((16, 3))
        leaves[:, 0] = np.tile([amplitude, -amplitude], 8)
        leaves[:, 2] = np.sqrt(1 - amplitude * amplitude)
        cases.append((f"symmetric_microtilt_1e-{exponent}", leaves))
    return cases


def true_means(leaves):
    """Independent original-leaf reductions for all aligned binary groups."""
    return np.concatenate([leaves.reshape(16 // width, width, 3).mean(axis=1)
                           for width in (16, 8, 4, 2)], axis=0)


def scalar_means(leaves):
    return np.concatenate([leaves.reshape(16 // width, width, 7).mean(axis=1)
                           for width in (16, 8, 4, 2)], axis=0)


def numerical_rank(parameters):
    base = np.concatenate((parameters["internal_delta"].ravel(), parameters["pair_angles"]))
    columns = []
    step = 1.e-6
    for column in range(29):
        outputs = []
        for sign in (-1, 1):
            changed = base.copy()
            changed[column] += sign * step
            local = dict(parameters)
            local["internal_delta"] = changed[:21].reshape(7, 3)
            local["pair_angles"] = changed[21:]
            outputs.append(tree.decode_normals(local).ravel())
        columns.append((outputs[1] - outputs[0]) / (2 * step))
    jacobian = np.column_stack(columns)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    threshold = singular_values[0] * 1.e-7
    return jacobian, singular_values, {"rank": int(np.count_nonzero(singular_values > threshold)),
                                    "finite_difference_step": step, "rank_threshold": float(threshold)}


def rejection_checks():
    tests = {
        "Q16_constant_normal_outside_ball": lambda: tree.validate_mean(np.floor(np.ones(3) / np.sqrt(3) * 65535 + .5) / 65535),
        "negative_z_mean": lambda: tree.validate_mean([0, 0, -.1]),
        "zero_mean_below_z_min": lambda: tree.validate_mean([0, 0, 0]),
        "nonfinite_proposal": lambda: tree.split_mean([0, 0, .5], [np.nan, 0, 0]),
        "nonunit_leaf": lambda: tree.encode_normals(np.tile([0, 0, .5], (16, 1))),
        "invalid_scalar": lambda: tree.encode_scalars(np.full((16, 7), 1.01)),
        "invalid_pair_sign": lambda: tree.leaf_pair([0, 0, .5], 0, 0),
    }
    result = {}
    for name, operation in tests.items():
        try:
            operation()
        except ValueError as error:
            result[name] = str(error)
        else:
            raise ValueError(f"Invalid input was accepted: {name}")
    return result


def precision_counterexamples(cases, parameter_rows):
    """Hold inverse details fixed and vary only stored parent precision."""
    rows = []
    saved = {}
    for index, (name, source) in enumerate(cases):
        if not name.startswith("symmetric_microtilt"):
            continue
        original = parameter_rows[index]
        root = original["root"]
        amplitude = abs(source[0, 0])
        row = {"name": name, "source_microtilt_amplitude": float(amplitude),
               "F64_root_C": float(1 - np.dot(root, root)),
               "true_leaf_pair_delta_squared": float(amplitude * amplitude),
               "independent_UNORM16_radius": float(np.floor(amplitude * 65535 + .5) / 65535)}
        roots = {"F64": root, "F32_XYZ": root.astype(np.float32).astype(np.float64),
                 "UNORM16_Z_exact_zero_XY": np.array([0., 0., np.floor(root[2] * 65535 + .5) / 65535])}
        for precision, candidate in roots.items():
            local = dict(original)
            local["root"] = candidate
            reconstructed = tree.decode_normals(local)
            row[precision] = {"root": candidate.tolist(), "C": float(1 - np.dot(candidate, candidate)),
                              "normal_inverse_max_abs": float(np.max(np.abs(reconstructed - source))),
                              "reconstructed_X_standard_deviation": float(reconstructed[:, 0].std())}
            saved[f"{name}_{precision}_root"] = candidate
            saved[f"{name}_{precision}_leaves"] = reconstructed
        rows.append(row)
    return rows, saved


def arbitrary_proposal_checks(rng, cases):
    rows = []
    for index in range(128):
        mean = np.mean(cases[index % len(cases)][1], axis=0)
        proposal = rng.normal(size=3) * 10. ** rng.uniform(-12, 12)
        children = tree.split_mean(mean, proposal)
        pair = tree.leaf_pair(mean, rng.uniform(-np.pi, np.pi),
                              int(rng.choice([-1, 1])), int(rng.choice([-1, 1])))
        if np.max(np.sum(children * children, axis=1)) > 1 + 2.e-12 or children[:, 2].min() < tree.Z_MIN - 2.e-12:
            raise ValueError("Arbitrary internal proposal escaped the feasible cap")
        if np.max(np.abs(np.sum(pair * pair, axis=1) - 1)) > 2.e-12 or pair[:, 2].min() < tree.Z_MIN - 2.e-12:
            raise ValueError("Arbitrary leaf direction escaped the feasible unit cap")
        rows.append(np.concatenate((mean, proposal, children.ravel(), pair.ravel())))
    # Explicit zero proposal, zero denominator at a unit parent, and huge
    # finite proposal exercise branches absent from generic inverse cases.
    for mean, proposal in (([0, 0, 1], [0, 0, 0]), ([0, 0, 1], [1, 0, 0]),
                           ([0, 0, .5], [1.e300, -1.e300, 1.e300]),
                           ([0, 0, .5], [1.7e308, -1.7e308, 1.7e308])):
        children = tree.split_mean(mean, proposal)
        if not np.isfinite(children).all() or np.max(np.sum(children * children, axis=1)) > 1 + 2.e-12:
            raise ValueError("Degenerate radial split failed")
    return np.asarray(rows)


def qualify(output, count=256):
    started = time.monotonic()
    output = Path(output).resolve()
    workspace = Path(__file__).resolve().parents[3]
    allowed = workspace / "artifacts/tmp_probes"
    if not output.is_relative_to(allowed):
        raise ValueError("Qualification output must stay in artifacts/tmp_probes")
    if shutil.disk_usage(workspace).free < 40 * 2**30:
        raise RuntimeError("Disk reserve is below 40 GiB")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261230)
    cases = source_cases(rng, count)
    source = np.stack([value for _, value in cases])
    scalar_source = rng.uniform(0, 1, (len(cases), 16, 7))
    scalar_source[-1, :, :] = np.tile(np.arange(16) % 2, (7, 1)).T
    scalar_source[-2, :, :] = 0
    scalar_source[-3, :, :] = 1
    np.savez(output / "independent_source_leaves.npz", normals=source, scalars=scalar_source)
    arrays = {}
    rows = []
    parameter_rows = []
    decoded_rows = []
    scalar_parameters = []
    scalar_decoded = []
    native_rows = []
    native_normals = []
    native_scalars = []
    for index, (name, leaves) in enumerate(cases):
        if time.monotonic() - started > 180 or peak_working_set() > 2**30:
            raise RuntimeError("Qualification time or RSS limit exceeded")
        parameters = tree.encode_normals(leaves)
        reconstructed = tree.decode_normals(parameters)
        bounded = tree.encode_scalars(scalar_source[index])
        reconstructed_scalars = tree.decode_scalars(bounded)
        native, normal32, scalar32 = tree.native9_roundtrip(reconstructed, reconstructed_scalars)
        row = {"name": name, "normal_inverse_max_abs": float(np.max(np.abs(reconstructed - leaves))),
               "all_binary_normal_aggregate_max_abs": float(np.max(np.abs(true_means(reconstructed) - true_means(leaves)))),
               "unit_squared_length_max_abs": float(np.max(np.abs(np.sum(reconstructed * reconstructed, axis=1) - 1))),
               "minimum_leaf_z": float(np.min(reconstructed[:, 2])),
               "scalar_inverse_max_abs": float(np.max(np.abs(reconstructed_scalars - scalar_source[index]))),
               "all_binary_scalar_aggregate_max_abs": float(np.max(np.abs(scalar_means(reconstructed_scalars) - scalar_means(scalar_source[index])))),
               "scalar_range": [float(reconstructed_scalars.min()), float(reconstructed_scalars.max())],
               "native9_F32_normal_root_drift": float(np.max(np.abs(normal32.mean(axis=0, dtype=np.float64) - reconstructed.mean(axis=0)))),
               "native9_F32_scalar_root_drift": float(np.max(np.abs(scalar32.mean(axis=0, dtype=np.float64) - reconstructed_scalars.mean(axis=0))))}
        if row["unit_squared_length_max_abs"] > 2.e-12 or row["minimum_leaf_z"] < tree.Z_MIN - 2.e-12:
            raise ValueError(f"Decoded normal geometry invalid for {name}: {row}")
        if name.startswith("independent_random") and row["normal_inverse_max_abs"] > 2.e-12:
            raise ValueError(f"Generic independent source inverse failed for {name}: {row}")
        if row["scalar_inverse_max_abs"] > 2.e-12:
            raise ValueError(f"Independent scalar inverse failed for {name}: {row}")
        rows.append(row)
        parameter_rows.append(parameters)
        decoded_rows.append(reconstructed)
        scalar_parameters.append(bounded["split_parameters"])
        scalar_decoded.append(reconstructed_scalars)
        native_rows.append(native)
        native_normals.append(normal32)
        native_scalars.append(scalar32)
    for key in ("root", "internal_delta", "pair_angles", "horizontal_sign", "pair_sign"):
        arrays[key] = np.stack([p[key] for p in parameter_rows])
    arrays.update(scalar_root=scalar_source.mean(axis=1), scalar_split_parameters=np.stack(scalar_parameters),
                  reconstructed_normals=np.stack(decoded_rows), reconstructed_scalars=np.stack(scalar_decoded),
                  native9_F32=np.stack(native_rows), native_normal_F32=np.stack(native_normals),
                  native_scalar_F32=np.stack(native_scalars),
                  source_binary_normal_means=np.stack([true_means(value) for value in source]),
                  reconstructed_binary_normal_means=np.stack([true_means(value) for value in decoded_rows]),
                  source_binary_scalar_means=np.stack([scalar_means(value) for value in scalar_source]),
                  reconstructed_binary_scalar_means=np.stack([scalar_means(value) for value in scalar_decoded]))
    jacobian, singular_values, rank = numerical_rank(parameter_rows[0])
    arrays["normal_29DOF_jacobian"] = jacobian
    arrays["normal_29DOF_singular_values"] = singular_values
    if rank["rank"] != 29:
        raise ValueError(f"Generic local parameter dimension is not 29: {rank}")
    rejected = rejection_checks()
    precision_rows, precision_arrays = precision_counterexamples(cases, parameter_rows)
    arrays.update(precision_arrays)
    arrays["arbitrary_proposal_records"] = arbitrary_proposal_checks(rng, cases)
    # The original two-direction witness gives all children the root Z and
    # a horizontal rank-one distribution, unlike these independent leaves.
    witness_root = source[0].mean(axis=0)
    horizontal = np.array([-witness_root[1], witness_root[0], 0.])
    horizontal /= np.linalg.norm(horizontal)
    witness = witness_root + np.tile([1., -1.], 8)[:, None] * np.sqrt(1 - np.dot(witness_root, witness_root)) * horizontal
    arrays["limited_two_direction_witness"] = witness
    np.savez(output / "inverse_and_reconstruction.npz", **arrays)
    protocol = subprocess.run(["git", "show", f"{PROTOCOL_COMMIT}:docs/research/20261230-k2-scene-capacity.md"],
                              cwd=workspace, capture_output=True, check=True).stdout
    files = {path.name: reference(path) for path in output.iterdir() if path.is_file()}
    total_bytes = sum(item["bytes"] for item in files.values())
    if total_bytes > 32 * 2**20:
        raise RuntimeError("Qualification evidence exceeds 32 MiB")
    report = {"status": "GENERIC_29DOF_INVERSE_QUALIFIED_BOUNDARY_ROUNDOFF_SEPARATE",
              "protocol": {"commit": PROTOCOL_COMMIT, "sha256": hashlib.sha256(protocol).hexdigest()},
              "z_min": tree.Z_MIN, "source": "Independent hemisphere samples and analytic adversarial clusters, no source assets or fitting",
              "clusters": len(cases), "normal_continuous_DOF_at_fixed_root": 29,
              "scalar_continuous_DOF_at_fixed_root": 15 * 7, "local_rank": rank,
              "degenerate_dimension": "At a unit root the triangle-equality constraint forces all unit leaves to that root, so the admissible normal cluster dimension is zero. At the Z-cap boundary and near-unit finite precision the generic 29-dimensional rank claim does not apply.",
              "rows": rows, "rejected_inputs": rejected,
              "stored_parent_precision_counterexamples": precision_rows,
              "precision_scope": "F32 XYZ casts all parent components. UNORM16 Z counterexample uses exact declared zero XY, isolating centroid-length information loss rather than asserting a final packet layout. Independent radius Q16 is measured only, not substituted into the registered formula.",
              "two_direction_witness": {"source_normal_z_standard_deviation": float(source[0, :, 2].std()),
                                         "witness_normal_z_standard_deviation": float(witness[:, 2].std()),
                                         "source_inverse_max_abs": rows[0]["normal_inverse_max_abs"]},
              "files": files, "artifact_bytes_before_report": total_bytes,
              "seconds": time.monotonic() - started, "OS_peak_working_set_B": peak_working_set(),
              "code": {"construction": reference(tree.__file__), "qualification": reference(__file__)},
              "scope": "F64 geometry and independent inverse samples only. Boundary cancellation and native9 F32 drift explicitly reported. No arbitrary-proposal optimality, training, codec-rate, GPU, physical Mip or visual claim."}
    (output / "qualification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-clusters", type=int, default=256)
    arguments = parser.parse_args()
    try:
        result = qualify(arguments.output, arguments.random_clusters)
    except Exception as error:
        if arguments.output.is_dir():
            (arguments.output / "failure.json").write_text(json.dumps({"error": repr(error),
                "construction": reference(tree.__file__), "qualification": reference(__file__)}), encoding="utf-8")
        raise
    print(json.dumps({"status": result["status"], "clusters": result["clusters"],
                      "seconds": result["seconds"], "rank": result["local_rank"]}))
