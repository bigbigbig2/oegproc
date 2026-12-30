"""Bounded CPU source-inverse and boundary qualification, protocol45504d9."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import centroid_tree
from centroid_tree_qualification import peak_working_set, reference
import stereographic_joint as joint

PROTOCOL = "45504d9acace1d11b9670ebd358230d01d9dabc0"
ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIRECTORY = ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230/centroid_tree_qualification_v3"


def canonical_from_xy(xy):
    """Independent F64 canonical formula on explicitly F32 stored XY."""
    xy = np.asarray(xy, np.float32).astype(np.float64)
    nz = np.sqrt(np.maximum(1.e-8, 1 - np.sum(xy * xy, axis=1)))
    normals = np.column_stack((xy, nz))
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def sources():
    path = SOURCE_DIRECTORY / "independent_source_leaves.npz"
    if reference(path)["sha256"] != "f8ea19694e736577e12f186abcbcfa4de528661e8a9f9c729edc3bfa0d48975d":
        raise ValueError("Frozen independent source leaves changed")
    original = np.load(path, allow_pickle=False)["normals"]
    names = [row["name"] for row in json.loads((SOURCE_DIRECTORY / "qualification.json").read_bytes())["rows"]]
    cases = [(name, "original_271", value) for name, value in zip(names, original)]
    cases.extend(("canonical_" + name, "canonical_reachable", canonical_from_xy(value[:, :2]))
                 for name, value in zip(names, original))
    for background in (np.array([.3, .4, np.sqrt(.75)]), np.array([.8, 0., .6])):
        tangent = np.array([-background[1], background[0], 0.])
        tangent /= np.linalg.norm(tangent)
        for exponent in range(2, 9):
            angle = 10. ** -exponent
            leaves = np.cos(angle) * background + np.tile([1., -1.], 8)[:, None] * np.sin(angle) * tangent
            cases.append((f"tilted_{background[0]}_{exponent}", "tilted_microstructure", leaves))
    rng = np.random.default_rng(45504)
    for index in range(32):
        cases.append((f"canonical_rawXY_{index}", "canonical_reachable", canonical_from_xy(rng.uniform(-1, 1, (16, 2)))))
    for exponent in (2, 4, 6, 8):
        angle = 10. ** -exponent
        points = np.column_stack((np.full(16, np.cos(angle)), np.tile([1., -1.], 8) * np.sin(angle)))
        cases.append((f"closed_disk_tangent_{exponent}", "closed_disk_boundary", joint.p_to_normal(points)))
    return cases, reference(path)


def budget_collisions():
    rows = []
    arrays = {}
    z = 1.e-4
    sigma = np.float32(np.sqrt(1 - z * z))
    ring = {"z": z, "sigma_F32": float(sigma),
            "sigma_only_reconstructed_r_F32": float(np.sqrt(np.float32(1) - sigma * sigma)),
            "independent_r_F32": float(np.float32(z))}
    for epsilon in (0., 1.e-4, 1.e-6, 1.e-8):
        leaves = np.zeros((16, 3))
        leaves[:8, 0] = .3
        leaves[8:, 0] = -.3
        leaves[:, 1] = np.tile([epsilon, -epsilon], 8)
        leaves[:, 2] = np.sqrt(.91 - epsilon * epsilon)
        mean = leaves.mean(axis=0)
        radius = np.linalg.norm(mean)
        sigma = np.sqrt(np.mean(np.sum((leaves - mean) ** 2, axis=1)))
        state = np.asarray([*(mean / radius), radius, sigma], np.float32)
        delta = ((leaves[:8].mean(axis=0) - leaves[8:].mean(axis=0)) * .5).astype(np.float32)
        child_c = state[4] * state[4] - np.dot(delta, delta)
        centered = leaves[:8] - leaves[:8].mean(axis=0)
        rows.append({"epsilon": epsilon, "state5_and_delta_F32_hex": state.tobytes().hex() + delta.tobytes().hex(),
                     "subtracted_child_C_F32": float(child_c),
                     "source_centered_child_C": float(np.mean(np.sum(centered * centered, axis=1)))})
        arrays[f"source_epsilon_{epsilon}"] = leaves
        arrays[f"state_epsilon_{epsilon}"] = state
        arrays[f"delta_epsilon_{epsilon}"] = delta
    if len({row["state5_and_delta_F32_hex"] for row in rows}) != 1:
        raise ValueError("Registered F32 collision did not reproduce")
    return {"ring_4F32_endpoint_failure": ring, "five_F32_internal_collision": rows}, arrays


def rank_check(parameters):
    columns = []
    step = 1.e-6
    for index in range(32):
        plus = parameters["raw_q"].copy().ravel()
        minus = plus.copy()
        plus[index] += step
        minus[index] -= step
        a = joint.decode(parameters["mean"], parameters["sigma"], plus.reshape(16, 2))["normals"]
        b = joint.decode(parameters["mean"], parameters["sigma"], minus.reshape(16, 2))["normals"]
        columns.append(((a - b) / (2 * step)).ravel())
    jacobian = np.column_stack(columns)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    threshold = singular[0] * 1.e-7
    rank = int(np.count_nonzero(singular > threshold))
    if rank != 29:
        raise ValueError(f"Expected generic rank29, measured{rank}")
    return {"rank": rank, "step": step, "threshold": float(threshold)}, jacobian, singular


def malformed_checks():
    shape = np.tile([[1., 0.], [-1., 0.]], (8, 1))
    tests = {
        "disk_outside_mean": lambda: joint.decode([1.01, 0], .1, shape),
        "negative_sigma": lambda: joint.decode([0, 0], -.1, shape),
        "sigma_above_disk_RMS_max": lambda: joint.decode([0, 0], 1.1, shape),
        "constant_q_positive_sigma": lambda: joint.decode([0, 0], .1, np.ones((16, 2))),
        "zero_q_positive_sigma": lambda: joint.decode([0, 0], .1, np.zeros((16, 2))),
        "nonfinite_q": lambda: joint.decode([0, 0], .1, np.full((16, 2), np.nan)),
        "F32_unrepresentable_q": lambda: joint.decode([0, 0], .1, shape * 1.e300, np.float32),
    }
    rejected = {}
    for name, operation in tests.items():
        try:
            operation()
        except (ValueError, FloatingPointError) as error:
            rejected[name] = str(error)
        else:
            raise ValueError(f"Malformed input accepted: {name}")
    huge64 = joint.decode([0, 0], .1, shape * 1.e300)
    huge32 = joint.decode([0, 0], .1, shape * 1.e38, np.float32)
    constant = joint.decode([.2, .3], 0, np.ones((16, 2)))
    return {"rejected": rejected, "huge64_rms": float(huge64["actual_rms"]),
            "huge32_rms": float(huge32["actual_rms"]), "constant_sigma0_rms": float(constant["actual_rms"])}


def qualify(output):
    started = time.monotonic()
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/tmp_probes"):
        raise ValueError("Output must remain under artifacts/tmp_probes")
    if shutil.disk_usage(ROOT).free < 40 * 2**30:
        raise RuntimeError("Disk reserve below40GiB")
    output.mkdir(parents=True, exist_ok=False)
    cases, source_ref = sources()
    collision_report, collision_arrays = budget_collisions()
    np.savez(output / "registered_budget_counterexamples.npz", **collision_arrays)
    rows = []
    evidence = {"source_normals": np.stack([value for _, _, value in cases])}
    saved = {key: [] for key in ("mean", "sigma", "q", "points64", "normal64", "points32", "normal32",
                                       "native_direct", "native_new", "physical_direct", "physical_new")}
    first_parameters = None
    scalar = np.full((16, 7), .5)
    for name, domain, source in cases:
        if time.monotonic() - started > 180 or peak_working_set() > 2**30:
            raise RuntimeError("CPU qualification resource limit exceeded")
        parameters = joint.encode(source)
        if first_parameters is None:
            first_parameters = parameters
        decoded64 = joint.decode(parameters["mean"], parameters["sigma"], parameters["raw_q"])
        decoded32 = joint.decode(parameters["mean"], parameters["sigma"], parameters["raw_q"], np.float32)
        local32_parameters = joint.encode(source, np.float32)
        local32 = joint.decode(local32_parameters["mean"], local32_parameters["sigma"], local32_parameters["raw_q"], np.float32)
        native_direct, physical_direct, _ = centroid_tree.native9_roundtrip(source, scalar)
        native_new, physical_new, _ = centroid_tree.native9_roundtrip(decoded32["normals"], scalar)
        row = {"name": name, "domain": domain, "source_sigma_F64": float(parameters["sigma"]),
               "lambda_F64": float(decoded64["lambda"]), "lambda_F32": float(decoded32["lambda"]),
               "F64_inverse_XYZ_max_abs": float(np.max(np.abs(decoded64["normals"] - source))),
               "F32_inverse_XYZ_max_abs": float(np.max(np.abs(decoded32["normals"] - source))),
               "F32_source_reduction_inverse_XYZ_max_abs": float(np.max(np.abs(local32["normals"] - source))),
               "actual_output_RMS_F32": float(decoded32["actual_rms"]),
               "nominal_output_RMS_F32": float(decoded32["nominal_output_rms"]),
               "mean_p_drift_F32": float(np.max(np.abs(decoded32["points"].mean(axis=0, dtype=np.float64) - parameters["mean"]))),
               "unit_length_squared_error_F32": float(np.max(np.abs(np.sum(decoded32["normals"].astype(np.float64) ** 2, axis=1) - 1))),
               "minimum_Z_F32": float(decoded32["normals"][:, 2].min()),
               "direct_native_F32_XYZ_max_abs": float(np.max(np.abs(physical_direct - source))),
               "new_native_F32_XYZ_max_abs": float(np.max(np.abs(physical_new - source))),
               "new_minus_direct_native_XY_max_abs": float(np.max(np.abs(native_new[:, 3:5] - native_direct[:, 3:5]))),
               "new_minus_direct_native_XYZ_max_abs": float(np.max(np.abs(physical_new - physical_direct)))}
        if domain != "closed_disk_boundary" and row["F64_inverse_XYZ_max_abs"] > 2.e-12:
            raise ValueError(f"F64 source inverse failed: {row}")
        if domain == "canonical_reachable" and row["lambda_F32"] < .99999:
            raise ValueError(f"Actual canonical source was unexpectedly contracted: {row}")
        rows.append(row)
        for key, value in (("mean", parameters["mean"]), ("sigma", parameters["sigma"]), ("q", parameters["raw_q"]),
                           ("points64", decoded64["points"]), ("normal64", decoded64["normals"]),
                           ("points32", decoded32["points"]), ("normal32", decoded32["normals"]),
                           ("native_direct", native_direct), ("native_new", native_new),
                           ("physical_direct", physical_direct), ("physical_new", physical_new)):
            saved[key].append(value)
    evidence.update({key: np.stack(value) for key, value in saved.items()})
    rank, jacobian, singular = rank_check(first_parameters)
    evidence.update(jacobian_48x32=jacobian, singular_values=singular)
    np.savez(output / "all_source_inverses.npz", **evidence)
    malformed = malformed_checks()
    summaries = {}
    for domain in sorted({row["domain"] for row in rows}):
        group = [row for row in rows if row["domain"] == domain]
        summaries[domain] = {"count": len(group), "min_lambda_F32": min(row["lambda_F32"] for row in group),
                             **{key: max(row[key] for row in group) for key in
                                ("F64_inverse_XYZ_max_abs", "F32_inverse_XYZ_max_abs",
                                 "new_minus_direct_native_XY_max_abs", "new_minus_direct_native_XYZ_max_abs")}}
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT)
    files = {path.name: reference(path) for path in output.iterdir() if path.is_file()}
    if sum(item["bytes"] for item in files.values()) > 32 * 2**20:
        raise RuntimeError("Evidence exceeds32MiB")
    report = {"status": "CANONICAL_SOURCE_INVERSE_QUALIFIED_CLOSED_DISK_COUNTEREXAMPLE_RETAINED",
              "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
              "source": source_ref, "clusters": len(cases), "domains": summaries, "rows": rows,
              "generic_rank": rank, "budget_counterexamples": collision_report, "malformed_and_huge": malformed,
              "files": files, "seconds": time.monotonic() - started, "OS_peak_working_set_B": peak_working_set(),
              "code": {"construction": reference(joint.__file__), "qualification": reference(__file__),
                         "old_centroid": reference(centroid_tree.__file__)},
              "scope": "Synthetic independent/source-canonical geometry qualification only, explicit F32/native limitations and closed-disk failure. No fitting, GPU, codec-rate, images, private views, exact XYZ mean, or production Mip claim."}
    (output / "qualification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230/stereographic_joint_qualification_v1")
    arguments = parser.parse_args()
    try:
        result = qualify(arguments.output)
    except BaseException as error:
        if arguments.output.is_dir():
            (arguments.output / "failure.json").write_text(json.dumps({"error": repr(error),
                "code": reference(__file__), "construction": reference(joint.__file__)}), encoding="utf-8")
        raise
    print(json.dumps({"status": result["status"], "clusters": result["clusters"], "seconds": result["seconds"], "rank": result["generic_rank"]}))
