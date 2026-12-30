"""Synthetic qualification of the selected original Neural Texture Noise2D."""
from __future__ import annotations

import argparse
import ctypes
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR

OUTPUT = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230/noise_qualification"
for variable, child in (("PYTORCH_KERNEL_CACHE_PATH", "torch_kernel_cache"),
                        ("CUDA_CACHE_PATH", "cuda_cache"),
                        ("TORCH_EXTENSIONS_DIR", "torch_extensions")):
    cache = OUTPUT / child
    cache.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(cache)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch
from oegproc.bc_tail import gpu_lock
from noise_reference import (UPSTREAM, bilinear_identity, device_code,
                             make_autograd_noise, make_device_operator, scalar_reference, sha, upstream_identity)


def write(name, value):
    (OUTPUT / name).write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def nvrtc_identity():
    libraries = []
    for path in (Path(torch.__file__).parent / "lib").glob("nvrtc64*.dll"):
        library = ctypes.WinDLL(str(path))
        major, minor = ctypes.c_int(), ctypes.c_int()
        status = library.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        libraries.append({"path": str(path), "sha256": sha(path),
                          "version": [major.value, minor.value], "status": status})
    return libraries


def main():
    started = time.monotonic()
    report = {"schema": "OEG_ORIGINAL_NEURALTEXTURE_NOISE2D_QUALIFICATION_V1",
              "protocol_commit": "5fb0ca8", "status": "RUNNING",
              "scope": "Synthetic selected-device forward/backward port; full author pipeline, 3D, training, PBR and WGSL untested",
              "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
              "numpy_version": np.__version__, "python_version": sys.version,
              "source_files": {path.name: sha(path) for path in (Path(__file__), Path(__file__).with_name("noise_reference.py"))},
              "upstream": upstream_identity(),
              "compatibility_edits": ["TensorAccessor to pointer-backed local scalar accessor and scalar functor launch",
                                      "Remove invalid restrict qualifier from scalar seed; retain scalar_t type",
                                      "Resolve NVRTC pow(int,int) ambiguity as pow(2.0,dim); dim=2 loop bound remains exactly four"],
              "cache_environment": {key: os.environ[key] for key in ("PYTORCH_KERNEL_CACHE_PATH", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR")},
              "results": []}
    write("qualification.json", report)
    code = device_code()
    (OUTPUT / "selected_original_noise2d.cuh").write_bytes(code.encode())
    report["adapted_device_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    try:
        with gpu_lock("oegproc-original-neuraltexture-noise2d-qualification", timeout_sec=5):
            if not torch.cuda.is_available():
                raise RuntimeError("Actual CUDA unavailable")
            total_memory = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, 1024**3 / total_memory))
            torch.cuda.reset_peak_memory_stats()
            report["device"] = torch.cuda.get_device_name(0)
            report["nvrtc_libraries"] = nvrtc_identity()
            operator = make_device_operator()

            def evaluate(points, dtype):
                if time.monotonic() - started > 170:
                    raise TimeoutError("Qualification elapsed-time limit")
                inputs = [torch.as_tensor(points[:, index], dtype=dtype, device="cuda") for index in range(3)]
                values = operator(*inputs)
                torch.cuda.synchronize()
                return np.stack([value.cpu().numpy() for value in values], axis=1)

            axes = [-4096.25, -11.1, -4.5, -1.0, -.5000001, -.5, -.4999999,
                    0.0, .4999999, .5, .5000001, 2.25, 4096.25]
            seeds = [0.0, .125, .5, .999999, -0.5, -0.1618033988749895]
            cases = np.asarray([[x, y, seed] for x in axes for y in axes for seed in seeds])
            generator = np.random.default_rng(20261230)
            random_cases = np.column_stack([generator.uniform(-16, 16, (128, 2)), generator.random(128)])
            cases = np.concatenate([cases, random_cases])
            np.save(OUTPUT / "synthetic_cases.npy", cases)
            typed_outputs = {}
            for tensor_type, array_type, label in ((torch.float32, np.float32, "f32"),
                                                   (torch.float64, np.float64, "f64")):
                phase_started = time.monotonic()
                values = evaluate(cases, tensor_type)
                repeat = evaluate(cases, tensor_type)
                reference = np.stack([scalar_reference(*point, dtype=array_type) for point in cases])
                np.savez(OUTPUT / f"scalar_{label}.npz", device=values, cpu=reference)
                difference = np.abs(values.astype(np.float64) - reference.astype(np.float64))
                worst = np.unravel_index(np.argmax(difference), difference.shape)
                row = {"dtype": label, "synthetic_cases": len(cases),
                       "repeat_bit_exact": bool(np.array_equal(values, repeat)),
                       "cpu_device_max_absolute_error_by_output": difference.max(axis=0).tolist(),
                       "worst_cpu_device_case": {"input": cases[worst[0]].tolist(),
                           "output_column": int(worst[1]), "device": values[worst[0]].tolist(),
                           "cpu": reference[worst[0]].tolist()},
                       "finite": bool(np.isfinite(values).all()),
                       "forward_coordinate_mutation_max": np.max(np.abs(values[:, 2:4] - cases[:, :2].astype(array_type)), axis=0).tolist()}
                typed_outputs[label] = values

                # Exactly representable quarter coordinates isolate interpolation
                # arithmetic from the deliberately transcendental source hash.
                positions = np.asarray([[x + fx, y + fy, .125]
                                        for x, y in ((-3, -2), (0, 1), (4, 5))
                                        for fx, fy in ((.25, .25), (.125, .25), (.25, .75), (.875, .625))])
                actual = evaluate(positions, tensor_type)
                corners = []
                for x, y, seed in positions:
                    low_x, low_y = np.floor([x - .5, y - .5])
                    corners.extend([[low_x + dx, low_y + dy, seed]
                                    for dy in (0, 1) for dx in (0, 1)])
                corner_hashes = evaluate(np.asarray(corners), tensor_type)[:, 0].reshape(-1, 4)
                ideal = np.stack([bilinear_identity(x, y, corner)
                                  for (x, y, _), corner in zip(positions, corner_hashes)])
                identity_error = np.max(np.abs(actual[:, [1, 4, 5]] - ideal), axis=0)
                epsilon = float(np.finfo(array_type).eps)
                # At most sixteen rounded bounded products/sums in the identity.
                row["bilinear_identity_max_error_value_dx_dy"] = identity_error.tolist()
                row["identity_absolute_roundoff_bound"] = 16 * epsilon
                row["forward_identity_pass"] = bool(identity_error[0] <= 16 * epsilon)
                row["gradient_identity_pass"] = bool(np.all(identity_error[1:] <= 16 * epsilon))
                row["bilinear_identity_pass"] = bool(np.all(identity_error <= 16 * epsilon))
                step = 1 / 1024 if label == "f32" else 1.0e-5
                fd_errors = []
                for axis in range(2):
                    plus, minus = positions.copy(), positions.copy()
                    plus[:, axis] += step
                    minus[:, axis] -= step
                    finite_difference = (evaluate(plus, tensor_type)[:, 1].astype(np.float64)
                                         - evaluate(minus, tensor_type)[:, 1].astype(np.float64)) / (2 * step)
                    fd_errors.append(float(np.max(np.abs(finite_difference - actual[:, 4 + axis]))))
                row["finite_difference_max_error_dx_dy"] = fd_errors
                row["finite_difference_roundoff_bound"] = 32 * epsilon / step
                row["finite_difference_pass"] = bool(max(fd_errors) <= 32 * epsilon / step)

                boundary = np.asarray([[x + .5, .25, .125] for x in (-3, -1, 0, 4)])
                at_boundary = evaluate(boundary, tensor_type)
                right = boundary.copy()
                right[:, 0] += step
                right_derivative = (evaluate(right, tensor_type)[:, 1].astype(np.float64)
                                    - at_boundary[:, 1].astype(np.float64)) / step
                row["half_integer_boundary_right_derivative_max_error"] = float(np.max(np.abs(right_derivative - at_boundary[:, 4])))
                row["boundary_convention"] = "Original floor chooses the right cell at x=n+.5; nearest derivative is zero away from its jumps"

                def lattice(x, y, periodic=False):
                    if periodic:
                        x, y = x % 59, y % 37
                    return np.column_stack([x.ravel() / 8 + .0625, y.ravel() / 8 + .0625,
                                            np.full(x.size, .125)])

                yy, xx = np.mgrid[-128:192, -96:224]
                whole = evaluate(lattice(xx, yy), tensor_type).reshape(320, 320, 6)
                window_errors = []
                for dy, dx in ((0, 0), (0, 32), (32, 0), (32, 32)):
                    page = evaluate(lattice(xx[dy:dy+288, dx:dx+288], yy[dy:dy+288, dx:dx+288]), tensor_type)
                    window_errors.append(float(np.max(np.abs(page.reshape(288, 288, 6) - whole[dy:dy+288, dx:dx+288]))))
                yy0, xx0 = np.mgrid[:37, :59]
                periodic_whole = evaluate(lattice(xx0, yy0), tensor_type).reshape(37, 59, 6)
                periodic_errors = []
                for x, y in ((-289, -17), (31, 53), (-3, -5)):
                    py, px = np.mgrid[y:y+288, x:x+288]
                    page = evaluate(lattice(px, py, periodic=True), tensor_type).reshape(288, 288, 6)
                    periodic_errors.append(float(np.max(np.abs(page - periodic_whole[py % 37, px % 59]))))
                row["global_288_window_max_error"] = max(window_errors)
                row["wrapped_lattice_288_window_max_error"] = max(periodic_errors)
                row["periodic_scope"] = "Explicit wrapped lattice addressing only; original noise is not a smooth periodic texture model"
                row["seconds"] = time.monotonic() - phase_started
                report["results"].append(row)
                write("qualification.json", report)
                print(json.dumps(row), flush=True)
            report["float32_float64_max_error_by_output"] = np.max(np.abs(typed_outputs["f32"].astype(np.float64) - typed_outputs["f64"]), axis=0).tolist()
            report["gpu_peak_allocated_B"] = torch.cuda.max_memory_allocated()
            report["gpu_peak_reserved_B"] = torch.cuda.max_memory_reserved()
            if report["gpu_peak_reserved_B"] >= 1024**3:
                raise RuntimeError("GPU allocation budget exceeded")
            passed = all(row["repeat_bit_exact"] and row["finite"]
                         and row["bilinear_identity_pass"] and row["finite_difference_pass"]
                         and row["global_288_window_max_error"] == 0
                         and row["wrapped_lattice_288_window_max_error"] == 0
                         for row in report["results"])
            forward_passed = all(row["repeat_bit_exact"] and row["finite"]
                                 and row["forward_identity_pass"]
                                 and row["global_288_window_max_error"] == 0
                                 and row["wrapped_lattice_288_window_max_error"] == 0
                                 for row in report["results"])
            report["selected_forward_pass"] = forward_passed
            report["status"] = ("SELECTED_DEVICE_OPERATOR_INTERNAL_CHECKS_PASS" if passed else
                                "SELECTED_FORWARD_PASS_GRADIENT_CHECK_FAILURE" if forward_passed else
                                "SELECTED_DEVICE_OPERATOR_CHECK_FAILURE")
            report["cross_backend_status"] = "CPU libm and CUDA transcendental hash differences reported, not certified C++/WGSL parity"
    except Exception as error:
        report["status"] = "QUALIFICATION_FAILED"
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["artifact_bytes_before_final_receipt"] = sum(path.stat().st_size for path in OUTPUT.rglob("*") if path.is_file())
        report["artifact_files"] = [{"path": str(path.relative_to(OUTPUT)), "bytes": path.stat().st_size, "sha256": sha(path)}
                                    for path in OUTPUT.rglob("*") if path.is_file() and path.name != "qualification.json"]
        write("qualification.json", report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"upstream", "artifact_files", "results"}}), flush=True)


def corrected_main():
    started = time.monotonic()
    original_report = OUTPUT / "qualification.json"
    report = {"schema": "OEG_CORRECTED_NEURALTEXTURE_NOISE2D_GRADIENT_V1",
              "protocol_commit": "fc85f8a", "status": "RUNNING",
              "original_report_sha256": sha(original_report),
              "original_verdict_preserved": json.loads(original_report.read_bytes())["status"],
              "upstream": upstream_identity(),
              "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
              "source_files": {path.name: sha(path) for path in (Path(__file__), Path(__file__).with_name("noise_reference.py"))},
              "derivation": {
                  "dx": "(v10-v00)*(1-fy)+(v11-v01)*fy",
                  "dy": "(v01-v00)*(1-fx)+(v11-v10)*fx",
                  "correction": "The product factor for other axis i uses coordinate i; replace only current_position[p] with current_position[i] in original d_weight loop"},
              "scope": "Synthetic corrected coordinate derivative and Torch chain only; no training, PBR, 3D or C++/WGSL certification",
              "results": []}
    original_code, corrected_code = device_code(False), device_code(True)
    difference = "".join(difflib.unified_diff(original_code.splitlines(keepends=True),
                                             corrected_code.splitlines(keepends=True),
                                             fromfile="selected_original_device", tofile="corrected_gradient_device"))
    (OUTPUT / "corrected_gradient.diff").write_bytes(difference.encode())
    (OUTPUT / "corrected_noise2d.cuh").write_bytes(corrected_code.encode())
    report.update(original_device_sha256=hashlib.sha256(original_code.encode()).hexdigest(),
                  corrected_device_sha256=hashlib.sha256(corrected_code.encode()).hexdigest(),
                  corrected_diff_sha256=hashlib.sha256(difference.encode()).hexdigest())
    cases = np.load(OUTPUT / "synthetic_cases.npy")
    report["synthetic_cases_sha256"] = sha(OUTPUT / "synthetic_cases.npy")
    try:
        with gpu_lock("oegproc-neuraltexture-corrected-gradient-qualification", timeout_sec=5):
            total_memory = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, 1024**3 / total_memory))
            torch.cuda.reset_peak_memory_stats()
            report["device"] = torch.cuda.get_device_name(0)
            report["nvrtc_libraries"] = nvrtc_identity()
            original = make_device_operator(False)
            corrected = make_device_operator(True)
            autograd_noise = make_autograd_noise(True)

            def evaluate(points, dtype, operator=corrected):
                if time.monotonic() - started > 110:
                    raise TimeoutError("Corrected qualification elapsed-time limit")
                tensors = [torch.as_tensor(points[:, axis], dtype=dtype, device="cuda") for axis in range(3)]
                result = operator(*tensors)
                torch.cuda.synchronize()
                return np.stack([value.cpu().numpy() for value in result], axis=1)

            def analytic(points, dtype, values):
                low = np.floor(values[:, 2:4].astype(np.float64) - .5)
                corner_points = np.stack([np.column_stack([low[:, 0] + dx, low[:, 1] + dy, points[:, 2]])
                                          for dy in (0, 1) for dx in (0, 1)], axis=1)
                hashes = evaluate(corner_points.reshape(-1, 3), dtype)[:, 0].reshape(-1, 4)
                identity = np.stack([bilinear_identity(float(value[2]), float(value[3]), corners)
                                     for value, corners in zip(values, hashes)])
                return identity, hashes

            for dtype, array_type, label in ((torch.float32, np.float32, "f32"),
                                             (torch.float64, np.float64, "f64")):
                old = evaluate(cases, dtype, original)
                result = evaluate(cases, dtype)
                repeated = evaluate(cases, dtype)
                identity, hashes = analytic(cases, dtype, result)
                gradient_error = np.abs(result[:, 4:6] - identity[:, 1:])
                epsilon = float(np.finfo(array_type).eps)
                # Coordinate add/subtract can perturb nonbinary inputs. Each
                # bilinear derivative is Lipschitz in the other fraction by 2.
                # Sixty-four unit-roundoff steps conservatively cover the
                # retained four-corner state updates and scalar accumulation.
                per_point_bound = 64 * epsilon * (1 + np.max(np.abs(result[:, 2:4]), axis=1))
                row = {"dtype": label, "synthetic_cases": len(cases),
                       "forward_and_post_state_original_bit_exact": bool(np.array_equal(old[:, :4], result[:, :4])),
                       "repeat_bit_exact": bool(np.array_equal(result, repeated)),
                       "all_cases_gradient_identity_max_error": gradient_error.max(axis=0).tolist(),
                       "all_cases_gradient_identity_roundoff_bound_pass": bool(np.all(gradient_error <= per_point_bound[:, None]))}
                strict = np.asarray([[x + fx, y + fy, seed]
                                     for x, y in ((-3, -2), (0, 1), (4, 5))
                                     for fx, fy in ((.125, .25), (.25, .75), (.875, .625))
                                     for seed in (0.0, .125, .5, .999999)])
                strict_result = evaluate(strict, dtype)
                strict_identity, _ = analytic(strict, dtype, strict_result)
                strict_error = np.max(np.abs(strict_result[:, 4:6] - strict_identity[:, 1:]), axis=0)
                row["strict_asymmetric_analytic_max_error"] = strict_error.tolist()
                row["strict_analytic_roundoff_bound"] = 16 * epsilon
                row["strict_asymmetric_analytic_pass"] = bool(np.all(strict_error <= 16 * epsilon))
                step = 1 / 1024 if label == "f32" else 1.0e-5
                finite_differences = []
                for axis in range(2):
                    plus, minus = strict.copy(), strict.copy()
                    plus[:, axis] += step
                    minus[:, axis] -= step
                    derivative = (evaluate(plus, dtype)[:, 1].astype(np.float64)
                                  - evaluate(minus, dtype)[:, 1].astype(np.float64)) / (2 * step)
                    finite_differences.append(float(np.max(np.abs(derivative - strict_result[:, 4 + axis]))))
                row["strict_finite_difference_max_error"] = finite_differences
                row["finite_difference_roundoff_bound"] = 32 * epsilon / step
                row["strict_finite_difference_pass"] = bool(max(finite_differences) <= 32 * epsilon / step)
                boundary = np.asarray([[x + .5, y + .25, .125] for x in (-3, 0, 4) for y in (-2, 1)])
                boundary_result = evaluate(boundary, dtype)
                boundary_right = boundary.copy()
                boundary_right[:, 0] += step
                right_derivative = (evaluate(boundary_right, dtype)[:, 1].astype(np.float64)
                                    - boundary_result[:, 1].astype(np.float64)) / step
                row["boundary_right_derivative_max_error"] = float(np.max(np.abs(right_derivative - boundary_result[:, 4])))
                row["boundary_right_derivative_pass"] = row["boundary_right_derivative_max_error"] <= 32 * epsilon / step
                counterexample = np.asarray([[0.0, .4999999, .125]])
                counter_result = evaluate(counterexample, dtype)
                counter_identity, counter_hashes = analytic(counterexample, dtype, counter_result)
                row["original_counterexample_corrected"] = {"device_gradient": counter_result[0, 4:6].tolist(),
                         "independent_gradient": counter_identity[0, 1:].tolist(),
                         "absolute_error": np.abs(counter_result[0, 4:6] - counter_identity[0, 1:]).tolist()}

                # Functional tensor-coordinates and affine-chain verification.
                inputs = np.asarray([[-.875, -.375], [.125, .25], [2.125, 1.875], [-1.25, 2.125]])
                points = torch.tensor(inputs, dtype=dtype, device="cuda", requires_grad=True)
                matrix = torch.tensor([[1.1, .2], [-.15, .9]], dtype=dtype, device="cuda", requires_grad=True)
                offset = torch.tensor([.07, -.11], dtype=dtype, device="cuda", requires_grad=True)
                coordinates = points @ matrix.T + offset
                coordinates.retain_grad()
                seed_tensor = torch.full((len(inputs),), .125, dtype=dtype, device="cuda")
                weights = torch.tensor([[.1, .25], [.2, -.5], [.3, .75], [.4, 1.0]], dtype=dtype, device="cuda")
                output = autograd_noise(coordinates, seed_tensor)
                (output * weights).sum().backward()
                query = np.column_stack([coordinates.detach().cpu().numpy(), np.full(len(inputs), .125)])
                chain_values = evaluate(query, dtype)
                chain_identity, _ = analytic(query, dtype, chain_values)
                expected_coordinates = chain_identity[:, 1:] * weights.detach().cpu().numpy()[:, 1:]
                expected_matrix = expected_coordinates.T @ points.detach().cpu().numpy()
                expected_offset = expected_coordinates.sum(axis=0)
                expected_points = expected_coordinates @ matrix.detach().cpu().numpy()
                errors = {"coordinates": float(np.max(np.abs(coordinates.grad.cpu().numpy() - expected_coordinates))),
                          "matrix": float(np.max(np.abs(matrix.grad.cpu().numpy() - expected_matrix))),
                          "offset": float(np.max(np.abs(offset.grad.cpu().numpy() - expected_offset))),
                          "input_points": float(np.max(np.abs(points.grad.cpu().numpy() - expected_points)))}
                row["torch_chain_max_error"] = errors
                row["torch_chain_roundoff_bound"] = 256 * epsilon
                row["torch_chain_pass"] = max(errors.values()) <= 256 * epsilon
                nearest_coordinates = coordinates.detach().clone().requires_grad_(True)
                autograd_noise(nearest_coordinates, seed_tensor)[:, 0].sum().backward()
                row["nearest_only_coordinate_gradient_max"] = float(nearest_coordinates.grad.abs().max().cpu())
                row["nearest_gradient_scope"] = "Zero almost everywhere; no classical derivative claimed at nearest-lattice jumps"

                # Independent source-free recomputation, including period wrap.
                yy, xx = np.mgrid[-128:192, -96:224]
                def lattice(x, y):
                    return np.column_stack([x.ravel() / 8 + .0625, y.ravel() / 8 + .0625, np.full(x.size, .125)])
                whole = evaluate(lattice(xx, yy), dtype).reshape(320, 320, 6)
                maximum_window = 0.0
                for dy, dx in ((0, 0), (32, 0), (0, 32), (32, 32)):
                    page = evaluate(lattice(xx[dy:dy+288, dx:dx+288], yy[dy:dy+288, dx:dx+288]), dtype).reshape(288, 288, 6)
                    maximum_window = max(maximum_window, float(np.max(np.abs(page - whole[dy:dy+288, dx:dx+288]))))
                py, px = np.mgrid[:37, :59]
                periodic = evaluate(lattice(px, py), dtype).reshape(37, 59, 6)
                maximum_wrapped = 0.0
                for x, y in ((-289, -17), (31, 53), (-3, -5)):
                    py, px = np.mgrid[y:y+288, x:x+288]
                    page = evaluate(lattice(px % 59, py % 37), dtype).reshape(288, 288, 6)
                    maximum_wrapped = max(maximum_wrapped, float(np.max(np.abs(page - periodic[py % 37, px % 59]))))
                row["global_288_window_max_error"] = maximum_window
                row["wrapped_lattice_288_window_max_error"] = maximum_wrapped
                np.savez(OUTPUT / f"corrected_{label}.npz", original=old, corrected=result,
                         independent_identity=identity, gpu_corner_hashes=hashes,
                         strict_cases=strict, strict_device=strict_result, strict_identity=strict_identity,
                         counterexample=counter_result, counterexample_identity=counter_identity, counterexample_gpu_hashes=counter_hashes)
                report["results"].append(row)
                write("corrected_report.json", report)
                print(json.dumps(row), flush=True)
            report["gpu_peak_allocated_B"] = torch.cuda.max_memory_allocated()
            report["gpu_peak_reserved_B"] = torch.cuda.max_memory_reserved()
            flags = ["forward_and_post_state_original_bit_exact", "repeat_bit_exact",
                     "all_cases_gradient_identity_roundoff_bound_pass", "strict_asymmetric_analytic_pass",
                     "strict_finite_difference_pass", "boundary_right_derivative_pass", "torch_chain_pass"]
            passed = all(all(row[flag] for flag in flags) and row["nearest_only_coordinate_gradient_max"] == 0
                         and row["global_288_window_max_error"] == 0
                         and row["wrapped_lattice_288_window_max_error"] == 0 for row in report["results"])
            if report["gpu_peak_reserved_B"] >= 1024**3:
                raise RuntimeError("GPU budget exceeded")
            report["status"] = "CORRECTED_SELECTED_GRADIENT_CHECKS_PASS" if passed else "CORRECTED_GRADIENT_CHECK_FAILURE"
            report["cross_backend_status"] = "Original hash retained; float/C++/WGSL equivalence remains unqualified"
    except Exception as error:
        report["status"] = "CORRECTED_QUALIFICATION_FAILED"
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["artifacts"] = [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}
                               for path in OUTPUT.glob("corrected*") if path.is_file() and path.name != "corrected_report.json"]
        write("corrected_report.json", report)
    print(json.dumps({"status": report["status"], "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected", action="store_true")
    arguments = parser.parse_args()
    corrected_main() if arguments.corrected else main()
