"""Registered stage-B original-control and independent spatial arithmetic."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import types

import numpy as np
import scipy
import torch
from torch import nn
from threadpoolctl import threadpool_info

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from oegproc.bc_tail import gpu_lock
from oegproc.paths import TMP_GPU_PROBES_DIR
from g_dataset import reference, rss_bytes
from joint_train import json_write
from spatial_model import SpatialG, PROTOCOL, UPSTREAM, values_to_groups
import spatial_numpy as independent
import spatial_ranges
import spatial_ranges_torch

GIB = 2**30
BASE = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
STARTED = time.monotonic()
SELECTION = BASE / "field_scalar_qualification_v4/frozen_inputs.json"
SELECTION_SHA = "d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9"


def compare(a, b):
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    if isinstance(b, torch.Tensor):
        b = b.detach().cpu().numpy()
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError("Shape or finite comparison failure")
    return {"max_abs": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
            "bit_mismatches": int(np.count_nonzero(a.astype(np.float32).view(np.uint32) != b.astype(np.float32).view(np.uint32))),
            "elements": int(a.size),
            "candidate_sha256": hashlib.sha256(a.astype(np.float32).tobytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(b.astype(np.float32).tobytes()).hexdigest()}


def configure():
    torch.set_num_threads(2)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def guard(output, device):
    data = {"RSS_B": rss_bytes(), "free_disk_B": shutil.disk_usage(output).free,
            "output_B": sum(path.stat().st_size for path in output.rglob("*") if path.is_file()),
            "process_seconds": time.monotonic() - STARTED}
    if data["process_seconds"] > 170:
        raise TimeoutError("Stage-B170s internal transaction boundary")
    if device.type == "cuda":
        data.update(gpu_peak_allocated_B=torch.cuda.max_memory_allocated(),
                    gpu_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(data["gpu_peak_allocated_B"], data["gpu_peak_reserved_B"]) > 5 * GIB:
            raise MemoryError("Stage-B5GiB boundary")
    if data["RSS_B"] > 3 * GIB or data["free_disk_B"] < 40 * GIB or data["output_B"] > 64 * 2**20:
        raise MemoryError("Stage-B CPU/disk boundary")
    return data


def original_class():
    source = (UPSTREAM / "network.py").read_text(encoding="utf-8")
    selected = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "NetG")
    namespace = {"torch": torch, "nn": nn, "norma": nn.BatchNorm2d, "opt": types.SimpleNamespace(nBlocks=0)}
    exec(compile(ast.get_source_segment(source, selected), str(UPSTREAM / "network.py"), "exec"), namespace)
    return namespace["NetG"]


def copied_control(model, device):
    original = original_class()(80, 4, 30, nc=9).to(device).double().eval()
    old_convs = [layer for layer in original.G if isinstance(layer, nn.Conv2d)]
    old_bns = [layer for layer in original.G if isinstance(layer, nn.BatchNorm2d)]
    with torch.no_grad():
        for index, conv in enumerate(old_convs):
            adapted = model.blocks[index][1]
            conv.weight.copy_(adapted.weight[:, :conv.in_channels])
            conv.bias.copy_(adapted.bias)
            adapted.weight[:, conv.in_channels:].zero_()
        for index, bn in enumerate(old_bns):
            bn.load_state_dict(model.blocks[index][2].state_dict())
    rng = np.random.default_rng(20261230)
    latent = torch.from_numpy(rng.uniform(-1, 1, (1, 30, 12, 12)).astype(np.float32)).to(device).double()
    conditions = [torch.zeros(1, 10, 12 * 2**i, 12 * 2**i, device=device, dtype=torch.float64) for i in range(4)]
    original_layers = []
    with torch.no_grad():
        value = latent
        for layer in original.G:
            value = layer(value)
            if isinstance(layer, (nn.ReLU, nn.Tanh)):
                original_layers.append(value.clone())
        adapted, observed = model.forward_full(latent, conditions, return_layers=True)
    return {"layers": [compare(a, b) for a, b in zip(observed, original_layers)],
            "full192": compare(adapted, value),
            "crop128": compare(adapted[:, :, 32:160, 32:160], value[:, :, 32:160, 32:160])}


def synthetic(output, device):
    started = time.monotonic()
    torch.manual_seed(20261230)
    model = SpatialG().eval().to(device).double()
    untouched = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    control = copied_control(model, device)
    model.load_state_dict(untouched)
    rng = np.random.default_rng(20261230)
    latent = rng.uniform(-1, 1, (30, 12, 12)).astype(np.float32)
    root = rng.uniform(-.2, .2, (48, 48, 10)).astype(np.float32)
    conditions = independent.conditions_from_root(root)
    lt = torch.from_numpy(latent[None]).to(device).double().requires_grad_()
    ct = [torch.from_numpy(value[None]).to(device).double().requires_grad_() for value in conditions]
    actual, observed = model.forward_full(lt, ct, return_layers=True)
    expected, np_layers = independent.forward_full(model.numpy_layers(), latent, conditions, return_layers=True)
    layer_errors = [compare(a[0], b) for a, b in zip(observed, np_layers)]
    actual[:, :, 32:160, 32:160].square().mean().backward()
    gradients = {name: {"finite": bool(torch.isfinite(parameter.grad).all()),
                        "norm": float(parameter.grad.norm())}
                 for name, parameter in model.named_parameters()}
    repeated = independent.forward_full(model.numpy_layers(), latent, conditions)
    report = {"original_zero_condition_control": control, "layers": layer_errors,
              "Tanh_crop": compare(actual[0, :, 32:160, 32:160].float(), expected[:, 32:160, 32:160]),
              "NumPy_same_block_replay": compare(repeated, expected),
              "group_layout": compare(values_to_groups(actual[:, :, 32:160, 32:160])[0], independent.values_to_groups(expected[:, 32:160, 32:160])),
              "parameter_count": sum(value.numel() for value in model.parameters()),
              "parameter_B": sum(value.numel() * value.element_size() for value in model.parameters()),
              "buffer_B": sum(value.numel() * value.element_size() for value in model.buffers()),
              "gradients": gradients, "latent_grad_finite": bool(torch.isfinite(lt.grad).all()),
              "style20_grad_norm": float(lt.grad[:, :20].norm()),
              "condition_gradients": [{"finite": bool(torch.isfinite(value.grad).all()), "norm": float(value.grad.norm())} for value in ct],
              "seconds": time.monotonic() - started, "resource": guard(output, device)}
    # Preserve a reproducible initial common state once, no source tensors.
    path = output / "initial_state.pt"
    if not path.exists():
        torch.save({key: value.float() if value.is_floating_point() else value for key, value in untouched.items()}, path)
    report["initial_state"] = reference(path)
    return report


def source_owner(reader, model, f32_model, material, device, seeds, style, selected):
    started = time.monotonic()
    row_source = reader.materials[material]
    if row_source["source_sha"] != selected["source_sha"]:
        raise ValueError("Frozen source selection identity changed")
    prepared = independent.prepare_inputs(reader, material, *selected["tile_xy"], seeds)
    mask, native = prepared["constants"]
    if prepared["constant_only"]:
        heads = np.zeros((1024, 16, 9), np.float32)
        values, unused = spatial_ranges.decode(heads, prepared["root10"], prepared["ranges"], mask, native)
        native_unorm = native.copy()
        native_unorm[3:5] = (native_unorm[3:5] + 1) * np.float32(.5)
        exact = bool(mask.all() and np.all(values.view(np.uint32) == np.broadcast_to(native_unorm, values.shape).copy().view(np.uint32)))
        return {"material": material, "owner": int(reader.materials[material]["owner"]),
                "route": "CONST-native-exact-no-network", "constant_fields": int(mask.sum()),
                "constant_exact": exact, "seconds": time.monotonic() - started}
    latent = np.concatenate((np.broadcast_to(style[:, None, None], (20, 12, 12)), prepared["noise"]), axis=0)
    conditions = prepared["conditions"]
    lt = torch.from_numpy(latent[None].copy()).to(device).double()
    ct = [torch.from_numpy(value[None]).to(device).double() for value in conditions]
    actual, observed = model.forward_full(lt, ct, return_layers=True)
    expected, np_layers = independent.forward_full(model.numpy_layers(), latent, conditions, return_layers=True)
    heads = values_to_groups(actual[:, :, 32:160, 32:160].float())[0]
    roots = torch.from_numpy(prepared["root10"]).to(device)
    values, diag = spatial_ranges_torch.decode(heads, roots, prepared["ranges"],
                                              torch.from_numpy(mask).to(device), torch.from_numpy(native).to(device))
    nv, nd = spatial_ranges.decode(independent.values_to_groups(expected[:, 32:160, 32:160]),
                                   prepared["root10"], prepared["ranges"], mask, native)
    np_same_head, unused = spatial_ranges.decode(heads.detach().cpu().numpy(),
                                                prepared["root10"], prepared["ranges"], mask, native)
    tensor_same_np_head, unused = spatial_ranges_torch.decode(
        torch.from_numpy(independent.values_to_groups(expected[:, 32:160, 32:160]).copy()).to(device),
        roots, prepared["ranges"], torch.from_numpy(mask).to(device), torch.from_numpy(native).to(device))
    with torch.no_grad():
        f32_head = values_to_groups(f32_model(lt.float(), [item.float() for item in ct]))[0]
        f32_values, unused = spatial_ranges_torch.decode(f32_head, roots, prepared["ranges"],
            torch.from_numpy(mask).to(device), torch.from_numpy(native).to(device))
    values.square().mean().backward()
    finite = all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
    linear = diag["linear_scalars"].detach().cpu().numpy()
    unit = diag["unit_scalars"].detach().cpu().numpy()
    native_unorm = native.copy()
    native_unorm[3:5] = (native_unorm[3:5] + 1) * np.float32(.5)
    constant_exact = bool(np.all(nv[..., mask].view(np.uint32) == np.broadcast_to(native_unorm[mask], nv[..., mask].shape).copy().view(np.uint32)))
    row = {"material": material, "owner": int(reader.materials[material]["owner"]),
           "source_sha": reader.materials[material]["source_sha"], "tile_xy": selected["tile_xy"],
           "layers": [compare(a[0], b) for a, b in zip(observed, np_layers)],
           "native9": compare(values, nv), "Tanh_crop": compare(heads, independent.values_to_groups(expected[:, 32:160, 32:160])),
           "native_per_channel_max": np.max(np.abs(values.detach().cpu().numpy().astype(np.float64) - nv.astype(np.float64)), axis=(0, 1)).tolist(),
           "same_Torch_head_decode_only": compare(values, np_same_head),
           "same_NumPy_head_decode_only": compare(tensor_same_np_head, nv),
           "different_head_same_NumPy_decode": compare(np_same_head, nv),
           "different_head_same_Torch_decode": compare(values, tensor_same_np_head),
           "F32_eval_to_F64_reference_native": compare(f32_values, nv),
           "F32_eval_to_F64_Tanh": compare(f32_head, heads),
           "constant_exact": constant_exact, "finite_parameter_gradients": finite,
           "unit_DC_max_abs": float(np.max(np.abs(unit.mean(1) - prepared["root10"][:, 3:]))),
           "physical_DC_max_abs": float(np.max(np.abs(linear.mean(1) - (prepared["ranges"][0] + np.diff(prepared["ranges"], axis=0)[0] * prepared["root10"][:, 3:])))),
           "normal_lambda_min": float(diag["lambda"].detach().min()),
           "read_receipt": prepared["read_receipt"], "seconds": time.monotonic() - started}
    model.zero_grad(set_to_none=True)
    return row


def windows(reader, model, material, device, seeds, style):
    """Independently recalculate canonical blocks for overlapping queries."""
    started = time.monotonic()
    native_shape = reader.materials[material]["native_shape"]
    layers = model.numpy_layers()
    native_errors = []
    blocks_evaluated = 0
    def block(tx, ty):
        nonlocal blocks_evaluated
        prepared = independent.prepare_inputs(reader, material, tx, ty, seeds)
        latent = np.concatenate((np.broadcast_to(style[:, None, None], (20, 12, 12)), prepared["noise"]), axis=0)
        output = independent.forward(layers, latent, prepared["conditions"])
        mask, native = prepared["constants"]
        values, unused = spatial_ranges.decode(independent.values_to_groups(output), prepared["root10"], prepared["ranges"], mask, native)
        # Torch sees the exact same canonical B=1 shape for every call.
        with torch.no_grad():
            tensor = model(torch.from_numpy(latent[None].copy()).to(device).double(),
                           [torch.from_numpy(item[None]).to(device).double() for item in prepared["conditions"]])
            reference_value, unused = spatial_ranges_torch.decode(values_to_groups(tensor.float())[0],
                torch.from_numpy(prepared["root10"]).to(device), prepared["ranges"],
                torch.from_numpy(mask).to(device), torch.from_numpy(native).to(device))
        native_errors.append(compare(values, reference_value)["max_abs"])
        blocks_evaluated += 1
        return independent.groups_to_chw(values)
    first, first_receipt = independent.query_window(block, -17, -9, 288, 288, native_shape)
    second, second_receipt = independent.query_window(block, 239, -9, 288, 288, native_shape)
    halo = compare(first[:, :, 256:], second[:, :, :32])
    # Negative/wrapped rectangle independently recomputes a subset of first.
    periodic, periodic_receipt = independent.query_window(block, native_shape[1] - 17, native_shape[0] - 9, 48, 32, native_shape)
    period = compare(periodic, first[:, :32, :48])
    # All16 native upsample phases are assembled from canonical blocks.
    # The arithmetic block replay above covers their evaluations. This small
    # index-only probe independently checks the assembler for every phase.
    def coordinate_block(tx, ty):
        yy, xx = np.mgrid[128 * ty:128 * ty + 128, 128 * tx:128 * tx + 128]
        result = np.zeros((9, 128, 128), np.float32)
        result[0], result[1] = xx, yy
        return result
    phases = []
    for phase in range(16):
        x, y = -17 + phase, -9 + (7 * phase) % 16
        output, receipt = independent.query_window(coordinate_block, x, y, 48, 32, native_shape)
        yy, xx = np.mgrid[y:y + 32, x:x + 48]
        exact = bool(np.array_equal(output[0], xx % native_shape[1]) and np.array_equal(output[1], yy % native_shape[0]))
        phases.append({"phase": phase, "coordinate_assembly_exact": exact, "receipt": receipt})
    return {"material": material, "negative_first": first_receipt, "adjacent": second_receipt,
            "Halo32": halo, "periodic_rectangle": period, "periodic_receipt": periodic_receipt,
            "all16phase_coordinate_assembly": phases, "actual_network_blocks_evaluated": blocks_evaluated,
            "max_block_native_Torch_NumPy": max(native_errors), "seconds": time.monotonic() - started,
            "qualification_pass": halo["bit_mismatches"] == 0 and period["bit_mismatches"] == 0
                and all(row["coordinate_assembly_exact"] for row in phases) and max(native_errors) <= 2e-6}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--materials", type=int, nargs="*")
    parser.add_argument("--windows", action="store_true")
    parser.add_argument("--output", type=Path, default=BASE / "spatial_model_qualification_v4_f64")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source_name in ("spatial_model.py", "spatial_numpy.py", "spatial_model_qualification.py"):
        destination = args.output / source_name
        source_path = HERE / source_name
        if destination.exists() and destination.read_bytes() != source_path.read_bytes():
            raise ValueError("Qualification source changed inside one output identity")
        if not destination.exists():
            shutil.copyfile(source_path, destination)
    os.environ["TORCH_HOME"] = str(args.output / "torch_cache")
    os.environ["PYTORCH_KERNEL_CACHE_PATH"] = str(args.output / "kernel_cache")
    configure()
    device = torch.device(args.device)
    report = {"protocol": PROTOCOL, "arithmetic_protocol": independent.ARITHMETIC_PROTOCOL,
              "arithmetic": "Paid F32 parameters/input exactly promoted F64, Torch original .double and SciPy dgemm, one Tanh-F32 rounding before existing physical interface",
              "code": reference(__file__),
              "model_code": reference(HERE / "spatial_model.py"), "numpy_code": reference(independent.__file__),
              "upstream_manifest": reference(UPSTREAM / "manifest.json"),
              "torch": torch.__version__, "scipy": scipy.__version__, "numpy": np.__version__,
              "threadpools": threadpool_info(),
              "flags": {"cudnn_enabled": torch.backends.cudnn.enabled, "global_precision": torch.backends.fp32_precision,
                        "matmul_precision": torch.backends.cuda.matmul.fp32_precision, "cudnn_precision": torch.backends.cudnn.fp32_precision,
                        "conv_precision": torch.backends.cudnn.conv.fp32_precision, "torch_threads": torch.get_num_threads()},
              "device": args.device, "no_optimizer_or_fitting": True}
    def run():
        guard(args.output, device)
        report["synthetic"] = synthetic(args.output, device)
        if args.source is not None:
            from spatial_conditions import Reader
            reader = Reader(args.source, verify_files=False)
            report["conditions_manifest"] = reference(args.source)
            if reference(SELECTION)["sha256"] != SELECTION_SHA:
                raise ValueError("Frozen source58 selection changed")
            report["selection"] = reference(SELECTION)
            selected = {int(row["owner"]): row for row in json.loads(SELECTION.read_bytes())["selection"]}
            torch.manual_seed(20261230)
            model = SpatialG().eval().to(device).double()
            f32_model = copy.deepcopy(model).float()
            rng = np.random.default_rng(20261230)
            style = rng.uniform(-1, 1, 20).astype(np.float32)
            seeds = rng.integers(0, 2**32, 10, dtype=np.uint32)
            if args.materials:
                materials = args.materials
            else:
                materials = sorted({int(row["owner"]) for row in reader.materials.values()})
            rows = []
            for material in materials:
                owner = int(reader.materials[material]["owner"])
                row = source_owner(reader, model, f32_model, material, device, seeds, style, selected[owner])
                rows.append(row)
                json_write(args.output / (args.device + "_source_" + str(material) + ".json"), row)
                print(json.dumps({"material": material, "seconds": row["seconds"], "native_max_abs": row.get("native9", {}).get("max_abs")}), flush=True)
                guard(args.output, device)
            if not args.materials:
                aliases = []
                for material, binding in reader.materials.items():
                    owner = int(binding["owner"])
                    if int(material) == owner:
                        continue
                    first = independent.prepare_inputs(reader, owner, *selected[owner]["tile_xy"], seeds)
                    second = independent.prepare_inputs(reader, material, *selected[owner]["tile_xy"], seeds)
                    exact = binding["source_sha"] == reader.materials[owner]["source_sha"]
                    for name in ("noise", "root10", "ranges"):
                        exact = exact and np.array_equal(first[name], second[name])
                    exact = exact and all(np.array_equal(a, b) for a, b in zip(first["conditions"], second["conditions"]))
                    exact = exact and all(np.array_equal(a, b) for a, b in zip(first["constants"], second["constants"]))
                    aliases.append({"material": int(material), "owner": owner, "source_sha": binding["source_sha"],
                                    "all_paid_inputs_exact": bool(exact)})
                report["aliases"] = aliases
                report["bindings_covered"] = len(rows) + len(aliases)
            if args.windows:
                report["windows"] = windows(reader, model, 215, device, seeds, style)
            reader.close()
            report["source_rows"] = rows
        report["resource"] = guard(args.output, device)
        report["numeric_qualification_pass"] = (report["synthetic"]["Tanh_crop"]["max_abs"] <= 2e-6
            and report["synthetic"]["NumPy_same_block_replay"]["bit_mismatches"] == 0
            and all(row.get("native9", {}).get("max_abs", 0) <= 2e-6 and row.get("constant_exact", True)
                    and row.get("finite_parameter_gradients", True) for row in report.get("source_rows", []))
            and report.get("windows", {}).get("qualification_pass", True))
        report["numeric_qualification_pass"] = report["numeric_qualification_pass"] and all(row["all_paid_inputs_exact"] for row in report.get("aliases", []))
        json_write(args.output / (args.device + "_report.json"), report)
        print(json.dumps({"output": str(args.output), "pass": report["numeric_qualification_pass"], "synthetic_seconds": report["synthetic"]["seconds"]}), flush=True)
    if device.type == "cuda":
        with gpu_lock("oegproc-stageB-model-qualification", timeout_sec=5):
            free, total = torch.cuda.mem_get_info()
            if free < 5 * GIB:
                raise MemoryError("Qualification requires5GiB free")
            torch.cuda.set_per_process_memory_fraction(min(5 * GIB / total, 1.))
            run()
    else:
        run()


if __name__ == "__main__":
    main()
