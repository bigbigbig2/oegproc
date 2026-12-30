"""Forward, independent geometry, gradient and chunk qualification for joint G."""
from __future__ import annotations

import os

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_variable] = "2"

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from g_dataset import reference, rss_bytes, write
from joint_model import JointG, PROTOCOL, decode_head, features_numpy
import joint_numpy
import stereographic_joint
import centroid_tree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.bc_tail import gpu_lock
from oegproc.paths import TMP_GPU_PROBES_DIR


def constants(owner):
    from joint_constants import parse_packet
    packet = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230/joint_constants_v1/bundle/constants.bin"
    parsed = parse_packet(packet)
    item = next(row for row in parsed["owners"] if row["owner"] == owner)
    mask = np.zeros(9, dtype=bool)
    values = np.zeros(9, dtype=np.float32)
    for field in item["fields"]:
        mask[field["channel"]] = True
        values[field["channel"]] = field["value"]
    return mask, values


def qualify(output, gpu=False):
    started = time.monotonic()
    output = Path(output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR) or output.exists():
        raise ValueError("Use a new permitted artifact output directory")
    if shutil.disk_usage(ROOT).free < 40 * 2**30:
        raise RuntimeError("Insufficient disk reserve")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(20261230)
    head = rng.normal(size=(32, 137)).astype(np.float32)
    roots = rng.uniform(.1, .9, (32, 10)).astype(np.float32)
    roots[:, :2] = rng.uniform(-.3, .3, (32, 2))
    roots[:, 2] = rng.uniform(.05, .5, 32)
    roots[:4, :3] = [[0, 0, 0], [.3, .4, 0], [0, 0, 1], [0, 0, .0001]]
    numpy_output, numpy_diag = joint_numpy.decode_head(head, roots)
    tensor_head = torch.tensor(head, requires_grad=True)
    torch_output, torch_diag = decode_head(tensor_head, torch.from_numpy(roots))
    maximum = float(np.max(np.abs(torch_output.detach().numpy() - numpy_output)))
    independent_normal_error = 0.
    independent_scalar_error = 0.
    for index in range(len(head)):
        normal = stereographic_joint.decode(roots[index, :2], roots[index, 2],
                                            head[index, :32].reshape(16, 2), dtype=np.float32)
        scalar = centroid_tree.decode_scalars({"root": roots[index, 3:].astype(np.float64),
                    "split_parameters": np.tanh(head[index, 32:]).reshape(15, 7).astype(np.float64)})
        independent_normal_error = max(independent_normal_error, float(np.max(
            np.abs(normal["normals"] - numpy_diag["normal_XYZ"][index]))))
        independent_scalar_error = max(independent_scalar_error, float(np.max(
            np.abs(scalar - numpy_diag["linear_scalars"][index]))))
    target = torch.tensor(rng.uniform(0, 1, numpy_output.shape), dtype=torch.float32)
    (torch_output - target).square().mean().backward()
    if not bool(torch.isfinite(tensor_head.grad).all()):
        raise ValueError("Joint decoder produced nonfinite gradients")
    if maximum > 2.e-6 or independent_normal_error > 2.e-6 or independent_scalar_error > 2.e-6:
        raise ValueError("Joint arithmetic differs from independent references")
    # Positive sigma/constant shape is an error in both implementations.
    rejected = []
    for name, operation in (("numpy_positive_sigma_constant_q",
             lambda: joint_numpy.decode_head(np.zeros((1, 137), np.float32), roots[4:5])),
             ("torch_positive_sigma_constant_q",
             lambda: decode_head(torch.zeros(1, 137), torch.from_numpy(roots[4:5])))):
        try:
            operation()
        except ValueError:
            rejected.append(name)
        else:
            raise ValueError("Degenerate positive-sigma shape was accepted")
    model = JointG().eval()
    parameter_count = sum(value.numel() for value in model.parameters())
    if parameter_count != 296841:
        raise ValueError("Unexpected shared architecture")
    features = rng.normal(size=(2051, 250)).astype(np.float32)
    layers = model.numpy_layers()
    full = joint_numpy.forward_head(layers, features)
    chunked = np.concatenate([joint_numpy.forward_head(layers, part) for part in np.array_split(features, 13)])
    selected = joint_numpy.forward_head(layers, features[[0, 1, 17, 1023, 1024, 2050]])
    if not np.array_equal(full, chunked) or not np.array_equal(selected, full[[0, 1, 17, 1023, 1024, 2050]]):
        raise ValueError("Source-free dense arithmetic depends on chunk or row position")
    with torch.no_grad():
        original_head = model.forward_head(torch.from_numpy(features)).numpy()
    mlp_error = float(np.max(np.abs(original_head - full)))
    if mlp_error > 2.e-6:
        raise ValueError("Independent dense adapter differs from original MLP")
    rows = []
    device = torch.device("cuda" if gpu else "cpu")
    lock = gpu_lock("k2-joint-model-qualification") if gpu else nullcontext()
    with lock:
        model.to(device).train()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        for owner in (5, 215):
            witness = TMP_GPU_PROBES_DIR / f"k2_scene_capacity_20261230/joint_source_all_v1/inverse_witness_{owner:03d}.npz"
            with np.load(witness) as archive:
                paid_roots = archive["root10"].copy()
            mask, values = constants(owner)
            conditions = paid_roots.reshape(32, 32, 10)
            context = np.stack([np.roll(conditions, (-dy, -dx), axis=(0, 1))
                                for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=2).reshape(1024, 90)
            noise = rng.uniform(0, 1, (1024, 8, 3, 4)).astype(np.float32)
            feature_array = features_numpy(rng.uniform(-1, 1, 64).astype(np.float32), noise, context)
            feature_tensor = torch.tensor(feature_array, device=device)
            feature_tensor.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            candidate, diagnostics = model(feature_tensor, torch.tensor(paid_roots, device=device),
                                            torch.tensor(mask, device=device), torch.tensor(values, device=device))
            diagnostics["head"].retain_grad()
            source_target = torch.tensor(rng.uniform(0, 1, candidate.shape), device=device, dtype=torch.float32)
            loss = (candidate - source_target).square().mean()
            loss.backward()
            gradients_finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                                   for parameter in model.parameters())
            if not gradients_finite or not bool(torch.isfinite(feature_tensor.grad).all()):
                raise ValueError("Shared native joint path has nonfinite gradients")
            independent_head = joint_numpy.forward_head(model.numpy_layers(), feature_array)
            independent, independent_diag = joint_numpy.decode_head(independent_head, paid_roots, mask, values)
            difference = float(np.max(np.abs(candidate.detach().cpu().numpy() - independent)))
            if difference > 3.e-5:
                raise ValueError("Full native joint Torch/NumPy difference exceeded point qualification allowance")
            native = joint_numpy.network_to_native(independent)
            if not np.array_equal(native[..., mask], np.broadcast_to(values[mask], native[..., mask].shape)):
                raise ValueError("Paid native constants were altered")
            head_gradient = diagnostics["head"].grad
            rows.append({"owner": owner, "groups": 1024, "witness": reference(witness),
                         "maximum_network9_Torch_NumPy_difference": difference,
                         "constant_native_fields_exact": True, "all_gradients_finite": gradients_finite,
                         "normal32_head_gradient_norm": float(head_gradient[:, :32].norm()),
                         "scalar105_head_gradient_norm": float(head_gradient[:, 32:].norm()),
                         "minimum_lambda": float(independent_diag["lambda"].min()),
                         "lambda_mean": float(independent_diag["lambda"].mean()),
                         "positive_source_sigma_groups": int(np.count_nonzero(paid_roots[:, 2] > 0))})
        if gpu:
            torch.cuda.synchronize()
    report = {"format": "OEG_JOINT_MODEL_QUALIFICATION_V1", "protocol_commit": PROTOCOL,
              "status": "PASS_ARITHMETIC_GRADIENT_CHUNK_ONLY",
              "device": str(device), "parameter_count": parameter_count,
              "head_Torch_NumPy_maximum": mlp_error, "decoder_Torch_NumPy_maximum": maximum,
              "independent_geometry_maximum": independent_normal_error,
              "independent_scalar_maximum": independent_scalar_error,
              "constant_normal_root_gradients_finite": True, "degenerate_rejections": rejected,
              "chunk_and_row_position_bit_exact": True, "rows": rows,
              "code": {name: reference(Path(__file__).parent / name) for name in
                       ("joint_model.py", "joint_numpy.py", "joint_model_qualification.py")},
              "GPU_peak_allocated_B": torch.cuda.max_memory_allocated() if gpu else 0,
              "sampled_RSS_B": rss_bytes(), "seconds": time.monotonic() - started,
              "visual_review": "NOT_REVIEWED", "source_fitting": False}
    write(output / "qualification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    result = qualify(args.output, args.gpu)
    print(json.dumps({"status": result["status"], "seconds": result["seconds"],
                      "report": reference(args.output / "qualification.json")}))
