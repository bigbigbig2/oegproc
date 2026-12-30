"""Independent untrained shared-leaf model composition qualification.

Protocol 0008a89e. No optimizer, fitting, private view/image, Judge or DISTS
is used. Scalar mathematics reuses the frozen independent qualification.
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
import time

import numpy as np
import torch

from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes
from g_model import noise_features_numpy
from joint_conditions import Reader
from joint_constants import parse_packet
from joint_model import features_numpy
from joint_train import initialize_inputs
import field_model
import field_numpy
import field_scalar_qualification as scalar_qualification
import stereographic_joint
import joint_source

PROTOCOL = "0008a89e95accc652e17f385f4cc22085a04a0c8"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
SCALAR_FREEZE = WORK / "field_scalar_qualification_v4/frozen_inputs.json"
SCALAR_FREEZE_SHA = "d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9"
TOLERANCE = 2e-6
LEAF_OFFSETS = np.array([[x, y] for y in range(4) for x in range(4)], np.int64)


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def fingerprint(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def guard(output, started, gpu=False):
    result = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
              "artifact_B": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
              "free_disk_B": shutil.disk_usage(output).free}
    if result["elapsed_s"] > 300 or result["RSS_B"] > 3 * 2**30 or result["artifact_B"] > 32 * 2**20 or result["free_disk_B"] < 40 * 2**30:
        raise RuntimeError(f"Field model qualification resource bound {result}")
    if gpu:
        result.update(GPU_allocated_peak_B=torch.cuda.max_memory_allocated(),
                      GPU_reserved_peak_B=torch.cuda.max_memory_reserved())
        if max(result["GPU_allocated_peak_B"], result["GPU_reserved_peak_B"]) > 2 * 2**30:
            raise RuntimeError("Field model qualification GPU exceeds 2 GiB")
    return result


def fresh_model():
    torch.manual_seed(20261230)
    model = field_model.FieldG().eval()
    count = sum(value.numel() for value in model.parameters())
    if count != 283529:
        raise ValueError("Model differs from the frozen parameter count")
    return model


def freeze(output, model):
    scalar_ref = reference(SCALAR_FREEZE)
    if scalar_ref["sha256"] != SCALAR_FREEZE_SHA:
        raise ValueError("Independent scalar qualification identity changed")
    scalar = json.loads(SCALAR_FREEZE.read_bytes())
    for entry in scalar["code"].values():
        if reference(entry["path"])["sha256"] != entry["sha256"]:
            raise ValueError("Qualified scalar source changed")
    protocol = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                      cwd=REPO_ROOT, timeout=15)
    names = ["field_model.py", "field_numpy.py", "field_model_qualification.py",
             "joint_model.py", "joint_conditions.py", "g_model.py",
             "stable_noise.py", "stereographic_joint.py", "joint_train.py"]
    fixed = {"protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol).hexdigest()},
             "code": {name: reference(Path(__file__).parent / name) for name in names},
             "scalar_qualification": scalar_ref, "source_refs": scalar["source_refs"],
             "selection": scalar["selection"], "model_fingerprint": fingerprint(model),
             "fixtures": {"torch_seed": 20261230, "numpy_seed": 20270101,
                          "source_selector": joint_source.SELECTOR,
                          "source_native_tile": 128, "runtime_group_chunk": 256,
                          "alternative_chunk": 13, "synthetic_groups": 273,
                          "window_owners": [10, 215],
                          "windows": [[-9, 5, 288, 288], [127, -11, 288, 288]],
                          "tolerance_Torch_NumPy": TOLERANCE,
                          "CONST9_noise_fixture": "explicit zero noise only for all-nine-paid-constant composition test; runtime bypasses generator",
                          "model_state": "untrained original initialization, no optimizer"}}
    path = output / "frozen_inputs.json"
    fixed = scalar_qualification.old_reference.clean(fixed)
    if path.exists():
        if json.loads(path.read_bytes()) != fixed:
            raise ValueError("Frozen field-model qualification identity changed")
    else:
        scalar_qualification.save(path, fixed)
        for name in ("field_model.py", "field_numpy.py", "field_model_qualification.py"):
            shutil.copyfile(Path(__file__).parent / name, output / (name.removesuffix(".py") + "_snapshot.py"))
        torch.save(model.state_dict(), output / "untrained_state.pt")
    return fixed, reference(path)


def constants_by_owner():
    parsed = parse_packet(scalar_qualification.CONSTANTS)
    values = {}
    for row in parsed["owners"]:
        mask = np.zeros(9, dtype=bool)
        native = np.zeros(9, dtype=np.float32)
        for field in row["fields"]:
            mask[field["channel"]] = True
            native[field["channel"]] = field["value"]
        values[row["owner"]] = (mask, native)
    return values


def owner_inputs(fixed):
    # CONST10 has no runtime generator inputs. Its all-constant composition
    # test uses an explicit harmless fixture while all values are overridden.
    owners = [row["owner"] for row in fixed["selection"] if row["owner"] != 10]
    values = {owner: {key: item.numpy() for key, item in row.items()}
              for owner, row in initialize_inputs(owners).items()}
    values[10] = {"style": np.zeros(64, np.float32),
                  "matrices": np.tile(np.eye(2, dtype=np.int16), (8, 1, 1)) * 16,
                  "seeds": np.zeros((8, 3), np.int64)}
    return values


def prepare_groups(reader, material, shape, inputs, anchors, constant_route=False):
    paid = reader.query(material, anchors)
    if constant_route:
        # A full paid CONST9 route has no runtime G or noise dependency. Its
        # composition test uses an explicit fixture, without claiming that
        # the mature noise API supports this source's 64-pixel dimensions.
        anchor_noise = np.zeros((len(anchors), 8, 3, 4), np.float32)
        features = features_numpy(inputs["style"], anchor_noise, paid["context90"])
        return features, paid["root10"], np.zeros((len(anchors), 16, 96), np.float32), paid["read_receipt"]
    anchor_noise = noise_features_numpy(inputs, shape, anchors)
    features = features_numpy(inputs["style"], anchor_noise, paid["context90"])
    xy = (anchors[:, None] + LEAF_OFFSETS[None]).reshape(-1, 2)
    noise = noise_features_numpy(inputs, shape, xy)
    native_noise = np.concatenate((noise[..., :2].reshape(len(xy), 48),
                                   noise[..., 2:].reshape(len(xy), 48)), axis=1).reshape(-1, 16, 96)
    return features, paid["root10"], native_noise, paid["read_receipt"]


def numpy_forward(layers, features, roots, noise, mask=None, constants=None, chunk=256):
    values, heads, bodies = [], [], []
    for start in range(0, len(features), chunk):
        end = start + chunk
        raw, body = field_numpy.forward_head(layers, features[start:end], noise[start:end])
        output, unused = field_numpy.decode_head(raw, roots[start:end], mask, constants)
        values.append(output)
        heads.append(raw)
        bodies.append(body)
    return np.concatenate(values), np.concatenate(heads), np.concatenate(bodies)


def check_constants(values, mask, native):
    expected = native.copy()
    expected[3:5] = (expected[3:5] + 1) * .5
    return bool(np.array_equal(values[..., mask], np.broadcast_to(expected[mask], values[..., mask].shape)))


def synthetic_stage(output, fixed, frozen_ref, model, gpu=False):
    started = time.monotonic()
    device = "cuda" if gpu else "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(20270101)
    count = 273
    features = rng.normal(size=(count, 250)).astype(np.float32)
    noise = rng.normal(size=(count, 16, 96)).astype(np.float32)
    roots = rng.uniform(.1, .9, (count, 10)).astype(np.float32)
    roots[:, :2] = rng.uniform(-.2, .2, (count, 2))
    roots[:, 2] = rng.uniform(.001, .2, count)
    roots[:4, :3] = [[0, 0, 0], [.3, .4, 0], [0, 0, 1], [0, 0, .0001]]
    roots[4, 3:] = 0
    roots[5, 3:] = 1
    roots[6, 3:] = [0, 1, .5, 0, 1, .5, .25]
    layers = model.numpy_layers()
    np_value, np_raw, np_body = numpy_forward(layers, features, roots, noise)
    thirteen = numpy_forward(layers, features, roots, noise, chunk=13)
    chunk_equal = [bool(np.array_equal(a, b)) for a, b in zip((np_value, np_raw, np_body), thirteen)]
    indices = np.arange(count - 1, -1, -3)
    # Negative-stride views exercise an actual non-contiguous row input.
    noncontiguous = numpy_forward(layers, features[::-3], roots[::-3], noise[::-3], chunk=13)
    reordered_equal = [bool(np.array_equal(a[indices], b)) for a, b in zip((np_value, np_raw, np_body), noncontiguous)]
    model = model.to(device)
    model.zero_grad(set_to_none=True)
    feature_t = torch.tensor(features, device=device, requires_grad=True)
    noise_t = torch.tensor(noise, device=device, requires_grad=True)
    value_t, diag_t = model(feature_t, torch.tensor(roots, device=device), noise_t)
    # No source loss or optimizer is used in composition qualification.
    objective = value_t.square().mean()
    interior_logits = diag_t["scalar_logits"].transpose(1, 2)[diag_t["scalar_interior"]]
    if interior_logits.numel():
        objective = objective + .001 * interior_logits.square().mean()
    objective.backward()
    values = value_t.detach().cpu().numpy()
    maximum = float(np.max(np.abs(values - np_value)))
    raw_error = float(np.max(np.abs(diag_t["raw_leaf9"].detach().cpu().numpy() - np_raw)))
    body_error = float(np.max(np.abs(diag_t["body64"].detach().cpu().numpy() - np_body)))
    gradients_finite = bool(torch.isfinite(feature_t.grad).all() and torch.isfinite(noise_t.grad).all() and
                            all(value.grad is None or torch.isfinite(value.grad).all() for value in model.parameters()))
    geometry_error = 0.
    for index in range(8):
        independent = stereographic_joint.decode(roots[index, :2], roots[index, 2], np_raw[index, :, :2], dtype=np.float32)
        unused, diag = field_numpy.decode_head(np_raw[index:index + 1], roots[index:index + 1])
        geometry_error = max(geometry_error, float(np.max(np.abs(independent["normals"] - diag["normal_XYZ"][0]))))
    mask, native = constants_by_owner()[43]
    cnp, unused = field_numpy.decode_head(np_raw[:8], roots[:8], mask, native)
    ct, unused = field_model.decode_head(torch.tensor(np_raw[:8], device=device), torch.tensor(roots[:8], device=device),
                                         torch.tensor(mask, device=device), torch.tensor(native, device=device))
    constants_equal = check_constants(cnp, mask, native) and check_constants(ct.detach().cpu().numpy(), mask, native)
    rejected = []
    for implementation in ("numpy", "torch"):
        try:
            if implementation == "numpy":
                field_numpy.decode_head(np.zeros((1, 16, 9), np.float32), roots[7:8])
            else:
                field_model.decode_head(torch.zeros((1, 16, 9), device=device), torch.tensor(roots[7:8], device=device))
        except ValueError as exc:
            rejected.append({"implementation": implementation, "message": str(exc)})
    result = {"frozen_inputs": frozen_ref, "device": device, "parameter_count": sum(v.numel() for v in model.parameters()),
              "model_fingerprint_before": fixed["model_fingerprint"], "model_fingerprint_after": fingerprint(model),
              "output_error_Torch_NumPy": maximum, "raw_error_Torch_NumPy": raw_error,
              "body_error_Torch_NumPy": body_error, "independent_geometry_error": geometry_error,
              "numpy_chunk256_vs13_equal_values_raw_body": chunk_equal,
              "numpy_noncontiguous_rows_equal_values_raw_body": reordered_equal,
              "gradients_finite": gradients_finite, "native_constants_bit_exact": constants_equal,
              "positive_sigma_flat_shape_rejections": rejected,
              "source_free_fixture_SHA": {"features": array_sha(features), "leaf_noise": array_sha(noise), "roots": array_sha(roots)},
              "resources": guard(output, started, gpu)}
    stage = "gpu" if gpu else "cpu"
    scalar_qualification.save(output / (stage + "_summary.json"), result)
    if maximum > TOLERANCE or raw_error > TOLERANCE or body_error > TOLERANCE or geometry_error > TOLERANCE:
        raise ValueError("Model composition differs from frozen 2e-6 Torch/NumPy tolerance; actual failure preserved")
    if not all(chunk_equal + reordered_equal) or not gradients_finite or not constants_equal or len(rejected) != 2:
        raise ValueError("Model composition exactness/gradient/constant branch failure; evidence preserved")
    if fingerprint(model) != fixed["model_fingerprint"]:
        raise ValueError("Qualification changed model weights")
    print(json.dumps(scalar_qualification.old_reference.clean(result)))


def source_stage(output, fixed, frozen_ref, model, gpu=False, owners=None):
    started = time.monotonic()
    device = "cuda" if gpu else "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model = model.to(device)
    layers = model.numpy_layers()
    inputs = owner_inputs(fixed)
    constants = constants_by_owner()
    rows = []
    manifest = json.loads(scalar_qualification.DATASET.read_bytes())
    with closing(Reader(scalar_qualification.CONDITIONS, verify_files=False)) as paid:
        for selected in fixed["selection"]:
            owner = selected["owner"]
            if owners is not None and owner not in owners:
                continue
            stage = "gpu_source" if gpu else "source"
            path = output / f"{stage}_owner_{owner:03d}.json"
            if path.exists():
                row = json.loads(path.read_bytes())
                if row["frozen_inputs"] != frozen_ref:
                    raise ValueError("Source model resume identity changed")
                rows.append(row["result"])
                continue
            guard(output, started, gpu)
            owner_started = time.monotonic()
            with closing(NativeCacheReader(selected["cache"]["path"])) as cache:
                source = cache.tile(*selected["tile_xy"])
            source_root = joint_source.root_fields(source["values"]).reshape(-1, 10)
            yy, xx = np.mgrid[0:128:4, 0:128:4]
            anchors = np.column_stack((xx.ravel(), yy.ravel())).astype(np.int64) + np.array(selected["tile_xy"]) * 128
            members = [r for r in manifest["materials"] if r["owner"] == owner]
            member = members[0]
            mask, native = constants[owner]
            maximum = raw_error = body_error = logits_error = 0.
            native_constant_equal = True
            source_root_equal = True
            gradients_finite = True
            branch_counts = np.zeros(4, dtype=np.int64)
            max_entries = max_cold_bytes = 0
            output_hash = hashlib.sha256()
            raw_hash = hashlib.sha256()
            style = torch.tensor(inputs[owner]["style"], device=device, requires_grad=True)
            model.zero_grad(set_to_none=True)
            for begin in range(0, len(anchors), 256):
                features, roots, noise, receipt = prepare_groups(paid, member["material"], selected["native_shape"], inputs[owner], anchors[begin:begin + 256], constant_route=bool(mask.all()))
                source_root_equal &= bool(np.array_equal(roots, source_root[begin:begin + 256]))
                np_raw, np_body = field_numpy.forward_head(layers, features, noise)
                np_values, np_diag = field_numpy.decode_head(np_raw, roots, mask, native)
                feature_t = torch.tensor(features, device=device)
                # Connect the actual owner style to the same body feature input.
                feature_t = torch.cat((style[None].expand(len(features), -1), feature_t[:, 64:]), dim=1)
                torch_values, diag = model(feature_t, torch.tensor(roots, device=device), torch.tensor(noise, device=device),
                                           torch.tensor(mask, device=device), torch.tensor(native, device=device))
                torch_values_np = torch_values.detach().cpu().numpy()
                maximum = max(maximum, float(np.max(np.abs(torch_values_np - np_values))))
                raw_error = max(raw_error, float(np.max(np.abs(diag["raw_leaf9"].detach().cpu().numpy() - np_raw))))
                body_error = max(body_error, float(np.max(np.abs(diag["body64"].detach().cpu().numpy() - np_body))))
                logits_error = max(logits_error, float(np.max(np.abs(diag["scalar_logits"].detach().cpu().numpy() - np_diag["scalar_logits"]))))
                native_constant_equal &= check_constants(np_values, mask, native) and check_constants(torch_values_np, mask, native)
                objective = torch_values.square().mean()
                interior_logits = diag["scalar_logits"].transpose(1, 2)[diag["scalar_interior"]]
                if interior_logits.numel():
                    objective = objective + .001 * interior_logits.square().mean()
                objective.backward()
                branches = np_diag["scalar"]["branch"]
                branch_counts += np.bincount(branches.ravel(), minlength=4)
                max_entries = max(max_entries, receipt["actual_read_entries"])
                max_cold_bytes = max(max_cold_bytes, receipt["cold_total_B"])
                output_hash.update(np_values.tobytes())
                raw_hash.update(np_raw.tobytes())
            gradients_finite &= bool(torch.isfinite(style.grad).all() and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            row = {"owner": owner, "bindings": [r["material"] for r in members],
                   "source_sha": selected["source_sha"], "source_block_sha256": source["sha256"],
                   "tile_xy": selected["tile_xy"], "valid_extent": source["valid_extent"],
                   "groups_including_padding": len(anchors),
                   "output_error_Torch_NumPy": maximum, "raw_error_Torch_NumPy": raw_error,
                   "body_error_Torch_NumPy": body_error, "calibrated_logits_error_Torch_NumPy": logits_error,
                   "native_constants_bit_exact": native_constant_equal, "paid_roots_equal_source_reduction": source_root_equal,
                   "all_gradients_finite": gradients_finite, "style_gradient_norm": float(style.grad.norm().detach().cpu()),
                   "body_gradient_norm": float(torch.sqrt(sum((p.grad.square().sum() for p in model.body.parameters() if p.grad is not None), torch.zeros((), device=device))).detach().cpu()),
                   "head_gradient_norm": float(torch.sqrt(sum((p.grad.square().sum() for p in model.head.parameters() if p.grad is not None), torch.zeros((), device=device))).detach().cpu()),
                   "branch_counts": branch_counts, "maximum_paid_entries_per_chunk": max_entries,
                   "maximum_cold_bytes_per_chunk": max_cold_bytes,
                   "numpy_output_sha256": output_hash.hexdigest(), "numpy_raw_sha256": raw_hash.hexdigest(),
                   "owner_input_SHA": {key: array_sha(value) for key, value in inputs[owner].items()},
                   "full_constant_noise_fixture": bool(mask.all()),
                   "model_fingerprint": fingerprint(model), "seconds": time.monotonic() - owner_started}
            scalar_qualification.save(path, {"frozen_inputs": frozen_ref, "result": row})
            rows.append(row)
            if max(maximum, raw_error, body_error) > TOLERANCE or not native_constant_equal or not source_root_equal or not gradients_finite:
                raise ValueError(f"Actual source model qualification failure owner{owner}, original result preserved")
            guard(output, started, gpu)
    if fingerprint(model) != fixed["model_fingerprint"]:
        raise ValueError("Source qualification changed weights")
    result = {"frozen_inputs": frozen_ref, "owners": len(rows),
              "bindings": sorted(v for row in rows for v in row["bindings"]),
              "maximum_output_error": max(row["output_error_Torch_NumPy"] for row in rows),
              "maximum_raw_error": max(row["raw_error_Torch_NumPy"] for row in rows),
              "maximum_body_error": max(row["body_error_Torch_NumPy"] for row in rows),
              "maximum_logits_error": max(row["calibrated_logits_error_Torch_NumPy"] for row in rows),
              "all_constants_bit_exact": all(row["native_constants_bit_exact"] for row in rows),
              "all_gradients_finite": all(row["all_gradients_finite"] for row in rows),
              "all_paid_roots_equal_source": all(row["paid_roots_equal_source_reduction"] for row in rows),
              "weights_unchanged": fingerprint(model) == fixed["model_fingerprint"],
              "source_bytes_decompressed": len(rows) * 128 * 128 * 9 * 4,
              "resources": guard(output, started, gpu),
              "scope": "untrained actual shared FieldG forward/backward, selected source roots and paid constants, no optimizer or quality conclusion"}
    stage = "gpu_source" if gpu else "source"
    scalar_qualification.save(output / (stage + "_summary.json"), result)
    print(json.dumps(scalar_qualification.old_reference.clean(result)))


def window_values(layers, paid, material, shape, inputs, mask, native, window):
    x, y, width, height = window
    yy, xx = np.mgrid[y:y + height, x:x + width]
    xy = np.column_stack((xx.ravel(), yy.ravel())).astype(np.int64)
    wrapped = xy % [shape[1], shape[0]]
    anchors, inverse = np.unique((wrapped // 4) * 4, axis=0, return_inverse=True)
    generated = np.empty((len(anchors), 16, 9), np.float32)
    maximum_entries = maximum_noise_points = 0
    for start in range(0, len(anchors), 256):
        group = anchors[start:start + 256]
        features, roots, noise, receipt = prepare_groups(paid, material, shape, inputs, group, constant_route=bool(mask.all()))
        raw, unused = field_numpy.forward_head(layers, features, noise)
        value, unused = field_numpy.decode_head(raw, roots, mask, native)
        generated[start:start + len(group)] = value
        maximum_entries = max(maximum_entries, receipt["actual_read_entries"])
        maximum_noise_points = max(maximum_noise_points, len(group) * 16)
    leaf = (wrapped[:, 1] % 4) * 4 + wrapped[:, 0] % 4
    return generated[inverse, leaf].reshape(height, width, 9), {"unique_groups": len(anchors),
            "maximum_paid_entries": maximum_entries, "maximum_native_noise_points_at_once": maximum_noise_points}


def windows_stage(output, fixed, frozen_ref, model):
    started = time.monotonic()
    layers = model.numpy_layers()
    inputs = owner_inputs(fixed)
    constants = constants_by_owner()
    rows = []
    with closing(Reader(scalar_qualification.CONDITIONS, verify_files=False)) as paid:
        for owner in fixed["fixtures"]["window_owners"]:
            shape = next(row["native_shape"] for row in fixed["selection"] if row["owner"] == owner)
            material = next(key for key, row in paid.materials.items() if row["owner"] == owner)
            mask, native = constants[owner]
            windows = fixed["fixtures"]["windows"]
            outputs, receipts = [], []
            for window in windows:
                values, receipt = window_values(layers, paid, material, shape, inputs[owner], mask, native, window)
                outputs.append(values)
                receipts.append(receipt)
                guard(output, started)
            ax, ay, aw, ah = windows[0]
            bx, by, bw, bh = windows[1]
            x0, x1 = max(ax, bx), min(ax + aw, bx + bw)
            y0, y1 = max(ay, by), min(ay + ah, by + bh)
            left = outputs[0][y0 - ay:y1 - ay, x0 - ax:x1 - ax]
            right = outputs[1][y0 - by:y1 - by, x0 - bx:x1 - bx]
            row = {"owner": owner, "windows": windows, "receipts": receipts,
                   "overlap_shape": list(left.shape), "overlap_bit_exact": bool(np.array_equal(left, right)),
                   "overlap_max_error": float(np.max(np.abs(left - right))),
                   "output_SHA": [array_sha(value) for value in outputs]}
            rows.append(row)
            scalar_qualification.save(output / f"windows_owner_{owner:03d}.json", {"frozen_inputs": frozen_ref, "result": row})
            if not row["overlap_bit_exact"]:
                raise ValueError("Native 288 windows disagree in common pixels")
    result = {"frozen_inputs": frozen_ref, "rows": rows, "resources": guard(output, started),
              "scope": "untrained NumPy complete-group random access; no full288 noise field materialized"}
    scalar_qualification.save(output / "windows_summary.json", result)
    print(json.dumps(scalar_qualification.old_reference.clean(result)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("cpu", "gpu", "source", "gpu-source", "windows"), required=True)
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--output", type=Path, default=WORK / "field_model_qualification_v2")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = fresh_model()
    fixed, frozen_ref = freeze(output, model)
    if args.stage == "cpu":
        synthetic_stage(output, fixed, frozen_ref, model)
    elif args.stage == "source":
        source_stage(output, fixed, frozen_ref, model, owners=args.owners)
    elif args.stage == "windows":
        windows_stage(output, fixed, frozen_ref, model)
    else:
        with gpu_lock("k2-field-model-qualification"):
            if args.stage == "gpu":
                synthetic_stage(output, fixed, frozen_ref, model, gpu=True)
            else:
                source_stage(output, fixed, frozen_ref, model, gpu=True, owners=args.owners or [5, 43])


if __name__ == "__main__":
    main()
