"""Freeze the fully paid common spatial model and normalized root bundle.

This offline writer reads an explicitly SHA-bound immutable checkpoint.
Published bundles contain only inference arrays, paid conditions, runtime
programs and attribution. Torch is used only to read the trusted checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR, SCENE_PAKS_DIR
from g_dataset import rss_bytes
from spatial_decode import SCHEMA, NATIVE_VARIANT, state_shapes, safe_file, write_atomic, sha

INITIAL_PROTOCOL = "767f9936102066fc32810add6bc61554c84e8e0b"
FINAL_PROTOCOL = "3ec2c9f610e78566d1ad123d3d356c494e8955de"
ARCHITECTURE = "24c4406448ee4f23d32ff64807668e1c57e5bb8c"
ARITHMETIC = "43d7e366630d38c1d06b39162143a01b251d5591"
INITIAL_SHA = "998baf446a38f48ed3ea6dbd422093eafc6252bb07506b702b5c9216652e1daa"
CONDITIONS_SHA = "6d6c4b1a8bb582e41df8948f604cfa13ff77ffab6644ff6b265950e25f690bf9"


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def protocol_reference(commit):
    content = subprocess.check_output(["git", "show", commit + ":docs/research/20261230-k2-scene-capacity.md"],
                                      cwd=ROOT, timeout=15)
    return {"commit": commit, "sha256": hashlib.sha256(content).hexdigest()}


def build(checkpoint_path, conditions_path, output, expected_checkpoint_sha256=None):
    import torch

    torch.set_num_threads(2)
    started = time.monotonic()
    checkpoint_path, conditions_path, output = map(lambda value: Path(value).resolve(),
                                                   (checkpoint_path, conditions_path, output))
    if checkpoint_path.name not in ("initial.pt", "frozen_step_8192.pt"):
        raise ValueError("Build only an explicitly frozen checkpoint, never live/previous state")
    expected_checkpoint_sha256 = expected_checkpoint_sha256 or (INITIAL_SHA if checkpoint_path.name == "initial.pt" else None)
    checkpoint_ref = reference(checkpoint_path)
    if expected_checkpoint_sha256 is None or checkpoint_ref["sha256"] != expected_checkpoint_sha256:
        raise ValueError("Immutable checkpoint SHA differs from requested identity")
    if not any(output.is_relative_to(root.resolve()) for root in (TMP_GPU_PROBES_DIR, SCENE_PAKS_DIR)):
        raise ValueError("Paid bundle output outside permitted artifacts")
    if (output / "manifest.json").exists():
        raise FileExistsError("Published paid bundles are immutable")
    conditions_ref = reference(conditions_path)
    if conditions_ref["sha256"] != CONDITIONS_SHA:
        raise ValueError("Expected the frozen complete normalized root bundle")
    conditions = json.loads(conditions_path.read_bytes())
    if conditions.get("format") != "OEG_SPATIAL_NORMALIZED_ROOT10_BUNDLE_V1" or not conditions.get("complete_cohort"):
        raise ValueError("Spatial model requires complete normalized conditions")
    materials = conditions["materials"]
    owners = {int(row["owner"]): row for row in conditions["owners"]}
    logical = sum(row["native_shape"][0] * row["native_shape"][1] for row in materials)
    if len(materials) != 60 or len(owners) != 58 or logical != 411045888:
        raise ValueError("Frozen60/58 cohort extents changed")
    constant = {owner for owner, row in owners.items() if row["route"] == "CONST10"}
    if constant != {10}:
        raise ValueError("Unexpected constant-only model routes")
    nonconstant = set(owners) - constant
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if reference(checkpoint_path) != checkpoint_ref:
        raise ValueError("Checkpoint changed while it was being read")
    if checkpoint.get("format") != "OEG_SPATIAL_COMMON_TRAINING_V1":
        raise ValueError("Unsupported common spatial training state")
    expected_step = 0 if checkpoint_path.name == "initial.pt" else 8192
    if checkpoint.get("step") != expected_step:
        raise ValueError("Immutable checkpoint step mismatch")
    active_protocol = INITIAL_PROTOCOL if expected_step == 0 else FINAL_PROTOCOL
    if checkpoint["protocol"].get("architecture") != protocol_reference(ARCHITECTURE):
        raise ValueError("Checkpoint architecture differs from frozen protocol")
    if checkpoint["protocol"].get("independent_reference") != protocol_reference(ARITHMETIC):
        raise ValueError("Checkpoint inference arithmetic differs from frozen protocol")
    if checkpoint["dataset_identity"]["conditions_manifest"] != conditions_ref:
        raise ValueError("Checkpoint uses different conditions or physical semantics")
    for name in ("spatial_model.py", "spatial_numpy.py", "spatial_conditions.py", "spatial_ranges.py",
                 "field_numpy.py", "field_scalar.py", "joint_conditions.py", "joint_constants.py", "stable_noise.py"):
        bound = checkpoint["code_identity"].get(name)
        if bound is None or reference(HERE / name) != bound:
            raise ValueError("Checkpoint-bound source changed " + name)
    state = checkpoint["model_state"]
    shapes = state_shapes()
    if set(state) != set(shapes):
        raise ValueError("Expected exactly one common four-stage model")
    arrays = {}
    for name, shape in shapes.items():
        value = array(state[name])
        dtype = np.int64 if name.endswith("num_batches_tracked") else np.float32
        if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Malformed shared Conv/BN tensor " + name)
        if name.endswith("running_var") and np.any(value < 0):
            raise ValueError("Negative common BatchNorm variance")
        arrays[name] = np.ascontiguousarray(value) if shape else value.copy()
    inputs = {int(owner): item for owner, item in checkpoint["owner_inputs"].items()}
    if set(inputs) != nonconstant:
        raise ValueError("Expected exactly57 ordinary paid owner inputs")
    for owner, item in sorted(inputs.items()):
        if set(item) != {"style", "seeds"}:
            raise ValueError("Owner neural weights or undeclared inputs are prohibited")
        style, seeds = array(item["style"]), array(item["seeds"])
        if style.shape != (20,) or style.dtype != np.float32 or not np.isfinite(style).all():
            raise ValueError("Invalid ordinary style20")
        if seeds.shape != (10,) or seeds.dtype.kind not in "iu" or np.any(seeds < 0) or np.any(seeds > 0xffffffff):
            raise ValueError("Invalid ten paid u32 seeds")
        arrays[f"owner/{owner}/style"] = np.ascontiguousarray(style, dtype="<f4")
        arrays[f"owner/{owner}/seeds"] = np.ascontiguousarray(seeds, dtype="<u4")
    reserve = conditions["actual_paid_bytes"] + 16 * 2**20
    output.parent.mkdir(parents=True, exist_ok=True)
    if reserve > 2**30 or shutil.disk_usage(output.parent).free - reserve < 40 * 2**30:
        raise RuntimeError("Paid build exceeds1GiB or40GiB reserve")
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    progress_path = output.parent / (output.name + "_build_receipt.json")
    def guard():
        resident = rss_bytes()
        if resident > 3 * 2**30 or time.monotonic() - started > 170:
            raise RuntimeError("Build3GiB/170s transaction boundary")
        if shutil.disk_usage(output).free < 40 * 2**30:
            raise RuntimeError("Build disk reserve reached")
    def copy(source, relative, role, expected=None):
        guard()
        source = Path(source)
        wanted = expected or reference(source)
        target = safe_file(output, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            actual = reference(target)
            if any(actual[key] != wanted[key] for key in ("sha256", "bytes")):
                raise ValueError("Existing partial-build file has a different identity")
        else:
            temporary = target.with_name(target.name + ".writing")
            shutil.copyfile(source, temporary)
            actual = reference(temporary)
            if any(actual[key] != wanted[key] for key in ("sha256", "bytes")):
                raise ValueError("Copied paid input differs from frozen bytes")
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            temporary.replace(target)
        files[relative] = {"sha256": wanted["sha256"], "bytes": wanted["bytes"], "role": role}
        write_atomic(progress_path, {"checkpoint": checkpoint_ref, "conditions": conditions_ref,
                                    "files_completed": len(files), "copied_unique_B": sum(row["bytes"] for row in files.values()),
                                    "last_file": relative, "seconds": time.monotonic() - started})
    for relative, item in conditions["files"].items():
        copy(safe_file(conditions_path.parent, relative), "conditions/" + relative, "paid_normalized_conditions", item)
    copy(conditions_path, "conditions/manifest.json", "paid_conditions_manifest", conditions_ref)
    for name in ("spatial_decode.py", "spatial_numpy.py", "stable_noise.py"):
        copy(HERE / name, "code/" + name, "paid_runtime_code")
    for folder in ("pcg3d", "famos"):
        for source in sorted((HERE / "upstream" / folder).iterdir()):
            if source.is_file():
                copy(source, f"code/upstream/{folder}/{source.name}", "algorithm_source_and_license")
    model_path = output / "model.npz"
    temporary = output / "model.writing.npz"
    np.savez(temporary, **arrays)
    with temporary.open("r+b") as stream:
        os.fsync(stream.fileno())
    if model_path.exists():
        if sha(model_path) != sha(temporary):
            raise ValueError("Existing model archive differs from bound frozen state")
        temporary.unlink()
    else:
        temporary.replace(model_path)
    files["model.npz"] = {"bytes": model_path.stat().st_size, "sha256": sha(model_path),
                            "role": "single_shared_Conv_BN_and57_paid_style_seed_inputs"}
    manifest = {"schema": SCHEMA, "native_variant": NATIVE_VARIANT, "decoder": "code/spatial_decode.py",
                "math": "code/spatial_numpy.py", "noise": "code/stable_noise.py",
                "scalar": "conditions/ranges/runtime/field_scalar.py", "field_math": "conditions/ranges/runtime/field_numpy.py",
                "joint_math": "conditions/ranges/runtime/joint_numpy.py", "constant_reader": "conditions/ranges/runtime/joint_constants.py",
                "range_reader": "conditions/ranges/runtime/spatial_ranges.py", "root_reader": "conditions/code/spatial_conditions.py",
                "root_base_reader": "conditions/code/joint_conditions.py", "conditions_manifest": "conditions/manifest.json",
                "ranges_manifest": "conditions/ranges/manifest.json", "constant_packet": "conditions/ranges/constants.bin",
                "model": "model.npz", "materials": materials, "files": files,
                "shared_model_instances": 1, "shared_parameters": 2001939, "shared_parameter_raw_B": 8007756,
                "shared_BN_buffer_raw_B": 4504, "owner_input_raw_B": 57 * 120,
                "architecture": {"style": 20, "noise": 10, "condition_channels": 10,
                                 "conv_in": [40, 330, 170, 90], "conv_out": [320, 160, 80, 9],
                                 "kernel": 5, "padding": 2, "BN_eps": 1e-5,
                                 "canonical_native": 128, "latent_side": 12, "canvas_side": 192, "crop": [32, 160]},
                "arithmetic": "StoredF32 -> exact F64 promotion -> SciPy dgemm fixed8rows -> F64BN/ReLU/Tanh -> F32 Tanh -> qualified physical interface",
                "cohort_logical_texels": logical, "logical_texels": logical, "cohort_materials": 60,
                "cohort_unique_owners": 58, "cohort_closed_groups": 19, "full_Bistro_encoded": False,
                "protocol": protocol_reference(active_protocol),
                "provenance": {"checkpoint": checkpoint_ref, "step": checkpoint["step"],
                               "training_protocol": checkpoint["protocol"], "training_code": checkpoint["code_identity"],
                               "dataset_identity": checkpoint["dataset_identity"], "loss_identity": checkpoint["loss_identity"]},
                "manifest_bytes": 0, "actual_paid_bytes": 0, "cohort_bpp": 0.,
                "scope": "Paid native M0 wide-capacity spatial research reference. Quality/rate/production require independent evidence."}
    for unused in range(32):
        raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        total = len(raw) + sum(item["bytes"] for item in files.values())
        bpp = 8 * total / logical
        if (len(raw), total, bpp) == (manifest["manifest_bytes"], manifest["actual_paid_bytes"], manifest["cohort_bpp"]):
            break
        manifest.update(manifest_bytes=len(raw), actual_paid_bytes=total, cohort_bpp=bpp)
    else:
        raise RuntimeError("Paid manifest byte accounting did not converge")
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != set(files) or total > 2**30:
        raise ValueError("Unexpected unbilled files or bundle size")
    guard()
    target = output / "manifest.json"
    temporary = output / "manifest.writing"
    with temporary.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(target)
    write_atomic(progress_path, {"status": "COMPLETE", "checkpoint": checkpoint_ref, "manifest": reference(target),
                                "actual_paid_bytes": total, "cohort_bpp": bpp, "seconds": time.monotonic() - started,
                                "RSS_B": rss_bytes()})
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--conditions-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-checkpoint-sha256")
    args = parser.parse_args()
    result = build(args.checkpoint, args.conditions_manifest, args.output, args.expected_checkpoint_sha256)
    print(json.dumps({key: result[key] for key in ("schema", "actual_paid_bytes", "cohort_bpp")}))
