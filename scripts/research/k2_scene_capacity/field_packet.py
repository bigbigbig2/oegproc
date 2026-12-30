"""Freeze a fully paid, source-free shared leaf field research bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR, SCENE_PAKS_DIR

PROTOCOL = "0008a89e95accc652e17f385f4cc22085a04a0c8"
FEATURE_ORDER = ["style64", "octave_seed_nearest_bilinear48", "octave_seed_dNativeXY48", "context90"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def state_shapes():
    shapes = {"body.first_conv.layer.weight": (256, 250, 1, 1),
              "body.first_conv.layer.bias": (256,)}
    for index in range(3):
        shapes[f"body.res_blocks.{index}.layer.weight"] = (256, 256, 1, 1)
        shapes[f"body.res_blocks.{index}.layer.bias"] = (256,)
    shapes.update({"body.last_conv.layer.weight": (64, 256, 1, 1),
                   "body.last_conv.layer.bias": (64,),
                   "head.first_conv.layer.weight": (32, 160, 1, 1),
                   "head.first_conv.layer.bias": (32,),
                   "head.last_conv.layer.weight": (9, 32, 1, 1),
                   "head.last_conv.layer.bias": (9,)})
    return shapes


def safe_path(directory, relative):
    result = (directory / relative).resolve()
    if Path(relative).is_absolute() or not result.is_relative_to(directory.resolve()):
        raise ValueError("Paid file escaped its declared bundle")
    return result


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def build(checkpoint_path, conditions_path, constants_path, output):
    import torch
    from joint_constants import parse_packet

    conditions_path, constants_path, output = (Path(item).resolve() for item in
                                              (conditions_path, constants_path, output))
    if not any(output.is_relative_to(directory.resolve()) for directory in (TMP_GPU_PROBES_DIR, SCENE_PAKS_DIR)):
        raise ValueError("Use an authorized artifact bundle directory")
    if output.exists():
        raise FileExistsError("Freeze each shared leaf field bundle in a new directory")
    conditions_ref, constants_ref = reference(conditions_path), reference(constants_path)
    conditions = json.loads(conditions_path.read_bytes())
    if conditions.get("format") != "OEG_JOINT_ROOT10_BUNDLE_V1" or not conditions.get("complete_cohort"):
        raise ValueError("Joint model requires the complete paid root10 cohort")
    materials = []
    for source in conditions["materials"]:
        row = dict(source)
        row["source_sha256"] = row.pop("source_sha")
        materials.append(row)
    owners = sorted({row["owner"] for row in materials})
    if len(materials) != 60 or len(owners) != 58:
        raise ValueError("The frozen cohort requires sixty bindings and fifty-eight owners")
    logical_texels = sum(row["native_shape"][0] * row["native_shape"][1] for row in materials)
    if logical_texels != 411045888:
        raise ValueError("Logical cohort denominator changed")
    parsed_constants = parse_packet(constants_path)
    if sorted(row["owner"] for row in parsed_constants["owners"]) != owners:
        raise ValueError("Constant owner directory differs from paid root10")
    const9 = {row["owner"] for row in parsed_constants["owners"] if row["mask"] == 255}
    if const9 != {10}:
        raise ValueError("Unexpected full-nine constant routes")
    nonconstant = sorted(set(owners) - const9)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "oegproc-shared-leaf-field-training-v1":
        raise ValueError("Unsupported shared leaf field training state")
    protocol_blob = subprocess.check_output(["git", "show", PROTOCOL +
                         ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    protocol = {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol_blob).hexdigest()}
    if checkpoint.get("protocol") != protocol:
        raise ValueError("Checkpoint protocol differs from the frozen joint mechanism")
    identity = checkpoint["dataset_identity"]
    if identity["conditions_manifest"] != conditions_ref or identity["constants_packet"] != constants_ref:
        raise ValueError("Checkpoint conditions/constants differ from the actual paid inputs")
    if not isinstance(checkpoint.get("code_identity"), dict) or not isinstance(checkpoint.get("loss_identity"), dict):
        raise ValueError("Training code/loss identities are absent")
    for name in ("field_model.py", "field_numpy.py", "field_scalar.py", "field_scalar_torch.py", "stable_noise.py"):
        bound = checkpoint["code_identity"].get(name)
        if bound is not None and sha(HERE / name) != bound["sha256"]:
            raise ValueError("Checkpoint-bound field implementation changed: " + name)
    arrays = {}
    state = checkpoint["model_state"]
    if set(state) != set(state_shapes()):
        raise ValueError("Expected exactly one genuinely shared shared leaf field")
    for name, shape in state_shapes().items():
        value = array(state[name])
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Malformed shared model tensor")
        arrays[name] = np.ascontiguousarray(value, dtype="<f4")
    inputs = {int(owner): item for owner, item in checkpoint["owner_inputs"].items()}
    if set(inputs) != set(nonconstant):
        raise ValueError("Expected paid input vectors for all nonconstant owners")
    for owner, item in sorted(inputs.items()):
        if set(item) != {"style", "matrices", "seeds"}:
            raise ValueError("Unexpected owner fields or private neural weights")
        style, matrices, seeds = [array(item[name]) for name in ("style", "matrices", "seeds")]
        if style.dtype != np.float32 or style.shape != (64,) or not np.isfinite(style).all():
            raise ValueError("Malformed paid style input")
        if matrices.dtype != np.int16 or matrices.shape != (8, 2, 2):
            raise ValueError("Malformed paid Q4 coordinate matrices")
        matrix64 = matrices.astype(np.int64)
        determinant = matrix64[:, 0, 0] * matrix64[:, 1, 1] - matrix64[:, 0, 1] * matrix64[:, 1, 0]
        if np.any(np.abs(matrix64).sum(2) > 128) or np.any(determinant == 0):
            raise ValueError("Paid matrices leave the qualified integer field domain")
        if seeds.shape != (8, 3) or seeds.dtype.kind not in "iu" or np.any(seeds < 0) or np.any(seeds > 2**32 - 1):
            raise ValueError("Malformed paid seeds")
        arrays[f"owner/{owner}/style"] = np.ascontiguousarray(style, dtype="<f4")
        arrays[f"owner/{owner}/matrices"] = np.ascontiguousarray(matrices, dtype="<i2")
        arrays[f"owner/{owner}/seeds"] = np.ascontiguousarray(seeds, dtype="<u4")
    expected_copy_B = conditions["actual_paid_bytes"] + constants_ref["bytes"] + 4 * 2**20
    if shutil.disk_usage(ROOT).free - expected_copy_B < 40 * 2**30:
        raise RuntimeError("Paid bundle would violate the disk reserve")
    output.mkdir(parents=True)
    files = {}

    def copy(source, relative, role, expected=None):
        target = safe_path(output, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        item = {"sha256": sha(target), "bytes": target.stat().st_size, "role": role}
        if expected is not None and any(item[key] != expected[key] for key in ("sha256", "bytes")):
            raise ValueError("Copied paid input does not match its frozen identity")
        files[relative] = item

    for relative, item in conditions["files"].items():
        copy(safe_path(conditions_path.parent, relative), "conditions/" + relative, "paid_root10", item)
    copy(conditions_path, "conditions/manifest.json", "paid_root10_manifest", conditions_ref)
    copy(constants_path, "constants.bin", "exact_native_constants", constants_ref)
    for name in ("field_decode.py", "field_numpy.py", "field_scalar.py", "joint_constants.py", "stable_noise.py"):
        copy(HERE / name, "code/" + name, "runtime_code")
    for folder in ("pcg3d", "neuraltexture", "scipy_bisect"):
        for source in sorted((HERE / "upstream" / folder).iterdir()):
            if source.is_file():
                copy(source, f"code/upstream/{folder}/{source.name}", "runtime_attribution_and_algorithm_source")
    model_path = output / "model.npz"
    np.savez(model_path, **arrays)
    files["model.npz"] = {"sha256": sha(model_path), "bytes": model_path.stat().st_size,
                            "role": "single_shared_model_and_paid_owner_inputs"}
    manifest = {"schema": "OEG_SHARED_LEAF_FIELD_BUNDLE_V1",
                "conditions_manifest": "conditions/manifest.json", "constant_packet": "constants.bin",
                "model": "model.npz", "decoder": "code/field_decode.py",
                "math": "code/field_numpy.py", "scalar": "code/field_scalar.py", "noise": "code/stable_noise.py",
                "root_reader": "conditions/" + conditions["runtime_code"]["file"],
                "constant_reader": "code/joint_constants.py", "materials": materials, "files": files,
                "shared_model_instances": 1, "shared_parameters": 283529,
                "owner_input_raw_B": len(nonconstant) * 416, "feature_order": FEATURE_ORDER,
                "leaf_noise_order": FEATURE_ORDER[1:3], "body_noise_anchor": "global4cell_leaf0",
                "max_groups_per_chunk": 256,
                "cohort_logical_texels": logical_texels, "logical_texels": logical_texels,
                "cohort_materials": 60, "cohort_unique_owners": 58, "cohort_closed_groups": 19,
                "full_Bistro_encoded": False, "protocol": protocol,
                "provenance": {"checkpoint": reference(checkpoint_path), "step": checkpoint["step"],
                               "training_code": checkpoint["code_identity"],
                               "dataset_identity": identity, "loss_identity": checkpoint["loss_identity"]},
                "manifest_bytes": 0, "actual_paid_bytes": 0, "cohort_bpp": 0.,
                "scope": "Paid shared leaf field native M0 research cohort. Visual quality, target rate and product acceptance require actual independent evidence."}
    for _ in range(32):
        raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        total = len(raw) + sum(item["bytes"] for item in files.values())
        bpp = 8 * total / logical_texels
        if (len(raw), total, bpp) == (manifest["manifest_bytes"], manifest["actual_paid_bytes"], manifest["cohort_bpp"]):
            break
        manifest["manifest_bytes"], manifest["actual_paid_bytes"], manifest["cohort_bpp"] = len(raw), total, bpp
    else:
        raise RuntimeError("Manifest byte accounting did not converge")
    (output / "manifest.json").write_bytes(raw)
    return {**reference(output / "manifest.json"), "actual_paid_bytes": total,
            "cohort_bpp": bpp, "step": checkpoint["step"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--conditions-manifest", type=Path, required=True)
    parser.add_argument("--constants-packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.checkpoint, args.conditions_manifest, args.constants_packet, args.output)))
