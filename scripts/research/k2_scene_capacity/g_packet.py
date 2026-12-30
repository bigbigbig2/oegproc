"""Write fully paid direct-nine-field G bundles and independent coarse controls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from g_decode import CONTROL, DIRECT, FEATURE_ORDER, state_shapes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def read(path):
    return json.loads(Path(path).read_bytes())


def dataset_identity(manifest_path):
    manifest = read(manifest_path)
    if manifest.get("format") != "generator-data-v1" or manifest.get("status") != "READY":
        raise ValueError("G writer requires a complete bound generator dataset")
    return {"manifest": reference(manifest_path), "identity": manifest["identity"], "coarse_packet": manifest["coarse_packet"]}


def _protocol():
    commit = subprocess.check_output(["git", "rev-parse", "ef17843"], cwd=ROOT, timeout=15).decode().strip()
    raw = subprocess.check_output(["git", "show", f"{commit}:docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    return {"commit": commit, "sha256": hashlib.sha256(raw).hexdigest()}


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def build(dataset_manifest, output, model_state=None, owner_inputs=None, provenance=None):
    import g_dataset
    dataset_manifest, output = Path(dataset_manifest).resolve(), Path(output).resolve()
    sys.path.insert(0, str(ROOT / "src"))
    from oegproc.paths import ARTIFACTS_ROOT
    relative = output.relative_to(ARTIFACTS_ROOT.resolve())
    if not relative.parts or relative.parts[0] not in {"tmp_probes", "scene_paks", "gate_reports"}:
        raise ValueError("Paid bundle outside authorized artifacts")
    if output.exists():
        raise FileExistsError("Freeze each paid bundle in a fresh directory")
    identity = dataset_identity(dataset_manifest)
    coarse_ref = identity["coarse_packet"]
    if sha(coarse_ref["path"]) != coarse_ref["sha256"] or Path(coarse_ref["path"]).stat().st_size != coarse_ref["bytes"]:
        raise ValueError("Frozen coarse packet changed")
    coarse = g_dataset.CoarseReader(coarse_ref["path"])
    try:
        materials = [{**r, "source_sha256": r["source_sha"]} for r in coarse.header["materials"]]
        for row in materials:
            del row["source_sha"]
        owner_ids = sorted(owner for owner, item in coarse.owners.items() if item["route"] != "CONST9")
    finally:
        coarse.close()
    direct = model_state is not None
    arrays = {}
    if direct:
        expected = state_shapes()
        if set(model_state) != set(expected):
            raise ValueError("Expected exactly one shared six-layer G state")
        for key, shape in expected.items():
            value = _array(model_state[key])
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid common G tensor {key}")
            arrays[key] = np.ascontiguousarray(value, dtype="<f4")
        owner_inputs = {int(k): v for k, v in (owner_inputs or {}).items()}
        if set(owner_inputs) != set(owner_ids):
            raise ValueError("One paid style/matrix/seed input required per nonconstant owner")
        for owner in owner_ids:
            item = owner_inputs[owner]
            style, matrices, seeds = [_array(item[key]) for key in ("style", "matrices", "seeds")]
            if style.shape != (64,) or style.dtype != np.float32 or not np.isfinite(style).all():
                raise ValueError("Invalid paid F32 style64")
            if matrices.shape != (8, 2, 2) or matrices.dtype != np.int16:
                raise ValueError("Invalid signed Q4 matrices")
            b = matrices.astype(np.int64)
            if np.any(np.abs(b).sum(2) > 128) or np.any(b[:,0,0]*b[:,1,1]-b[:,0,1]*b[:,1,0] == 0):
                raise ValueError("Matrices outside qualified fixed-noise domain")
            if seeds.shape != (8, 3) or seeds.dtype.kind not in "iu" or np.any(seeds < 0) or np.any(seeds > 2**32-1):
                raise ValueError("Seeds outside explicit u32 domain")
            arrays[f"owner/{owner}/style"] = np.ascontiguousarray(style, dtype="<f4")
            arrays[f"owner/{owner}/matrices"] = np.ascontiguousarray(matrices, dtype="<i2")
            arrays[f"owner/{owner}/seeds"] = np.ascontiguousarray(seeds, dtype="<u4")
    output.mkdir(parents=True)
    files = {}

    def copy(source, relative_path, role):
        target = output / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files[relative_path] = {"sha256": sha(target), "bytes": target.stat().st_size, "role": role}

    copy(coarse_ref["path"], "coarse9.pak", "paid_coarse9")
    copy(HERE / "g_decode.py", "code/g_decode.py", "runtime_code_or_license")
    if direct:
        target = output / "model.npz"
        np.savez(target, **arrays)
        files["model.npz"] = {"sha256": sha(target), "bytes": target.stat().st_size, "role": "single_common_model_and_owner_inputs"}
        copy(HERE / "stable_noise.py", "code/stable_noise.py", "runtime_code_or_license")
        for folder in ("pcg3d", "neuraltexture"):
            for source in sorted((HERE / "upstream" / folder).iterdir()):
                if source.is_file():
                    copy(source, f"code/upstream/{folder}/{source.name}", "runtime_code_or_license")
    manifest = {"schema": "OEG_DIRECT_G_BUNDLE_V1", "variant": DIRECT if direct else CONTROL,
                "coarse_packet": "coarse9.pak", "model": "model.npz" if direct else None,
                "decoder": "code/g_decode.py", "noise": "code/stable_noise.py" if direct else None,
                "materials": materials, "files": files,
                "shared_model_instances": 1 if direct else 0, "shared_parameters": 98441 if direct else 0,
                "owner_input_raw_B": 416 * len(owner_ids) if direct else 0,
                "feature_order": FEATURE_ORDER if direct else None,
                "logical_texels": sum(r["native_shape"][0]*r["native_shape"][1] for r in materials),
                "protocol": _protocol(), "provenance": provenance or {},
                "dataset_manifest_sha256": identity["manifest"]["sha256"],
                "dataset_identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                "manifest_bytes": 0, "actual_paid_bytes": 0,
                "scope": "Paid native M0 direct-G or same-coarse bilinear research control; no visual/product/target-rate claim"}
    while True:
        raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        own_B, total_B = len(raw), len(raw) + sum(r["bytes"] for r in files.values())
        if own_B == manifest["manifest_bytes"] and total_B == manifest["actual_paid_bytes"]:
            break
        manifest["manifest_bytes"], manifest["actual_paid_bytes"] = own_B, total_B
    (output / "manifest.json").write_bytes(raw)
    return {"path": str(output / "manifest.json"), "sha256": sha(output / "manifest.json"),
            "bytes": len(raw), "paid_bundle_bytes": total_B, "variant": manifest["variant"]}


def pack_checkpoint(checkpoint_path, dataset_manifest, output):
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "oegproc-direct-g-training-v1":
        raise ValueError("Unsupported direct-G checkpoint")
    if checkpoint.get("dataset_identity") != dataset_identity(dataset_manifest):
        raise ValueError("Checkpoint/dataset identity mismatch")
    if checkpoint.get("protocol") != _protocol():
        raise ValueError("Checkpoint differs from the frozen complete direct-G training protocol")
    codes = checkpoint.get("code_identity")
    loss = checkpoint.get("loss_identity")
    if not isinstance(codes, dict) or not isinstance(loss, dict):
        raise ValueError("Checkpoint lacks actual training code/loss identity")
    code_hashes = {key: (value["sha256"] if isinstance(value, dict) and "sha256" in value else value)
                   for key, value in codes.items()}
    return build(dataset_manifest, output, checkpoint["model_state"], checkpoint["owner_inputs"],
                 {"checkpoint_sha256": sha(checkpoint_path), "step": checkpoint.get("step"),
                  "training_protocol": checkpoint["protocol"], "training_code_sha256": code_hashes,
                  "training_code_identity_sha256": hashlib.sha256(json.dumps(codes, sort_keys=True).encode()).hexdigest(),
                  "loss_identity_sha256": hashlib.sha256(json.dumps(loss, sort_keys=True).encode()).hexdigest(),
                  "kind": "frozen_training_checkpoint"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--coarse-only", action="store_true")
    args = parser.parse_args()
    if args.coarse_only == (args.checkpoint is not None):
        raise ValueError("Select exactly one frozen checkpoint or coarse-only control")
    result = build(args.dataset_manifest, args.output) if args.coarse_only else pack_checkpoint(args.checkpoint, args.dataset_manifest, args.output)
    print(json.dumps(result))
