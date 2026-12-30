"""Frozen source-only 8192-G solve diagnostics, protocol 95fa34e.

Uses the actual training reader, model, physical conversion and five losses.
No model updates, images, private observers, or optical verdicts are involved.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch

from g_dataset import CoarseReader, reference, rss_bytes, writer_lock
from g_losses import DEFAULT_WEIGHTS, GSourceLoss
from g_model import DirectG, NoiseTileCache, features_numpy, project_output
from g_physics import VIEW_COSINES, canonical_normal
from g_train import NativeReaders, ROOT, gpu_lock, json_write

PROTOCOL = "95fa34e5098cf5f52da2c9a719fc461efd976b6f"
CHECKPOINT_SHA = "45ff9877b9574f1bd724c1a9a51a2fe4a309d782f4abceb35858887705d64a32"
DATASET_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
SELECTOR = "g-source-diagnostic-v1"
GIB = 2**30


def read(path):
    return json.loads(Path(path).read_bytes())


def freeze_selection(args, manifest, checkpoint_ref):
    manifest_ref = reference(args.manifest)
    if manifest_ref["sha256"] != DATASET_SHA or manifest["status"] != "READY":
        raise ValueError("Unexpected frozen source dataset")
    caches = {int(item["owner"]): item for item in manifest["cache_owners"]}
    owners = sorted(caches)
    material_rows = {}
    for row in manifest["materials"]:
        material_rows.setdefault(int(row["owner"]), []).append(row)
    rows = []
    with closing(CoarseReader(manifest["coarse_packet"]["path"], manifest["coarse_packet"]["sha256"])) as coarse:
        for owner in owners:
            if coarse.owners[owner]["route"] == "CONST9":
                continue
            consumers = sorted(material_rows[owner], key=lambda row: row["material"])
            row = next((item for item in consumers if item["material"] == owner), consumers[0])
            height, width, _ = row["native_shape"]
            columns = math.ceil(width / 128)
            count = columns * math.ceil(height / 128)
            digest = hashlib.sha256((row["source_sha"] + SELECTOR).encode("utf-8")).hexdigest()
            tile_id = int(digest[:16], 16) % count
            if caches[owner]["source_sha"] != row["source_sha"]:
                raise ValueError("Cache/source binding mismatch")
            rows.append({"owner": owner, "material": row["material"],
                         "consumer_materials": [item["material"] for item in consumers],
                         "source_sha": row["source_sha"], "native_shape": row["native_shape"],
                         "source_semantics": row["source_semantics"], "cache": caches[owner],
                         "selector_sha256": digest, "tile_count": count, "y_major_tile_id": tile_id,
                         "tile_xy": [tile_id % columns, tile_id // columns]})
    if len(rows) != 57:
        raise ValueError("Expected exactly 57 nonconstant owners")
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    selected = {"format": "G_SOURCE_DIAGNOSTIC_SELECTION_V1",
                "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
                "selector": "int(SHA256(source_sha + 'g-source-diagnostic-v1')[:16],16) % y-major-tile-count",
                "representative": "owner material when present, otherwise lowest material id; all aliases listed",
                "dataset_manifest": manifest_ref, "coarse_packet": manifest["coarse_packet"],
                "checkpoint": checkpoint_ref, "training_log": reference(args.samples),
                "diagnostic_code": reference(__file__), "owners": rows}
    path = args.output / "selection.json"
    if path.exists():
        if read(path) != selected:
            raise ValueError("Resume selection identity changed")
    else:
        json_write(path, selected)
    # The complete deterministic selection is published before any model or
    # source tile is evaluated. The digest never includes diagnostic results.
    return selected, reference(path)


def training_hits(path, rows):
    chosen = {row["owner"]: tuple(row["tile_xy"]) for row in rows}
    hits = {owner: [] for owner in chosen}
    count = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if count == 8192:
                break
            sample = json.loads(line)
            if sample["step"] != count:
                raise ValueError("Frozen training draw prefix is not contiguous")
            owner = sample["owner"]
            if owner in chosen and tuple(sample["tile"]) == chosen[owner]:
                hits[owner].append({key: sample[key] for key in ("step", "material", "group", "view_index", "updated")})
            count += 1
    if count != 8192:
        raise ValueError("Frozen training log is shorter than 8192 draws")
    return hits


def resources(output):
    record = {"RSS_B": rss_bytes(), "free_disk_B": shutil.disk_usage(output).free,
              "gpu_peak_allocated_B": torch.cuda.max_memory_allocated(),
              "gpu_peak_reserved_B": torch.cuda.max_memory_reserved(),
              "output_B": sum(path.stat().st_size for path in output.rglob("*") if path.is_file())}
    if record["RSS_B"] > 3 * GIB or record["free_disk_B"] < 40 * GIB or record["output_B"] > 32 * 2**20:
        raise RuntimeError(f"Diagnostic CPU/disk resource guard failed: {record}")
    if max(record["gpu_peak_allocated_B"], record["gpu_peak_reserved_B"]) > 2 * GIB:
        raise RuntimeError(f"Diagnostic GPU resource guard failed: {record}")
    return record


def spatial_std(value):
    return value.flatten(2).std(dim=2, correction=0)[0].detach().cpu().tolist()


def residual_statistics(head, candidate, control, target):
    normal_base = canonical_normal(control)
    return {"raw_head_std_UNORM9": spatial_std(head),
            "G_minus_coarse_std_UNORM9": spatial_std(candidate - control),
            "source_minus_coarse_std_UNORM9": spatial_std(target - control),
            "G_minus_coarse_std_canonical_XYZ": spatial_std(canonical_normal(candidate) - normal_base),
            "source_minus_coarse_std_canonical_XYZ": spatial_std(canonical_normal(target) - normal_base),
            "raw_head_mean_UNORM9": head.mean(dim=(0, 2, 3)).detach().cpu().tolist(),
            "raw_head_max_abs_UNORM9": head.abs().flatten(2).amax(dim=2)[0].detach().cpu().tolist(),
            "G_output_boundary_fraction_UNORM9": ((candidate == 0) | (candidate == 1)).float().mean(dim=(0, 2, 3)).cpu().tolist()}


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "artifacts/tmp_probes"):
        raise ValueError("Output must remain under artifacts/tmp_probes")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    checkpoint_ref = reference(args.checkpoint)
    if checkpoint_ref["sha256"] != CHECKPOINT_SHA:
        raise ValueError("Expected immutable 8192 checkpoint")
    manifest = read(args.manifest)
    selection, selection_ref = freeze_selection(args, manifest, checkpoint_ref)
    hits = training_hits(args.samples, selection["owners"])
    restored = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    expected_identity = {"manifest": selection["dataset_manifest"], "identity": manifest["identity"],
                         "coarse_packet": manifest["coarse_packet"]}
    if restored["dataset_identity"] != expected_identity or restored["step"] != 8192:
        raise ValueError("Checkpoint/source identity mismatch")
    dependencies = {}
    for name in ("g_train.py", "g_model.py", "g_dataset.py", "g_losses.py", "g_physics.py", "stable_noise.py"):
        dependencies[name] = reference(Path(__file__).with_name(name))
        if dependencies[name]["sha256"] != restored["code_identity"][name]["sha256"]:
            raise ValueError(f"Checkpoint-bound source implementation changed: {name}")
    rows = []
    pending = []
    for row in selection["owners"]:
        path = args.output / f"owner_{row['owner']:03d}.json"
        if path.exists():
            result = read(path)
            if result["selection_sha256"] != selection_ref["sha256"] or result["owner"] != row["owner"]:
                raise ValueError("Owner resume receipt identity mismatch")
            rows.append(result)
        else:
            pending.append(row)
    peak_rss = rss_bytes()
    if pending:
        with gpu_lock("oegproc-g-source-diagnostic", timeout_sec=5):
            free, total = torch.cuda.mem_get_info()
            if free < 2 * GIB:
                raise RuntimeError("Less than 2 GiB GPU free for diagnostic")
            torch.cuda.set_per_process_memory_fraction(min(2 * GIB / total, 1.))
            torch.cuda.reset_peak_memory_stats()
            model = DirectG().cuda().eval().requires_grad_(False)
            model.load_state_dict(restored["model_state"], strict=True)
            loss_function = GSourceLoss(args.weights).cuda().eval().requires_grad_(False)
            if loss_function.source_identity() != restored["loss_identity"]:
                raise ValueError("Actual training loss identity changed")
            native = NativeReaders(manifest["cache_owners"])
            coarse = CoarseReader(manifest["coarse_packet"]["path"], manifest["coarse_packet"]["sha256"])
            noise_cache = NoiseTileCache(capacity_bytes=8 * 2**20)
            try:
                with torch.inference_mode():
                    for row in pending:
                        if time.monotonic() - started >= args.seconds:
                            break
                        owner_started = time.monotonic()
                        guard = resources(args.output)
                        peak_rss = max(peak_rss, guard["RSS_B"])
                        owner = row["owner"]
                        tx, ty = row["tile_xy"]
                        tile = native.get(owner).tile(tx, ty)
                        target = torch.from_numpy(tile["values"].transpose(2, 0, 1).copy()[None]).cuda()
                        yy, xx = np.mgrid[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128]
                        xy = np.stack((xx.ravel(), yy.ravel()), axis=1)
                        condition = coarse.query(row["material"], xy)
                        base = torch.from_numpy(condition["base9"].T.copy().reshape(1, 9, 128, 128)).cuda()
                        control = project_output(base)
                        item = restored["owner_inputs"][owner]
                        inputs = {key: item[key].cpu().numpy() for key in ("matrices", "seeds")}
                        noise = noise_cache.get(inputs, row["native_shape"], tx * 128, ty * 128)
                        features = features_numpy(item["style"].cpu().numpy(), noise, condition["context81"], condition["cell_phase"])
                        feature_tensor = torch.from_numpy(features.T.copy().reshape(1, 243, 128, 128)).cuda()
                        head = model.forward_head(feature_tensor)
                        candidate = model(feature_tensor, base)
                        if not torch.isfinite(candidate).all() or not torch.isfinite(head).all():
                            raise FloatingPointError("Nonfinite frozen G output")
                        losses = []
                        for view in range(3):
                            comparison = {"view_index": view, "public_NoV": VIEW_COSINES[view]}
                            for name, value in (("coarse_control", control), ("frozen_G8192", candidate)):
                                total_loss, terms = loss_function(value, target, row["source_semantics"], {"view_index": view})
                                if not torch.isfinite(total_loss):
                                    raise FloatingPointError("Nonfinite source diagnostic loss")
                                comparison[name] = {"total": float(total_loss), **{key: float(value) for key, value in terms.items()}}
                            losses.append(comparison)
                        alpha = tile["values"][:, :, 8]
                        semantics = row["source_semantics"]
                        support = alpha >= semantics["alpha_cutoff"] if semantics["alpha_mode"] == "MASK" else alpha > 0
                        torch.cuda.synchronize()
                        result = {"owner": owner, "material": row["material"], "selection_sha256": selection_ref["sha256"],
                                  "tile_xy": row["tile_xy"], "source_tile_sha256": tile["sha256"],
                                  "valid_extent": tile["valid_extent"], "losses": losses,
                                  "residual_statistics": residual_statistics(head, candidate, control, target),
                                  "source_alpha": {"mode": semantics["alpha_mode"], "cutoff": semantics["alpha_cutoff"],
                                                   "maximum": float(alpha.max()), "nonzero_count": int(np.count_nonzero(alpha)),
                                                   "MASK_cutoff_count_or_BLEND_positive_count": int(support.sum())},
                                  "selected_tile_drawn_in_8192": bool(hits[owner]), "matching_training_draws": hits[owner],
                                  "seconds": time.monotonic() - owner_started, "resources": resources(args.output)}
                        json_write(args.output / f"owner_{owner:03d}.json", result)
                        peak_rss = max(peak_rss, result["resources"]["RSS_B"])
                        rows.append(result)
                        del target, base, control, feature_tensor, head, candidate
            finally:
                native.close()
                coarse.close()
    rows.sort(key=lambda item: item["owner"])
    remaining = sorted(set(row["owner"] for row in selection["owners"]) - set(row["owner"] for row in rows))
    summary = []
    for view in range(3):
        means = {}
        for name in ("coarse_control", "frozen_G8192"):
            keys = rows[0]["losses"][view][name] if rows else []
            means[name] = {key: float(np.mean([row["losses"][view][name][key] for row in rows])) for key in keys}
        summary.append({"view_index": view, "public_NoV": VIEW_COSINES[view], **means})
    report = {"status": "COMPLETE" if not remaining else "OWNER_BOUNDARY_SEGMENT_COMPLETE",
              "selection": selection_ref, "completed_owners": len(rows), "remaining_owners": remaining,
              "source_implementation": dependencies, "equal_owner_mean_losses": summary,
              "selected_tiles_seen_in_training": sum(row["selected_tile_drawn_in_8192"] for row in rows),
              "owner_receipts": [reference(args.output / f"owner_{row['owner']:03d}.json") for row in rows],
              "segment_seconds": time.monotonic() - started, "sampled_peak_RSS_B": peak_rss,
              "resources": resources(args.output),
              "scope": "Source-side frozen-tile solve and variance diagnostics. Equal-owner tile means are not area-weighted scene scores, quality gates, generalization or optical judgments. No fitting, images, private views or DISTS."}
    json_write(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    work = ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--checkpoint", type=Path, default=work / "g_training/frozen_step_8192.pt")
    parser.add_argument("--samples", type=Path, default=work / "g_training/samples.jsonl")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=work / "g_source_diagnostic_v2")
    parser.add_argument("--seconds", type=float, default=180.)
    arguments = parser.parse_args()
    if not 0 < arguments.seconds <= 180:
        raise ValueError("Diagnostic segments must be in (0,180] seconds")
    arguments.output = arguments.output.resolve()
    if not arguments.output.is_relative_to(ROOT / "artifacts/tmp_probes"):
        raise ValueError("Output must remain under artifacts/tmp_probes")
    arguments.output.mkdir(parents=True, exist_ok=True)
    try:
        with writer_lock(arguments.output):
            report = run(arguments)
    except BaseException as error:
        json_write(arguments.output / f"failure_{time.time_ns()}.json",
                   {"error": repr(error), "diagnostic_code": reference(__file__),
                    "policy": "Completed owner receipts remain resumable; no model or source changes"})
        raise
    print(json.dumps({"status": report["status"], "owners": report["completed_owners"],
                      "seconds": report["segment_seconds"], "selection_sha256": report["selection"]["sha256"]}))
