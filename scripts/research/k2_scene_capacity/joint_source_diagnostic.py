"""Frozen initial/8192 joint16 source diagnostics, protocol 73335ad.

The fixed source selection, model, paid inputs, constants and original five
training losses are reused. This entry point never constructs an optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch

from g_dataset import reference, rss_bytes, writer_lock
from g_losses import DEFAULT_WEIGHTS, GSourceLoss
from g_physics import VIEW_COSINES
from g_source_diagnostic import read, resources, training_hits
from g_train import NativeReaders, gpu_lock
from joint_conditions import Reader
from joint_model import JointG, features_numpy, groups_to_nchw
from joint_numpy import network_to_native
from joint_source import atomic_groups, physical_groups, physical_normal, native9, srgb_to_linear, root_fields
from joint_train import AnchorNoise, boundary_statistics, constants, geometry_statistics, json_write, state_fingerprint

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "73335adc2439cfb6e372f7bcddcc1697f7da0327"
INITIAL_SHA = "d6b0b2c602c736df22fe8c5b9ecfe28f7ad603fc221959eefa0e5783a385eb4a"
FINAL_SHA = "ca1ec14c046a3b643a15b1aec2449bc66b9fb701d4241089de1428b5267647bb"
SELECTION_SHA = "5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a"
GIB = 2**30


def summary_values(value):
    value = np.asarray(value, np.float64)
    return {"min": float(value.min()), "mean": float(value.mean()), "median": float(np.median(value)),
            "max": float(value.max())}


def q_statistics(head):
    values = head[:, :32].detach().cpu().numpy().reshape(-1, 16, 2)
    scale = np.max(np.abs(values), axis=(1, 2))
    centered = values.astype(np.float64) - values.mean(axis=1, keepdims=True, dtype=np.float64)
    rms = np.sqrt(np.mean(np.sum(centered * centered, axis=2), axis=1))
    return {"raw_q_maxabs_scale": summary_values(scale), "raw_q_centered_RMS": summary_values(rms),
            "constant_q_groups": int(np.count_nonzero(rms == 0))}


def xyz_statistics(normals):
    flattened = np.asarray(normals, np.float64).reshape(-1, 3)
    groups = np.asarray(normals, np.float64).reshape(-1, 16, 3)
    means = groups.mean(axis=1)
    centered = groups - means[:, None]
    return {"tile_mean_XYZ": flattened.mean(axis=0).tolist(),
            "tile_std_XYZ": flattened.std(axis=0).tolist(),
            "mean_group_std_XYZ": groups.std(axis=1).mean(axis=0).tolist(),
            "mean_group_total_dispersion": float(np.sqrt(np.mean(np.sum(centered * centered, axis=2), axis=1)).mean())}


def scalar_fields(native):
    return np.concatenate((srgb_to_linear(native[..., :3]), native[..., 5:]), axis=-1)


def source_reference(tile):
    normal, scalar = physical_groups(tile)
    direct = native9(normal, scalar)
    consumed = physical_normal(direct[..., 3:5])
    p = normal[..., :2] / (1 + normal[..., 2:3])
    mean = p.mean(axis=1, keepdims=True)
    constant = np.all(p == p[:, :1], axis=(1, 2))
    mean[constant] = p[constant, :1]
    centered = p - mean
    rms = np.sqrt(np.mean(np.sum(centered * centered, axis=2), axis=1))
    return direct, {"canonical_source_XYZ": xyz_statistics(normal),
                    "direct_native_XYZ": xyz_statistics(consumed),
                    "source_p_RMS": summary_values(rms),
                    "direct_native_XYZ_error_max": float(np.max(np.abs(consumed - normal)))}


def frozen_selection(args, snapshots, native_manifest):
    upstream = reference(args.selection)
    if upstream["sha256"] != SELECTION_SHA:
        raise ValueError("Fixed source57 selection changed")
    original = read(args.selection)
    selected = original["owners"]
    if len(selected) != 57 or len({row["owner"] for row in selected}) != 57:
        raise ValueError("Fixed source selection must contain57 unique owners")
    source_rows = {row["material"]: row for row in native_manifest["materials"]}
    paid_rows = {row["material"]: row for row in read(args.conditions)["materials"]}
    for row in selected:
        expected = source_rows[row["material"]]
        if paid_rows[row["material"]] != expected or any(row[key] != expected[key] for key in
                ("owner", "source_sha", "native_shape", "source_semantics")):
            raise ValueError("Fixed source tile/paid metadata mismatch")
    blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    record = {"format": "OEG_JOINT_SOURCE_DIAGNOSTIC_SELECTION_V1",
              "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(blob).hexdigest()},
              "upstream_fixed_selection": upstream, "checkpoints": {name: reference(path) for name, path in snapshots.items()},
              "conditions": reference(args.conditions), "constants": reference(args.constants),
              "source_manifest": reference(args.native_manifest), "training_log": reference(args.samples),
              "diagnostic_code": reference(__file__), "owners": selected}
    path = args.output / "selection.json"
    if path.exists() and read(path) != record:
        raise ValueError("Diagnostic resume selection/code identity changed")
    if not path.exists():
        json_write(path, record)
    return selected, reference(path)


def validate_snapshots(args, snapshots):
    expected = {"initial": (INITIAL_SHA, 0), "frozen8192": (FINAL_SHA, 8192)}
    states = {}
    for name, path in snapshots.items():
        if reference(path)["sha256"] != expected[name][0]:
            raise ValueError("Unexpected immutable joint checkpoint " + name)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != "oegproc-joint16-training-v1" or state["step"] != expected[name][1]:
            raise ValueError("Joint checkpoint format/step mismatch")
        states[name] = state
    final = states["frozen8192"]
    native = read(args.native_manifest)
    identity = {"conditions_manifest": reference(args.conditions), "native_manifest": reference(args.native_manifest),
                "native_identity": native["identity"], "constants_packet": reference(args.constants),
                "constants_cohort_manifest": reference(args.constants.with_name("cohort.json"))}
    for state in states.values():
        if state["dataset_identity"] != identity:
            raise ValueError("Joint source/conditions/constants identity mismatch")
        for key in ("protocol", "code_identity", "loss_identity"):
            if state[key] != final[key]:
                raise ValueError("Initial/final identity differs outside parameters")
    for name, expected_code in final["code_identity"].items():
        if reference(Path(__file__).with_name(name))["sha256"] != expected_code["sha256"]:
            raise ValueError("Frozen training implementation changed " + name)
    return states, native


def run(args):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    snapshots = {"initial": args.initial, "frozen8192": args.final}
    states, native_manifest = validate_snapshots(args, snapshots)
    selected, selection_ref = frozen_selection(args, snapshots, native_manifest)
    hits = training_hits(args.samples, selected)
    done = []
    pending = []
    for row in selected:
        path = args.output / f"owner_{row['owner']:03d}.json"
        if path.exists():
            result = read(path)
            if result["selection_sha256"] != selection_ref["sha256"] or result["owner"] != row["owner"]:
                raise ValueError("Committed owner receipt identity mismatch")
            done.append(result)
        else:
            pending.append(row)
    exact = constants(args.constants)
    peak_rss = rss_bytes()
    fingerprints = {}
    if pending:
        with gpu_lock("oegproc-joint-source-diagnostic", timeout_sec=5):
            free, total = torch.cuda.mem_get_info()
            if free < 2 * GIB:
                raise RuntimeError("GPU free memory below2GiB")
            torch.cuda.set_per_process_memory_fraction(min(2 * GIB / total, 1.))
            torch.cuda.reset_peak_memory_stats()
            models = {}
            noises = {}
            for name, state in states.items():
                model = JointG().cuda().eval().requires_grad_(False)
                model.load_state_dict(state["model_state"], strict=True)
                models[name] = model
                noises[name] = AnchorNoise()
                fingerprints[name] = state_fingerprint(model, state["owner_inputs"])
            loss_fn = GSourceLoss(args.weights).cuda().eval().requires_grad_(False)
            if loss_fn.source_identity() != states["frozen8192"]["loss_identity"]:
                raise ValueError("Actual original loss identity differs")
            native_reader = NativeReaders(native_manifest["cache_owners"])
            paid = Reader(args.conditions, verify_files=False)
            try:
                with torch.inference_mode():
                    for row in pending:
                        if time.monotonic() - started >= args.seconds:
                            break
                        tick = time.monotonic()
                        resources(args.output)
                        owner = row["owner"]
                        tx, ty = row["tile_xy"]
                        tile = native_reader.get(owner).tile(tx, ty)
                        target = torch.from_numpy(tile["values"].transpose(2, 0, 1).copy()[None]).cuda()
                        yy, xx = np.mgrid[ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
                        anchors = np.stack((xx.ravel() * 4, yy.ravel() * 4), axis=1)
                        condition = paid.query(row["material"], anchors)
                        if not np.array_equal(condition["root10"], root_fields(tile["values"]).reshape(-1, 10)):
                            raise ValueError("Paid condition differs from declared source root conversion")
                        roots = torch.from_numpy(condition["root10"]).cuda()
                        mask = exact[owner]["mask"].cuda()
                        constant_native = exact[owner]["native"].cuda()
                        direct, source_stats = source_reference(tile["values"])
                        source_stats["boundaries"] = boundary_statistics(target)
                        alpha = tile["values"][:, :, 8]
                        source_stats["alpha"] = {"mode": row["source_semantics"]["alpha_mode"],
                            "nonzero_count": int(np.count_nonzero(alpha)), "maximum": float(alpha.max()),
                            "cutoff_count": int(np.count_nonzero(alpha >= row["source_semantics"]["alpha_cutoff"]))}
                        comparisons = {}
                        for name, model in models.items():
                            state = states[name]
                            item = state["owner_inputs"][owner]
                            noise = noises[name].get(item, row["native_shape"], owner, tx, ty, anchors)
                            features = features_numpy(item["style"].cpu().numpy(), noise, condition["context90"])
                            values, diag = model(torch.from_numpy(features).cuda(), roots, mask, constant_native)
                            candidate = groups_to_nchw(values)
                            losses = []
                            for view in range(3):
                                loss, terms = loss_fn(candidate, target, row["source_semantics"], {"view_index": view})
                                if not bool(torch.isfinite(loss)):
                                    raise FloatingPointError("Nonfinite diagnostic source objective")
                                losses.append({"view_index": view, "public_NoV": VIEW_COSINES[view],
                                               "total": float(loss), **{key: float(value) for key, value in terms.items()}})
                            native = network_to_native(values.cpu().numpy())
                            consumed = physical_normal(native[..., 3:5])
                            scalars = scalar_fields(native)
                            constant_mask = exact[owner]["mask"].numpy()
                            expected_values = exact[owner]["native"].numpy()
                            expected_bits = np.broadcast_to(expected_values[constant_mask], native[..., constant_mask].shape).copy().view(np.uint32)
                            actual_bits = np.ascontiguousarray(native[..., constant_mask]).view(np.uint32)
                            constant_mismatches = int(np.count_nonzero(actual_bits != expected_bits))
                            if constant_mismatches:
                                raise ValueError("Paid native constant F32 bits changed")
                            mean_before = diag["linear_scalars"].mean(dim=1).cpu().numpy()
                            comparisons[name] = {"losses": losses, "q_statistics": q_statistics(diag["head"]),
                                "geometry": geometry_statistics(diag), "native_XYZ": xyz_statistics(consumed),
                                "pre_native_geometry_XYZ": xyz_statistics(diag["normal_XYZ"].cpu().numpy()),
                                "native_vs_direct_XYZ_max_abs": float(np.max(np.abs(consumed - physical_normal(direct[..., 3:5])))),
                                "scalar4x4_DC_before_native_max_abs7": np.max(np.abs(mean_before - condition["root10"][:, 3:]), axis=0).tolist(),
                                "scalar4x4_DC_after_native_max_abs7": np.max(np.abs(scalars.mean(axis=1) - condition["root10"][:, 3:]), axis=0).tolist(),
                                "constant_mask9": constant_mask.tolist(), "constant_native_F32_bit_mismatches": constant_mismatches,
                                "boundaries": boundary_statistics(candidate)}
                            del candidate, values, diag
                        torch.cuda.synchronize()
                        measured = resources(args.output)
                        peak_rss = max(peak_rss, measured["RSS_B"])
                        result = {"owner": owner, "material": row["material"], "selection_sha256": selection_ref["sha256"],
                                  "tile_xy": row["tile_xy"], "source_cache_tile_sha256": tile["sha256"],
                                  "source": source_stats, "comparisons": comparisons,
                                  "selected_tile_drawn_in_joint8192": bool(hits[owner]), "matching_joint_training_draws": hits[owner],
                                  "read_receipt": condition["read_receipt"], "seconds": time.monotonic() - tick, "resources": measured}
                        json_write(args.output / f"owner_{owner:03d}.json", result)
                        done.append(result)
                        del target, roots
                for name, model in models.items():
                    if state_fingerprint(model, states[name]["owner_inputs"]) != fingerprints[name]:
                        raise ValueError("Diagnostic modified frozen model or owner inputs")
            finally:
                native_reader.close()
                paid.close()
    done.sort(key=lambda row: row["owner"])
    remaining = sorted(set(row["owner"] for row in selected) - set(row["owner"] for row in done))
    means = {}
    for name in snapshots:
        means[name] = []
        for view in range(3):
            keys = done[0]["comparisons"][name]["losses"][view] if done else {}
            means[name].append({key: float(np.mean([row["comparisons"][name]["losses"][view][key] for row in done]))
                                for key in keys if key not in ("view_index", "public_NoV")})
    report = {"status": "COMPLETE" if not remaining else "OWNER_BOUNDARY_SEGMENT_COMPLETE",
              "selection": selection_ref, "completed_owners": len(done), "remaining_owners": remaining,
              "equal_owner_mean_losses": means, "public_NoV_order": list(VIEW_COSINES),
              "selected_tiles_seen_in_joint_training": sum(row["selected_tile_drawn_in_joint8192"] for row in done),
              "owner_receipts": [reference(args.output / f"owner_{row['owner']:03d}.json") for row in done],
              "model_inputs_unchanged": True, "segment_seconds": time.monotonic() - started,
              "sampled_peak_RSS_B": peak_rss, "resources": resources(args.output),
              "frozen_training_code": states["frozen8192"]["code_identity"],
              "helper_g_source_diagnostic": reference(Path(__file__).with_name("g_source_diagnostic.py")),
              "scope": "Source57 fixed tiles, initial vs8192 on original objectives and actual client/native statistics. No optimizer, fitting, images, private views, Judge or DISTS. Not scene quality, convergence or generalization."}
    json_write(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    work = ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=work / "joint_training_v1/initial.pt")
    parser.add_argument("--final", type=Path, default=work / "joint_training_v1/frozen_step_8192.pt")
    parser.add_argument("--samples", type=Path, default=work / "joint_training_v1/samples.jsonl")
    parser.add_argument("--selection", type=Path, default=work / "g_source_diagnostic_v2/selection.json")
    parser.add_argument("--conditions", type=Path, default=work / "joint_conditions_v1/bundle/manifest.json")
    parser.add_argument("--constants", type=Path, default=work / "joint_constants_v1/bundle/constants.bin")
    parser.add_argument("--native-manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=work / "joint_source_diagnostic_v1")
    parser.add_argument("--seconds", type=float, default=180.)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT / "artifacts/tmp_probes") or not 0 < args.seconds <= 180:
        raise ValueError("Diagnostic output or segment time outside bounds")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with writer_lock(args.output):
            report = run(args)
    except BaseException as error:
        json_write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(error),
                   "diagnostic_code": reference(__file__), "policy": "Completed owner records remain resumable"})
        raise
    print(json.dumps({"status": report["status"], "owners": report["completed_owners"], "seconds": report["segment_seconds"]}))
