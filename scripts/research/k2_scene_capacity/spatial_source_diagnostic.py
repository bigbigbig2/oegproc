"""Pre-registered initial/final Stage-B spatial source diagnostics, protocol 3ec2c9f.

Only immutable step0/8192 states and the fixed 57-source selection are consumed.
No optimizer, fitting, private view/image or score. CPU dry-run reads up to two
owners and never initializes CUDA. Full GPU execution requires the externally
frozen final checkpoint SHA.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes, writer_lock
from field_train import boundary_statistics, scalar_statistics
from joint_train import geometry_statistics, json_write
from joint_source import atomic_groups, root_fields, physical_normal
from joint_source_diagnostic import source_reference, xyz_statistics, scalar_fields
import spatial_model
from spatial_conditions import Reader, source_scalar_means
from spatial_loss import SpatialSourceLoss
import spatial_ranges_torch
from spatial_train import (FORMAT, NATIVE_SHA, bn_buffers, configure, groups_to_image,
                           image_to_groups, initialize_inputs, parameter_fingerprint)
from joint_numpy import network_to_native

PROTOCOL = "3ec2c9f610e78566d1ad123d3d356c494e8955de"
INITIAL_SHA = "998baf446a38f48ed3ea6dbd422093eafc6252bb07506b702b5c9216652e1daa"
SELECTION_SHA = "5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a"
CONDITIONS_SHA = "6d6c4b1a8bb582e41df8948f604cfa13ff77ffab6644ff6b265950e25f690bf9"
SCALE_SHA = "e8b757a9035a6c5ca4435ce42c726f1018cb9d0e233721b6ca21d412c389124a"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
GIB = 2**30


def read(path):
    return json.loads(Path(path).read_bytes())


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def bn_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(bn_buffers(model).items()):
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def guard(output, started, seconds, gpu):
    result = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
              "free_disk_B": shutil.disk_usage(output).free,
              "output_B": sum(path.stat().st_size for path in output.rglob("*") if path.is_file())}
    if result["RSS_B"] > 3 * GIB or result["free_disk_B"] < 40 * GIB or result["output_B"] > 16 * 2**20:
        raise RuntimeError("Spatial diagnostic memory/disk bound " + str(result))
    if result["elapsed_s"] > seconds:
        raise TimeoutError("Spatial diagnostic segment time limit " + str(result))
    if gpu:
        result.update(GPU_peak_allocated_B=torch.cuda.max_memory_allocated(),
                      GPU_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(result["GPU_peak_allocated_B"], result["GPU_peak_reserved_B"]) > 2 * GIB:
            raise RuntimeError("Spatial diagnostic GPU exceeds 2GiB")
    elif torch.cuda.is_initialized():
        raise RuntimeError("CPU dry-run initialized CUDA")
    return result


def training_hits(samples_path, selected):
    targets = {(row["owner"], tuple(row["tile_xy"])): 0 for row in selected}
    owner_totals = {row["owner"]: 0 for row in selected}
    if not samples_path.is_file():
        return {"samples_present": False, "tile_hits": {}, "owner_totals": {}}
    with samples_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("optimizer_updated"):
                continue
            for item in record["batch"]:
                owner = int(item["owner"])
                if owner in owner_totals:
                    owner_totals[owner] += 1
                key = (owner, tuple(item["tile"]))
                if key in targets:
                    targets[key] += 1
    return {"samples_present": True,
            "samples_ref": reference(samples_path),
            "tile_hits": {str(owner): count for (owner, _), count in targets.items()},
            "owner_totals": {str(owner): count for owner, count in owner_totals.items()}}


def validate_states(args):
    if args.initial.name != "initial.pt":
        raise ValueError("Initial diagnostics require immutable initial.pt")
    if not args.final_sha256 or len(args.final_sha256) != 64:
        raise ValueError("Explicit 64-hex frozen_step_8192.pt SHA is required")
    if args.final.name != "frozen_step_8192.pt":
        raise ValueError("Final diagnostics require immutable frozen_step_8192.pt")
    paths = {"initial": args.initial, "frozen8192": args.final}
    references = {name: reference(path) for name, path in paths.items()}
    expected_init = (args.initial_sha256 or INITIAL_SHA).lower()
    if references["initial"]["sha256"] != expected_init:
        raise ValueError("Initial immutable checkpoint SHA mismatch")
    if references["frozen8192"]["sha256"] != args.final_sha256.lower():
        raise ValueError("Final immutable checkpoint SHA mismatch")
    if reference(args.native_manifest)["sha256"] != NATIVE_SHA:
        raise ValueError("Frozen native source manifest changed")
    if reference(args.conditions)["sha256"] != CONDITIONS_SHA:
        raise ValueError("Frozen normalized spatial conditions manifest changed")
    if reference(args.source_scale)["sha256"] != SCALE_SHA:
        raise ValueError("Frozen source_scale_v2 manifest changed")
    native = read(args.native_manifest)
    dataset_identity = {"native_manifest": reference(args.native_manifest),
                        "native_identity": native["identity"],
                        "conditions_manifest": reference(args.conditions),
                        "source_scale": reference(args.source_scale)}
    states = {name: torch.load(path, map_location="cpu", weights_only=False) for name, path in paths.items()}
    initial = states["initial"]
    owners = sorted(initial["owner_inputs"])
    if len(owners) != 57:
        raise ValueError("Expected the actual 57 nonconstant optimization owners")
    initialized = initialize_inputs(owners)
    for owner in owners:
        for key in ("style", "seeds"):
            if not torch.equal(initial["owner_inputs"][owner][key], initialized[owner][key]):
                raise ValueError("Initial owner input differs from fixed seed 20261230 initialization")
    for name, state in states.items():
        expected_step = 0 if name == "initial" else 8192
        if state["format"] != FORMAT or state["step"] != expected_step or state["dataset_identity"] != dataset_identity:
            raise ValueError("Immutable spatial format/step/dataset identity mismatch " + name)
        if sorted(state["owner_inputs"]) != owners:
            raise ValueError("Checkpoint owner coverage changed")
        if sum(state["owner_samples"].values()) != 8 * expected_step:
            raise ValueError("Checkpoint actual batch8 draw count mismatch")
        for key in ("protocol", "code_identity", "loss_identity", "config"):
            if state[key] != initial[key]:
                raise ValueError("Initial/final nonparameter identity differs " + key)
        for code, expected in state["code_identity"].items():
            if reference(Path(__file__).with_name(code))["sha256"] != expected["sha256"]:
                raise ValueError("Frozen training implementation changed " + code)
        for owner in owners:
            if not torch.equal(state["owner_inputs"][owner]["seeds"], initial["owner_inputs"][owner]["seeds"]):
                raise ValueError("Frozen PCG3D seed input was modified")
    return states, references, native


def freeze_selection(args, states, checkpoint_refs, native):
    upstream = reference(args.selection)
    if upstream["sha256"] != SELECTION_SHA:
        raise ValueError("Pre-registered 57-owner source selection SHA changed")
    selected = read(args.selection)["owners"]
    if len(selected) != 57 or len({row["owner"] for row in selected}) != 57:
        raise ValueError("Pre-registered selection coverage differs")
    source_rows = {row["material"]: row for row in native["materials"]}
    paid_rows = {row["material"]: row for row in read(args.conditions)["materials"]}
    for row in selected:
        expected = source_rows[row["material"]]
        if paid_rows[row["material"]] != expected or any(row[key] != expected[key] for key in
                ("owner", "source_sha", "native_shape", "source_semantics")):
            raise ValueError("Fixed source/paid metadata differs")
    if {row["owner"] for row in selected} != set(states["initial"]["owner_inputs"]):
        raise ValueError("Source selection and actual training owner sets differ")
    if args.cpu_dry_run:
        wanted = args.owners or [5, 207]
        if len(wanted) > 2 or not wanted or not set(wanted).issubset({row["owner"] for row in selected}):
            raise ValueError("CPU dry-run permits at most two actual owners")
        selected = [row for row in selected if row["owner"] in wanted]
    elif args.owners is not None:
        raise ValueError("Full diagnostic preserves all registered 57 owners")
    protocol = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                       cwd=REPO_ROOT, timeout=15)
    helpers = ("spatial_source_diagnostic.py", "spatial_loss.py", "spatial_model.py",
               "spatial_ranges.py", "spatial_ranges_torch.py")
    record = {"format": "OEG_SPATIAL_SOURCE_DIAGNOSTIC_SELECTION_V1",
              "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol).hexdigest()},
              "mode": "CPU_DRY_RUN" if args.cpu_dry_run else "FROZEN_INITIAL_FINAL_FULL57",
              "checkpoints": checkpoint_refs, "fixed_upstream_selection": upstream,
              "diagnostic_code": {name: reference(Path(__file__).with_name(name)) for name in helpers},
              "dataset_identity": states["initial"]["dataset_identity"],
              "training_code": states["initial"]["code_identity"],
              "loss_identity": states["initial"]["loss_identity"],
              "patch_rng": "sha256(source_sha string + spatial-source-diagnostic-v1) first8 bytes little endian; reset identically per snapshot and precision arm",
              "owners": selected}
    path = args.output / "selection.json"
    if path.exists() and read(path) != record:
        raise ValueError("Diagnostic resume identity changed")
    if not path.exists():
        json_write(path, record)
        shutil.copyfile(__file__, args.output / "executed_entry_snapshot.py")
    return selected, reference(path)


def constant_bits(native, mask, values):
    actual = np.ascontiguousarray(native[..., mask]).view(np.uint32)
    expected = np.broadcast_to(values[mask], native[..., mask].shape).copy().view(np.uint32)
    return int(np.count_nonzero(actual != expected))


def summarize_arm(done, snapshot_key):
    comparisons = [row["comparisons"][snapshot_key] for row in done]
    if not comparisons:
        return {}
    obj_keys = sorted({k for row in comparisons for k in row["objective"]})
    mean_obj = {}
    for key in obj_keys:
        vals = [row["objective"][key] for row in comparisons if key in row["objective"]]
        mean_obj[key] = float(np.mean(vals))
    return {"equal_owner_mean_objective": mean_obj,
            "equal_owner_mean_native_group_std_XYZ": np.mean([row["native_XYZ"]["mean_group_std_XYZ"] for row in comparisons], axis=0).tolist(),
            "equal_owner_mean_tile_std_XYZ": np.mean([row["native_XYZ"]["tile_std_XYZ"] for row in comparisons], axis=0).tolist(),
            "equal_owner_mean_boundary_RMS_physical10": np.mean([row["boundaries"]["boundary_RMS_physical10"] for row in comparisons], axis=0).tolist(),
            "equal_owner_mean_interior_RMS_physical10": np.mean([row["boundaries"]["interior_RMS_physical10"] for row in comparisons], axis=0).tolist(),
            "equal_owner_mean_actual_p_RMS": float(np.mean([row["geometry"]["actual_p_RMS_mean"] for row in comparisons])),
            "minimum_normal_lambda": float(np.min([row["geometry"]["lambda_min"] for row in comparisons])),
            "maximum_native_constant_bit_mismatches": max(row["constant_native_F32_bit_mismatches"] for row in comparisons),
            "maximum_unit_scalar_DC_max_abs7": np.max([row["unit4x4_DC_max_abs7"] for row in comparisons], axis=0).tolist(),
            "maximum_physical_scalar_DC_before_native7": np.max([row["physical4x4_DC_before_native_max_abs7"] for row in comparisons], axis=0).tolist(),
            "maximum_physical_scalar_DC_after_native7": np.max([row["physical4x4_DC_after_native_max_abs7"] for row in comparisons], axis=0).tolist()}


def run(args):
    started = time.monotonic()
    configure()
    if args.cpu_dry_run and torch.cuda.is_initialized():
        raise RuntimeError("CPU dry-run must not enter an existing CUDA context")
    states, checkpoint_refs, native_manifest = validate_states(args)
    selected, selection_ref = freeze_selection(args, states, checkpoint_refs, native_manifest)
    hits = training_hits(args.samples, selected)
    done, pending = [], []
    for row in selected:
        path = args.output / f"owner_{row['owner']:03d}.json"
        if path.exists():
            receipt = read(path)
            if receipt["selection_sha256"] != selection_ref["sha256"] or receipt["owner"] != row["owner"]:
                raise ValueError("Committed owner diagnostic identity changed")
            done.append(receipt)
        else:
            pending.append(row)
    device = "cpu" if args.cpu_dry_run else "cuda"
    cache_rows = {row["owner"]: row for row in native_manifest["cache_owners"]}
    lock = nullcontext() if args.cpu_dry_run else gpu_lock("oegproc-spatial-source-diagnostic", timeout_sec=5)
    fingerprints = {}
    if pending:
        with lock:
            if not args.cpu_dry_run:
                free, total = torch.cuda.mem_get_info()
                if free < 2 * GIB:
                    raise RuntimeError("Spatial diagnostic free GPU below 2GiB")
                torch.cuda.set_per_process_memory_fraction(min(2 * GIB / total, 1.))
                torch.cuda.reset_peak_memory_stats()
            models32, models64 = {}, {}
            for name, state in states.items():
                m32 = spatial_model.SpatialG().to(device).eval().requires_grad_(False)
                m32.load_state_dict(state["model_state"], strict=True)
                m64 = spatial_model.SpatialG().to(device).double().eval().requires_grad_(False)
                m64.load_state_dict(state["model_state"], strict=True)
                models32[name] = m32
                models64[name] = m64
                fingerprints[name] = {"parameters_and_styles": parameter_fingerprint(m32, state["owner_inputs"]),
                                      "bn_buffers": bn_fingerprint(m32)}
            loss_fn = SpatialSourceLoss(args.source_scale).to(device).eval().requires_grad_(False)
            if loss_fn.source_identity() != states["initial"]["loss_identity"]:
                raise ValueError("Actual frozen spatial source objective identity differs")
            with closing(Reader(args.conditions, verify_files=False)) as paid, torch.inference_mode():
                for row in pending:
                    if time.monotonic() - started > args.seconds - 4:
                        break
                    guard(args.output, started, args.seconds, not args.cpu_dry_run)
                    owner_started = time.monotonic()
                    owner = row["owner"]
                    descriptor = cache_rows[owner]
                    if descriptor != row["cache"] or Path(descriptor["path"]).stat().st_size != descriptor["bytes"]:
                        raise ValueError("Source cache descriptor/size changed")
                    with closing(NativeCacheReader(descriptor["path"])) as reader:
                        tile = reader.tile(*row["tile_xy"])
                    tx, ty = row["tile_xy"]
                    seeds_np = states["initial"]["owner_inputs"][owner]["seeds"].numpy()
                    prepared = spatial_model.prepare_inputs(paid, row["material"], tx, ty, seeds_np)
                    bounds_np = prepared["ranges"]
                    expected_normal_root = root_fields(tile["values"]).reshape(-1, 10)[:, :3]
                    expected_unit_mu, _ = source_scalar_means(tile["values"], bounds_np)
                    if (not np.array_equal(prepared["root10"][:, :3], expected_normal_root)
                            or not np.array_equal(prepared["root10"][:, 3:], expected_unit_mu.reshape(-1, 7))):
                        raise ValueError("Paid normalized root10 differs from independent source reduction")
                    roots_dev = torch.from_numpy(prepared["root10"]).to(device)
                    bounds_dev = torch.from_numpy(bounds_np).to(device)
                    mask_np, constants_np = prepared["constants"]
                    mask_dev = torch.from_numpy(mask_np).to(device)
                    constants_dev = torch.from_numpy(constants_np).to(device)
                    target = torch.from_numpy(tile["values"].transpose(2, 0, 1).copy()[None]).to(device)
                    direct, source_stats = source_reference(tile["values"])
                    source_stats["boundaries"] = boundary_statistics(target)
                    source_native = atomic_groups(tile["values"]).copy()
                    source_native[..., 3:5] = source_native[..., 3:5] * 2 - 1
                    source_stats["constant_native_F32_bit_mismatches"] = constant_bits(source_native, mask_np, constants_np)
                    seed_digest = hashlib.sha256((row["source_sha"] + "spatial-source-diagnostic-v1").encode()).digest()
                    patch_seed = int.from_bytes(seed_digest[:8], "little")
                    cond32 = [torch.from_numpy(c[None].copy()).to(device=device, dtype=torch.float32) for c in prepared["conditions"]]
                    cond64 = [c.double() for c in cond32]
                    comparisons = {}
                    input_identities = {}
                    physical_expected_mean = bounds_np[0] + (bounds_np[1] - bounds_np[0]) * prepared["root10"][:, 3:]
                    for name in ("initial", "frozen8192"):
                        item = states[name]["owner_inputs"][owner]
                        style_np = item["style"].numpy()
                        latent_np = np.concatenate((np.broadcast_to(style_np[:, None, None], (20, 12, 12)), prepared["noise"]), axis=0)
                        lat32 = torch.from_numpy(latent_np[None].copy()).to(device=device, dtype=torch.float32)
                        lat64 = lat32.double()
                        input_identities[name] = {"style": array_sha(style_np),
                                                  "seeds": array_sha(item["seeds"].numpy()),
                                                  "noise": array_sha(prepared["noise"])}
                        for arm_label, tanh_out in (("f32_eval", models32[name](lat32, cond32)),
                                                    ("f64_ref", models64[name](lat64, cond64).float())):
                            groups_tanh = image_to_groups(tanh_out[0])
                            values, diag = spatial_ranges_torch.decode(groups_tanh, roots_dev, bounds_dev, mask_dev, constants_dev)
                            candidate = groups_to_image(values)
                            rng = np.random.default_rng(patch_seed)
                            loss, terms = loss_fn(candidate, target, row["source_semantics"], owner, rng, diag, mask_dev, bounds_dev)
                            if not bool(torch.isfinite(loss)) or not all(bool(torch.isfinite(v)) for v in terms.values()):
                                raise FloatingPointError("Nonfinite registered spatial source objective")
                            native = network_to_native(values.cpu().numpy())
                            native[..., mask_np] = constants_np[mask_np]
                            consumed = physical_normal(native[..., 3:5])
                            scalar = scalar_fields(native)
                            mismatches = constant_bits(native, mask_np, constants_np)
                            if mismatches or source_stats["constant_native_F32_bit_mismatches"]:
                                raise ValueError("Paid native constant bits differ from declared source/output")
                            unit_dc = np.max(np.abs(diag["unit_scalars"].mean(dim=1).cpu().numpy() - prepared["root10"][:, 3:]), axis=0).tolist()
                            phys_dc_before = np.max(np.abs(diag["linear_scalars"].mean(dim=1).cpu().numpy() - physical_expected_mean), axis=0).tolist()
                            phys_dc_after = np.max(np.abs(scalar.mean(axis=1) - physical_expected_mean), axis=0).tolist()
                            comparisons[f"{name}_{arm_label}"] = {
                                "objective": {"total": float(loss), **{k: float(v) for k, v in terms.items()}},
                                "geometry": geometry_statistics(diag),
                                "scalar": scalar_statistics(diag),
                                "native_XYZ": xyz_statistics(consumed),
                                "pre_native_XYZ": xyz_statistics(diag["normal_XYZ"].cpu().numpy()),
                                "native_vs_direct_XYZ_max_abs": float(np.max(np.abs(consumed - physical_normal(direct[..., 3:5])))),
                                "unit4x4_DC_max_abs7": unit_dc,
                                "physical4x4_DC_before_native_max_abs7": phys_dc_before,
                                "physical4x4_DC_after_native_max_abs7": phys_dc_after,
                                "constant_mask9": mask_np.tolist(),
                                "constant_native_F32_bit_mismatches": mismatches,
                                "boundaries": boundary_statistics(candidate),
                                "tanh_sha256": array_sha(tanh_out[0].cpu().numpy()),
                                "native9_sha256": array_sha(native),
                                "patch_RNG_after": rng.bit_generator.state,
                            }
                            del values, diag, candidate
                    rng_states = [comparisons[k]["patch_RNG_after"] for k in ("initial_f32_eval", "initial_f64_ref", "frozen8192_f32_eval", "frozen8192_f64_ref")]
                    if any(s != rng_states[0] for s in rng_states[1:]):
                        raise ValueError("Patch RNG trajectory differed across diagnostic arms")
                    if input_identities["initial"]["seeds"] != input_identities["frozen8192"]["seeds"] or input_identities["initial"]["noise"] != input_identities["frozen8192"]["noise"]:
                        raise ValueError("Fixed noise identity differed between initial and frozen8192")
                    if not args.cpu_dry_run:
                        torch.cuda.synchronize()
                    result = {"owner": owner, "material": row["material"], "consumer_materials": row["consumer_materials"],
                              "selection_sha256": selection_ref["sha256"], "source_sha": row["source_sha"],
                              "tile_xy": row["tile_xy"], "source_cache_tile_sha256": tile["sha256"],
                              "valid_extent": tile["valid_extent"],
                              "training_tile_hits": hits["tile_hits"].get(str(owner)),
                              "training_owner_draws": hits["owner_totals"].get(str(owner)),
                              "source": source_stats,
                              "patch_seed_u64": patch_seed, "patch_seed_digest_hex": seed_digest.hex(),
                              "input_identities": input_identities, "comparisons": comparisons,
                              "read_receipt": prepared["read_receipt"], "seconds": time.monotonic() - owner_started,
                              "resources": guard(args.output, started, args.seconds, not args.cpu_dry_run)}
                    json_write(args.output / f"owner_{owner:03d}.json", result)
                    done.append(result)
                    del target, roots_dev, cond32, cond64
            for name in ("initial", "frozen8192"):
                if (parameter_fingerprint(models32[name], states[name]["owner_inputs"]) != fingerprints[name]["parameters_and_styles"]
                        or bn_fingerprint(models32[name]) != fingerprints[name]["bn_buffers"]):
                    raise ValueError("Diagnostic mutated immutable model parameters, styles or BN buffers")
    else:
        for name, state in states.items():
            m32 = spatial_model.SpatialG().cpu().eval().requires_grad_(False)
            m32.load_state_dict(state["model_state"], strict=True)
            fingerprints[name] = {"parameters_and_styles": parameter_fingerprint(m32, state["owner_inputs"]),
                                  "bn_buffers": bn_fingerprint(m32)}
    done.sort(key=lambda r: r["owner"])
    remaining = sorted({r["owner"] for r in selected} - {r["owner"] for r in done})
    arm_names = ("initial_f32_eval", "initial_f64_ref", "frozen8192_f32_eval", "frozen8192_f64_ref")
    summary = {"status": "COMPLETE" if not remaining else "OWNER_BOUNDARY_SEGMENT_COMPLETE",
               "protocol": PROTOCOL,
               "selection": selection_ref, "completed_owners": len(done), "remaining_owners": remaining,
               "checkpoint_refs": checkpoint_refs, "fingerprints": fingerprints,
               "training_log_hits": {"samples_present": hits["samples_present"], "samples_ref": hits.get("samples_ref"),
                                     "selected_tiles_sampled_count": sum(1 for r in done if (r.get("training_tile_hits") or 0) > 0)},
               "comparisons": {arm: summarize_arm(done, arm) for arm in arm_names},
               "equal_owner_source_native_group_std_XYZ": np.mean([r["source"]["direct_native_XYZ"]["mean_group_std_XYZ"] for r in done], axis=0).tolist() if done else [],
               "equal_owner_source_tile_std_XYZ": np.mean([r["source"]["direct_native_XYZ"]["tile_std_XYZ"] for r in done], axis=0).tolist() if done else [],
               "equal_owner_source_boundary_RMS_physical10": np.mean([r["source"]["boundaries"]["boundary_RMS_physical10"] for r in done], axis=0).tolist() if done else [],
               "equal_owner_source_interior_RMS_physical10": np.mean([r["source"]["boundaries"]["interior_RMS_physical10"] for r in done], axis=0).tolist() if done else [],
               "owner_receipts": [reference(args.output / f"owner_{r['owner']:03d}.json") for r in done],
               "model_and_bn_unchanged": True, "CUDA_initialized": torch.cuda.is_initialized(),
               "resources": guard(args.output, started, args.seconds, not args.cpu_dry_run),
               "scope": "Registered SpatialSourceLoss (4-scale OT + physical alpha BCE + aligned physical10 MSE) and native source diagnostics across F32 eval and F64 reference; no optimizer, fitting, private evaluator or quality gate"}
    if args.cpu_dry_run and summary["CUDA_initialized"]:
        raise RuntimeError("CPU dry-run initialized CUDA")
    json_write(args.output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--initial", type=Path, default=WORK / "spatial_training_v1/initial.pt")
    parser.add_argument("--initial-sha256")
    parser.add_argument("--final", type=Path, default=WORK / "spatial_training_v1/frozen_step_8192.pt")
    parser.add_argument("--final-sha256", required=True)
    parser.add_argument("--selection", type=Path, default=WORK / "g_source_diagnostic_v2/selection.json")
    parser.add_argument("--conditions", type=Path, default=WORK / "spatial_conditions_v1/bundle/manifest.json")
    parser.add_argument("--native-manifest", type=Path, default=WORK / "g_data_full_v1/manifest.json")
    parser.add_argument("--source-scale", type=Path, default=WORK / "field_source_scale_v2/manifest.json")
    parser.add_argument("--samples", type=Path, default=WORK / "spatial_training_v1/samples.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    args.seconds = args.seconds if args.seconds is not None else (60. if args.cpu_dry_run else 300.)
    limit = 60 if args.cpu_dry_run else 300
    if not 0 < args.seconds <= limit:
        raise ValueError("Requested diagnostic time exceeds registered segment budget")
    args.output = (args.output or WORK / ("spatial_source_diagnostic_cpu_dryrun_v1" if args.cpu_dry_run else "spatial_source_diagnostic_v1")).resolve()
    args.output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with writer_lock(args.output):
            report = run(args)
    except BaseException as exc:
        json_write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(exc),
                    "diagnostic_code": reference(__file__), "policy": "committed owner results remain resumable"})
        raise
    print(json.dumps({"status": report["status"], "owners": report["completed_owners"],
                      "resources": report["resources"], "summary": reference(args.output / "summary.json")}))


if __name__ == "__main__":
    main()
