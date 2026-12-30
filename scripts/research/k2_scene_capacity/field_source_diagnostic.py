"""Pre-registered initial/final shared-field source diagnostics.

Protocol eb290ed8. Only immutable step0/8192 states and the fixed 57-source
selection are consumed. No optimizer, fitting, private view/image or score.
CPU dry-run reads initial only and never initializes CUDA. Full GPU execution
requires the final immutable checkpoint SHA supplied after training releases.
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
import time

import numpy as np
import torch

from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes, writer_lock
from g_model import NoiseTileCache
from field_model import FieldG, features_numpy, groups_to_nchw
from field_numpy import network_to_native
from field_loss import FieldSourceLoss, EXECUTION_PROTOCOL
from field_train import noise_inputs, boundary_statistics, scalar_statistics, initialize_inputs
from joint_conditions import Reader
from joint_train import constants, geometry_statistics, json_write, state_fingerprint
from joint_source import atomic_groups, root_fields, physical_normal
from joint_source_diagnostic import source_reference, xyz_statistics, scalar_fields

PROTOCOL = "eb290ed8f78d0d5cc4966eca936aba86cef9fe75"
EXPECTED_EXECUTION = "9b1c5bf11bc5525f40a26908042d04143fc53756"
SELECTION_SHA = "5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a"
NATIVE_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
FORMAT = "oegproc-shared-leaf-field-training-v1"
GIB = 2**30


def read(path):
    return json.loads(Path(path).read_bytes())


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def guard(output, started, seconds, gpu):
    result = {"elapsed_s": time.monotonic() - started, "RSS_B": rss_bytes(),
              "free_disk_B": shutil.disk_usage(output).free,
              "output_B": sum(path.stat().st_size for path in output.rglob("*") if path.is_file())}
    if result["RSS_B"] > 3 * GIB or result["free_disk_B"] < 40 * GIB or result["output_B"] > 8 * 2**20:
        raise RuntimeError("Field diagnostic memory/disk bound " + str(result))
    if result["elapsed_s"] > seconds:
        raise TimeoutError("Diagnostic segment time limit " + str(result))
    if gpu:
        result.update(GPU_peak_allocated_B=torch.cuda.max_memory_allocated(),
                      GPU_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(result["GPU_peak_allocated_B"], result["GPU_peak_reserved_B"]) > 2 * GIB:
            raise RuntimeError("Field diagnostic GPU exceeds2GiB")
    return result


def validate_states(args):
    if EXECUTION_PROTOCOL != EXPECTED_EXECUTION:
        raise ValueError("Diagnostic requires the frozen v2 batched-four objective")
    if args.initial.name != "initial.pt":
        raise ValueError("Initial diagnostics require the immutable initial.pt file")
    paths = {"initial": args.initial}
    if not args.cpu_dry_run:
        if not args.final_sha256 or len(args.final_sha256) != 64:
            raise ValueError("Full diagnostic requires the externally frozen final SHA")
        if args.final.name != "frozen_step_8192.pt":
            raise ValueError("Only immutable frozen_step_8192.pt is accepted, no live checkpoint")
        paths["frozen8192"] = args.final
    references = {name: reference(path) for name, path in paths.items()}
    if not args.cpu_dry_run and references["frozen8192"]["sha256"] != args.final_sha256.lower():
        raise ValueError("Final immutable checkpoint SHA mismatch")
    if args.initial_sha256 and references["initial"]["sha256"] != args.initial_sha256.lower():
        raise ValueError("Initial immutable checkpoint SHA mismatch")
    states = {name: torch.load(path, map_location="cpu", weights_only=True) for name, path in paths.items()}
    native = read(args.native_manifest)
    if reference(args.native_manifest)["sha256"] != NATIVE_SHA:
        raise ValueError("Frozen native source manifest changed")
    scale = read(args.source_scale)
    dataset_identity = {"conditions_manifest": reference(args.conditions),
                        "native_manifest": reference(args.native_manifest), "native_identity": native["identity"],
                        "constants_packet": reference(args.constants),
                        "constants_cohort_manifest": reference(args.constants.with_name("cohort.json")),
                        "source_scale": reference(args.source_scale), "source_scale_identity": scale["identity"]}
    initial = states["initial"]
    owners = sorted(initial["owner_inputs"])
    if len(owners) != 57:
        raise ValueError("Expected the actual57 nonconstant optimization owners")
    initialized = initialize_inputs(owners)
    for owner in owners:
        for key in ("style", "matrices", "seeds"):
            if not torch.equal(initial["owner_inputs"][owner][key], initialized[owner][key]):
                raise ValueError("Initial input differs from original fixed initialization")
    for name, state in states.items():
        expected_step = 0 if name == "initial" else 8192
        if state["format"] != FORMAT or state["step"] != expected_step or state["dataset_identity"] != dataset_identity:
            raise ValueError("Immutable format/step/source identity mismatch " + name)
        if sorted(state["owner_inputs"]) != owners:
            raise ValueError("Checkpoint owner coverage changed")
        if sum(state["owner_updates"].values()) != expected_step:
            raise ValueError("Checkpoint actual optimizer count mismatch")
        for key in ("protocol", "code_identity", "loss_identity", "config"):
            if state[key] != initial[key]:
                raise ValueError("Initial/final nonparameter identity differs " + key)
        if state["loss_identity"]["execution_protocol_commit"] != EXPECTED_EXECUTION:
            raise ValueError("Checkpoint belongs to an earlier loss execution")
        for code, expected in state["code_identity"].items():
            if reference(Path(__file__).with_name(code))["sha256"] != expected["sha256"]:
                raise ValueError("Frozen training implementation changed " + code)
        for owner in owners:
            for key in ("matrices", "seeds"):
                if not torch.equal(state["owner_inputs"][owner][key], initial["owner_inputs"][owner][key]):
                    raise ValueError("Frozen noise input was modified " + key)
    return states, references, native


def freeze_selection(args, states, checkpoint_refs, native):
    upstream = reference(args.selection)
    if upstream["sha256"] != SELECTION_SHA:
        raise ValueError("Pre-registered57 source selection SHA changed")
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
        raise ValueError("Full diagnostic preserves all registered57 owners")
    protocol = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                      cwd=REPO_ROOT, timeout=15)
    helpers = ("field_source_diagnostic.py", "joint_source_diagnostic.py", "joint_source.py")
    record = {"format": "OEG_FIELD_SOURCE_DIAGNOSTIC_SELECTION_V1",
              "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol).hexdigest()},
              "mode": "CPU_INITIAL_DRY_RUN" if args.cpu_dry_run else "FROZEN_INITIAL_FINAL",
              "checkpoints": checkpoint_refs, "fixed_upstream_selection": upstream,
              "diagnostic_code": {name: reference(Path(__file__).with_name(name)) for name in helpers},
              "dataset_identity": states["initial"]["dataset_identity"],
              "training_code": states["initial"]["code_identity"],
              "loss_identity": states["initial"]["loss_identity"],
              "patch_rng": "sha256(source_sha string + field-source-diagnostic-v1) first8 bytes little endian; reset per snapshot",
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


def loss_summary(done, snapshots):
    result = {}
    for name in snapshots:
        comparisons = [row["comparisons"][name] for row in done]
        if not comparisons:
            result[name] = {}
            continue
        result[name] = {"equal_owner_mean_objective": {key: float(np.mean([row["objective"][key] for row in comparisons]))
                                                              for key in comparisons[0]["objective"]},
                        "equal_owner_mean_native_group_std_XYZ": np.mean([row["native_XYZ"]["mean_group_std_XYZ"] for row in comparisons], axis=0).tolist(),
                        "equal_owner_mean_boundary_RMS_physical10": np.mean([row["boundaries"]["boundary_RMS_physical10"] for row in comparisons], axis=0).tolist(),
                        "equal_owner_mean_interior_RMS_physical10": np.mean([row["boundaries"]["interior_RMS_physical10"] for row in comparisons], axis=0).tolist(),
                        "equal_owner_mean_actual_p_RMS": float(np.mean([row["geometry"]["actual_p_RMS_mean"] for row in comparisons])),
                        "maximum_native_constant_bit_mismatches": max(row["constant_native_F32_bit_mismatches"] for row in comparisons),
                        "maximum_scalar_DC_before_native7": np.max([row["scalar4x4_DC_before_native_max_abs7"] for row in comparisons], axis=0).tolist(),
                        "maximum_scalar_DC_after_native7": np.max([row["scalar4x4_DC_after_native_max_abs7"] for row in comparisons], axis=0).tolist()}
    return result


def run(args):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.cpu_dry_run and torch.cuda.is_initialized():
        raise RuntimeError("CPU dry-run must not enter an existing CUDA context")
    states, checkpoint_refs, native_manifest = validate_states(args)
    selected, selection_ref = freeze_selection(args, states, checkpoint_refs, native_manifest)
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
    exact = constants(args.constants)
    cache_rows = {row["owner"]: row for row in native_manifest["cache_owners"]}
    lock = nullcontext() if args.cpu_dry_run else gpu_lock("oegproc-field-source-diagnostic", timeout_sec=5)
    fingerprints = {}
    if pending:
        with lock:
            if not args.cpu_dry_run:
                free, total = torch.cuda.mem_get_info()
                if free < 2 * GIB:
                    raise RuntimeError("Diagnostic free GPU below2GiB")
                torch.cuda.set_per_process_memory_fraction(min(2 * GIB / total, 1.))
                torch.cuda.reset_peak_memory_stats()
            models = {}
            for name, state in states.items():
                model = FieldG().to(device).eval().requires_grad_(False)
                model.load_state_dict(state["model_state"], strict=True)
                models[name] = model
                fingerprints[name] = {"model_weights": state_fingerprint(model, {}),
                                      "model_and_owner_inputs": state_fingerprint(model, state["owner_inputs"])}
            loss_fn = FieldSourceLoss(args.source_scale).to(device).eval().requires_grad_(False)
            if loss_fn.source_identity() != states["initial"]["loss_identity"]:
                raise ValueError("Actual frozen source objective identity differs")
            noise_cache = NoiseTileCache(capacity_bytes=16 * 2**20)
            with closing(Reader(args.conditions, verify_files=False)) as paid, torch.inference_mode():
                for row in pending:
                    if time.monotonic() - started > args.seconds - 2:
                        break
                    guard(args.output, started, args.seconds, not args.cpu_dry_run)
                    owner_started = time.monotonic()
                    owner = row["owner"]
                    descriptor = cache_rows[owner]
                    if descriptor != row["cache"] or Path(descriptor["path"]).stat().st_size != descriptor["bytes"]:
                        raise ValueError("Source cache descriptor/size changed")
                    # Entry decompression validates the selected raw block SHA.
                    # No full multi-gigabyte owner-cache rehash is performed.
                    with closing(NativeCacheReader(descriptor["path"])) as reader:
                        tile = reader.tile(*row["tile_xy"])
                    tx, ty = row["tile_xy"]
                    yy, xx = np.mgrid[ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
                    anchors = np.column_stack((xx.ravel() * 4, yy.ravel() * 4))
                    condition = paid.query(row["material"], anchors)
                    if not np.array_equal(condition["root10"], root_fields(tile["values"]).reshape(-1, 10)):
                        raise ValueError("Paid root differs from independent source reduction")
                    roots = torch.from_numpy(condition["root10"]).to(device)
                    target = torch.from_numpy(tile["values"].transpose(2, 0, 1).copy()[None]).to(device)
                    mask = exact[owner]["mask"].to(device)
                    constant_native = exact[owner]["native"].to(device)
                    direct, source_stats = source_reference(tile["values"])
                    source_stats["boundaries"] = boundary_statistics(target)
                    source_native = atomic_groups(tile["values"]).copy()
                    source_native[..., 3:5] = source_native[..., 3:5] * 2 - 1
                    mask_np = exact[owner]["mask"].numpy()
                    constants_np = exact[owner]["native"].numpy()
                    source_stats["constant_native_F32_bit_mismatches"] = constant_bits(source_native, mask_np, constants_np)
                    seed_digest = hashlib.sha256((row["source_sha"] + "field-source-diagnostic-v1").encode()).digest()
                    patch_seed = int.from_bytes(seed_digest[:8], "little")
                    comparisons = {}
                    input_identities = {}
                    for name, model in models.items():
                        state = states[name]
                        item = state["owner_inputs"][owner]
                        raw_noise = noise_cache.get({key: item[key].numpy() for key in ("matrices", "seeds")},
                                                    row["native_shape"], tx * 128, ty * 128)
                        anchor_noise, leaves = noise_inputs(raw_noise)
                        features = features_numpy(item["style"].numpy(), anchor_noise, condition["context90"])
                        values, diag = model(torch.from_numpy(features).to(device), roots,
                                             torch.from_numpy(leaves.copy()).to(device), mask, constant_native)
                        candidate = groups_to_nchw(values, 128, 128)
                        rng = np.random.default_rng(patch_seed)
                        loss, terms = loss_fn(candidate, target, row["source_semantics"], owner, rng, diag, mask)
                        if not bool(torch.isfinite(loss)) or not all(bool(torch.isfinite(value)) for value in terms.values()):
                            raise FloatingPointError("Nonfinite registered source objective")
                        native = network_to_native(values.cpu().numpy())
                        consumed = physical_normal(native[..., 3:5])
                        scalar = scalar_fields(native)
                        mismatches = constant_bits(native, mask_np, constants_np)
                        if mismatches or source_stats["constant_native_F32_bit_mismatches"]:
                            raise ValueError("Paid native constant bits differ from declared source/output")
                        comparisons[name] = {"objective": {"total": float(loss), **{key: float(value) for key, value in terms.items()}},
                            "geometry": geometry_statistics(diag), "scalar": scalar_statistics(diag),
                            "native_XYZ": xyz_statistics(consumed),
                            "pre_native_XYZ": xyz_statistics(diag["normal_XYZ"].cpu().numpy()),
                            "native_vs_direct_XYZ_max_abs": float(np.max(np.abs(consumed - physical_normal(direct[..., 3:5])))),
                            "scalar4x4_DC_before_native_max_abs7": np.max(np.abs(diag["linear_scalars"].mean(dim=1).cpu().numpy() - condition["root10"][:, 3:]), axis=0).tolist(),
                            "scalar4x4_DC_after_native_max_abs7": np.max(np.abs(scalar.mean(axis=1) - condition["root10"][:, 3:]), axis=0).tolist(),
                            "constant_mask9": mask_np.tolist(), "constant_native_F32_bit_mismatches": mismatches,
                            "boundaries": boundary_statistics(candidate),
                            "raw_leaf9_sha256": array_sha(diag["raw_leaf9"].cpu().numpy()),
                            "native9_sha256": array_sha(native),
                            "patch_RNG_after": rng.bit_generator.state}
                        input_identities[name] = {"style": array_sha(item["style"].numpy()),
                            "matrices": array_sha(item["matrices"].numpy()), "seeds": array_sha(item["seeds"].numpy()),
                            "anchor_noise": array_sha(anchor_noise), "leaf_noise": array_sha(leaves),
                            "features": array_sha(features)}
                        del values, diag, candidate
                    if len(comparisons) == 2:
                        if comparisons["initial"]["patch_RNG_after"] != comparisons["frozen8192"]["patch_RNG_after"]:
                            raise ValueError("Initial/final patch RNG path differed")
                        for key in ("matrices", "seeds", "anchor_noise", "leaf_noise"):
                            if input_identities["initial"][key] != input_identities["frozen8192"][key]:
                                raise ValueError("Initial/final fixed noise identity differed")
                    if not args.cpu_dry_run:
                        torch.cuda.synchronize()
                    result = {"owner": owner, "material": row["material"], "consumer_materials": row["consumer_materials"],
                              "selection_sha256": selection_ref["sha256"], "source_sha": row["source_sha"],
                              "tile_xy": row["tile_xy"], "source_cache_tile_sha256": tile["sha256"],
                              "valid_extent": tile["valid_extent"], "source": source_stats,
                              "patch_seed_u64": patch_seed, "patch_seed_digest_hex": seed_digest.hex(),
                              "input_identities": input_identities, "comparisons": comparisons,
                              "read_receipt": condition["read_receipt"], "seconds": time.monotonic() - owner_started,
                              "resources": guard(args.output, started, args.seconds, not args.cpu_dry_run)}
                    json_write(args.output / f"owner_{owner:03d}.json", result)
                    done.append(result)
                    del target, roots
            for name, model in models.items():
                if state_fingerprint(model, states[name]["owner_inputs"]) != fingerprints[name]["model_and_owner_inputs"]:
                    raise ValueError("Diagnostic changed immutable model/input values")
    else:
        # A completed resumable run still reports its immutable fingerprints.
        # Reconstructing CPU modules here needs no source read or GPU context.
        for name, state in states.items():
            model = FieldG().eval().requires_grad_(False)
            model.load_state_dict(state["model_state"], strict=True)
            fingerprints[name] = {"model_weights": state_fingerprint(model, {}),
                                  "model_and_owner_inputs": state_fingerprint(model, state["owner_inputs"])}
    done.sort(key=lambda row: row["owner"])
    remaining = sorted({row["owner"] for row in selected} - {row["owner"] for row in done})
    summary = {"status": "COMPLETE" if not remaining else "OWNER_BOUNDARY_SEGMENT_COMPLETE",
               "selection": selection_ref, "completed_owners": len(done), "remaining_owners": remaining,
               "checkpoint_refs": checkpoint_refs, "fingerprints": fingerprints,
               "comparisons": loss_summary(done, states),
               "equal_owner_source_native_group_std_XYZ": np.mean([row["source"]["direct_native_XYZ"]["mean_group_std_XYZ"] for row in done], axis=0).tolist() if done else [],
               "equal_owner_source_boundary_RMS_physical10": np.mean([row["source"]["boundaries"]["boundary_RMS_physical10"] for row in done], axis=0).tolist() if done else [],
               "owner_receipts": [reference(args.output / f"owner_{row['owner']:03d}.json") for row in done],
               "model_and_inputs_unchanged": True, "CUDA_initialized": torch.cuda.is_initialized(),
               "resources": guard(args.output, started, args.seconds, not args.cpu_dry_run),
               "scope": "registered original4OT+alpha and native source diagnostics; no optimizer, fitting, private evaluator, quality gate or extra training"}
    if args.cpu_dry_run and summary["CUDA_initialized"]:
        raise RuntimeError("CPU dry-run initialized CUDA")
    json_write(args.output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-dry-run", action="store_true")
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--initial", type=Path, default=WORK / "field_training_v2/initial.pt")
    parser.add_argument("--initial-sha256")
    parser.add_argument("--final", type=Path, default=WORK / "field_training_v2/frozen_step_8192.pt")
    parser.add_argument("--final-sha256")
    parser.add_argument("--selection", type=Path, default=WORK / "g_source_diagnostic_v2/selection.json")
    parser.add_argument("--conditions", type=Path, default=WORK / "joint_conditions_v1/bundle/manifest.json")
    parser.add_argument("--constants", type=Path, default=WORK / "joint_constants_v1/bundle/constants.bin")
    parser.add_argument("--native-manifest", type=Path, default=WORK / "g_data_full_v1/manifest.json")
    parser.add_argument("--source-scale", type=Path, default=WORK / "field_source_scale_v2/manifest.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    args.seconds = args.seconds if args.seconds is not None else (30. if args.cpu_dry_run else 300.)
    limit = 30 if args.cpu_dry_run else 300
    if not 0 < args.seconds <= limit:
        raise ValueError("Requested diagnostic time exceeds registered segment budget")
    args.output = (args.output or WORK / ("field_source_diagnostic_cpu_initial_v2" if args.cpu_dry_run else "field_source_diagnostic_v1")).resolve()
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
