"""Resumable whole-cohort (60 materials / 58 unique owners) streaming GPU compiler for SC-VRP.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Two-stage bounded-VRAM (<1.4 GiB) scene compilation under oegproc.bc_tail.gpu_lock (<=300s segments):
  1. Diverse 12-owner Bistro basis joint training of ONE shared IEEE FP16 SCVRPSharedDecoder (0 B per-material
     neural weights), or loading a pre-trained shared decoder checkpoint.
  2. Streaming per-owner GPU latent compilation across all 58 unique owners (60 closed-group cohort bindings,
     411,045,888 logical texels) with union UV safety masks, heterogeneous complexity-proportional /4-cell
     allocation, 100%-coverage full-tile STE refinement, shared 8 KiB Zstd dictionary, and complete paid
     OEG_SC_VRP_BUNDLE_V1 serialization.
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "2"

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import zstandard as zstd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/research/k2_scene_capacity"))
sys.path.insert(0, str(ROOT / "src"))

from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes, writer_lock
from spatial_conditions import Reader as ConditionsReader

from sc_vrp_numpy import (
    CHUNK_NATIVE,
    CHUNK_Y4,
    CHUNK_Z8,
    CHUNK_Z16,
    PYR14_CHANNELS,
    Y4_CHANNELS,
    Z16_CHANNELS,
    build_raw_chunk_candidates,
    build_raw_v3_pyramid_chunk,
    build_raw_v4_pyramid_chunk,
    decode_p1_u12_table_b64,
    encode_p1_u12_table_b64,
    finalize_chunk_from_candidates,
    finalize_v3_pyramid_chunk,
    finalize_v4_pyramid_chunk,
    fit_binary_mask_rans16_table,
    pack_material_stream,
)
from sc_vrp_model import (
    DECODER_PRESETS,
    MaterialLatentField,
    SCVRPSharedDecoder,
    SCVRPSourceLoss,
    decoder_dims_from_state_dict,
    evaluate_rotated_pcg_batch_torch,
    inpaint_mask_foreground_u16,
    load_pulse_soap_class,
    lock_cohort_structural_cells_,
)
from sc_vrp_train import (
    CAPACITY_WORK,
    CONDITIONS_MANIFEST_SHA,
    DEFAULT_OUT,
    GIB,
    NATIVE_MANIFEST_SHA,
    PROTOCOL,
    _atomic_save_torch,
    _compute_uv_safe_mask4,
    _derive_pcg_seeds,
    _json_write,
    _load_owner_u16_texture,
)

# 12 diverse Bistro basis materials spanning 4K masonry/concrete/cobble, 2K wood/plaster/metal/brick, and all 3 MASK owners
DEFAULT_BASIS_MATERIALS = [2, 4, 5, 8, 12, 15, 18, 24, 60, 87, 207, 215]
FULL_BISTRO_LOGICAL_TEXELS = 1_050_988_544


def _is_binary_alpha_u16(tex_u16: np.ndarray, row_meta: dict[str, Any], m9: np.ndarray) -> bool:
    """Source-only check: True iff MASK Aux channel is a true 1-bit binary bitmap (<0.5% anti-aliased transition texels)."""
    if row_meta["source_semantics"].get("alpha_mode") != "MASK" or bool(m9[8]):
        return False
    a = tex_u16[:, :, 8]
    semi_frac = float(np.mean((a > 655) & (a < 64880)))
    return semi_frac < 0.005


def _serialize_cached_owners_bundle(
    decoder: SCVRPSharedDecoder,
    materials_meta: list[dict[str, Any]],
    owner_to_rep: dict[int, int],
    owner_cache_dir: Path,
    bundle_dir: Path,
) -> dict[str, Any]:
    """Assemble complete OEG_SC_VRP_BUNDLE_V1 paid directory from per-owner quantized .npz caches."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "code").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "latents").mkdir(parents=True, exist_ok=True)

    for fname in ("sc_vrp_decode.py", "sc_vrp_numpy.py"):
        raw = (HERE / fname).read_bytes().replace(b"\r\n", b"\n")
        (bundle_dir / "code" / fname).write_bytes(raw)

    decoder.snap_weights_to_fp16_()
    spec_dict, bin_bytes = decoder.export_fp16_bytes()
    spec_rel = "model/shared_decoder_spec.json"
    bin_rel = "model/shared_decoder_fp16.bin"
    _json_write(bundle_dir / spec_rel, spec_dict)
    (bundle_dir / bin_rel).write_bytes(bin_bytes)

    is_v3_bundle = decoder.is_v3
    is_v5_bundle = bool(getattr(decoder, "ycocg_skip", False))
    owner_raw_cands: dict[int, list] = {}
    owner_headers: dict[int, dict[str, Any]] = {}
    owner_diag_raw: dict[int, dict[str, float]] = {}
    dict_samples: list[bytes] = []

    for owner_id in sorted(owner_to_rep):
        npz_path = owner_cache_dir / f"owner_{owner_id:03d}.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as npz:
            hdr = json.loads(str(npz["header_json"]))
            is_const_all = bool(np.asarray(hdr["const_mask9"], dtype=bool).all())
            owner_headers[owner_id] = hdr
            if is_v3_bundle:
                z16_q = npz["zq"]
                z8_q = npz["z8q"]
                z4_q = npz["z4q"]
                has_exact_a = bool(hdr.get("has_exact_alpha_mask", False)) and ("alpha_mask_u8" in npz)
                alpha_full = npz["alpha_mask_u8"] if has_exact_a else None
                alpha_p1 = decode_p1_u12_table_b64(hdr["alpha_p1_u12_zstd_b64"]) if has_exact_a else None
                owner_diag_raw[owner_id] = {
                    "active_y4_cells_fraction": 0.0 if is_const_all else float(np.mean(np.any(z4_q != 0, axis=0))),
                    "y4_fine_nonzero_fraction": 0.0 if is_const_all else float(np.mean(z4_q != 0)),
                    "y4_meso_nonzero_fraction": 0.0 if is_const_all else float(np.mean(z8_q != 0)),
                    "has_exact_alpha_mask": has_exact_a,
                }
                if is_const_all:
                    owner_raw_cands[owner_id] = [None]
                    continue
                h, w, _ = hdr["native_shape"]
                gh, gw = h // CHUNK_NATIVE, w // CHUNK_NATIVE
                base_arr = np.asarray(hdr.get("z16_base_i16", [0] * Z16_CHANNELS), dtype=np.int16)
                cands_list = []
                for cy in range(gh):
                    for cx in range(gw):
                        zc = z16_q[:, cy * CHUNK_Z16:(cy + 1) * CHUNK_Z16, cx * CHUNK_Z16:(cx + 1) * CHUNK_Z16]
                        z8c = z8_q[:, cy * CHUNK_Z8:(cy + 1) * CHUNK_Z8, cx * CHUNK_Z8:(cx + 1) * CHUNK_Z8]
                        z4c = z4_q[:, cy * CHUNK_Y4:(cy + 1) * CHUNK_Y4, cx * CHUNK_Y4:(cx + 1) * CHUNK_Y4]
                        ablk = (
                            alpha_full[cy * CHUNK_NATIVE:(cy + 1) * CHUNK_NATIVE, cx * CHUNK_NATIVE:(cx + 1) * CHUNK_NATIVE]
                            if alpha_full is not None
                            else None
                        )
                        cv3 = (
                            build_raw_v4_pyramid_chunk(zc, z8c, z4c, base_arr, alpha_blk_u8=ablk, alpha_p1_u12=alpha_p1)
                            if is_v5_bundle
                            else build_raw_v3_pyramid_chunk(zc, z8c, z4c)
                        )
                        cands_list.append(cv3)
                        if cv3 is not None:
                            dict_samples.append(cv3[1])
                owner_raw_cands[owner_id] = cands_list
            else:
                zq = npz["zq"]
                yq = npz["yq"]
                owner_diag_raw[owner_id] = {
                    "active_y4_cells_fraction": 0.0 if is_const_all else float(np.mean(np.any(yq != 0, axis=0))),
                    "y4_fine_nonzero_fraction": 0.0 if is_const_all else float(np.mean(yq[8:] != 0)),
                    "y4_meso_nonzero_fraction": 0.0 if is_const_all else float(np.mean(yq[:8] != 0)),
                }
                if is_const_all:
                    owner_raw_cands[owner_id] = [None]
                    continue
                h, w, _ = hdr["native_shape"]
                gh, gw = h // CHUNK_NATIVE, w // CHUNK_NATIVE
                cands_list = []
                for cy in range(gh):
                    for cx in range(gw):
                        zc = zq[:, cy * CHUNK_Z16:(cy + 1) * CHUNK_Z16, cx * CHUNK_Z16:(cx + 1) * CHUNK_Z16]
                        yc = yq[:, cy * CHUNK_Y4:(cy + 1) * CHUNK_Y4, cx * CHUNK_Y4:(cx + 1) * CHUNK_Y4]
                        cand = build_raw_chunk_candidates(zc, yc)
                        cands_list.append(cand)
                        if cand is not None:
                            dict_samples.append(cand[1][1])
                owner_raw_cands[owner_id] = cands_list

    fin_fn = finalize_v4_pyramid_chunk if is_v5_bundle else (finalize_v3_pyramid_chunk if is_v3_bundle else finalize_chunk_from_candidates)
    comp_plain = zstd.ZstdCompressor(level=19)
    plain_blobs_by_owner: dict[int, list[bytes]] = {}
    plain_total = 0
    for owner_id, cands_list in owner_raw_cands.items():
        blobs = [fin_fn(c, comp_plain) for c in cands_list]
        plain_blobs_by_owner[owner_id] = blobs
        plain_total += sum(len(b) for b in blobs)

    use_dict_bytes: bytes | None = None
    chosen_blobs_by_owner = plain_blobs_by_owner
    if len(dict_samples) >= 32:
        if len(dict_samples) > 2048:
            step_s = max(1, len(dict_samples) // 2048)
            train_samples = dict_samples[::step_s][:2048]
        else:
            train_samples = dict_samples
        try:
            trained_dict = zstd.train_dictionary(8192, train_samples)
            raw_dict = trained_dict.as_bytes()
            comp_dict = zstd.ZstdCompressor(level=19, dict_data=zstd.ZstdCompressionDict(raw_dict))
            dict_blobs_by_owner: dict[int, list[bytes]] = {}
            dict_total = len(raw_dict)
            for owner_id, cands_list in owner_raw_cands.items():
                blobs = [fin_fn(c, comp_dict) for c in cands_list]
                dict_blobs_by_owner[owner_id] = blobs
                dict_total += sum(len(b) for b in blobs)
            if dict_total + 128 < plain_total:
                use_dict_bytes = raw_dict
                chosen_blobs_by_owner = dict_blobs_by_owner
        except Exception:
            pass

    zdict_rel: str | None = None
    if use_dict_bytes is not None:
        zdict_rel = "model/latent_zstd.dict"
        (bundle_dir / zdict_rel).write_bytes(use_dict_bytes)

    owner_chunk_rel: dict[int, str] = {}
    owner_stats: dict[int, dict[str, Any]] = {}
    for owner_id in sorted(owner_headers):
        hdr = owner_headers[owner_id]
        h, w, _ = hdr["native_shape"]
        blobs = chosen_blobs_by_owner[owner_id]
        zero_chunks = sum(1 for b in blobs if len(b) == 8)
        stream_bytes = pack_material_stream(hdr, blobs)
        rel = f"latents/owner_{owner_id:03d}.scvrp"
        (bundle_dir / rel).write_bytes(stream_bytes)
        owner_chunk_rel[owner_id] = rel
        owner_stats[owner_id] = {
            "stream_bytes": len(stream_bytes),
            "chunks_total": len(blobs),
            "zero_chunks": zero_chunks,
            **owner_diag_raw[owner_id],
            "bpp_latent_only": float(len(stream_bytes) * 8.0 / (h * w)),
        }

    manifest_materials = []
    logical_texels = 0
    for row in materials_meta:
        mi = int(row["material"])
        owner = int(row["owner"])
        if owner not in owner_chunk_rel:
            continue
        logical_texels += int(row["native_shape"][0]) * int(row["native_shape"][1])
        manifest_materials.append({
            "material": mi,
            "owner": owner,
            "native_shape": list(row["native_shape"]),
            "source_sha256": row["source_sha"],
            "source_semantics": row["source_semantics"],
            "chunks_file": owner_chunk_rel[owner],
        })

    files_ledger: dict[str, dict[str, Any]] = {}
    files_sum = 0
    for fpath in sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p.name != "manifest.json"):
        rel = fpath.relative_to(bundle_dir).as_posix()
        ref_info = reference(fpath)
        files_ledger[rel] = {"bytes": ref_info["bytes"], "sha256": ref_info["sha256"]}
        files_sum += int(ref_info["bytes"])

    manifest_obj: dict[str, Any] = {
        "schema": "OEG_SC_VRP_BUNDLE_V1",
        "protocol": PROTOCOL,
        "native_variant": "sc-vrp-fp16-coupled-adaln-v1",
        "decoder": "code/sc_vrp_decode.py",
        "shared_decoder_spec": spec_rel,
        "shared_decoder_weights": bin_rel,
        "zstd_dict": zdict_rel,
        "complete_cohort": len(manifest_materials) == 60,
        "full_Bistro_encoded": False,
        "cohort_logical_texels": logical_texels,
        "manifest_bytes": 0,
        "files_bytes": files_sum,
        "actual_paid_bytes": 0,
        "cohort_bpp": 0.0,
        "owner_latent_diagnostics": {str(k): v for k, v in sorted(owner_stats.items())},
        "materials": manifest_materials,
        "files": files_ledger,
    }
    for _ in range(12):
        draft = (json.dumps(manifest_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
        m_len = len(draft)
        tot = files_sum + m_len
        bpp = round(float(tot * 8.0 / logical_texels), 10)
        if manifest_obj["manifest_bytes"] == m_len and manifest_obj["actual_paid_bytes"] == tot and manifest_obj["cohort_bpp"] == bpp:
            break
        manifest_obj["manifest_bytes"] = m_len
        manifest_obj["actual_paid_bytes"] = tot
        manifest_obj["cohort_bpp"] = bpp
    else:
        draft0 = json.dumps(manifest_obj, indent=2, allow_nan=False)
        target_m = len(draft0.encode("utf-8")) + 16
        tot = files_sum + target_m
        manifest_obj["manifest_bytes"] = target_m
        manifest_obj["actual_paid_bytes"] = tot
        manifest_obj["cohort_bpp"] = round(float(tot * 8.0 / logical_texels), 10)
        draft1 = json.dumps(manifest_obj, indent=2, allow_nan=False).encode("utf-8")
        pad_n = target_m - 1 - len(draft1)
        final_bytes = draft1 + (b" " * pad_n) + b"\n"
        (bundle_dir / "manifest.json").write_bytes(final_bytes)
        return {
            "manifest": reference(bundle_dir / "manifest.json"),
            "actual_paid_bytes": manifest_obj["actual_paid_bytes"],
            "cohort_logical_texels": logical_texels,
            "cohort_bpp": manifest_obj["cohort_bpp"],
            "shared_decoder_fp16_bytes": len(bin_bytes),
            "owner_stats": owner_stats,
        }

    final_bytes = (json.dumps(manifest_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (bundle_dir / "manifest.json").write_bytes(final_bytes)
    return {
        "manifest": reference(bundle_dir / "manifest.json"),
        "actual_paid_bytes": manifest_obj["actual_paid_bytes"],
        "cohort_logical_texels": logical_texels,
        "cohort_bpp": manifest_obj["cohort_bpp"],
        "shared_decoder_fp16_bytes": len(bin_bytes),
        "owner_stats": owner_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis-materials", type=int, nargs="+", default=DEFAULT_BASIS_MATERIALS)
    parser.add_argument("--basis-steps", type=int, default=800)
    parser.add_argument("--owner-ste-steps", type=int, default=0)
    parser.add_argument("--owner-refine-steps", type=int, default=28)
    parser.add_argument("--arch", type=str, choices=["v5_ycocg_bimodal", "v4_pyr14_wafflefree", "v3_pyr14", "v1_coupled24"], default="v5_ycocg_bimodal")
    parser.add_argument("--decoder-preset", type=str, choices=["standard", "compact", "micro"], default="compact")
    parser.add_argument("--init-decoder-from", type=Path, default=None)
    parser.add_argument("--z16-interp", type=str, choices=["nearest", "bilinear"], default="bilinear")
    parser.add_argument("--step-z", type=float, default=0.095)
    parser.add_argument("--step-y-meso", type=float, default=0.13)
    parser.add_argument("--step-y-fine", type=float, default=0.15)
    parser.add_argument("--deadzone-meso", type=float, default=0.65)
    parser.add_argument("--deadzone-fine", type=float, default=0.72)
    parser.add_argument("--cell-deadzone", type=float, default=0.0)
    parser.add_argument("--top-cell-frac", type=float, default=1.0)
    parser.add_argument("--rate-lambda", type=float, default=0.018)
    parser.add_argument("--use-uv-safe-mask", action="store_true")
    parser.add_argument("--exact-mask-alpha", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only-owners", type=int, nargs="*", default=None)
    parser.add_argument("--max-seconds", type=float, default=280.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "stage3_full_cohort_v1")
    args = parser.parse_args()

    if not (0 < args.max_seconds <= 300):
        raise ValueError("max_seconds must be in (0, 300]")

    out_dir = args.output.resolve()
    out_dir.relative_to(TMP_GPU_PROBES_DIR.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    owner_cache_dir = out_dir / "owner_cache"
    owner_cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out_dir).free < 40 * GIB:
        raise RuntimeError("Free disk space below 40 GiB reserve")

    native_manifest_path = CAPACITY_WORK / "g_data_full_v1/manifest.json"
    cond_manifest_path = CAPACITY_WORK / "spatial_conditions_v1/bundle/manifest.json"
    geom_manifest_path = TMP_GPU_PROBES_DIR / "k2_scene_full_independent_optics_20261230/authored_scene_geometry_manifest.json"
    if reference(native_manifest_path)["sha256"] != NATIVE_MANIFEST_SHA:
        raise ValueError("g_data_full_v1 manifest SHA mismatch")
    if reference(cond_manifest_path)["sha256"] != CONDITIONS_MANIFEST_SHA:
        raise ValueError("spatial_conditions_v1 manifest SHA mismatch")

    subprocess.check_output(
        ["git", "show", PROTOCOL + ":docs/research/20270102-k2-coupled-variable-rate-physical-field.md"],
        cwd=REPO_ROOT,
        timeout=15,
    )

    native_manifest = json.loads(native_manifest_path.read_bytes())
    cache_by_owner = {int(r["owner"]): r for r in native_manifest["cache_owners"]}
    cond_manifest = json.loads(cond_manifest_path.read_bytes())
    all_materials = cond_manifest["materials"]
    mat_map = {int(r["material"]): r for r in all_materials}

    owner_to_rep: dict[int, int] = {}
    owner_to_mats: dict[int, list[int]] = {}
    for r in all_materials:
        ow = int(r["owner"])
        mi = int(r["material"])
        owner_to_rep.setdefault(ow, mi)
        owner_to_mats.setdefault(ow, []).append(mi)

    started = time.monotonic()
    SOAP = load_pulse_soap_class()
    state_path = out_dir / "scene_compiler_state.pt"
    qual_ckpt_path = out_dir / "compiler_checkpoint.pt"

    with writer_lock(out_dir), gpu_lock("oegproc-sc-vrp-scene-compile", timeout_sec=20):
        free_gpu, total_gpu = torch.cuda.mem_get_info()
        if free_gpu < 3 * GIB:
            raise RuntimeError(f"GPU free memory {free_gpu} below 3 GiB")
        torch.cuda.set_per_process_memory_fraction(min(4 * GIB / total_gpu, 1.0))
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
        loss_fn = SCVRPSourceLoss(blur=0.025).to(device)

        if state_path.is_file():
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            dec_dims = decoder_dims_from_state_dict(st["decoder_state"])
            decoder = SCVRPSharedDecoder(*dec_dims).to(device)
            decoder.load_state_dict(st["decoder_state"], strict=True)
            basis_step = int(st["basis_step"])
            basis_done = bool(st["basis_done"])
            compiled_owners: set[int] = set(int(x) for x in st.get("compiled_owners", []))
            history: list[dict[str, Any]] = list(st.get("history", []))
        elif args.init_decoder_from is not None:
            init_st = torch.load(args.init_decoder_from.resolve(), map_location="cpu", weights_only=False)
            dec_dims = decoder_dims_from_state_dict(init_st["decoder_state"])
            decoder = SCVRPSharedDecoder(*dec_dims).to(device)
            decoder.load_state_dict(init_st["decoder_state"], strict=True)
            del init_st
            st = None
            basis_step = args.basis_steps
            basis_done = True
            compiled_owners = set()
            history = []
        else:
            in_ch_new = PYR14_CHANNELS if args.arch in ("v5_ycocg_bimodal", "v4_pyr14_wafflefree", "v3_pyr14") else (Y4_CHANNELS + Z16_CHANNELS)
            wf_new = args.arch in ("v5_ycocg_bimodal", "v4_pyr14_wafflefree")
            ycocg_new = (args.arch == "v5_ycocg_bimodal")
            decoder = SCVRPSharedDecoder(
                *DECODER_PRESETS[args.decoder_preset], in_ch=in_ch_new, waffle_free=wf_new, ycocg_skip=ycocg_new
            ).to(device)
            st = None
            basis_step = 0
            basis_done = (args.basis_steps <= 0)
            compiled_owners = set()
            history = []

        arch_eff = "v5_ycocg_bimodal" if getattr(decoder, "ycocg_skip", False) else ("v3_pyr14" if decoder.is_v3 else "v1_coupled24")

        # --- STAGE 1: Diverse 12-Owner Bistro Basis Joint Training of Shared FP16 Decoder ---
        if not basis_done:
            basis_owners: dict[int, int] = {}
            for m in args.basis_materials:
                row = mat_map[int(m)]
                basis_owners.setdefault(int(row["owner"]), int(row["material"]))

            b_fields: dict[int, MaterialLatentField] = {}
            b_tex_u16: dict[int, np.ndarray] = {}
            with closing(ConditionsReader(cond_manifest_path, verify_files=False)) as creader:
                for ow, rep_mi in sorted(basis_owners.items()):
                    row = mat_map[rep_mi]
                    m9, c9 = creader.constants(rep_mi)
                    if bool(m9.all()):
                        continue
                    r2x7 = creader.ranges(rep_mi)
                    seeds = _derive_pcg_seeds(row["source_sha"])
                    tex_u16 = _load_owner_u16_texture(Path(cache_by_owner[ow]["path"]), row["native_shape"])
                    use_exact_b = bool(args.exact_mask_alpha) and _is_binary_alpha_u16(tex_u16, row, m9)
                    bf = MaterialLatentField(
                        rep_mi, ow, row["native_shape"], r2x7, m9, c9, row["source_semantics"], seeds,
                        step_z_base=args.step_z, step_y_meso=args.step_y_meso, step_y_fine=args.step_y_fine,
                        deadzone_meso=args.deadzone_meso, deadzone_fine=args.deadzone_fine,
                        cell_deadzone=args.cell_deadzone, z16_interp=args.z16_interp,
                        arch=arch_eff, use_exact_alpha_mask=use_exact_b,
                    ).to(device)
                    b_fields[rep_mi] = bf
                    if bf.has_exact_alpha_mask:
                        cutoff_b = float(row["source_semantics"].get("alpha_cutoff", 0.5))
                        tex_u16, _ = inpaint_mask_foreground_u16(tex_u16, alpha_cutoff=cutoff_b, device=device)
                    b_tex_u16[rep_mi] = tex_u16
                    if st is None or "basis_fields" not in st:
                        uv_m = _compute_uv_safe_mask4(owner_to_mats[ow], bf.native_shape, geom_manifest_path) if args.use_uv_safe_mask else None
                        bf.init_from_unorm_u16(tex_u16, uv_safe_mask_4=uv_m)

            if st is not None and "basis_fields" in st:
                for k, fst in st["basis_fields"].items():
                    b_fields[int(k)].load_state_dict(fst, strict=False)
            basis_locked = bool(st.get("basis_locked", False)) if st is not None else False
            st = None
            torch.cuda.empty_cache()

            act_b_mats = sorted(b_fields)
            dec_train_params = [p for p in decoder.parameters() if p.requires_grad]
            opt_dec = SOAP(dec_train_params, lr=1.2e-3, betas=(0.95, 0.95),
                           weight_decay=1e-4, precondition_frequency=20)
            lat_p = []
            for mi in act_b_mats:
                lat_p.extend(b_fields[mi].latent_parameters())
            opt_lat = torch.optim.RMSprop(lat_p, lr=3.5e-3, alpha=0.99, eps=1e-6, momentum=0.0)

            rng = np.random.default_rng(20270103 + basis_step)
            csz = 192
            warmup = max(20, args.basis_steps // 10)
            while basis_step < args.basis_steps:
                if time.monotonic() - started > args.max_seconds - 25.0:
                    _atomic_save_torch(state_path, {
                        "decoder_state": decoder.state_dict(),
                        "basis_fields": {k: v.state_dict() for k, v in b_fields.items()},
                        "basis_step": basis_step,
                        "basis_done": False,
                        "basis_locked": basis_locked,
                        "compiled_owners": sorted(compiled_owners),
                        "history": history,
                    })
                    print(json.dumps({"status": "PAUSED_BASIS", "basis_step": basis_step, "target": args.basis_steps}))
                    return

                frac = basis_step / max(args.basis_steps, 1)
                lr_s = min(1.0, (basis_step + 1) / float(warmup)) * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                opt_dec.param_groups[0]["lr"] = 1.2e-3 * lr_s
                opt_lat.param_groups[0]["lr"] = 3.5e-3 * lr_s

                if frac < 0.15:
                    qmode, nscale = "continuous", 0.0
                elif frac < 0.60:
                    qmode, nscale = "noise", min(1.0, (frac - 0.15) / 0.45)
                else:
                    qmode, nscale = "ste", 0.0
                    if (not decoder.is_v3) and (not basis_locked) and (0.0 <= args.top_cell_frac < 1.0):
                        lock_cohort_structural_cells_([b_fields[mi] for mi in act_b_mats], args.top_cell_frac)
                        basis_locked = True

                picks = [act_b_mats[int(i) % len(act_b_mats)] for i in rng.permutation(len(act_b_mats))[:8]]
                feat_l, targ_l, uv_l, sh_l, x0_l, y0_l, sd_l, im_l, ea_l = [], [], [], [], [], [], [], [], []
                lo_l, hi_l, m9_l, cu_l, sy_l, sz_l, ps_l = [], [], [], [], [], [], []
                for mi in picks:
                    f = b_fields[mi]
                    h, w, _ = f.native_shape
                    x0 = int(rng.integers(0, w // 4)) * 4
                    y0 = int(rng.integers(0, h // 4)) * 4
                    if (f.source_semantics.get("alpha_mode") == "MASK" or float(f.active_y4.mean().item()) < 0.90) and rng.random() < 0.85:
                        act_yx = torch.nonzero(f.active_y4[0, 0] > 0.5, as_tuple=False)
                        if len(act_yx) > 0:
                            pk = act_yx[int(rng.integers(0, len(act_yx)))]
                            y0 = int((int(pk[0]) * 4 - csz // 2) % h) // 4 * 4
                            x0 = int((int(pk[1]) * 4 - csz // 2) % w) // 4 * 4
                    feat_l.append(f.gather_window_torch(x0, y0, csz, csz, mode=qmode, noise_scale=nscale))
                    ys4_u = torch.arange(y0 // 4, (y0 + csz) // 4, device=device) % f.h4
                    xs4_u = torch.arange(x0 // 4, (x0 + csz) // 4, device=device) % f.w4
                    uv_l.append(f.active_y4[:, :, ys4_u][:, :, :, xs4_u].repeat_interleave(4, dim=2).repeat_interleave(4, dim=3))
                    tex = b_tex_u16[mi]
                    ys = np.arange(y0, y0 + csz) % h
                    xs = np.arange(x0, x0 + csz) % w
                    patch = tex[ys[:, None], xs[None, :]].astype(np.float32) * np.float32(1.0 / 65535.0)
                    targ_l.append(torch.from_numpy(patch.transpose(2, 0, 1)).to(device))
                    sh_l.append((h, w))
                    x0_l.append(x0 - 4)
                    y0_l.append(y0 - 4)
                    sd_l.append(f.pcg_seeds_u32)
                    im_l.append(f.source_semantics.get("alpha_mode") == "MASK")
                    ea_l.append(bool(f.has_exact_alpha_mask))
                    lo_l.append(f.lo7)
                    hi_l.append(f.hi7)
                    m9_l.append(f.mask9)
                    cu_l.append(f.const_unorm9)
                    sy_l.append(f.step_y)
                    sz_l.append(f.step_z)
                    ps_l.append(f.pcg_scales_param)

                fb = torch.cat(feat_l, dim=0)
                tb = torch.stack(targ_l, dim=0)
                pb = evaluate_rotated_pcg_batch_torch(sh_l, x0_l, y0_l, csz + 8, csz + 8, sd_l, device)
                opt_dec.zero_grad(set_to_none=True)
                opt_lat.zero_grad(set_to_none=True)
                cu9, alog = decoder.decode_unorm9(
                    fb, pb, torch.stack(lo_l), torch.stack(hi_l), torch.stack(m9_l), torch.stack(cu_l),
                    pcg_scales_b4=torch.stack(ps_l), fp16_ste=True, z16_interp=args.z16_interp,
                )
                loss, terms = loss_fn(
                    cu9, alog, tb, im_l, fb, torch.cat(sy_l), torch.cat(sz_l),
                    exact_alpha_batch=ea_l,
                    active_uv_b1hw=torch.cat(uv_l, dim=0),
                    rate_lambda=args.rate_lambda, include_ot=(basis_step % 2 == 0),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.5)
                opt_dec.step()
                decoder.clamp_head_row_norms_(2.2)
                opt_lat.step()
                if basis_step % 50 == 0:
                    for mi in act_b_mats:
                        b_fields[mi].enforce_support_constraints_()
                if basis_step % 100 == 0 or basis_step == args.basis_steps - 1:
                    history.append({"basis_step": basis_step, "mode": qmode, **terms})
                basis_step += 1

            del opt_dec, opt_lat, b_fields, b_tex_u16
            basis_done = True
            torch.cuda.empty_cache()

        # Freeze shared FP16 scene decoder permanently across all 58 owners!
        st = None
        decoder.snap_weights_to_fp16_()
        decoder.eval().requires_grad_(False)
        _atomic_save_torch(qual_ckpt_path, {"decoder_state": decoder.state_dict()})

        # --- STAGE 2: Streaming Bounded-VRAM Per-Owner GPU Compilation Across All 58 Unique Owners ---
        target_owners = set(int(x) for x in args.only_owners) if args.only_owners else set(owner_to_rep.keys())
        with closing(ConditionsReader(cond_manifest_path, verify_files=False)) as creader:
            for ow, rep_mi in sorted(owner_to_rep.items()):
                if ow not in target_owners:
                    continue
                npz_out = owner_cache_dir / f"owner_{ow:03d}.npz"
                if ow in compiled_owners and npz_out.is_file():
                    continue
                if time.monotonic() - started > args.max_seconds - 42.0:
                    _atomic_save_torch(state_path, {
                        "decoder_state": decoder.state_dict(),
                        "basis_step": basis_step,
                        "basis_done": True,
                        "compiled_owners": sorted(compiled_owners),
                        "history": history,
                    })
                    print(json.dumps({
                        "status": "PAUSED_OWNERS",
                        "compiled_count": len(compiled_owners),
                        "total_owners": len(target_owners),
                    }))
                    return

                row = mat_map[rep_mi]
                m9, c9 = creader.constants(rep_mi)
                r2x7 = creader.ranges(rep_mi)
                seeds = _derive_pcg_seeds(row["source_sha"])

                if bool(m9.all()):
                    # Pure constant material (e.g. owner 10 64x64 CONST10): zero GPU optimization required
                    hdr_const = {
                        "material": int(rep_mi),
                        "owner": int(ow),
                        "arch": arch_eff,
                        "native_shape": [int(x) for x in row["native_shape"]],
                        "z16_interp": args.z16_interp,
                        "const_mask9": [bool(x) for x in m9.tolist()],
                        "const_values9": [float(x) for x in c9.tolist()],
                        "ranges_lo7": [float(x) for x in r2x7[0].tolist()],
                        "ranges_hi7": [float(x) for x in r2x7[1].tolist()],
                        "pcg_seeds_u32": [int(s) & 0xFFFFFFFF for s in seeds],
                        "step_z_fp16": [float(np.float16(args.step_z))] * 8,
                        "step_y_fp16": [float(np.float16(args.step_y_meso))] * 8 + [float(np.float16(args.step_y_fine))] * 8,
                        "step_z8_fp16": [float(np.float16(args.step_y_meso))] * 4,
                        "step_z4_fp16": [float(np.float16(args.step_y_fine))] * 2,
                        "pcg_scales_fp16": [0.0, 0.0, 0.0, 0.0],
                        "z16_base_i16": [0] * 8,
                    }
                    np.savez(
                        npz_out,
                        header_json=np.array(json.dumps(hdr_const)),
                        zq=np.zeros((8, 1, 1), dtype=np.int16),
                        z8q=np.zeros((4, 1, 1), dtype=np.int16),
                        z4q=np.zeros((2, 1, 1), dtype=np.int16),
                        yq=np.zeros((16, 1, 1), dtype=np.int16),
                    )
                    compiled_owners.add(ow)
                    continue

                h, w, _ = [int(x) for x in row["native_shape"]]
                full_f32 = np.empty((h, w, 9), dtype=np.float32)
                with closing(NativeCacheReader(Path(cache_by_owner[ow]["path"]))) as nr:
                    for ty in range(h // 128):
                        for tx in range(w // 128):
                            full_f32[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128] = nr.tile(tx, ty)["values"]

                tex_u16 = np.clip(np.floor(full_f32 * np.float32(65535.0) + np.float32(0.5)), 0.0, 65535.0).astype(np.uint16)
                use_exact_o = bool(args.exact_mask_alpha) and _is_binary_alpha_u16(tex_u16, row, m9)
                f = MaterialLatentField(
                    rep_mi, ow, row["native_shape"], r2x7, m9, c9, row["source_semantics"], seeds,
                    step_z_base=args.step_z, step_y_meso=args.step_y_meso, step_y_fine=args.step_y_fine,
                    deadzone_meso=args.deadzone_meso, deadzone_fine=args.deadzone_fine,
                    cell_deadzone=args.cell_deadzone, z16_interp=args.z16_interp,
                    arch=arch_eff, use_exact_alpha_mask=use_exact_o,
                ).to(device)
                uv_m = _compute_uv_safe_mask4(owner_to_mats[ow], f.native_shape, geom_manifest_path) if args.use_uv_safe_mask else None
                exact_bmask_u8: np.ndarray | None = None
                if f.has_exact_alpha_mask:
                    cutoff_o = float(row["source_semantics"].get("alpha_cutoff", 0.5))
                    exact_bmask_u8 = (full_f32[:, :, 8] >= cutoff_o).astype(np.uint8)
                    tex_u16, _ = inpaint_mask_foreground_u16(tex_u16, alpha_cutoff=cutoff_o, device=device)
                    full_f32[:, :, :8] = tex_u16[:, :, :8].astype(np.float32) * np.float32(1.0 / 65535.0)
                    full_f32[:, :, 8] = exact_bmask_u8.astype(np.float32)
                f.init_from_unorm_u16(tex_u16, uv_safe_mask_4=uv_m)
                del tex_u16
                owner_rate_lambda = float(args.rate_lambda)

                owner_cell_frac = args.top_cell_frac
                if not decoder.is_v3:
                    with torch.no_grad():
                        uy0 = (f.y4.data[:, :8] / f.step_y[:, :8]) * f.active_y4
                        act_frac = float(f.active_y4.mean().item())
                        rms0 = float(torch.sqrt((uy0 * uy0).mean() + 1e-8).item())
                        comp_scale = min(1.80, max(0.25, rms0 / 0.45))
                        if f.source_semantics.get("alpha_mode") == "MASK":
                            comp_scale = max(comp_scale, 1.35)
                        owner_cell_frac = min(act_frac, args.top_cell_frac * comp_scale)

                targ_cpu = torch.from_numpy(full_f32.transpose(2, 0, 1))
                del full_f32
                is_m = (f.source_semantics.get("alpha_mode") == "MASK")

                # Fast Phase-B random-crop STE discovery (optional when owner_ste_steps > 0)
                if args.owner_ste_steps > 0:
                    opt_o = torch.optim.RMSprop(f.latent_parameters(), lr=4.5e-3, alpha=0.99, eps=1e-6)
                    rng_o = np.random.default_rng(20270200 + ow)
                    csz = 192
                    nb_c = 4
                    for ostep in range(args.owner_ste_steps):
                        feats_o, targs_o, x0_o, y0_o = [], [], [], []
                        for _ in range(nb_c):
                            x0 = int(rng_o.integers(0, w // 4)) * 4
                            y0 = int(rng_o.integers(0, h // 4)) * 4
                            if is_m and rng_o.random() < 0.80:
                                act_yx = torch.nonzero(f.active_y4[0, 0] > 0.5, as_tuple=False)
                                if len(act_yx) > 0:
                                    pk = act_yx[int(rng_o.integers(0, len(act_yx)))]
                                    y0 = int((int(pk[0]) * 4 - csz // 2) % h) // 4 * 4
                                    x0 = int((int(pk[1]) * 4 - csz // 2) % w) // 4 * 4
                            feats_o.append(f.gather_window_torch(x0, y0, csz, csz, mode="ste"))
                            ys_t = torch.arange(y0, y0 + csz) % h
                            xs_t = torch.arange(x0, x0 + csz) % w
                            targs_o.append(targ_cpu[:, ys_t][:, :, xs_t].to(device))
                            x0_o.append(x0 - 4)
                            y0_o.append(y0 - 4)
                        pcg_o = evaluate_rotated_pcg_batch_torch([(h, w)] * nb_c, x0_o, y0_o, csz + 8, csz + 8, [f.pcg_seeds_u32] * nb_c, device)
                        opt_o.zero_grad(set_to_none=True)
                        cu9_o, alog_o = decoder.decode_unorm9(
                            torch.cat(feats_o, dim=0), pcg_o,
                            f.lo7.unsqueeze(0).expand(nb_c, -1), f.hi7.unsqueeze(0).expand(nb_c, -1),
                            f.mask9.unsqueeze(0).expand(nb_c, -1), f.const_unorm9.unsqueeze(0).expand(nb_c, -1),
                            pcg_scales_b4=f.pcg_scales_param.unsqueeze(0).expand(nb_c, -1),
                            fp16_ste=True, z16_interp=args.z16_interp,
                        )
                        loss_o, _ = loss_fn(
                            cu9_o, alog_o, torch.stack(targs_o, dim=0), [is_m] * nb_c, torch.cat(feats_o, dim=0),
                            f.step_y.expand(nb_c, -1, -1, -1), f.step_z.expand(nb_c, -1, -1, -1),
                            exact_alpha_batch=[bool(f.has_exact_alpha_mask)] * nb_c,
                            rate_lambda=owner_rate_lambda, include_ot=(ostep % 4 == 0),
                        )
                        loss_o.backward()
                        opt_o.step()
                        if ostep % 25 == 0:
                            f.enforce_support_constraints_()
                    del opt_o

                if (not decoder.is_v3) and (0.0 <= args.top_cell_frac < 1.0):
                    f.lock_top_structural_cells_(owner_cell_frac)

                # Phase C: 100%-coverage full-tile (256x256) noise-warmup -> exact STE co-refinement (<1.8 GiB VRAM!)
                tsize = 256
                coords = []
                for y0 in range(0, h, tsize):
                    for x0 in range(0, w, tsize):
                        sub_act = f.active_y4[0, 0, y0 // 4:(y0 + tsize) // 4, x0 // 4:(x0 + tsize) // 4]
                        sub_z = f.active_z16[0, 0, y0 // 16:(y0 + tsize) // 16, x0 // 16:(x0 + tsize) // 16]
                        if float(sub_act.max()) < 0.5 and float(sub_z.max()) < 0.5:
                            continue
                        coords.append((x0, y0))

                if coords and args.owner_refine_steps > 0:
                    opt_ref = torch.optim.Adam(f.latent_parameters(), lr=6e-3)
                    sched_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=args.owner_refine_steps, eta_min=5e-4)
                    b_tile = 8
                    pcg_batches_cpu = []
                    uv_batches = []
                    for si in range(0, len(coords), b_tile):
                        sub_c = coords[si:si + b_tile]
                        nb = len(sub_c)
                        pcg_batches_cpu.append(evaluate_rotated_pcg_batch_torch(
                            [(h, w)] * nb, [x0 - 4 for x0, _ in sub_c], [y0 - 4 for _, y0 in sub_c],
                            tsize + 8, tsize + 8, [f.pcg_seeds_u32] * nb, device,
                        ).cpu())
                        uv_batches.append(torch.cat([
                            f.active_y4[:, :, y0 // 4:(y0 + tsize) // 4, x0 // 4:(x0 + tsize) // 4]
                            .repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
                            for x0, y0 in sub_c
                        ], dim=0))
                    torch.cuda.empty_cache()

                    warm_n = max(4, args.owner_refine_steps // 4) if args.owner_ste_steps == 0 else 0
                    for rstep in range(args.owner_refine_steps):
                        if rstep < warm_n:
                            rmode, rnscale = "noise", float(rstep + 1) / float(warm_n)
                        else:
                            rmode, rnscale = "ste", 0.0
                        opt_ref.zero_grad(set_to_none=True)
                        for b_idx, si in enumerate(range(0, len(coords), b_tile)):
                            sub_c = coords[si:si + b_tile]
                            nb = len(sub_c)
                            feats = torch.cat([
                                f.gather_window_torch(x0, y0, tsize, tsize, mode=rmode, noise_scale=rnscale)
                                for x0, y0 in sub_c
                            ], dim=0)
                            targs = torch.stack([targ_cpu[:, y0:y0 + tsize, x0:x0 + tsize] for x0, y0 in sub_c], dim=0).to(device, non_blocking=True)
                            pcg_b = pcg_batches_cpu[b_idx].to(device, non_blocking=True)
                            cu9, alog = decoder.decode_unorm9(
                                feats, pcg_b,
                                f.lo7.unsqueeze(0).expand(nb, -1), f.hi7.unsqueeze(0).expand(nb, -1),
                                f.mask9.unsqueeze(0).expand(nb, -1), f.const_unorm9.unsqueeze(0).expand(nb, -1),
                                pcg_scales_b4=f.pcg_scales_param.unsqueeze(0).expand(nb, -1),
                                fp16_ste=True, z16_interp=args.z16_interp,
                            )
                            loss, _ = loss_fn(
                                cu9, alog, targs, [is_m] * nb, feats,
                                f.step_y.expand(nb, -1, -1, -1), f.step_z.expand(nb, -1, -1, -1),
                                exact_alpha_batch=[bool(f.has_exact_alpha_mask)] * nb,
                                active_uv_b1hw=uv_batches[b_idx],
                                rate_lambda=owner_rate_lambda, include_ot=False,
                            )
                            (loss * (nb / max(len(coords), 1))).backward()
                        opt_ref.step()
                        sched_ref.step()
                        f.enforce_support_constraints_()
                    del opt_ref, sched_ref, pcg_batches_cpu, uv_batches

                hdr_dict = f.header_dict()
                tmp_npz = owner_cache_dir / f"owner_{ow:03d}.partial.npz"
                if decoder.is_v3:
                    z16_q, z8_q, z4_q = f.export_v3_quantized_int16(deadzone_fine_thresh=args.deadzone_fine)
                    if getattr(decoder, "ycocg_skip", False):
                        hdr_dict["z16_base_i16"] = f.compute_z16_base_i16(z16_q)
                    if f.has_exact_alpha_mask and exact_bmask_u8 is not None:
                        gh_a, gw_a = h // CHUNK_NATIVE, w // CHUNK_NATIVE
                        # Keep full authored 1-bit silhouette across all chunks (empty 256x256 chunks cost 1 B in rANS
                        # and M4-M6 far-view box Mips sample up to 64px across periodic UV boundaries!)
                        act_cgrid = np.ones((gh_a, gw_a), dtype=bool)
                        p1_u12 = fit_binary_mask_rans16_table(exact_bmask_u8, act_cgrid)
                        hdr_dict["alpha_p1_u12_zstd_b64"] = encode_p1_u12_table_b64(p1_u12)
                        np.savez(
                            tmp_npz,
                            header_json=np.array(json.dumps(hdr_dict)),
                            zq=z16_q, z8q=z8_q, z4q=z4_q, alpha_mask_u8=exact_bmask_u8,
                        )
                    else:
                        np.savez(tmp_npz, header_json=np.array(json.dumps(hdr_dict)), zq=z16_q, z8q=z8_q, z4q=z4_q)
                else:
                    zq, yq = f.export_quantized_int16(deadzone_fine_thresh=args.deadzone_fine)
                    np.savez(tmp_npz, header_json=np.array(json.dumps(hdr_dict)), zq=zq, yq=yq)
                tmp_npz.replace(npz_out)

                del targ_cpu, f
                torch.cuda.empty_cache()
                compiled_owners.add(ow)

        _atomic_save_torch(state_path, {
            "decoder_state": decoder.state_dict(),
            "basis_step": basis_step,
            "basis_done": True,
            "compiled_owners": sorted(compiled_owners),
            "history": history,
        })

        bundle_info = _serialize_cached_owners_bundle(
            decoder, all_materials, owner_to_rep, owner_cache_dir, out_dir / "bundle"
        )
        # Compute exact full-Bistro (147 closed groups / 1,050,988,544 logical texels) rate accounting:
        # Fixed scene overhead (shared_decoder + zstd_dict + runtime code + manifest) is paid ONCE per scene,
        # while per-owner latent stream bpp scales across unique owners.
        latent_sum_b = sum(int(v["stream_bytes"]) for v in bundle_info["owner_stats"].values())
        fixed_scene_b = int(bundle_info["actual_paid_bytes"]) - latent_sum_b
        cohort_tex = int(bundle_info["cohort_logical_texels"])
        latent_bpp = latent_sum_b * 8.0 / cohort_tex
        full_bistro_projected_b = int(round(fixed_scene_b + latent_bpp * FULL_BISTRO_LOGICAL_TEXELS / 8.0))
        full_bistro_projected_bpp = full_bistro_projected_b * 8.0 / FULL_BISTRO_LOGICAL_TEXELS

        summary = {
            "status": "COMPLETE",
            "protocol": PROTOCOL,
            "basis_steps": basis_step,
            "owner_ste_steps": args.owner_ste_steps,
            "owner_refine_steps": args.owner_refine_steps,
            "compiled_unique_owners": len(compiled_owners),
            "cohort_bindings": len(all_materials),
            "rate_lambda": args.rate_lambda,
            "top_cell_frac": args.top_cell_frac,
            "use_uv_safe_mask": bool(args.use_uv_safe_mask),
            "bundle": {
                "manifest": bundle_info["manifest"],
                "actual_paid_bytes": bundle_info["actual_paid_bytes"],
                "fixed_scene_overhead_bytes": fixed_scene_b,
                "latent_streams_total_bytes": latent_sum_b,
                "cohort_logical_texels": cohort_tex,
                "cohort_bpp": bundle_info["cohort_bpp"],
                "cohort_latent_only_bpp": latent_bpp,
                "shared_decoder_fp16_bytes": bundle_info["shared_decoder_fp16_bytes"],
                "full_bistro_1051M_projected_bytes": full_bistro_projected_b,
                "full_bistro_1051M_projected_bpp": full_bistro_projected_bpp,
            },
            "resources": {
                "elapsed_s": time.monotonic() - started,
                "RSS_B": rss_bytes(),
                "GPU_peak_allocated_B": int(torch.cuda.max_memory_allocated()),
                "GPU_peak_reserved_B": int(torch.cuda.max_memory_reserved()),
                "free_disk_B": shutil.disk_usage(out_dir).free,
            },
        }
        _json_write(out_dir / "compile_summary.json", summary)
        print(json.dumps({
            "status": "COMPLETE",
            "compiled_unique_owners": len(compiled_owners),
            "actual_paid_bytes": bundle_info["actual_paid_bytes"],
            "cohort_bpp": bundle_info["cohort_bpp"],
            "full_bistro_1051M_projected_bpp": round(full_bistro_projected_bpp, 6),
            "manifest": bundle_info["manifest"],
        }))


if __name__ == "__main__":
    main()
