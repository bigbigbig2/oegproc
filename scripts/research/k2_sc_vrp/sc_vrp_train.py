"""Resumable GPU compiler & OEG_SC_VRP_BUNDLE_V1 paid bundle builder for SC-VRP.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Three-phase scene-specialized compilation under oegproc.bc_tail.gpu_lock (<=300s resumable segments):
  - Phase A (0..60% joint steps): Joint SOAP (PULSE MIT) optimization of SCVRPSharedDecoder (FP16-shadow)
    + continuous (Z16, Y4) with progressive uniform quantization noise.
  - Phase B (60..100% joint steps): Joint SOAP optimization under exact STE int16 latent quantization.
  - Phase C (100%-coverage tiled frozen-FP16 STE refinement): Freezes shared decoder to exact IEEE FP16 bytes
    and sweeps deterministically across EVERY 256x256 tile of EVERY material against exact float32 NativeCacheReader
    source tiles (eliminating unseen-tile dilution), then serializes real OEG_SC_VRP_BUNDLE_V1 paid bundle.
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "2"

import argparse
from contextlib import closing
import hashlib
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
    finalize_chunk_from_candidates,
    finalize_v3_pyramid_chunk,
    finalize_v4_pyramid_chunk,
    pack_material_stream,
)
from sc_vrp_model import (
    DECODER_PRESETS,
    MaterialLatentField,
    SCVRPSharedDecoder,
    SCVRPSourceLoss,
    decoder_dims_from_state_dict,
    evaluate_rotated_pcg_batch_torch,
    load_pulse_soap_class,
    lock_cohort_structural_cells_,
)
import zstandard as zstd

PROTOCOL = "6e9438e05a73a523641bfad9993f38d21d2cfe62"
NATIVE_MANIFEST_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
CONDITIONS_MANIFEST_SHA = "6d6c4b1a8bb582e41df8948f604cfa13ff77ffab6644ff6b265950e25f690bf9"
CAPACITY_WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
DEFAULT_OUT = TMP_GPU_PROBES_DIR / "k2_sc_vrp_20270102"
GIB = 2**30


def _json_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def _derive_pcg_seeds(source_sha: str) -> list[int]:
    digest = hashlib.sha256((source_sha + ":sc-vrp-rotated-pcg3d-v1").encode("utf-8")).digest()
    return [int.from_bytes(digest[4 * i:4 * (i + 1)], "little") for i in range(6)]


def _compute_uv_safe_mask4(
    material_or_list: int | list[int] | set[int],
    native_shape: list[int],
    geometry_manifest_path: Path,
) -> np.ndarray | None:
    """Compute legal authored-mesh active UV triangle mask (union across bound materials) dilated by 16 native px."""
    if not geometry_manifest_path.is_file():
        return None
    import cv2
    if isinstance(material_or_list, (list, set, tuple)):
        mat_set = {int(m) for m in material_or_list}
    else:
        mat_set = {int(material_or_list)}
    geom = json.loads(geometry_manifest_path.read_bytes())
    meshes = [r for r in geom["meshes"] if int(r["material"]) in mat_set]
    if not meshes:
        return None
    h4, w4 = int(native_shape[0]) // 4, int(native_shape[1]) // 4
    canvas = np.zeros((h4, w4), dtype=np.uint8)
    for m in meshes:
        with np.load(m["path"]) as npz:
            uv = npz["uv"].astype(np.float64)
            tris = npz["triangles"]
        if len(tris) == 0:
            continue
        tri_uv = uv[tris]  # (T, 3, 2)
        # Rasterize wrapped UV triangles onto (h4, w4) with periodic tile shifts (-1, 0, +1)
        uv_min = np.floor(tri_uv.min(axis=1)).astype(np.int32)
        uv_max = np.floor(tri_uv.max(axis=1)).astype(np.int32)
        for t_idx in range(len(tris)):
            pts_base = tri_uv[t_idx]
            # Handle ultra-wide tiled UVs cleanly: if span >= 1.0 on both axes, full atlas is active
            if (uv_max[t_idx, 0] - uv_min[t_idx, 0] >= 2) and (uv_max[t_idx, 1] - uv_min[t_idx, 1] >= 2):
                return np.ones((h4, w4), dtype=np.float32)
            for oy in range(int(uv_min[t_idx, 1]), int(uv_max[t_idx, 1]) + 1):
                for ox in range(int(uv_min[t_idx, 0]), int(uv_max[t_idx, 0]) + 1):
                    u_loc = pts_base[:, 0] - ox
                    # Unflipped glTF v matches evaluation.py row=floor((v%1)*H) & optics.py (1-v) + OSL (1-UV[1]) = v!
                    v_loc = pts_base[:, 1] - oy
                    px = np.round(u_loc * w4).astype(np.int32)
                    py = np.round(v_loc * h4).astype(np.int32)
                    poly = np.stack((px, py), axis=1).reshape(-1, 1, 2)
                    cv2.fillConvexPoly(canvas, poly, 1)
    if canvas.mean() >= 0.96 or canvas.max() == 0:
        return np.ones((h4, w4), dtype=np.float32)
    # Periodic 5-cell (20 native px) dilation moat for 8px Halo + bilinear + Mip M0..M3 safety
    pad = 5
    padded = np.pad(canvas, ((pad, pad), (pad, pad)), mode="wrap")
    kernel = np.ones((2 * pad + 1, 2 * pad + 1), dtype=np.uint8)
    dil = cv2.dilate(padded, kernel, iterations=1)[pad:-pad, pad:-pad]
    return dil.astype(np.float32)


def _load_owner_u16_texture(cache_path: Path, native_shape: list[int]) -> np.ndarray:
    """Stream lossless F32 native cache into compact uint16 UNORM [H, W, 9] (~290 MiB per 4K texture)."""
    h, w, c = [int(x) for x in native_shape]
    arr_u16 = np.empty((h, w, c), dtype=np.uint16)
    with closing(NativeCacheReader(cache_path)) as nreader:
        for ty in range(h // 128):
            for tx in range(w // 128):
                tile = nreader.tile(tx, ty)["values"]
                arr_u16[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128] = np.clip(
                    np.floor(tile * np.float32(65535.0) + np.float32(0.5)), 0.0, 65535.0
                ).astype(np.uint16)
    return arr_u16


def build_paid_bundle(
    decoder: SCVRPSharedDecoder,
    fields: dict[int, MaterialLatentField],
    materials_meta: list[dict[str, Any]],
    owner_to_field_mat: dict[int, int],
    bundle_dir: Path,
    *,
    deadzone_fine_thresh: float = 0.0,
    complete_cohort: bool = False,
) -> dict[str, Any]:
    """Serialize frozen FP16 shared decoder + .scvrp chunked streams + standalone runtime code into bundle_dir."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "code").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "latents").mkdir(parents=True, exist_ok=True)

    # 1. Copy paid standalone runtime code
    for fname in ("sc_vrp_decode.py", "sc_vrp_numpy.py"):
        raw = (HERE / fname).read_bytes().replace(b"\r\n", b"\n")
        (bundle_dir / "code" / fname).write_bytes(raw)

    # 2. Export shared FP16 decoder weights
    decoder.snap_weights_to_fp16_()
    spec_dict, bin_bytes = decoder.export_fp16_bytes()
    spec_rel = "model/shared_decoder_spec.json"
    bin_rel = "model/shared_decoder_fp16.bin"
    _json_write(bundle_dir / spec_rel, spec_dict)
    (bundle_dir / bin_rel).write_bytes(bin_bytes)

    # 3. Build raw V1/V2, V3, or V4 (self-delimiting v5_ycocg_bimodal) chunk candidates across all owners
    is_v3_bundle = decoder.is_v3
    is_v5_bundle = bool(getattr(decoder, "ycocg_skip", False))
    owner_raw_cands: dict[int, list] = {}
    owner_headers_out: dict[int, dict[str, Any]] = {}
    owner_diag_raw: dict[int, dict[str, float]] = {}
    dict_samples: list[bytes] = []
    for owner_id, rep_mat in sorted(owner_to_field_mat.items()):
        field = fields[rep_mat]
        is_const_all = bool(field.mask9.all())
        if is_v3_bundle:
            z16_q, z8_q, z4_q = field.export_v3_quantized_int16(deadzone_fine_thresh=deadzone_fine_thresh)
            hdr_ow = field.header_dict()
            if is_v5_bundle:
                hdr_ow["z16_base_i16"] = field.compute_z16_base_i16(z16_q)
            owner_headers_out[owner_id] = hdr_ow
            owner_diag_raw[owner_id] = {
                "active_y4_cells_fraction": 0.0 if is_const_all else float(np.mean(np.any(z4_q != 0, axis=0))),
                "y4_fine_nonzero_fraction": 0.0 if is_const_all else float(np.mean(z4_q != 0)),
                "y4_meso_nonzero_fraction": 0.0 if is_const_all else float(np.mean(z8_q != 0)),
            }
            if is_const_all:
                owner_raw_cands[owner_id] = [None]
                continue
            h, w, _ = field.native_shape
            gh, gw = h // CHUNK_NATIVE, w // CHUNK_NATIVE
            base_arr = np.asarray(hdr_ow.get("z16_base_i16", [0] * Z16_CHANNELS), dtype=np.int16)
            cands_list = []
            for cy in range(gh):
                for cx in range(gw):
                    zc = z16_q[:, cy * CHUNK_Z16:(cy + 1) * CHUNK_Z16, cx * CHUNK_Z16:(cx + 1) * CHUNK_Z16]
                    z8c = z8_q[:, cy * CHUNK_Z8:(cy + 1) * CHUNK_Z8, cx * CHUNK_Z8:(cx + 1) * CHUNK_Z8]
                    z4c = z4_q[:, cy * CHUNK_Y4:(cy + 1) * CHUNK_Y4, cx * CHUNK_Y4:(cx + 1) * CHUNK_Y4]
                    cand_v3 = (
                        build_raw_v4_pyramid_chunk(zc, z8c, z4c, base_arr)
                        if is_v5_bundle
                        else build_raw_v3_pyramid_chunk(zc, z8c, z4c)
                    )
                    cands_list.append(cand_v3)
                    if cand_v3 is not None:
                        dict_samples.append(cand_v3[1])
            owner_raw_cands[owner_id] = cands_list
        else:
            zq, yq = field.export_quantized_int16(deadzone_fine_thresh=deadzone_fine_thresh)
            owner_headers_out[owner_id] = field.header_dict()
            owner_diag_raw[owner_id] = {
                "active_y4_cells_fraction": 0.0 if is_const_all else float(np.mean(np.any(yq != 0, axis=0))),
                "y4_fine_nonzero_fraction": 0.0 if is_const_all else float(np.mean(yq[8:] != 0)),
                "y4_meso_nonzero_fraction": 0.0 if is_const_all else float(np.mean(yq[:8] != 0)),
            }
            if is_const_all:
                owner_raw_cands[owner_id] = [None]
                continue
            h, w, _ = field.native_shape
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
        try:
            trained_dict = zstd.train_dictionary(8192, dict_samples[:2048])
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
    for owner_id, rep_mat in sorted(owner_to_field_mat.items()):
        field = fields[rep_mat]
        h, w, _ = field.native_shape
        blobs = chosen_blobs_by_owner[owner_id]
        zero_chunks = sum(1 for b in blobs if len(b) == 8)
        stream_bytes = pack_material_stream(owner_headers_out[owner_id], blobs)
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

    # 4. Build complete file ledger and manifest.json
    manifest_materials = []
    logical_texels = 0
    for row in materials_meta:
        mi = int(row["material"])
        owner = int(row["owner"])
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

    # Fixed-point serialize manifest_bytes & actual_paid_bytes cleanly
    manifest_obj: dict[str, Any] = {
        "schema": "OEG_SC_VRP_BUNDLE_V1",
        "protocol": PROTOCOL,
        "native_variant": "sc-vrp-fp16-coupled-adaln-v1",
        "decoder": "code/sc_vrp_decode.py",
        "shared_decoder_spec": spec_rel,
        "shared_decoder_weights": bin_rel,
        "zstd_dict": zdict_rel,
        "complete_cohort": bool(complete_cohort),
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
        # Deterministic whitespace pad at power-of-10 boundary
        draft0 = json.dumps(manifest_obj, indent=2, allow_nan=False)
        target_m = len(draft0.encode("utf-8")) + 16
        tot = files_sum + target_m
        manifest_obj["manifest_bytes"] = target_m
        manifest_obj["actual_paid_bytes"] = tot
        manifest_obj["cohort_bpp"] = round(float(tot * 8.0 / logical_texels), 10)
        draft1 = json.dumps(manifest_obj, indent=2, allow_nan=False).encode("utf-8")
        pad_n = target_m - 1 - len(draft1)
        if pad_n < 0:
            raise RuntimeError("Manifest deterministic pad underflow")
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
    if len(final_bytes) != manifest_obj["manifest_bytes"]:
        raise RuntimeError("Manifest fixed-point byte length did not converge")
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
    parser.add_argument("--materials", type=int, nargs="+", default=[5, 215, 207, 15])
    parser.add_argument("--all-cohort", action="store_true", help="Compile all 60 bindings (58 unique owners)")
    parser.add_argument("--joint-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--refine-steps", type=int, default=35)
    parser.add_argument("--rate-lambda", type=float, default=2e-4)
    parser.add_argument("--step-z", type=float, default=0.030)
    parser.add_argument("--step-y-meso", type=float, default=0.030)
    parser.add_argument("--step-y-fine", type=float, default=0.045)
    parser.add_argument("--deadzone-meso", type=float, default=0.5)
    parser.add_argument("--deadzone-fine", type=float, default=0.5)
    parser.add_argument("--cell-deadzone", type=float, default=0.0)
    parser.add_argument("--top-cell-frac", type=float, default=1.0)
    parser.add_argument("--arch", type=str, choices=["v5_ycocg_bimodal", "v4_pyr14_wafflefree", "v3_pyr14", "v1_coupled24"], default="v5_ycocg_bimodal")
    parser.add_argument("--decoder-preset", type=str, choices=["standard", "compact", "micro"], default="compact")
    parser.add_argument("--z16-interp", type=str, choices=["nearest", "bilinear"], default="bilinear")
    parser.add_argument("--use-uv-safe-mask", action="store_true")
    parser.add_argument("--init-decoder-from", type=Path, default=None)
    parser.add_argument("--freeze-decoder", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=280.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "stage1_pilot_v1")
    args = parser.parse_args()

    if not (0 < args.max_seconds <= 300) or args.crop_size % 16 != 0:
        raise ValueError("max_seconds must be <=300 and crop_size divisible by 16")

    out_dir = args.output.resolve()
    out_dir.relative_to(TMP_GPU_PROBES_DIR.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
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

    if args.all_cohort:
        selected_rows = list(all_materials)
    else:
        selected_rows = [mat_map[int(m)] for m in args.materials]

    # Map unique owners to representative material id & full set of bound materials
    owner_to_rep: dict[int, int] = {}
    owner_to_mats: dict[int, list[int]] = {}
    for r in selected_rows:
        ow_i = int(r["owner"])
        mi_i = int(r["material"])
        owner_to_rep.setdefault(ow_i, mi_i)
        owner_to_mats.setdefault(ow_i, []).append(mi_i)

    started = time.monotonic()
    SOAP = load_pulse_soap_class()
    ckpt_path = out_dir / "compiler_checkpoint.pt"

    with writer_lock(out_dir), gpu_lock("oegproc-sc-vrp-compile", timeout_sec=20):
        free_gpu, total_gpu = torch.cuda.mem_get_info()
        if free_gpu < 3 * GIB:
            raise RuntimeError(f"GPU free memory {free_gpu} below 3 GiB")
        torch.cuda.set_per_process_memory_fraction(min(4 * GIB / total_gpu, 1.0))
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")

        if args.init_decoder_from is not None:
            init_state = torch.load(args.init_decoder_from, map_location="cpu", weights_only=False)
            dec_dims = decoder_dims_from_state_dict(init_state["decoder_state"])
            decoder = SCVRPSharedDecoder(*dec_dims).to(device)
            decoder.load_state_dict(init_state["decoder_state"], strict=True)
            del init_state
        elif ckpt_path.is_file():
            tmp_st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            dec_dims = decoder_dims_from_state_dict(tmp_st["decoder_state"])
            decoder = SCVRPSharedDecoder(*dec_dims).to(device)
            del tmp_st
        else:
            in_ch_new = PYR14_CHANNELS if args.arch in ("v5_ycocg_bimodal", "v4_pyr14_wafflefree", "v3_pyr14") else (Y4_CHANNELS + Z16_CHANNELS)
            wf_new = args.arch in ("v5_ycocg_bimodal", "v4_pyr14_wafflefree")
            ycocg_new = (args.arch == "v5_ycocg_bimodal")
            decoder = SCVRPSharedDecoder(
                *DECODER_PRESETS[args.decoder_preset], in_ch=in_ch_new, waffle_free=wf_new, ycocg_skip=ycocg_new
            ).to(device)

        arch_eff = "v5_ycocg_bimodal" if getattr(decoder, "ycocg_skip", False) else ("v3_pyr14" if decoder.is_v3 else "v1_coupled24")
        fields: dict[int, MaterialLatentField] = {}
        textures_u16: dict[int, np.ndarray] = {}

        with closing(ConditionsReader(cond_manifest_path, verify_files=False)) as creader:
            for owner_id, rep_mi in sorted(owner_to_rep.items()):
                row = mat_map[rep_mi]
                mask9, const9 = creader.constants(rep_mi)
                ranges2x7 = creader.ranges(rep_mi)
                seeds = _derive_pcg_seeds(row["source_sha"])
                field = MaterialLatentField(
                    rep_mi, owner_id, row["native_shape"], ranges2x7, mask9, const9,
                    row["source_semantics"], seeds,
                    step_z_base=args.step_z, step_y_meso=args.step_y_meso, step_y_fine=args.step_y_fine,
                    deadzone_meso=args.deadzone_meso, deadzone_fine=args.deadzone_fine,
                    cell_deadzone=args.cell_deadzone, z16_interp=args.z16_interp,
                    arch=arch_eff,
                ).to(device)
                fields[rep_mi] = field

        if ckpt_path.is_file():
            state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            decoder.load_state_dict(state["decoder_state"], strict=True)
            for rep_mi, fstate in state["fields_state"].items():
                missing, unexpected = fields[int(rep_mi)].load_state_dict(fstate, strict=False)
                if unexpected or (set(missing) - {"edge_priority_y4", "pcg_scales_param", "mask_bg_z16", "has_inactive_z16"}):
                    raise RuntimeError(f"Field state mismatch on {rep_mi}: missing={missing}, unexpected={unexpected}")
            cur_step = int(state["joint_step"])
            cells_locked = bool(state.get("cells_locked", False))
            refined_owners: set[int] = set(int(x) for x in state.get("refined_owners", []))
            history: list[dict[str, Any]] = list(state.get("history", []))
        else:
            state = None
            # Load compact u16 textures & initialize clean Step-0 latents
            for owner_id, rep_mi in sorted(owner_to_rep.items()):
                field = fields[rep_mi]
                if bool(field.mask9.all()):
                    continue
                cpath = Path(cache_by_owner[owner_id]["path"])
                tex_u16 = _load_owner_u16_texture(cpath, field.native_shape)
                uv_mask = (
                    _compute_uv_safe_mask4(owner_to_mats[owner_id], field.native_shape, geom_manifest_path)
                    if args.use_uv_safe_mask
                    else None
                )
                field.init_from_unorm_u16(tex_u16, uv_safe_mask_4=uv_mask)
                if len(owner_to_rep) <= 8:
                    textures_u16[rep_mi] = tex_u16
            cur_step = 0
            cells_locked = False
            refined_owners = set()
            history = []

        active_rep_mats = [mi for mi, f in sorted(fields.items()) if not bool(f.mask9.all())]
        if cur_step < args.joint_steps and len(owner_to_rep) <= 8 and not textures_u16:
            for rep_mi in active_rep_mats:
                cpath = Path(cache_by_owner[fields[rep_mi].owner]["path"])
                textures_u16[rep_mi] = _load_owner_u16_texture(cpath, fields[rep_mi].native_shape)

        loss_fn = SCVRPSourceLoss(blur=0.025).to(device)

        # --- PHASE A & B: Joint Training (SOAP on dense shared decoder + zero-drift beta1=0 Adam on spatial grids) ---
        if cur_step < args.joint_steps and active_rep_mats:
            opt_dec = None
            if not args.freeze_decoder:
                dec_train_params = [p for p in decoder.parameters() if p.requires_grad]
                opt_dec = SOAP(dec_train_params, lr=1.2e-3, betas=(0.95, 0.95),
                               weight_decay=1e-4, precondition_frequency=20)
            else:
                decoder.requires_grad_(False)
            latent_params = []
            for mi in active_rep_mats:
                latent_params.extend(fields[mi].latent_parameters())
            # beta1=0.0 guarantees exact zero momentum drift on unvisited spatial tiles outside the current crop!
            opt_lat = torch.optim.Adam(latent_params, lr=3.5e-3, betas=(0.0, 0.99), eps=1e-6)

            if state is not None:
                if opt_dec is not None and "opt_dec_state" in state:
                    try:
                        opt_dec.load_state_dict(state["opt_dec_state"])
                    except Exception:
                        pass
                if "opt_lat_state" in state:
                    try:
                        opt_lat.load_state_dict(state["opt_lat_state"])
                    except Exception:
                        pass
            state = None
            torch.cuda.empty_cache()

            rng = np.random.default_rng(20270102 + cur_step)
            csz = args.crop_size
            warmup_steps = min(120, max(20, args.joint_steps // 10))
            while cur_step < args.joint_steps:
                if time.monotonic() - started > args.max_seconds - 22.0:
                    save_payload = {
                        "decoder_state": decoder.state_dict(),
                        "fields_state": {k: v.state_dict() for k, v in fields.items()},
                        "opt_lat_state": opt_lat.state_dict(),
                        "joint_step": cur_step,
                        "cells_locked": cells_locked,
                        "refined_owners": sorted(refined_owners),
                        "history": history,
                    }
                    if opt_dec is not None:
                        save_payload["opt_dec_state"] = opt_dec.state_dict()
                    _atomic_save_torch(ckpt_path, save_payload)
                    print(json.dumps({"status": "PAUSED_JOINT", "joint_step": cur_step, "target_steps": args.joint_steps}))
                    return

                frac = cur_step / max(args.joint_steps, 1)
                warm = min(1.0, (cur_step + 1) / float(warmup_steps))
                cosine = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * frac))
                lr_scale = warm * cosine
                if opt_dec is not None:
                    opt_dec.param_groups[0]["lr"] = 1.2e-3 * lr_scale
                opt_lat.param_groups[0]["lr"] = 3.5e-3 * lr_scale

                if frac < 0.15:
                    qmode, nscale = "continuous", 0.0
                elif frac < 0.60:
                    qmode, nscale = "noise", min(1.0, (frac - 0.15) / 0.45)
                else:
                    qmode, nscale = "ste", 0.0
                    if (not decoder.is_v3) and (not cells_locked) and (0.0 <= args.top_cell_frac < 1.0):
                        lock_cohort_structural_cells_([fields[mi] for mi in active_rep_mats], args.top_cell_frac)
                        cells_locked = True

                batch_mats = [active_rep_mats[int(i) % len(active_rep_mats)]
                              for i in rng.permutation(max(args.batch_size, len(active_rep_mats)))[:args.batch_size]]
                feat_list, targ_list, uv_act_list = [], [], []
                shapes_hw, x0s, y0s, seeds_b, is_mask_b = [], [], [], [], []
                lo_b, hi_b, mask9_b, cu9_b, sy_b, sz_b, ps_b = [], [], [], [], [], [], []

                for mi in batch_mats:
                    f = fields[mi]
                    h, w, _ = f.native_shape
                    x0 = int(rng.integers(0, w // 4)) * 4
                    y0 = int(rng.integers(0, h // 4)) * 4
                    if (f.source_semantics.get("alpha_mode") == "MASK" or float(f.active_y4.mean().item()) < 0.90) and rng.random() < 0.85:
                        act_yx = torch.nonzero(f.active_y4[0, 0] > 0.5, as_tuple=False)
                        if len(act_yx) > 0:
                            pick = act_yx[int(rng.integers(0, len(act_yx)))]
                            y0 = int((int(pick[0]) * 4 - csz // 2) % h) // 4 * 4
                            x0 = int((int(pick[1]) * 4 - csz // 2) % w) // 4 * 4

                    feat_list.append(f.gather_window_torch(x0, y0, csz, csz, mode=qmode, noise_scale=nscale))
                    ys4_u = torch.arange(y0 // 4, (y0 + csz) // 4, device=device) % f.h4
                    xs4_u = torch.arange(x0 // 4, (x0 + csz) // 4, device=device) % f.w4
                    uv_sub = f.active_y4[:, :, ys4_u][:, :, :, xs4_u].repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
                    uv_act_list.append(uv_sub)
                    if mi in textures_u16:
                        tex = textures_u16[mi]
                        ys = np.arange(y0, y0 + csz) % h
                        xs = np.arange(x0, x0 + csz) % w
                        patch = tex[ys[:, None], xs[None, :]].astype(np.float32) * np.float32(1.0 / 65535.0)
                    else:
                        with closing(NativeCacheReader(Path(cache_by_owner[f.owner]["path"]))) as nr:
                            patch = np.empty((csz, csz, 9), dtype=np.float32)
                            for dy in range(0, csz, 64):
                                for dx in range(0, csz, 64):
                                    gy, gx = (y0 + dy) % h, (x0 + dx) % w
                                    tile = nr.tile(gx // 128, gy // 128)["values"]
                                    ly, lx = gy % 128, gx % 128
                                    sh_p = min(64, 128 - ly, csz - dy)
                                    sw_p = min(64, 128 - lx, csz - dx)
                                    patch[dy:dy + sh_p, dx:dx + sw_p] = tile[ly:ly + sh_p, lx:lx + sw_p]
                    targ_list.append(torch.from_numpy(patch.transpose(2, 0, 1)).to(device))
                    shapes_hw.append((h, w))
                    x0s.append(x0 - 4)
                    y0s.append(y0 - 4)
                    seeds_b.append(f.pcg_seeds_u32)
                    is_mask_b.append(f.source_semantics.get("alpha_mode") == "MASK")
                    lo_b.append(f.lo7)
                    hi_b.append(f.hi7)
                    mask9_b.append(f.mask9)
                    cu9_b.append(f.const_unorm9)
                    sy_b.append(f.step_y)
                    sz_b.append(f.step_z)
                    ps_b.append(f.pcg_scales_param)

                feat_batch = torch.cat(feat_list, dim=0)
                targ_batch = torch.stack(targ_list, dim=0)
                pcg_batch = evaluate_rotated_pcg_batch_torch(shapes_hw, x0s, y0s, csz + 8, csz + 8, seeds_b, device)

                if opt_dec is not None:
                    opt_dec.zero_grad(set_to_none=True)
                opt_lat.zero_grad(set_to_none=True)
                cand_u9, aux_logit = decoder.decode_unorm9(
                    feat_batch, pcg_batch,
                    torch.stack(lo_b, dim=0), torch.stack(hi_b, dim=0),
                    torch.stack(mask9_b, dim=0), torch.stack(cu9_b, dim=0),
                    pcg_scales_b4=torch.stack(ps_b, dim=0),
                    fp16_ste=True, z16_interp=args.z16_interp,
                )
                loss, terms = loss_fn(
                    cand_u9, aux_logit, targ_batch, is_mask_b, feat_batch,
                    torch.cat(sy_b, dim=0), torch.cat(sz_b, dim=0),
                    active_uv_b1hw=torch.cat(uv_act_list, dim=0),
                    rate_lambda=args.rate_lambda, include_ot=(cur_step % 2 == 0),
                )
                loss.backward()
                if opt_dec is not None:
                    torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.5)
                    opt_dec.step()
                    decoder.clamp_head_row_norms_(2.2)
                opt_lat.step()
                if cur_step % 50 == 0:
                    for mi in active_rep_mats:
                        fields[mi].enforce_support_constraints_()
                if cur_step % 100 == 0 or cur_step == args.joint_steps - 1:
                    history.append({"step": cur_step, "mode": qmode, **terms})
                cur_step += 1

            del opt_dec, opt_lat
            textures_u16.clear()
            _atomic_save_torch(ckpt_path, {
                "decoder_state": decoder.state_dict(),
                "fields_state": {k: v.state_dict() for k, v in fields.items()},
                "joint_step": cur_step,
                "cells_locked": cells_locked,
                "refined_owners": sorted(refined_owners),
                "history": history,
            })

        # --- PHASE C: Freeze Exact FP16 Decoder & 100%-Coverage Tiled F32 Source STE Refinement ---
        state = None
        torch.cuda.empty_cache()
        decoder.snap_weights_to_fp16_()
        decoder.eval().requires_grad_(False)

        if (not decoder.is_v3) and (not cells_locked) and (0.0 <= args.top_cell_frac < 1.0) and active_rep_mats:
            lock_cohort_structural_cells_([fields[mi] for mi in active_rep_mats], args.top_cell_frac)
            cells_locked = True

        for mi in active_rep_mats:
            f = fields[mi]
            if f.owner in refined_owners or args.refine_steps <= 0:
                continue
            if time.monotonic() - started > args.max_seconds - 35.0:
                _atomic_save_torch(ckpt_path, {
                    "decoder_state": decoder.state_dict(),
                    "fields_state": {k: v.state_dict() for k, v in fields.items()},
                    "joint_step": cur_step,
                    "cells_locked": cells_locked,
                    "refined_owners": sorted(refined_owners),
                    "history": history,
                })
                print(json.dumps({"status": "PAUSED_REFINE", "refined_owners": sorted(refined_owners)}))
                return

            h, w, _ = f.native_shape
            # Stream exact float32 source from NativeCacheReader into CPU RAM (keeps GPU VRAM < 1.5 GiB!)
            full_f32 = np.empty((h, w, 9), dtype=np.float32)
            with closing(NativeCacheReader(Path(cache_by_owner[f.owner]["path"]))) as nr:
                for ty in range(h // 128):
                    for tx in range(w // 128):
                        full_f32[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128] = nr.tile(tx, ty)["values"]

            targ_cpu = torch.from_numpy(full_f32.transpose(2, 0, 1))
            del full_f32

            # Build list of active 256x256 tiles and cache exact FP32 PCG3D once in CPU RAM (<1.8 GiB GPU VRAM!)
            tsize = 256
            coords = []
            for y0 in range(0, h, tsize):
                for x0 in range(0, w, tsize):
                    sub_act = f.active_y4[0, 0, y0 // 4:(y0 + tsize) // 4, x0 // 4:(x0 + tsize) // 4]
                    sub_z = f.active_z16[0, 0, y0 // 16:(y0 + tsize) // 16, x0 // 16:(x0 + tsize) // 16]
                    if float(sub_act.max()) < 0.5 and float(sub_z.max()) < 0.5:
                        continue
                    coords.append((x0, y0))

            if coords:
                opt_ref = torch.optim.Adam(f.latent_parameters(), lr=5.5e-3)
                sched_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=args.refine_steps, eta_min=5e-4)
                is_m = (f.source_semantics.get("alpha_mode") == "MASK")
                b_tile = 2 if tsize == 512 else 4
                pcg_batches_cpu = []
                uv_batches = []
                for start_i in range(0, len(coords), b_tile):
                    sub_c = coords[start_i:start_i + b_tile]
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

                for rstep in range(args.refine_steps):
                    opt_ref.zero_grad(set_to_none=True)
                    for b_idx, start_i in enumerate(range(0, len(coords), b_tile)):
                        sub_c = coords[start_i:start_i + b_tile]
                        nb = len(sub_c)
                        feats = torch.cat([f.gather_window_torch(x0, y0, tsize, tsize, mode="ste") for x0, y0 in sub_c], dim=0)
                        targs = torch.stack([targ_cpu[:, y0:y0 + tsize, x0:x0 + tsize] for x0, y0 in sub_c], dim=0).to(device, non_blocking=True)
                        pcg_b = pcg_batches_cpu[b_idx].to(device, non_blocking=True)
                        cand_u9, aux_logit = decoder.decode_unorm9(
                            feats, pcg_b,
                            f.lo7.unsqueeze(0).expand(nb, -1), f.hi7.unsqueeze(0).expand(nb, -1),
                            f.mask9.unsqueeze(0).expand(nb, -1), f.const_unorm9.unsqueeze(0).expand(nb, -1),
                            pcg_scales_b4=f.pcg_scales_param.unsqueeze(0).expand(nb, -1),
                            fp16_ste=True, z16_interp=args.z16_interp,
                        )
                        loss, _ = loss_fn(
                            cand_u9, aux_logit, targs, [is_m] * nb, feats,
                            f.step_y.expand(nb, -1, -1, -1), f.step_z.expand(nb, -1, -1, -1),
                            active_uv_b1hw=uv_batches[b_idx],
                            rate_lambda=args.rate_lambda, include_ot=False,
                        )
                        (loss * (nb / max(len(coords), 1))).backward()
                    opt_ref.step()
                    sched_ref.step()
                    f.enforce_support_constraints_()
                del opt_ref, sched_ref, pcg_batches_cpu, uv_batches

            del targ_cpu
            torch.cuda.empty_cache()
            refined_owners.add(f.owner)

        # Save final checkpoint & serialize paid OEG_SC_VRP_BUNDLE_V1 directory
        _atomic_save_torch(ckpt_path, {
            "decoder_state": decoder.state_dict(),
            "fields_state": {k: v.state_dict() for k, v in fields.items()},
            "joint_step": cur_step,
            "cells_locked": cells_locked,
            "refined_owners": sorted(refined_owners),
            "history": history,
        })

        bundle_info = build_paid_bundle(
            decoder, fields, selected_rows, owner_to_rep, out_dir / "bundle",
            deadzone_fine_thresh=args.deadzone_fine, complete_cohort=bool(args.all_cohort),
        )
        summary = {
            "status": "COMPLETE",
            "protocol": PROTOCOL,
            "joint_steps": cur_step,
            "refine_steps": args.refine_steps,
            "rate_lambda": args.rate_lambda,
            "deadzone_fine": args.deadzone_fine,
            "use_uv_safe_mask": bool(args.use_uv_safe_mask),
            "bundle": bundle_info,
            "history_tail": history[-5:],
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
            "actual_paid_bytes": bundle_info["actual_paid_bytes"],
            "cohort_bpp": bundle_info["cohort_bpp"],
            "shared_decoder_fp16_bytes": bundle_info["shared_decoder_fp16_bytes"],
            "manifest": bundle_info["manifest"],
        }))


if __name__ == "__main__":
    main()
