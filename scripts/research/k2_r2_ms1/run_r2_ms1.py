"""Execute Preregistered K2-R2-MS1 (master commit 6f312b7a36ffc04ed744af61490f08ad5475312f):
Step 1 (Faithful P2 Port of MapSynth 2D Watershed + 64-Ray Polar Stone Tracer + Voronoi/Spall Shader)
+ Step 2 (100% Gap-Free Topological Planar UV Partition + 64x64 Zero-DCT Local Residual Escape Hatch)
on local NVIDIA GeForce GTX 1650 Ti across the frozen 3x4K Bistro materials & 6 windows.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
POC_DIR = REPO_ROOT / "scripts/research/k2_r2_poc"
S2A_DIR = REPO_ROOT / "artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227"
STEP1_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
K2B_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226"
K2B2_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_k2b2_20261226"
SG_DIR = REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226"

for _p in (REPO_ROOT / "src", THIS_DIR, POC_DIR, S2A_DIR, STEP1_DIR, K2B_DIR, K2B2_DIR, SG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oegproc import paths  # noqa: E402
from oegproc.bc_tail import gpu_lock  # noqa: E402
from oegproc.gltf_io import UniversalGltfScene  # noqa: E402
import codec_s2a as s2a  # noqa: E402
import run_bistro_sg2mr as sg  # noqa: E402
import run_k2b as k2  # noqa: E402
import run_step2a_bistro as r_s2a  # noqa: E402

from codec_r2_gpu import (  # noqa: E402
    IndependentOegr2Context,
    build_static_micro_filter_bank,
)
from eval_r2_diagnostics import (  # noqa: E402
    audit_macroblock_288_halo_and_webgpu_bc,
    evaluate_window_all_metrics,
    save_highres_r2_contact_sheet,
)
from run_r2_poc import (  # noqa: E402
    BIND_PATH,
    TARGET_SPECS,
    _decode_archived_baseline_slots,
    _load_full_4k_canonical_maps,
)
from mapsynth_trace_port import verify_mapsynth_49_stone_upstream_parity  # noqa: E402
from planar_atlas_and_escape import (  # noqa: E402
    IndependentOegms1Context,
    encode_ms1_material_gpu,
)

PREREG_COMMIT = "6f312b7a36ffc04ed744af61490f08ad5475312f"
PREREG_DOC = "docs/research/20261228-k2-r2-ms1-mapsynth-trace-and-planar-partition.md"
PREREG_SHA256 = "b7ba8bc2b73644d26ba4093683aa4864a09aa2e82ffc41858df59f88c089ef59"

WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_ms1_20261228"
REPORT_DIR = paths.GATE_REPORTS_DIR / "k2_r2_ms1_20261228"
OLD_POC_WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_gpu_poc_20261228"


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _verify_preregistration() -> bytes:
    blob = subprocess.check_output(["git", "show", f"{PREREG_COMMIT}:{PREREG_DOC}"], cwd=REPO_ROOT)
    actual = _sha256(blob)
    if actual != PREREG_SHA256:
        raise RuntimeError(f"Preregistration SHA mismatch: {actual} != {PREREG_SHA256}")
    cur = (REPO_ROOT / PREREG_DOC).read_bytes()
    if not cur.startswith(blob):
        raise RuntimeError("Working tree preregistration prefix modified!")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "preregistered_protocol.md").write_bytes(blob)
    return blob


def _audit_ms1_tamper_rejection(packet_bytes: bytes, prior_bytes: bytes, device: torch.device) -> dict[str, Any]:
    rejected = 0
    total = 0

    # 1. Truncated header
    total += 1
    try:
        IndependentOegms1Context(packet_bytes[:20], prior_bytes, device)
    except ValueError:
        rejected += 1

    # 2. Bit-flip CRC corruption
    total += 1
    bad = bytearray(packet_bytes)
    bad[len(bad) // 2] ^= 0x5A
    try:
        IndependentOegms1Context(bytes(bad), prior_bytes, device)
    except ValueError:
        rejected += 1

    # 3. Malicious inner dimension tamper + valid outer CRC32 re-sign
    total += 1
    body_dim = bytearray(packet_bytes[:-4])
    struct.pack_into("<H", body_dim, 10, 4090)
    crc_dim = zlib.crc32(bytes(body_dim)) & 0xFFFFFFFF
    try:
        IndependentOegms1Context(bytes(body_dim) + struct.pack("<I", crc_dim), prior_bytes, device)
    except ValueError:
        rejected += 1

    # 4. Malicious section length inflation + valid outer CRC32 re-sign
    total += 1
    body_sec = bytearray(packet_bytes[:-4])
    struct.pack_into("<I", body_sec, 20, 9999999)
    crc_sec = zlib.crc32(bytes(body_sec)) & 0xFFFFFFFF
    try:
        IndependentOegms1Context(bytes(body_sec) + struct.pack("<I", crc_sec), prior_bytes, device)
    except ValueError:
        rejected += 1

    if rejected != total:
        raise RuntimeError(f"Tamper rejection failed: {rejected}/{total}")
    return {"malicious_cases_tested": total, "malicious_cases_rejected": rejected}


def main() -> int:
    t_wall0 = time.perf_counter()
    _verify_preregistration()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for K2-R2-MS1!")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    vram_total_mb = round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 1)
    print(f"[K2-R2-MS1] Verified preregistration {PREREG_COMMIT[:7]} | GPU: {gpu_name} ({vram_total_mb} MiB)", flush=True)

    # Part 0: Mandatory MapSynth 49-Stone Known-Answer Parity Gate!
    t_p0 = time.perf_counter()
    with gpu_lock():
        part0_res = verify_mapsynth_49_stone_upstream_parity(device)
    part0_res["elapsed_seconds"] = round(time.perf_counter() - t_p0, 3)
    print(
        f"[K2-R2-MS1] Part 0 Parity Gate PASSED in {part0_res['elapsed_seconds']}s: "
        f"stones={part0_res['detected_stones']}/49, ray_err={part0_res['mean_64ray_outline_err_m']:.6f}m, "
        f"face_R={part0_res['isolated_face_r_u8']}, bed_R={part0_res['isolated_bed_r_u8']}",
        flush=True,
    )

    _, prior_bytes = build_static_micro_filter_bank()
    prior_path = WORK_DIR / "r2_micro_filter_bank_v1.oegprior"
    prior_path.write_bytes(prior_bytes)
    prior_sha = _sha256(prior_bytes)

    print("[K2-R2-MS1] Loading Bistro glTF & UV index...", flush=True)
    scene = UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    materials = {m["mat_index"]: m for m in sg.decode_bistro_material_bindings_independent(BIND_PATH.read_bytes())}
    meshes, im_bindings = s2a.build_gltf_uv_raster_index(scene)

    material_reports: list[dict[str, Any]] = []
    sum_direct_bytes = 0
    sum_s2a_bytes = 0
    sum_old_poc_bytes = 0
    sum_pure_bytes = 0
    sum_guarded_bytes = 0

    total_seams_pure = 0
    total_seams_guarded = 0
    max_f32_halo_pure = 0.0
    max_f32_halo_guarded = 0.0
    total_bc_halo_pure = 0
    total_bc_halo_guarded = 0
    tamper_tested = 0
    tamper_rejected = 0

    for spec in TARGET_SPECS:
        mi = int(spec["mat_index"])
        label = spec["label"]
        md = materials[mi]
        H, W = md["display_hw_svbrdf"]
        print(f"\n[K2-R2-MS1] === Processing mat {mi}: {md['name']} ({H}x{W}) ===", flush=True)

        mat_uv = s2a.rasterize_material_uv_mask_from_gltf(mi, H, W, meshes, scene)
        nm_id = int(md["slots"]["nm"])
        union_uv = s2a.rasterize_slot_uv_mask_from_gltf(nm_id, H, W, meshes, im_bindings)
        maps_4k_clean = _load_full_4k_canonical_maps(scene, md)

        with gpu_lock():
            torch.cuda.reset_peak_memory_stats(device)
            pure_pkt, guard_pkt, enc_ledger = encode_ms1_material_gpu(maps_4k_clean, union_uv, prior_bytes, device)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)

        pure_path = WORK_DIR / f"{label}_pure.oegms1"
        guard_path = WORK_DIR / f"{label}_guarded.oegms1"
        pure_path.write_bytes(pure_pkt)
        guard_path.write_bytes(guard_pkt)
        assert pure_path.stat().st_size == enc_ledger["pure_total_bytes"]
        assert guard_path.stat().st_size == enc_ledger["guarded_total_bytes"]

        print(
            f"[K2-R2-MS1] Encoded {label} in {enc_ledger['total_pair_cuda_encode_seconds']:.2f}s (VRAM {peak_vram_mb} MiB): "
            f"Pure={len(pure_pkt):,} B ({enc_ledger['pure_bpp_4k']:.5f} bpp) | "
            f"Guarded={len(guard_pkt):,} B ({enc_ledger['guarded_bpp_4k']:.5f} bpp)",
            flush=True,
        )

        # Free 4K GT maps BEFORE instantiating independent zero-GT decoders!
        del maps_4k_clean
        gc.collect()

        disk_pure = pure_path.read_bytes()
        disk_guard = guard_path.read_bytes()
        disk_prior = prior_path.read_bytes()

        sec_pure = _audit_ms1_tamper_rejection(disk_pure, disk_prior, device)
        sec_guard = _audit_ms1_tamper_rejection(disk_guard, disk_prior, device)
        tamper_tested += sec_pure["malicious_cases_tested"] + sec_guard["malicious_cases_tested"]
        tamper_rejected += sec_pure["malicious_cases_rejected"] + sec_guard["malicious_cases_rejected"]

        old_poc_pkt = (OLD_POC_WORK_DIR / f"{label}.oegr2").read_bytes()
        old_poc_prior = (OLD_POC_WORK_DIR / "r2_micro_filter_bank_v1.oegprior").read_bytes()

        with gpu_lock():
            ctx_pure = IndependentOegms1Context(disk_pure, disk_prior, device)
            ctx_guard = IndependentOegms1Context(disk_guard, disk_prior, device)
            ctx_old_poc = IndependentOegr2Context(old_poc_pkt, old_poc_prior, device)

        b_ty = spec["windows"][1][1] // 256
        b_tx = spec["windows"][1][2] // 256
        halo_pure = audit_macroblock_288_halo_and_webgpu_bc(ctx_pure, base_ty=b_ty, base_tx=b_tx)
        halo_guard = audit_macroblock_288_halo_and_webgpu_bc(ctx_guard, base_ty=b_ty, base_tx=b_tx)

        total_seams_pure += halo_pure["seam_pairs_checked"]
        total_seams_guarded += halo_guard["seam_pairs_checked"]
        max_f32_halo_pure = max(max_f32_halo_pure, halo_pure["pre_bc_float32_max_abs_diff"])
        max_f32_halo_guarded = max(max_f32_halo_guarded, halo_guard["pre_bc_float32_max_abs_diff"])
        total_bc_halo_pure += halo_pure["post_bc_webgpu_halo_diff_bytes"]
        total_bc_halo_guarded += halo_guard["post_bc_webgpu_halo_diff_bytes"]

        print(
            f"[K2-R2-MS1] Halo 288x288: Pure f32={halo_pure['pre_bc_float32_max_abs_diff']:.2e}, BC={halo_pure['post_bc_webgpu_halo_diff_bytes']} B | "
            f"Guarded f32={halo_guard['pre_bc_float32_max_abs_diff']:.2e}, BC={halo_guard['post_bc_webgpu_halo_diff_bytes']} B "
            f"(WebGPU BC tail {halo_guard['webgpu_bc_tail_median_ms']:.3f} ms)",
            flush=True,
        )

        with tempfile.TemporaryDirectory(dir=WORK_DIR) as tmp_str:
            tmp_p = Path(tmp_str)
            dir_slots, dir_bytes = _decode_archived_baseline_slots(md, "direct_target", tmp_p)
            s2a_slots, s2a_bytes = _decode_archived_baseline_slots(md, "s2a_uv_only_target", tmp_p)

            sum_direct_bytes += dir_bytes
            sum_s2a_bytes += s2a_bytes
            sum_old_poc_bytes += len(old_poc_pkt)
            sum_pure_bytes += len(disk_pure)
            sum_guarded_bytes += len(disk_guard)

            win_reports: list[dict[str, Any]] = []
            for w_tag, wy0, wx0 in spec["windows"]:
                gt_crop = r_s2a._load_bistro_canonical_gt_crop(scene, md, wy0, wx0, 512, 512)
                dir_crop = r_s2a._eval_bistro_crop_maps(
                    md, dir_slots, wy0, wx0, 512, 512, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                s2a_crop = r_s2a._eval_bistro_crop_maps(
                    md, s2a_slots, wy0, wx0, 512, 512, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                with gpu_lock():
                    old_crop, _ = ctx_old_poc.decode_window_from_macroblocks(wy0, wx0, 512, 512)
                    pure_crop, pure_cold = ctx_pure.decode_window_from_macroblocks(wy0, wx0, 512, 512)
                    guard_crop, guard_cold = ctx_guard.decode_window_from_macroblocks(wy0, wx0, 512, 512)

                m_mat_w = mat_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                m_uni_w = union_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                eval_mask = m_mat_w if float(m_mat_w.mean()) >= 0.05 else m_uni_w

                m_dir = evaluate_window_all_metrics(gt_crop, dir_crop, eval_mask, k2.render_10probe_ldr)
                m_s2a = evaluate_window_all_metrics(gt_crop, s2a_crop, eval_mask, k2.render_10probe_ldr)
                m_old = evaluate_window_all_metrics(gt_crop, old_crop, eval_mask, k2.render_10probe_ldr)
                m_pure = evaluate_window_all_metrics(gt_crop, pure_crop, eval_mask, k2.render_10probe_ldr)
                m_guard = evaluate_window_all_metrics(gt_crop, guard_crop, eval_mask, k2.render_10probe_ldr)

                s2a_bpp = 8.0 * s2a_bytes / float(H * W)
                old_bpp = 8.0 * len(old_poc_pkt) / float(H * W)
                pure_bpp = enc_ledger["pure_bpp_4k"]
                guard_bpp = enc_ledger["guarded_bpp_4k"]

                sheet_rel = f"visuals/{label}_{w_tag}_5col.png"
                save_highres_r2_contact_sheet(
                    REPORT_DIR / sheet_rel,
                    f"K2-R2-MS1 Before-vs-After | mat {mi} ({md['name']}) [{wy0}:{wy0+512}, {wx0}:{wx0+512}] | active_uv={float(eval_mask.mean()):.3f}",
                    [
                        ("1. GT Canonical (24.00 bpp)", gt_crop),
                        (f"2. S2A ({s2a_bytes/1024:.1f}KB, {s2a_bpp:.3f}bpp)", s2a_crop),
                        (f"3. Old R2-POC ({len(old_poc_pkt)/1024:.1f}KB, {old_bpp:.4f}bpp)", old_crop),
                        (f"4. MS1-Pure ({len(disk_pure)/1024:.1f}KB, {pure_bpp:.4f}bpp)", pure_crop),
                        (f"5. MS1-Guard ({len(disk_guard)/1024:.1f}KB, {guard_bpp:.4f}bpp)", guard_crop),
                    ],
                )
                print(
                    f"  [{w_tag}] rSWD: S2A={m_s2a['rswd_10probe']:.4f} | Old={m_old['rswd_10probe']:.4f} -> "
                    f"Pure={m_pure['rswd_10probe']:.4f} / Guard={m_guard['rswd_10probe']:.4f} || "
                    f"SlopeCos: Old={m_old['strong_slope_cos_sim']:.3f} -> Pure={m_pure['strong_slope_cos_sim']:.3f} / Guard={m_guard['strong_slope_cos_sim']:.3f} || "
                    f"G82_W1: Old={m_old['unclamped_g82_spec_w1']:.4f} -> Pure={m_pure['unclamped_g82_spec_w1']:.4f} / Guard={m_guard['unclamped_g82_spec_w1']:.4f}",
                    flush=True,
                )
                win_reports.append(
                    {
                        "window_tag": w_tag,
                        "origin_yx": [wy0, wx0],
                        "mat_uv_active_frac": round(float(m_mat_w.mean()), 6),
                        "union_uv_active_frac": round(float(m_uni_w.mean()), 6),
                        "contact_sheet_5col": f"artifacts/gate_reports/k2_r2_ms1_20261228/{sheet_rel}",
                        "pure_cold_reads_bytes": pure_cold,
                        "guarded_cold_reads_bytes": guard_cold,
                        "metrics": {
                            "direct_jxl_target": m_dir,
                            "s2a_uv_only_target": m_s2a,
                            "old_k2_r2_poc": m_old,
                            "ms1_pure": m_pure,
                            "ms1_guarded": m_guard,
                        },
                    }
                )
            del dir_slots, s2a_slots
            gc.collect()

        material_reports.append(
            {
                "mat_index": mi,
                "name": md["name"],
                "workflow": md["workflow"],
                "resolution_4k": [H, W],
                "pure_packet_path": f"artifacts/tmp_probes/k2_r2_ms1_20261228/{label}_pure.oegms1",
                "pure_packet_sha256": _sha256(disk_pure),
                "guarded_packet_path": f"artifacts/tmp_probes/k2_r2_ms1_20261228/{label}_guarded.oegms1",
                "guarded_packet_sha256": _sha256(disk_guard),
                "peak_cuda_vram_mb": peak_vram_mb,
                "byte_comparison_full_4k": {
                    "direct_jxl_target_bytes": dir_bytes,
                    "s2a_uv_only_target_bytes": s2a_bytes,
                    "s2a_uv_only_target_bpp": round(8.0 * s2a_bytes / float(H * W), 6),
                    "old_k2_r2_poc_bytes": len(old_poc_pkt),
                    "old_k2_r2_poc_bpp": round(8.0 * len(old_poc_pkt) / float(H * W), 6),
                    "ms1_pure_bytes": len(disk_pure),
                    "ms1_pure_bpp": enc_ledger["pure_bpp_4k"],
                    "ms1_guarded_bytes": len(disk_guard),
                    "ms1_guarded_bpp": enc_ledger["guarded_bpp_4k"],
                    "pure_compression_vs_s2a_x": round(s2a_bytes / float(len(disk_pure)), 2),
                    "guarded_compression_vs_s2a_x": round(s2a_bytes / float(len(disk_guard)), 2),
                },
                "encoder_ledger": enc_ledger,
                "halo_audit_pure": halo_pure,
                "halo_audit_guarded": halo_guard,
                "evaluated_windows": win_reports,
            }
        )

    total_wall_s = round(time.perf_counter() - t_wall0, 2)
    tot_texels = 3 * 4096 * 4096
    summary = {
        "campaign": "K2-R2-MS1",
        "preregistered_commit": PREREG_COMMIT,
        "preregistered_protocol_sha256": PREREG_SHA256,
        "gpu_device": gpu_name,
        "gpu_total_vram_mb": vram_total_mb,
        "total_wall_clock_seconds": total_wall_s,
        "part0_mapsynth_49_stone_parity": part0_res,
        "shared_static_prior": {
            "path": "artifacts/tmp_probes/k2_r2_ms1_20261228/r2_micro_filter_bank_v1.oegprior",
            "bytes": len(prior_bytes),
            "sha256": prior_sha,
            "per_material_neural_weights_bytes": 0,
            "pixel_dct_bytes": 0,
        },
        "three_4k_materials_aggregate_ledger": {
            "total_logical_texels": tot_texels,
            "direct_jxl_target_total_bytes": sum_direct_bytes,
            "s2a_uv_only_target_total_bytes": sum_s2a_bytes,
            "s2a_uv_only_target_mean_bpp": round(8.0 * sum_s2a_bytes / float(tot_texels), 6),
            "old_k2_r2_poc_total_bytes": sum_old_poc_bytes,
            "old_k2_r2_poc_mean_bpp": round(8.0 * sum_old_poc_bytes / float(tot_texels), 6),
            "ms1_pure_total_bytes": sum_pure_bytes,
            "ms1_pure_mean_bpp": round(8.0 * sum_pure_bytes / float(tot_texels), 6),
            "ms1_guarded_total_bytes": sum_guarded_bytes,
            "ms1_guarded_mean_bpp": round(8.0 * sum_guarded_bytes / float(tot_texels), 6),
            "pure_compression_vs_s2a_x": round(sum_s2a_bytes / float(sum_pure_bytes), 2),
            "guarded_compression_vs_s2a_x": round(sum_s2a_bytes / float(sum_guarded_bytes), 2),
        },
        "halo_and_security_summary": {
            "pure_288x288_float32_seams_checked": total_seams_pure,
            "pure_max_pre_bc_float32_seam_diff": max_f32_halo_pure,
            "pure_post_bc_webgpu_halo_diff_bytes": total_bc_halo_pure,
            "guarded_288x288_float32_seams_checked": total_seams_guarded,
            "guarded_max_pre_bc_float32_seam_diff": max_f32_halo_guarded,
            "guarded_post_bc_webgpu_halo_diff_bytes": total_bc_halo_guarded,
            "malicious_tamper_cases_tested": tamper_tested,
            "malicious_tamper_cases_rejected": tamper_rejected,
        },
        "materials": material_reports,
    }
    (REPORT_DIR / "final_decision.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(
        f"\n[K2-R2-MS1] DONE in {total_wall_s:.1f}s! "
        f"S2A={sum_s2a_bytes:,} B ({summary['three_4k_materials_aggregate_ledger']['s2a_uv_only_target_mean_bpp']:.4f} bpp) -> "
        f"MS1-Pure={sum_pure_bytes:,} B ({summary['three_4k_materials_aggregate_ledger']['ms1_pure_mean_bpp']:.5f} bpp, {summary['three_4k_materials_aggregate_ledger']['pure_compression_vs_s2a_x']}x) | "
        f"MS1-Guarded={sum_guarded_bytes:,} B ({summary['three_4k_materials_aggregate_ledger']['ms1_guarded_mean_bpp']:.5f} bpp, {summary['three_4k_materials_aggregate_ledger']['guarded_compression_vs_s2a_x']}x)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
