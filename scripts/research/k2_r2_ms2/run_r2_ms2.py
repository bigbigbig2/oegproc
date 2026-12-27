"""Execute Preregistered K2-R2-MS2 (master commit 72a0ea70bf61ecf3a016143dd284f26c584a217c):
  - Part 0A: 72-Stone Staggered Ashlar Masonry Known-Answer Parity Gate (`12` courses, `72` blocks);
  - Part 0B: `Mapsynth/src/calib.rs` 17-Quantile Monotone Curve Parity Gate (`< 1e-3`);
  - Part 1: Full 3x4K Bistro Hard-Bone GPU Evaluation (`mat 202`, `mat 5`, `mat 19`) on local
    `NVIDIA GeForce GTX 1650 Ti` + 5-Column Evolution Contact Sheets (`GT | S2A | POC v1 | MS1 v2 | MS2 v3`).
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

import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
MS1_DIR = REPO_ROOT / "scripts/research/k2_r2_ms1"
POC_DIR = REPO_ROOT / "scripts/research/k2_r2_poc"
S2A_DIR = REPO_ROOT / "artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227"
STEP1_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
K2B_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226"
K2B2_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_k2b2_20261226"
SG_DIR = REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226"

for _p in (REPO_ROOT / "src", THIS_DIR, MS1_DIR, POC_DIR, S2A_DIR, STEP1_DIR, K2B_DIR, K2B2_DIR, SG_DIR):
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
from planar_atlas_and_escape import IndependentOegms1Context  # noqa: E402
from mapsynth_ashlar_and_full_wgsl import (  # noqa: E402
    verify_ashlar_72_stone_known_answer_parity,
    verify_calib_17quantile_parity,
)
from skimage_2k_rag_planar_atlas import (  # noqa: E402
    IndependentOegms2Context,
    encode_ms2_material_gpu,
)

PREREG_COMMIT = "72a0ea70bf61ecf3a016143dd284f26c584a217c"
PREREG_DOC = "docs/research/20261228-k2-r2-ms2-ashlar-full-wgsl-mirror-and-2k-rag.md"
PREREG_SHA256 = "5cd86de7ecacaddab0563cffcc4767fdeae8eee487d11ea6e7238ac700e21a3e"

WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_ms2_20261228"
REPORT_DIR = paths.GATE_REPORTS_DIR / "k2_r2_ms2_20261228"
OLD_POC_WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_gpu_poc_20261228"
OLD_MS1_WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_ms1_20261228"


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


def _audit_ms2_tamper_rejection(packet_bytes: bytes, prior_bytes: bytes, device: torch.device) -> dict[str, Any]:
    rejected = 0
    total = 0

    total += 1
    try:
        IndependentOegms2Context(packet_bytes[:20], prior_bytes, device)
    except ValueError:
        rejected += 1

    total += 1
    bad = bytearray(packet_bytes)
    bad[len(bad) // 2] ^= 0x5A
    try:
        IndependentOegms2Context(bytes(bad), prior_bytes, device)
    except ValueError:
        rejected += 1

    total += 1
    body_dim = bytearray(packet_bytes[:-4])
    struct.pack_into("<H", body_dim, 10, 4090)
    crc_dim = zlib.crc32(bytes(body_dim)) & 0xFFFFFFFF
    try:
        IndependentOegms2Context(bytes(body_dim) + struct.pack("<I", crc_dim), prior_bytes, device)
    except ValueError:
        rejected += 1

    total += 1
    body_sec = bytearray(packet_bytes[:-4])
    struct.pack_into("<I", body_sec, 20, 9999999)
    crc_sec = zlib.crc32(bytes(body_sec)) & 0xFFFFFFFF
    try:
        IndependentOegms2Context(bytes(body_sec) + struct.pack("<I", crc_sec), prior_bytes, device)
    except ValueError:
        rejected += 1

    if rejected != total:
        raise RuntimeError(f"Tamper rejection failed: {rejected}/{total}")
    return {"malicious_cases_tested": total, "malicious_cases_rejected": rejected}


def main() -> int:
    t_wall0 = time.perf_counter()
    _verify_preregistration()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for K2-R2-MS2!")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    vram_total_mb = round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 1)
    print(f"[K2-R2-MS2] Verified preregistration {PREREG_COMMIT[:7]} | GPU: {gpu_name} ({vram_total_mb} MiB)", flush=True)

    t_p0 = time.perf_counter()
    with gpu_lock():
        p0a = verify_ashlar_72_stone_known_answer_parity(device)
        p0b = verify_calib_17quantile_parity()
    part0_res = {"ashlar_72_stone": p0a, "calib_17_quantile": p0b, "elapsed_seconds": round(time.perf_counter() - t_p0, 3)}
    print(
        f"[K2-R2-MS2] Part 0A+0B Parity Gates PASSED in {part0_res['elapsed_seconds']}s: "
        f"courses={p0a['detected_courses']}/12, stones={p0a['detected_stones']}/72 (err={p0a['mean_course_centerline_err_4k_px']}px) | "
        f"calib_err={p0b['rough_17quantile_max_err']}",
        flush=True,
    )

    _, prior_bytes = build_static_micro_filter_bank()
    prior_path = WORK_DIR / "r2_micro_filter_bank_v1.oegprior"
    prior_path.write_bytes(prior_bytes)
    prior_sha = _sha256(prior_bytes)

    print("[K2-R2-MS2] Loading Bistro glTF & UV index...", flush=True)
    scene = UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    materials = {m["mat_index"]: m for m in sg.decode_bistro_material_bindings_independent(BIND_PATH.read_bytes())}
    meshes, im_bindings = s2a.build_gltf_uv_raster_index(scene)

    material_reports: list[dict[str, Any]] = []
    sum_direct_bytes = 0
    sum_s2a_bytes = 0
    sum_poc_bytes = 0
    sum_ms1_bytes = 0
    sum_ms2_bytes = 0

    total_seams = 0
    max_f32_halo = 0.0
    total_bc_halo = 0
    tamper_tested = 0
    tamper_rejected = 0

    for spec in TARGET_SPECS:
        mi = int(spec["mat_index"])
        label = spec["label"]
        md = materials[mi]
        H, W = md["display_hw_svbrdf"]
        print(f"\n[K2-R2-MS2] === Processing mat {mi}: {md['name']} ({H}x{W}) ===", flush=True)

        mat_uv = s2a.rasterize_material_uv_mask_from_gltf(mi, H, W, meshes, scene)
        nm_id = int(md["slots"]["nm"])
        union_uv = s2a.rasterize_slot_uv_mask_from_gltf(nm_id, H, W, meshes, im_bindings)
        maps_4k_clean = _load_full_4k_canonical_maps(scene, md)

        with gpu_lock():
            torch.cuda.reset_peak_memory_stats(device)
            ms2_pkt, enc_ledger = encode_ms2_material_gpu(maps_4k_clean, union_uv, prior_bytes, device)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)

        ms2_path = WORK_DIR / f"{label}.oegms2"
        ms2_path.write_bytes(ms2_pkt)
        assert ms2_path.stat().st_size == enc_ledger["total_bytes"]

        print(
            f"[K2-R2-MS2] Encoded {label} in {enc_ledger['cuda_encode_seconds']:.2f}s (VRAM {peak_vram_mb} MiB): "
            f"{len(ms2_pkt):,} B ({enc_ledger['bpp_4k']:.5f} bpp)",
            flush=True,
        )

        del maps_4k_clean
        gc.collect()

        disk_ms2 = ms2_path.read_bytes()
        disk_prior = prior_path.read_bytes()
        sec_res = _audit_ms2_tamper_rejection(disk_ms2, disk_prior, device)
        tamper_tested += sec_res["malicious_cases_tested"]
        tamper_rejected += sec_res["malicious_cases_rejected"]

        poc_pkt = (OLD_POC_WORK_DIR / f"{label}.oegr2").read_bytes()
        ms1_pkt = (OLD_MS1_WORK_DIR / f"{label}_pure.oegms1").read_bytes()

        with gpu_lock():
            ctx_ms2 = IndependentOegms2Context(disk_ms2, disk_prior, device)
            ctx_ms1 = IndependentOegms1Context(ms1_pkt, disk_prior, device)
            ctx_poc = IndependentOegr2Context(poc_pkt, disk_prior, device)

        b_ty = spec["windows"][1][1] // 256
        b_tx = spec["windows"][1][2] // 256
        halo_ms2 = audit_macroblock_288_halo_and_webgpu_bc(ctx_ms2, base_ty=b_ty, base_tx=b_tx)

        total_seams += halo_ms2["seam_pairs_checked"]
        max_f32_halo = max(max_f32_halo, halo_ms2["pre_bc_float32_max_abs_diff"])
        total_bc_halo += halo_ms2["post_bc_webgpu_halo_diff_bytes"]

        print(
            f"[K2-R2-MS2] Halo 288x288: Pre-BC f32={halo_ms2['pre_bc_float32_max_abs_diff']:.2e}, "
            f"WebGPU BC7/BC5={halo_ms2['post_bc_webgpu_halo_diff_bytes']} B "
            f"(BC tail {halo_ms2['webgpu_bc_tail_median_ms']:.3f} ms, cold max {halo_ms2['cold_read_bytes_max']:,} B)",
            flush=True,
        )

        with tempfile.TemporaryDirectory(dir=WORK_DIR) as tmp_str:
            tmp_p = Path(tmp_str)
            dir_slots, dir_bytes = _decode_archived_baseline_slots(md, "direct_target", tmp_p)
            s2a_slots, s2a_bytes = _decode_archived_baseline_slots(md, "s2a_uv_only_target", tmp_p)

            sum_direct_bytes += dir_bytes
            sum_s2a_bytes += s2a_bytes
            sum_poc_bytes += len(poc_pkt)
            sum_ms1_bytes += len(ms1_pkt)
            sum_ms2_bytes += len(disk_ms2)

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
                    poc_crop, _ = ctx_poc.decode_window_from_macroblocks(wy0, wx0, 512, 512)
                    ms1_crop, _ = ctx_ms1.decode_window_from_macroblocks(wy0, wx0, 512, 512)
                    ms2_crop, ms2_cold = ctx_ms2.decode_window_from_macroblocks(wy0, wx0, 512, 512)

                m_mat_w = mat_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                m_uni_w = union_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                eval_mask = m_mat_w if float(m_mat_w.mean()) >= 0.05 else m_uni_w

                m_dir = evaluate_window_all_metrics(gt_crop, dir_crop, eval_mask, k2.render_10probe_ldr)
                m_s2a = evaluate_window_all_metrics(gt_crop, s2a_crop, eval_mask, k2.render_10probe_ldr)
                m_poc = evaluate_window_all_metrics(gt_crop, poc_crop, eval_mask, k2.render_10probe_ldr)
                m_ms1 = evaluate_window_all_metrics(gt_crop, ms1_crop, eval_mask, k2.render_10probe_ldr)
                m_ms2 = evaluate_window_all_metrics(gt_crop, ms2_crop, eval_mask, k2.render_10probe_ldr)

                s2a_bpp = 8.0 * s2a_bytes / float(H * W)
                poc_bpp = 8.0 * len(poc_pkt) / float(H * W)
                ms1_bpp = 8.0 * len(ms1_pkt) / float(H * W)
                ms2_bpp = enc_ledger["bpp_4k"]

                sheet_rel = f"visuals/{label}_{w_tag}_5col_ms2.png"
                save_highres_r2_contact_sheet(
                    REPORT_DIR / sheet_rel,
                    f"K2-R2-MS2 Evolution | mat {mi} ({md['name']}) [{wy0}:{wy0+512}, {wx0}:{wx0+512}] | active_uv={float(eval_mask.mean()):.3f}",
                    [
                        ("1. GT Canonical (24.00 bpp)", gt_crop),
                        (f"2. S2A ({s2a_bytes/1024:.1f}KB, {s2a_bpp:.3f}bpp)", s2a_crop),
                        (f"3. R2-POC v1 ({len(poc_pkt)/1024:.1f}KB, {poc_bpp:.4f}bpp)", poc_crop),
                        (f"4. R2-MS1 v2 ({len(ms1_pkt)/1024:.1f}KB, {ms1_bpp:.4f}bpp)", ms1_crop),
                        (f"5. R2-MS2 v3 ({len(disk_ms2)/1024:.1f}KB, {ms2_bpp:.4f}bpp)", ms2_crop),
                    ],
                )
                print(
                    f"  [{w_tag}] rSWD: S2A={m_s2a['rswd_10probe']:.4f} | v1={m_poc['rswd_10probe']:.4f} | v2={m_ms1['rswd_10probe']:.4f} -> v3={m_ms2['rswd_10probe']:.4f} || "
                    f"SlopeCos: v1={m_poc['strong_slope_cos_sim']:.3f} | v2={m_ms1['strong_slope_cos_sim']:.3f} -> v3={m_ms2['strong_slope_cos_sim']:.3f} || "
                    f"G82_W1: v1={m_poc['unclamped_g82_spec_w1']:.4f} | v2={m_ms1['unclamped_g82_spec_w1']:.4f} -> v3={m_ms2['unclamped_g82_spec_w1']:.4f}",
                    flush=True,
                )
                win_reports.append(
                    {
                        "window_tag": w_tag,
                        "origin_yx": [wy0, wx0],
                        "mat_uv_active_frac": round(float(m_mat_w.mean()), 6),
                        "union_uv_active_frac": round(float(m_uni_w.mean()), 6),
                        "contact_sheet_5col": f"artifacts/gate_reports/k2_r2_ms2_20261228/{sheet_rel}",
                        "ms2_cold_reads_bytes": ms2_cold,
                        "metrics": {
                            "direct_jxl_target": m_dir,
                            "s2a_uv_only_target": m_s2a,
                            "r2_poc_v1": m_poc,
                            "r2_ms1_v2": m_ms1,
                            "r2_ms2_v3": m_ms2,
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
                "packet_path": f"artifacts/tmp_probes/k2_r2_ms2_20261228/{label}.oegms2",
                "packet_sha256": _sha256(disk_ms2),
                "peak_cuda_vram_mb": peak_vram_mb,
                "byte_comparison_full_4k": {
                    "direct_jxl_target_bytes": dir_bytes,
                    "s2a_uv_only_target_bytes": s2a_bytes,
                    "s2a_uv_only_target_bpp": round(8.0 * s2a_bytes / float(H * W), 6),
                    "r2_poc_v1_bytes": len(poc_pkt),
                    "r2_poc_v1_bpp": round(8.0 * len(poc_pkt) / float(H * W), 6),
                    "r2_ms1_v2_bytes": len(ms1_pkt),
                    "r2_ms1_v2_bpp": round(8.0 * len(ms1_pkt) / float(H * W), 6),
                    "r2_ms2_v3_bytes": len(disk_ms2),
                    "r2_ms2_v3_bpp": enc_ledger["bpp_4k"],
                    "ms2_compression_vs_s2a_x": round(s2a_bytes / float(len(disk_ms2)), 2),
                },
                "encoder_ledger": enc_ledger,
                "halo_and_webgpu_bc_audit": halo_ms2,
                "evaluated_windows": win_reports,
            }
        )

    total_wall_s = round(time.perf_counter() - t_wall0, 2)
    tot_texels = 3 * 4096 * 4096
    summary = {
        "campaign": "K2-R2-MS2",
        "preregistered_commit": PREREG_COMMIT,
        "preregistered_protocol_sha256": PREREG_SHA256,
        "gpu_device": gpu_name,
        "gpu_total_vram_mb": vram_total_mb,
        "total_wall_clock_seconds": total_wall_s,
        "part0_parity_gates": part0_res,
        "shared_static_prior": {
            "path": "artifacts/tmp_probes/k2_r2_ms2_20261228/r2_micro_filter_bank_v1.oegprior",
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
            "r2_poc_v1_total_bytes": sum_poc_bytes,
            "r2_poc_v1_mean_bpp": round(8.0 * sum_poc_bytes / float(tot_texels), 6),
            "r2_ms1_v2_total_bytes": sum_ms1_bytes,
            "r2_ms1_v2_mean_bpp": round(8.0 * sum_ms1_bytes / float(tot_texels), 6),
            "r2_ms2_v3_total_bytes": sum_ms2_bytes,
            "r2_ms2_v3_mean_bpp": round(8.0 * sum_ms2_bytes / float(tot_texels), 6),
            "ms2_compression_vs_s2a_x": round(sum_s2a_bytes / float(sum_ms2_bytes), 2),
        },
        "halo_and_security_summary": {
            "total_288x288_float32_seams_checked": total_seams,
            "max_pre_bc_float32_seam_diff": max_f32_halo,
            "total_post_bc_webgpu_halo_diff_bytes": total_bc_halo,
            "malicious_tamper_cases_tested": tamper_tested,
            "malicious_tamper_cases_rejected": tamper_rejected,
        },
        "materials": material_reports,
    }
    (REPORT_DIR / "final_decision.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(
        f"\n[K2-R2-MS2] DONE in {total_wall_s:.1f}s! "
        f"S2A={sum_s2a_bytes:,} B ({summary['three_4k_materials_aggregate_ledger']['s2a_uv_only_target_mean_bpp']:.4f} bpp) -> "
        f"MS2={sum_ms2_bytes:,} B ({summary['three_4k_materials_aggregate_ledger']['r2_ms2_v3_mean_bpp']:.5f} bpp, "
        f"{summary['three_4k_materials_aggregate_ledger']['ms2_compression_vs_s2a_x']}x smaller than S2A!)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
