"""Execute Preregistered K2-R2-POC (master commit 49a0aa64112f4350e44e3419768a80ce11a66550):
15-Minute PyTorch CUDA GPU Route-2 Inverse-Procedural Material Re-synthesis Prototype
across 3 representative 4096x4096 Bistro hard-bone materials (mat 202, mat 5, mat 19).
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

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
S2A_DIR = REPO_ROOT / "artifacts/tmp_probes/step2a_uv_cov2x2_bistro_20261227"
STEP1_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
K2B_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226"
K2B2_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_k2b2_20261226"
SG_DIR = REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226"

for _p in (REPO_ROOT / "src", THIS_DIR, S2A_DIR, STEP1_DIR, K2B_DIR, K2B2_DIR, SG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oegproc import paths  # noqa: E402
from oegproc.bc_tail import gpu_lock  # noqa: E402
from oegproc.gltf_io import UniversalGltfScene  # noqa: E402
import codec_k2b3 as c3  # noqa: E402
import codec_s2a as s2a  # noqa: E402
import run_bistro_sg2mr as sg  # noqa: E402
import run_k2b as k2  # noqa: E402
import run_step2a_bistro as r_s2a  # noqa: E402

from codec_r2_gpu import (  # noqa: E402
    IndependentOegr2Context,
    build_static_micro_filter_bank,
    encode_material_oegr2_gpu,
)
from eval_r2_diagnostics import (  # noqa: E402
    audit_macroblock_288_halo_and_webgpu_bc,
    evaluate_window_all_metrics,
    save_highres_r2_contact_sheet,
)

PREREG_COMMIT = "49a0aa64112f4350e44e3419768a80ce11a66550"
PREREG_DOC = "docs/research/20261228-k2-r2-gpu-inverse-procedural-poc.md"
PREREG_SHA256 = "f1886eb0c95a725f8a9611161fa8288076b8dbf268991954c1fe9435f19c5abe"

WORK_DIR = paths.TMP_GPU_PROBES_DIR / "k2_r2_gpu_poc_20261228"
REPORT_DIR = paths.GATE_REPORTS_DIR / "k2_r2_gpu_poc_20261228"
SLOTS_S2A_DIR = S2A_DIR / "bistro_slots_s2a"
SLOTS_STEP1_DIR = STEP1_DIR / "bistro_slots"
BIND_PATH = SG_DIR / "bistro_254_material_bindings.oegbsg"

TARGET_SPECS = [
    {
        "mat_index": 202,
        "label": "mat202_cobblestone_4K",
        "windows": [
            ("frozen_top_left_0_0", 0, 0),
            ("active_peak_2560_512", 2560, 512),
        ],
    },
    {
        "mat_index": 5,
        "label": "mat005_concrete_brick_4K",
        "windows": [
            ("frozen_top_left_0_0", 0, 0),
            ("active_peak_2560_2048", 2560, 2048),
        ],
    },
    {
        "mat_index": 19,
        "label": "mat019_paris_doors_atlas_4K",
        "windows": [
            ("frozen_top_left_0_0", 0, 0),
            ("active_peak_0_3584", 0, 3584),
        ],
    },
]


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


def _load_full_4k_canonical_maps(scene: UniversalGltfScene, md: dict) -> dict[str, np.ndarray]:
    """Load full 4096x4096 canonical PBR maps in 512-row strips with dielectric F0 guard
    matching S2A candidate/physical semantics.
    """
    H, W = md["display_hw_svbrdf"]
    out = {
        "albedo": np.empty((H, W, 3), dtype=np.float32),
        "nx": np.empty((H, W), dtype=np.float32),
        "ny": np.empty((H, W), dtype=np.float32),
        "rough": np.empty((H, W), dtype=np.float32),
        "ao": np.empty((H, W), dtype=np.float32),
        "metal": np.empty((H, W), dtype=np.float32),
        "aux": np.empty((H, W), dtype=np.float32),
    }
    # Preload raw slot images once for this material
    wf = md["workflow"]
    sl = md["slots"]
    from PIL import Image
    sdicts: dict[int, dict[str, np.ndarray]] = {}
    for role, im_i in sl.items():
        if role not in ("bc", "nm", "mr", "oc"):
            continue
        with Image.open(scene.base_dir / scene.gltf["images"][int(im_i)]["uri"]) as pim:
            rgba = np.asarray(pim.convert("RGBA"))
        d: dict[str, np.ndarray] = {}
        if role == "bc":
            d["diff"] = rgba[..., :3].copy()
            if md["alpha_mode"] in ("MASK", "BLEND") and int(rgba[..., 3].min()) < 255:
                d["alpha"] = rgba[..., 3].copy()
        elif role == "nm":
            d["nx"] = rgba[..., 0].copy()
            d["ny"] = rgba[..., 1].copy()
            if wf == "ddna":
                d["gloss"] = rgba[..., 3].copy()
        elif role == "mr":
            if wf == "metallic_roughness":
                d["orm_rough"] = rgba[..., 1].copy()
                d["orm_metal"] = rgba[..., 2].copy()
            else:
                d["spec"] = rgba[..., :3].copy()
                if wf == "specular_glossiness":
                    d["spec_gloss"] = rgba[..., 3].copy()
        elif role == "oc":
            d["ao"] = rgba[..., 0].copy()
        del rgba
        sdicts[int(im_i)] = d

    for y0 in range(0, H, 512):
        strip = r_s2a._eval_bistro_crop_maps(
            md, sdicts, y0, 0, 512, W, apply_metal_deadzone=True, apply_f0_ringing_guard=True
        )
        for k in out:
            out[k][y0 : y0 + 512] = strip[k]
    del sdicts
    gc.collect()
    return out


def _decode_archived_baseline_slots(md: dict, arm: str, tmp_dir: Path) -> tuple[dict[int, dict[str, np.ndarray]], int]:
    """Decode archived Direct-JXL Target or S2A UV-Only Target slot packets once per material."""
    slot_ids = sorted({int(i) for role, i in md["slots"].items() if role in ("nm", "bc", "mr", "oc")})
    decoded: dict[int, dict[str, np.ndarray]] = {}
    total_bytes = 0
    for i in slot_ids:
        if arm == "direct_target":
            p = SLOTS_STEP1_DIR / "direct_target" / f"im_{i:03d}.oegbs3"
            blob = p.read_bytes()
            total_bytes += len(blob)
            ctx = c3.DecodedBs3SlotContext(blob, tmp_dir, f"dir_{i}")
            decoded[i] = ctx.decode_full_slot_dict()
        elif arm == "s2a_uv_only_target":
            p = SLOTS_S2A_DIR / "s2a_uv_only_target" / f"im_{i:03d}.oegbs2a"
            blob = p.read_bytes()
            total_bytes += len(blob)
            ctx = s2a.DecodedBs2aSlotContext(blob, tmp_dir, f"s2a_{i}")
            decoded[i] = ctx.decode_full_slot_dict()
        else:
            raise ValueError(arm)
    return decoded, total_bytes


def _audit_tamper_rejection(packet_bytes: bytes, prior_bytes: bytes, device: torch.device) -> dict[str, Any]:
    """Verify independent decoder deterministically rejects truncated, CRC-corrupted,
    and re-CRC'd dimension/section-tampered malicious packets!
    """
    rejected = 0
    total = 0

    # 1. Truncated packet
    total += 1
    try:
        IndependentOegr2Context(packet_bytes[:20], prior_bytes, device)
    except ValueError:
        rejected += 1

    # 2. Payload bit-flip (CRC mismatch)
    total += 1
    bad_crc = bytearray(packet_bytes)
    bad_crc[len(bad_crc) // 2] ^= 0x55
    try:
        IndependentOegr2Context(bytes(bad_crc), prior_bytes, device)
    except ValueError:
        rejected += 1

    # 3. Malicious inner dimension tamper + valid outer CRC32 re-signing!
    total += 1
    tampered_body = bytearray(packet_bytes[:-4])
    # H is at offset 10 (<u2); set to non-multiple of 256 (e.g., 4090) and re-sign CRC
    struct.pack_into("<H", tampered_body, 10, 4090)
    new_crc = zlib.crc32(bytes(tampered_body)) & 0xFFFFFFFF
    try:
        IndependentOegr2Context(bytes(tampered_body) + struct.pack("<I", new_crc), prior_bytes, device)
    except ValueError:
        rejected += 1

    # 4. Malicious section length inflation + valid outer CRC32 re-signing!
    total += 1
    tampered_sec = bytearray(packet_bytes[:-4])
    struct.pack_into("<I", tampered_sec, 16, 9999999)
    new_crc2 = zlib.crc32(bytes(tampered_sec)) & 0xFFFFFFFF
    try:
        IndependentOegr2Context(bytes(tampered_sec) + struct.pack("<I", new_crc2), prior_bytes, device)
    except ValueError:
        rejected += 1

    if rejected != total:
        raise RuntimeError(f"Security tamper check failed: {rejected}/{total}")
    return {"malicious_cases_tested": total, "malicious_cases_rejected": rejected}


def main() -> int:
    t_wall0 = time.perf_counter()
    _verify_preregistration()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for K2-R2-POC!")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    vram_total_mb = round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 1)
    print(f"[K2-R2-POC] Verified preregistration {PREREG_COMMIT[:7]} | GPU: {gpu_name} ({vram_total_mb} MiB)", flush=True)

    # Build & freeze global static 16-kernel micro-relief prior (<= 16 KiB)
    _, prior_bytes = build_static_micro_filter_bank()
    prior_path = WORK_DIR / "r2_micro_filter_bank_v1.oegprior"
    prior_path.write_bytes(prior_bytes)
    prior_sha = _sha256(prior_bytes)
    print(f"[K2-R2-POC] Static micro filter bank: {len(prior_bytes)} B (sha256={prior_sha[:12]}...)", flush=True)

    print("[K2-R2-POC] Loading Bistro glTF & UV index...", flush=True)
    scene = UniversalGltfScene(paths.BISTRO_GLTF_PATH)
    materials = {m["mat_index"]: m for m in sg.decode_bistro_material_bindings_independent(BIND_PATH.read_bytes())}
    meshes, im_bindings = s2a.build_gltf_uv_raster_index(scene)

    material_reports: list[dict[str, Any]] = []
    sum_direct_bytes = 0
    sum_s2a_bytes = 0
    sum_r2_bytes = 0
    total_halo_seams = 0
    total_bc_halo_diff = 0
    max_pre_halo_diff = 0.0

    for spec in TARGET_SPECS:
        mi = int(spec["mat_index"])
        label = spec["label"]
        md = materials[mi]
        H, W = md["display_hw_svbrdf"]
        print(f"\n[K2-R2-POC] === Processing mat {mi}: {md['name']} ({H}x{W}) ===", flush=True)

        mat_uv = s2a.rasterize_material_uv_mask_from_gltf(mi, H, W, meshes, scene)
        nm_id = int(md["slots"]["nm"])
        union_uv = s2a.rasterize_slot_uv_mask_from_gltf(nm_id, H, W, meshes, im_bindings)
        maps_4k_clean = _load_full_4k_canonical_maps(scene, md)

        # Step A: PyTorch CUDA Inverse-Procedural Encoding under gpu_lock!
        with gpu_lock():
            torch.cuda.reset_peak_memory_stats(device)
            pkt_bytes, enc_ledger = encode_material_oegr2_gpu(maps_4k_clean, union_uv, prior_bytes, device)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)

        pkt_path = WORK_DIR / f"{label}.oegr2"
        pkt_path.write_bytes(pkt_bytes)
        assert pkt_path.stat().st_size == enc_ledger["total_bytes"]
        pkt_sha = _sha256(pkt_bytes)
        print(
            f"[K2-R2-POC] Encoded {label}: {len(pkt_bytes):,} B ({enc_ledger['bpp_4k']:.5f} bpp) "
            f"in {enc_ledger['cuda_encode_seconds']:.2f}s on {gpu_name} (peak VRAM {peak_vram_mb} MiB)",
            flush=True,
        )

        # Release 4K source maps BEFORE independent zero-GT decoding!
        del maps_4k_clean
        gc.collect()

        # Step B: Tamper rejection + Zero-GT Independent 288x288 Macroblock Context + Halo & WebGPU BC Audit!
        disk_pkt = pkt_path.read_bytes()
        disk_prior = prior_path.read_bytes()
        sec_audit = _audit_tamper_rejection(disk_pkt, disk_prior, device)
        with gpu_lock():
            indep_ctx = IndependentOegr2Context(disk_pkt, disk_prior, device)
        halo_audit = audit_macroblock_288_halo_and_webgpu_bc(
            indep_ctx,
            base_ty=spec["windows"][1][1] // 256,
            base_tx=spec["windows"][1][2] // 256,
        )
        print(
            f"[K2-R2-POC] Halo 288x288 ({halo_audit['seam_pairs_checked']} pairs): "
            f"Pre-BC f32 max_diff={halo_audit['pre_bc_float32_max_abs_diff']:.2e}, "
            f"WebGPU BC7/BC5 diff={halo_audit['post_bc_webgpu_halo_diff_bytes']} B "
            f"(BC tail {halo_audit['webgpu_bc_tail_median_ms']:.3f} ms, cold read max {halo_audit['cold_read_bytes_max']:,} B)",
            flush=True,
        )
        total_halo_seams += halo_audit["seam_pairs_checked"]
        total_bc_halo_diff += halo_audit["post_bc_webgpu_halo_diff_bytes"]
        max_pre_halo_diff = max(max_pre_halo_diff, halo_audit["pre_bc_float32_max_abs_diff"])

        # Step C: Decode archived Direct-JXL Target & S2A UV-Only Target baselines + Evaluate paired 512x512 windows!
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as tmp_str:
            tmp_p = Path(tmp_str)
            dir_slots, dir_bytes = _decode_archived_baseline_slots(md, "direct_target", tmp_p)
            s2a_slots, s2a_bytes = _decode_archived_baseline_slots(md, "s2a_uv_only_target", tmp_p)

            sum_direct_bytes += dir_bytes
            sum_s2a_bytes += s2a_bytes
            sum_r2_bytes += len(disk_pkt)

            win_reports: list[dict[str, Any]] = []
            for w_tag, wy0, wx0 in spec["windows"]:
                # Canonical archived GT crop (exact S2A reference)
                gt_crop = r_s2a._load_bistro_canonical_gt_crop(scene, md, wy0, wx0, 512, 512)
                dir_crop = r_s2a._eval_bistro_crop_maps(
                    md, dir_slots, wy0, wx0, 512, 512, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                s2a_crop = r_s2a._eval_bistro_crop_maps(
                    md, s2a_slots, wy0, wx0, 512, 512, apply_metal_deadzone=True, apply_f0_ringing_guard=True
                )
                with gpu_lock():
                    r2_crop, win_cold = indep_ctx.decode_window_from_macroblocks(wy0, wx0, 512, 512)

                m_mat_w = mat_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                m_uni_w = union_uv[wy0 : wy0 + 512, wx0 : wx0 + 512]
                eval_mask = m_mat_w if float(m_mat_w.mean()) >= 0.05 else m_uni_w

                m_dir = evaluate_window_all_metrics(gt_crop, dir_crop, eval_mask, k2.render_10probe_ldr)
                m_s2a = evaluate_window_all_metrics(gt_crop, s2a_crop, eval_mask, k2.render_10probe_ldr)
                m_r2 = evaluate_window_all_metrics(gt_crop, r2_crop, eval_mask, k2.render_10probe_ldr)

                sheet_rel = f"visuals/{label}_{w_tag}.png"
                dir_bpp = 8.0 * dir_bytes / float(H * W)
                s2a_bpp = 8.0 * s2a_bytes / float(H * W)
                r2_bpp = enc_ledger["bpp_4k"]
                save_highres_r2_contact_sheet(
                    REPORT_DIR / sheet_rel,
                    f"K2-R2-POC | mat {mi} ({md['name']}) [{wy0}:{wy0+512}, {wx0}:{wx0+512}] | active_uv={float(eval_mask.mean()):.3f}",
                    [
                        ("GT Canonical (24.00 bpp BC ref)", gt_crop),
                        (f"Direct-JXL ({dir_bytes/1024:.1f} KB = {dir_bpp:.3f} bpp)", dir_crop),
                        (f"S2A UV-Only ({s2a_bytes/1024:.1f} KB = {s2a_bpp:.3f} bpp)", s2a_crop),
                        (f"Route-2 GPU ({len(disk_pkt)/1024:.1f} KB = {r2_bpp:.4f} bpp)", r2_crop),
                    ],
                )
                print(
                    f"  [{w_tag}] rSWD: Dir={m_dir['rswd_10probe']:.4f} | S2A={m_s2a['rswd_10probe']:.4f} | R2={m_r2['rswd_10probe']:.4f} || "
                    f"PSD_dB: Dir={m_dir['psd_hf_rolloff_db']:.2f} | R2={m_r2['psd_hf_rolloff_db']:.2f} || "
                    f"UnclampG82_W1: Dir={m_dir['unclamped_g82_spec_w1']:.4f} | R2={m_r2['unclamped_g82_spec_w1']:.4f}",
                    flush=True,
                )
                win_reports.append(
                    {
                        "window_tag": w_tag,
                        "origin_yx": [wy0, wx0],
                        "mat_uv_active_frac": round(float(m_mat_w.mean()), 6),
                        "union_uv_active_frac": round(float(m_uni_w.mean()), 6),
                        "contact_sheet": f"artifacts/gate_reports/k2_r2_gpu_poc_20261228/{sheet_rel}",
                        "window_macroblock_cold_reads_bytes": win_cold,
                        "metrics": {
                            "direct_jxl_target": m_dir,
                            "s2a_uv_only_target": m_s2a,
                            "route2_gpu_oegr2": m_r2,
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
                "packet_path": f"artifacts/tmp_probes/k2_r2_gpu_poc_20261228/{label}.oegr2",
                "packet_sha256": pkt_sha,
                "peak_cuda_vram_mb": peak_vram_mb,
                "byte_comparison_full_4k": {
                    "direct_jxl_target_bytes": dir_bytes,
                    "direct_jxl_target_bpp": round(8.0 * dir_bytes / float(H * W), 6),
                    "s2a_uv_only_target_bytes": s2a_bytes,
                    "s2a_uv_only_target_bpp": round(8.0 * s2a_bytes / float(H * W), 6),
                    "route2_oegr2_bytes": len(disk_pkt),
                    "route2_oegr2_bpp": enc_ledger["bpp_4k"],
                    "compression_vs_direct_x": round(dir_bytes / float(len(disk_pkt)), 2),
                    "compression_vs_s2a_x": round(s2a_bytes / float(len(disk_pkt)), 2),
                    "compression_vs_24bpp_bc_x": round((3 * H * W) / float(len(disk_pkt)), 1),
                },
                "encoder_ledger": enc_ledger,
                "security_tamper_audit": sec_audit,
                "halo_and_webgpu_bc_audit": halo_audit,
                "evaluated_windows": win_reports,
            }
        )

    total_wall_s = round(time.perf_counter() - t_wall0, 2)
    total_texels_3x4k = 3 * 4096 * 4096
    summary = {
        "campaign": "K2-R2-POC",
        "preregistered_commit": PREREG_COMMIT,
        "preregistered_protocol_sha256": PREREG_SHA256,
        "gpu_device": gpu_name,
        "gpu_total_vram_mb": vram_total_mb,
        "total_wall_clock_seconds": total_wall_s,
        "shared_static_prior": {
            "path": "artifacts/tmp_probes/k2_r2_gpu_poc_20261228/r2_micro_filter_bank_v1.oegprior",
            "bytes": len(prior_bytes),
            "sha256": prior_sha,
            "per_material_neural_weights_bytes": 0,
            "pixel_dct_bytes": 0,
        },
        "three_4k_materials_aggregate_ledger": {
            "total_logical_texels": total_texels_3x4k,
            "direct_jxl_target_total_bytes": sum_direct_bytes,
            "direct_jxl_target_mean_bpp": round(8.0 * sum_direct_bytes / float(total_texels_3x4k), 6),
            "s2a_uv_only_target_total_bytes": sum_s2a_bytes,
            "s2a_uv_only_target_mean_bpp": round(8.0 * sum_s2a_bytes / float(total_texels_3x4k), 6),
            "route2_oegr2_total_bytes": sum_r2_bytes,
            "route2_oegr2_mean_bpp": round(8.0 * sum_r2_bytes / float(total_texels_3x4k), 6),
            "route2_plus_unamortized_static_prior_bpp": round(8.0 * (sum_r2_bytes + len(prior_bytes)) / float(total_texels_3x4k), 6),
            "aggregate_compression_vs_s2a_x": round(sum_s2a_bytes / float(sum_r2_bytes), 2),
            "aggregate_compression_vs_direct_x": round(sum_direct_bytes / float(sum_r2_bytes), 2),
            "aggregate_compression_vs_24bpp_bc_x": round((3.0 * total_texels_3x4k) / float(sum_r2_bytes), 1),
        },
        "halo_and_security_summary": {
            "total_288x288_float32_seams_checked": total_halo_seams,
            "max_pre_bc_float32_seam_diff": max_pre_halo_diff,
            "total_post_bc_webgpu_halo_diff_bytes": total_bc_halo_diff,
            "all_tamper_tests_rejected": True,
        },
        "materials": material_reports,
    }
    decision_path = REPORT_DIR / "final_decision.json"
    decision_path.write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(
        f"\n[K2-R2-POC] DONE in {total_wall_s:.1f}s! 3x4K Total: S2A={sum_s2a_bytes:,} B -> Route-2={sum_r2_bytes:,} B "
        f"({summary['three_4k_materials_aggregate_ledger']['route2_oegr2_mean_bpp']:.5f} bpp, "
        f"{summary['three_4k_materials_aggregate_ledger']['aggregate_compression_vs_s2a_x']}x smaller than S2A!)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
