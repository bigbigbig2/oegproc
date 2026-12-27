"""Post-decode multi-layer visual & physical diagnostics for K2-R2-POC.

Strictly isolated from `codec_r2_gpu.py`. Evaluates:
1) Standard LDR FLIP 1.7 (67 ppd) across ordinary, specular, and 82-deg grazing probes;
2) Ten-probe perceptual appearance distribution rSWD + Judge V3 multi-scale texture SWD;
3) Unclamped High-Precision GGX (1e-12 NDF floor, fixing r < 0.2371 truncation) 82-deg grazing
   Wasserstein-1, peak highlight contrast ratio, and 5-angle off-axis grazing motion differential;
4) 2D Radial PSD High-Frequency Rolloff (dB) to detect blur/smoothing;
5) Bounded 288x288 Pre-BC float32 Halo seam audit + real GTX 1650 Ti WebGPU `bc7_bc5_multimode_tail.wgsl`
   Post-BC 16-px Halo 0-Byte block identity audit;
6) High-resolution 4-col x 4-row (1536x1640) rendered contact sheets.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import flip_evaluator
import numpy as np
from PIL import Image, ImageDraw

from oegproc.bc_tail import run_webgpu_bc_tail_batch, slice_macro288_to_quadrant_pages
from oegproc.judge import judge_v3 as judge


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def eval_ldr_flip(ref_srgb: np.ndarray, cand_srgb: np.ndarray) -> tuple[np.ndarray, float]:
    err_map, mean_val, _ = flip_evaluator.evaluate(
        ref_srgb.astype(np.float32),
        cand_srgb.astype(np.float32),
        "LDR",
        inputsRGB=True,
        applyMagma=False,
        computeMeanError=True,
        parameters={"ppd": 67.0},
    )
    return err_map[..., 0].astype(np.float32), float(mean_val)


def render_unclamped_ggx_probes(
    maps: dict[str, np.ndarray],
    probes: list[tuple[tuple[float, float, float], tuple[float, float, float], float]],
    denom_eps: float = 1e-12,
) -> np.ndarray:
    """High-precision float64/float32 Cook-Torrance GGX renderer with `denom_eps = 1e-12`
    so low-roughness sharp highlights (e.g., rough = 0.04 < 0.2371) are never truncated!
    Returns sRGB display images [P, H, W, 3] in [0, 1].
    """
    c_lin = _srgb_to_linear(maps["albedo"]).astype(np.float64)
    metal = np.clip(maps["metal"].astype(np.float64), 0.0, 1.0)[..., None]
    ao = np.clip(maps["ao"].astype(np.float64), 0.0, 1.0)[..., None]
    rough = np.clip(maps["rough"].astype(np.float64), 0.025, 1.0)
    nx = np.clip(maps["nx"].astype(np.float64), -0.995, 0.995)
    ny = np.clip(maps["ny"].astype(np.float64), -0.995, 0.995)
    nz = np.sqrt(np.maximum(1e-8, 1.0 - nx * nx - ny * ny))

    c_diff = c_lin * (1.0 - metal)
    f0 = 0.04 * (1.0 - metal) + c_lin * metal
    a = rough * rough
    a2 = a * a
    k_g = ((rough + 1.0) ** 2) * 0.125
    inv_pi = 1.0 / math.pi

    out_srgb: list[np.ndarray] = []
    for (vx, vy, vz), (lx, ly, lz), rad in probes:
        vn = math.sqrt(vx * vx + vy * vy + vz * vz)
        ln = math.sqrt(lx * lx + ly * ly + lz * lz)
        vx, vy, vz = vx / vn, vy / vn, vz / vn
        lx, ly, lz = lx / ln, ly / ln, lz / ln
        hx, hy, hz = vx + lx, vy + ly, vz + lz
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hn, hy / hn, hz / hn

        ndl = np.maximum(1e-4, nx * lx + ny * ly + nz * lz)
        ndv = np.maximum(0.04, nx * vx + ny * vy + nz * vz)
        ndh = np.maximum(0.0, nx * hx + ny * hy + nz * hz)
        vdh = max(0.0, vx * hx + vy * hy + vz * hz)

        denom = ndh * ndh * (a2 - 1.0) + 1.0
        d_ggx = a2 * inv_pi / np.maximum(denom * denom, denom_eps)
        g_v = ndv / np.maximum(ndv * (1.0 - k_g) + k_g, 1e-6)
        g_l = ndl / np.maximum(ndl * (1.0 - k_g) + k_g, 1e-6)
        f_term = f0 + (1.0 - f0) * ((1.0 - vdh) ** 5)
        spec = (d_ggx * g_v * g_l) / np.maximum(4.0 * ndv * ndl, 0.035)

        l_out = rad * ndl[..., None] * (c_diff * inv_pi * ao + f_term * spec[..., None])
        # Reinhard HDR -> linear display -> sRGB
        lin_disp = np.clip(l_out / (1.0 + l_out), 0.0, 1.0).astype(np.float32)
        out_srgb.append(_linear_to_srgb(lin_disp))
    return np.stack(out_srgb, axis=0)


def build_offaxis_and_grazing_probes() -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """5 off-axis 75..82 deg grazing sweep probes + 1 canonical 82-deg grazing + 1 oblique ordinary probe."""
    tilt_l = math.radians(76.0)
    az_off = math.radians(7.5)
    light_off = (math.sin(tilt_l) * math.sin(az_off), math.sin(tilt_l) * math.cos(az_off), math.cos(tilt_l))
    probes: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for deg in np.linspace(75.0, 82.0, 5):
        t = math.radians(float(deg))
        probes.append(((0.0, -math.sin(t), math.cos(t)), light_off, 3.2))
    # Index 5: extreme 82-deg grazing probe
    probes.append(((0.0, -0.99027, 0.13917), (0.0, 0.99027, 0.13917), 3.2))
    # Index 6: oblique directional relief inspection probe (shows stone/door 3D relief crisply!)
    probes.append(((0.18, -0.24, 0.954), (-0.58, 0.58, 0.572), 2.8))
    return probes


def evaluate_window_all_metrics(
    gt_maps: dict[str, np.ndarray],
    cand_maps: dict[str, np.ndarray],
    active_mask: np.ndarray,
    render_10probe_ldr_fn: Any,
) -> dict[str, Any]:
    """Comprehensive paired evaluation on a 512x512 window (both full window and active M_uv)."""
    act = active_mask.astype(bool) if bool(active_mask.any()) else np.ones_like(gt_maps["nx"], dtype=bool)

    gt_10, gt_tm30, _ = render_10probe_ldr_fn(gt_maps, gt_maps["aux"])
    ca_10, ca_tm30, _ = render_10probe_ldr_fn(cand_maps, cand_maps["aux"])

    full_flips: list[float] = []
    act_flips: list[float] = []
    for p_i in range(10):
        emap, f_mean = eval_ldr_flip(gt_10[p_i], ca_10[p_i])
        full_flips.append(f_mean)
        act_flips.append(float(emap[act].mean()))

    rswd = float(judge._sliced_wasserstein_with_spatial_tags(gt_tm30, ca_tm30, act, macro_tile=128))

    # Judge V3 2D PSD high-frequency rolloff (dB) & multiscale texture SWD (diagnostic only, never backpropagated!)
    psd_diag = judge._eval_2d_psd_diagnostics(gt_maps, cand_maps, act)

    gabor_bank = judge._build_log_gabor_bank(gt_maps["nx"].shape[0], gt_maps["nx"].shape[1])
    gt_feat = judge._extract_multiscale_texture_features(gt_maps, gabor_bank)
    ca_feat = judge._extract_multiscale_texture_features(cand_maps, gabor_bank)
    tex_swd = float(judge._sliced_wasserstein_with_spatial_tags(gt_feat, ca_feat, act, macro_tile=128))

    # Unclamped (1e-12) off-axis & 82-deg grazing GGX diagnostic
    u_probes = build_offaxis_and_grazing_probes()
    gt_u = render_unclamped_ggx_probes(gt_maps, u_probes, denom_eps=1e-12)
    ca_u = render_unclamped_ggx_probes(cand_maps, u_probes, denom_eps=1e-12)

    gt_g82_lum = (0.2126 * gt_u[5, ..., 0] + 0.7152 * gt_u[5, ..., 1] + 0.0722 * gt_u[5, ..., 2])[act]
    ca_g82_lum = (0.2126 * ca_u[5, ..., 0] + 0.7152 * ca_u[5, ..., 1] + 0.0722 * ca_u[5, ..., 2])[act]
    unclamped_g82_w1 = float(np.mean(np.abs(np.sort(gt_g82_lum) - np.sort(ca_g82_lum))))
    gt_p99_contrast = float(np.percentile(gt_g82_lum, 99) - np.percentile(gt_g82_lum, 50))
    ca_p99_contrast = float(np.percentile(ca_g82_lum, 99) - np.percentile(ca_g82_lum, 50))
    spec_peak_retention = float(ca_p99_contrast / max(gt_p99_contrast, 1e-4))

    # 5-angle off-axis grazing reflection temporal/angular stability
    diff_seq = ca_u[:5][:, act, :] - gt_u[:5][:, act, :]
    motion_diff = float(np.mean(np.abs(np.diff(diff_seq, axis=0))))

    # Dielectric metal leak & structural gradient alignment on strong edges
    diel = act & (gt_maps["metal"] <= 0.02)
    n_diel = int(diel.sum())
    metal_p99 = float(np.percentile(cand_maps["metal"][diel], 99)) if n_diel >= 32 else 0.0
    metal_max = float(cand_maps["metal"][diel].max()) if n_diel > 0 else 0.0

    # Structural normal orientation cosine similarity on top 15% strongest GT slope texels
    gt_smag = np.sqrt(gt_maps["nx"] ** 2 + gt_maps["ny"] ** 2)
    strong = act & (gt_smag >= max(0.08, float(np.percentile(gt_smag[act], 85))))
    if int(strong.sum()) >= 32:
        ca_smag = np.maximum(np.sqrt(cand_maps["nx"] ** 2 + cand_maps["ny"] ** 2), 1e-5)
        cos_sim = float(
            np.mean(
                (gt_maps["nx"][strong] * cand_maps["nx"][strong] + gt_maps["ny"][strong] * cand_maps["ny"][strong])
                / (gt_smag[strong] * ca_smag[strong])
            )
        )
    else:
        cos_sim = 1.0

    return {
        "flip_full_ordinary": round(float(np.mean(full_flips[6:9])), 6),
        "flip_full_specular": round(float(np.mean(full_flips[:6])), 6),
        "flip_full_grazing82": round(float(full_flips[9]), 6),
        "flip_active_ordinary": round(float(np.mean(act_flips[6:9])), 6),
        "flip_active_specular": round(float(np.mean(act_flips[:6])), 6),
        "flip_active_grazing82": round(float(act_flips[9]), 6),
        "rswd_10probe": round(rswd, 6),
        "stoch_multiscale_swd": round(tex_swd, 6),
        "psd_hf_rolloff_db": round(float(psd_diag["psd_radial_hf_rolloff_db"]), 4),
        "psd_checkerboard_spike": round(float(psd_diag["psd_checkerboard_spike_ratio"]), 4),
        "psd_azimuthal_aniso_l1": round(float(psd_diag["psd_azimuthal_aniso_l1"]), 4),
        "unclamped_g82_spec_w1": round(unclamped_g82_w1, 6),
        "unclamped_g82_peak_contrast_ratio": round(spec_peak_retention, 4),
        "offaxis_5angle_motion_diff": round(motion_diff, 6),
        "strong_slope_cos_sim": round(cos_sim, 4),
        "dielectric_metal_leak_p99": round(metal_p99, 6),
        "dielectric_metal_leak_max": round(metal_max, 6),
    }


def _maps288_to_u8_9ch(mb: dict[str, np.ndarray]) -> np.ndarray:
    """Pack float32 288x288 maps into canonical [288, 288, 9] uint8 tensor for sealed WebGPU BC7/BC5 tail."""
    planes = [
        mb["albedo"][..., 0],
        mb["albedo"][..., 1],
        mb["albedo"][..., 2],
        (mb["nx"] + 1.0) * 0.5,
        (mb["ny"] + 1.0) * 0.5,
        mb["ao"],
        mb["rough"],
        mb["metal"],
        mb["aux"],
    ]
    return np.clip(np.rint(np.stack(planes, axis=-1) * 255.0), 0, 255).astype(np.uint8)


def audit_macroblock_288_halo_and_webgpu_bc(ctx: Any, base_ty: int = 0, base_tx: int = 0) -> dict[str, Any]:
    """Verify:
    1) 4x4 = 16 independently decoded 288x288 macroblocks (24 horizontal/vertical 32-px overlap seams)
       in float32 Pre-BC space;
    2) 2x2 = 4 adjacent 288x288 macroblocks passed through real GTX 1650 Ti WebGPU
       `bc7_bc5_multimode_tail.wgsl` (`run_webgpu_bc_tail_batch`) for exact 0-Byte BC7/BC5 overlap!
    """
    grid_mb: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    cold_reads: list[int] = []
    # Decode in deliberately scrambled non-raster order to prove zero hidden cross-tile state!
    coords = [(r, c) for r in range(4) for c in range(4)]
    scrambled = coords[::-2] + coords[-2::-2]
    for dr, dc in scrambled:
        mb, cb = ctx.decode_macroblock_288((base_ty + dr) % (ctx.full_h // 256), (base_tx + dc) % (ctx.full_w // 256))
        grid_mb[(dr, dc)] = mb
        cold_reads.append(cb)

    max_f32_diff = 0.0
    seam_pairs = 0
    # Horizontal seams: right 32 px [256:288] of (r, c) == left 32 px [0:32] of (r, c+1)
    for r in range(4):
        for c in range(3):
            a, b = grid_mb[(r, c)], grid_mb[(r, c + 1)]
            for k in a:
                d = float(np.max(np.abs(a[k][:, 256:288] - b[k][:, 0:32])))
                max_f32_diff = max(max_f32_diff, d)
            seam_pairs += 1
    # Vertical seams: bottom 32 px [256:288] of (r, c) == top 32 px [0:32] of (r+1, c)
    for r in range(3):
        for c in range(4):
            a, b = grid_mb[(r, c)], grid_mb[(r + 1, c)]
            for k in a:
                d = float(np.max(np.abs(a[k][256:288, :] - b[k][0:32, :])))
                max_f32_diff = max(max_f32_diff, d)
            seam_pairs += 1

    # Real GTX 1650 Ti WebGPU BC7/BC5 hardware page Halo byte audit on 2x2 adjacent macroblocks!
    cases = [
        {"name": f"mb_{idx}", "pages_u8": slice_macro288_to_quadrant_pages(_maps288_to_u8_9ch(mb))}
        for idx, mb in enumerate((grid_mb[(0, 0)], grid_mb[(0, 1)], grid_mb[(1, 0)], grid_mb[(1, 1)]))
    ]
    bc_res = run_webgpu_bc_tail_batch(cases, measure_timing=True, timing_rounds=8, timing_warmup=2)
    pages = np.stack([it["blocks"] for it in bc_res["items"]], axis=0)  # [4, 4, 3, 36, 36, 16] uint8

    # Across horizontal macroblock boundary (mb0=(0,0) right quadrants q1,q3 cols [32:36] == mb1=(0,1) left quadrants q0,q2 cols [0:4])
    bc_diff_bytes = 0
    for q_left, q_right in ((1, 0), (3, 2)):
        bc_diff_bytes += int(np.count_nonzero(pages[0, q_left, :, :, 32:36, :] != pages[1, q_right, :, :, 0:4, :]))
        bc_diff_bytes += int(np.count_nonzero(pages[2, q_left, :, :, 32:36, :] != pages[3, q_right, :, :, 0:4, :]))
    # Across vertical macroblock boundary (mb0=(0,0) bottom quadrants q2,q3 rows [32:36] == mb2=(1,0) top quadrants q0,q1 rows [0:4])
    for q_bot, q_top in ((2, 0), (3, 1)):
        bc_diff_bytes += int(np.count_nonzero(pages[0, q_bot, :, 32:36, :, :] != pages[2, q_top, :, 0:4, :, :]))
        bc_diff_bytes += int(np.count_nonzero(pages[1, q_bot, :, 32:36, :, :] != pages[3, q_top, :, 0:4, :, :]))

    timing_info = bc_res.get("timing") or {}
    t_cases = timing_info.get("cases", []) if isinstance(timing_info, dict) else []
    p50_ms = float(np.median([float(c["p50_ms"]) for c in t_cases])) if t_cases else 0.0

    return {
        "seam_pairs_checked": seam_pairs,
        "pre_bc_float32_max_abs_diff": max_f32_diff,
        "post_bc_webgpu_halo_diff_bytes": bc_diff_bytes,
        "webgpu_bc_tail_median_ms": round(p50_ms, 4),
        "webgpu_bc_timing_raw": timing_info,
        "cold_read_bytes_p50": int(np.median(cold_reads)),
        "cold_read_bytes_max": int(np.max(cold_reads)),
    }


def save_highres_r2_contact_sheet(
    out_path: Path,
    title: str,
    columns: list[tuple[str, dict[str, np.ndarray]]],
) -> None:
    """Render a crisp 4-column x 4-row (1536 x 1624) visual inspection contact sheet:
      Row 1: Directional Oblique Relief Illumination (Unclamped GGX)
      Row 2: 82-deg Extreme Grazing Specular Illumination (Unclamped GGX)
      Row 3: 4x Pixel-Level Micro-Surface Zoom (center 128x128 -> 384x384 nearest-neighbor!)
      Row 4: Decoded Tangent Normal Map (Left half) + Albedo/Roughness Split (Right half)
    """
    tile = 384
    hdr_h = 44
    row_lbl_h = 22
    n_cols = len(columns)
    n_rows = 4
    total_w = n_cols * tile
    total_h = hdr_h + n_rows * (tile + row_lbl_h)

    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, fill=(240, 244, 248))

    probes = build_offaxis_and_grazing_probes()
    row_titles = [
        "Row 1: Oblique 3D Relief Lighting (Unclamped GGX)",
        "Row 2: 82-deg Extreme Grazing Specular Challenge (Unclamped GGX)",
        "Row 3: 4x Pixel-Exact Micro-Detail Zoom (Center 96x96 -> 384x384)",
        "Row 4: Tangent Normal XY (Left) | BaseColor sRGB (Top-Right) | Roughness (Bot-Right)",
    ]

    for col_i, (col_label, maps) in enumerate(columns):
        x0 = col_i * tile
        draw.text((x0 + 8, 26), col_label, fill=(130, 215, 255) if col_i == n_cols - 1 else (200, 205, 212))
        renders = render_unclamped_ggx_probes(maps, [probes[6], probes[5]], denom_eps=1e-12)
        ord_u8 = np.clip(np.rint(renders[0] * 255.0), 0, 255).astype(np.uint8)
        grz_u8 = np.clip(np.rint(renders[1] * 255.0), 0, 255).astype(np.uint8)

        H, W = maps["nx"].shape
        cy, cx = H // 2, W // 2
        z_half = 48  # 96x96 zoomed 4x -> 384x384 exact pixel inspection!
        zoom_crop = ord_u8[cy - z_half : cy + z_half, cx - z_half : cx + z_half]
        zoom_u8 = cv2.resize(zoom_crop, (tile, tile), interpolation=cv2.INTER_NEAREST)

        # Row 4 diagnostic panel: Left = Tangent Normal RGB; Top-Right = Albedo; Bot-Right = Roughness
        nz = np.sqrt(np.maximum(1e-4, 1.0 - maps["nx"] ** 2 - maps["ny"] ** 2))
        nrm_rgb = np.clip(np.rint(np.stack([maps["nx"] * 0.5 + 0.5, maps["ny"] * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1) * 255.0), 0, 255).astype(np.uint8)
        alb_u8 = np.clip(np.rint(maps["albedo"] * 255.0), 0, 255).astype(np.uint8)
        rgh_u8 = np.clip(np.rint(np.repeat(maps["rough"][..., None], 3, axis=-1) * 255.0), 0, 255).astype(np.uint8)

        nrm_r = cv2.resize(nrm_rgb, (tile, tile), interpolation=cv2.INTER_AREA)
        alb_r = cv2.resize(alb_u8, (tile // 2, tile // 2), interpolation=cv2.INTER_AREA)
        rgh_r = cv2.resize(rgh_u8, (tile // 2, tile // 2), interpolation=cv2.INTER_AREA)
        diag_u8 = np.zeros((tile, tile, 3), dtype=np.uint8)
        diag_u8[:, : tile // 2] = nrm_r[:, : tile // 2]
        diag_u8[: tile // 2, tile // 2 :] = alb_r
        diag_u8[tile // 2 :, tile // 2 :] = rgh_r

        panels = [
            cv2.resize(ord_u8, (tile, tile), interpolation=cv2.INTER_AREA),
            cv2.resize(grz_u8, (tile, tile), interpolation=cv2.INTER_AREA),
            zoom_u8,
            diag_u8,
        ]
        for row_i, p_img in enumerate(panels):
            y_top = hdr_h + row_i * (tile + row_lbl_h)
            if col_i == 0:
                draw.text((8, y_top + 4), row_titles[row_i], fill=(180, 190, 200))
            canvas.paste(Image.fromarray(p_img), (x0, y_top + row_lbl_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
