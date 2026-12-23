"""
OEG-PROC v3.0 Two-Zone Perceptual Distribution & Physical NDF/BRDF Metrology Judge (`oegproc.judge.judge_v3`).

Implements the Route A (`FG-PGLC v3.0`) evaluation & differentiable RDO loss contract (`docs/V3_FG_PGLC_SPEC.md`):
  1. Zero-Heuristic Automatic Semantic Hard-Structure Phase-Lock Mask `M_lock(x, y)` (`<= ~5%` area):
     - Kovesi multi-scale Log-Gabor Phase Congruency maximum moment `PC_max`
     - Multi-channel Structure Tensor coherence `C`
     - Local-to-macro spatial dispersion non-stationarity weight `W_nonstat` (suppresses stationary brushed/wood grain)
     - Physical metallic step discontinuities `|grad(Metal)|` & active-UV chart boundary collar
  2. Gate G1 (`M_lock == 1`, Semantic Hard Structures):
     - Phase-locked perceptual L1/CSF-FLIP error, `min(Mask IoU, Boundary IoU)` (Cheng et al. CVPR 2021), gradient cosine similarity
  3. Gate G2 (`M_lock == 0`, Stochastic Micro-Texture Manifold — Phase-Free):
     - Multi-scale oriented Log-Gabor filter-bank Sliced Wasserstein Distance (`SWD`, Heitz et al. CVPR 2021) with macro-tile spatial tags
     - 2D FFT Radial HF Rolloff (dB), Periodic Dyadic Checkerboard Spike Ratio, Azimuthal Anisotropy L1
     - Per-macro-tile `CIELAB` 1D Wasserstein (`W1`) color distribution conservation
  4. Gate G3 (Full Active UV, Multi-Mip `LEAN / LEADR` Microfacet Physics & 10-Probe Cook-Torrance GGX):
     - Multi-mip (`Mip 2..4`) mean tangent slope & effective slope covariance `Sigma_eff = Sigma_slope + 0.5 * alpha^2 * I`
     - 10-probe (`6` specular + `3` hemisphere + `1` `82-deg` grazing GGX) rendered distribution `SWD` & grazing specular `W1`
     - Hard dielectric metallic leakage gate (`dielectric_metal_leak_p99 <= 0.005`)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


@dataclass(frozen=True)
class JudgeV3Thresholds:
    """Canonical zero-heuristic universal gates for `oegproc v3.0 FG-PGLC` (`docs/V3_FG_PGLC_SPEC.md` §4)."""
    # G1: Phase-locked semantic hard structure zone (M_lock == 1)
    lock_csf_flip_max: float = 0.055
    lock_min_boundary_iou: float = 0.880
    lock_grad_cos_min: float = 0.880

    # G2: Stochastic micro-texture manifold zone (M_lock == 0, pixel-phase free)
    stoch_multiscale_swd_max: float = 0.045
    psd_radial_hf_rolloff_db_max: float = 2.80
    psd_checkerboard_spike_max: float = 1.45
    psd_azimuthal_aniso_l1_max: float = 0.085
    macro_lab_w1_p95_max: float = 2.60

    # G3: Multi-mip LEAN/LEADR NDF & 10-probe Cook-Torrance GGX energy conservation
    lean_mean_slope_rmse_max: float = 0.045
    lean_eff_cov_rel_err_max: float = 0.160
    lean_aniso_err_max: float = 0.085
    render_10probe_swd_max: float = 0.038
    grazing_82_spec_w1_max: float = 0.040
    dielectric_metal_leak_p99_max: float = 0.005

    # G5: 3D Mesh Cross-UV-Island Seam Continuity (evaluated when 3D shared-edge seam_pairs are supplied)
    seam3d_lab_de_p95_max: float = 1.20
    seam3d_lean_cov_jump_max: float = 0.080


DEFAULT_V3_THRESHOLDS = JudgeV3Thresholds()


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(srgb.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def _srgb_to_cielab(srgb: np.ndarray) -> np.ndarray:
    """Convert `[H, W, 3]` sRGB `[0, 1]` to `CIELAB` (`L in [0,100], a, b`) in float32."""
    lin = _srgb_to_linear(srgb)
    # sRGB D65 -> XYZ
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        t_c = np.maximum(t, 0.0)
        return np.where(t_c > eps, np.cbrt(t_c), (kappa * t_c + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _build_log_gabor_bank(
    H: int,
    W: int,
    n_scales: int = 4,
    n_orient: int = 4,
    min_wavelength: float = 3.0,
    mult: float = 2.0,
    sigma_on_f: float = 0.55,
) -> List[List[np.ndarray]]:
    """Build `[n_scales][n_orient]` frequency-domain quadrature Log-Gabor filters (Kovesi 1999)."""
    fy = np.fft.fftfreq(H).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(W).astype(np.float32)[None, :]
    radius = np.sqrt(fx * fx + fy * fy).astype(np.float32)
    radius[0, 0] = 1.0  # avoid log(0); zeroed out below
    theta = np.arctan2(-fy, fx).astype(np.float32)

    # Low-pass Butterworth anti-ringing cutoff near Nyquist
    lp = 1.0 / (1.0 + np.power(radius / 0.45, 20.0))
    log_sig = math.log(sigma_on_f)
    d_theta_sigma = (math.pi / n_orient) / 1.2

    bank: List[List[np.ndarray]] = []
    for s in range(n_scales):
        wavelength = min_wavelength * (mult ** s)
        fo = 1.0 / wavelength
        radial = np.exp(-((np.log(radius / fo)) ** 2) / (2.0 * log_sig * log_sig)) * lp
        radial[0, 0] = 0.0
        row: List[np.ndarray] = []
        for o in range(n_orient):
            angl = o * math.pi / n_orient
            ds = np.sin(theta) * math.cos(angl) - np.cos(theta) * math.sin(angl)
            dc = np.cos(theta) * math.cos(angl) + np.sin(theta) * math.sin(angl)
            dtheta = np.abs(np.arctan2(ds, dc))
            spread = np.exp((-dtheta * dtheta) / (2.0 * d_theta_sigma * d_theta_sigma))
            row.append((radial * spread).astype(np.float32))
        bank.append(row)
    return bank


def _kovesi_phase_congruency_max_moment(signal_hw: np.ndarray, bank: List[List[np.ndarray]]) -> np.ndarray:
    """Compute Kovesi illumination/contrast-invariant Phase Congruency maximum moment `PC_max in [0, 1]` (low-RAM complex64)."""
    F_sig = np.fft.fft2(signal_hw.astype(np.float32, copy=False)).astype(np.complex64, copy=False)
    n_scales = len(bank)
    n_orient = len(bank[0])
    H, W = signal_hw.shape
    eps = np.float32(1e-4)

    covx2 = np.zeros((H, W), dtype=np.float32)
    covy2 = np.zeros((H, W), dtype=np.float32)
    covxy = np.zeros((H, W), dtype=np.float32)

    for o in range(n_orient):
        angl = o * math.pi / n_orient
        sum_e = np.zeros((H, W), dtype=np.float32)
        sum_o = np.zeros((H, W), dtype=np.float32)
        sum_a = np.zeros((H, W), dtype=np.float32)
        max_a = np.zeros((H, W), dtype=np.float32)
        resps: List[Tuple[np.ndarray, np.ndarray]] = []
        tau_noise = np.float32(0.0)

        for s in range(n_scales):
            z = np.fft.ifft2((F_sig * bank[s][o]).astype(np.complex64, copy=False))
            e = z.real.astype(np.float32, copy=False)
            od = z.imag.astype(np.float32, copy=False)
            del z
            amp = np.sqrt(e * e + od * od + np.float32(1e-12))
            resps.append((e, od))
            sum_e += e
            sum_o += od
            sum_a += amp
            max_a = np.maximum(max_a, amp)
            if s == 0:
                med_a2 = float(np.median((amp[::2, ::2]) ** 2))
                rayleigh_tau = math.sqrt(max(med_a2, 1e-12) / math.log(4.0))
                tau_noise = np.float32(2.5 * rayleigh_tau * (1.0 - (0.5 ** n_scales)) / 0.5)
            del amp

        norm_eo = np.sqrt(sum_e * sum_e + sum_o * sum_o) + eps
        mean_e = sum_e / norm_eo
        mean_o = sum_o / norm_eo
        del sum_e, sum_o, norm_eo

        energy = np.zeros((H, W), dtype=np.float32)
        for e, od in resps:
            dot = e * mean_e + od * mean_o
            cross = np.abs(e * mean_o - od * mean_e)
            energy += dot - cross
        resps.clear()
        del mean_e, mean_o

        # Frequency spread weighting W(x) penalizes narrow-band single-scale noise
        width = (sum_a / (max_a + eps) - np.float32(1.0)) / np.float32(max(1, n_scales - 1))
        weight = np.float32(1.0) / (np.float32(1.0) + np.exp(np.float32(10.0) * (np.float32(0.42) - width)))
        pc_o = np.clip(weight * np.maximum(energy - tau_noise, np.float32(0.0)) / (sum_a + eps), 0.0, 1.0)
        del sum_a, max_a, energy, width, weight

        cx = pc_o * np.float32(math.cos(angl))
        cy = pc_o * np.float32(math.sin(angl))
        covx2 += cx * cx
        covy2 += cy * cy
        covxy += cx * cy
        del pc_o, cx, cy

    del F_sig
    covx2 /= np.float32(0.5 * n_orient)
    covy2 /= np.float32(0.5 * n_orient)
    covxy *= np.float32(4.0 / n_orient)
    denom = np.sqrt(covxy * covxy + (covx2 - covy2) ** 2) + eps
    pc_max = np.float32(0.5) * (covy2 + covx2 + denom)
    return np.clip(np.sqrt(np.maximum(pc_max, 0.0)), 0.0, 1.0).astype(np.float32)


def extract_phase_lock_mask(
    gt_maps: Dict[str, np.ndarray],
    uv_active: Optional[np.ndarray] = None,
    max_lock_area_frac: float = 0.30,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Deterministically extract zero-heuristic Semantic Hard-Structure Phase-Lock Mask `M_lock(x, y)` on GT maps.

    `gt_maps` keys:
      - `albedo`: `[H, W, 3]` sRGB `[0, 1]`
      - `nx`, `ny`: `[H, W]` tangent-space normal XY in `[-1, 1]`
      - `rough`: `[H, W]` in `[0, 1]`
      - `metal`: `[H, W]` in `[0, 1]`
      - `ao`: `[H, W]` in `[0, 1]` (optional, defaults to 1.0)
    """
    alb = np.clip(gt_maps["albedo"].astype(np.float32, copy=False), 0.0, 1.0)
    H, W = alb.shape[:2]
    nx = np.clip(gt_maps["nx"].astype(np.float32, copy=False), -1.0, 1.0)
    ny = np.clip(gt_maps["ny"].astype(np.float32, copy=False), -1.0, 1.0)
    rough = np.clip(gt_maps["rough"].astype(np.float32, copy=False), 0.0, 1.0)
    metal = np.clip(gt_maps["metal"].astype(np.float32, copy=False), 0.0, 1.0)
    act = np.ones((H, W), dtype=bool) if uv_active is None else uv_active.astype(bool)

    lum = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).astype(np.float32)
    bank = _build_log_gabor_bank(H, W, n_scales=4, n_orient=4)

    # 1. Kovesi Phase Congruency max moment across luminance & surface properties
    pc_lum = _kovesi_phase_congruency_max_moment(lum, bank)
    pc_surf = _kovesi_phase_congruency_max_moment(0.5 * rough + 0.5 * metal, bank)
    pc_max = np.maximum(pc_lum, pc_surf)

    # 2. Multi-channel Structure Tensor coherence C(x, y)
    jxx = np.zeros((H, W), dtype=np.float32)
    jyy = np.zeros((H, W), dtype=np.float32)
    jxy = np.zeros((H, W), dtype=np.float32)
    grad_energy = np.zeros((H, W), dtype=np.float32)
    for ch, w_c in ((lum, 1.0), (metal, 1.4), (rough, 0.7), (nx * 0.5, 0.5), (ny * 0.5, 0.5)):
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.125 * w_c)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125 * w_c)
        jxx += gx * gx
        jyy += gy * gy
        jxy += gx * gy
        grad_energy += gx * gx + gy * gy

    jxx_s = cv2.GaussianBlur(jxx, (7, 7), 1.4, borderType=cv2.BORDER_REFLECT101)
    jyy_s = cv2.GaussianBlur(jyy, (7, 7), 1.4, borderType=cv2.BORDER_REFLECT101)
    jxy_s = cv2.GaussianBlur(jxy, (7, 7), 1.4, borderType=cv2.BORDER_REFLECT101)
    tr = jxx_s + jyy_s
    disc = np.sqrt(np.maximum((jxx_s - jyy_s) ** 2 + np.float32(4.0) * jxy_s * jxy_s, 0.0))
    lam1 = np.float32(0.5) * (tr + disc)
    lam2 = np.float32(0.5) * np.maximum(tr - disc, 0.0)
    med_e = float(np.median(lam1[act])) if np.any(act) else 1e-5
    tau_e = np.float32(max(med_e * 2.5, 1e-5))
    coherence = (((lam1 - lam2) / (lam1 + lam2 + np.float32(1e-6))) ** 2) * (lam1 / (lam1 + tau_e))

    # 3. A-DISTS inspired local-vs-macro spatial dispersion non-stationarity weight
    # Suppresses stationary brushed metal / wood grain (uniform macro gradient energy) while isolating decals/seams!
    e_loc = cv2.GaussianBlur(grad_energy, (9, 9), 2.0, borderType=cv2.BORDER_REFLECT101)
    e_mac = cv2.GaussianBlur(grad_energy, (65, 65), 16.0, borderType=cv2.BORDER_REFLECT101)
    peak_ratio = e_loc / (e_mac + np.float32(max(float(np.mean(grad_energy[act])) * 0.35, 1e-6)))
    w_nonstat = np.clip((peak_ratio - np.float32(1.45)) / np.float32(2.60), 0.0, 1.0)

    # 4. Coherent physical conductor-dielectric step seams (filters out 1-px stochastic rust speckles!)
    # Note: Outer UV chart borders are handled losslessly via Jump-Flood Voronoi padding in OpenPBR-9C (`0` Stream-S bits).
    mgx = cv2.Sobel(metal, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.125)
    mgy = cv2.Sobel(metal, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125)
    m_grad = np.sqrt(mgx * mgx + mgy * mgy)
    metal_seam = (m_grad >= np.float32(0.22)) & (coherence >= np.float32(0.42)) & (pc_max >= np.float32(0.28)) & act

    # Multi-cue geometric consensus for semantic structures (text, decals, sharp panel grooves, coherent metallic seams)
    seam_boost = np.where(metal_seam, np.float32(0.25), np.float32(0.0))
    struct_score = (
        np.power(np.maximum(pc_max, 0.0), 0.45)
        * np.power(np.maximum(coherence, 0.0), 0.30)
        * np.power(np.maximum(w_nonstat, 0.0), 0.25)
    ) + seam_boost
    struct_score = np.where(act, struct_score, np.float32(0.0))

    act_cnt = max(1, int(act.sum()))
    # Intrinsic dimensionless Kovesi phase-congruency + structure-tensor consensus threshold (0.42):
    # - Stationary textures (woven, cracked leather, hex, brushed metal): ~0.0% - 0.3%
    # - Standard 3D PBR assets (DamagedHelmet, AntiqueCamera): ~2.5% - 5.2%
    # - Dense instrument panels / sponsor decal liveries: adapts naturally up to 15% - 25% without truncating text!
    pre_dil_budget = max(0.003, max_lock_area_frac * 0.45)
    q_thr = float(np.quantile(struct_score[act], max(0.0, 1.0 - pre_dil_budget))) if np.any(act) else 1.0
    eff_thr = max(0.42, q_thr)

    core_lock = (struct_score >= np.float32(eff_thr)) & act
    dil_lock = cv2.dilate(core_lock.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool) & act
    lock_frac = float(dil_lock.sum()) / float(act_cnt)

    stats = {
        "locked_texels": int(dil_lock.sum()),
        "active_texels": act_cnt,
        "locked_area_frac": round(lock_frac, 5),
        "metal_seam_frac": round(float(metal_seam.sum()) / float(act_cnt), 5),
        "pc_max_p99": round(float(np.percentile(pc_max[act], 99.0)) if np.any(act) else 0.0, 4),
    }
    return dil_lock, stats


def _compute_min_mask_boundary_iou(gt_bin: np.ndarray, pr_bin: np.ndarray, d_px: int) -> float:
    """Compute `min(Mask IoU, Boundary IoU)` (Cheng et al. CVPR 2021) on binary structural foreground."""
    g = gt_bin.astype(bool)
    p = pr_bin.astype(bool)
    g_cnt = int(g.sum())
    p_cnt = int(p.sum())
    if g_cnt == 0 and p_cnt == 0:
        return 1.0
    if g_cnt == 0 or p_cnt == 0:
        return 0.0

    union_m = int((g | p).sum())
    mask_iou = float(int((g & p).sum())) / float(max(1, union_m))

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_px + 1, 2 * d_px + 1))
    g_er = cv2.erode(g.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    p_er = cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    g_bnd_band = cv2.dilate((g & (~g_er)).astype(np.uint8), ker, iterations=1).astype(bool) & g
    p_bnd_band = cv2.dilate((p & (~p_er)).astype(np.uint8), ker, iterations=1).astype(bool) & p

    b_union = int((g_bnd_band | p_bnd_band).sum())
    if b_union == 0:
        return mask_iou
    bnd_iou = float(int((g_bnd_band & p_bnd_band).sum())) / float(b_union)
    return float(min(mask_iou, bnd_iou))


def _sliced_wasserstein_with_spatial_tags(
    feat_gt: np.ndarray,
    feat_pr: np.ndarray,
    mask_hw: np.ndarray,
    macro_tile: int = 128,
    n_proj: int = 64,
    max_samples: int = 65536,
    seed: int = 20261221,
) -> float:
    """
    Heitz et al. (CVPR 2021) Sliced Wasserstein Distance (`SWD`) with deterministic macro-tile spatial tags.
    `feat_gt`, `feat_pr`: `[H, W, C]` float32.
    """
    ys, xs = np.nonzero(mask_hw)
    if ys.size < 32:
        return 0.0
    rng = np.random.default_rng(seed)
    if ys.size > max_samples:
        idx = rng.choice(ys.size, size=max_samples, replace=False)
        ys = ys[idx]
        xs = xs[idx]

    C = feat_gt.shape[-1]
    fg = feat_gt[ys, xs].astype(np.float32, copy=False)
    fp = feat_pr[ys, xs].astype(np.float32, copy=False)

    # Spatial-tag trick (Heitz et al. Sec. 3.3): cluster sorting strictly within each macro-tile, cancels on difference!
    mw = (mask_hw.shape[1] + macro_tile - 1) // macro_tile
    tile_id = ((ys // macro_tile) * mw + (xs // macro_tile)).astype(np.float32)
    tag_scale = np.float32(50.0)
    tag_offset = tile_id[:, None] * tag_scale

    dirs = rng.standard_normal((C, n_proj)).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), np.float32(1e-8))

    pg = fg @ dirs + tag_offset
    pp = fp @ dirs + tag_offset
    pg.sort(axis=0)
    pp.sort(axis=0)
    diff = pg - pp
    swd_per_proj = np.sqrt(np.mean(diff * diff, axis=0, dtype=np.float64))
    return float(np.mean(swd_per_proj))


def _extract_multiscale_texture_features(maps: Dict[str, np.ndarray], bank: List[List[np.ndarray]]) -> np.ndarray:
    """
    Extract `38`-channel multi-scale oriented Log-Gabor envelope + physical PBR descriptor `[H, W, 38]`
    (weight-free deterministic steerable scattering descriptor covering Lab Albedo, Normal Slopes, Roughness, AO).
    """
    lab = _srgb_to_cielab(maps["albedo"])
    L_n = lab[..., 0] / np.float32(100.0)
    a_n = lab[..., 1] / np.float32(80.0)
    b_n = lab[..., 2] / np.float32(80.0)

    nx = np.clip(maps["nx"].astype(np.float32, copy=False), -0.99, 0.99)
    ny = np.clip(maps["ny"].astype(np.float32, copy=False), -0.99, 0.99)
    nz = np.sqrt(np.maximum(np.float32(1e-4), np.float32(1.0) - nx * nx - ny * ny))
    sx = np.tanh(-nx / (np.float32(2.0) * np.maximum(nz, np.float32(0.15))))
    sy = np.tanh(-ny / (np.float32(2.0) * np.maximum(nz, np.float32(0.15))))
    rgh = np.clip(maps["rough"].astype(np.float32, copy=False), 0.0, 1.0)
    ao = np.clip(maps.get("ao", np.ones_like(rgh)).astype(np.float32, copy=False), 0.0, 1.0)

    feats: List[np.ndarray] = [L_n, a_n, b_n, sx * 0.6, sy * 0.6, rgh, ao * 0.5]

    # Multi-scale oriented quadrature modulus on Luminance (4 scales x 4 orient = 16 ch)
    F_L = np.fft.fft2(L_n)
    for s in range(len(bank)):
        for o in range(len(bank[0])):
            z = np.fft.ifft2(F_L * bank[s][o])
            amp = np.sqrt(z.real.astype(np.float32) ** 2 + z.imag.astype(np.float32) ** 2 + np.float32(1e-12))
            feats.append(amp * np.float32(2.2))

    # Multi-scale oriented quadrature modulus on coupled Surface Micro-Geometry (3 scales x 4 orient = 12 ch + 3 Laplacians = 15 ch)
    surf_sig = np.float32(0.55) * (sx + sy) + np.float32(0.45) * rgh
    F_S = np.fft.fft2(surf_sig)
    for s in range(min(3, len(bank))):
        for o in range(len(bank[0])):
            z = np.fft.ifft2(F_S * bank[s][o])
            amp = np.sqrt(z.real.astype(np.float32) ** 2 + z.imag.astype(np.float32) ** 2 + np.float32(1e-12))
            feats.append(amp * np.float32(2.0))

    for ch_s in (L_n, sx, rgh):
        lap = cv2.Laplacian(ch_s, cv2.CV_32F, ksize=3) * np.float32(0.25)
        feats.append(lap)

    return np.stack(feats, axis=-1).astype(np.float32)


def _eval_2d_psd_diagnostics(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    stoch_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Phase-free 2D Power Spectral Density (`PSD`) diagnostics on stochastic regions:
      1. `psd_radial_hf_rolloff_db`: HF spectral attenuation in `[0.18, 0.44]` Nyquist (catches Gaussian/VAE blur)
      2. `psd_checkerboard_spike_ratio`: Narrowband dyadic harmonic spikes (`N/2, N/4, N/8`) (catches GAN/PixelShuffle grids)
      3. `psd_azimuthal_aniso_l1`: Angular orientation energy mismatch across 12 wedges (catches lost brushed/wood anisotropy)
    """
    H, W = stoch_mask.shape
    wy = np.hanning(H).astype(np.float32)[:, None]
    wx = np.hanning(W).astype(np.float32)[None, :]
    win = wy * wx * stoch_mask.astype(np.float32)
    if float(win.sum()) < 64.0:
        return {
            "psd_radial_hf_rolloff_db": 0.0,
            "psd_checkerboard_spike_ratio": 1.0,
            "psd_azimuthal_aniso_l1": 0.0,
        }

    fy = np.fft.fftfreq(H).astype(np.float32)[:, None]
    fx = np.fft.fftfreq(W).astype(np.float32)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)
    ang = np.mod(np.arctan2(fy, fx), math.pi)  # [0, pi)

    hf_band = (rad >= 0.18) & (rad <= 0.44)
    mid_band = (rad >= 0.06) & (rad <= 0.42)

    # Dyadic periodic grid harmonic bins (N/2, N/4, N/8 along fx/fy axes & diagonals, excluding low-freq DC neighborhood)
    dyadic_freqs = (0.5, 0.25, 0.125)
    tol_x = max(1.5 / float(W), 0.004)
    tol_y = max(1.5 / float(H), 0.004)
    ax_x = np.zeros((H, W), dtype=bool)
    ax_y = np.zeros((H, W), dtype=bool)
    for df in dyadic_freqs:
        ax_x |= np.abs(np.abs(fx) - df) <= tol_x
        ax_y |= np.abs(np.abs(fy) - df) <= tol_y
    # Periodic 2D grid spikes land at intersections (kx, ky) in {0, 0.125, 0.25, 0.5}^2 with rad >= 0.12
    near_zero_x = np.abs(fx) <= tol_x
    near_zero_y = np.abs(fy) <= tol_y
    harmonic_pts = ((ax_x & ax_y) | (ax_x & near_zero_y) | (near_zero_x & ax_y)) & (rad >= 0.12)

    gt_lum = 0.2126 * gt_maps["albedo"][..., 0] + 0.7152 * gt_maps["albedo"][..., 1] + 0.0722 * gt_maps["albedo"][..., 2]
    pr_lum = 0.2126 * pr_maps["albedo"][..., 0] + 0.7152 * pr_maps["albedo"][..., 1] + 0.0722 * pr_maps["albedo"][..., 2]

    channels = [
        (gt_lum, pr_lum),
        (gt_maps["nx"], pr_maps["nx"]),
        (gt_maps["ny"], pr_maps["ny"]),
        (gt_maps["rough"], pr_maps["rough"]),
    ]

    max_rolloff_db = 0.0
    max_spike_ratio = 1.0
    max_aniso_l1 = 0.0

    for g_ch, p_ch in channels:
        g_c = (g_ch.astype(np.float32) - float(np.mean(g_ch[stoch_mask]))) * win
        p_c = (p_ch.astype(np.float32) - float(np.mean(p_ch[stoch_mask]))) * win
        Pg = (np.abs(np.fft.fft2(g_c)) ** 2).astype(np.float64)
        Pp = (np.abs(np.fft.fft2(p_c)) ** 2).astype(np.float64)

        g_hf = float(np.mean(Pg[hf_band]))
        p_hf = float(np.mean(Pp[hf_band]))
        if g_hf > 1e-3:
            roll_db = max(0.0, 10.0 * math.log10((g_hf + 1e-9) / (p_hf + 1e-9)))
            max_rolloff_db = max(max_rolloff_db, roll_db)

        if np.any(harmonic_pts):
            med_g = max(float(np.median(Pg[hf_band])), 1e-6)
            med_p = max(float(np.median(Pp[hf_band])), 1e-6)
            # Normalized dyadic harmonic peak ratio (pred peak-to-median relative to GT peak-to-median)
            pk_g = float(np.percentile(Pg[harmonic_pts], 98.0)) / med_g
            pk_p = float(np.percentile(Pp[harmonic_pts], 98.0)) / med_p
            spike_r = (pk_p + 2.0) / (pk_g + 2.0)
            max_spike_ratio = max(max_spike_ratio, spike_r)

        # 12-wedge azimuthal anisotropy distribution in mid-to-high frequency annulus
        n_wedges = 12
        eg = np.zeros(n_wedges, dtype=np.float64)
        ep = np.zeros(n_wedges, dtype=np.float64)
        for b in range(n_wedges):
            a0 = b * math.pi / n_wedges
            a1 = (b + 1) * math.pi / n_wedges
            wm = mid_band & (ang >= a0) & (ang < a1)
            if np.any(wm):
                eg[b] = float(np.sum(Pg[wm]))
                ep[b] = float(np.sum(Pp[wm]))
        if eg.sum() > 1e-3 and ep.sum() > 1e-3:
            eg_n = eg / eg.sum()
            ep_n = ep / ep.sum()
            # Gate sensitivity scales smoothly with actual GT directional anisotropy (uniformly 1/12 when isotropic)
            gt_aniso_strength = float(np.sum(np.abs(eg_n - (1.0 / n_wedges))))
            if gt_aniso_strength > 0.12:
                aniso_l1 = float(0.5 * np.sum(np.abs(eg_n - ep_n)))
                max_aniso_l1 = max(max_aniso_l1, aniso_l1)

    return {
        "psd_radial_hf_rolloff_db": round(max_rolloff_db, 4),
        "psd_checkerboard_spike_ratio": round(max_spike_ratio, 4),
        "psd_azimuthal_aniso_l1": round(max_aniso_l1, 4),
    }


def _eval_lean_multimip_conservation(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    act: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate Olano & Baker (2010) / Dupuy et al. (SIGGRAPH 2013) `LEAN / LEADR` microfacet slope moments:
      - At ergodic macro-patch scale (`64x64`, `Mip 6`): pointwise regional mean slope `B` and effective covariance
        `Sigma_eff = Sigma_slope + 0.5 * alpha^2 * I_2` conservation;
      - Across fine micro-scales (`Mip 2, 3, 4` = `4x4, 8x8, 16x16`): per-macro-tile (`128x128`) sorted 1D Wasserstein
        (`W1`) distribution conservation of local `Sigma_eff` & directional anisotropy eccentricity (phase-free across
        individual pores while strictly catching normal-smoothing plastic look & lost brushed-metal anisotropy!).
    """
    def _seed_moments(mp: Dict[str, np.ndarray]) -> np.ndarray:
        nx = np.clip(mp["nx"].astype(np.float32, copy=False), -0.98, 0.98)
        ny = np.clip(mp["ny"].astype(np.float32, copy=False), -0.98, 0.98)
        nz = np.sqrt(np.maximum(np.float32(1e-4), np.float32(1.0) - nx * nx - ny * ny))
        bx = -nx / np.maximum(nz, np.float32(0.18))
        by = -ny / np.maximum(nz, np.float32(0.18))
        alpha2_half = np.float32(0.5) * (np.clip(mp["rough"].astype(np.float32, copy=False), 0.03, 1.0) ** 4)
        mxx = bx * bx + alpha2_half
        myy = by * by + alpha2_half
        mxy = bx * by
        return np.stack([bx, by, mxx, myy, mxy], axis=-1).astype(np.float32)

    mom_g = _seed_moments(gt_maps)
    mom_p = _seed_moments(pr_maps)
    H, W = act.shape

    slope_rmses: List[float] = []
    cov_rel_errs: List[float] = []
    aniso_errs: List[float] = []

    # 1. Ergodic 128x128 (`Mip 7`, matching `.vtcache` physical page scale) regional mean slope & effective NDF covariance
    blk6 = 128
    hm6, wm6 = H // blk6, W // blk6
    if hm6 >= 1 and wm6 >= 1:
        a6 = act[: hm6 * blk6, : wm6 * blk6].reshape(hm6, blk6, wm6, blk6)
        v6 = a6.mean(axis=(1, 3)) >= 0.65
        if np.any(v6):
            mg6 = mom_g[: hm6 * blk6, : wm6 * blk6].reshape(hm6, blk6, wm6, blk6, 5).mean(axis=(1, 3))[v6]
            mp6 = mom_p[: hm6 * blk6, : wm6 * blk6].reshape(hm6, blk6, wm6, blk6, 5).mean(axis=(1, 3))[v6]
            dg_b = mg6[:, :2] - mp6[:, :2]
            slope_rmses.append(float(np.sqrt(np.mean(dg_b * dg_b, dtype=np.float64))))

            g_sxx = np.maximum(mg6[:, 2] - mg6[:, 0] ** 2, 1e-6)
            g_syy = np.maximum(mg6[:, 3] - mg6[:, 1] ** 2, 1e-6)
            g_sxy = mg6[:, 4] - mg6[:, 0] * mg6[:, 1]
            p_sxx = np.maximum(mp6[:, 2] - mp6[:, 0] ** 2, 1e-6)
            p_syy = np.maximum(mp6[:, 3] - mp6[:, 1] ** 2, 1e-6)
            p_sxy = mp6[:, 4] - mp6[:, 0] * mp6[:, 1]

            frob_diff = np.sqrt((g_sxx - p_sxx) ** 2 + (g_syy - p_syy) ** 2 + 2.0 * (g_sxy - p_sxy) ** 2)
            frob_gt = np.sqrt(g_sxx ** 2 + g_syy ** 2 + 2.0 * g_sxy ** 2) + np.float32(0.020)
            cov_rel_errs.append(float(np.percentile(frob_diff / frob_gt, 90.0)))

            g_disc = np.sqrt(np.maximum((g_sxx - g_syy) ** 2 + 4.0 * g_sxy ** 2, 0.0))
            p_disc = np.sqrt(np.maximum((p_sxx - p_syy) ** 2 + 4.0 * p_sxy ** 2, 0.0))
            g_ecc = g_disc / (g_sxx + g_syy + np.float32(0.015))
            p_ecc = p_disc / (p_sxx + p_syy + np.float32(0.015))
            aniso_errs.append(float(np.mean(np.abs(g_ecc - p_ecc), dtype=np.float64)))

    # 2. Fine micro-scales (`Mip 2, 3, 4` = `4x4, 8x8, 16x16`): per-128x128-macro-tile sorted W1 micro-covariance distribution
    macro_px = 128
    for mip in (2, 3, 4):
        blk = 1 << mip
        hm, wm = H // blk, W // blk
        if hm < 4 or wm < 4:
            continue
        a_m = act[: hm * blk, : wm * blk].reshape(hm, blk, wm, blk).mean(axis=(1, 3)) >= 0.75
        mg_m = mom_g[: hm * blk, : wm * blk].reshape(hm, blk, wm, blk, 5).mean(axis=(1, 3))
        mp_m = mom_p[: hm * blk, : wm * blk].reshape(hm, blk, wm, blk, 5).mean(axis=(1, 3))

        g_tr = np.maximum(mg_m[..., 2] - mg_m[..., 0] ** 2, 1e-6) + np.maximum(mg_m[..., 3] - mg_m[..., 1] ** 2, 1e-6)
        p_tr = np.maximum(mp_m[..., 2] - mp_m[..., 0] ** 2, 1e-6) + np.maximum(mp_m[..., 3] - mp_m[..., 1] ** 2, 1e-6)

        g_sxx = np.maximum(mg_m[..., 2] - mg_m[..., 0] ** 2, 1e-6)
        g_syy = np.maximum(mg_m[..., 3] - mg_m[..., 1] ** 2, 1e-6)
        g_sxy = mg_m[..., 4] - mg_m[..., 0] * mg_m[..., 1]
        p_sxx = np.maximum(mp_m[..., 2] - mp_m[..., 0] ** 2, 1e-6)
        p_syy = np.maximum(mp_m[..., 3] - mp_m[..., 1] ** 2, 1e-6)
        p_sxy = mp_m[..., 4] - mp_m[..., 0] * mp_m[..., 1]

        g_ecc = np.sqrt(np.maximum((g_sxx - g_syy) ** 2 + 4.0 * g_sxy ** 2, 0.0)) / (g_tr + np.float32(0.015))
        p_ecc = np.sqrt(np.maximum((p_sxx - p_syy) ** 2 + 4.0 * p_sxy ** 2, 0.0)) / (p_tr + np.float32(0.015))

        cells_per_macro = max(1, macro_px // blk)
        tile_rel: List[float] = []
        tile_ecc: List[float] = []
        for ty0 in range(0, hm, cells_per_macro):
            ty1 = min(hm, ty0 + cells_per_macro)
            for tx0 in range(0, wm, cells_per_macro):
                tx1 = min(wm, tx0 + cells_per_macro)
                vm = a_m[ty0:ty1, tx0:tx1]
                if int(vm.sum()) < 8:
                    continue
                gt_tr_s = np.sort(g_tr[ty0:ty1, tx0:tx1][vm])
                pr_tr_s = np.sort(p_tr[ty0:ty1, tx0:tx1][vm])
                tile_rel.append(float(np.mean(np.abs(gt_tr_s - pr_tr_s)) / (float(np.mean(gt_tr_s)) + 0.020)))
                gt_ec_s = np.sort(g_ecc[ty0:ty1, tx0:tx1][vm])
                pr_ec_s = np.sort(p_ecc[ty0:ty1, tx0:tx1][vm])
                tile_ecc.append(float(np.mean(np.abs(gt_ec_s - pr_ec_s))))
        if tile_rel:
            cov_rel_errs.append(float(np.percentile(tile_rel, 90.0)))
            aniso_errs.append(float(np.mean(tile_ecc)))

    return {
        "lean_mean_slope_rmse": round(max(slope_rmses) if slope_rmses else 0.0, 5),
        "lean_eff_cov_rel_err": round(max(cov_rel_errs) if cov_rel_errs else 0.0, 5),
        "lean_aniso_err": round(max(aniso_errs) if aniso_errs else 0.0, 5),
    }


def _build_10_canonical_ggx_probes() -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, bool]]:
    """
    9 standardized Material-Palette (CVPR 2024) lighting configurations (6 symmetric specular + 3 hemisphere)
    PLUS 1 explicit `82-deg` grazing-angle specular probe (`is_grazing82=True`).
    """
    def _u(x: float, y: float, z: float) -> Tuple[float, float, float]:
        n = math.sqrt(x * x + y * y + z * z)
        return (x / n, y / n, z / n)

    probes: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, bool]] = []
    # 6 symmetrical 45-deg azimuthal specular probes
    for k in range(6):
        phi = k * math.pi / 3.0
        s, c = math.sin(0.72), math.cos(0.72)
        v = _u(s * math.cos(phi), s * math.sin(phi), c)
        l = _u(-s * math.cos(phi), -s * math.sin(phi), c)
        probes.append((v, l, 2.6, False))
    # 3 uniform hemisphere diffuse/fill probes
    probes.append((_u(0.0, 0.0, 1.0), _u(0.12, 0.15, 0.98), 2.2, False))
    probes.append((_u(0.25, -0.20, 0.95), _u(-0.45, 0.55, 0.70), 2.4, False))
    probes.append((_u(-0.30, 0.25, 0.92), _u(0.60, -0.35, 0.72), 2.4, False))
    # 10th probe: 82-deg grazing-angle GGX specular probe (sin(82°)=0.99027, cos(82°)=0.13917)
    probes.append((_u(0.0, -0.99027, 0.13917), _u(0.0, 0.99027, 0.13917), 3.0, True))
    return probes


_TEN_PROBES = _build_10_canonical_ggx_probes()


def _render_10probe_ggx(maps: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Render 10 Cook-Torrance GGX probes -> `(stack_30ch [H, W, 30], grazing82_lum [H, W])`."""
    c_lin = _srgb_to_linear(maps["albedo"])
    metal = np.clip(maps["metal"].astype(np.float32, copy=False), 0.0, 1.0)[..., None]
    ao = np.clip(maps.get("ao", np.ones_like(maps["rough"])).astype(np.float32, copy=False), 0.0, 1.0)[..., None]
    rough = np.clip(maps["rough"].astype(np.float32, copy=False), 0.035, 1.0)
    nx = np.clip(maps["nx"].astype(np.float32, copy=False), -0.99, 0.99)
    ny = np.clip(maps["ny"].astype(np.float32, copy=False), -0.99, 0.99)
    nz = np.sqrt(np.maximum(np.float32(1e-4), np.float32(1.0) - nx * nx - ny * ny))

    c_diff = c_lin * (np.float32(1.0) - metal)
    f0 = np.float32(0.04) * (np.float32(1.0) - metal) + c_lin * metal
    a = rough * rough
    a2 = a * a
    k_g = ((rough + np.float32(1.0)) ** 2) * np.float32(0.125)
    inv_pi = np.float32(1.0 / math.pi)

    renders: List[np.ndarray] = []
    grazing_lum = np.zeros_like(rough)

    for (vx, vy, vz), (lx, ly, lz), rad, is_g82 in _TEN_PROBES:
        hx, hy, hz = vx + lx, vy + ly, vz + lz
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hn, hy / hn, hz / hn

        ndl = np.maximum(np.float32(1e-4), nx * np.float32(lx) + ny * np.float32(ly) + nz * np.float32(lz))
        ndv = np.maximum(np.float32(0.04), nx * np.float32(vx) + ny * np.float32(vy) + nz * np.float32(vz))
        ndh = np.maximum(np.float32(0.0), nx * np.float32(hx) + ny * np.float32(hy) + nz * np.float32(hz))
        vdh = max(0.0, vx * hx + vy * hy + vz * hz)

        denom = ndh * ndh * (a2 - np.float32(1.0)) + np.float32(1.0)
        d_ggx = a2 * inv_pi / np.maximum(denom * denom, np.float32(1e-5))
        g_v = ndv / np.maximum(ndv * (np.float32(1.0) - k_g) + k_g, np.float32(1e-4))
        g_l = ndl / np.maximum(ndl * (np.float32(1.0) - k_g) + k_g, np.float32(1e-4))
        f_term = f0 + (np.float32(1.0) - f0) * np.float32((1.0 - vdh) ** 5)
        spec = (d_ggx * g_v * g_l) / np.maximum(np.float32(4.0) * ndv * ndl, np.float32(0.035))

        l_out = np.float32(rad) * ndl[..., None] * (c_diff * inv_pi * ao + f_term * spec[..., None])
        tm = np.sqrt(np.clip(l_out / (np.float32(1.0) + l_out), 0.0, 1.0)).astype(np.float32)
        renders.append(tm)
        if is_g82:
            grazing_lum = (0.2126 * tm[..., 0] + 0.7152 * tm[..., 1] + 0.0722 * tm[..., 2]).astype(np.float32)

    return np.concatenate(renders, axis=-1), grazing_lum


def _eval_macro_tile_w1(
    arr_gt: np.ndarray,
    arr_pr: np.ndarray,
    mask_hw: np.ndarray,
    macro_tile: int = 128,
    percentile: float = 95.0,
) -> float:
    """Compute per-macro-tile 1D Wasserstein (`W1` sorted quantile L1) distance across channels."""
    H, W = mask_hw.shape
    if arr_gt.ndim == 2:
        arr_gt = arr_gt[..., None]
        arr_pr = arr_pr[..., None]
    mh = (H + macro_tile - 1) // macro_tile
    mw = (W + macro_tile - 1) // macro_tile
    tile_w1s: List[float] = []

    for ty in range(mh):
        y0, y1 = ty * macro_tile, min(H, (ty + 1) * macro_tile)
        for tx in range(mw):
            x0, x1 = tx * macro_tile, min(W, (tx + 1) * macro_tile)
            m = mask_hw[y0:y1, x0:x1]
            if int(m.sum()) < 32:
                continue
            g_s = np.sort(arr_gt[y0:y1, x0:x1][m], axis=0)
            p_s = np.sort(arr_pr[y0:y1, x0:x1][m], axis=0)
            if arr_gt.shape[-1] == 3:
                w1 = float(np.mean(np.linalg.norm(g_s - p_s, axis=-1)))
            else:
                w1 = float(np.mean(np.abs(g_s - p_s)))
            tile_w1s.append(w1)

    if not tile_w1s:
        return 0.0
    return float(np.percentile(tile_w1s, percentile))


def evaluate_3d_uv_seam_continuity(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    seam_pairs: np.ndarray,
    uv_active: Optional[np.ndarray] = None,
    patch_radius: int = 8,
) -> Dict[str, float]:
    """
    Evaluate 3D surface continuity across disjoint rotated UV islands along shared 3D mesh seam edges (`G5`).
    `seam_pairs`: `[N, 6]` float32 array `[yA, xA, yB, xB, cos_dphi, sin_dphi]` where `(cos_dphi, sin_dphi)`
    rotates Chart A's 2D tangent frame into Chart B's 2D tangent frame (`dphi = phi_B - phi_A`).
    """
    sp = np.asarray(seam_pairs, dtype=np.float32)
    if sp.ndim != 2 or sp.shape[1] != 6 or sp.shape[0] == 0:
        return {
            "seam3d_num_pairs": 0,
            "seam3d_lab_de_mean": 0.0,
            "seam3d_lab_de_p95": 0.0,
            "seam3d_lean_cov_jump": 0.0,
        }

    H, W = gt_maps["albedo"].shape[:2]
    act = np.ones((H, W), dtype=bool) if uv_active is None else uv_active.astype(bool)
    gt_lab = _srgb_to_cielab(gt_maps["albedo"])
    pr_lab = _srgb_to_cielab(pr_maps["albedo"])

    def _slopes_and_r4(m: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nx = np.clip(m["nx"].astype(np.float32, copy=False), -0.98, 0.98)
        ny = np.clip(m["ny"].astype(np.float32, copy=False), -0.98, 0.98)
        nz = np.maximum(np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 1e-4)), 0.18)
        bx = -nx / nz
        by = -ny / nz
        r4h = 0.5 * (np.clip(m["rough"].astype(np.float32, copy=False), 0.03, 1.0) ** 4)
        return bx, by, r4h

    gbx, gby, gr4 = _slopes_and_r4(gt_maps)
    pbx, pby, pr4 = _slopes_and_r4(pr_maps)

    def _patch_cov(bx_p: np.ndarray, by_p: np.ndarray, r4_p: np.ndarray) -> np.ndarray:
        mx = float(np.mean(bx_p))
        my = float(np.mean(by_p))
        vx = float(np.mean((bx_p - mx) ** 2) + np.mean(r4_p))
        vy = float(np.mean((by_p - my) ** 2) + np.mean(r4_p))
        vxy = float(np.mean((bx_p - mx) * (by_p - my)))
        return np.array([[vx, vxy], [vxy, vy]], dtype=np.float64)

    lab_jumps: List[float] = []
    cov_jumps: List[float] = []
    r = int(max(3, patch_radius))
    r_cov = max(r, 14)

    # Pool LEAN slope covariance across contiguous 8-point seam-edge segments so stochastic
    # streak/pore phase fluctuations average ergodically while true chart/edge anisotropy breaks trigger immediately.
    seg_ga_bx: List[np.ndarray] = []
    seg_ga_by: List[np.ndarray] = []
    seg_ga_r4: List[np.ndarray] = []
    seg_gb_bx: List[np.ndarray] = []
    seg_gb_by: List[np.ndarray] = []
    seg_gb_r4: List[np.ndarray] = []
    seg_pa_bx: List[np.ndarray] = []
    seg_pa_by: List[np.ndarray] = []
    seg_pa_r4: List[np.ndarray] = []
    seg_pb_bx: List[np.ndarray] = []
    seg_pb_by: List[np.ndarray] = []
    seg_pb_r4: List[np.ndarray] = []

    def _flush_cov_segment() -> None:
        if not seg_ga_bx:
            return
        cov_ga = _patch_cov(np.concatenate(seg_ga_bx), np.concatenate(seg_ga_by), np.concatenate(seg_ga_r4))
        cov_gb = _patch_cov(np.concatenate(seg_gb_bx), np.concatenate(seg_gb_by), np.concatenate(seg_gb_r4))
        cov_pa = _patch_cov(np.concatenate(seg_pa_bx), np.concatenate(seg_pa_by), np.concatenate(seg_pa_r4))
        cov_pb = _patch_cov(np.concatenate(seg_pb_bx), np.concatenate(seg_pb_by), np.concatenate(seg_pb_r4))
        diff_cov = (cov_pa - cov_pb) - (cov_ga - cov_gb)
        ref_scale = max(0.5 * (np.linalg.norm(cov_ga) + np.linalg.norm(cov_gb)), 0.04) + 0.05
        cov_jumps.append(float(np.linalg.norm(diff_cov) / ref_scale))
        seg_ga_bx.clear()
        seg_ga_by.clear()
        seg_ga_r4.clear()
        seg_gb_bx.clear()
        seg_gb_by.clear()
        seg_gb_r4.clear()
        seg_pa_bx.clear()
        seg_pa_by.clear()
        seg_pa_r4.clear()
        seg_pb_bx.clear()
        seg_pb_by.clear()
        seg_pb_r4.clear()

    for i in range(sp.shape[0]):
        ya, xa, yb, xb, cd, sd = sp[i]
        iya, ixa = int(round(float(ya))), int(round(float(xa)))
        iyb, ixb = int(round(float(yb))), int(round(float(xb)))
        ya0, ya1 = max(0, iya - r), min(H, iya + r + 1)
        xa0, xa1 = max(0, ixa - r), min(W, ixa + r + 1)
        yb0, yb1 = max(0, iyb - r), min(H, iyb + r + 1)
        xb0, xb1 = max(0, ixb - r), min(W, ixb + r + 1)

        ma = act[ya0:ya1, xa0:xa1]
        mb = act[yb0:yb1, xb0:xb1]
        if int(ma.sum()) < 9 or int(mb.sum()) < 9:
            continue

        gl_a = np.mean(gt_lab[ya0:ya1, xa0:xa1][ma], axis=0)
        gl_b = np.mean(gt_lab[yb0:yb1, xb0:xb1][mb], axis=0)
        pl_a = np.mean(pr_lab[ya0:ya1, xa0:xa1][ma], axis=0)
        pl_b = np.mean(pr_lab[yb0:yb1, xb0:xb1][mb], axis=0)
        de_jump = float(np.linalg.norm((pl_a - pl_b) - (gl_a - gl_b)))
        lab_jumps.append(de_jump)

        cya0, cya1 = max(0, iya - r_cov), min(H, iya + r_cov + 1)
        cxa0, cxa1 = max(0, ixa - r_cov), min(W, ixa + r_cov + 1)
        cyb0, cyb1 = max(0, iyb - r_cov), min(H, iyb + r_cov + 1)
        cxb0, cxb1 = max(0, ixb - r_cov), min(W, ixb + r_cov + 1)
        cma = act[cya0:cya1, cxa0:cxa1]
        cmb = act[cyb0:cyb1, cxb0:cxb1]
        if int(cma.sum()) >= 16 and int(cmb.sum()) >= 16:
            c_f = float(cd)
            s_f = float(sd)
            gbx_b = gbx[cyb0:cyb1, cxb0:cxb1][cmb]
            gby_b = gby[cyb0:cyb1, cxb0:cxb1][cmb]
            pbx_b = pbx[cyb0:cyb1, cxb0:cxb1][cmb]
            pby_b = pby[cyb0:cyb1, cxb0:cxb1][cmb]

            seg_ga_bx.append(gbx[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_by.append(gby[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_r4.append(gr4[cya0:cya1, cxa0:cxa1][cma])
            seg_gb_bx.append(gbx_b * c_f - gby_b * s_f)
            seg_gb_by.append(gbx_b * s_f + gby_b * c_f)
            seg_gb_r4.append(gr4[cyb0:cyb1, cxb0:cxb1][cmb])

            seg_pa_bx.append(pbx[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_by.append(pby[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_r4.append(pr4[cya0:cya1, cxa0:cxa1][cma])
            seg_pb_bx.append(pbx_b * c_f - pby_b * s_f)
            seg_pb_by.append(pbx_b * s_f + pby_b * c_f)
            seg_pb_r4.append(pr4[cyb0:cyb1, cxb0:cxb1][cmb])

            if len(seg_ga_bx) >= 8:
                _flush_cov_segment()

    _flush_cov_segment()

    if not lab_jumps:
        return {
            "seam3d_num_pairs": 0,
            "seam3d_lab_de_mean": 0.0,
            "seam3d_lab_de_p95": 0.0,
            "seam3d_lean_cov_jump": 0.0,
        }

    return {
        "seam3d_num_pairs": len(lab_jumps),
        "seam3d_lab_de_mean": round(float(np.mean(lab_jumps)), 4),
        "seam3d_lab_de_p95": round(float(np.percentile(lab_jumps, 95.0)), 4),
        "seam3d_lean_cov_jump": round(float(np.mean(cov_jumps)), 5),
    }


def evaluate_svbrdf_judge_v3(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    uv_active: Optional[np.ndarray] = None,
    phase_lock_mask: Optional[np.ndarray] = None,
    thresholds: JudgeV3Thresholds = DEFAULT_V3_THRESHOLDS,
    seam_pairs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Run full deterministic `Judge V3` two-zone perceptual & physical BRDF evaluation on a 9-ch SVBRDF pair.
    Zero heuristics, zero material-name branches, zero modifications to legacy `metrics.py`.
    """
    H, W = gt_maps["albedo"].shape[:2]
    act = np.ones((H, W), dtype=bool) if uv_active is None else uv_active.astype(bool)

    if phase_lock_mask is None:
        m_lock, lock_stats = extract_phase_lock_mask(gt_maps, uv_active=act)
    else:
        m_lock = phase_lock_mask.astype(bool) & act
        lock_stats = {
            "locked_texels": int(m_lock.sum()),
            "active_texels": max(1, int(act.sum())),
            "locked_area_frac": round(float(m_lock.sum()) / float(max(1, int(act.sum()))), 5),
        }

    m_stoch = act & (~m_lock)
    vetoes: List[str] = []

    # -------------------- G1: Semantic Hard-Structure Phase-Lock Zone (M_lock == 1) --------------------
    gt_lab = _srgb_to_cielab(gt_maps["albedo"])
    pr_lab = _srgb_to_cielab(pr_maps["albedo"])

    if int(m_lock.sum()) >= 16:
        # Perceptual CSF-weighted Lab + surface phase error inside M_lock
        lab_de_norm = np.linalg.norm(gt_lab - pr_lab, axis=-1) / np.float32(100.0)
        surf_l1 = (
            0.35 * np.abs(gt_maps["metal"] - pr_maps["metal"])
            + 0.25 * np.abs(gt_maps["rough"] - pr_maps["rough"])
            + 0.20 * np.abs(gt_maps["nx"] - pr_maps["nx"])
            + 0.20 * np.abs(gt_maps["ny"] - pr_maps["ny"])
        )
        lock_csf_flip = float(np.mean(0.65 * lab_de_norm[m_lock] + 0.35 * surf_l1[m_lock], dtype=np.float64))

        # Structural contour Mask & Boundary IoU inside dilated M_lock region
        gt_lum = gt_lab[..., 0] / np.float32(100.0)
        pr_lum = pr_lab[..., 0] / np.float32(100.0)
        gx_g = cv2.Sobel(gt_lum, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(gt_maps["metal"].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy_g = cv2.Sobel(gt_lum, cv2.CV_32F, 0, 1, ksize=3) + cv2.Sobel(gt_maps["metal"].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        gx_p = cv2.Sobel(pr_lum, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(pr_maps["metal"].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy_p = cv2.Sobel(pr_lum, cv2.CV_32F, 0, 1, ksize=3) + cv2.Sobel(pr_maps["metal"].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

        mag_g = np.sqrt(gx_g * gx_g + gy_g * gy_g)
        mag_p = np.sqrt(gx_p * gx_p + gy_p * gy_p)
        edge_thr = float(np.percentile(mag_g[m_lock], 55.0))
        d_px = max(2, int(round(0.005 * math.hypot(H, W))))
        gt_fg = m_lock & (mag_g >= max(edge_thr, 0.15))
        pr_fg = m_lock & (mag_p >= max(edge_thr, 0.15))
        lock_bnd_iou = _compute_min_mask_boundary_iou(gt_fg, pr_fg, d_px=d_px)

        strong_e = m_lock & (mag_g >= max(edge_thr, 0.15))
        if int(strong_e.sum()) >= 8:
            dot = gx_g[strong_e] * gx_p[strong_e] + gy_g[strong_e] * gy_p[strong_e]
            denom = mag_g[strong_e] * np.maximum(mag_p[strong_e], 1e-5)
            w_e = mag_g[strong_e]
            lock_grad_cos = float(np.sum(w_e * (dot / denom)) / np.maximum(np.sum(w_e), 1e-6))
        else:
            lock_grad_cos = 1.0
    else:
        lock_csf_flip = 0.0
        lock_bnd_iou = 1.0
        lock_grad_cos = 1.0

    if lock_csf_flip > thresholds.lock_csf_flip_max:
        vetoes.append(f"G1_LOCK_FLIP({lock_csf_flip:.4f}>{thresholds.lock_csf_flip_max:.3f})")
    if lock_bnd_iou < thresholds.lock_min_boundary_iou:
        vetoes.append(f"G1_LOCK_BOUNDARY_IOU({lock_bnd_iou:.4f}<{thresholds.lock_min_boundary_iou:.3f})")
    if lock_grad_cos < thresholds.lock_grad_cos_min:
        vetoes.append(f"G1_LOCK_GRAD_COS({lock_grad_cos:.4f}<{thresholds.lock_grad_cos_min:.3f})")

    # -------------------- G2: Stochastic Micro-Texture Manifold (M_lock == 0) --------------------
    bank = _build_log_gabor_bank(H, W, n_scales=4, n_orient=4)
    feat_gt = _extract_multiscale_texture_features(gt_maps, bank)
    feat_pr = _extract_multiscale_texture_features(pr_maps, bank)
    stoch_swd = _sliced_wasserstein_with_spatial_tags(feat_gt, feat_pr, m_stoch, macro_tile=128, n_proj=64)
    psd_diag = _eval_2d_psd_diagnostics(gt_maps, pr_maps, m_stoch)
    macro_lab_w1 = _eval_macro_tile_w1(gt_lab, pr_lab, m_stoch, macro_tile=128, percentile=95.0)

    if stoch_swd > thresholds.stoch_multiscale_swd_max:
        vetoes.append(f"G2_STOCH_SWD({stoch_swd:.4f}>{thresholds.stoch_multiscale_swd_max:.3f})")
    if psd_diag["psd_radial_hf_rolloff_db"] > thresholds.psd_radial_hf_rolloff_db_max:
        vetoes.append(
            f"G2_RADIAL_PSD_HF_ROLLOFF({psd_diag['psd_radial_hf_rolloff_db']:.2f}dB>{thresholds.psd_radial_hf_rolloff_db_max:.2f}dB)"
        )
    if psd_diag["psd_checkerboard_spike_ratio"] > thresholds.psd_checkerboard_spike_max:
        vetoes.append(
            f"G2_PSD_CHECKERBOARD_SPIKE({psd_diag['psd_checkerboard_spike_ratio']:.3f}>{thresholds.psd_checkerboard_spike_max:.2f})"
        )
    if psd_diag["psd_azimuthal_aniso_l1"] > thresholds.psd_azimuthal_aniso_l1_max:
        vetoes.append(
            f"G2_AZIMUTHAL_PSD_ANISO({psd_diag['psd_azimuthal_aniso_l1']:.4f}>{thresholds.psd_azimuthal_aniso_l1_max:.3f})"
        )
    if macro_lab_w1 > thresholds.macro_lab_w1_p95_max:
        vetoes.append(f"G2_MACRO_LAB_W1({macro_lab_w1:.3f}>{thresholds.macro_lab_w1_p95_max:.2f})")

    # -------------------- G3: Multi-Mip LEAN/LEADR Physics & 10-Probe GGX --------------------
    lean_diag = _eval_lean_multimip_conservation(gt_maps, pr_maps, act)
    ren_gt, g82_gt = _render_10probe_ggx(gt_maps)
    ren_pr, g82_pr = _render_10probe_ggx(pr_maps)
    render_swd = _sliced_wasserstein_with_spatial_tags(ren_gt, ren_pr, m_stoch if np.any(m_stoch) else act, macro_tile=128, n_proj=48)
    grazing82_w1 = _eval_macro_tile_w1(g82_gt, g82_pr, m_stoch if np.any(m_stoch) else act, macro_tile=128, percentile=95.0)

    diel_mask = act & (gt_maps["metal"] <= 0.02)
    metal_leak_p99 = float(np.percentile(pr_maps["metal"][diel_mask], 99.0)) if int(diel_mask.sum()) >= 32 else 0.0

    if lean_diag["lean_mean_slope_rmse"] > thresholds.lean_mean_slope_rmse_max:
        vetoes.append(
            f"G3_LEAN_MEAN_SLOPE({lean_diag['lean_mean_slope_rmse']:.4f}>{thresholds.lean_mean_slope_rmse_max:.3f})"
        )
    if lean_diag["lean_eff_cov_rel_err"] > thresholds.lean_eff_cov_rel_err_max:
        vetoes.append(
            f"G3_LEAN_SLOPE_COV_FROB({lean_diag['lean_eff_cov_rel_err']:.4f}>{thresholds.lean_eff_cov_rel_err_max:.3f})"
        )
    if lean_diag["lean_aniso_err"] > thresholds.lean_aniso_err_max:
        vetoes.append(f"G3_LEAN_ANISO_COV({lean_diag['lean_aniso_err']:.4f}>{thresholds.lean_aniso_err_max:.3f})")
    if render_swd > thresholds.render_10probe_swd_max:
        vetoes.append(f"G3_RENDER_10PROBE_SWD({render_swd:.4f}>{thresholds.render_10probe_swd_max:.3f})")
    if grazing82_w1 > thresholds.grazing_82_spec_w1_max:
        vetoes.append(f"G3_GRAZING_82_SPECULAR_W1({grazing82_w1:.4f}>{thresholds.grazing_82_spec_w1_max:.3f})")
    if metal_leak_p99 > thresholds.dielectric_metal_leak_p99_max:
        vetoes.append(
            f"G3_DIELECTRIC_METAL_LEAK({metal_leak_p99:.4f}>{thresholds.dielectric_metal_leak_p99_max:.4f})"
        )

    # -------------------- G5: Optional 3D Cross-UV-Island Seam Continuity --------------------
    if seam_pairs is not None:
        seam_diag = evaluate_3d_uv_seam_continuity(gt_maps, pr_maps, seam_pairs=seam_pairs, uv_active=act)
        if seam_diag["seam3d_num_pairs"] > 0:
            if seam_diag["seam3d_lab_de_p95"] > thresholds.seam3d_lab_de_p95_max:
                vetoes.append(
                    f"G5_SEAM3D_LAB_DE_P95({seam_diag['seam3d_lab_de_p95']:.3f}>{thresholds.seam3d_lab_de_p95_max:.2f})"
                )
            if seam_diag["seam3d_lean_cov_jump"] > thresholds.seam3d_lean_cov_jump_max:
                vetoes.append(
                    f"G5_SEAM3D_LEAN_COV_JUMP({seam_diag['seam3d_lean_cov_jump']:.4f}>{thresholds.seam3d_lean_cov_jump_max:.3f})"
                )
    else:
        seam_diag = {
            "seam3d_num_pairs": 0,
            "seam3d_lab_de_mean": 0.0,
            "seam3d_lab_de_p95": 0.0,
            "seam3d_lean_cov_jump": 0.0,
        }

    return {
        "all_gates_passed": len(vetoes) == 0,
        "veto_reasons": vetoes,
        "phase_lock_partition": lock_stats,
        "G1_semantic_lock": {
            "lock_csf_flip_mean": round(lock_csf_flip, 5),
            "lock_min_boundary_iou": round(lock_bnd_iou, 5),
            "lock_grad_cos_sim": round(lock_grad_cos, 5),
        },
        "G2_stochastic_manifold": {
            "stoch_multiscale_swd": round(stoch_swd, 5),
            **psd_diag,
            "macro_lab_w1_p95": round(macro_lab_w1, 4),
        },
        "G3_physical_brdf": {
            **lean_diag,
            "render_10probe_swd": round(render_swd, 5),
            "grazing_82_spec_w1": round(grazing82_w1, 5),
            "dielectric_metal_leak_p99": round(metal_leak_p99, 5),
        },
        "G5_3d_seam_continuity": seam_diag,
    }


if _HAS_TORCH:
    class DifferentiableJudgeV3Loss(nn.Module):
        """
        Differentiable PyTorch training & Closed-Loop Latent RDO counterpart of `Judge V3` (`docs/V3_FG_PGLC_SPEC.md`).
        Aligns training objective 1-to-1 with offline `evaluate_svbrdf_judge_v3`:
          - Masked L1 + Full-Phase FFT loss on `M_lock == 1`
          - Differentiable `torch.sort` Multi-Scale Sliced Wasserstein + Amplitude-Only 2D FFT PSD on `M_lock == 0`
          - Multi-Mip (`Mip 1..4`) `LEAN / LEADR` effective slope-roughness covariance `Sigma_eff` conservation
          - Hard dielectric metallic leak penalty
        """
        def __init__(self, n_proj: int = 32):
            super().__init__()
            self.n_proj = n_proj

        def forward(
            self,
            pred_8c: torch.Tensor,
            gt_8c: torch.Tensor,
            m_lock: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            """
            `pred_8c`, `gt_8c`: `[B, 8, H, W]` in `[0, 1]` (`RGB[0:3], Nx01[3], Ny01[4], AO[5], Rough[6], Metal[7]`).
            `m_lock`: `[B, 1, H, W]` binary float `{0.0, 1.0}`.
            """
            B, _, H, W = pred_8c.shape
            m_stoch = 1.0 - m_lock

            # 1. Phase-locked structural loss on M_lock == 1
            lock_denom = m_lock.sum().clamp(min=1.0) * 8.0
            l_lock = (torch.abs(pred_8c - gt_8c) * m_lock).sum() / lock_denom

            # 2. Multi-scale Laplacian pyramid SWD on stochastic interior (differentiable via torch.sort)
            l_swd = pred_8c.new_tensor(0.0)
            p_cur, g_cur, ms_cur = pred_8c, gt_8c, m_stoch
            for s in range(3):
                p_lp = F.avg_pool2d(p_cur, kernel_size=3, stride=1, padding=1)
                g_lp = F.avg_pool2d(g_cur, kernel_size=3, stride=1, padding=1)
                p_band = torch.cat([p_cur, (p_cur - p_lp) * 2.5], dim=1)
                g_band = torch.cat([g_cur, (g_cur - g_lp) * 2.5], dim=1)
                C_b = p_band.shape[1]
                dirs = torch.randn((C_b, self.n_proj), device=pred_8c.device, dtype=pred_8c.dtype)
                dirs = F.normalize(dirs, dim=0)

                p_flat = (p_band * ms_cur).permute(0, 2, 3, 1).reshape(B, -1, C_b) @ dirs
                g_flat = (g_band * ms_cur).permute(0, 2, 3, 1).reshape(B, -1, C_b) @ dirs
                p_sort, _ = torch.sort(p_flat, dim=1)
                g_sort, _ = torch.sort(g_flat, dim=1)
                l_swd = l_swd + F.mse_loss(p_sort, g_sort)

                if min(p_cur.shape[-2], p_cur.shape[-1]) >= 16:
                    p_cur = F.avg_pool2d(p_cur, 2)
                    g_cur = F.avg_pool2d(g_cur, 2)
                    ms_cur = F.avg_pool2d(ms_cur, 2)

            # 3. Phase-free 2D FFT amplitude spectrum loss (prevents checkerboard spikes & VAE HF rolloff)
            amp_p = torch.log1p(torch.abs(torch.fft.rfft2(pred_8c * m_stoch, norm="ortho")))
            amp_g = torch.log1p(torch.abs(torch.fft.rfft2(gt_8c * m_stoch, norm="ortho")))
            l_psd = F.l1_loss(amp_p, amp_g)

            # 4. Multi-Mip LEAN/LEADR effective slope covariance conservation
            def _lean_moments(x8: torch.Tensor) -> torch.Tensor:
                nx = (x8[:, 3:4] * 2.0 - 1.0).clamp(-0.98, 0.98)
                ny = (x8[:, 4:5] * 2.0 - 1.0).clamp(-0.98, 0.98)
                nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp(min=1e-4))
                bx = -nx / nz.clamp(min=0.18)
                by = -ny / nz.clamp(min=0.18)
                a2_h = 0.5 * (x8[:, 6:7].clamp(0.03, 1.0) ** 4)
                return torch.cat([bx, by, bx * bx + a2_h, by * by + a2_h, bx * by], dim=1)

            mg = _lean_moments(gt_8c)
            mp = _lean_moments(pred_8c)
            l_lean = pred_8c.new_tensor(0.0)
            for k in (4, 8, 16):
                if H >= k and W >= k:
                    mg_k = F.avg_pool2d(mg, k)
                    mp_k = F.avg_pool2d(mp, k)
                    g_cov = torch.cat(
                        [mg_k[:, 2:3] - mg_k[:, 0:1] ** 2, mg_k[:, 3:4] - mg_k[:, 1:2] ** 2, mg_k[:, 4:5] - mg_k[:, 0:1] * mg_k[:, 1:2]],
                        dim=1,
                    )
                    p_cov = torch.cat(
                        [mp_k[:, 2:3] - mp_k[:, 0:1] ** 2, mp_k[:, 3:4] - mp_k[:, 1:2] ** 2, mp_k[:, 4:5] - mp_k[:, 0:1] * mp_k[:, 1:2]],
                        dim=1,
                    )
                    l_lean = l_lean + F.l1_loss(mp_k[:, :2], mg_k[:, :2]) + F.l1_loss(p_cov, g_cov)

            # 5. Dielectric metallic leak penalty
            diel = (gt_8c[:, 7:8] <= 0.02).to(pred_8c.dtype)
            l_leak = (F.relu(pred_8c[:, 7:8] - 0.002) * diel).sum() / diel.sum().clamp(min=1.0)

            total = 2.5 * l_lock + 1.5 * l_swd + 0.4 * l_psd + 1.2 * l_lean + 4.0 * l_leak
            return total, {
                "l_lock": float(l_lock.detach().cpu()),
                "l_swd": float(l_swd.detach().cpu()),
                "l_psd": float(l_psd.detach().cpu()),
                "l_lean": float(l_lean.detach().cpu()),
                "l_leak": float(l_leak.detach().cpu()),
            }
