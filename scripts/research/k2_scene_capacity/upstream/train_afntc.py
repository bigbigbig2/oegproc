#!/usr/bin/env python3
"""Colab T4 Trial Runner for AUTORESEARCH-AF-NTC.

Reads trial config from `TRIAL_CONFIG_PATH` (JSON), trains the AF-NTC candidate
(or Generalized Patch Upscaler) on Colab T4 GPU using on-the-fly EWA pools from
`src_2k` (zero leakage of frozen 4K `gt_eval`), serializes real `.afntc` binary
packs, deserializes them at exact WebGPU precision (bit-packed RGBA8Unorm +
FP16/INT8 weights), evaluates all 4 holdout materials against frozen 4K EWA
ground truth via immutable `judge.py`, and writes a structured verdict JSON.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path("/content/afntc_work")
DATA_DIR = WORK_DIR / "dataset"
EXPORT_DIR = WORK_DIR / "exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORK_DIR))

from afntc_codec import (
    AFNTCConfig,
    AFNTCDecoderMLP,
    AFNTCModel,
    GeneralizedPatchUpscaler,
    compute_wgsl_cost,
    deserialize_afntc,
    sample_periodic_bilinear,
    serialize_afntc,
)
from judge import (
    BASE_RESOLUTION,
    EVAL_LODS,
    EVAL_TILTS_DEG,
    compute_view_metrics,
    score_candidate,
)


# ---------------------------------------------------------------------------
# Fast Stochastic GPU EWA Pool Generator (Zero Leakage of Frozen 4K gt_eval!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_ewa_training_pool(
    src_2k: torch.Tensor,  # (1, 8, 2048, 2048) float32 on CUDA
    n_samples: int,
    seed: int,
    base_res: int = BASE_RESOLUTION,
    ewa_taps_maj: int = 8,
    ewa_taps_min: int = 3,
    train_dist: str = "default",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `n_samples` continuous random anisotropic EWA training points from src_2k."""
    device = src_2k.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    uv = torch.rand((n_samples, 2), generator=gen, device=device)
    theta = torch.rand((n_samples,), generator=gen, device=device) * math.pi

    if train_dist == "balanced":
        # Continuous LOD in [0, 3.0] with 15% exact LOD=0 for razor-sharp base detail
        u_lod = torch.rand((n_samples,), generator=gen, device=device)
        minor_lod = torch.where(
            u_lod < 0.15,
            torch.zeros((n_samples,), device=device),
            torch.rand((n_samples,), generator=gen, device=device) * 3.05,
        )
        u_tilt = torch.rand((n_samples,), generator=gen, device=device)
        tilt_deg = torch.where(
            u_tilt < 0.18,
            torch.zeros((n_samples,), device=device),  # exact frontal aspect=1.0
            torch.where(
                u_tilt < 0.30,
                torch.rand((n_samples,), generator=gen, device=device) * 18.0,
                torch.where(
                    u_tilt < 0.50,
                    25.0 + torch.rand((n_samples,), generator=gen, device=device) * 35.0,
                    68.0 + torch.rand((n_samples,), generator=gen, device=device) * 16.0,
                ),
            ),
        )
    elif train_dist == "eval_matched":
        # Continuous random UV & theta on src_2k; LODs spanning [0, 3.0] and tilts covering 0, 45, 75, 82 neighborhoods
        u_lod = torch.rand((n_samples,), generator=gen, device=device)
        minor_lod = torch.where(
            u_lod < 0.20,
            torch.zeros((n_samples,), device=device),
            torch.rand((n_samples,), generator=gen, device=device) * 3.0,
        )
        u_tilt = torch.rand((n_samples,), generator=gen, device=device)
        tilt_deg = torch.where(
            u_tilt < 0.25,
            torch.zeros((n_samples,), device=device),  # exact frontal
            torch.where(
                u_tilt < 0.45,
                35.0 + torch.rand((n_samples,), generator=gen, device=device) * 20.0,  # mid around 45°
                torch.where(
                    u_tilt < 0.72,
                    70.0 + torch.rand((n_samples,), generator=gen, device=device) * 9.0,  # grazing around 75°
                    79.0 + torch.rand((n_samples,), generator=gen, device=device) * 5.0,  # steep around 82°
                ),
            ),
        )
    else:
        # Legacy default distribution
        minor_lod = torch.rand((n_samples,), generator=gen, device=device) * 3.25
        u_tilt = torch.rand((n_samples,), generator=gen, device=device)
        tilt_deg = torch.where(
            u_tilt < 0.25,
            torch.rand((n_samples,), generator=gen, device=device) * 15.0,
            torch.where(
                u_tilt < 0.45,
                25.0 + torch.rand((n_samples,), generator=gen, device=device) * 35.0,
                68.0 + torch.rand((n_samples,), generator=gen, device=device) * 16.0,
            ),
        )

    aspect = (1.0 / torch.cos(torch.deg2rad(tilt_deg)).clamp(min=0.08)).clamp(1.0, 12.0)

    # Elliptical Gaussian EWA quadrature directly on 2048x2048 source
    sigma_minor = 0.5 * torch.pow(2.0, minor_lod) / float(base_res)
    sigma_major = sigma_minor * aspect

    span_maj = 1.5 if ewa_taps_maj >= 12 else 1.45
    span_min = 1.2 if ewa_taps_min >= 4 else 1.05
    t_maj = torch.linspace(-span_maj, span_maj, int(ewa_taps_maj), device=device)
    t_min = torch.linspace(-span_min, span_min, int(ewa_taps_min), device=device)
    gmaj, gmin = torch.meshgrid(t_maj, t_min, indexing="ij")
    gmaj = gmaj.reshape(-1)
    gmin = gmin.reshape(-1)
    weights = torch.exp(-0.5 * (gmaj * gmaj + gmin * gmin))
    weights = weights / weights.sum()

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    # Process in chunks to keep VRAM low on T4
    target = torch.zeros((n_samples, 8), device=device, dtype=torch.float32)
    chunk = 65536
    for s0 in range(0, n_samples, chunk):
        s1 = min(n_samples, s0 + chunk)
        uv_c = uv[s0:s1]
        smaj = sigma_major[s0:s1]
        smin = sigma_minor[s0:s1]
        ct = cos_t[s0:s1]
        st = sin_t[s0:s1]
        acc = torch.zeros((s1 - s0, 8), device=device, dtype=torch.float32)
        for k in range(len(weights)):
            du = gmaj[k] * smaj * ct - gmin[k] * smin * st
            dv = gmaj[k] * smaj * st + gmin[k] * smin * ct
            uv_k = torch.stack([uv_c[:, 0] + du, uv_c[:, 1] + dv], dim=-1)
            acc += weights[k] * sample_periodic_bilinear(src_2k, uv_k)
        # Re-normalize tangent normals
        nx = acc[:, 5] * 2.0 - 1.0
        ny = acc[:, 6] * 2.0 - 1.0
        nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=1e-6))
        inv = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        acc[:, 5] = (nx * inv) * 0.5 + 0.5
        acc[:, 6] = (ny * inv) * 0.5 + 0.5
        target[s0:s1] = acc.clamp(0.0, 1.0)

    return uv, minor_lod, aspect, theta, target


# ---------------------------------------------------------------------------
# PBR-Aware & Perceptual OKLab Loss Functions
# ---------------------------------------------------------------------------
def srgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable approximate sRGB -> OKLab perceptual color transform."""
    lin = torch.pow(rgb.clamp(1e-4, 1.0), 2.2)
    l = 0.4122214708 * lin[:, 0] + 0.5363325363 * lin[:, 1] + 0.0514459929 * lin[:, 2]
    m = 0.2119034982 * lin[:, 0] + 0.6806995451 * lin[:, 1] + 0.1073969566 * lin[:, 2]
    s = 0.0883024619 * lin[:, 0] + 0.2817188376 * lin[:, 1] + 0.6299787005 * lin[:, 2]
    l_ = torch.pow(l.clamp(min=1e-5), 1.0 / 3.0)
    m_ = torch.pow(m.clamp(min=1e-5), 1.0 / 3.0)
    s_ = torch.pow(s.clamp(min=1e-5), 1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.stack([L, a, b], dim=-1)


def _normal_cos_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pnx = pred[:, 5] * 2.0 - 1.0
    pny = pred[:, 6] * 2.0 - 1.0
    pnz = torch.sqrt(torch.clamp(1.0 - pnx * pnx - pny * pny, min=1e-4))
    pnorm = torch.rsqrt(pnx * pnx + pny * pny + pnz * pnz + 1e-8)
    pnx, pny, pnz = pnx * pnorm, pny * pnorm, pnz * pnorm

    tnx = target[:, 5] * 2.0 - 1.0
    tny = target[:, 6] * 2.0 - 1.0
    tnz = torch.sqrt(torch.clamp(1.0 - tnx * tnx - tny * tny, min=1e-4))
    tnorm = torch.rsqrt(tnx * tnx + tny * tny + tnz * tnz + 1e-8)
    tnx, tny, tnz = tnx * tnorm, tny * tnorm, tnz * tnorm

    return torch.mean(1.0 - (pnx * tnx + pny * tny + pnz * tnz).clamp(-1.0, 1.0))


def _normal_angular_rmse_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact smooth differentiable normal angular RMSE in degrees matching judge.py."""
    nx_p = pred[:, 5] * 2.0 - 1.0
    ny_p = pred[:, 6] * 2.0 - 1.0
    nz_p = torch.sqrt((1.0 - nx_p * nx_p - ny_p * ny_p).clamp(min=1e-5))
    np_u = F.normalize(torch.stack([nx_p, ny_p, nz_p], dim=-1), dim=-1)

    nx_t = target[:, 5] * 2.0 - 1.0
    ny_t = target[:, 6] * 2.0 - 1.0
    nz_t = torch.sqrt((1.0 - nx_t * nx_t - ny_t * ny_t).clamp(min=1e-5))
    nt_u = F.normalize(torch.stack([nx_t, ny_t, nz_t], dim=-1), dim=-1)

    # 2 * asin(0.5 * ||n_p - n_t||) == acos(dot) with smooth bounded gradients at 0!
    chord = torch.sqrt(((np_u - nt_u) ** 2).sum(dim=-1) + 1e-8)
    angle_rad = 2.0 * torch.asin((0.5 * chord).clamp(0.0, 0.999999))
    return torch.sqrt(torch.mean(angle_rad * angle_rad) + 1e-6) * (180.0 / math.pi)


def compute_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    aspect: torch.Tensor,
    loss_mode: str,
    cfg: Optional[AFNTCConfig] = None,
) -> torch.Tensor:
    if loss_mode == "psnr_composite":
        # Direct differentiable surrogate of judge.py's physical quality objective:
        #   maximize grazing_PSNR + 0.4 * frontal_PSNR + 0.15 * mid_PSNR
        #            - w_norm * normal_angular_rmse_deg - 5.0 * height_rmse
        # Uses TRUE bucket-wise log(mean(MSE)) (no Jensen bias!) + smooth normal angular RMSE.
        nw = float(cfg.normal_loss_weight) if cfg is not None else 1.5
        aw = float(cfg.angular_loss_weight) if cfg is not None else 2.0
        fw = float(cfg.frontal_loss_weight) if cfg is not None else 0.4

        ch_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, nw, nw, 1.0], device=pred.device).view(1, 8)
        ch_w = ch_w / ch_w.mean()
        pix_mse = torch.mean(ch_w * (pred - target) ** 2, dim=-1)

        # True PSNR = -10 / ln(10) * ln(mean_MSE)
        k_db = 10.0 / math.log(10.0)
        m_graz = aspect >= 2.5
        m_front = aspect < 1.15
        m_mid = (~m_graz) & (~m_front)

        neg_psnr_graz = k_db * torch.log(pix_mse[m_graz].mean() + 1e-8) if m_graz.any() else k_db * torch.log(pix_mse.mean() + 1e-8)
        neg_psnr_front = k_db * torch.log(pix_mse[m_front].mean() + 1e-8) if m_front.any() else neg_psnr_graz
        neg_psnr_mid = k_db * torch.log(pix_mse[m_mid].mean() + 1e-8) if m_mid.any() else neg_psnr_graz

        norm_deg = _normal_angular_rmse_deg(pred, target)
        h_rmse = torch.sqrt(torch.mean((pred[:, 7] - target[:, 7]) ** 2) + 1e-8)

        # Scale by 1e-3 so loss & entropy_reg stay identically calibrated with log_mse
        return 1e-3 * (neg_psnr_graz + fw * neg_psnr_front + 0.15 * neg_psnr_mid + aw * norm_deg + 5.0 * h_rmse)

    if loss_mode == "mse":
        return F.mse_loss(pred, target)

    if loss_mode == "composite_aligned":
        nw = float(cfg.normal_loss_weight) if cfg is not None else 2.0
        aw = float(cfg.angular_loss_weight) if cfg is not None else 0.0
        gw = float(cfg.grazing_loss_weight) if cfg is not None else 0.0
        fw = float(cfg.frontal_loss_weight) if cfg is not None else 0.0

        ch_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, nw, nw, 1.0], device=pred.device).view(1, 8)
        ch_w = ch_w / ch_w.mean()
        w_view = torch.ones_like(aspect)
        if gw != 0.0:
            w_view = w_view + gw * (torch.log2(aspect.clamp(1.0, 12.0)) / 3.0)
        if fw != 0.0:
            w_view = w_view + fw * (aspect < 1.15).float()
        w_view = (w_view / w_view.mean()).unsqueeze(-1)
        loss = torch.mean(w_view * ch_w * (pred - target) ** 2)
        if aw > 0.0:
            loss = loss + aw * _normal_cos_loss(pred, target)
        return loss

    if loss_mode == "log_mse":
        # Direct PSNR-aligned log-MSE loss + calibrated normal angular weighting!
        nw = float(cfg.normal_loss_weight) if cfg is not None else 1.5
        aw = float(cfg.angular_loss_weight) if cfg is not None else 0.0
        gw = float(cfg.grazing_loss_weight) if cfg is not None else 0.0
        fw = float(cfg.frontal_loss_weight) if cfg is not None else 0.0

        ch_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, nw, nw, 1.0], device=pred.device).view(1, 8)
        ch_w = ch_w / ch_w.mean()
        per_sample_mse = torch.mean(ch_w * (pred - target) ** 2, dim=-1)
        w_view = torch.ones_like(aspect)
        if gw != 0.0:
            w_view = w_view + gw * (torch.log2(aspect.clamp(1.0, 12.0)) / 3.0)
        if fw != 0.0:
            w_view = w_view + fw * (aspect < 1.15).float()
        w_view = w_view / w_view.mean()
        # Scale by 1e-3 so loss magnitude & Adam dynamics remain well-conditioned
        loss = 1e-3 * torch.mean(w_view * torch.log(per_sample_mse + 1e-5))
        if aw > 0.0:
            loss = loss + aw * torch.sqrt(_normal_cos_loss(pred, target) + 1e-6)
        return loss

    # Weight grazing samples slightly higher (matching evaluation objective)
    graz_w = (1.0 + 0.25 * torch.log2(aspect.clamp(1.0, 12.0))).unsqueeze(-1)

    # Channel weights: strong focus on albedo, tangent normal XY, and height/AO
    ch_w = torch.tensor([1.15, 1.15, 1.15, 0.9, 0.7, 2.2, 2.2, 1.8], device=pred.device).view(1, 8)
    w_mse = torch.mean(graz_w * ch_w * (pred - target) ** 2)

    cos_loss = _normal_cos_loss(pred, target)
    h_l1 = torch.mean(torch.abs(pred[:, 7] - target[:, 7]))

    if loss_mode == "pbr_oklab":
        ok_loss = F.mse_loss(srgb_to_oklab(pred[:, :3]), srgb_to_oklab(target[:, :3]))
        return w_mse + 0.18 * cos_loss + 0.04 * h_l1 + 0.15 * ok_loss

    return w_mse + 0.18 * cos_loss + 0.04 * h_l1


# ---------------------------------------------------------------------------
# Smart Feature Pyramid Initialization (Warm-Starts Convergence!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def smart_init_pyramid(model: AFNTCModel, base_1k: torch.Tensor) -> None:
    """Initialize primary/aux feature pyramids from downsampled PBR channels (logit space)."""
    # base_1k: (1, 8, 1024, 1024) in [0, 1]
    def _init_one(pyr, ch_proj: torch.Tensor):
        # For mip_mode == "residual", only level 0 is logit-space; levels 1..L-1 stay 0.0 residual deltas!
        n_init = 1 if pyr.mip_mode == "residual" else len(pyr.levels)
        for idx in range(n_init):
            p = pyr.levels[idx]
            _, c, h, w = p.shape
            resized = F.interpolate(ch_proj, size=(h, w), mode="area").clamp(0.03, 0.97)
            logits = torch.log(resized / (1.0 - resized))
            p.copy_(logits + 0.03 * torch.randn_like(logits))

    init_mode = getattr(model.cfg, "init_mode", "legacy")

    if init_mode == "normal_aux" and model.aux_pyr is not None:
        if model.cfg.aux_channels == 2:
            # Dedicate full-res 2ch aux pyramid cleanly to (normal_x, normal_y)!
            # Primary 4ch pyramid holds [R, G, B, 0.55*rough + 0.45*height]
            p4 = torch.cat([
                base_1k[:, 0:1],
                base_1k[:, 1:2],
                base_1k[:, 2:3],
                0.55 * base_1k[:, 3:4] + 0.45 * base_1k[:, 7:8],
            ], dim=1)
            _init_one(model.pyr, p4[:, :model.cfg.pyr_channels])
            _init_one(model.aux_pyr, base_1k[:, 5:7])
            return
        elif model.cfg.aux_channels == 1:
            # Primary 4ch dedicates 2 clean channels to normals + 2 to color; aux holds luma/relief
            c0 = 0.55 * base_1k[:, 0:1] + 0.45 * base_1k[:, 1:2]
            c1 = 0.45 * base_1k[:, 1:2] + 0.55 * base_1k[:, 2:3]
            p4 = torch.cat([c0, c1, base_1k[:, 5:6], base_1k[:, 6:7]], dim=1)
            _init_one(model.pyr, p4[:, :model.cfg.pyr_channels])
            luma = 0.299 * base_1k[:, 0:1] + 0.587 * base_1k[:, 1:2] + 0.114 * base_1k[:, 2:3]
            detail1 = 0.5 * luma + 0.25 * base_1k[:, 3:4] + 0.25 * base_1k[:, 7:8]
            _init_one(model.aux_pyr, detail1)
            return

    if init_mode == "pca_hp":
        # Top-C weighted SVD for primary pyramid + high-pass residual SVD for full-res aux pyramid!
        flat = base_1k.squeeze(0).reshape(8, -1).T  # (N, 8)
        sub = flat[::16]
        w_ch = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.2], device=base_1k.device)
        mean = sub.mean(dim=0, keepdim=True)
        xc = (sub - mean) * w_ch
        _, _, vt = torch.linalg.svd(xc, full_matrices=False)
        proj_all = ((flat - mean) * w_ch) @ vt.T
        lo = torch.quantile(proj_all[::16], 0.005, dim=0, keepdim=True)
        hi = torch.quantile(proj_all[::16], 0.995, dim=0, keepdim=True)
        normed = ((proj_all - lo) / (hi - lo).clamp(min=1e-4)).clamp(0.03, 0.97)
        normed_4d = normed.T.reshape(1, 8, 1024, 1024)
        _init_one(model.pyr, normed_4d[:, :model.cfg.pyr_channels])

        if model.aux_pyr is not None:
            # High-pass residual: exact detail lost by pyr_res downsampling (centered around 0 -> super compressible!)
            low_p = F.interpolate(base_1k, size=(model.cfg.pyr_res, model.cfg.pyr_res), mode="area")
            up_p = F.interpolate(low_p, size=(1024, 1024), mode="bilinear", align_corners=False)
            hp = (base_1k - up_p).squeeze(0).reshape(8, -1).T  # (N, 8)
            hp_sub = hp[::16]
            w_hp = torch.tensor([1.0, 1.0, 1.0, 0.8, 0.5, 2.4, 2.4, 1.2], device=base_1k.device)
            hp_mean = hp_sub.mean(dim=0, keepdim=True)
            _, _, vt_hp = torch.linalg.svd((hp_sub - hp_mean) * w_hp, full_matrices=False)
            proj_hp = ((hp - hp_mean) * w_hp) @ vt_hp.T
            lo_h = torch.quantile(proj_hp[::16], 0.005, dim=0, keepdim=True)
            hi_h = torch.quantile(proj_hp[::16], 0.995, dim=0, keepdim=True)
            norm_hp = ((proj_hp - lo_h) / (hi_h - lo_h).clamp(min=1e-4)).clamp(0.03, 0.97)
            norm_hp_4d = norm_hp.T.reshape(1, 8, 1024, 1024)
            _init_one(model.aux_pyr, norm_hp_4d[:, :model.cfg.aux_channels])
        return

    if init_mode == "pca":
        # Per-material exact PCA over 8 PBR channels (with 2x emphasis on nx, ny)
        flat = base_1k.squeeze(0).reshape(8, -1).T  # (N, 8)
        sub = flat[::16]  # 65536 pts
        w_ch = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.6, 1.6, 1.0], device=base_1k.device)
        mean = sub.mean(dim=0, keepdim=True)
        xc = (sub - mean) * w_ch
        _, _, vt = torch.linalg.svd(xc, full_matrices=False)
        proj_all = ((flat - mean) * w_ch) @ vt.T  # (N, 8)
        # Normalize each component robustly to [0.05, 0.95] via 0.5%-99.5% quantiles
        lo = torch.quantile(proj_all[::16], 0.005, dim=0, keepdim=True)
        hi = torch.quantile(proj_all[::16], 0.995, dim=0, keepdim=True)
        normed = ((proj_all - lo) / (hi - lo).clamp(min=1e-4)).clamp(0.03, 0.97)
        normed_4d = normed.T.reshape(1, 8, 1024, 1024)
        _init_one(model.pyr, normed_4d[:, :model.cfg.pyr_channels])
        if model.aux_pyr is not None:
            if model.cfg.aux_channels == 2:
                _init_one(model.aux_pyr, base_1k[:, 5:7])
            else:
                _init_one(model.aux_pyr, normed_4d[:, model.cfg.pyr_channels : model.cfg.pyr_channels + model.cfg.aux_channels])
        return

    # Legacy initialization
    c0 = 0.6 * base_1k[:, 0:1] + 0.4 * base_1k[:, 1:2]
    c1 = 0.5 * base_1k[:, 1:2] + 0.5 * base_1k[:, 2:3]
    c2 = 0.55 * base_1k[:, 5:6] + 0.45 * base_1k[:, 3:4]
    c3 = 0.55 * base_1k[:, 6:7] + 0.45 * base_1k[:, 7:8]
    p4 = torch.cat([c0, c1, c2, c3], dim=1)
    if model.cfg.pyr_channels == 4:
        _init_one(model.pyr, p4)
    elif model.cfg.pyr_channels == 2:
        _init_one(model.pyr, p4[:, :2])

    if model.aux_pyr is not None:
        luma = 0.299 * base_1k[:, 0:1] + 0.587 * base_1k[:, 1:2] + 0.114 * base_1k[:, 2:3]
        detail1 = 0.5 * luma + 0.25 * base_1k[:, 5:6] + 0.25 * base_1k[:, 7:8]
        if model.cfg.aux_channels == 1:
            _init_one(model.aux_pyr, detail1)
        elif model.cfg.aux_channels == 2:
            detail2 = 0.5 * base_1k[:, 6:7] + 0.5 * base_1k[:, 3:4]
            _init_one(model.aux_pyr, torch.cat([detail1, detail2], dim=1))


# ---------------------------------------------------------------------------
# Per-Material Training & Exact Serialized Evaluation
# ---------------------------------------------------------------------------
def train_single_material(
    mid: str,
    cfg: AFNTCConfig,
    device: torch.device,
    *,
    shared_decoder_state: Optional[Dict[str, torch.Tensor]] = None,
    seed_offset: int = 0,
) -> Tuple[bytes, Dict[str, Any], Dict[Tuple[float, float], Dict[str, float]]]:
    data = torch.load(DATA_DIR / f"{mid}.pt", map_location="cpu", weights_only=True)
    src_2k = data["src_2k"].unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, 8, 2048, 2048)
    base_1k = data["base_1k"].unsqueeze(0).to(device=device, dtype=torch.float32)
    gt_eval = data["gt_eval"].to(dtype=torch.float32)  # (20, 8, 256, 256) on CPU
    uv_eval = data["uv"].to(device)      # (256, 256, 2)
    theta_eval = data["theta"].to(device)  # (256, 256)

    torch.manual_seed(42 + seed_offset)
    model = AFNTCModel(cfg).to(device)
    smart_init_pyramid(model, base_1k)

    if shared_decoder_state is not None:
        model.decoder.load_state_dict(shared_decoder_state, strict=True)
        if cfg.freeze_shared_decoder:
            for p in model.decoder.parameters():
                p.requires_grad_(False)

    pyr_params = list(model.pyr.parameters()) + (list(model.aux_pyr.parameters()) if model.aux_pyr else [])
    dec_params = [p for p in model.decoder.parameters() if p.requires_grad]
    tap_params = []
    if getattr(model, "learn_taps", False):
        tap_params = [model.raw_tap_offsets, model.raw_tap_w_logits, model.raw_log_span, model.raw_lod_shift]
        if model.has_aux:
            tap_params.extend([model.raw_aux_offsets, model.raw_aux_w_logits, model.raw_log_aux_span])

    param_groups = [{"params": pyr_params, "lr": cfg.lr_pyr}]
    if dec_params:
        lr_dec = cfg.lr_mlp * (0.35 if shared_decoder_state is not None else 1.0)
        param_groups.append({"params": dec_params, "lr": lr_dec, "weight_decay": float(cfg.weight_decay)})
    if tap_params:
        param_groups.append({"params": tap_params, "lr": 0.005})

    opt = torch.optim.Adam(param_groups)
    warmup_steps = int(cfg.steps * float(getattr(cfg, "warmup_frac", 0.0)))

    def _lr_lambda(s: int) -> float:
        if warmup_steps > 0 and s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = float(max(0, s - warmup_steps)) / float(max(1, cfg.steps - warmup_steps))
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    # Rolling GPU EWA training pool
    pool_size = int(cfg.pool_size)
    n_refreshes = max(1, int(cfg.pool_refreshes))
    refresh_steps = set(int(cfg.steps * r / n_refreshes) for r in range(1, n_refreshes))
    refresh_idx = 0
    uv_p, lod_p, asp_p, th_p, tgt_p = sample_ewa_training_pool(
        src_2k, pool_size, seed=100 + seed_offset,
        ewa_taps_maj=cfg.ewa_taps_maj, ewa_taps_min=cfg.ewa_taps_min, train_dist=cfg.train_dist,
    )

    # Enable progressive quantization noise -> hard STE QAT smoothly
    qat_start = int(cfg.steps * float(cfg.qat_start_frac))
    noise_start = int(cfg.steps * float(getattr(cfg, "qat_noise_frac", 0.0)))
    use_noise_phase = float(getattr(cfg, "qat_noise_frac", 0.0)) > 0.0 and noise_start < qat_start
    model.train()
    for step in range(cfg.steps):
        if step in refresh_steps:
            refresh_idx += 1
            uv_p, lod_p, asp_p, th_p, tgt_p = sample_ewa_training_pool(
                src_2k, pool_size, seed=100 + 100 * refresh_idx + seed_offset,
                ewa_taps_maj=cfg.ewa_taps_maj, ewa_taps_min=cfg.ewa_taps_min, train_dist=cfg.train_dist,
            )

        idx = torch.randint(0, pool_size, (cfg.batch_size,), device=device)
        apply_q = step >= qat_start
        noise_sc = 0.0
        if not apply_q and use_noise_phase and step >= noise_start:
            noise_sc = float(step - noise_start) / float(max(1, qat_start - noise_start))
        opt.zero_grad(set_to_none=True)
        pred = model(uv_p[idx], lod_p[idx], asp_p[idx], th_p[idx], apply_quant=apply_q, noise_scale=noise_sc)
        loss = compute_loss(pred, tgt_p[idx], asp_p[idx], cfg.loss_mode, cfg)
        if cfg.entropy_reg > 0.0:
            tv = model.pyr.spatial_tv_loss()
            if model.aux_pyr is not None:
                tv = tv + model.aux_pyr.spatial_tv_loss()
            loss = loss + float(cfg.entropy_reg) * tv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if (step + 1) % 800 == 0 and cfg.steps > 1600:
            print(
                f"    [{mid}] step {step + 1}/{cfg.steps} | loss={float(loss.item()):.5f} | qat={apply_q}",
                flush=True,
            )

    # Optional fast post-QAT decoder (+ tap) polish on exact frozen quantized mip pyramids!
    if int(cfg.post_qat_dec_steps) > 0 and dec_params:
        if cfg.steps > 1600:
            print(f"    [{mid}] post-QAT decoder polish ({int(cfg.post_qat_dec_steps)} steps)...", flush=True)
        with torch.no_grad():
            frozen_mips = [m.detach() for m in model.pyr.get_quantized_mips(apply_quant=True)]
            frozen_aux = (
                [m.detach() for m in model.aux_pyr.get_quantized_mips(apply_quant=True)]
                if model.aux_pyr is not None else None
            )
        # Fresh EWA pool for unbiased decoder polish
        uv_p, lod_p, asp_p, th_p, tgt_p = sample_ewa_training_pool(
            src_2k, pool_size, seed=900 + seed_offset,
            ewa_taps_maj=cfg.ewa_taps_maj, ewa_taps_min=cfg.ewa_taps_min, train_dist=cfg.train_dist,
        )
        polish_groups = [{"params": dec_params, "lr": max(cfg.lr_mlp * 0.25, 5e-4)}]
        if tap_params:
            polish_groups.append({"params": tap_params, "lr": 0.002})
        opt_dec = torch.optim.Adam(polish_groups)
        sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, T_max=int(cfg.post_qat_dec_steps), eta_min=5e-5)
        all_polish_params = dec_params + tap_params
        for _ in range(int(cfg.post_qat_dec_steps)):
            idx = torch.randint(0, pool_size, (cfg.batch_size,), device=device)
            opt_dec.zero_grad(set_to_none=True)
            pred = model(uv_p[idx], lod_p[idx], asp_p[idx], th_p[idx], cached_mips=(frozen_mips, frozen_aux))
            loss = compute_loss(pred, tgt_p[idx], asp_p[idx], cfg.loss_mode, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_polish_params, 2.0)
            opt_dec.step()
            sched_dec.step()

    # Serialize to real `.afntc` binary bytes AND deserialize back for 100% honest WebGPU-exact evaluation!
    blob, hdr = serialize_afntc(model, material_id=mid)
    eval_model, mips_q, aux_mips_q, _ = deserialize_afntc(blob, device=device)

    views_metrics = evaluate_model_on_frozen_4k(
        eval_model, mips_q, aux_mips_q, gt_eval, uv_eval, theta_eval, device
    )

    del src_2k, base_1k, uv_p, lod_p, asp_p, th_p, tgt_p, model, eval_model, mips_q, aux_mips_q
    torch.cuda.empty_cache()
    return blob, hdr, views_metrics


@torch.no_grad()
def evaluate_model_on_frozen_4k(
    eval_model: AFNTCModel,
    mips_q: List[torch.Tensor],
    aux_mips_q: Optional[List[torch.Tensor]],
    gt_eval: torch.Tensor,     # (20, 8, 256, 256) CPU
    uv_eval: torch.Tensor,     # (256, 256, 2) GPU
    theta_eval: torch.Tensor,  # (256, 256) GPU
    device: torch.device,
) -> Dict[Tuple[float, float], Dict[str, float]]:
    eval_model.eval()
    h, w, _ = uv_eval.shape
    uv_flat = uv_eval.reshape(-1, 2)
    th_flat = theta_eval.reshape(-1)
    n_pix = uv_flat.shape[0]

    views_metrics: Dict[Tuple[float, float], Dict[str, float]] = {}
    view_idx = 0
    for tilt in EVAL_TILTS_DEG:
        aspect_val = 1.0 / max(math.cos(math.radians(tilt)), 1e-4)
        asp_flat = torch.full((n_pix,), aspect_val, device=device, dtype=torch.float32)
        for lod in EVAL_LODS:
            lod_flat = torch.full((n_pix,), float(lod), device=device, dtype=torch.float32)
            pred = eval_model(
                uv_flat, lod_flat, asp_flat, th_flat,
                cached_mips=(mips_q, aux_mips_q),
            )
            pred_np = pred.reshape(h, w, 8).cpu().numpy()
            gt_np = gt_eval[view_idx].permute(1, 2, 0).numpy()
            views_metrics[(tilt, lod)] = compute_view_metrics(pred_np, gt_np)
            view_idx += 1
    return views_metrics


# ---------------------------------------------------------------------------
# Shared Base Decoder Pre-Training on 8 Train/Dev Materials ONLY
# ---------------------------------------------------------------------------
def pretrain_shared_decoder_on_train8(
    train_ids: List[str],
    cfg: AFNTCConfig,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Train one shared AFNTCDecoderMLP jointly across the 8 train/dev materials (zero holdout leakage!)."""
    print(f"  [SharedDecoder] Pre-training shared decoder across {len(train_ids)} train materials...", flush=True)
    feat_dim = cfg.pyr_channels * (2 if cfg.agg_mode == "mean_spread" else 1)
    if cfg.aux_res > 0 and cfg.aux_channels > 0:
        feat_dim += cfg.aux_channels * (2 if cfg.agg_mode == "mean_spread" else 1)
    cond_dim = 3 if cfg.cond_mode == "raw3" else (6 if cfg.cond_mode == "trig6" else 4)
    shared_dec = AFNTCDecoderMLP(feat_dim + cond_dim, cond_dim, cfg).to(device)

    models: List[AFNTCModel] = []
    pools: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i, mid in enumerate(train_ids):
        data = torch.load(DATA_DIR / f"{mid}.pt", map_location="cpu", weights_only=True)
        src_2k = data["src_2k"].unsqueeze(0).to(device=device, dtype=torch.float32)
        base_1k = data["base_1k"].unsqueeze(0).to(device=device, dtype=torch.float32)
        m = AFNTCModel(cfg, shared_decoder=shared_dec).to(device)
        smart_init_pyramid(m, base_1k)
        models.append(m)
        pools.append(sample_ewa_training_pool(src_2k, 40960, seed=500 + i))
        del src_2k, base_1k

    pyr_params = []
    for m in models:
        pyr_params.extend(list(m.pyr.parameters()))
        if m.aux_pyr is not None:
            pyr_params.extend(list(m.aux_pyr.parameters()))
    opt = torch.optim.Adam([
        {"params": pyr_params, "lr": cfg.lr_pyr},
        {"params": list(shared_dec.parameters()), "lr": cfg.lr_mlp},
    ])
    pre_steps = 600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pre_steps, eta_min=2e-4)
    for step in range(pre_steps):
        mi = step % len(models)
        uv_p, lod_p, asp_p, th_p, tgt_p = pools[mi]
        idx = torch.randint(0, uv_p.shape[0], (4096,), device=device)
        opt.zero_grad(set_to_none=True)
        pred = models[mi](uv_p[idx], lod_p[idx], asp_p[idx], th_p[idx], apply_quant=(step >= 250))
        loss = compute_loss(pred, tgt_p[idx], asp_p[idx], cfg.loss_mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared_dec.parameters(), 2.0)
        opt.step()
        sched.step()

    state = {k: v.detach().cpu().clone() for k, v in shared_dec.state_dict().items()}
    del models, pools, shared_dec
    torch.cuda.empty_cache()
    return state


# ---------------------------------------------------------------------------
# Generalized Patch-Upscaler Track (arXiv:2611.07289v2 — Zero Per-Asset Training!)
# ---------------------------------------------------------------------------
def build_lowres_mip_chain(base_1k: torch.Tensor, downscale: int) -> Tuple[List[torch.Tensor], int]:
    """Downsample 1024x1024 8ch PBR map by `downscale` (e.g. 4 -> 256x256) and build quantized uint8 mip chain."""
    curr = F.avg_pool2d(base_1k, kernel_size=downscale, stride=downscale)
    mips: List[torch.Tensor] = []
    raw_bytes = 0
    while True:
        # Quantize to RGBA8Unorm grid (2 RGBA8 textures = 8 channels)
        q = torch.round(curr.clamp(0.0, 1.0) * 255.0) / 255.0
        mips.append(q)
        raw_bytes += q.shape[2] * q.shape[3] * 8  # 8 uint8 channels
        if q.shape[2] == 1 and q.shape[3] == 1:
            break
        curr = F.avg_pool2d(q, kernel_size=2, stride=2)
    return mips, raw_bytes


def run_generalized_patch_upscaler_trial(
    train_ids: List[str],
    holdout_ids: List[str],
    cfg: AFNTCConfig,
    device: torch.device,
) -> Tuple[Dict[str, Dict[Tuple[float, float], Dict[str, float]]], Dict[str, int], Dict[str, Any]]:
    """Train ONE shared patch upscaler strictly on 8 train materials; evaluate ZERO-SHOT on 4 holdout materials!"""
    print(f"  [PatchUpscaler 2611.07289v2] Training shared upscaler on {len(train_ids)} train materials...", flush=True)
    torch.manual_seed(2026)
    upscaler = GeneralizedPatchUpscaler(cfg).to(device)

    train_mips = []
    train_pools = []
    for i, mid in enumerate(train_ids):
        data = torch.load(DATA_DIR / f"{mid}.pt", map_location="cpu", weights_only=True)
        src_2k = data["src_2k"].unsqueeze(0).to(device=device, dtype=torch.float32)
        base_1k = data["base_1k"].unsqueeze(0).to(device=device, dtype=torch.float32)
        lmips, _ = build_lowres_mip_chain(base_1k, cfg.upscaler_downscale)
        train_mips.append(lmips)
        train_pools.append(sample_ewa_training_pool(src_2k, 49152, seed=900 + i))
        del src_2k, base_1k

    opt = torch.optim.Adam(upscaler.parameters(), lr=0.005)
    n_steps = 1200
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    upscaler.train()
    for step in range(n_steps):
        mi = step % len(train_ids)
        uv_p, lod_p, asp_p, th_p, tgt_p = train_pools[mi]
        idx = torch.randint(0, uv_p.shape[0], (4096,), device=device)
        opt.zero_grad(set_to_none=True)
        pred = upscaler(train_mips[mi], uv_p[idx], lod_p[idx], asp_p[idx], th_p[idx])
        loss = compute_loss(pred, tgt_p[idx], asp_p[idx], "pbr_weighted")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(upscaler.parameters(), 2.0)
        opt.step()
        sched.step()

    # Export compact shared upscaler weights JSON for Three.js PatchUpscalerNode.ts
    upscaler.eval()
    shared_weights_export = {
        "architecture": "GeneralizedPatchUpscaler_2611_07289v2",
        "downscale": cfg.upscaler_downscale,
        "mlp_hidden": cfg.mlp_hidden,
        "mlp_layers": cfg.mlp_layers,
        "activation": cfg.activation,
        "tap_offsets": upscaler.tap_offsets.cpu().tolist(),
        "tap_weights": upscaler.tap_weights.cpu().tolist(),
        "state_shapes": {k: list(v.shape) for k, v in upscaler.mlp.state_dict().items()},
        "state_fp16_b64_bytes": sum(v.numel() * 2 for v in upscaler.mlp.state_dict().values()),
    }
    # Save full fp32/fp16 weights for browser PatchUpscalerNode
    weights_dict = {
        k: v.detach().cpu().half().float().tolist()
        for k, v in upscaler.mlp.state_dict().items()
    }
    (EXPORT_DIR / "patch_upscaler.json").write_text(
        json.dumps({**shared_weights_export, "weights": weights_dict}),
        encoding="utf-8",
    )
    mlp_bytes = shared_weights_export["state_fp16_b64_bytes"]

    # Zero-shot evaluation on 4 UNSEEN holdout materials (ZERO per-asset training!)
    per_mat_views: Dict[str, Dict[Tuple[float, float], Dict[str, float]]] = {}
    per_mat_bytes: Dict[str, int] = {}
    with torch.no_grad():
        for mid in holdout_ids:
            data = torch.load(DATA_DIR / f"{mid}.pt", map_location="cpu", weights_only=True)
            base_1k = data["base_1k"].unsqueeze(0).to(device=device, dtype=torch.float32)
            gt_eval = data["gt_eval"].to(dtype=torch.float32)
            uv_eval = data["uv"].to(device)
            theta_eval = data["theta"].to(device)
            lmips, raw_b = build_lowres_mip_chain(base_1k, cfg.upscaler_downscale)
            # Compress lowres uint8 mip chain with zlib to measure fair encoded bytes
            import zlib
            raw_cat = b"".join(
                (m.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8).tobytes()
                for m in lmips
            )
            enc_bytes = len(zlib.compress(raw_cat, level=9)) + mlp_bytes
            per_mat_bytes[mid] = enc_bytes

            h, w, _ = uv_eval.shape
            uv_flat = uv_eval.reshape(-1, 2)
            th_flat = theta_eval.reshape(-1)
            n_pix = uv_flat.shape[0]
            views_m: Dict[Tuple[float, float], Dict[str, float]] = {}
            v_idx = 0
            for tilt in EVAL_TILTS_DEG:
                asp_val = 1.0 / max(math.cos(math.radians(tilt)), 1e-4)
                asp_flat = torch.full((n_pix,), asp_val, device=device)
                for lod in EVAL_LODS:
                    lod_flat = torch.full((n_pix,), float(lod), device=device)
                    pred = upscaler(lmips, uv_flat, lod_flat, asp_flat, th_flat)
                    pred_np = pred.reshape(h, w, 8).cpu().numpy()
                    gt_np = gt_eval[v_idx].permute(1, 2, 0).numpy()
                    views_m[(tilt, lod)] = compute_view_metrics(pred_np, gt_np)
                    v_idx += 1
            per_mat_views[mid] = views_m
            del base_1k, lmips

    del train_mips, train_pools, upscaler
    torch.cuda.empty_cache()
    return per_mat_views, per_mat_bytes, shared_weights_export


# ---------------------------------------------------------------------------
# Main Trial Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    cfg_path = Path(os.environ.get("TRIAL_CONFIG_PATH", str(WORK_DIR / "trial_config.json")))
    out_path = Path(os.environ.get("TRIAL_OUTPUT_PATH", str(WORK_DIR / "trial_result.json")))
    save_tag = os.environ.get("SAVE_EXPORT_TAG", "").strip()

    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = AFNTCConfig(**cfg_dict)

    manifest = json.loads((WORK_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    baselines = json.loads((WORK_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))

    train_ids = [m["id"] for m in manifest["materials"] if m["split"] == "train"]
    holdout_ids = [m["id"] for m in manifest["materials"] if m["split"] == "holdout"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    macs, taps = compute_wgsl_cost(cfg)
    print(f"[TRIAL {cfg.gen_id}] {cfg.description} | WGSL={macs} MACs, {taps} taps | device={device}", flush=True)

    per_mat_views: Dict[str, Dict[Tuple[float, float], Dict[str, float]]] = {}
    per_mat_bytes: Dict[str, int] = {}
    blobs: Dict[str, bytes] = {}
    extra_meta: Dict[str, Any] = {}

    if cfg.is_patch_upscaler:
        per_mat_views, per_mat_bytes, extra_meta = run_generalized_patch_upscaler_trial(
            train_ids, holdout_ids, cfg, device
        )
    else:
        shared_state = None
        if cfg.shared_decoder:
            shared_state = pretrain_shared_decoder_on_train8(train_ids, cfg, device)

        for i, mid in enumerate(holdout_ids):
            tm0 = time.time()
            blob, hdr, views_m = train_single_material(
                mid, cfg, device, shared_decoder_state=shared_state, seed_offset=i * 17
            )
            per_mat_views[mid] = views_m
            per_mat_bytes[mid] = len(blob)
            blobs[mid] = blob
            # Quick per-material progress line
            graz_p = float(np.mean([views_m[(t, l)]["psnr_all8_db"] for t in (75.0, 82.0) for l in EVAL_LODS]))
            front_p = float(np.mean([views_m[(0.0, l)]["psnr_all8_db"] for l in EVAL_LODS]))
            norm_d = float(np.mean([views_m[(t, l)]["normal_angular_rmse_deg"] for t in EVAL_TILTS_DEG for l in EVAL_LODS]))
            tri_g = baselines["materials"][mid]["trilinear_bc7"]["grazing_psnr_db"]
            tri_f = baselines["materials"][mid]["trilinear_bc7"]["frontal_psnr_db"]
            print(
                f"  {mid:32s} | {len(blob)/1024:7.1f} KB ({len(blob)/6990640*100:5.2f}%) | "
                f"graz={graz_p:5.2f} ({graz_p - tri_g:+5.2f}) | front={front_p - tri_f:+5.2f} | "
                f"norm={norm_d:4.2f} deg | {time.time()-tm0:.1f}s",
                flush=True,
            )

    verdict = score_candidate(
        per_material_views=per_mat_views,
        baseline_metrics=baselines,
        per_material_encoded_bytes=per_mat_bytes,
        wgsl_macs_per_pixel=macs,
        wgsl_taps_per_pixel=taps,
        material_ids=holdout_ids,
    )

    elapsed = time.time() - t0
    result = {
        "gen_id": cfg.gen_id,
        "description": cfg.description,
        "wall_seconds": round(elapsed, 2),
        "config": cfg.to_dict(),
        "verdict": verdict.to_dict(),
        "extra": extra_meta,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Always save blobs under trial export directory if requested or if this is gen00
    if blobs:
        tag = save_tag or cfg.gen_id
        tdir = EXPORT_DIR / tag
        tdir.mkdir(parents=True, exist_ok=True)
        for mid, blob in blobs.items():
            (tdir / f"{mid}.afntc").write_bytes(blob)

    print(
        f"[VERDICT {cfg.gen_id}] status={verdict.status} | score={verdict.composite_score:+.4f} | "
        f"graz_gain={verdict.mean_grazing_psnr_gain_db:+.2f} dB (min={verdict.min_grazing_psnr_gain_db:+.2f}) | "
        f"front_gain={verdict.mean_frontal_psnr_gain_db:+.2f} dB | norm={verdict.mean_normal_angular_rmse_deg:.2f} deg | "
        f"h_rmse={verdict.mean_height_rmse:.4f} | vram={verdict.mean_vram_ratio*100:.2f}% | "
        f"O1={verdict.o1_all_holdout_pass} | time={elapsed:.1f}s",
        flush=True,
    )
    print("TRIAL_RESULT_JSON:" + json.dumps({
        "gen_id": cfg.gen_id,
        "status": verdict.status,
        "composite_score": verdict.composite_score,
        "mean_grazing_psnr_db": verdict.mean_grazing_psnr_db,
        "mean_grazing_psnr_gain_db": verdict.mean_grazing_psnr_gain_db,
        "min_grazing_psnr_gain_db": verdict.min_grazing_psnr_gain_db,
        "mean_frontal_psnr_gain_db": verdict.mean_frontal_psnr_gain_db,
        "mean_normal_angular_rmse_deg": verdict.mean_normal_angular_rmse_deg,
        "mean_height_rmse": verdict.mean_height_rmse,
        "mean_vram_ratio": verdict.mean_vram_ratio,
        "max_vram_ratio": verdict.max_vram_ratio,
        "wgsl_macs_per_pixel": verdict.wgsl_macs_per_pixel,
        "wgsl_taps_per_pixel": verdict.wgsl_taps_per_pixel,
        "o1_all_holdout_pass": verdict.o1_all_holdout_pass,
        "wall_seconds": round(elapsed, 2),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
