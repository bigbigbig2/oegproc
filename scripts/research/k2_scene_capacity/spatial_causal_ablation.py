"""Five-arm controlled single-tile causal ablation for Stage-B SpatialG (protocol 25e62f9).

Strictly separates on fixed diagnostic 128x128 tiles of owners 215 (cast-iron streetlight)
and 5 (weathered bricks):
  - Arm 0: Frozen 57-owner SpatialG at 8,192 mixed-owner updates (1.12 passes/4K owner).
  - Arm 1: Single-tile converged SpatialG (1,000 dedicated steps, frozen BN, same root10
           10,240 floats and same SpatialSourceLoss) -> isolates under-solving & 57-owner dilution.
  - Arm 2: Single-tile SpatialG without pixel-aligned MSE (aligned_weight=0, local-std
           sharpened 4-scale Sinkhorn OT blur=0.025, frozen root10) -> isolates aligned-MSE
           regression-to-the-mean & global-sigma Sinkhorn washout.
  - Arm 3: Frozen root10 (10,240 floats, zero extra source information) decoded with smooth
           bilinear upsampling + native 1-16px multi-octave PCG3D without decode_head hard
           4x4 RMS division, trained with 4x4-box L1 + 6-light GGX + local Sinkhorn OT ->
           isolates decode_head 4x4 corduroy amplification vs irreversible root10 sub-4px loss.
  - Arm 4: End-to-end SGD-optimized coupled multi-scale physical latents at strictly fewer
           float-equivalents than root10 (Z16 8x8x8=512 + Z4 6x32x32=6144 + top 16.4% active
           4x4 cells Z2 3x2x2*168=2016 [1ch micro-height potential dh -> 1px central-diff slope
           + 2ch fine color] + 1024-bit mask=32 float-equiv => 8,704 < 10,240 floats) with a
           compact ~24.8k-param 0-BatchNorm <=6px-support Halo-compliant decoder + bandwidth-split
           loss -> tests the coupled variable-rate physical field principle.

Zero private v6 camera/trajectory/score files are read. Uses gpu_lock (<=2 GiB GPU, <=3 GiB RSS,
<=300 s total runtime, <=32 MiB output).
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "2"

import argparse
from contextlib import closing
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import NativeCacheReader, reference, rss_bytes, writer_lock
from g_physics import linear_to_srgb, srgb_to_linear
from field_loss import physical10
from field_train import boundary_statistics
from joint_source import physical_normal, root_fields
from joint_source_diagnostic import source_reference, xyz_statistics
from joint_train import json_write
from joint_numpy import network_to_native
import spatial_model
from spatial_conditions import Reader, source_scalar_means
from spatial_loss import SpatialSourceLoss
import spatial_ranges_torch
from spatial_train import configure, groups_to_image, image_to_groups
import stable_noise

from geomloss import SamplesLoss

PROTOCOL = "25e62f91955c1d9df5c1ccd679ba285b0b1cfd1f"
SELECTION_SHA = "5af57ae5190f1645667b64ffddb32e3525bd44e45b8f0e59a5b8840da8857e1a"
NATIVE_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
CONDITIONS_SHA = "6d6c4b1a8bb582e41df8948f604cfa13ff77ffab6644ff6b265950e25f690bf9"
SCALE_SHA = "e8b757a9035a6c5ca4435ce42c726f1018cb9d0e233721b6ca21d412c389124a"
FINAL_SHA = "a8f61a4ddb88047f0528ca95a550e9a79a2ad504e4b16941eb109b8ef84cadb7"
WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
GIB = 2**30


def circular_conv2d(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
    pad = conv.kernel_size[0] // 2
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), mode="circular")
    return F.conv2d(x, conv.weight, conv.bias, stride=conv.stride, padding=0, groups=conv.groups)


def circular_upsample_bilinear(x: torch.Tensor, scale: int) -> torch.Tensor:
    padded = F.pad(x, (1, 1, 1, 1), mode="circular")
    up = F.interpolate(padded, scale_factor=scale, mode="bilinear", align_corners=False)
    return up[:, :, scale:-scale, scale:-scale]


def build_native_pcg_features(seeds_u32: np.ndarray, native_shape: list[int], tx: int, ty: int) -> np.ndarray:
    """Deterministic globally anchored multi-octave 1px..32px PCG3D features (18 channels)."""
    h_full, w_full = int(native_shape[0]), int(native_shape[1])
    yy, xx = np.mgrid[ty * 128:(ty + 1) * 128, tx * 128:(tx + 1) * 128]
    xy = np.column_stack((xx.ravel() % w_full, yy.ravel() % h_full)).astype(np.int64)
    chans = []
    # Octaves 2..7 correspond to lattice spacings 32, 16, 8, 4, 2, 1 native px on 2K/4K
    for idx, octave in enumerate((2, 3, 4, 5, 6, 7)):
        seed = int(seeds_u32[idx % len(seeds_u32)])
        cfg = np.array([[w_full, h_full, octave, 0, 16, 0, 0, 16]], dtype=np.int32)
        queries = stable_noise.pack_queries(xy, seed, configuration_indices=0)
        words = stable_noise.evaluate_numpy(queries, cfg)
        centered = words[:, 6:8].view(np.float32)
        dnative = (words[:, 4:6].view(np.float32) * np.float32(16.0)).clip(-1.0, 1.0)
        chans.append(centered[:, 1].reshape(128, 128).copy())
        chans.append(dnative[:, 0].reshape(128, 128).copy())
        chans.append(dnative[:, 1].reshape(128, 128).copy())
    return np.stack(chans, axis=0)  # (18, 128, 128)


def six_light_ggx_render(network_1chw: torch.Tensor) -> torch.Tensor:
    """Render 6 deterministic source-side directional+ambient GGX views (4 normal/oblique + 2 80-deg grazing).

    Input network_1chw: (1, 9, H, W) in UNORM network convention [sRGB3, unorm_Nx, unorm_Ny, AO, rough, metal, Aux].
    Returns: (1, 18, H, W) sRGB-encoded 6x3 multi-light shaded tensor.
    """
    srgb = network_1chw[:, 0:3].clamp(0.0, 1.0)
    base = srgb_to_linear(srgb) * network_1chw[:, 5:6].clamp(0.0, 1.0)
    nx = network_1chw[:, 3:4] * 2.0 - 1.0
    ny = network_1chw[:, 4:5] * 2.0 - 1.0
    nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp_min(1e-6))
    n = F.normalize(torch.cat([nx, ny, nz], dim=1), dim=1, eps=1e-8)
    rough = network_1chw[:, 6:7].clamp(0.025, 1.0)
    metal = network_1chw[:, 7:8].clamp(0.0, 1.0)
    alpha = rough * rough
    a2 = alpha * alpha

    v_vec = torch.tensor([0.0, -0.30, 0.9539392], device=network_1chw.device, dtype=network_1chw.dtype).view(1, 3, 1, 1)
    nov = (n * v_vec).sum(dim=1, keepdim=True).clamp(1e-4, 1.0)
    f0 = 0.04 * (1.0 - metal) + base * metal
    diff_color = (1.0 - metal) * base / math.pi

    lights = [
        (0.0, 0.0, 1.0, 2.2),             # 0: frontal
        (0.38, -0.45, 0.808, 2.5),        # 1: oblique key
        (-0.55, 0.35, 0.758, 2.5),        # 2: counter oblique
        (0.15, 0.68, 0.718, 2.5),         # 3: top oblique
        (0.850, 0.497, 0.17365, 4.2),     # 4: 80-deg grazing X+
        (-0.497, 0.850, 0.17365, 4.2),    # 5: 80-deg grazing Y+
    ]
    views = []
    for lx, ly, lz, intensity in lights:
        l_vec = F.normalize(torch.tensor([lx, ly, lz], device=network_1chw.device, dtype=network_1chw.dtype).view(1, 3, 1, 1), dim=1)
        h_vec = F.normalize(v_vec + l_vec, dim=1, eps=1e-8)
        nol = (n * l_vec).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        noh = (n * h_vec).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        voh = (v_vec * h_vec).sum(dim=1, keepdim=True).clamp(0.0, 1.0)

        denom_d = noh * noh * (a2 - 1.0) + 1.0
        d_term = a2 / (math.pi * denom_d * denom_d + 1e-7)
        gv = nol * torch.sqrt(nov * nov * (1.0 - a2) + a2 + 1e-7)
        gl = nov * torch.sqrt(nol * nol * (1.0 - a2) + a2 + 1e-7)
        vis = 0.5 / (gv + gl + 1e-6)
        f_term = f0 + (1.0 - f0) * torch.pow((1.0 - voh).clamp(0.0, 1.0), 5.0)
        spec = d_term * vis * f_term
        radiance = (diff_color * (1.0 - f_term) + spec) * nol * intensity + 0.035 * base
        mapped = radiance / (1.0 + radiance)
        views.append(linear_to_srgb(mapped.clamp(0.0, 1.0)))
    return torch.cat(views, dim=1)


class LocalSharpenedPatchLoss(nn.Module):
    """4-scale Sinkhorn OT normalized by local tile std (blur=0.025) so micro-grain is never washed out."""
    def __init__(self, target_1chw: torch.Tensor, blur: float = 0.025):
        super().__init__()
        self.sizes = (1, 2, 4, 8)
        self.blur = blur
        with torch.no_grad():
            p10 = physical10(target_1chw)
            std10 = p10.std(dim=(2, 3), keepdim=True).clamp_min(2e-3)
            self.register_buffer("scale10", std10)
            norm_t = p10 / std10
            diam = float((norm_t.amax(dim=(2, 3)) - norm_t.amin(dim=(2, 3))).pow(2).sum().sqrt().clamp_min(blur))
        self.solver = SamplesLoss("sinkhorn", p=2, blur=blur, scaling=0.95, debias=True, diameter=diam, backend="tensorized")

    def forward(self, cand_1chw: torch.Tensor, target_1chw: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        nc = physical10(cand_1chw) / self.scale10
        nt = physical10(target_1chw) / self.scale10
        _, _, h, w = nc.shape
        cand_vecs, targ_vecs = [], []
        for s in self.sizes:
            span_h = h - s + 1
            span_w = w - s + 1
            ys = rng.integers(0, span_h, size=256)
            xs = rng.integers(0, span_w, size=256)
            flat_idx = torch.from_numpy((ys * span_w + xs).astype(np.int64)).to(nc.device)
            cp = F.unfold(nc, kernel_size=s)[0, :, flat_idx].transpose(0, 1)
            tp = F.unfold(nt, kernel_size=s)[0, :, flat_idx].transpose(0, 1)
            scale = 1.0 / math.sqrt(10.0 * s * s)
            cand_vecs.append(F.pad(cp * scale, (0, 640 - 10 * s * s)))
            targ_vecs.append(F.pad(tp * scale, (0, 640 - 10 * s * s)))
        return self.solver(torch.stack(cand_vecs, dim=0), torch.stack(targ_vecs, dim=0)).mean()


class Root10FinePCGDecoder(nn.Module):
    """Arm 3: Consumes ONLY frozen root10 (32x32x10) + native 1px PCG3D (18ch), zero hard 4x4 RMS division."""
    def __init__(self):
        super().__init__()
        self.c4_1 = nn.Conv2d(10, 48, 3, padding=0)
        self.c4_2 = nn.Conv2d(48, 48, 3, padding=0)
        self.c2_1 = nn.Conv2d(48, 48, 3, padding=0)
        self.gate = nn.Conv2d(48, 18, 1)
        self.p1 = nn.Conv2d(48 + 18 + 10, 48, 1)
        self.p2 = nn.Conv2d(48, 9, 1)
        nn.init.zeros_(self.p2.weight)
        nn.init.zeros_(self.p2.bias)

    def forward(self, root10_1chw: torch.Tensor, pcg18_1chw: torch.Tensor,
                bounds_2x7: torch.Tensor, const_mask9: torch.Tensor, const_native9: torch.Tensor) -> torch.Tensor:
        h4 = F.silu(circular_conv2d(root10_1chw, self.c4_1))
        h4 = h4 + F.silu(circular_conv2d(h4, self.c4_2))
        h2 = F.silu(circular_conv2d(circular_upsample_bilinear(h4, 2), self.c2_1))
        h1 = circular_upsample_bilinear(h2, 2)
        r1 = circular_upsample_bilinear(circular_upsample_bilinear(root10_1chw, 2), 2)
        gated_noise = torch.sigmoid(self.gate(h1)) * pcg18_1chw
        feat = F.silu(self.p1(torch.cat([h1, gated_noise, r1], dim=1)))
        delta = self.p2(feat)

        # Coarse stereographic normal -> slope base + unconstrained fine slope offset
        p_base = r1[:, 0:2]
        p2 = (p_base * p_base).sum(dim=1, keepdim=True).clamp_max(0.98)
        n_base_xy = 2.0 * p_base / (1.0 + p2)
        n_base_z = (1.0 - p2) / (1.0 + p2)
        slope_base = -n_base_xy / n_base_z.clamp_min(1e-3)
        slope = slope_base + 1.5 * delta[:, 0:2]
        inv_len = torch.rsqrt(1.0 + (slope * slope).sum(dim=1, keepdim=True))
        nx_unorm = (-slope[:, 0:1] * inv_len) * 0.5 + 0.5
        ny_unorm = (-slope[:, 1:2] * inv_len) * 0.5 + 0.5

        unit_scalars = (r1[:, 3:10] + 0.5 * torch.tanh(delta[:, 2:9])).clamp(0.0, 1.0)
        lo = bounds_2x7[0].view(1, 7, 1, 1)
        hi = bounds_2x7[1].view(1, 7, 1, 1)
        phys_scalars = lo + (hi - lo) * unit_scalars
        rgb = linear_to_srgb(phys_scalars[:, 0:3].clamp(0.0, 1.0))
        out = torch.cat([rgb, nx_unorm, ny_unorm, phys_scalars[:, 3:7]], dim=1)
        cn = const_native9.clone()
        cn[3:5] = (cn[3:5] + 1.0) * 0.5
        mask_view = const_mask9.view(1, 9, 1, 1)
        return torch.where(mask_view, cn.view(1, 9, 1, 1).expand_as(out), out)


class CoupledMultiScaleField(nn.Module):
    """Arm 4: End-to-end coupled multi-scale physical latents (8,704 float-equiv < 10,240 root10) + <=6px 0-BN decoder."""
    def __init__(self, active_mask_32x32: torch.Tensor):
        super().__init__()
        # Spatial latents for 128x128 tile
        self.z16 = nn.Parameter(torch.zeros(1, 8, 8, 8))      # 512 floats
        self.z4 = nn.Parameter(torch.zeros(1, 6, 32, 32))     # 6,144 floats
        self.z2_raw = nn.Parameter(torch.zeros(1, 3, 64, 64)) # masked to 168 active 4x4 cells = 2,016 floats
        self.register_buffer("cell_mask4", active_mask_32x32.view(1, 1, 32, 32).float())
        mask2 = active_mask_32x32.view(1, 1, 32, 32).float().repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        self.register_buffer("mask2", mask2)
        mask1 = active_mask_32x32.view(1, 1, 32, 32).float().repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
        self.register_buffer("mask1", mask1)

        # Compact <=6px-support 0-BatchNorm decoder (~24.8k params = ~49.6 KB FP16)
        self.ctx_in = nn.Conv2d(14, 32, 1)
        self.ctx_dw = nn.Conv2d(32, 32, 3, padding=0, groups=32)  # radius 1 stride-4 cell = 4 px
        self.ctx_pw = nn.Conv2d(32, 24, 1)
        self.noise_gate = nn.Conv2d(24, 18, 1)
        # Pointwise native 1-px MLP: in = 24(ctx) + 8(z16) + 6(z4) + 2(z2_color) + 2(grad_dh) + 18(gated_pcg) = 60
        self.mlp1 = nn.Conv2d(60, 64, 1)
        self.mlp2 = nn.Conv2d(64, 64, 1)
        self.out_head = nn.Conv2d(64, 9, 1)
        self.direct_skip = nn.Conv2d(18, 9, 1, bias=False)  # [z16(8), z4(6), z2_color(2), grad_dh(2)] -> 9
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def latent_float_equivalents(self) -> dict[str, int]:
        active_cells = int(self.cell_mask4.sum().item())
        z16_n = int(self.z16.numel())
        z4_n = int(self.z4.numel())
        z2_n = active_cells * 3 * 2 * 2
        mask_f32_equiv = (32 * 32) // 32  # 1,024 bits = 128 B = 32 F32 equivalents
        return {"z16_floats": z16_n, "z4_floats": z4_n, "z2_active_cells": active_cells,
                "z2_active_floats": z2_n, "mask_f32_equivalents": mask_f32_equiv,
                "total_float_equivalents": z16_n + z4_n + z2_n + mask_f32_equiv,
                "root10_floats_reference": 10240,
                "shared_decoder_params": sum(p.numel() for name, p in self.named_parameters() if not name.startswith("z"))}

    def init_from_source(self, target_1chw: torch.Tensor, bounds_2x7: torch.Tensor) -> None:
        """Deterministic source-side SVD/slope initialization before optimization."""
        with torch.no_grad():
            srgb = target_1chw[:, 0:3]
            lin_rgb = srgb_to_linear(srgb)
            nx = target_1chw[:, 3:4] * 2.0 - 1.0
            ny = target_1chw[:, 4:5] * 2.0 - 1.0
            nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp_min(1e-6))
            sx = (-nx / nz.clamp_min(0.08)).clamp(-4.0, 4.0) * 0.25
            sy = (-ny / nz.clamp_min(0.08)).clamp(-4.0, 4.0) * 0.25
            lo = bounds_2x7[0].view(1, 7, 1, 1)
            hi = bounds_2x7[1].view(1, 7, 1, 1)
            span = (hi - lo).clamp_min(1e-6)
            phys7 = torch.cat([lin_rgb, target_1chw[:, 5:9]], dim=1)
            u7 = ((phys7 - lo) / span).clamp(0.0, 1.0) * 2.0 - 1.0
            # Z4: [u_R, u_G, u_B, sx, sy, u_metal_or_aux]
            c6 = torch.cat([u7[:, 0:3], sx, sy, u7[:, 5:6]], dim=1)
            self.z4.copy_(F.avg_pool2d(c6, 4, 4))
            c8 = torch.cat([c6, u7[:, 4:5], u7[:, 6:7]], dim=1)
            self.z16.copy_(F.avg_pool2d(c8, 16, 16))

    def forward(self, pcg18_1chw: torch.Tensor, bounds_2x7: torch.Tensor,
                const_mask9: torch.Tensor, const_native9: torch.Tensor) -> torch.Tensor:
        z16_at_4 = circular_upsample_bilinear(self.z16, 4)
        ctx = F.silu(self.ctx_in(torch.cat([self.z4, z16_at_4], dim=1)))
        ctx = F.silu(self.ctx_pw(F.silu(circular_conv2d(ctx, self.ctx_dw))))  # 32x32, support 4 px

        ctx_1 = circular_upsample_bilinear(circular_upsample_bilinear(ctx, 2), 2)  # +2 px => 6 px <= 8 px!
        z16_1 = circular_upsample_bilinear(circular_upsample_bilinear(z16_at_4, 2), 2)
        z4_1 = circular_upsample_bilinear(circular_upsample_bilinear(self.z4, 2), 2)

        z2_masked = self.z2_raw * self.mask2
        z2_1 = circular_upsample_bilinear(z2_masked, 2)
        dh = z2_1[:, 0:1]
        # Periodic 1-px central finite difference for curl-free micro-height potential slope!
        dh_pad = F.pad(dh, (1, 1, 1, 1), mode="circular")
        grad_dh_x = 0.5 * (dh_pad[:, :, 1:-1, 2:] - dh_pad[:, :, 1:-1, :-2])
        grad_dh_y = 0.5 * (dh_pad[:, :, 2:, 1:-1] - dh_pad[:, :, :-2, 1:-1])
        grad_dh = torch.cat([grad_dh_x, grad_dh_y], dim=1)
        z2_color = z2_1[:, 1:3]

        gate_1 = circular_upsample_bilinear(circular_upsample_bilinear(torch.sigmoid(self.noise_gate(ctx)), 2), 2)
        # Attenuate stochastic noise smoothly on phase-locked active Z2 cells if desired by gate
        gated_pcg = gate_1 * pcg18_1chw * (1.0 - 0.5 * self.mask1)

        skip_in = torch.cat([z16_1, z4_1, z2_color, grad_dh], dim=1)
        mlp_in = torch.cat([ctx_1, skip_in, gated_pcg], dim=1)
        h = F.silu(self.mlp1(mlp_in))
        h = h + F.silu(self.mlp2(h))
        raw = self.out_head(h) + self.direct_skip(skip_in)

        # Coupled normal slope = meso slope + fine curl-free potential gradient!
        sx = 2.0 * raw[:, 0:1] + 2.5 * grad_dh_x
        sy = 2.0 * raw[:, 1:2] + 2.5 * grad_dh_y
        inv_len = torch.rsqrt(1.0 + sx * sx + sy * sy)
        nx_unorm = (-sx * inv_len) * 0.5 + 0.5
        ny_unorm = (-sy * inv_len) * 0.5 + 0.5

        unit_scalars = torch.sigmoid(raw[:, 2:9])
        lo = bounds_2x7[0].view(1, 7, 1, 1)
        hi = bounds_2x7[1].view(1, 7, 1, 1)
        phys_scalars = lo + (hi - lo) * unit_scalars
        rgb = linear_to_srgb(phys_scalars[:, 0:3].clamp(0.0, 1.0))
        out = torch.cat([rgb, nx_unorm, ny_unorm, phys_scalars[:, 3:7]], dim=1)
        cn = const_native9.clone()
        cn[3:5] = (cn[3:5] + 1.0) * 0.5
        return torch.where(const_mask9.view(1, 9, 1, 1), cn.view(1, 9, 1, 1).expand_as(out), out)


def fft_4px_corduroy_metric(network_1chw: np.ndarray) -> float:
    """Measure 4x4 lattice harmonic power spike relative to surrounding high-frequency background."""
    nx = network_1chw[0, 3].astype(np.float64) * 2.0 - 1.0
    ny = network_1chw[0, 4].astype(np.float64) * 2.0 - 1.0
    nz = np.sqrt(np.maximum(1e-6, 1.0 - nx * nx - ny * ny))
    sx, sy = -nx / np.maximum(nz, 0.08), -ny / np.maximum(nz, 0.08)
    sx_hp = sx - sx.reshape(32, 4, 32, 4).mean(axis=(1, 3), keepdims=True).repeat(4, axis=1).repeat(4, axis=3).reshape(128, 128)
    sy_hp = sy - sy.reshape(32, 4, 32, 4).mean(axis=(1, 3), keepdims=True).repeat(4, axis=1).repeat(4, axis=3).reshape(128, 128)
    power = np.abs(np.fft.fft2(sx_hp)) ** 2 + np.abs(np.fft.fft2(sy_hp)) ** 2
    lattice_coords = [(0, 32), (32, 0), (32, 32), (0, 64), (64, 0), (32, 64), (64, 32), (64, 64),
                      (0, 96), (96, 0), (96, 96), (32, 96), (96, 32), (64, 96), (96, 64)]
    peak = float(np.mean([power[ky, kx] for ky, kx in lattice_coords]))
    yy, xx = np.mgrid[:128, :128]
    fy = np.minimum(yy, 128 - yy)
    fx = np.minimum(xx, 128 - xx)
    bg_mask = (np.maximum(fx, fy) >= 16) & ((yy % 32 != 0) | (xx % 32 != 0))
    bg = float(np.median(power[bg_mask]))
    return peak / max(bg, 1e-12)


def evaluate_candidate(cand_1chw: torch.Tensor, target_1chw: torch.Tensor, source_stats: dict,
                       spatial_loss_fn: SpatialSourceLoss, local_ot_fn: LocalSharpenedPatchLoss,
                       semantics: dict, owner: int, mask_dev: torch.Tensor, bounds_dev: torch.Tensor,
                       mask_np: np.ndarray, const_np: np.ndarray, patch_seed: int, source_corduroy: float) -> tuple[dict, dict]:
    with torch.no_grad():
        ggx_cand = six_light_ggx_render(cand_1chw)
        ggx_targ = six_light_ggx_render(target_1chw)
        ggx_all_mae = float((ggx_cand - ggx_targ).abs().mean())
        ggx_grazing_mae = float((ggx_cand[:, 12:18] - ggx_targ[:, 12:18]).abs().mean())
        rng_ot = np.random.default_rng(patch_seed)
        local_ot = float(local_ot_fn(cand_1chw, target_1chw, rng_ot))
        p10_c = physical10(cand_1chw)
        p10_t = physical10(target_1chw)
        box4_mae = float((F.avg_pool2d(p10_c, 4, 4) - F.avg_pool2d(p10_t, 4, 4)).abs().mean())
        aligned_l1 = float((p10_c - p10_t).abs().mean())
        bounds_stats = boundary_statistics(cand_1chw)

        cand_np = cand_1chw.detach().cpu().numpy()
        corduroy = fft_4px_corduroy_metric(cand_np)
        groups_unorm = cand_np[0].transpose(1, 2, 0).reshape(32, 4, 32, 4, 9).transpose(0, 2, 1, 3, 4).reshape(1024, 16, 9)
        native_groups = network_to_native(groups_unorm)
        native_groups[..., mask_np] = const_np[mask_np]
        xyz = xyz_statistics(physical_normal(native_groups[..., 3:5]))
        src_rgb_rms = np.mean(source_stats["boundaries"]["interior_RMS_physical10"][:3])
        cnd_rgb_rms = np.mean(bounds_stats["interior_RMS_physical10"][:3])

        albedo_img = (cand_np[0, 0:3].transpose(1, 2, 0).clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        nx_s = cand_np[0, 3] * 2.0 - 1.0
        ny_s = cand_np[0, 4] * 2.0 - 1.0
        nz_s = np.sqrt(np.maximum(1e-6, 1.0 - nx_s * nx_s - ny_s * ny_s))
        norm_rgb = np.stack([nx_s * 0.5 + 0.5, ny_s * 0.5 + 0.5, nz_s * 0.5 + 0.5], axis=-1)
        normal_img = (norm_rgb.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        oblique_img = (ggx_cand[0, 3:6].cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        grazing_img = (ggx_cand[0, 12:15].cpu().numpy().transpose(1, 2, 0).clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    metrics = {
        "ggx_6light_mae": ggx_all_mae,
        "ggx_80deg_grazing_mae": ggx_grazing_mae,
        "local_sharpened_sinkhorn_ot": local_ot,
        "physical10_aligned_mae": aligned_l1,
        "physical10_box4x4_mae": box4_mae,
        "fft_4px_peak_to_bg": corduroy,
        "fft_4px_corduroy_ratio_vs_source": corduroy / max(source_corduroy, 1e-9),
        "interior_RGB_RMS_mean": float(cnd_rgb_rms),
        "interior_RGB_RMS_recovery_ratio": float(cnd_rgb_rms / max(src_rgb_rms, 1e-9)),
        "mean_group_std_XYZ": xyz["mean_group_std_XYZ"],
        "boundaries": bounds_stats,
    }
    panels = {"albedo": albedo_img, "normal": normal_img, "oblique": oblique_img, "grazing": grazing_img}
    return metrics, panels


def save_contact_sheet(path: Path, columns: list[tuple[str, dict[str, np.ndarray]]]) -> None:
    """Save 2x pixel-zoomed nearest-neighbor 4-row x 6-column comparison sheet (no smoothing)."""
    zoom = 2
    cell = 128 * zoom
    pad = 6
    rows = ("albedo", "normal", "oblique", "grazing")
    w = len(columns) * cell + (len(columns) + 1) * pad
    h = len(rows) * cell + (len(rows) + 1) * pad
    canvas = np.full((h, w, 3), 28, dtype=np.uint8)
    for col_idx, (_, panels) in enumerate(columns):
        x0 = pad + col_idx * (cell + pad)
        for row_idx, rkey in enumerate(rows):
            y0 = pad + row_idx * (cell + pad)
            zoomed = panels[rkey].repeat(zoom, axis=0).repeat(zoom, axis=1)
            canvas[y0:y0 + cell, x0:x0 + cell] = zoomed
    Image.fromarray(canvas, mode="RGB").save(path)


def select_top_gradient_cells(target_1chw: torch.Tensor, top_k: int = 168) -> torch.Tensor:
    """Source-side top-168 (16.4%) 4x4 cell selector based on sub-4px physical10 variance."""
    with torch.no_grad():
        p10 = physical10(target_1chw)
        mean4 = F.avg_pool2d(p10, 4, 4).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
        sub_energy = F.avg_pool2d((p10 - mean4).pow(2).sum(dim=1, keepdim=True), 4, 4).view(-1)
        idx = torch.topk(sub_energy, k=top_k, largest=True).indices
        mask = torch.zeros_like(sub_energy)
        mask[idx] = 1.0
        return mask.view(32, 32)


def run_owner_ablation(owner: int, row: dict, state8192: dict, paid_reader: Reader,
                       cache_desc: dict, spatial_loss_fn: SpatialSourceLoss,
                       spatial_steps: int, fast_steps: int, output_dir: Path,
                       started: float, max_seconds: float) -> dict:
    device = "cuda"
    with closing(NativeCacheReader(cache_desc["path"])) as nreader:
        tile = nreader.tile(*row["tile_xy"])
    tx, ty = row["tile_xy"]
    seeds_np = state8192["owner_inputs"][owner]["seeds"].numpy()
    prepared = spatial_model.prepare_inputs(paid_reader, row["material"], tx, ty, seeds_np)
    bounds_np = prepared["ranges"]
    expected_norm = root_fields(tile["values"]).reshape(-1, 10)[:, :3]
    expected_mu, _ = source_scalar_means(tile["values"], bounds_np)
    if (not np.array_equal(prepared["root10"][:, :3], expected_norm)
            or not np.array_equal(prepared["root10"][:, 3:], expected_mu.reshape(-1, 7))):
        raise ValueError("Paid root10 mismatch in ablation")

    roots_dev = torch.from_numpy(prepared["root10"]).to(device)
    root10_grid = roots_dev.view(1, 32, 32, 10).permute(0, 3, 1, 2).contiguous()
    bounds_dev = torch.from_numpy(bounds_np).to(device)
    mask_np, const_np = prepared["constants"]
    mask_dev = torch.from_numpy(mask_np).to(device)
    const_dev = torch.from_numpy(const_np).to(device)
    target = torch.from_numpy(tile["values"].transpose(2, 0, 1).copy()[None]).to(device)
    ggx_target = six_light_ggx_render(target)
    _, source_stats = source_reference(tile["values"])
    source_stats["boundaries"] = boundary_statistics(target)
    source_corduroy = fft_4px_corduroy_metric(target.detach().cpu().numpy())

    local_ot_fn = LocalSharpenedPatchLoss(target, blur=0.025).to(device)
    pcg18 = torch.from_numpy(build_native_pcg_features(seeds_np.astype(np.uint32), row["native_shape"], tx, ty)[None]).to(device)
    cond32 = [torch.from_numpy(c[None].copy()).to(device=device, dtype=torch.float32) for c in prepared["conditions"]]
    noise16 = torch.from_numpy(prepared["noise"][None].copy()).to(device=device, dtype=torch.float32)

    seed_digest = hashlib.sha256((row["source_sha"] + "spatial-causal-ablation-v1").encode()).digest()
    patch_seed = int.from_bytes(seed_digest[:8], "little")

    _, src_panels = evaluate_candidate(target, target, source_stats, spatial_loss_fn, local_ot_fn,
                                       row["source_semantics"], owner, mask_dev, bounds_dev,
                                       mask_np, const_np, patch_seed, source_corduroy)
    columns = [("source", src_panels)]
    arms_report = {}

    # --- ARM 0: Frozen 8,192-step 57-owner SpatialG ---
    m0 = spatial_model.SpatialG().to(device).double().eval().requires_grad_(False)
    m0.load_state_dict(state8192["model_state"], strict=True)
    style0 = state8192["owner_inputs"][owner]["style"].to(device=device, dtype=torch.float32)
    with torch.no_grad():
        lat0 = torch.cat([style0.view(1, 20, 1, 1).expand(1, 20, 12, 12), noise16], dim=1).double()
        tanh0 = m0(lat0, [c.double() for c in cond32]).float()
        vals0, _ = spatial_ranges_torch.decode(image_to_groups(tanh0[0]), roots_dev, bounds_dev, mask_dev, const_dev)
        cand0 = groups_to_image(vals0)
    arms_report["arm0_frozen_step_8192"], p0 = evaluate_candidate(
        cand0, target, source_stats, spatial_loss_fn, local_ot_fn,
        row["source_semantics"], owner, mask_dev, bounds_dev, mask_np, const_np, patch_seed, source_corduroy)
    arms_report["arm0_frozen_step_8192"]["spatial_floats"] = 10240
    columns.append(("arm0", p0))
    del m0

    # --- ARM 1: Single-tile converged SpatialG (frozen BN, same root10, same SpatialSourceLoss) ---
    t_arm = time.monotonic()
    torch.manual_seed(20261230 + owner)
    rng1 = np.random.default_rng(patch_seed + 1)
    m1 = spatial_model.SpatialG().to(device).eval()  # eval() freezes BN running stats!
    m1.load_state_dict(copy.deepcopy(state8192["model_state"]), strict=True)
    style1 = nn.Parameter(state8192["owner_inputs"][owner]["style"].clone().to(device))
    opt1 = torch.optim.Adam(list(m1.parameters()) + [style1], lr=4e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=spatial_steps, eta_min=2e-5)
    curve1 = []
    for step_idx in range(spatial_steps):
        opt1.zero_grad(set_to_none=True)
        lat = torch.cat([style1.view(1, 20, 1, 1).expand(1, 20, 12, 12), noise16], dim=1)
        vals, diag = spatial_ranges_torch.decode(image_to_groups(m1(lat, cond32)[0]), roots_dev, bounds_dev, mask_dev, const_dev)
        cand = groups_to_image(vals)
        loss, _ = spatial_loss_fn(cand, target, row["source_semantics"], owner, rng1, diag, mask_dev, bounds_dev)
        if step_idx % 100 == 0 or step_idx == spatial_steps - 1:
            curve1.append([step_idx, float(loss.detach())])
        loss.backward()
        opt1.step()
        sched1.step()
    with torch.no_grad():
        lat = torch.cat([style1.view(1, 20, 1, 1).expand(1, 20, 12, 12), noise16], dim=1)
        vals1, _ = spatial_ranges_torch.decode(image_to_groups(m1(lat, cond32)[0]), roots_dev, bounds_dev, mask_dev, const_dev)
        cand1 = groups_to_image(vals1)
    arms_report["arm1_single_tile_same_loss"], p1 = evaluate_candidate(
        cand1, target, source_stats, spatial_loss_fn, local_ot_fn,
        row["source_semantics"], owner, mask_dev, bounds_dev, mask_np, const_np, patch_seed, source_corduroy)
    arms_report["arm1_single_tile_same_loss"].update(
        spatial_floats=10240, steps=spatial_steps, loss_curve=curve1, seconds=time.monotonic() - t_arm)
    columns.append(("arm1", p1))
    del m1, opt1

    # --- ARM 2: Single-tile SpatialG without aligned MSE (aligned_weight=0, local sharpened OT blur=0.025) ---
    t_arm = time.monotonic()
    torch.manual_seed(20261230 + owner)
    rng2 = np.random.default_rng(patch_seed + 2)
    m2 = spatial_model.SpatialG().to(device).eval()
    m2.load_state_dict(copy.deepcopy(state8192["model_state"]), strict=True)
    style2 = nn.Parameter(state8192["owner_inputs"][owner]["style"].clone().to(device))
    opt2 = torch.optim.Adam(list(m2.parameters()) + [style2], lr=4e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=spatial_steps, eta_min=2e-5)
    curve2 = []
    for step_idx in range(spatial_steps):
        opt2.zero_grad(set_to_none=True)
        lat = torch.cat([style2.view(1, 20, 1, 1).expand(1, 20, 12, 12), noise16], dim=1)
        vals, _ = spatial_ranges_torch.decode(image_to_groups(m2(lat, cond32)[0]), roots_dev, bounds_dev, mask_dev, const_dev)
        cand = groups_to_image(vals)
        loss = local_ot_fn(cand, target, rng2)
        if step_idx % 100 == 0 or step_idx == spatial_steps - 1:
            curve2.append([step_idx, float(loss.detach())])
        loss.backward()
        opt2.step()
        sched2.step()
    with torch.no_grad():
        lat = torch.cat([style2.view(1, 20, 1, 1).expand(1, 20, 12, 12), noise16], dim=1)
        vals2, _ = spatial_ranges_torch.decode(image_to_groups(m2(lat, cond32)[0]), roots_dev, bounds_dev, mask_dev, const_dev)
        cand2 = groups_to_image(vals2)
    arms_report["arm2_single_tile_no_aligned_mse"], p2 = evaluate_candidate(
        cand2, target, source_stats, spatial_loss_fn, local_ot_fn,
        row["source_semantics"], owner, mask_dev, bounds_dev, mask_np, const_np, patch_seed, source_corduroy)
    arms_report["arm2_single_tile_no_aligned_mse"].update(
        spatial_floats=10240, steps=spatial_steps, loss_curve=curve2, seconds=time.monotonic() - t_arm)
    columns.append(("arm2", p2))
    del m2, opt2

    # --- ARM 3: Frozen root10 (10,240 floats) + 1px PCG3D, NO decode_head hard 4x4 RMS division ---
    t_arm = time.monotonic()
    torch.manual_seed(20261230 + owner)
    rng3 = np.random.default_rng(patch_seed + 3)
    m3 = Root10FinePCGDecoder().to(device)
    opt3 = torch.optim.Adam(m3.parameters(), lr=2e-3)
    sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=fast_steps, eta_min=1e-4)
    p10_target_box4 = F.avg_pool2d(physical10(target), 4, 4)
    ggx_target_box4 = F.avg_pool2d(ggx_target, 4, 4)
    curve3 = []
    for step_idx in range(fast_steps):
        opt3.zero_grad(set_to_none=True)
        cand = m3(root10_grid, pcg18, bounds_dev, mask_dev, const_dev)
        box_l1 = (F.avg_pool2d(physical10(cand), 4, 4) - p10_target_box4).abs().mean()
        ggx_c = six_light_ggx_render(cand)
        ggx_box_l1 = (F.avg_pool2d(ggx_c, 4, 4) - ggx_target_box4).abs().mean()
        ot_l = local_ot_fn(cand, target, rng3)
        loss = 4.0 * box_l1 + 2.0 * ggx_box_l1 + 1.0 * ot_l
        if step_idx % 200 == 0 or step_idx == fast_steps - 1:
            curve3.append([step_idx, float(loss.detach())])
        loss.backward()
        opt3.step()
        sched3.step()
    with torch.no_grad():
        cand3 = m3(root10_grid, pcg18, bounds_dev, mask_dev, const_dev)
    arms_report["arm3_root10_fine_pcg_no_hard_rms"], p3 = evaluate_candidate(
        cand3, target, source_stats, spatial_loss_fn, local_ot_fn,
        row["source_semantics"], owner, mask_dev, bounds_dev, mask_np, const_np, patch_seed, source_corduroy)
    arms_report["arm3_root10_fine_pcg_no_hard_rms"].update(
        spatial_floats=10240, decoder_params=sum(p.numel() for p in m3.parameters()),
        steps=fast_steps, loss_curve=curve3, seconds=time.monotonic() - t_arm)
    columns.append(("arm3", p3))
    del m3, opt3

    # --- ARM 4: End-to-End Coupled Multi-Scale Physical Latents (8,704 float-equiv < 10,240 root10!) ---
    t_arm = time.monotonic()
    torch.manual_seed(20261230 + owner)
    rng4 = np.random.default_rng(patch_seed + 4)
    active_mask = select_top_gradient_cells(target, top_k=168)
    m4 = CoupledMultiScaleField(active_mask).to(device)
    m4.init_from_source(target, bounds_dev)
    latent_params = [m4.z16, m4.z4, m4.z2_raw]
    decoder_params = [p for name, p in m4.named_parameters() if not name.startswith("z")]
    opt4 = torch.optim.Adam([{"params": latent_params, "lr": 1.5e-2},
                             {"params": decoder_params, "lr": 3e-3}])
    sched4 = torch.optim.lr_scheduler.CosineAnnealingLR(opt4, T_max=fast_steps, eta_min=2e-4)
    mask1 = m4.mask1  # 1.0 on active Z2 structural cells (16.4%), 0.0 on stationary interior (83.6%)
    curve4 = []
    for step_idx in range(fast_steps):
        opt4.zero_grad(set_to_none=True)
        cand = m4(pcg18, bounds_dev, mask_dev, const_dev)
        p10_c = physical10(cand)
        p10_t = physical10(target)
        ggx_c = six_light_ggx_render(cand)
        # Bandwidth-split loss:
        # 1) 1-px phase-locked L1 ONLY on active Z2 structural cells (16.4%)
        active_1px_l1 = ((p10_c - p10_t).abs() * mask1).sum() / (mask1.sum() * 10.0 + 1e-6)
        active_ggx_1px = ((ggx_c - ggx_target).abs() * mask1).sum() / (mask1.sum() * 18.0 + 1e-6)
        # 2) 4x4-box L1 across all cells (zero 1-px aligned MSE penalty on inactive stationary cells!)
        box4_l1 = (F.avg_pool2d(p10_c, 4, 4) - p10_target_box4).abs().mean()
        ggx_box4_l1 = (F.avg_pool2d(ggx_c, 4, 4) - ggx_target_box4).abs().mean()
        # 3) Local sharpened 4-scale Sinkhorn OT across whole tile
        ot_l = local_ot_fn(cand, target, rng4)
        loss = 3.0 * active_1px_l1 + 2.5 * active_ggx_1px + 3.0 * box4_l1 + 2.0 * ggx_box4_l1 + 0.6 * ot_l
        if step_idx % 200 == 0 or step_idx == fast_steps - 1:
            curve4.append([step_idx, float(loss.detach())])
        loss.backward()
        opt4.step()
        sched4.step()
    with torch.no_grad():
        cand4 = m4(pcg18, bounds_dev, mask_dev, const_dev)
    arms_report["arm4_e2e_coupled_multiscale_latents"], p4 = evaluate_candidate(
        cand4, target, source_stats, spatial_loss_fn, local_ot_fn,
        row["source_semantics"], owner, mask_dev, bounds_dev, mask_np, const_np, patch_seed, source_corduroy)
    arms_report["arm4_e2e_coupled_multiscale_latents"].update(
        **m4.latent_float_equivalents(), steps=fast_steps, loss_curve=curve4, seconds=time.monotonic() - t_arm)
    columns.append(("arm4", p4))
    del m4, opt4

    torch.cuda.synchronize()
    if time.monotonic() - started > max_seconds or rss_bytes() > 3 * GIB or torch.cuda.max_memory_reserved() > 2 * GIB:
        raise RuntimeError("Causal ablation resource bound exceeded")

    contact_path = output_dir / f"contact_owner_{owner:03d}.png"
    save_contact_sheet(contact_path, columns)
    return {
        "owner": owner,
        "material": row["material"],
        "tile_xy": row["tile_xy"],
        "source_sha": row["source_sha"],
        "source_fft_4px_peak_to_bg": source_corduroy,
        "source_interior_RGB_RMS_mean": float(np.mean(source_stats["boundaries"]["interior_RMS_physical10"][:3])),
        "source_mean_group_std_XYZ": source_stats["direct_native_XYZ"]["mean_group_std_XYZ"],
        "contact_sheet": reference(contact_path),
        "columns_order": ["source", "arm0_frozen_step_8192", "arm1_single_tile_same_loss",
                          "arm2_single_tile_no_aligned_mse", "arm3_root10_fine_pcg_no_hard_rms",
                          "arm4_e2e_coupled_multiscale_latents"],
        "rows_order": ["albedo_srgb", "tangent_normal_xyz", "ggx_oblique_45deg", "ggx_grazing_80deg"],
        "arms": arms_report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owners", type=int, nargs="+", default=[215, 5])
    parser.add_argument("--spatial-steps", type=int, default=350)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=WORK / "spatial_causal_ablation_v1")
    args = parser.parse_args()
    if not 0 < args.seconds <= 300 or not 10 <= args.steps <= 2000 or not 10 <= args.spatial_steps <= 2000:
        raise ValueError("Causal ablation time/steps outside registered bounds")

    output = args.output.resolve()
    output.relative_to(TMP_GPU_PROBES_DIR.resolve())
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < 40 * GIB:
        raise RuntimeError("Free disk below 40GiB reserve")

    selection_path = WORK / "g_source_diagnostic_v2/selection.json"
    native_path = WORK / "g_data_full_v1/manifest.json"
    conditions_path = WORK / "spatial_conditions_v1/bundle/manifest.json"
    scale_path = WORK / "field_source_scale_v2/manifest.json"
    ckpt_path = WORK / "spatial_training_v1/frozen_step_8192.pt"

    for p, expected_sha in ((selection_path, SELECTION_SHA), (native_path, NATIVE_SHA),
                            (conditions_path, CONDITIONS_SHA), (scale_path, SCALE_SHA),
                            (ckpt_path, FINAL_SHA)):
        if reference(p)["sha256"] != expected_sha:
            raise ValueError(f"Frozen input identity mismatch: {p}")

    protocol_blob = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"],
                                            cwd=REPO_ROOT, timeout=15)
    selected_map = {r["owner"]: r for r in json.loads(selection_path.read_bytes())["owners"]}
    native_manifest = json.loads(native_path.read_bytes())
    cache_map = {r["owner"]: r for r in native_manifest["cache_owners"]}
    state8192 = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    started = time.monotonic()
    configure()
    results = {}
    with writer_lock(output), gpu_lock("oegproc-spatial-causal-ablation", timeout_sec=15):
        free, total = torch.cuda.mem_get_info()
        if free < 2 * GIB:
            raise RuntimeError("GPU free memory below 2GiB")
        torch.cuda.set_per_process_memory_fraction(min(2 * GIB / total, 1.0))
        torch.cuda.reset_peak_memory_stats()
        spatial_loss_fn = SpatialSourceLoss(scale_path).cuda().eval()
        with closing(Reader(conditions_path, verify_files=False)) as paid_reader:
            for owner in args.owners:
                if owner not in selected_map:
                    raise ValueError(f"Owner {owner} not in fixed 57-owner selection")
                owner_json = output / f"ablation_owner_{owner:03d}.json"
                if args.resume and owner_json.exists():
                    results[str(owner)] = json.loads(owner_json.read_bytes())
                    continue
                res = run_owner_ablation(owner, selected_map[owner], state8192, paid_reader,
                                         cache_map[owner], spatial_loss_fn, args.spatial_steps,
                                         args.steps, output, started, args.seconds)
                json_write(owner_json, res)
                results[str(owner)] = res

        artifact_b = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
        if artifact_b > 32 * 2**20:
            raise RuntimeError("Causal ablation output exceeded 32MiB")
        summary = {
            "status": "COMPLETE",
            "protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol_blob).hexdigest()},
            "code": reference(__file__),
            "checkpoint": reference(ckpt_path),
            "selection": reference(selection_path),
            "spatial_steps": args.spatial_steps,
            "fast_steps": args.steps,
            "owners": results,
            "resources": {
                "elapsed_s": time.monotonic() - started,
                "RSS_B": rss_bytes(),
                "GPU_peak_allocated_B": int(torch.cuda.max_memory_allocated()),
                "GPU_peak_reserved_B": int(torch.cuda.max_memory_reserved()),
                "output_B": artifact_b,
                "free_disk_B": shutil.disk_usage(output).free,
            },
            "scope": "Controlled 5-arm source-tile causal ablation isolating under-solving, aligned-MSE smoothing, decode_head 4x4 RMS amplification, and root10 non-optimized box reduction vs end-to-end coupled multi-scale latents. Zero private views accessed."
        }
        json_write(output / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "resources": summary["resources"],
                      "summary": reference(output / "summary.json")}))


if __name__ == "__main__":
    main()
