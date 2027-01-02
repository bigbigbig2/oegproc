"""PyTorch SC-VRP shared FP16-exact coupled AdaLN/micro-height decoder, latents, and physical loss.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Faithfully reuses:
  - GenCodec/PULSE (open_source_refs/GenCodec/PULSE, MIT): DCB (0-norm, HardGELU), AdaLNRenderer (PixelShuffle(4),
    LeakyHardSigmoid), and SOAP optimizer (codec/optim/soap.py).
  - AFNTC (scripts/research/k2_scene_capacity/upstream/afntc_codec.py): direct_skip, FP16 weight QAT, noise-to-STE QAT.
  - PCG3D (scripts/research/k2_scene_capacity/stable_noise.py): exact 2K/4K integer-periodic hash on rotated Q4 lattices.
  - GeomLoss 0.2.6 (MIT): local-std normalized 4-scale debiased Sinkhorn OT (blur=0.025).
Zero private evaluation views, trajectories, Judges, or DISTS are imported or called.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from geomloss import SamplesLoss

from sc_vrp_numpy import (
    FINE_CHANNELS,
    MASK32,
    MESO_CHANNELS,
    PYR14_CHANNELS,
    ROTATED_PCG_OCTAVES,
    Y4_CHANNELS,
    Z4_V3_CHANNELS,
    Z8_V3_CHANNELS,
    Z16_CHANNELS,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PULSE_ROOT = ROOT / "open_source_refs/GenCodec/PULSE"


def load_pulse_soap_class():
    """Load mature MIT SOAP optimizer directly from open_source_refs/GenCodec/PULSE/codec/optim/soap.py."""
    soap_path = (PULSE_ROOT / "codec/optim/soap.py").resolve()
    if not soap_path.is_file():
        raise FileNotFoundError(f"Missing upstream PULSE SOAP optimizer: {soap_path}")
    spec = importlib.util.spec_from_file_location("pulse_soap", soap_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load PULSE SOAP module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SOAP


# ---------------------------------------------------------------------------
# 1. PULSE Deployment-Friendly LeakyHardSigmoid & HardGELU (Exact WGSL/FP16 Mirrors)
# ---------------------------------------------------------------------------

class _LeakyHardSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.clamp(x + 0.5, 0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        in_lin = (x > -0.5) & (x < 0.5)
        slope = torch.where(in_lin, torch.ones_like(grad_out), torch.full_like(grad_out, 0.002))
        return grad_out * slope


class _HardGELUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        gate = torch.clamp(0.30 * x + 0.5, 0.0, 1.0)
        return x * gate

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        aff = 0.30 * x + 0.5
        gate = torch.clamp(aff, 0.0, 1.0)
        dgate = torch.where((aff > 0.0) & (aff < 1.0), torch.full_like(x, 0.30), torch.full_like(x, 0.001))
        return grad_out * (gate + x * dgate)


def leaky_hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return _LeakyHardSigmoidFn.apply(x)


def hard_gelu(x: torch.Tensor) -> torch.Tensor:
    return _HardGELUFn.apply(x)


def srgb_to_linear_torch(srgb: torch.Tensor) -> torch.Tensor:
    x = srgb.clamp(0.0, 1.0)
    low = x / 12.92
    high = torch.pow(((x + 0.055) / 1.055).clamp_min(1e-8), 2.4)
    return torch.where(x <= 0.04045, low, high)


def linear_to_srgb_torch(lin: torch.Tensor) -> torch.Tensor:
    x = lin.clamp(0.0, 1.0)
    low = 12.92 * x
    high = 1.055 * torch.pow(x.clamp_min(0.0031308), 1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high)


@torch.no_grad()
def inpaint_mask_foreground_u16(
    tex_u16_hwc: np.ndarray,
    alpha_cutoff: float = 0.5,
    device: torch.device | str = "cpu",
    iters: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude visible foreground (Aux >= cutoff) channels 0..7 smoothly 18px into transparent background.

    Eliminates dummy-background albedo/normal cliffs across narrow MASK bars/leaves while returning the
    exact 1-bit uint8 silhouette plane bmask_hw = (Aux >= alpha_cutoff) with 0 bit loss.
    Tiled at 512x512 with 24px circular halo (>= 18px exact causal radius) using < 16 MiB VRAM.
    """
    h, w, _ = tex_u16_hwc.shape
    cut_u16 = int(math.ceil(float(alpha_cutoff) * 65535.0 - 1e-6))
    bmask_hw = (tex_u16_hwc[:, :, 8] >= cut_u16).astype(np.uint8)
    if np.all(bmask_hw != 0) or not np.any(bmask_hw != 0):
        return tex_u16_hwc.copy(), bmask_hw

    out_u16 = tex_u16_hwc.copy()
    dev = torch.device(device)
    k3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32, device=dev) / 16.0
    k3_8 = k3.view(1, 1, 3, 3).expand(8, 1, 3, 3).contiguous()
    k3_1 = k3.view(1, 1, 3, 3).contiguous()
    pad = 24

    for y0 in range(0, h, 512):
        sh = min(512, h - y0)
        ys = np.arange(y0 - pad, y0 + sh + pad) % h
        for x0 in range(0, w, 512):
            sw = min(512, w - x0)
            xs = np.arange(x0 - pad, x0 + sw + pad) % w
            m_tile = bmask_hw[ys[:, None], xs[None, :]]
            if np.all(m_tile != 0) or not np.any(m_tile != 0):
                continue
            sub8 = tex_u16_hwc[ys[:, None], xs[None, :], :8].astype(np.float32) * np.float32(1.0 / 65535.0)
            cur = torch.from_numpy(sub8.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            known = torch.from_numpy(m_tile.astype(np.float32)).view(1, 1, sh + 2 * pad, sw + 2 * pad).to(dev)
            orig_fg = cur * known
            w_cur = known
            val_cur = orig_fg
            for _ in range(iters):
                num = F.conv2d(F.pad(val_cur, (1, 1, 1, 1), mode="replicate"), k3_8, groups=8)
                den = F.conv2d(F.pad(w_cur, (1, 1, 1, 1), mode="replicate"), k3_1)
                grown = (den > 1e-5).float()
                avg_val = num / den.clamp_min(1e-5)
                val_cur = torch.where(known > 0.5, orig_fg, avg_val * grown)
                w_cur = torch.maximum(known, grown)
            crop = val_cur[0, :, pad:pad + sh, pad:pad + sw].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
            out_u16[y0:y0 + sh, x0:x0 + sw, :8] = np.clip(
                np.floor(crop * np.float32(65535.0) + np.float32(0.5)), 0.0, 65535.0
            ).astype(np.uint16)
    return out_u16, bmask_hw


# ---------------------------------------------------------------------------
# 2. Bit-Exact GPU Rotated Integer-Periodic PCG3D Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_rotated_pcg_batch_torch(
    native_shapes_hw: list[tuple[int, int]],
    x0_list: list[int],
    y0_list: list[int],
    width: int,
    height: int,
    seeds_list: list[list[int]],
    device: torch.device,
) -> torch.Tensor:
    """Bit-exact batch GPU version of sc_vrp_numpy.evaluate_rotated_pcg_window.

    Returns (B, 12, height, width) float32 with 0-ULP match against CPU NumPy.
    """
    bsz = len(x0_list)
    dx = torch.arange(width, dtype=torch.int64, device=device).view(1, 1, width)
    dy = torch.arange(height, dtype=torch.int64, device=device).view(1, height, 1)

    w_t = torch.tensor([s[1] for s in native_shapes_hw], dtype=torch.int64, device=device).view(bsz, 1, 1)
    h_t = torch.tensor([s[0] for s in native_shapes_hw], dtype=torch.int64, device=device).view(bsz, 1, 1)
    x0_t = torch.tensor(x0_list, dtype=torch.int64, device=device).view(bsz, 1, 1)
    y0_t = torch.tensor(y0_list, dtype=torch.int64, device=device).view(bsz, 1, 1)

    xs = torch.remainder(x0_t + dx, w_t)
    ys = torch.remainder(y0_t + dy, h_t)
    p2x = 2 * xs + 1 - w_t
    p2y = 2 * ys + 1 - h_t
    sx_scale = torch.div(w_t, 2048, rounding_mode="floor")
    sy_scale = torch.div(h_t, 2048, rounding_mode="floor")

    def mul32(left: torch.Tensor, right: int | torch.Tensor) -> torch.Tensor:
        return ((left & 65535) * right + ((((left >> 16) * right) & 65535) << 16)) & MASK32

    def pcg3d_batch(rx: torch.Tensor, ry: torch.Tensor, seed_vec: torch.Tensor) -> torch.Tensor:
        v0 = rx & MASK32
        v1 = ry & MASK32
        v2 = seed_vec.expand_as(v0) & MASK32
        v0 = (mul32(v0, 1664525) + 1013904223) & MASK32
        v1 = (mul32(v1, 1664525) + 1013904223) & MASK32
        v2 = (mul32(v2, 1664525) + 1013904223) & MASK32
        for phase in range(2):
            v0 = (v0 + mul32(v1, v2)) & MASK32
            v1 = (v1 + mul32(v2, v0)) & MASK32
            v2 = (v2 + mul32(v0, v1)) & MASK32
            if phase == 0:
                v0 = v0 ^ (v0 >> 16)
                v1 = v1 ^ (v1 >> 16)
                v2 = v2 ^ (v2 >> 16)
        return v0 >> 16

    out_chans: list[torch.Tensor] = []
    for idx, (octave, (b00, b01, b10, b11)) in enumerate(ROTATED_PCG_OCTAVES):
        seed_vec = torch.tensor([int(s[idx]) & MASK32 for s in seeds_list], dtype=torch.int64, device=device).view(bsz, 1, 1)
        shift = 1 << octave
        num0 = (b00 * p2x + b01 * p2y) * shift
        num1 = (b10 * p2x + b11 * p2y) * shift

        a = (b00 * sx_scale) * shift
        h = (b01 * sy_scale) * shift
        j = (b10 * sx_scale) * shift
        d = (b11 * sy_scale) * shift
        det = a * d - h * j

        low0 = torch.div(num0 - 2048, 4096, rounding_mode="floor")
        low1 = torch.div(num1 - 2048, 4096, rounding_mode="floor")
        fx = num0 - 2048 - low0 * 4096
        fy = num1 - 2048 - low1 * 4096

        def corner(k0: torch.Tensor, k1: torch.Tensor) -> torch.Tensor:
            q0 = torch.div(d * k0 - h * k1, det, rounding_mode="floor")
            q1 = torch.div(a * k1 - j * k0, det, rounding_mode="floor")
            r0 = k0 - (a * q0 + h * q1)
            r1 = k1 - (j * q0 + d * q1)
            return pcg3d_batch(r0, r1, seed_vec)

        v00 = corner(low0, low1)
        v10 = corner(low0 + 1, low1)
        v01 = corner(low0, low1 + 1)
        v11 = corner(low0 + 1, low1 + 1)

        top = (v00 * (4096 - fx) + v10 * fx + 2048) >> 12
        bot = (v01 * (4096 - fx) + v11 * fx + 2048) >> 12
        bilin = (top * (4096 - fy) + bot * fy + 2048) >> 12

        dn0 = (v10 - v00) * (4096 - fy) + (v11 - v01) * fy
        dn1 = (v01 - v00) * (4096 - fx) + (v11 - v10) * fx
        dg0 = torch.sign(dn0) * torch.div(torch.abs(dn0) + 2048, 4096, rounding_mode="floor")
        dg1 = torch.sign(dn1) * torch.div(torch.abs(dn1) + 2048, 4096, rounding_mode="floor")

        nat0 = ((dg0 * b00 + dg1 * b10).to(torch.float32) * float(2**-20)).clamp(-1.0, 1.0)
        nat1 = ((dg0 * b01 + dg1 * b11).to(torch.float32) * float(2**-20)).clamp(-1.0, 1.0)
        centered = (2 * bilin - 65536).to(torch.float32) * float(2**-16)
        out_chans.extend((centered, nat0, nat1))

    return torch.stack(out_chans, dim=1)


# ---------------------------------------------------------------------------
# 3. FP16-Shadow Shared Decoder (Exact Match to sc_vrp_numpy.forward_window_numpy)
# ---------------------------------------------------------------------------

def _fp16_ste(param: torch.Tensor, use_fp16: bool = True) -> torch.Tensor:
    if not use_fp16:
        return param
    q = param.detach().to(torch.float16).to(torch.float32)
    return param + (q - param).detach()


DECODER_PRESETS: dict[str, tuple[int, int, int, int]] = {
    "standard": (64, 32, 16, 32),  # ~73.6k params = 147.3 KB FP16 (0.00112 bpp whole Bistro)
    "compact": (48, 24, 12, 24),   # ~41.7k params = 83.4 KB FP16  (0.00063 bpp whole Bistro)
    "micro": (32, 16, 8, 16),      # ~19.1k params = 38.2 KB FP16  (0.00029 bpp whole Bistro)
}


def decoder_dims_from_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[int, int, int, int, int, bool, bool]:
    body_ch = int(state_dict["up0.weight"].shape[0])
    in_ch = int(state_dict["up0.weight"].shape[1])
    render_ch = int(state_dict["ren_input_proj.weight"].shape[0])
    bottleneck_ch = int(state_dict["ren_input_proj.weight"].shape[1])
    fine_ch = int(state_dict["fine_in.weight"].shape[0])
    waffle_free = (int(state_dict["ren_condition_proj.weight"].shape[0]) == render_ch)
    ycocg_skip = (float(state_dict["direct_skip.weight"][3, 1, 0, 0].item()) > 0.5)
    return body_ch, render_ch, bottleneck_ch, fine_ch, in_ch, waffle_free, ycocg_skip


class SCVRPSharedDecoder(nn.Module):
    """Zero-BatchNorm, padding=0 finite-support (6px <= 8px moat), <=150 KiB FP16 scene-shared decoder."""

    def __init__(
        self,
        body_ch: int = 64,
        render_ch: int = 32,
        bottleneck_ch: int = 16,
        fine_ch: int = 32,
        in_ch: int = Y4_CHANNELS + Z16_CHANNELS,
        waffle_free: bool = False,
        ycocg_skip: bool = False,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.is_v3 = (self.in_ch == PYR14_CHANNELS)
        self.is_v4 = bool(self.is_v3 and waffle_free)
        self.ycocg_skip = bool(ycocg_skip)
        lat_up_in = Z4_V3_CHANNELS if self.is_v4 else ((Z4_V3_CHANNELS + Z8_V3_CHANNELS) if self.is_v3 else Y4_CHANNELS)
        self.up0 = nn.Conv2d(self.in_ch, body_ch, 1, bias=True)

        # PULSE DCB (padding=0 on 3x3 depthwise conv2, mlp_ratio=2.0, zero RMSNorm/BatchNorm)
        self.dcb_conv1 = nn.Conv2d(body_ch, body_ch, 1, bias=True)
        self.dcb_conv2 = nn.Conv2d(body_ch, body_ch, 3, padding=0, groups=body_ch, bias=True)
        self.dcb_conv3 = nn.Conv2d(body_ch, body_ch, 1, bias=True)
        self.dcb_conv4 = nn.Conv2d(body_ch, body_ch * 2, 1, bias=True)
        self.dcb_conv5 = nn.Conv2d(body_ch * 2, body_ch, 1, bias=True)

        # PULSE AdaLNRenderer (waffle_free v4 uses dyadic /4->/1 bilinear cond + zero-bias Z4 contour PixelShuffle)
        self.ren_latent_upsample = nn.Conv2d(lat_up_in, bottleneck_ch * 16, 1, bias=(not self.is_v4))
        self.ren_input_proj = nn.Conv2d(bottleneck_ch, render_ch, 1, bias=False)
        if self.is_v4:
            self.register_buffer("ren_position_bias", torch.zeros(1, 1, 1, 1))
            self.ren_condition_proj = nn.Conv2d(body_ch, render_ch, 1, bias=True)
        else:
            self.ren_position_bias = nn.Parameter(torch.zeros(1, render_ch, 4, 4))
            self.ren_condition_proj = nn.Conv2d(body_ch, 16 * render_ch, 1, bias=True)
        self.ren_adaln = nn.Conv2d(render_ch, 3 * render_ch, 1, bias=True)
        self.ren_mlp0 = nn.Conv2d(render_ch, render_ch, 1, bias=True)
        self.ren_mlp2 = nn.Conv2d(render_ch, render_ch, 1, bias=True)

        # Rotated PCG3D spatial gate + native 1-px valid 3x3 coupled head
        self.pcg_gate = nn.Conv2d(render_ch, 12, 1, bias=True)
        self.fine_in = nn.Conv2d(render_ch + 12, fine_ch, 1, bias=True)
        self.fine_dw = nn.Conv2d(fine_ch, fine_ch, 3, padding=0, groups=fine_ch, bias=True)
        self.head = nn.Conv2d(fine_ch, 10, 1, bias=True)
        self.direct_skip = nn.Conv2d(MESO_CHANNELS, 10, 1, bias=False)

        self._init_clean_step0()

    def _init_clean_step0(self) -> None:
        if self.is_v3:
            # Small nonzero head init ensures immediate Step-0 gradient flow into Z8, Z4, and PCG3D gate!
            nn.init.normal_(self.head.weight, mean=0.0, std=0.015)
            nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.pcg_gate.weight)
            nn.init.constant_(self.pcg_gate.bias, 0.0)
        else:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            nn.init.zeros_(self.pcg_gate.weight)
            nn.init.constant_(self.pcg_gate.bias, -0.25)

        # Exact semantic mapping from meso8 [R(0), G(1), B(2), sx(3), sy(4), Rough(5), Metal(6), Aux(7)]
        # to raw10 [dh(0), sx(1), sy(2), R(3), G(4), B(5), AO(6), Rough(7), Metal(8), Aux(9)]
        with torch.no_grad():
            self.direct_skip.weight.zero_()
            self.direct_skip.weight[1, 3, 0, 0] = 1.0  # sx
            self.direct_skip.weight[2, 4, 0, 0] = 1.0  # sy
            if self.ycocg_skip:
                # Exact FP16-lossless orthogonal YCoCg -> RGB inverse:
                # R = Y + Co - Cg, G = Y + Cg, B = Y - Co - Cg (guarantees Co=Cg=0 => exact neutral gray R===G===B)
                self.direct_skip.weight[3, 0, 0, 0] = 1.0
                self.direct_skip.weight[3, 1, 0, 0] = 1.0
                self.direct_skip.weight[3, 2, 0, 0] = -1.0
                self.direct_skip.weight[4, 0, 0, 0] = 1.0
                self.direct_skip.weight[4, 2, 0, 0] = 1.0
                self.direct_skip.weight[5, 0, 0, 0] = 1.0
                self.direct_skip.weight[5, 1, 0, 0] = -1.0
                self.direct_skip.weight[5, 2, 0, 0] = -1.0
            else:
                self.direct_skip.weight[3, 0, 0, 0] = 1.0  # R
                self.direct_skip.weight[4, 1, 0, 0] = 1.0  # G
                self.direct_skip.weight[5, 2, 0, 0] = 1.0  # B
            self.direct_skip.weight[7, 5, 0, 0] = 1.0  # Rough
            self.direct_skip.weight[8, 6, 0, 0] = 1.0  # Metal
            self.direct_skip.weight[9, 7, 0, 0] = 1.0  # Aux (masked out by const_mask9[8] on OPAQUE)
        if self.ycocg_skip:
            self.direct_skip.weight.requires_grad_(False)

    def ordered_tensor_map(self) -> list[tuple[str, torch.Tensor]]:
        items: list[tuple[str, torch.Tensor]] = [
            ("up0.weight", self.up0.weight), ("up0.bias", self.up0.bias),
            ("dcb.conv1.weight", self.dcb_conv1.weight), ("dcb.conv1.bias", self.dcb_conv1.bias),
            ("dcb.conv2.weight", self.dcb_conv2.weight), ("dcb.conv2.bias", self.dcb_conv2.bias),
            ("dcb.conv3.weight", self.dcb_conv3.weight), ("dcb.conv3.bias", self.dcb_conv3.bias),
            ("dcb.conv4.weight", self.dcb_conv4.weight), ("dcb.conv4.bias", self.dcb_conv4.bias),
            ("dcb.conv5.weight", self.dcb_conv5.weight), ("dcb.conv5.bias", self.dcb_conv5.bias),
            ("renderer.latent_upsample.weight", self.ren_latent_upsample.weight),
        ]
        if self.ren_latent_upsample.bias is not None:
            items.append(("renderer.latent_upsample.bias", self.ren_latent_upsample.bias))
        items.append(("renderer.input_proj.weight", self.ren_input_proj.weight))
        if not self.is_v4:
            items.append(("renderer.position_bias", self.ren_position_bias))
        items.extend([
            ("renderer.condition_proj.weight", self.ren_condition_proj.weight),
            ("renderer.condition_proj.bias", self.ren_condition_proj.bias),
            ("renderer.adaln.weight", self.ren_adaln.weight), ("renderer.adaln.bias", self.ren_adaln.bias),
            ("renderer.mlp0.weight", self.ren_mlp0.weight), ("renderer.mlp0.bias", self.ren_mlp0.bias),
            ("renderer.mlp2.weight", self.ren_mlp2.weight), ("renderer.mlp2.bias", self.ren_mlp2.bias),
            ("pcg_gate.weight", self.pcg_gate.weight), ("pcg_gate.bias", self.pcg_gate.bias),
            ("fine_in.weight", self.fine_in.weight), ("fine_in.bias", self.fine_in.bias),
            ("fine_dw.weight", self.fine_dw.weight), ("fine_dw.bias", self.fine_dw.bias),
            ("head.weight", self.head.weight), ("head.bias", self.head.bias),
            ("direct_skip.weight", self.direct_skip.weight),
        ])
        return items

    @torch.no_grad()
    def clamp_head_row_norms_(self, max_norm: float = 2.2) -> None:
        rn = self.head.weight.data.flatten(1).norm(dim=1, keepdim=True)
        sc = (float(max_norm) / rn.clamp_min(float(max_norm))).view(-1, 1, 1, 1)
        self.head.weight.data.mul_(sc)

    @torch.no_grad()
    def snap_weights_to_fp16_(self) -> None:
        self.clamp_head_row_norms_(2.2)
        for _, p in self.ordered_tensor_map():
            p.copy_(p.to(torch.float16).to(torch.float32))

    def export_fp16_bytes(self) -> tuple[dict[str, Any], bytes]:
        tensors_meta = []
        chunks = []
        for name, p in self.ordered_tensor_map():
            arr16 = np.ascontiguousarray(p.detach().cpu().numpy().astype("<f2"))
            raw = arr16.tobytes()
            tensors_meta.append({"name": name, "shape": list(p.shape), "dtype": "fp16", "nbytes": len(raw)})
            chunks.append(raw)
        spec = {
            "format": "OEG_SC_VRP_SHARED_DECODER_FP16_V1",
            "param_count": sum(int(p.numel()) for _, p in self.ordered_tensor_map()),
            "total_fp16_bytes": sum(len(c) for c in chunks),
            "tensors": tensors_meta,
        }
        return spec, b"".join(chunks)

    def forward_raw10(
        self,
        feat24_win: torch.Tensor,
        pcg12_280: torch.Tensor,
        *,
        pcg_scales_b4: torch.Tensor | None = None,
        fp16_ste: bool = True,
        z16_interp: str = "nearest",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute exact padding=0 synthesis returning (core10 [B,10,H,W], gx [B,1,H,W], gy [B,1,H,W])."""
        def c1(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
            w = _fp16_ste(conv.weight, fp16_ste)
            b = _fp16_ste(conv.bias, fp16_ste) if conv.bias is not None else None
            return F.conv2d(x, w, b)

        def dw3(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
            w = _fp16_ste(conv.weight, fp16_ste)
            b = _fp16_ste(conv.bias, fp16_ste) if conv.bias is not None else None
            return F.conv2d(x, w, b, padding=0, groups=conv.groups)

        h4 = feat24_win.shape[2] - 4
        w4 = feat24_win.shape[3] - 4
        h_out, w_out = h4 * 4, w4 * 4

        if self.is_v4:
            dev = feat24_win.device
            z4_center = feat24_win[:, :Z4_V3_CHANNELS, 1:-1, 1:-1]
            b0 = c1(feat24_win, self.up0)
            d1 = c1(b0, self.dcb_conv1)
            d2 = hard_gelu(dw3(d1, self.dcb_conv2))
            d3 = c1(d2, self.dcb_conv3)
            body = b0[:, :, 1:-1, 1:-1] + d3
            ffn = c1(hard_gelu(c1(body, self.dcb_conv4)), self.dcb_conv5)
            body = body + ffn

            cond_4 = c1(body, self.ren_condition_proj)
            uy_c = torch.arange(2, h_out + 6, dtype=torch.int64, device=dev)
            ux_c = torch.arange(2, w_out + 6, dtype=torch.int64, device=dev)
            nyc = 2 * uy_c - 3
            cy0 = torch.div(nyc, 8, rounding_mode="floor")
            cy1 = cy0 + 1
            cwy1 = torch.remainder(nyc, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            cwy0 = 1.0 - cwy1
            nxc = 2 * ux_c - 3
            cx0 = torch.div(nxc, 8, rounding_mode="floor")
            cx1 = cx0 + 1
            cwx1 = torch.remainder(nxc, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            cwx0 = 1.0 - cwx1
            c00 = cond_4[:, :, cy0][:, :, :, cx0]
            c01 = cond_4[:, :, cy0][:, :, :, cx1]
            c10 = cond_4[:, :, cy1][:, :, :, cx0]
            c11 = cond_4[:, :, cy1][:, :, :, cx1]
            cond = (c00 * cwx0 + c01 * cwx1) * cwy0 + (c10 * cwx0 + c11 * cwx1) * cwy1

            lat_up_full = F.pixel_shuffle(c1(z4_center, self.ren_latent_upsample), 4)
            x = c1(lat_up_full[:, :, 2:-2, 2:-2], self.ren_input_proj)

            shift, scale, gate = c1(F.silu(cond), self.ren_adaln).chunk(3, dim=1)
            res = x * leaky_hard_sigmoid(scale) + shift
            mlp_out = c1(F.silu(c1(res, self.ren_mlp0)), self.ren_mlp2)
            x = x + leaky_hard_sigmoid(gate) * mlp_out

            pcg_sub = pcg12_280[:, :, 2:-2, 2:-2]
            if pcg_scales_b4 is not None:
                s12 = _fp16_ste(pcg_scales_b4.clamp(0.0, 2.0), fp16_ste).repeat_interleave(3, dim=1).unsqueeze(-1).unsqueeze(-1)
                pcg_sub = pcg_sub * s12
            gated_pcg = leaky_hard_sigmoid(c1(cond, self.pcg_gate)) * pcg_sub

            f_in = c1(torch.cat((x, gated_pcg), dim=1), self.fine_in)
            f_dw = hard_gelu(dw3(f_in, self.fine_dw))
            f_feat = f_in[:, :, 1:-1, 1:-1] + f_dw

            meso8_full = feat24_win[:, (Z4_V3_CHANNELS + Z8_V3_CHANNELS):]
            uy_m = torch.arange(7, h_out + 9, dtype=torch.int64, device=dev)
            ux_m = torch.arange(7, w_out + 9, dtype=torch.int64, device=dev)
            nym = 2 * uy_m - 3
            jy0 = torch.div(nym, 8, rounding_mode="floor")
            jy1 = jy0 + 1
            mwy1 = torch.remainder(nym, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            mwy0 = 1.0 - mwy1
            nxm = 2 * ux_m - 3
            jx0 = torch.div(nxm, 8, rounding_mode="floor")
            jx1 = jx0 + 1
            mwx1 = torch.remainder(nxm, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            mwx0 = 1.0 - mwx1
            m00 = meso8_full[:, :, jy0][:, :, :, jx0]
            m01 = meso8_full[:, :, jy0][:, :, :, jx1]
            m10 = meso8_full[:, :, jy1][:, :, :, jx0]
            m11 = meso8_full[:, :, jy1][:, :, :, jx1]
            meso8_1 = (m00 * mwx0 + m01 * mwx1) * mwy0 + (m10 * mwx0 + m11 * mwx1) * mwy1

            raw10 = c1(f_feat, self.head) + c1(meso8_1, self.direct_skip)
            dh = raw10[:, 0:1]
            gx = 0.5 * (dh[:, :, 1:-1, 2:] - dh[:, :, 1:-1, :-2])
            gy = 0.5 * (dh[:, :, 2:, 1:-1] - dh[:, :, :-2, 1:-1])
            core = raw10[:, :, 1:-1, 1:-1]
            return core, gx, gy

        if self.is_v3:
            y4_center = feat24_win[:, :(Z4_V3_CHANNELS + Z8_V3_CHANNELS), 1:-1, 1:-1]
            z16_center = feat24_win[:, (Z4_V3_CHANNELS + Z8_V3_CHANNELS):, 1:-1, 1:-1]
        else:
            y4_center = feat24_win[:, :Y4_CHANNELS, 1:-1, 1:-1]
            z16_center = feat24_win[:, Y4_CHANNELS:, 1:-1, 1:-1]

        b0 = c1(feat24_win, self.up0)
        d1 = c1(b0, self.dcb_conv1)
        d2 = hard_gelu(dw3(d1, self.dcb_conv2))
        d3 = c1(d2, self.dcb_conv3)
        body = b0[:, :, 1:-1, 1:-1] + d3
        ffn = c1(hard_gelu(c1(body, self.dcb_conv4)), self.dcb_conv5)
        body = body + ffn

        lat_up = F.pixel_shuffle(c1(y4_center, self.ren_latent_upsample), 4)
        x = c1(lat_up, self.ren_input_proj)
        pb = _fp16_ste(self.ren_position_bias, fp16_ste).repeat(1, 1, h4 + 2, w4 + 2)
        x = x + pb

        cond = F.pixel_shuffle(c1(body, self.ren_condition_proj), 4)
        shift, scale, gate = c1(F.silu(cond), self.ren_adaln).chunk(3, dim=1)
        res = x * leaky_hard_sigmoid(scale) + shift
        mlp_out = c1(F.silu(c1(res, self.ren_mlp0)), self.ren_mlp2)
        x = x + leaky_hard_sigmoid(gate) * mlp_out

        if pcg_scales_b4 is not None:
            s12 = _fp16_ste(pcg_scales_b4.clamp(0.0, 2.0), fp16_ste).repeat_interleave(3, dim=1).unsqueeze(-1).unsqueeze(-1)
            pcg_eff = pcg12_280 * s12
        else:
            pcg_eff = pcg12_280
        gated_pcg = leaky_hard_sigmoid(c1(cond, self.pcg_gate)) * pcg_eff
        f_in = c1(torch.cat((x, gated_pcg), dim=1), self.fine_in)
        f_dw = hard_gelu(dw3(f_in, self.fine_dw))
        f_feat = f_in[:, :, 1:-1, 1:-1] + f_dw

        if self.is_v3 or z16_interp == "bilinear":
            if self.is_v3:
                meso8_full = feat24_win[:, (Z4_V3_CHANNELS + Z8_V3_CHANNELS):]
            else:
                meso8_full = feat24_win[:, Y4_CHANNELS:] + feat24_win[:, :MESO_CHANNELS]
            dev = feat24_win.device
            uy_px = torch.arange(5, h_out + 11, dtype=torch.int64, device=dev)
            ux_px = torch.arange(5, w_out + 11, dtype=torch.int64, device=dev)
            ny_m = 2 * uy_px - 3
            jy0 = torch.div(ny_m, 8, rounding_mode="floor")
            jy1 = jy0 + 1
            mwy1 = torch.remainder(ny_m, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            mwy0 = 1.0 - mwy1

            nx_m = 2 * ux_px - 3
            jx0 = torch.div(nx_m, 8, rounding_mode="floor")
            jx1 = jx0 + 1
            mwx1 = torch.remainder(nx_m, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            mwx0 = 1.0 - mwx1

            m00 = meso8_full[:, :, jy0][:, :, :, jx0]
            m01 = meso8_full[:, :, jy0][:, :, :, jx1]
            m10 = meso8_full[:, :, jy1][:, :, :, jx0]
            m11 = meso8_full[:, :, jy1][:, :, :, jx1]
            mtop = m00 * mwx0 + m01 * mwx1
            mbot = m10 * mwx0 + m11 * mwx1
            meso8_1 = mtop * mwy0 + mbot * mwy1
        else:
            meso8_4 = z16_center + y4_center[:, :MESO_CHANNELS]
            meso8_1 = meso8_4.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)[:, :, 1:-1, 1:-1]
        raw10 = c1(f_feat, self.head) + c1(meso8_1, self.direct_skip)

        dh = raw10[:, 0:1]
        grad_dh_x = 0.5 * (dh[:, :, 1:-1, 2:] - dh[:, :, 1:-1, :-2])
        grad_dh_y = 0.5 * (dh[:, :, 2:, 1:-1] - dh[:, :, :-2, 1:-1])
        gx = grad_dh_x[:, :, 2:-2, 2:-2]
        gy = grad_dh_y[:, :, 2:-2, 2:-2]
        core = raw10[:, :, 3:-3, 3:-3]
        return core, gx, gy

    def decode_unorm9(
        self,
        feat24_win: torch.Tensor,
        pcg12_280: torch.Tensor,
        lo7_b7: torch.Tensor,
        hi7_b7: torch.Tensor,
        mask9_b9: torch.Tensor,
        const_unorm9_b9: torch.Tensor,
        *,
        pcg_scales_b4: torch.Tensor | None = None,
        fp16_ste: bool = True,
        z16_interp: str = "nearest",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (unorm9 [B,9,H,W], aux_logit [B,1,H,W]) matching UNORM network convention."""
        core, gx, gy = self.forward_raw10(
            feat24_win, pcg12_280, pcg_scales_b4=pcg_scales_b4, fp16_ste=fp16_ste, z16_interp=z16_interp
        )
        sx = 2.5 * core[:, 1:2] + 3.0 * gx
        sy = 2.5 * core[:, 2:3] + 3.0 * gy
        inv_len = torch.rsqrt(1.0 + sx * sx + sy * sy)
        nx_unorm = (-sx * inv_len) * 0.5 + 0.5
        ny_unorm = (-sy * inv_len) * 0.5 + 0.5

        raw_scalars = (4.0 * core[:, 3:10]).clamp(-40.0, 40.0)
        unit_scalars = torch.sigmoid(raw_scalars)
        lo = lo7_b7.unsqueeze(-1).unsqueeze(-1)
        hi = hi7_b7.unsqueeze(-1).unsqueeze(-1)
        phys7 = lo + (hi - lo) * unit_scalars
        srgb3 = linear_to_srgb_torch(phys7[:, 0:3])

        out = torch.cat((srgb3, nx_unorm, ny_unorm, phys7[:, 3:7]), dim=1)
        mview = mask9_b9.unsqueeze(-1).unsqueeze(-1)
        cview = const_unorm9_b9.unsqueeze(-1).unsqueeze(-1).expand_as(out)
        return torch.where(mview, cview, out), raw_scalars[:, 6:7]


# ---------------------------------------------------------------------------
# 4. Per-Material Coupled Spatial Latents (Z16, Y4) + Clean Source Initialization
# ---------------------------------------------------------------------------

class MaterialLatentField(nn.Module):
    """Per-material spatial latents (Z16: 8xH/16xW/16, Y4: 16xH/4xW/4) with zero neural weights."""

    def __init__(
        self,
        material: int,
        owner: int,
        native_shape: list[int],
        ranges_2x7: np.ndarray,
        const_mask9: np.ndarray,
        const_native9: np.ndarray,
        source_semantics: dict[str, Any],
        pcg_seeds_u32: list[int],
        step_z_base: float = 0.035,
        step_y_meso: float = 0.035,
        step_y_fine: float = 0.055,
        deadzone_meso: float = 0.5,
        deadzone_fine: float = 0.5,
        cell_deadzone: float = 0.0,
        z16_interp: str = "bilinear",
        arch: str = "v3_pyr14",
        use_exact_alpha_mask: bool = False,
    ):
        super().__init__()
        self.material = int(material)
        self.owner = int(owner)
        self.native_shape = [int(x) for x in native_shape]
        self.source_semantics = dict(source_semantics)
        self.pcg_seeds_u32 = [int(s) & MASK32 for s in pcg_seeds_u32]
        self.z16_interp = str(z16_interp)
        self.arch = str(arch)
        self.is_v5 = (self.arch == "v5_ycocg_bimodal")
        self.is_v3 = self.arch in ("v3_pyr14", "v5_ycocg_bimodal")
        self.has_exact_alpha_mask = bool(
            self.is_v5
            and use_exact_alpha_mask
            and self.source_semantics.get("alpha_mode") == "MASK"
            and (not bool(const_mask9[8]))
        )
        self.cell_deadzone = float(cell_deadzone)
        self.chroma_deadzone_val = 0.72 if self.is_v5 else 0.50
        h, w, _ = self.native_shape
        self.h4, self.w4 = h // 4, w // 4
        self.h8, self.w8 = max(1, h // 8), max(1, w // 8)
        self.h16, self.w16 = max(1, h // 16), max(1, w // 16)

        self.z16 = nn.Parameter(torch.zeros(1, Z16_CHANNELS, self.h16, self.w16))
        self.pcg_scales_param = nn.Parameter(torch.ones(4))
        if self.is_v5:
            # Perceptually matched YCoCg + Slope + Rough + Metal + GrainEnvelope/Aux Z16 steps
            step_z = np.array([
                step_z_base,               # Y (Luma)
                step_z_base * 1.15,        # Co (Chroma orange-blue)
                step_z_base * 1.15,        # Cg (Chroma green-magenta)
                step_z_base,               # sx (Macro slope X)
                step_z_base,               # sy (Macro slope Y)
                step_z_base * 1.15,        # Roughness
                step_z_base * 1.35,        # Metallic
                step_z_base * 1.60,        # Aux (MASK) / Bimodal Micro-Grain Envelope (OPAQUE)
            ], dtype=np.float16)
        else:
            step_z = np.full(Z16_CHANNELS, step_z_base, dtype=np.float16)
        self.register_buffer("step_z", torch.from_numpy(step_z.astype(np.float32)).view(1, Z16_CHANNELS, 1, 1))
        self.step_z_fp16 = [float(x) for x in step_z]
        self.deadzone_meso_val = max(0.5, float(deadzone_meso))
        self.deadzone_fine_val = max(0.5, float(deadzone_fine))

        if self.is_v3:
            self.z8 = nn.Parameter(torch.zeros(1, Z8_V3_CHANNELS, self.h8, self.w8))
            self.z4 = nn.Parameter(torch.zeros(1, Z4_V3_CHANNELS, self.h4, self.w4))
            self.y4 = self.z4  # alias for unified parameter lists
            sz8 = np.full(Z8_V3_CHANNELS, step_y_meso, dtype=np.float16)
            sz4 = np.full(Z4_V3_CHANNELS, step_y_fine, dtype=np.float16)
            self.register_buffer("step_z8", torch.from_numpy(sz8.astype(np.float32)).view(1, Z8_V3_CHANNELS, 1, 1))
            self.register_buffer("step_z4", torch.from_numpy(sz4.astype(np.float32)).view(1, Z4_V3_CHANNELS, 1, 1))
            step_pyr6 = np.concatenate((sz4.astype(np.float32), sz8.astype(np.float32)))
            self.register_buffer("step_y", torch.from_numpy(step_pyr6).view(1, Z4_V3_CHANNELS + Z8_V3_CHANNELS, 1, 1))
            self.step_z8_fp16 = [float(x) for x in sz8]
            self.step_z4_fp16 = [float(x) for x in sz4]
            self.step_y_fp16 = self.step_z4_fp16
            self.register_buffer("active_z8", torch.ones(1, 1, self.h8, self.w8))
        else:
            self.y4 = nn.Parameter(torch.zeros(1, Y4_CHANNELS, self.h4, self.w4))
            step_y = np.array([step_y_meso] * MESO_CHANNELS + [step_y_fine] * FINE_CHANNELS, dtype=np.float16)
            dz_y = np.array([self.deadzone_meso_val] * MESO_CHANNELS + [self.deadzone_fine_val] * FINE_CHANNELS, dtype=np.float32)
            self.register_buffer("step_y", torch.from_numpy(step_y.astype(np.float32)).view(1, Y4_CHANNELS, 1, 1))
            self.register_buffer("deadzone_y", torch.from_numpy(dz_y).view(1, Y4_CHANNELS, 1, 1))
            self.step_y_fp16 = [float(x) for x in step_y]

        self.register_buffer("lo7", torch.from_numpy(ranges_2x7[0].astype(np.float32)))
        self.register_buffer("hi7", torch.from_numpy(ranges_2x7[1].astype(np.float32)))
        self.register_buffer("mask9", torch.from_numpy(const_mask9.astype(bool)))
        self.const_native9 = const_native9.astype(np.float32).copy()
        cu = self.const_native9.copy()
        cu[3:5] = (cu[3:5] + 1.0) * 0.5
        self.register_buffer("const_unorm9", torch.from_numpy(cu))

        # Active foreground/UV masks at /4 and /16 grids (1.0 = active, 0.0 = dead exterior)
        self.register_buffer("active_y4", torch.ones(1, 1, self.h4, self.w4))
        self.register_buffer("active_z16", torch.ones(1, 1, self.h16, self.w16))
        self.register_buffer("edge_priority_y4", torch.zeros(1, 1, self.h4, self.w4))
        bg_init = torch.zeros(1, Z16_CHANNELS, 1, 1)
        bg_init[0, 7, 0, 0] = -1.5
        self.register_buffer("mask_bg_z16", bg_init)
        self.register_buffer("has_inactive_z16", torch.zeros(1, dtype=torch.bool))
        # Constant channels in meso8 [R/Y(0),G/Co(1),B/Cg(2),sx(3),sy(4),Rough(5),Metal(6),Aux/GrainEnv(7)]
        if self.is_v5:
            rgb_act = not (bool(const_mask9[0]) and bool(const_mask9[1]) and bool(const_mask9[2]))
            is_const_all = bool(np.all(const_mask9))
            slot7_act = (not bool(const_mask9[8])) or (not is_const_all)
            meso_active = np.array([
                rgb_act, rgb_act, rgb_act,
                not (const_mask9[3] and const_mask9[4]),
                not (const_mask9[3] and const_mask9[4]),
                not const_mask9[6], not const_mask9[7], slot7_act,
            ], dtype=np.float32)
        else:
            meso_active = np.array([
                not const_mask9[0], not const_mask9[1], not const_mask9[2],
                not (const_mask9[3] and const_mask9[4]),
                not (const_mask9[3] and const_mask9[4]),
                not const_mask9[6], not const_mask9[7], not const_mask9[8],
            ], dtype=np.float32)
        self.register_buffer("meso_chan_mask", torch.from_numpy(meso_active).view(1, MESO_CHANNELS, 1, 1))

    @torch.no_grad()
    def init_from_unorm_u16(self, tex_u16_hwc: np.ndarray, *, uv_safe_mask_4: np.ndarray | None = None) -> None:
        """Initialize (Z16, Y4[:8]) cleanly in tiles from uint16 UNORM [H, W, 9] source without memory spikes."""
        h, w, _ = tex_u16_hwc.shape
        dev = self.z16.device
        lo = self.lo7.cpu()
        hi = self.hi7.cpu()
        span = (hi - lo).clamp_min(1e-6)
        is_mask_mode = (self.source_semantics.get("alpha_mode") == "MASK")
        fg_grid4 = torch.ones(1, 1, self.h4, self.w4)
        sil_edge4 = torch.zeros(1, 1, self.h4, self.w4)
        m4_canvas = torch.zeros(1, MESO_CHANNELS, self.h4, self.w4) if self.is_v5 else None
        grain_num = 0.0
        grain_den = 0.0

        for y0 in range(0, h, 512):
            sh = min(512, h - y0)
            for x0 in range(0, w, 512):
                sw = min(512, w - x0)
                sub = torch.from_numpy(tex_u16_hwc[y0:y0 + sh, x0:x0 + sw].astype(np.float32) * (1.0 / 65535.0))
                sub = sub.permute(2, 0, 1).unsqueeze(0)  # (1, 9, sh, sw)
                lin_rgb = srgb_to_linear_torch(sub[:, 0:3])
                nx = sub[:, 3:4] * 2.0 - 1.0
                ny = sub[:, 4:5] * 2.0 - 1.0
                nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp_min(1e-6))
                sx = (-nx / nz.clamp_min(0.08)).clamp(-5.0, 5.0) * 0.40
                sy = (-ny / nz.clamp_min(0.08)).clamp(-5.0, 5.0) * 0.40

                phys7 = torch.cat((lin_rgb, sub[:, 5:9]), dim=1)
                u7 = ((phys7 - lo.view(1, 7, 1, 1)) / span.view(1, 7, 1, 1)).clamp(1e-4, 1.0 - 1e-4)
                logit7 = torch.log(u7 / (1.0 - u7)).clamp(-6.0, 6.0) * 0.25

                # Measure interior sub-4px stochastic micro-grain away from sharp silhouette/step edges
                sub_p = sub[:, :8]
                box_p = F.avg_pool2d(sub_p, 4, 4)
                hf_cell = F.avg_pool2d((sub_p - box_p.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)).abs(), 4, 4).mean(dim=1, keepdim=True)
                grad4_x = (box_p[:, :, :, 1:] - box_p[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
                grad4_y = (box_p[:, :, 1:, :] - box_p[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
                flat4 = (F.pad(grad4_x, (0, 1, 0, 0)) < 0.03) & (F.pad(grad4_y, (0, 0, 0, 1)) < 0.03)
                if is_mask_mode:
                    fg_interior = (-F.max_pool2d(-sub[:, 8:9], 4, 4)) > 0.95
                    flat4 = flat4 & fg_interior
                n_flat = float(flat4.float().sum().item())
                if n_flat > 0.0:
                    grain_num += float((hf_cell * flat4.float()).sum().item())
                    grain_den += n_flat

                if self.is_v5:
                    r_l, g_l, b_l = logit7[:, 0:1], logit7[:, 1:2], logit7[:, 2:3]
                    y_l = 0.25 * r_l + 0.50 * g_l + 0.25 * b_l
                    co_l = 0.50 * (r_l - b_l)
                    cg_l = 0.50 * g_l - 0.25 * (r_l + b_l)
                    slot7_4 = (
                        F.avg_pool2d(logit7[:, 6:7], 4, 4)
                        if (is_mask_mode and not self.has_exact_alpha_mask)
                        else ((torch.sqrt(hf_cell.clamp_min(1e-6)) - 0.06) * 4.0).clamp(-0.6, 0.8)
                    )
                    m4_head = F.avg_pool2d(torch.cat((y_l, co_l, cg_l, sx, sy, logit7[:, 4:6]), dim=1), 4, 4)
                    m4 = torch.cat((m4_head, slot7_4), dim=1)
                    if m4_canvas is not None:
                        m4_canvas[:, :, y0 // 4:(y0 + sh) // 4, x0 // 4:(x0 + sw) // 4] = m4
                    m16 = F.avg_pool2d(m4, 4, 4)
                    res4 = m4 - m16.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
                else:
                    meso8 = torch.cat((logit7[:, 0:3], sx, sy, logit7[:, 4:7]), dim=1)
                    m4 = F.avg_pool2d(meso8, 4, 4)
                    m16 = F.avg_pool2d(m4, 4, 4)
                    res4 = m4 - m16.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)

                y4_s, y4_e = y0 // 4, (y0 + sh) // 4
                x4_s, x4_e = x0 // 4, (x0 + sw) // 4
                y8_s, y8_e = y0 // 8, (y0 + sh) // 8
                x8_s, x8_e = x0 // 8, (x0 + sw) // 8
                y16_s, y16_e = y0 // 16, (y0 + sh) // 16
                x16_s, x16_e = x0 // 16, (x0 + sw) // 16

                self.z16.data[:, :, y16_s:y16_e, x16_s:x16_e] = m16.to(dev) * self.meso_chan_mask
                if self.is_v3:
                    m8 = F.avg_pool2d(m4, 2, 2)
                    res8 = (m8 - m16.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)).to(dev) * self.meso_chan_mask
                    res4_v3 = (m4 - m8.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)).to(dev) * self.meso_chan_mask
                    # Compact intrinsic seed: [luma, sx, sy, aux_or_rough_grain] at /8; [relief, aux_or_luma] at /4
                    use_neural_aux = is_mask_mode and (not self.has_exact_alpha_mask)
                    luma8 = res8[:, 0:1] if self.is_v5 else res8[:, 0:3].mean(dim=1, keepdim=True)
                    aux_r8 = res8[:, 7:8] if use_neural_aux else (
                        (0.6 * res8[:, 5:6] + 0.4 * res8[:, 7:8]) if self.is_v5 else res8[:, 5:6]
                    )
                    self.z8.data[:, :, y8_s:y8_e, x8_s:x8_e] = 0.25 * torch.cat((luma8, res8[:, 3:5], aux_r8), dim=1)
                    rel4 = 0.5 * (res4_v3[:, 3:4] + res4_v3[:, 4:5])
                    aux_l4 = res4_v3[:, 7:8] if use_neural_aux else (
                        res4_v3[:, 0:1] if self.is_v5 else res4_v3[:, 0:3].mean(dim=1, keepdim=True)
                    )
                    self.z4.data[:, :, y4_s:y4_e, x4_s:x4_e] = 0.25 * torch.cat((rel4, aux_l4), dim=1)
                else:
                    self.y4.data[:, :MESO_CHANNELS, y4_s:y4_e, x4_s:x4_e] = res4.to(dev) * self.meso_chan_mask
                if is_mask_mode:
                    fg_cell = F.max_pool2d((sub[:, 8:9] >= 0.02).float(), 4, 4)
                    fg_grid4[:, :, y4_s:y4_e, x4_s:x4_e] = fg_cell
                    a_max = F.max_pool2d(sub[:, 8:9], 4, 4)
                    a_min = -F.max_pool2d(-sub[:, 8:9], 4, 4)
                    sil_cell = ((a_max >= 0.05) & (a_min <= 0.95)).float()
                    sil_edge4[:, :, y4_s:y4_e, x4_s:x4_e] = sil_cell

        if is_mask_mode:
            # Dilate /4 foreground cells by 3 cells (12 native px >= 8px Halo + OIIO bilinear moat) with circular wrap
            padded = F.pad(fg_grid4, (3, 3, 3, 3), mode="circular")
            dil4 = F.max_pool2d(padded, kernel_size=7, stride=1, padding=0)
            self.active_y4.copy_(dil4.to(dev))
            if self.is_v3:
                self.active_z8.copy_(F.max_pool2d(dil4, 2, 2).to(dev))
            self.active_z16.copy_(F.max_pool2d(dil4, 4, 4).to(dev))
            self.edge_priority_y4.copy_(sil_edge4.to(dev))
            # Pad invisible alpha==0 Z16 exterior with foreground mean color/normal/rough/metal to prevent halo bleed & step entropy
            act_z_mask = (self.active_z16 > 0.5).float()
            denom_z = act_z_mask.sum().clamp_min(1.0)
            fg_mean = ((self.z16.data * act_z_mask).sum(dim=(2, 3), keepdim=True) / denom_z) * self.meso_chan_mask
            if not self.has_exact_alpha_mask:
                fg_mean[:, 7:8] = -1.5
            self.mask_bg_z16.copy_(fg_mean)

        if uv_safe_mask_4 is not None:
            uv_t = torch.from_numpy(uv_safe_mask_4.astype(np.float32)).view(1, 1, self.h4, self.w4).to(dev)
            self.active_y4.mul_(uv_t)
            if self.is_v3:
                self.active_z8.mul_(F.max_pool2d(uv_t, 2, 2))
            self.active_z16.mul_(F.max_pool2d(uv_t, 4, 4))

        if self.is_v5 and m4_canvas is not None:
            # Separate >=32px macro shading/slope trend (Z16[0:5]) from 4-24px craters/friezes/bevels (Z8 & Z4)
            # so Z16 never absorbs localized craters as 16x16 bilinear dark round dimples!
            m8_full = F.avg_pool2d(m4_canvas, 2, 2)
            m16_raw = F.avg_pool2d(m8_full, 2, 2)
            act16_cpu = (self.active_z16.detach().cpu() > 0.5).float()
            k1d = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)
            k2d_5 = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).expand(5, 1, 3, 3).contiguous()
            k2d_1 = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).contiguous()
            cur5 = m16_raw[:, 0:5] * act16_cpu
            for _ in range(2):
                num5 = F.conv2d(F.pad(cur5, (1, 1, 1, 1), mode="circular"), k2d_5, groups=5)
                den5 = F.conv2d(F.pad(act16_cpu, (1, 1, 1, 1), mode="circular"), k2d_1).clamp_min(1e-4)
                cur5 = (num5 / den5) * act16_cpu + m16_raw[:, 0:5] * (1.0 - act16_cpu)
            m16_clean = torch.cat((cur5, m16_raw[:, 5:8]), dim=1)
            self.z16.data.copy_(m16_clean.to(dev) * self.meso_chan_mask)

            m16_pad = F.pad(m16_clean, (1, 1, 1, 1), mode="circular")
            m16_at_8 = F.interpolate(m16_pad, scale_factor=2.0, mode="bilinear", align_corners=False)[:, :, 2:-2, 2:-2]
            m8_pad = F.pad(m8_full, (1, 1, 1, 1), mode="circular")
            m8_at_4 = F.interpolate(m8_pad, scale_factor=2.0, mode="bilinear", align_corners=False)[:, :, 2:-2, 2:-2]
            res8_clean = (m8_full - m16_at_8).to(dev) * self.meso_chan_mask
            res4_clean = (m4_canvas - m8_at_4).to(dev) * self.meso_chan_mask
            use_neural_aux = is_mask_mode and (not self.has_exact_alpha_mask)
            aux_r8_c = res8_clean[:, 7:8] if use_neural_aux else (0.6 * res8_clean[:, 5:6] + 0.4 * res8_clean[:, 7:8])
            aux_l4_c = res4_clean[:, 7:8] if use_neural_aux else res4_clean[:, 0:1]
            self.z8.data.copy_(0.50 * torch.cat((res8_clean[:, 0:1], res8_clean[:, 3:5], aux_r8_c), dim=1))
            self.z4.data.copy_(0.45 * torch.cat((0.5 * (res4_clean[:, 3:4] + res4_clean[:, 4:5]), aux_l4_c), dim=1))

        if self.is_v5 and float(self.active_z16.min().item()) < 0.5:
            self.has_inactive_z16.fill_(True)
            act_z_mask = (self.active_z16 > 0.5).float()
            denom_z = act_z_mask.sum().clamp_min(1.0)
            fg_mean = ((self.z16.data * act_z_mask).sum(dim=(2, 3), keepdim=True) / denom_z) * self.meso_chan_mask
            if is_mask_mode and (not self.has_exact_alpha_mask):
                fg_mean[:, 7:8] = -1.5
            # Snap mask_bg_z16 directly to exact step_z grid (with chroma deadzone) so exterior has 0 quantization drift!
            u_bg = fg_mean / self.step_z
            if self.chroma_deadzone_val > 0.5:
                u_bg[:, 1:3] = torch.where(u_bg[:, 1:3].abs() < self.chroma_deadzone_val, torch.zeros_like(u_bg[:, 1:3]), u_bg[:, 1:3])
            self.mask_bg_z16.copy_(torch.round(u_bg).clamp(-32767.0, 32767.0) * self.step_z)

        if (not self.is_v3) and self.z16_interp == "bilinear":
            ys4_all = torch.arange(self.h4, dtype=torch.int64, device=dev)
            xs4_all = torch.arange(self.w4, dtype=torch.int64, device=dev)
            ny = 2 * ys4_all - 3
            iy0 = torch.remainder(torch.div(ny, 8, rounding_mode="floor"), self.h16)
            iy1 = torch.remainder(iy0 + 1, self.h16)
            wy1 = torch.remainder(ny, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            wy0 = 1.0 - wy1

            nx = 2 * xs4_all - 3
            ix0 = torch.remainder(torch.div(nx, 8, rounding_mode="floor"), self.w16)
            ix1 = torch.remainder(ix0 + 1, self.w16)
            wx1 = torch.remainder(nx, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            wx0 = 1.0 - wx1

            z = self.z16.data
            z_up = (z[:, :, iy0][:, :, :, ix0] * wx0 + z[:, :, iy0][:, :, :, ix1] * wx1) * wy0 + (
                z[:, :, iy1][:, :, :, ix0] * wx0 + z[:, :, iy1][:, :, :, ix1] * wx1
            ) * wy1
            m4_full = self.y4.data[:, :MESO_CHANNELS] + z.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
            self.y4.data[:, :MESO_CHANNELS] = (m4_full - z_up) * self.meso_chan_mask

        # Initialize per-material 4-octave PCG3D amplitude from measured flat-interior micro-grain
        interior_grain = (grain_num / grain_den) if grain_den > 16.0 else 0.0
        init_scale = float(min(1.0, max(0.0, (interior_grain - 0.0025) / 0.012)))
        self.pcg_scales_param.data.fill_(init_scale)

        self.enforce_support_constraints_()

    @torch.no_grad()
    def enforce_support_constraints_(self) -> None:
        is_mask_mode = (self.source_semantics.get("alpha_mode") == "MASK")
        self.z16.data.mul_(self.meso_chan_mask)
        if self.is_v3:
            self.z4.data.mul_(self.active_y4)
            self.z8.data.mul_(self.active_z8)
            if is_mask_mode or (self.is_v5 and bool(self.has_inactive_z16.item())):
                self.z16.data.copy_(self.z16.data * self.active_z16 + self.mask_bg_z16 * (1.0 - self.active_z16))
            else:
                self.z16.data.mul_(self.active_z16)
            return
        self.y4.data[:, :MESO_CHANNELS].mul_(self.meso_chan_mask)
        if is_mask_mode:
            # Outside foreground+12px moat, zero Y4 and clamp Z16 to foreground-padded transparent background
            self.y4.data.mul_(self.active_y4)
            self.z16.data.copy_(self.z16.data * self.active_z16 + self.mask_bg_z16 * (1.0 - self.active_z16))
        else:
            self.y4.data.mul_(self.active_y4)
            self.z16.data.mul_(self.active_z16)

    def quantize_v3_pyramid(self, *, mode: str = "ste", noise_scale: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z16 = self.z16 * self.meso_chan_mask
        is_mask_mode = (self.source_semantics.get("alpha_mode") == "MASK")
        if is_mask_mode or (self.is_v5 and bool(self.has_inactive_z16.item())):
            z16 = z16 * self.active_z16 + self.mask_bg_z16 * (1.0 - self.active_z16)
        else:
            z16 = z16 * self.active_z16
        z8 = self.z8 * self.active_z8
        z4 = self.z4 * self.active_y4
        if mode == "continuous":
            return z16, z8, z4
        if mode == "noise":
            n16 = ((torch.rand_like(z16) - 0.5) * (noise_scale * self.step_z)) * self.active_z16
            n8 = ((torch.rand_like(z8) - 0.5) * (noise_scale * self.step_z8)) * self.active_z8
            n4 = ((torch.rand_like(z4) - 0.5) * (noise_scale * self.step_z4)) * self.active_y4
            return z16 + n16, z8 + n8, z4 + n4
        if mode == "ste":
            u16 = z16 / self.step_z
            i16 = torch.round(u16).clamp(-32767.0, 32767.0)
            if self.chroma_deadzone_val > 0.5:
                c_sub = torch.where(u16[:, 1:3].abs() < self.chroma_deadzone_val, torch.zeros_like(i16[:, 1:3]), i16[:, 1:3])
                i16 = torch.cat((i16[:, 0:1], c_sub, i16[:, 3:]), dim=1)
            q16 = i16 * self.step_z
            u8 = z8 / self.step_z8
            i8 = torch.round(u8).clamp(-32767.0, 32767.0)
            if self.deadzone_meso_val > 0.5:
                i8 = torch.where(u8.abs() < self.deadzone_meso_val, torch.zeros_like(i8), i8)
            q8 = i8 * self.step_z8
            u4 = z4 / self.step_z4
            i4 = torch.round(u4).clamp(-32767.0, 32767.0)
            if self.deadzone_fine_val > 0.5:
                i4 = torch.where(u4.abs() < self.deadzone_fine_val, torch.zeros_like(i4), i4)
            if self.cell_deadzone > 0.0:
                c_rms = torch.sqrt((u4 * u4).mean(dim=1, keepdim=True) + 1e-8)
                i4 = torch.where(c_rms < self.cell_deadzone, torch.zeros_like(i4), i4)
            q4 = i4 * self.step_z4
            return z16 + (q16 - z16).detach(), z8 + (q8 - z8).detach(), z4 + (q4 - z4).detach()
        raise ValueError(f"Unknown quantization mode: {mode}")

    def quantize_latents(self, *, mode: str = "ste", noise_scale: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """mode in ('continuous', 'noise', 'ste')."""
        z = self.z16 * self.meso_chan_mask
        ym = self.y4[:, :MESO_CHANNELS] * self.meso_chan_mask
        yf = self.y4[:, MESO_CHANNELS:]
        y = torch.cat((ym, yf), dim=1) * self.active_y4
        if self.source_semantics.get("alpha_mode") != "MASK":
            z = z * self.active_z16

        if mode == "continuous":
            return z, y
        if mode == "noise":
            nz = (torch.rand_like(z) - 0.5) * (noise_scale * self.step_z)
            ny = (torch.rand_like(y) - 0.5) * (noise_scale * self.step_y)
            return z + nz, y + ny
        if mode == "ste":
            zq = torch.round(z / self.step_z).clamp(-32767.0, 32767.0) * self.step_z
            uy = y / self.step_y
            qy_int = torch.round(uy).clamp(-32767.0, 32767.0)
            qy_int = torch.where(uy.abs() < self.deadzone_y, torch.zeros_like(qy_int), qy_int)
            if self.cell_deadzone > 0.0:
                cell_rms = torch.sqrt((uy * uy).mean(dim=1, keepdim=True) + 1e-8)
                qy_int = torch.where(cell_rms < self.cell_deadzone, torch.zeros_like(qy_int), qy_int)
            yq = qy_int * self.step_y
            return z + (zq - z).detach(), y + (yq - y).detach()
        raise ValueError(f"Unknown quantization mode: {mode}")

    def gather_window_torch(
        self,
        x0: int,
        y0: int,
        w_out: int,
        h_out: int,
        *,
        mode: str = "ste",
        noise_scale: float = 0.0,
    ) -> torch.Tensor:
        """Gather window matching MaterialChunkReader.gather_latent_window 1-to-1."""
        h4, w4 = h_out // 4, w_out // 4
        cy4_start = (y0 // 4) - 2
        cx4_start = (x0 // 4) - 2

        if self.is_v3:
            z16, z8, z4 = self.quantize_v3_pyramid(mode=mode, noise_scale=noise_scale)
            ys4 = torch.arange(cy4_start, cy4_start + h4 + 4, device=z16.device) % self.h4
            xs4 = torch.arange(cx4_start, cx4_start + w4 + 4, device=z16.device) % self.w4
            z4_win = z4[:, :, ys4][:, :, :, xs4]

            n8y = 2 * ys4 - 1
            iy8_0 = torch.remainder(torch.div(n8y, 4, rounding_mode="floor"), self.h8)
            iy8_1 = torch.remainder(iy8_0 + 1, self.h8)
            wy8_1 = torch.remainder(n8y, 4).to(torch.float32).view(1, 1, -1, 1) * 0.25
            wy8_0 = 1.0 - wy8_1

            n8x = 2 * xs4 - 1
            ix8_0 = torch.remainder(torch.div(n8x, 4, rounding_mode="floor"), self.w8)
            ix8_1 = torch.remainder(ix8_0 + 1, self.w8)
            wx8_1 = torch.remainder(n8x, 4).to(torch.float32).view(1, 1, 1, -1) * 0.25
            wx8_0 = 1.0 - wx8_1

            z8_00 = z8[:, :, iy8_0][:, :, :, ix8_0]
            z8_01 = z8[:, :, iy8_0][:, :, :, ix8_1]
            z8_10 = z8[:, :, iy8_1][:, :, :, ix8_0]
            z8_11 = z8[:, :, iy8_1][:, :, :, ix8_1]
            z8_win = (z8_00 * wx8_0 + z8_01 * wx8_1) * wy8_0 + (z8_10 * wx8_0 + z8_11 * wx8_1) * wy8_1

            n16y = 2 * ys4 - 3
            iy16_0 = torch.remainder(torch.div(n16y, 8, rounding_mode="floor"), self.h16)
            iy16_1 = torch.remainder(iy16_0 + 1, self.h16)
            wy16_1 = torch.remainder(n16y, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            wy16_0 = 1.0 - wy16_1

            n16x = 2 * xs4 - 3
            ix16_0 = torch.remainder(torch.div(n16x, 8, rounding_mode="floor"), self.w16)
            ix16_1 = torch.remainder(ix16_0 + 1, self.w16)
            wx16_1 = torch.remainder(n16x, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            wx16_0 = 1.0 - wx16_1

            z16_00 = z16[:, :, iy16_0][:, :, :, ix16_0]
            z16_01 = z16[:, :, iy16_0][:, :, :, ix16_1]
            z16_10 = z16[:, :, iy16_1][:, :, :, ix16_0]
            z16_11 = z16[:, :, iy16_1][:, :, :, ix16_1]
            z16_win = (z16_00 * wx16_0 + z16_01 * wx16_1) * wy16_0 + (z16_10 * wx16_0 + z16_11 * wx16_1) * wy16_1
            return torch.cat((z4_win, z8_win, z16_win), dim=1)

        z, y = self.quantize_latents(mode=mode, noise_scale=noise_scale)
        ys4 = torch.arange(cy4_start, cy4_start + h4 + 4, device=z.device) % self.h4
        xs4 = torch.arange(cx4_start, cx4_start + w4 + 4, device=z.device) % self.w4
        y_win = y[:, :, ys4][:, :, :, xs4]

        if self.z16_interp == "bilinear":
            ny = 2 * ys4 - 3
            iy0 = torch.remainder(torch.div(ny, 8, rounding_mode="floor"), self.h16)
            iy1 = torch.remainder(iy0 + 1, self.h16)
            wy1 = torch.remainder(ny, 8).to(torch.float32).view(1, 1, -1, 1) * 0.125
            wy0 = 1.0 - wy1

            nx = 2 * xs4 - 3
            ix0 = torch.remainder(torch.div(nx, 8, rounding_mode="floor"), self.w16)
            ix1 = torch.remainder(ix0 + 1, self.w16)
            wx1 = torch.remainder(nx, 8).to(torch.float32).view(1, 1, 1, -1) * 0.125
            wx0 = 1.0 - wx1

            z00 = z[:, :, iy0][:, :, :, ix0]
            z01 = z[:, :, iy0][:, :, :, ix1]
            z10 = z[:, :, iy1][:, :, :, ix0]
            z11 = z[:, :, iy1][:, :, :, ix1]
            z_win = (z00 * wx0 + z01 * wx1) * wy0 + (z10 * wx0 + z11 * wx1) * wy1
        else:
            ys16 = torch.div(ys4, 4, rounding_mode="floor")
            xs16 = torch.div(xs4, 4, rounding_mode="floor")
            z_win = z[:, :, ys16][:, :, :, xs16]
        return torch.cat((y_win, z_win), dim=1)

    @torch.no_grad()
    def lock_top_structural_cells_(self, top_cell_frac: float) -> float:
        """Restrict active_y4 to the top `top_cell_frac` structural /4 cells on a single field."""
        return lock_cohort_structural_cells_([self], top_cell_frac)

    def latent_parameters(self) -> list[nn.Parameter]:
        if self.is_v3:
            return [self.z16, self.z8, self.z4, self.pcg_scales_param]
        return [self.z16, self.y4, self.pcg_scales_param]

    @torch.no_grad()
    def export_v3_quantized_int16(self, deadzone_fine_thresh: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.enforce_support_constraints_()
        z16_r = (self.z16 / self.step_z).detach().cpu().numpy()[0]
        if self.chroma_deadzone_val > 0.5:
            z16_r[1:3] = np.where(np.abs(z16_r[1:3]) < self.chroma_deadzone_val, 0.0, z16_r[1:3])
        z16_q = np.clip(np.round(z16_r), -32767, 32767).astype(np.int16)
        if self.is_v5 and bool(self.has_inactive_z16.item()):
            is_mask_mode = (self.source_semantics.get("alpha_mode") == "MASK")
            act16 = (self.active_z16.detach().cpu().numpy()[0, 0] > 0.5)
            if ((not is_mask_mode) or self.has_exact_alpha_mask) and np.any(act16):
                # Snap dead-UV / transparent exterior directly to active foreground modal base -> 8-byte 0xFF chunks!
                modal_fg = np.zeros(Z16_CHANNELS, dtype=np.int16)
                for c in range(Z16_CHANNELS):
                    vals, cnts = np.unique(z16_q[c][act16], return_counts=True)
                    modal_fg[c] = int(vals[int(np.argmax(cnts))])
                for c in range(Z16_CHANNELS):
                    z16_q[c][~act16] = modal_fg[c]
                self.mask_bg_z16.copy_(
                    torch.from_numpy(modal_fg.astype(np.float32)).to(self.z16.device).view(1, Z16_CHANNELS, 1, 1) * self.step_z
                )
        z8_r = (self.z8 / self.step_z8).detach().cpu().numpy()[0]
        z4_r = (self.z4 / self.step_z4).detach().cpu().numpy()[0]
        dz8 = self.deadzone_meso_val
        dz4 = max(self.deadzone_fine_val, float(deadzone_fine_thresh))
        if dz8 > 0.5:
            z8_r = np.where(np.abs(z8_r) < dz8, 0.0, z8_r)
        if self.cell_deadzone > 0.0:
            c_rms = np.sqrt(np.mean(z4_r * z4_r, axis=0, keepdims=True) + 1e-8)
            z4_r = np.where(c_rms < self.cell_deadzone, 0.0, z4_r)
        if dz4 > 0.5:
            z4_r = np.where(np.abs(z4_r) < dz4, 0.0, z4_r)
        return (
            z16_q,
            np.clip(np.round(z8_r), -32767, 32767).astype(np.int16),
            np.clip(np.round(z4_r), -32767, 32767).astype(np.int16),
        )

    @torch.no_grad()
    def compute_z16_base_i16(self, z16_q: np.ndarray | None = None) -> list[int]:
        if bool(self.mask9.all()):
            return [0] * Z16_CHANNELS
        if z16_q is None:
            z16_q, _, _ = self.export_v3_quantized_int16()
        if self.is_v5 and bool(self.has_inactive_z16.item()):
            bg_i16 = np.clip(np.round((self.mask_bg_z16 / self.step_z).detach().cpu().numpy()[0, :, 0, 0]), -32767, 32767).astype(np.int16)
            return [int(x) for x in bg_i16.tolist()]
        base = []
        for c in range(Z16_CHANNELS):
            vals, cnts = np.unique(z16_q[c], return_counts=True)
            base.append(int(vals[int(np.argmax(cnts))]))
        return base

    @torch.no_grad()
    def export_quantized_int16(self, deadzone_fine_thresh: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        self.enforce_support_constraints_()
        z_raw = (self.z16 / self.step_z).detach().cpu().numpy()[0]
        y_raw = (self.y4 / self.step_y).detach().cpu().numpy()[0]
        zq = np.clip(np.round(z_raw), -32767, 32767).astype(np.int16)
        if self.cell_deadzone > 0.0:
            cell_rms = np.sqrt(np.mean(y_raw * y_raw, axis=0, keepdims=True) + 1e-8)
            y_raw = np.where(cell_rms < self.cell_deadzone, 0.0, y_raw)
        dz_m = self.deadzone_meso_val
        dz_f = max(self.deadzone_fine_val, float(deadzone_fine_thresh))
        meso = y_raw[:MESO_CHANNELS]
        fine = y_raw[MESO_CHANNELS:]
        if dz_m > 0.5:
            meso = np.where(np.abs(meso) < dz_m, 0.0, meso)
        if dz_f > 0.5:
            fine = np.where(np.abs(fine) < dz_f, 0.0, fine)
        y_raw = np.concatenate((meso, fine), axis=0)
        yq = np.clip(np.round(y_raw), -32767, 32767).astype(np.int16)
        return zq, yq

    def header_dict(self) -> dict[str, Any]:
        hdr = {
            "material": self.material,
            "owner": self.owner,
            "arch": self.arch,
            "native_shape": self.native_shape,
            "z16_interp": self.z16_interp,
            "const_mask9": [bool(x) for x in self.mask9.detach().cpu().numpy().tolist()],
            "const_values9": [float(x) for x in self.const_native9.tolist()],
            "ranges_lo7": [float(x) for x in self.lo7.detach().cpu().numpy().tolist()],
            "ranges_hi7": [float(x) for x in self.hi7.detach().cpu().numpy().tolist()],
            "pcg_seeds_u32": self.pcg_seeds_u32,
            "step_z_fp16": self.step_z_fp16,
            "step_y_fp16": self.step_y_fp16,
            "pcg_scales_fp16": [
                float(x) for x in np.asarray(self.pcg_scales_param.detach().clamp(0.0, 2.0).cpu().numpy(), dtype=np.float16)
            ],
        }
        if self.is_v3:
            hdr["step_z8_fp16"] = self.step_z8_fp16
            hdr["step_z4_fp16"] = self.step_z4_fp16
        if self.is_v5:
            hdr["z16_base_i16"] = self.compute_z16_base_i16()
            hdr["has_exact_alpha_mask"] = bool(self.has_exact_alpha_mask)
        return hdr


# ---------------------------------------------------------------------------
# 5. Source-Only Bandwidth-Split 8-Light GGX + Gradient + Sharpened Sinkhorn Loss
# ---------------------------------------------------------------------------


@torch.no_grad()
def lock_cohort_structural_cells_(fields_list: list[MaterialLatentField], top_cell_frac: float) -> float:
    """Lagrangian global structural /4-cell budget allocation across heterogeneous scene materials.

    Ranks all active candidate /4 cells across `fields_list` by latent SNR energy (preserving MASK alpha
    silhouette transition boundaries with priority boost) so complex hero materials and cutouts automatically
    receive higher active cell density while smooth stationary surfaces drop to ~0% Y4 overhead.
    """
    if not fields_list:
        return 0.0
    total_cells = sum(f.h4 * f.w4 for f in fields_list)
    if not (0.0 <= top_cell_frac < 1.0):
        return float(sum(float(f.active_y4.sum().item()) for f in fields_list) / max(total_cells, 1))
    if top_cell_frac <= 0.0:
        for f in fields_list:
            f.active_y4.zero_()
            f.enforce_support_constraints_()
        return 0.0

    scores_all: list[torch.Tensor] = []
    counts: list[int] = []
    total_avail = 0
    keep_chunks: list[torch.Tensor] = []
    rem_scores: list[torch.Tensor] = []
    already_kept = 0

    for f in fields_list:
        act_mask = (f.active_y4 > 0.5)
        n_cell = f.h4 * f.w4
        counts.append(n_cell)
        avail_f = int(act_mask.sum().item())
        total_avail += avail_f
        uy = (f.y4.data / f.step_y) * f.active_y4
        energy = (uy * uy).mean(dim=1, keepdim=True) * (1.0 + 3.0 * f.edge_priority_y4)
        score = torch.where(act_mask, energy, torch.full_like(energy, -1.0)).view(-1).cpu()
        scores_all.append(score)

        # Guarantee minimum fair floor (0.35x target) and cap (2.0x target) per active material
        k_floor = min(avail_f, max(1, int(round(0.35 * top_cell_frac * n_cell)))) if avail_f > 0 else 0
        k_cap = min(avail_f, max(k_floor, int(round(2.00 * top_cell_frac * n_cell)))) if avail_f > 0 else 0
        k_mat = torch.zeros_like(score)
        r_score = torch.full_like(score, -1.0)
        if k_cap > 0:
            top_cap_idx = torch.topk(score, k=k_cap, largest=True).indices
            if k_floor > 0:
                k_mat[top_cap_idx[:k_floor]] = 1.0
                already_kept += k_floor
            if k_cap > k_floor:
                rem_idx = top_cap_idx[k_floor:]
                r_score[rem_idx] = score[rem_idx]
        keep_chunks.append(k_mat)
        rem_scores.append(r_score)

    k_tot = max(1, min(int(round(top_cell_frac * total_cells)), total_avail))
    if k_tot >= total_avail:
        return float(total_avail / max(total_cells, 1))

    keep_flat = torch.cat(keep_chunks, dim=0)
    rem_need = k_tot - already_kept
    if rem_need > 0:
        cat_rem = torch.cat(rem_scores, dim=0)
        n_pos = int((cat_rem >= 0.0).sum().item())
        take = min(rem_need, n_pos)
        if take > 0:
            extra_idx = torch.topk(cat_rem, k=take, largest=True).indices
            keep_flat[extra_idx] = 1.0

    pos = 0
    kept_sum = 0.0
    for f, n_cell in zip(fields_list, counts):
        sub_mask = keep_flat[pos:pos + n_cell].view(1, 1, f.h4, f.w4).to(f.active_y4.device)
        pos += n_cell
        f.active_y4.mul_(sub_mask)
        f.enforce_support_constraints_()
        kept_sum += float(f.active_y4.sum().item())
    return float(kept_sum / max(total_cells, 1))

def physical10_torch(unorm9_bchw: torch.Tensor) -> torch.Tensor:
    """Convert UNORM9 [sRGB3, unormNx, unormNy, AO, Rough, Metal, Aux] -> Physical10 [linRGB3, Nx, Ny, Nz, AO, Rough, Metal, Aux]."""
    lin_rgb = srgb_to_linear_torch(unorm9_bchw[:, 0:3])
    nx = unorm9_bchw[:, 3:4] * 2.0 - 1.0
    ny = unorm9_bchw[:, 4:5] * 2.0 - 1.0
    nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp_min(1e-6))
    n = F.normalize(torch.cat((nx, ny, nz), dim=1), dim=1, eps=1e-8)
    return torch.cat((lin_rgb, n, unorm9_bchw[:, 5:9]), dim=1)


def eight_light_ggx_render(unorm9_bchw: torch.Tensor) -> torch.Tensor:
    """Render 8 source-side directional GGX views (4 oblique + 4 82-deg orthogonal grazing lights)."""
    srgb = unorm9_bchw[:, 0:3].clamp(0.0, 1.0)
    base = srgb_to_linear_torch(srgb) * unorm9_bchw[:, 5:6].clamp(0.0, 1.0)
    nx = unorm9_bchw[:, 3:4] * 2.0 - 1.0
    ny = unorm9_bchw[:, 4:5] * 2.0 - 1.0
    nz = torch.sqrt((1.0 - nx * nx - ny * ny).clamp_min(1e-6))
    n = F.normalize(torch.cat((nx, ny, nz), dim=1), dim=1, eps=1e-8)
    rough = unorm9_bchw[:, 6:7].clamp(0.03, 1.0)
    metal = unorm9_bchw[:, 7:8].clamp(0.0, 1.0)
    alpha = rough * rough
    a2 = alpha * alpha

    v_vec = torch.tensor([0.0, -0.22, 0.9754999], device=unorm9_bchw.device, dtype=unorm9_bchw.dtype).view(1, 3, 1, 1)
    nov = (n * v_vec).sum(dim=1, keepdim=True).clamp(1e-4, 1.0)
    f0 = 0.04 * (1.0 - metal) + base * metal
    diff_color = (1.0 - metal) * base * (1.0 / math.pi)

    lights = (
        (0.0, 0.0, 1.0, 2.2),             # frontal
        (0.42, -0.42, 0.8045, 2.6),       # oblique SE
        (-0.48, 0.36, 0.8000, 2.6),       # oblique NW
        (0.18, 0.65, 0.7382, 2.6),        # oblique N
        (0.985, 0.0, 0.1725, 4.5),        # 80-deg grazing +X
        (-0.985, 0.0, 0.1725, 4.5),       # 80-deg grazing -X
        (0.0, 0.985, 0.1725, 4.5),        # 80-deg grazing +Y
        (0.0, -0.985, 0.1725, 4.5),       # 80-deg grazing -Y
    )
    views = []
    for lx, ly, lz, intensity in lights:
        l_vec = F.normalize(torch.tensor([lx, ly, lz], device=unorm9_bchw.device, dtype=unorm9_bchw.dtype).view(1, 3, 1, 1), dim=1)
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
        rad = (diff_color * (1.0 - f_term) + spec) * nol * intensity + 0.03 * base
        views.append(linear_to_srgb_torch((rad / (1.0 + rad)).clamp(0.0, 1.0)))
    return torch.cat(views, dim=1)  # (B, 24, H, W)


class SCVRPSourceLoss(nn.Module):
    """Bandwidth-separated physical/optical loss:
      - Coherent low/meso pyramid (4x4, 8x8, 16x16) across 100% of surface
      - Coherent-edge-gated 1-px phase & gradient sharpness (ZERO on stationary grain so L1 never kills PCG3D!)
      - Local 16x16 high-pass micro-relief RMS + 1-px derivative sharpness + albedo-normal crater coupling
      - Closed-form 3x3 high-pass Sliced Wasserstein-1 (64 unit projections via torch.sort, active on EVERY step!)
    """

    def __init__(self, blur: float = 0.025):
        super().__init__()
        self.sizes = (1, 2, 4)
        self.ot_solver = SamplesLoss("sinkhorn", p=2, blur=blur, scaling=0.9, debias=True, backend="tensorized")
        y_weights = [0.35] * MESO_CHANNELS + [1.15] * FINE_CHANNELS
        self.register_buffer("y_rate_weights", torch.tensor(y_weights, dtype=torch.float32).view(1, Y4_CHANNELS, 1, 1))
        z16_v5_w = [0.14, 0.40, 0.40, 0.22, 0.22, 0.10, 0.12, 0.10]
        self.register_buffer("z16_rate_weights", torch.tensor(z16_v5_w, dtype=torch.float32).view(1, Z16_CHANNELS, 1, 1))
        # Deterministic 64 unit projections on 3x3 x 6-channel ([RGB3, nx, ny, rough] = 54D) high-pass micro-patches
        gen = torch.Generator()
        gen.manual_seed(20270102)
        proj = torch.randn(54, 64, generator=gen, dtype=torch.float32)
        proj = F.normalize(proj, dim=0, eps=1e-8)
        self.register_buffer("swd_proj", proj)

    @staticmethod
    def _grad_l1(cand: torch.Tensor, targ: torch.Tensor, weight_bhw: torch.Tensor) -> torch.Tensor:
        dx_c = cand[:, :, :, 1:] - cand[:, :, :, :-1]
        dx_t = targ[:, :, :, 1:] - targ[:, :, :, :-1]
        wx = 0.5 * (weight_bhw[:, :, :, 1:] + weight_bhw[:, :, :, :-1])
        dy_c = cand[:, :, 1:, :] - cand[:, :, :-1, :]
        dy_t = targ[:, :, 1:, :] - targ[:, :, :-1, :]
        wy = 0.5 * (weight_bhw[:, :, 1:, :] + weight_bhw[:, :, :-1, :])
        lx = (torch.sqrt((dx_c - dx_t).pow(2) + 1e-8) * wx).mean()
        ly = (torch.sqrt((dy_c - dy_t).pow(2) + 1e-8) * wy).mean()
        return lx + ly

    def forward(
        self,
        cand_unorm9: torch.Tensor,
        aux_logit: torch.Tensor,
        targ_unorm9: torch.Tensor,
        is_mask_batch: list[bool],
        feat24_win: torch.Tensor,
        step_y_batch: torch.Tensor,
        step_z_batch: torch.Tensor,
        *,
        exact_alpha_batch: list[bool] | None = None,
        active_uv_b1hw: torch.Tensor | None = None,
        rate_lambda: float = 2e-4,
        include_ot: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        p10_c = physical10_torch(cand_unorm9)
        p10_t = physical10_torch(targ_unorm9)
        ggx_c = eight_light_ggx_render(cand_unorm9)
        h_px, w_px = p10_t.shape[-2], p10_t.shape[-1]
        exact_a_flags = exact_alpha_batch if exact_alpha_batch is not None else ([False] * len(is_mask_batch))

        with torch.no_grad():
            ggx_t = eight_light_ggx_render(targ_unorm9)
            # Multi-scale coherent structure gate w_coh in [0.0, 1.0]:
            # Includes sub-4px 1-px gradient peak-over-background salience so 2-6px craters/rivets/friezes
            # (+sx/-sx opposite crater walls) never cancel to 0 inside 4x4 box pooling!
            p4_t = F.avg_pool2d(p10_t[:, :8], 4, 4)
            gx4 = F.pad((p4_t[:, :, :, 1:] - p4_t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True), (0, 1, 0, 0))
            gy4 = F.pad((p4_t[:, :, 1:, :] - p4_t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True), (0, 0, 0, 1))
            p8_t = F.avg_pool2d(p4_t, 2, 2)
            gx8 = F.pad((p8_t[:, :, :, 1:] - p8_t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True), (0, 1, 0, 0))
            gy8 = F.pad((p8_t[:, :, 1:, :] - p8_t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True), (0, 0, 0, 1))
            g8_at4 = (gx8 + gy8).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            g4 = F.max_pool2d(torch.maximum(gx4 + gy4, 0.85 * g8_at4), kernel_size=3, stride=1, padding=1)
            g4_rel = g4 / (g4.mean(dim=(2, 3), keepdim=True) + 2e-3)
            w_coh4_meso = ((g4_rel - 1.05) / 1.35).clamp(0.0, 1.0)

            dx1_p = F.pad((p10_t[:, :6, :, 1:] - p10_t[:, :6, :, :-1]).abs().mean(dim=1, keepdim=True), (0, 1, 0, 0))
            dy1_p = F.pad((p10_t[:, :6, 1:, :] - p10_t[:, :6, :-1, :]).abs().mean(dim=1, keepdim=True), (0, 0, 0, 1))
            dx1_g = F.pad((ggx_t[:, :, :, 1:] - ggx_t[:, :, :, :-1]).abs().mean(dim=1, keepdim=True), (0, 1, 0, 0))
            dy1_g = F.pad((ggx_t[:, :, 1:, :] - ggx_t[:, :, :-1, :]).abs().mean(dim=1, keepdim=True), (0, 0, 0, 1))
            g1_4 = F.avg_pool2d((dx1_p + dy1_p) + 0.65 * (dx1_g + dy1_g), 4, 4)
            g1_bg = F.avg_pool2d(g1_4, kernel_size=9, stride=1, padding=4)
            w_sal4 = ((g1_4 / (g1_bg + 0.015) - 1.38) / 1.05).clamp(0.0, 1.0)
            w_coh4 = torch.maximum(w_coh4_meso, w_sal4)
            w_coh = w_coh4.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)

            fg_weights = []
            sil_gates = []
            exact_fg_masks = []
            for b_idx, is_m in enumerate(is_mask_batch):
                if is_m:
                    a_b = targ_unorm9[b_idx:b_idx + 1, 8:9]
                    if exact_a_flags[b_idx]:
                        # Exact 1-bit M_alpha handles silhouette 100%; foreground bars/leaves are coherent
                        # authored geometry (zero stochastic micro-bump hallucination on smooth wrought iron!)
                        fg = (a_b >= 0.5).float()
                        fg_bleed2 = F.max_pool2d(fg, kernel_size=5, stride=1, padding=2)
                        fg_weights.append(fg_bleed2)
                        sil_gates.append(torch.zeros_like(w_coh[b_idx:b_idx + 1]))
                        exact_fg_masks.append(fg_bleed2)
                    else:
                        fg = (a_b >= 0.02).float()
                        fg_dil = F.max_pool2d(fg, kernel_size=13, stride=1, padding=6)
                        fg_weights.append(0.95 * fg_dil + 0.05)
                        a_max = F.max_pool2d(a_b, kernel_size=9, stride=1, padding=4)
                        a_min = -F.max_pool2d(-a_b, kernel_size=9, stride=1, padding=4)
                        sil_gates.append(((a_max >= 0.03) & (a_min <= 0.97)).float())
                        exact_fg_masks.append(torch.zeros_like(w_coh[b_idx:b_idx + 1]))
                else:
                    fg_weights.append(torch.ones_like(w_coh[b_idx:b_idx + 1]))
                    sil_gates.append(torch.zeros_like(w_coh[b_idx:b_idx + 1]))
                    exact_fg_masks.append(torch.zeros_like(w_coh[b_idx:b_idx + 1]))
            w_support_01 = torch.cat(fg_weights, dim=0)
            if active_uv_b1hw is not None:
                w_support_01 = w_support_01 * active_uv_b1hw
            # Normalize linear data losses by active support area, while keeping w_stat in [0, 1] so quadratic
            # crater_cov (lum * div) and micro_rms never get amplified by fg_norm^2 (up to 60x) on sparse cutouts!
            fg_norm = (1.0 / w_support_01.mean(dim=(1, 2, 3), keepdim=True).clamp_min(0.22)).clamp_max(3.2)
            w_fg = w_support_01 * fg_norm
            w_sil = torch.cat(sil_gates, dim=0)
            w_exact_fg = torch.cat(exact_fg_masks, dim=0)
            w_edge_raw = torch.maximum(w_coh, torch.maximum(w_sil, 0.75 * w_exact_fg))
            w_edge = w_edge_raw * w_fg
            w_stat = ((1.0 - 0.85 * w_edge_raw) * w_support_01 * (1.0 - w_exact_fg)).clamp(0.0, 1.0)
            w_edge4 = F.max_pool2d(torch.maximum(w_coh, w_sil), 4, 4)
            w_rate4 = F.pad(1.32 - 1.04 * w_edge4.clamp(0.0, 1.0), (2, 2, 2, 2), mode="replicate")

        # 1. Coherent-edge-gated 1-px phase & gradient sharpness (ZERO on stationary grain!)
        phys_1px = ((p10_c - p10_t).abs() * w_edge).mean()
        ggx_1px = ((ggx_c - ggx_t).abs() * w_edge).mean()
        grad_phys = self._grad_l1(p10_c[:, :6], p10_t[:, :6], w_edge)
        grad_ggx = self._grad_l1(ggx_c, ggx_t, w_edge)

        # 2. Full-surface multi-scale coherent pyramid + 4-px meso relief gradients (friezes/bevels/bimodal islands)
        w_fg4 = F.avg_pool2d(w_fg, 4, 4)
        w_fg8 = F.avg_pool2d(w_fg, 8, 8)
        w_fg16 = F.avg_pool2d(w_fg, 16, 16)
        p4_c, p4_targ = F.avg_pool2d(p10_c, 4, 4), F.avg_pool2d(p10_t, 4, 4)
        g4_c, g4_targ = F.avg_pool2d(ggx_c, 4, 4), F.avg_pool2d(ggx_t, 4, 4)
        box4_phys = ((p4_c - p4_targ).abs() * w_fg4).mean()
        box4_ggx = ((g4_c - g4_targ).abs() * w_fg4).mean()
        grad4_meso = self._grad_l1(p4_c[:, :8], p4_targ[:, :8], w_fg4) + 0.8 * self._grad_l1(g4_c, g4_targ, w_fg4)
        box8_phys = ((F.avg_pool2d(p10_c, 8, 8) - F.avg_pool2d(p10_t, 8, 8)).abs() * w_fg8).mean()
        box8_ggx = ((F.avg_pool2d(ggx_c, 8, 8) - F.avg_pool2d(ggx_t, 8, 8)).abs() * w_fg8).mean()
        box16_phys = ((F.avg_pool2d(p10_c, 16, 16) - F.avg_pool2d(p10_t, 16, 16)).abs() * w_fg16).mean()
        box16_ggx = ((F.avg_pool2d(ggx_c, 16, 16) - F.avg_pool2d(ggx_t, 16, 16)).abs() * w_fg16).mean()
        box2_edge = ((F.avg_pool2d(p10_c, 2, 2) - F.avg_pool2d(p10_t, 2, 2)).abs() * F.avg_pool2d(w_edge, 2, 2)).mean()

        # 3. MASK silhouette exactness (skipped when exact 1-bit M_alpha carries Aux losslessly!)
        alpha_loss = torch.zeros((), device=cand_unorm9.device)
        mask_indices = [i for i, flag in enumerate(is_mask_batch) if flag and (not exact_a_flags[i])]
        if mask_indices:
            idx_t = torch.tensor(mask_indices, device=cand_unorm9.device)
            a_targ = targ_unorm9[idx_t, 8:9].clamp(0.0, 1.0)
            gap_w = 1.0 + 2.0 * w_sil[idx_t]
            a_bce = (F.binary_cross_entropy_with_logits(aux_logit[idx_t], a_targ, reduction="none") * gap_w).mean()
            a_l1 = ((cand_unorm9[idx_t, 8:9] - a_targ).abs() * gap_w).mean()
            alpha_loss = 0.30 * a_bce + 2.8 * a_l1

        # 4. High-pass micro-relief distribution: 16x16 RMS + 8x8 Weber sqrt(RMS) bimodal contrast + derivative + crater + 3x3 SWD
        lp_p_c = F.interpolate(p4_c[:, :8], size=(h_px, w_px), mode="bilinear", align_corners=False)
        lp_p_t = F.interpolate(p4_targ[:, :8], size=(h_px, w_px), mode="bilinear", align_corners=False)
        lp_g_c = F.interpolate(g4_c, size=(h_px, w_px), mode="bilinear", align_corners=False)
        lp_g_t = F.interpolate(g4_targ, size=(h_px, w_px), mode="bilinear", align_corners=False)

        hp_p_c = (p10_c[:, :8] - lp_p_c) * w_stat
        hp_p_t = (p10_t[:, :8] - lp_p_t) * w_stat
        hp_g_c = (ggx_c - lp_g_c) * w_stat
        hp_g_t = (ggx_t - lp_g_t) * w_stat

        rms_pc = torch.sqrt(F.avg_pool2d(hp_p_c.pow(2), 16, 16) + 1e-6)
        rms_pt = torch.sqrt(F.avg_pool2d(hp_p_t.pow(2), 16, 16) + 1e-6)
        rms_gc = torch.sqrt(F.avg_pool2d(hp_g_c.pow(2), 16, 16) + 1e-6)
        rms_gt = torch.sqrt(F.avg_pool2d(hp_g_t.pow(2), 16, 16) + 1e-6)
        rms8_pc = torch.sqrt(F.avg_pool2d(hp_p_c.pow(2), 8, 8) + 1e-6)
        rms8_pt = torch.sqrt(F.avg_pool2d(hp_p_t.pow(2), 8, 8) + 1e-6)
        rms8_gc = torch.sqrt(F.avg_pool2d(hp_g_c.pow(2), 8, 8) + 1e-6)
        rms8_gt = torch.sqrt(F.avg_pool2d(hp_g_t.pow(2), 8, 8) + 1e-6)
        bimodal_weber = (
            (torch.sqrt(rms8_pc + 1e-4) - torch.sqrt(rms8_pt + 1e-4)).abs().mean()
            + 0.7 * (torch.sqrt(rms8_gc + 1e-4) - torch.sqrt(rms8_gt + 1e-4)).abs().mean()
        )
        micro_rms = (rms_pc - rms_pt).abs().mean() + (rms_gc - rms_gt).abs().mean() + 0.85 * bimodal_weber

        dx_hc = hp_p_c[:, :, :, 1:] - hp_p_c[:, :, :, :-1]
        dx_ht = hp_p_t[:, :, :, 1:] - hp_p_t[:, :, :, :-1]
        dy_hc = hp_p_c[:, :, 1:, :] - hp_p_c[:, :, :-1, :]
        dy_ht = hp_p_t[:, :, 1:, :] - hp_p_t[:, :, :-1, :]
        d_rms_c = torch.sqrt(F.avg_pool2d(dx_hc[:, :, :-1, :].pow(2) + dy_hc[:, :, :, :-1].pow(2), 16, 16, ceil_mode=True) + 1e-6)
        d_rms_t = torch.sqrt(F.avg_pool2d(dx_ht[:, :, :-1, :].pow(2) + dy_ht[:, :, :, :-1].pow(2), 16, 16, ceil_mode=True) + 1e-6)
        micro_sharp = (d_rms_c - d_rms_t).abs().mean()

        # Albedo-normal crater coupling (dark micro-pits <-> recessed normal divergence)
        lum_c = hp_p_c[:, 0:3].mean(dim=1, keepdim=True)[:, :, 1:-1, 1:-1]
        lum_t = hp_p_t[:, 0:3].mean(dim=1, keepdim=True)[:, :, 1:-1, 1:-1]
        div_c = (hp_p_c[:, 3:4, 1:-1, 2:] - hp_p_c[:, 3:4, 1:-1, :-2]) + (hp_p_c[:, 4:5, 2:, 1:-1] - hp_p_c[:, 4:5, :-2, 1:-1])
        div_t = (hp_p_t[:, 3:4, 1:-1, 2:] - hp_p_t[:, 3:4, 1:-1, :-2]) + (hp_p_t[:, 4:5, 2:, 1:-1] - hp_p_t[:, 4:5, :-2, 1:-1])
        crater_cov = (F.avg_pool2d(lum_c * div_c, 16, 16, ceil_mode=True) - F.avg_pool2d(lum_t * div_t, 16, 16, ceil_mode=True)).abs().mean()

        # Closed-form 3x3 High-Pass Sliced Wasserstein-1 (active on EVERY step including Phase C!)
        hp6_c = torch.cat((hp_p_c[:, 0:5], hp_p_c[:, 7:8]), dim=1)
        hp6_t = torch.cat((hp_p_t[:, 0:5], hp_p_t[:, 7:8]), dim=1)
        uf3_c = F.unfold(hp6_c, kernel_size=3, stride=3).transpose(1, 2)  # (B, N, 54)
        uf3_t = F.unfold(hp6_t, kernel_size=3, stride=3).transpose(1, 2)
        pr_c, _ = torch.sort(torch.matmul(uf3_c, self.swd_proj), dim=1)
        pr_t, _ = torch.sort(torch.matmul(uf3_t, self.swd_proj), dim=1)
        swd_loss = (pr_c - pr_t).abs().mean()

        # 5. Spatially-adaptive edge-protected Laplace sparsity + /16 Z16 discrete Laplacian macro-smoothness
        z16_macro_smooth = torch.zeros((), device=cand_unorm9.device)
        if feat24_win.shape[1] == PYR14_CHANNELS:
            z4_w = feat24_win[:, :Z4_V3_CHANNELS] / step_y_batch[:, :Z4_V3_CHANNELS]
            z8_w = feat24_win[:, Z4_V3_CHANNELS:(Z4_V3_CHANNELS + Z8_V3_CHANNELS)] / step_y_batch[:, Z4_V3_CHANNELS:]
            z16_raw = feat24_win[:, (Z4_V3_CHANNELS + Z8_V3_CHANNELS):]
            z16_w = z16_raw / step_z_batch
            rate_proxy = (
                0.85 * (z4_w.abs() * w_rate4).mean()
                + 0.28 * (z8_w.abs() * w_rate4).mean()
                + (z16_w.abs() * self.z16_rate_weights).mean()
            )
            z16_grid = z16_raw[:, 0:5, 2::4, 2::4]
            if z16_grid.shape[-2] >= 3 and z16_grid.shape[-1] >= 3:
                lap16 = z16_grid[:, :, 1:-1, 1:-1] - 0.25 * (
                    z16_grid[:, :, 1:-1, :-2]
                    + z16_grid[:, :, 1:-1, 2:]
                    + z16_grid[:, :, :-2, 1:-1]
                    + z16_grid[:, :, 2:, 1:-1]
                )
                z16_macro_smooth = 0.45 * lap16[:, 3:5].abs().mean() + 0.18 * lap16[:, 0:3].abs().mean()
        else:
            y_win = feat24_win[:, :Y4_CHANNELS] / step_y_batch
            z_win = feat24_win[:, Y4_CHANNELS:] / step_z_batch
            group_l21 = torch.sqrt((y_win * y_win).mean(dim=1) + 1e-6).mean()
            rate_proxy = 0.55 * (y_win.abs() * self.y_rate_weights).mean() + 0.45 * group_l21 + 0.20 * z_win.abs().mean()
        rate_term = float(rate_lambda) * rate_proxy + z16_macro_smooth

        total = (
            3.2 * phys_1px
            + 2.8 * ggx_1px
            + 2.0 * grad_phys
            + 1.8 * grad_ggx
            + 1.0 * box2_edge
            + 3.2 * box4_phys
            + 2.5 * box4_ggx
            + 2.2 * grad4_meso
            + 2.6 * box8_phys
            + 2.0 * box8_ggx
            + 3.2 * box16_phys
            + 2.2 * box16_ggx
            + alpha_loss
            + 2.8 * micro_rms
            + 1.6 * micro_sharp
            + 2.0 * crater_cov
            + 2.2 * swd_loss
            + rate_term
        )
        metrics = {
            "total": float(total.detach()),
            "phys_1px": float(phys_1px.detach()),
            "ggx_1px": float(ggx_1px.detach()),
            "grad_sharp": float((grad_phys + grad_ggx).detach()),
            "box4_phys": float(box4_phys.detach()),
            "micro_rms": float(micro_rms.detach()),
            "ot": float(swd_loss.detach()),
            "alpha": float(alpha_loss.detach()),
            "rate_proxy": float(rate_proxy.detach()),
        }
        return total, metrics
