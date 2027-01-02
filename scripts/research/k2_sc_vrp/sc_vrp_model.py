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
    ROTATED_PCG_OCTAVES,
    Y4_CHANNELS,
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


class SCVRPSharedDecoder(nn.Module):
    """Zero-BatchNorm, padding=0 finite-support (6px <= 8px moat), <=150 KiB FP16 scene-shared decoder."""

    def __init__(self, body_ch: int = 64, render_ch: int = 32, bottleneck_ch: int = 16, fine_ch: int = 32):
        super().__init__()
        in_ch = Y4_CHANNELS + Z16_CHANNELS  # 24
        self.up0 = nn.Conv2d(in_ch, body_ch, 1, bias=True)

        # PULSE DCB (padding=0 on 3x3 depthwise conv2, mlp_ratio=2.0, zero RMSNorm/BatchNorm)
        self.dcb_conv1 = nn.Conv2d(body_ch, body_ch, 1, bias=True)
        self.dcb_conv2 = nn.Conv2d(body_ch, body_ch, 3, padding=0, groups=body_ch, bias=True)
        self.dcb_conv3 = nn.Conv2d(body_ch, body_ch, 1, bias=True)
        self.dcb_conv4 = nn.Conv2d(body_ch, body_ch * 2, 1, bias=True)
        self.dcb_conv5 = nn.Conv2d(body_ch * 2, body_ch, 1, bias=True)

        # PULSE AdaLNRenderer (PixelShuffle(4))
        self.ren_latent_upsample = nn.Conv2d(Y4_CHANNELS, bottleneck_ch * 16, 1, bias=True)
        self.ren_input_proj = nn.Conv2d(bottleneck_ch, render_ch, 1, bias=False)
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
        # Start residual branches gentle and head at zero so Step 0 reproduces exact /4 physical base!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Start PCG gate softly off (-1.0 -> LeakyHardSigmoid = 0.0, with leaky slope 0.002 -> wakes smoothly)
        nn.init.zeros_(self.pcg_gate.weight)
        nn.init.constant_(self.pcg_gate.bias, -0.25)

        # Exact semantic mapping from meso8 [R(0), G(1), B(2), sx(3), sy(4), Rough(5), Metal(6), Aux(7)]
        # to raw10 [dh(0), sx(1), sy(2), R(3), G(4), B(5), AO(6), Rough(7), Metal(8), Aux(9)]
        with torch.no_grad():
            self.direct_skip.weight.zero_()
            self.direct_skip.weight[1, 3, 0, 0] = 1.0  # sx
            self.direct_skip.weight[2, 4, 0, 0] = 1.0  # sy
            self.direct_skip.weight[3, 0, 0, 0] = 1.0  # R
            self.direct_skip.weight[4, 1, 0, 0] = 1.0  # G
            self.direct_skip.weight[5, 2, 0, 0] = 1.0  # B
            self.direct_skip.weight[7, 5, 0, 0] = 1.0  # Rough
            self.direct_skip.weight[8, 6, 0, 0] = 1.0  # Metal
            self.direct_skip.weight[9, 7, 0, 0] = 1.0  # Aux

    def ordered_tensor_map(self) -> list[tuple[str, torch.Tensor]]:
        return [
            ("up0.weight", self.up0.weight), ("up0.bias", self.up0.bias),
            ("dcb.conv1.weight", self.dcb_conv1.weight), ("dcb.conv1.bias", self.dcb_conv1.bias),
            ("dcb.conv2.weight", self.dcb_conv2.weight), ("dcb.conv2.bias", self.dcb_conv2.bias),
            ("dcb.conv3.weight", self.dcb_conv3.weight), ("dcb.conv3.bias", self.dcb_conv3.bias),
            ("dcb.conv4.weight", self.dcb_conv4.weight), ("dcb.conv4.bias", self.dcb_conv4.bias),
            ("dcb.conv5.weight", self.dcb_conv5.weight), ("dcb.conv5.bias", self.dcb_conv5.bias),
            ("renderer.latent_upsample.weight", self.ren_latent_upsample.weight),
            ("renderer.latent_upsample.bias", self.ren_latent_upsample.bias),
            ("renderer.input_proj.weight", self.ren_input_proj.weight),
            ("renderer.position_bias", self.ren_position_bias),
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
        ]

    @torch.no_grad()
    def snap_weights_to_fp16_(self) -> None:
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

    def forward_raw10(self, feat24_win: torch.Tensor, pcg12_280: torch.Tensor, *, fp16_ste: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

        gated_pcg = leaky_hard_sigmoid(c1(cond, self.pcg_gate)) * pcg12_280
        f_in = c1(torch.cat((x, gated_pcg), dim=1), self.fine_in)
        f_dw = hard_gelu(dw3(f_in, self.fine_dw))
        f_feat = f_in[:, :, 1:-1, 1:-1] + f_dw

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
        fp16_ste: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (unorm9 [B,9,H,W], aux_logit [B,1,H,W]) matching UNORM network convention."""
        core, gx, gy = self.forward_raw10(feat24_win, pcg12_280, fp16_ste=fp16_ste)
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
    ):
        super().__init__()
        self.material = int(material)
        self.owner = int(owner)
        self.native_shape = [int(x) for x in native_shape]
        self.source_semantics = dict(source_semantics)
        self.pcg_seeds_u32 = [int(s) & MASK32 for s in pcg_seeds_u32]
        h, w, _ = self.native_shape
        self.h4, self.w4 = h // 4, w // 4
        self.h16, self.w16 = h // 16, w // 16

        self.z16 = nn.Parameter(torch.zeros(1, Z16_CHANNELS, self.h16, self.w16))
        self.y4 = nn.Parameter(torch.zeros(1, Y4_CHANNELS, self.h4, self.w4))

        step_z = np.full(Z16_CHANNELS, step_z_base, dtype=np.float16)
        step_y = np.array([step_y_meso] * MESO_CHANNELS + [step_y_fine] * FINE_CHANNELS, dtype=np.float16)
        self.register_buffer("step_z", torch.from_numpy(step_z.astype(np.float32)).view(1, Z16_CHANNELS, 1, 1))
        self.register_buffer("step_y", torch.from_numpy(step_y.astype(np.float32)).view(1, Y4_CHANNELS, 1, 1))
        self.step_z_fp16 = [float(x) for x in step_z]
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
        # Constant channels in meso8 [R(0),G(1),B(2),sx(3),sy(4),Rough(5),Metal(6),Aux(7)]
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

                meso8 = torch.cat((logit7[:, 0:3], sx, sy, logit7[:, 4:7]), dim=1)
                m4 = F.avg_pool2d(meso8, 4, 4)
                m16 = F.avg_pool2d(m4, 4, 4)
                res4 = m4 - m16.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)

                y4_s, y4_e = y0 // 4, (y0 + sh) // 4
                x4_s, x4_e = x0 // 4, (x0 + sw) // 4
                y16_s, y16_e = y0 // 16, (y0 + sh) // 16
                x16_s, x16_e = x0 // 16, (x0 + sw) // 16

                self.z16.data[:, :, y16_s:y16_e, x16_s:x16_e] = m16.to(dev) * self.meso_chan_mask
                self.y4.data[:, :MESO_CHANNELS, y4_s:y4_e, x4_s:x4_e] = res4.to(dev) * self.meso_chan_mask
                if is_mask_mode:
                    fg_cell = F.max_pool2d((sub[:, 8:9] >= 0.02).float(), 4, 4)
                    fg_grid4[:, :, y4_s:y4_e, x4_s:x4_e] = fg_cell

        if is_mask_mode:
            # Dilate /4 foreground cells by 3 cells (12 native px >= 8px Halo + OIIO bilinear moat) with circular wrap
            padded = F.pad(fg_grid4, (3, 3, 3, 3), mode="circular")
            dil4 = F.max_pool2d(padded, kernel_size=7, stride=1, padding=0)
            self.active_y4.copy_(dil4.to(dev))
            self.active_z16.copy_(F.max_pool2d(dil4, 4, 4).to(dev))

        if uv_safe_mask_4 is not None:
            uv_t = torch.from_numpy(uv_safe_mask_4.astype(np.float32)).view(1, 1, self.h4, self.w4).to(dev)
            self.active_y4.mul_(uv_t)
            self.active_z16.mul_(F.max_pool2d(uv_t, 4, 4))

        self.enforce_support_constraints_()

    @torch.no_grad()
    def enforce_support_constraints_(self) -> None:
        is_mask_mode = (self.source_semantics.get("alpha_mode") == "MASK")
        self.z16.data.mul_(self.meso_chan_mask)
        self.y4.data[:, :MESO_CHANNELS].mul_(self.meso_chan_mask)
        if is_mask_mode:
            # Outside foreground+12px moat, zero Y4 and clamp Z16 to clean transparent background (Aux logit = -1.5 -> sigmoid(-6)=0.0025)
            self.y4.data.mul_(self.active_y4)
            bg_vec = torch.zeros(1, Z16_CHANNELS, 1, 1, device=self.z16.device)
            bg_vec[0, 7, 0, 0] = -1.5
            self.z16.data.copy_(self.z16.data * self.active_z16 + bg_vec * (1.0 - self.active_z16))
        else:
            self.y4.data.mul_(self.active_y4)
            self.z16.data.mul_(self.active_z16)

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
            yq = torch.round(y / self.step_y).clamp(-32767.0, 32767.0) * self.step_y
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
        """Gather (1, 24, h4+4, w4+4) window matching MaterialChunkReader.gather_latent_window 1-to-1."""
        z, y = self.quantize_latents(mode=mode, noise_scale=noise_scale)
        h4, w4 = h_out // 4, w_out // 4
        cy4_start = (y0 // 4) - 2
        cx4_start = (x0 // 4) - 2
        ys4 = torch.arange(cy4_start, cy4_start + h4 + 4, device=z.device) % self.h4
        xs4 = torch.arange(cx4_start, cx4_start + w4 + 4, device=z.device) % self.w4
        ys16 = torch.div(ys4, 4, rounding_mode="floor")
        xs16 = torch.div(xs4, 4, rounding_mode="floor")

        y_win = y[:, :, ys4][:, :, :, xs4]
        z_win = z[:, :, ys16][:, :, :, xs16]
        return torch.cat((y_win, z_win), dim=1)

    @torch.no_grad()
    def export_quantized_int16(self, deadzone_fine_thresh: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        self.enforce_support_constraints_()
        z_raw = (self.z16 / self.step_z).detach().cpu().numpy()[0]
        y_raw = (self.y4 / self.step_y).detach().cpu().numpy()[0]
        zq = np.clip(np.round(z_raw), -32767, 32767).astype(np.int16)
        if deadzone_fine_thresh > 0.5:
            fine = y_raw[MESO_CHANNELS:]
            fine = np.where(np.abs(fine) < deadzone_fine_thresh, 0.0, fine)
            y_raw[MESO_CHANNELS:] = fine
        yq = np.clip(np.round(y_raw), -32767, 32767).astype(np.int16)
        return zq, yq

    def header_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "owner": self.owner,
            "native_shape": self.native_shape,
            "const_mask9": [bool(x) for x in self.mask9.detach().cpu().numpy().tolist()],
            "const_values9": [float(x) for x in self.const_native9.tolist()],
            "ranges_lo7": [float(x) for x in self.lo7.detach().cpu().numpy().tolist()],
            "ranges_hi7": [float(x) for x in self.hi7.detach().cpu().numpy().tolist()],
            "pcg_seeds_u32": self.pcg_seeds_u32,
            "step_z_fp16": self.step_z_fp16,
            "step_y_fp16": self.step_y_fp16,
        }


# ---------------------------------------------------------------------------
# 5. Source-Only Bandwidth-Split 8-Light GGX + Gradient + Sharpened Sinkhorn Loss
# ---------------------------------------------------------------------------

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
    """Bandwidth-split physical & optical loss + variable-rate Laplace sparsity penalty."""

    def __init__(self, blur: float = 0.025):
        super().__init__()
        self.sizes = (1, 2, 4)
        self.ot_solver = SamplesLoss("sinkhorn", p=2, blur=blur, scaling=0.9, debias=True, backend="tensorized")
        # Channel rate weights across Y4 (gentle on meso 0..7, stronger sparsity on fine sub-cell 8..15)
        y_weights = [0.35] * MESO_CHANNELS + [1.15] * FINE_CHANNELS
        self.register_buffer("y_rate_weights", torch.tensor(y_weights, dtype=torch.float32).view(1, Y4_CHANNELS, 1, 1))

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
        rate_lambda: float = 2e-4,
        include_ot: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        p10_c = physical10_torch(cand_unorm9)
        p10_t = physical10_torch(targ_unorm9)
        ggx_c = eight_light_ggx_render(cand_unorm9)
        with torch.no_grad():
            ggx_t = eight_light_ggx_render(targ_unorm9)
            # Local sub-4px structural activity weight in [0.30, 1.0]
            p10_box = F.avg_pool2d(p10_t, 4, 4).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
            sub_act = (p10_t - p10_box).abs().mean(dim=1, keepdim=True)
            norm_act = sub_act / (sub_act.mean(dim=(2, 3), keepdim=True) + 1e-4)
            w_struct = (0.30 + 0.70 * (norm_act / (1.0 + norm_act))).clamp(0.30, 1.0)

            # Foreground support mask for MASK materials (dilated by 6 px so silhouette edge + OIIO bilinear moat are full weight)
            fg_weights = []
            for b_idx, is_m in enumerate(is_mask_batch):
                if is_m:
                    fg = (targ_unorm9[b_idx:b_idx + 1, 8:9] >= 0.02).float()
                    fg_dil = F.max_pool2d(fg, kernel_size=13, stride=1, padding=6)
                    fg_weights.append(0.95 * fg_dil + 0.05)
                else:
                    fg_weights.append(torch.ones_like(w_struct[b_idx:b_idx + 1]))
            w_fg = torch.cat(fg_weights, dim=0)
            w_pix = w_struct * w_fg

        # 1. Weighted 1-px physical + 8-light GGX + 1-px spatial gradient sharpness
        phys_1px = ((p10_c - p10_t).abs() * w_pix).mean()
        ggx_1px = ((ggx_c - ggx_t).abs() * w_pix).mean()
        grad_phys = self._grad_l1(p10_c[:, :6], p10_t[:, :6], w_fg)
        grad_ggx = self._grad_l1(ggx_c, ggx_t, w_fg)

        # 2. Multi-scale 2x2 & 4x4 box conservation (zero macro drift, no phase ambiguity penalty)
        w_fg4 = F.avg_pool2d(w_fg, 4, 4)
        box4_phys = ((F.avg_pool2d(p10_c, 4, 4) - F.avg_pool2d(p10_t, 4, 4)).abs() * w_fg4).mean()
        box4_ggx = ((F.avg_pool2d(ggx_c, 4, 4) - F.avg_pool2d(ggx_t, 4, 4)).abs() * w_fg4).mean()
        box2_phys = (F.avg_pool2d(p10_c, 2, 2) - F.avg_pool2d(p10_t, 2, 2)).abs().mean()

        # 3. MASK silhouette exactness (full canvas BCE + L1 on Aux channel)
        alpha_loss = torch.zeros((), device=cand_unorm9.device)
        mask_indices = [i for i, flag in enumerate(is_mask_batch) if flag]
        if mask_indices:
            idx_t = torch.tensor(mask_indices, device=cand_unorm9.device)
            a_targ = targ_unorm9[idx_t, 8:9].clamp(0.0, 1.0)
            a_bce = F.binary_cross_entropy_with_logits(aux_logit[idx_t], a_targ)
            a_l1 = (cand_unorm9[idx_t, 8:9] - a_targ).abs().mean()
            alpha_loss = 0.25 * a_bce + 2.5 * a_l1

        # 4. Local-std sharpened multi-scale Sinkhorn OT on stationary/active patches
        ot_loss = torch.zeros((), device=cand_unorm9.device)
        if include_ot:
            std10 = p10_t.detach().std(dim=(2, 3), keepdim=True).clamp_min(4e-3)
            nc = (p10_c * w_fg) / std10
            nt = (p10_t * w_fg) / std10
            bsz, _, h, w = nc.shape
            c_batches, t_batches = [], []
            for s in self.sizes:
                span_h, span_w = h - s + 1, w - s + 1
                idx_rand = torch.randint(0, span_h * span_w, (bsz, 128), device=nc.device)
                uf_c = F.unfold(nc, kernel_size=s)  # (B, 10*s*s, N)
                uf_t = F.unfold(nt, kernel_size=s)
                gather_idx = idx_rand.unsqueeze(1).expand(-1, 10 * s * s, -1)
                cp = torch.gather(uf_c, 2, gather_idx).transpose(1, 2) * (1.0 / math.sqrt(10.0 * s * s))
                tp = torch.gather(uf_t, 2, gather_idx).transpose(1, 2) * (1.0 / math.sqrt(10.0 * s * s))
                c_batches.append(F.pad(cp, (0, 160 - 10 * s * s)))
                t_batches.append(F.pad(tp, (0, 160 - 10 * s * s)))
            ot_loss = self.ot_solver(torch.cat(c_batches, dim=0), torch.cat(t_batches, dim=0)).mean()

        # 5. Variable-rate Laplace sparsity proxy on normalized (Y4, Z16)
        y_win = feat24_win[:, :Y4_CHANNELS] / step_y_batch
        z_win = feat24_win[:, Y4_CHANNELS:] / step_z_batch
        rate_proxy = (y_win.abs() * self.y_rate_weights).mean() + 0.25 * z_win.abs().mean()
        rate_term = float(rate_lambda) * rate_proxy

        total = (
            2.5 * phys_1px
            + 2.2 * ggx_1px
            + 1.6 * grad_phys
            + 1.4 * grad_ggx
            + 2.0 * box4_phys
            + 1.5 * box4_ggx
            + 0.8 * box2_phys
            + alpha_loss
            + 0.12 * ot_loss
            + rate_term
        )
        metrics = {
            "total": float(total.detach()),
            "phys_1px": float(phys_1px.detach()),
            "ggx_1px": float(ggx_1px.detach()),
            "grad_sharp": float((grad_phys + grad_ggx).detach()),
            "box4_phys": float(box4_phys.detach()),
            "ot": float(ot_loss.detach()),
            "alpha": float(alpha_loss.detach()),
            "rate_proxy": float(rate_proxy.detach()),
        }
        return total, metrics
