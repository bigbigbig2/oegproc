"""Native rectangular, genuinely shared AFNTC capacity reference.

The vendored MIT implementation is unchanged. The shared decoder differs only
in the terminal nine-channel shape. Local sampling avoids the author's full
image circular-pad allocation and is qualified against that original branch.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Mapping

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
UPSTREAM_PATH = HERE / "upstream" / "afntc_codec.py"
UPSTREAM_REVISION = "b59e5f8e57533a9364c2802467d243210a0dd8ee"
MODEL_FORMAT = "oegproc-scene-capacity-training-v1"
LATENT_SPECS = {"fine": (8, 2), "coarse": (4, 8)}

_module_name = "_oegproc_scene_capacity_original_afntc"
if _module_name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_module_name, UPSTREAM_PATH)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load vendored AFNTC at {UPSTREAM_PATH}")
    _upstream = importlib.util.module_from_spec(_spec)
    sys.modules[_module_name] = _upstream
    _spec.loader.exec_module(_upstream)
else:
    _upstream = sys.modules[_module_name]

original_sample_periodic_bilinear = _upstream.sample_periodic_bilinear
quantize_ste_u8grid = _upstream.quantize_ste_u8grid


def build_shared_decoder() -> nn.Module:
    """One original ReLU MLP, 15 -> 64 -> 64 -> 64 -> 9, no private state."""
    config = _upstream.AFNTCConfig(
        mlp_hidden=64, mlp_layers=3, activation="relu",
        use_skip=False, use_film=False, direct_skip=False, normal_mode="xy_direct",
    )
    decoder = _upstream.AFNTCDecoderMLP(15, 3, config)
    decoder.out_layer = nn.Linear(64, 9)
    return decoder


def make_latent_logits(
    native_shape: list[int] | tuple[int, ...],
    *,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Author's random logit initialization, with explicit rectangular sizes."""
    if len(native_shape) != 3 or native_shape[2] != 9:
        raise ValueError(f"Expected native HWC9 shape, got {native_shape}")
    height, width, _ = native_shape
    if height < 1 or width < 1:
        raise ValueError("Native dimensions must be positive")
    return {
        name: torch.randn(
            (1, channels, math.ceil(height / stride), math.ceil(width / stride)),
            generator=generator, dtype=torch.float32,
        ).mul_(0.25)
        for name, (channels, stride) in LATENT_SPECS.items()
    }


def sample_periodic_bilinear_local(
    texture: torch.Tensor, uv: torch.Tensor,
) -> torch.Tensor:
    """Same periodic texel-center convention, four directly gathered values."""
    if texture.ndim != 4 or texture.shape[0] != 1:
        raise ValueError("Texture must have shape [1,C,H,W]")
    if uv.ndim != 2 or uv.shape[1] != 2 or not uv.is_floating_point():
        raise ValueError("UV must be a floating [N,2] tensor")
    if min(texture.shape[1:]) < 1 or texture.device != uv.device:
        raise ValueError("Texture dimensions and UV device are inconsistent")
    height, width = texture.shape[-2:]
    wrapped = torch.remainder(uv, 1.0)
    position = wrapped * wrapped.new_tensor([width, height]) - 0.5
    lower = torch.floor(position)
    fraction = position - lower
    x0 = lower[:, 0].to(torch.int64).remainder(width)
    y0 = lower[:, 1].to(torch.int64).remainder(height)
    x1 = (x0 + 1).remainder(width)
    y1 = (y0 + 1).remainder(height)
    plane = texture[0]
    top_left = plane[:, y0, x0].transpose(0, 1)
    top_right = plane[:, y0, x1].transpose(0, 1)
    bottom_left = plane[:, y1, x0].transpose(0, 1)
    bottom_right = plane[:, y1, x1].transpose(0, 1)
    x_weight = fraction[:, 0:1]
    y_weight = fraction[:, 1:2]
    top = top_left * (1.0 - x_weight) + top_right * x_weight
    bottom = bottom_left * (1.0 - x_weight) + bottom_right * x_weight
    return top * (1.0 - y_weight) + bottom * y_weight


def sample_features(
    latent_logits: Mapping[str, torch.Tensor],
    uv: torch.Tensor,
    quantized: bool = False,
    sampler: str = "local",
) -> torch.Tensor:
    """Twelve sampled latent values in author-centered [-1,1] coordinates."""
    samplers = {
        "local": sample_periodic_bilinear_local,
        "original": original_sample_periodic_bilinear,
    }
    if sampler not in samplers:
        raise ValueError(f"Unknown sampler {sampler}")
    features = []
    for name, (channels, _) in LATENT_SPECS.items():
        logits = latent_logits[name]
        if logits.ndim != 4 or logits.shape[:2] != (1, channels):
            raise ValueError(f"Invalid {name} latent shape {list(logits.shape)}")
        # Sampling logits before sigmoid would change the author's algorithm.
        values = torch.sigmoid(logits)
        if quantized:
            values = quantize_ste_u8grid(values, 8)
        features.append(samplers[sampler](values, uv) * 2.0 - 1.0)
    return torch.cat(features, dim=-1)


def network_to_native(values: torch.Tensor) -> torch.Tensor:
    """Restore signed GL XY with explicit unit-disk radial projection."""
    xy = values[..., 3:5] * 2.0 - 1.0
    xy = xy / xy.square().sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
    return torch.cat([values[..., :3], xy, values[..., 5:]], dim=-1)


def native_to_network(values: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [values[..., :3], (values[..., 3:5] + 1.0) * 0.5, values[..., 5:]],
        dim=-1,
    )


def canonical_source_to_network(values: torch.Tensor) -> torch.Tensor:
    """Source objective in the canonical positive-Z physical normal direction.

    Matches the declared canonical physical conversion, with 1e-8 Z-squared
    floor. The frozen source arrays remain raw. In particular, signed XY that
    lies outside the unit disk represents a normalized near-tangent direction.
    All seven non-normal fields retain their exact input values.
    """
    if values.shape[-1] != 9:
        raise ValueError("Canonical source targets must contain nine fields")
    nx, ny = values[..., 3], values[..., 4]
    nz = (1.0 - nx * nx - ny * ny).clamp_min(1.e-8).sqrt()
    length = (nx * nx + ny * ny + nz * nz).sqrt()
    xy = torch.stack([nx / length, ny / length], dim=-1)
    return torch.cat([values[..., :3], xy * .5 + .5, values[..., 5:]], dim=-1)


def decode_points(
    shared_decoder: nn.Module,
    latent_logits: Mapping[str, torch.Tensor],
    uv: torch.Tensor,
    quantized: bool = False,
    sampler: str = "local",
    native: bool = True,
) -> torch.Tensor:
    features = sample_features(latent_logits, uv, quantized, sampler)
    condition = features.new_zeros((features.shape[0], 3))
    result = shared_decoder(torch.cat([features, condition], dim=-1), condition)
    projected = network_to_native(result)
    return projected if native else native_to_network(projected)
