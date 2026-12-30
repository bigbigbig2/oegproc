"""Offline autograd composition of paid physical scalar range units."""
from __future__ import annotations

import torch
from field_model import decode_head
from field_scalar import CAP
from g_physics import linear_to_srgb


def decode(y, roots, bounds, constant_mask=None, constant_native=None):
    if y.dtype not in (torch.float32, torch.float64) or y.ndim != 3 or y.shape[1:] != (16, 9):
        raise ValueError("Expected floating N16x9 Tanh output")
    bounds = torch.as_tensor(bounds, dtype=y.dtype, device=y.device)
    if bounds.shape != (2, 7) or not bool(torch.isfinite(bounds).all()) or bool(torch.any((bounds < 0) | (bounds > 1))) or bool(torch.any(bounds[1] < bounds[0])):
        raise ValueError("Invalid physical min/max bounds")
    if not bool(torch.isfinite(y).all()) or bool(torch.any(y.abs() > 1)):
        raise ValueError("Generator Tanh outputs must be finite in [-1,1]")
    delta = bounds[1] - bounds[0]
    constant = delta == 0
    if bool(torch.any(roots[:, 3:][:, constant] != 0)):
        raise ValueError("Constant-range normalized means must be exactly zero")
    raw = torch.cat((y[..., :2], (2 * CAP) * y[..., 2:]), dim=-1)
    unused, diag = decode_head(raw, roots)
    unit = diag["linear_scalars"]
    physical = bounds[0] + delta * unit
    physical = torch.where(constant[None, None], bounds[0], physical)
    values = torch.cat((linear_to_srgb(physical[..., :3]), (diag["normal_XYZ"][..., :2] + 1) * .5, physical[..., 3:]), dim=-1)
    if constant_mask is not None:
        native = constant_native.clone()
        native[3:5] = (native[3:5] + 1) * .5
        values = torch.where(constant_mask[None, None], native[None, None], values)
    diag.update(unit_scalars=unit, linear_scalars=physical, constant_range7=constant, range_delta7=delta)
    return values, diag
