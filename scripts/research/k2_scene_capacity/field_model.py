"""One scene-shared native-texel field with paid group calibration.

Original Henzler MLP body/head, original lrelu branch, and the separately
qualified stereographic geometry and stable scalar operator are composed here.
"""
from __future__ import annotations
import types
import numpy as np
import torch
from torch import nn
from g_model import original_mlp_class
from g_physics import linear_to_srgb
from joint_model import features_numpy, groups_to_nchw
from field_scalar_torch import calibrate

FORMAT = "oegproc-shared-leaf-field-training-v1"
PROTOCOL = "0008a89e95accc652e17f385f4cc22085a04a0c8"


def decode_head(raw, roots, constant_mask=None, constant_native=None):
    if raw.ndim != 3 or raw.shape[1:] != (16, 9) or roots.shape != (len(raw), 10):
        raise ValueError("Expected N16x9 raw head and N10 paid roots")
    if not bool(torch.isfinite(raw).all() & torch.isfinite(roots).all()):
        raise ValueError("Nonfinite shared field inputs")
    mean = roots[:, None, :2]
    sigma = roots[:, None, 2:3]
    if bool(((mean.double().square().sum(-1) > 1).any()) | ((sigma < 0) | (sigma > 1)).any()):
        raise ValueError("Invalid normal root")
    if bool(((roots[:, 3:] < 0) | (roots[:, 3:] > 1)).any()):
        raise ValueError("Invalid bounded scalar root")
    raw_q = raw[..., :2]
    scale = raw_q.abs().amax(dim=(1, 2), keepdim=True)
    scaled = raw_q / torch.where(scale > 0, scale, torch.ones_like(scale))
    centered = scaled - scaled.mean(1, keepdim=True)
    energy = centered.square().sum(2, keepdim=True).mean(1, keepdim=True)
    rms = torch.where(energy > 0, energy, torch.ones_like(energy)).sqrt()
    rms = torch.where(energy > 0, rms, torch.zeros_like(rms))
    if bool(((sigma > 0) & (rms == 0)).any()):
        raise ValueError("Positive dispersion with constant raw joint shape")
    normalized = centered / torch.where(rms > 0, rms, torch.ones_like(rms))
    delta = sigma * normalized
    a = delta.square().sum(2)
    b = (delta * mean).sum(2)
    c = (1 - mean.square().sum(2)).clamp_min(0)
    radicand = b.square() + a * c
    radical = torch.where(radicand > 0, radicand, torch.ones_like(radicand)).sqrt()
    radical = torch.where(radicand > 0, radical, torch.zeros_like(radical))
    denominator = radical + b
    positive = c / torch.where(denominator != 0, denominator, torch.ones_like(denominator))
    positive = torch.where(denominator != 0, positive, torch.zeros_like(positive))
    negative = (radical - b) / torch.where(a > 0, a, torch.ones_like(a))
    limits = torch.where(a > 0, torch.where(b >= 0, positive, negative), torch.full_like(a, float("inf")))
    contraction = limits.amin(1).clamp_max(1)
    points = mean + contraction[:, None, None] * delta
    squared = points.square().sum(2, keepdim=True)
    normals = torch.cat((2 * points, 1 - squared), dim=2) / (1 + squared)
    probability, logits, scalar_diag = calibrate(raw[..., 2:].transpose(1, 2), roots[:, 3:])
    scalars = probability.transpose(1, 2)
    rgb = linear_to_srgb(scalars[..., :3])
    network = torch.cat((rgb, (normals[..., :2] + 1) * .5, scalars[..., 3:]), dim=2)
    if constant_mask is not None:
        values = constant_native.clone()
        values[3:5] = (values[3:5] + 1) * .5
        network = torch.where(constant_mask[None, None], values[None, None], network)
    actual_rms = (points - mean).square().sum(2).mean(1).sqrt()
    return network, {"lambda": contraction, "actual_p_rms": actual_rms,
        "source_p_rms": roots[:, 2], "points": points, "normal_XYZ": normals,
        "linear_scalars": scalars, "scalar_logits": logits.transpose(1, 2),
        "scalar_interior": scalar_diag["interior"], "scalar": scalar_diag}


def original_block(inputs, hidden, blocks, outputs):
    config = types.SimpleNamespace(n_max_features=hidden, n_blocks=blocks,
        dropout_ratio=0., non_linearity="lrelu", bias=True, encoding=64, noise=96,
        shape_in=[[inputs, 1, 1]], shape_out=[[outputs, 1, 1]])
    return original_mlp_class()(None, config)


class FieldG(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = original_block(250, 256, 3, 64)
        self.head = original_block(160, 32, 0, 9)

    def forward_head(self, features, leaf_noise):
        if features.ndim != 2 or features.shape[1] != 250 or leaf_noise.shape != (len(features), 16, 96):
            raise ValueError("Expected N250 group features and N16x96 noise")
        body = self.body(features[:, :, None, None])[:, :, 0, 0]
        native = torch.cat((body[:, None].expand(-1, 16, -1), leaf_noise), dim=2)
        raw = self.head(native.reshape(-1, 160, 1, 1))[:, :, 0, 0].reshape(-1, 16, 9)
        return raw, body

    def forward(self, features, roots, leaf_noise, constant_mask=None, constant_native=None):
        raw, body = self.forward_head(features, leaf_noise)
        values, diag = decode_head(raw, roots, constant_mask, constant_native)
        diag.update(body64=body, raw_leaf9=raw)
        return values, diag

    def numpy_layers(self):
        result = {}
        for name in ("body", "head"):
            mlp = getattr(self, name)
            blocks = [mlp.first_conv, *mlp.res_blocks, mlp.last_conv]
            result[name] = [(block.layer.weight.detach().cpu().numpy()[:, :, 0, 0].copy(),
                            block.layer.bias.detach().cpu().numpy().copy()) for block in blocks]
        return result
