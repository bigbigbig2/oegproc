"""One shared Henzler MLP generating all sixteen physical children jointly."""
from __future__ import annotations

import types

import numpy as np
import torch
from torch import nn

from g_model import original_mlp_class
from g_physics import linear_to_srgb

FORMAT = "oegproc-joint16-training-v1"
PROTOCOL = "9b895470266f59316a5993bf9baae9bdac7a2d2e"
FEATURE_ORDER = ["style64", "octave_seed_nearest_bilinear48", "octave_seed_dNativeXY48", "context90"]


def decode_head(head, roots, constant_mask=None, constant_native=None):
    if head.ndim != 2 or head.shape[1] != 137 or roots.shape != (len(head), 10):
        raise ValueError("Expected N137 joint heads and N10 paid roots")
    if not bool(torch.isfinite(head).all() & torch.isfinite(roots).all()):
        raise ValueError("Nonfinite joint inputs")
    mean = roots[:, None, :2]
    sigma = roots[:, None, 2:3]
    if bool(((mean.double().square().sum(-1) > 1).any()) | ((sigma < 0) | (sigma > 1)).any()):
        raise ValueError("Invalid normal root")
    if bool(((roots[:, 3:] < 0) | (roots[:, 3:] > 1)).any()):
        raise ValueError("Invalid bounded scalar root")
    raw_q = head[:, :32].reshape(-1, 16, 2)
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
    shapes = head[:, 32:].tanh().reshape(-1, 15, 7)
    scalars = roots[:, None, 3:]
    offset = 0
    for nodes in (1, 2, 4, 8):
        difference = shapes[:, offset:offset + nodes] * torch.minimum(scalars, 1 - scalars)
        scalars = torch.stack((scalars + difference, scalars - difference), dim=2).reshape(-1, nodes * 2, 7)
        offset += nodes
    rgb = linear_to_srgb(scalars[..., :3])
    network = torch.cat((rgb, (normals[..., :2] + 1) * .5, scalars[..., 3:]), dim=2)
    if constant_mask is not None:
        values = constant_native.clone()
        values[3:5] = (values[3:5] + 1) * .5
        network = torch.where(constant_mask[None, None], values[None, None], network)
    actual_rms = (points - mean).square().sum(2).mean(1).sqrt()
    return network, {"lambda": contraction, "actual_p_rms": actual_rms,
                     "source_p_rms": roots[:, 2], "points": points,
                     "normal_XYZ": normals, "linear_scalars": scalars}


class JointG(nn.Module):
    def __init__(self):
        super().__init__()
        config = types.SimpleNamespace(n_max_features=256, n_blocks=3, dropout_ratio=0.,
                                       non_linearity="relu", bias=True, encoding=64, noise=96,
                                       shape_in=[[250, 32, 32]], shape_out=[[137, 32, 32]])
        self.mlp = original_mlp_class()(None, config)

    def forward_head(self, features):
        if features.ndim != 2 or features.shape[1] != 250:
            raise ValueError("Expected N250 input groups")
        return self.mlp(features[:, :, None, None])[:, :, 0, 0]

    def forward(self, features, root10, constant_mask=None, constant_native=None):
        head = self.forward_head(features)
        output, diagnostics = decode_head(head, root10, constant_mask, constant_native)
        diagnostics["head"] = head
        return output, diagnostics

    def numpy_layers(self):
        blocks = [self.mlp.first_conv, *self.mlp.res_blocks, self.mlp.last_conv]
        return [(block.layer.weight.detach().cpu().numpy()[:, :, 0, 0].copy(),
                 block.layer.bias.detach().cpu().numpy().copy()) for block in blocks]


def features_numpy(style, noise, context90):
    noise = np.asarray(noise, dtype=np.float32)
    count = len(noise)
    if noise.shape != (count, 8, 3, 4) or np.shape(context90) != (count, 90):
        raise ValueError("Expected joint noise N8x3x4 and context N90")
    values = [np.broadcast_to(np.asarray(style, dtype=np.float32), (count, 64)),
              noise[..., :2].reshape(count, 48), noise[..., 2:].reshape(count, 48),
              np.asarray(context90, dtype=np.float32)]
    return np.concatenate(values, axis=1)


def groups_to_nchw(values, height=128, width=128):
    if values.shape != (height // 4 * (width // 4), 16, 9):
        raise ValueError("Group count does not match native tile")
    return values.reshape(height // 4, width // 4, 4, 4, 9).permute(4, 0, 2, 1, 3).reshape(1, 9, height, width)
