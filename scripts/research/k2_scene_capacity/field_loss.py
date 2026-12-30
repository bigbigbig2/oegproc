"""Source-only complete ordered physical patch objective, protocol 0008a89.

GeomLoss is called unchanged through its public tensorized balanced branch.
Source units are frozen per unique owner. No private renderer input is read.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from geomloss import SamplesLoss
from geomloss.sinkhorn_divergence import max_diameter
from g_dataset import reference
from g_physics import canonical_normal, srgb_to_linear

SIZES = (1, 2, 4, 8)
BLUR = .1
EXECUTION_PROTOCOL = "9b1c5bf11bc5525f40a26908042d04143fc53756"
PADDED_DIM = 10 * max(SIZES) ** 2
FIELDS = ("linear_R", "linear_G", "linear_B", "Nx", "Ny", "Nz", "AO", "roughness", "metallic", "Aux")


def physical10(value):
    return torch.cat((srgb_to_linear(value[:, :3]), canonical_normal(value), value[:, 5:]), dim=1)


def origins(rng, height, width, size):
    """Sixteen valid native starts per 4x4 phase, without tile wrap."""
    coordinates = []
    for py in range(4):
        for px in range(4):
            xs = np.arange(px, width - size + 1, 4)
            ys = np.arange(py, height - size + 1, 4)
            if len(xs) == 0 or len(ys) == 0:
                raise ValueError("Tile cannot provide all sixteen starting phases")
            x = xs[rng.integers(len(xs), size=16)]
            y = ys[rng.integers(len(ys), size=16)]
            coordinates.append(np.stack((x, y), axis=1))
    return np.concatenate(coordinates)


def patches(fields, xy, size):
    if fields.ndim != 4 or fields.shape[0:2] != (1, 10):
        raise ValueError("Expected one complete physical10 tile")
    starts = torch.as_tensor(xy, device=fields.device, dtype=torch.long)
    axis = torch.arange(size, device=fields.device)
    y = starts[:, 1, None, None] + axis[None, :, None]
    x = starts[:, 0, None, None] + axis[None, None, :]
    values = fields[0].permute(1, 2, 0)[y, x]
    return values.reshape(len(starts), -1) / math.sqrt(10 * size * size)


def transport(source, candidate, diameter=None):
    if diameter is None:
        diameter = max(max_diameter(source.detach(), candidate.detach()), BLUR)
    solver = SamplesLoss(loss="sinkhorn", p=2, blur=BLUR, reach=None, scaling=.99,
                         debias=True, backend="tensorized", diameter=diameter)
    return solver(candidate, source)


class FieldSourceLoss(nn.Module):
    def __init__(self, scale_manifest):
        super().__init__()
        if importlib.metadata.version("geomloss") != "0.2.6":
            raise ValueError("Requires qualified GeomLoss0.2.6")
        self.scale_path = Path(scale_manifest).resolve()
        manifest = json.loads(self.scale_path.read_bytes())
        if manifest.get("format") != "OEG_FIELD_SOURCE_SCALE_V1" or not manifest.get("complete_cohort"):
            raise ValueError("Unexpected source units format")
        self.owners = manifest["owners"]
        if len(self.owners) != 58 or sum(row["count"] for row in self.owners.values()) != 390074368:
            raise ValueError("Source units do not cover the complete unique-owner cohort")
        self.scale_reference = reference(self.scale_path)
        for row in self.owners.values():
            mean, scale = np.asarray(row["mean10"]), np.asarray(row["scale10"])
            if mean.shape != (10,) or scale.shape != (10,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Invalid frozen source units")

    def source_identity(self):
        import g_physics
        modules = [importlib.import_module(name) for name in
                   ("geomloss.samples_loss", "geomloss.sinkhorn_divergence", "geomloss.sinkhorn_samples", "geomloss.utils")]
        return {"scale_manifest": self.scale_reference, "code": reference(__file__),
                "execution_protocol_commit": EXECUTION_PROTOCOL,
                "physical_conversion": reference(g_physics.__file__),
                "providers": {module.__name__: reference(module.__file__) for module in modules},
                "config": {"sizes": list(SIZES), "count": 256, "per_phase": 16,
                    "blur": BLUR, "scaling": .99, "p": 2, "debias": True,
                    "diameter": "max(four_original_bbox_diameters, blur)", "alpha_weight": 1.,
                    "execution": "Original independent batched tensorized distributions, complete vectors zero-padded640",
                    "padded_dimension": PADDED_DIM}}

    def forward(self, candidate, target, semantics, owner, rng, diagnostics, constant_mask9):
        if candidate.shape != target.shape or candidate.shape != (1, 9, 128, 128):
            raise ValueError("Training requires paired native128 nine-channel tiles")
        units = self.owners[str(owner)]
        mean = candidate.new_tensor(units["mean10"])[None, :, None, None]
        scale = candidate.new_tensor(units["scale10"])[None, :, None, None]
        source = (physical10(target) - mean) / scale
        generated = (physical10(candidate) - mean) / scale
        source_clouds, generated_clouds = [], []
        diameter = BLUR
        for size in SIZES:
            xy = origins(rng, 128, 128, size)
            x, y = patches(source, xy, size), patches(generated, xy, size)
            diameter = max(diameter, max_diameter(x.detach(), y.detach()))
            source_clouds.append(F.pad(x, (0, PADDED_DIM - x.shape[1])))
            generated_clouds.append(F.pad(y, (0, PADDED_DIM - y.shape[1])))
        scores = transport(torch.stack(source_clouds), torch.stack(generated_clouds), diameter)
        terms = {"ordered_patch_" + str(size): value for size, value in zip(SIZES, scores.unbind())}
        objective = scores.mean()
        alpha = candidate.sum() * 0
        if semantics["alpha_mode"] in ("MASK", "BLEND") and not bool(constant_mask9[8]):
            interior = diagnostics["scalar_interior"][:, 6]
            if bool(interior.any()):
                alpha_target = target[0, 8].reshape(32, 4, 32, 4).permute(0, 2, 1, 3).reshape(-1, 16)
                logits = diagnostics["scalar_logits"][:, :, 6]
                alpha = F.binary_cross_entropy_with_logits(logits[interior], alpha_target[interior])
        terms["alpha_bce"] = alpha
        terms["ordered_patch_mean"] = objective
        return objective + alpha, terms
