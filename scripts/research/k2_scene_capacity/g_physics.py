"""Source-only surface-reflection proxy from fixed Khronos GGX integration.

Partial faithful Apache-2.0 port of glTF-IBL-Sampler filter.frag at
bd32f8a9ae502df5797ad18c705312eda247dbfd. Reuses its general-view LUT
PDF-cancelled weight, correlated Smith, GGX half-vector frame and cosine
sampling. Explicit adaptations are Sobol inputs, stable equivalent sampling
algebra, analytic lighting, exact zero-roughness mirror and canonical fields.

This models surface reflection and actual alpha compositing. Emissive and
transmission/refraction are outside this training proxy. Their paid semantics
remain the independent full 3D renderer's inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = Path(__file__).resolve().parent / "upstream/gltf_ibl_sampler"
REVISION = "bd32f8a9ae502df5797ad18c705312eda247dbfd"
ENV_SEED = 20261230
SOBOL_SEED = 20261230
VIEW_COSINES = (1., .5, .125)


def validate_nchw9(fields: torch.Tensor) -> None:
    if fields.ndim != 4 or fields.shape[1] != 9 or not fields.is_floating_point():
        raise ValueError("Expected floating NCHW canonical UNORM9 fields [B,9,H,W]")


def canonical_normal(fields: torch.Tensor) -> torch.Tensor:
    validate_nchw9(fields)
    nx, ny = fields[:, 3:4] * 2 - 1, fields[:, 4:5] * 2 - 1
    nz = (1. - nx * nx - ny * ny).clamp_min(1.e-8).sqrt()
    normal = torch.cat([nx, ny, nz], dim=1)
    return normal / normal.square().sum(1, keepdim=True).sqrt()


def srgb_to_linear(value: torch.Tensor) -> torch.Tensor:
    return torch.where(value <= .04045, value / 12.92, ((value + .055) / 1.055).pow(2.4))


def linear_to_srgb(value: torch.Tensor) -> torch.Tensor:
    # Inactive fractional-power branches must not produce an infinite derivative
    # at zero. Positive HDR values remain positive HDR, with no output clipping.
    high = value > .0031308
    power_input = torch.where(high, value, torch.ones_like(value))
    return torch.where(high, 1.055 * power_input.pow(1. / 2.4) - .055, 12.92 * value)


def unit(value: torch.Tensor) -> torch.Tensor:
    squared = value.square().sum(-1, keepdim=True)
    safe_squared = torch.where(squared > 0, squared, torch.ones_like(squared))
    return value / safe_squared.sqrt()


def generate_tbn(normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Khronos frame and its actual +/-Y degeneracy branch."""
    up = normal.new_tensor([0., 1., 0.]).expand_as(normal)
    north = normal.new_tensor([0., 0., 1.]).expand_as(normal)
    south = -north
    fallback = torch.where((normal[:, 1:2] > 0).expand_as(normal), north, south)
    up = torch.where(((1 - normal[:, 1:2].abs()) <= 1.e-7).expand_as(normal), fallback, up)
    tangent = unit(torch.linalg.cross(up, normal, dim=-1))
    return tangent, torch.linalg.cross(normal, tangent, dim=-1)


def schlick(f0: torch.Tensor, cosine: torch.Tensor) -> torch.Tensor:
    return f0 + (1 - f0) * (1 - cosine).clamp(0., 1.).pow(5)


def joint10(fields: torch.Tensor) -> torch.Tensor:
    """sRGB3, signed physical XYZ3, AO/R/M/Aux, at the same spatial points."""
    return torch.cat([fields[:, :3], canonical_normal(fields), fields[:, 5:]], dim=1)


class GGXEnvironment(nn.Module):
    def __init__(self, ray_count: int = 8, constant_environment: float | None = None):
        super().__init__()
        if ray_count < 1 or ray_count & (ray_count - 1):
            raise ValueError("Sobol ray count must be a positive power of two")
        engine = torch.quasirandom.SobolEngine(4, scramble=True, seed=SOBOL_SEED)
        self.register_buffer("sobol", engine.draw_base2(int(math.log2(ray_count)), dtype=torch.float64))
        generator = torch.Generator().manual_seed(ENV_SEED)
        directions = unit(torch.randn((4, 3), generator=generator, dtype=torch.float64))
        colors = .2375 * torch.rand((4, 3), generator=generator, dtype=torch.float64)
        if constant_environment is not None:
            colors.zero_()
        self.register_buffer("env_directions", directions)
        self.register_buffer("env_colors", colors)
        self.register_buffer("env_kappa", torch.tensor([4., 16., 64., 256.], dtype=torch.float64))
        self.constant = .05 if constant_environment is None else float(constant_environment)
        self.ray_count = ray_count

    def environment(self, direction: torch.Tensor) -> torch.Tensor:
        axes = self.env_directions.to(device=direction.device, dtype=direction.dtype)
        colors = self.env_colors.to(device=direction.device, dtype=direction.dtype)
        kappa = self.env_kappa.to(device=direction.device, dtype=direction.dtype)
        dots = (direction.unsqueeze(-2) * axes).sum(-1)
        lobes = torch.exp((dots - 1.) * kappa)
        return self.constant + (lobes.unsqueeze(-1) * colors).sum(-2)

    def view(self, fields: torch.Tensor, condition: Mapping | None = None) -> torch.Tensor:
        condition = {} if condition is None else condition
        index = int(condition.get("view_index", 0))
        if index not in (0, 1, 2) or int(condition.get("env_seed", ENV_SEED)) != ENV_SEED:
            raise ValueError("Condition differs from the fixed public source-lighting configuration")
        cosine = VIEW_COSINES[index]
        return fields.new_tensor([math.sqrt(1 - cosine * cosine), 0., cosine])

    def foreground(self, fields: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        validate_nchw9(fields)
        batch, _, height, width = fields.shape
        normal = canonical_normal(fields).permute(0, 2, 3, 1).reshape(-1, 3)
        values = fields.permute(0, 2, 3, 1).reshape(-1, 9)
        view = unit(view.to(device=fields.device, dtype=fields.dtype))
        if view.shape != (3,) or not bool(view.square().sum() > 0):
            raise ValueError("View must be a nonzero 3-vector")
        effective = srgb_to_linear(values[:, :3]) * values[:, 5:6]
        roughness, metallic = values[:, 6:7], values[:, 7:8]
        nov = (normal * view).sum(-1, keepdim=True)
        tangent, bitangent = generate_tbn(normal)
        xi = self.sobol.to(device=fields.device, dtype=fields.dtype)
        mirror = roughness == 0
        # The exact mirror branch is evaluated separately. Placeholder r=1 only
        # makes its unused generic branch safe, without flooring any positive r.
        work_r = torch.where(mirror, torch.ones_like(roughness), roughness)
        alpha = work_r.square()
        alpha_sq = alpha.square()
        u = xi[:, 1].unsqueeze(0)
        denominator = ((1 - u) + alpha_sq * u).sqrt()
        cosine = (1 - u).sqrt() / denominator
        sine = alpha * u.sqrt() / denominator
        phi = 2 * math.pi * xi[:, 0]
        half = unit(tangent[:, None] * (sine * phi.cos()).unsqueeze(-1)
                    + bitangent[:, None] * (sine * phi.sin()).unsqueeze(-1)
                    + normal[:, None] * cosine.unsqueeze(-1))
        voh = (half * view).sum(-1)
        light = unit(2 * voh.unsqueeze(-1) * half - view)
        nol = (normal[:, None] * light).sum(-1)
        noh = (normal[:, None] * half).sum(-1)
        valid = (nov > 0) & (nol > 0) & (noh > 0) & (voh > 0)
        safe_v = torch.where(valid, nov.expand_as(nol), torch.ones_like(nol))
        safe_l = torch.where(valid, nol, torch.ones_like(nol))
        safe_h = torch.where(valid, noh, torch.ones_like(noh))
        safe_vh = torch.where(valid, voh, torch.zeros_like(voh))
        # Four times the author's LUT V_pdf. The cancelled form avoids dividing
        # by NoV and never evaluates D or a singular zero-roughness PDF.
        smith_denominator = (safe_l * (safe_v.square() * (1 - alpha_sq) + alpha_sq).sqrt()
                             + safe_v * (safe_l.square() * (1 - alpha_sq) + alpha_sq).sqrt())
        weight = 2 * safe_l * safe_vh / (safe_h * smith_denominator)
        dielectric = schlick(effective.new_full((1, 1, 3), .04), voh.unsqueeze(-1))
        metal = schlick(effective[:, None], voh.unsqueeze(-1))
        fresnel = dielectric * (1 - metallic[:, None]) + metal * metallic[:, None]
        specular = (fresnel * weight.unsqueeze(-1) * self.environment(light)).mean(1)
        reflected = unit(2 * nov * normal - view)
        mirror_fresnel = (schlick(effective.new_full((1, 3), .04), nov) * (1 - metallic)
                          + schlick(effective, nov) * metallic)
        exact_mirror = mirror_fresnel * self.environment(reflected)
        exact_mirror = torch.where(nov > 0, exact_mirror, torch.zeros_like(exact_mirror))
        specular = torch.where(mirror, exact_mirror, specular)
        # Separate cosine sampling is required for the diffuse integral.
        diffuse_u = xi[:, 3].unsqueeze(0)
        diffuse_phi = 2 * math.pi * xi[:, 2]
        diffuse_light = unit(tangent[:, None] * (diffuse_u.sqrt() * diffuse_phi.cos()).unsqueeze(-1)
                             + bitangent[:, None] * (diffuse_u.sqrt() * diffuse_phi.sin()).unsqueeze(-1)
                             + normal[:, None] * (1 - diffuse_u).sqrt().unsqueeze(-1))
        diffuse_half = unit(diffuse_light + view)
        diffuse_vh = (diffuse_half * view).sum(-1, keepdim=True)
        diffuse_fresnel = schlick(effective.new_full((1, 1, 3), .04), diffuse_vh)
        diffuse = (effective[:, None] * (1 - metallic[:, None]) * (1 - diffuse_fresnel)
                   * self.environment(diffuse_light)).mean(1)
        diffuse = torch.where(nov > 0, diffuse, torch.zeros_like(diffuse))
        result = specular + diffuse
        return result.reshape(batch, height, width, 3).permute(0, 3, 1, 2)

    def forward(self, fields: torch.Tensor, semantics: Mapping | Sequence[Mapping],
                condition: Mapping | None = None) -> torch.Tensor:
        view = self.view(fields, condition)
        foreground = self.foreground(fields, view)
        rows = [semantics] * len(fields) if isinstance(semantics, Mapping) else list(semantics)
        if len(rows) != len(fields):
            raise ValueError("One paid semantics record is required per batch member")
        alpha_rows = []
        for index, row in enumerate(rows):
            alpha = fields[index:index + 1, 8:9]
            mode = row.get("alpha_mode", "OPAQUE")
            if mode == "OPAQUE":
                alpha = torch.ones_like(alpha)
            elif mode == "MASK":
                if "alpha_cutoff" not in row:
                    raise ValueError("MASK requires its paid alpha_cutoff")
                alpha = (alpha >= float(row["alpha_cutoff"])).to(fields.dtype)
            elif mode != "BLEND":
                raise ValueError(f"Unknown paid alpha mode {mode}")
            alpha_rows.append(alpha)
        alpha = torch.cat(alpha_rows)
        background = self.environment(-view).view(1, 3, 1, 1)
        return alpha * foreground + (1 - alpha) * background

    def source_identity(self) -> dict:
        manifest = json.loads((UPSTREAM / "UPSTREAM.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            with (UPSTREAM / item["file"]).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != item["lf_sha256"]:
                raise ValueError("Fixed Khronos source archive changed")
        return {
            "upstream": manifest, "ray_count_per_lobe": self.ray_count,
            "sobol_dimension": 4, "sobol_scramble": True, "sobol_seed": SOBOL_SEED,
            "env_seed": ENV_SEED, "env_constant": self.constant,
            "env_directions": self.env_directions.detach().cpu().tolist(),
            "env_colors": self.env_colors.detach().cpu().tolist(),
            "env_kappa": self.env_kappa.detach().cpu().tolist(),
            "view_cosines": list(VIEW_COSINES),
            "canonical_normal_z_squared_floor": 1.e-8,
            "ao_semantics": "linearRGB*AO before dielectric/metal reflectance",
            "scope": "Surface-reflection proxy plus real OPAQUE/MASK/BLEND alpha; emissive/transmission/refraction excluded, preserved by the independent paid 3D path.",
        }
