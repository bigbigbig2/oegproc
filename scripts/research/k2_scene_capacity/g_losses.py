"""Five equal source-energy-normalized losses for direct native-nine G.

API: loss(candidate, source, semantics, condition) -> (total, five_terms).
candidate/source are floating NCHW [B,9,H,W], all nine fields UNORM, including
normal XY. Source is always detached. All returned terms retain candidate
gradients. No DISTS, private observer, image resizing or runtime asset access.

Gram FF^T/(HW) is a faithful MIT port of Henzler et al., neuraltexture
95f2573f20d46b0bb5f67ae17c5c1cc3dc13343c, utils/neural_texture_helper.py.
VGG19 -> official local VGG16 is an explicit adaptation, retaining author's
circular padding=2 and using VGG16 block-end indices 3/8/15/22/29.
Original MIT notice is retained at upstream/neuraltexture/LICENSE.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from g_physics import GGXEnvironment, ROOT, joint10, linear_to_srgb, validate_nchw9

ENERGY_EPSILON = 1.e-8
DEFAULT_WEIGHTS = ROOT / "artifacts/tmp_probes/dists_assets/torch/hub/checkpoints/vgg16-397923af.pth"


class GramMatrix(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = value.shape
        features = value.reshape(batch, channels, height * width)
        return torch.bmm(features, features.transpose(1, 2)) / (height * width)


class VGG16GramFeatures(nn.Module):
    indices = (3, 8, 15, 22, 29)

    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS):
        super().__init__()
        path = Path(weights_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Official local VGG16 weights unavailable: {path}")
        configuration = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                         512, 512, 512, "M", 512, 512, 512, "M"]
        layers = []
        channels = 3
        for output in configuration:
            if output == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers.extend([nn.Conv2d(channels, int(output), 3, padding=2, padding_mode="circular"),
                               nn.ReLU(inplace=False)])
                channels = int(output)
        self.features = nn.Sequential(*layers)
        state = torch.load(path, map_location="cpu", weights_only=True)
        selected = {key[len("features."):]: value for key, value in state.items() if key.startswith("features.")}
        self.features.load_state_dict(selected, strict=True)
        del state, selected
        self.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        with path.open("rb") as stream:
            self.weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.weights_path = str(path)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        value = (image - self.mean) / self.std
        outputs = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in self.indices:
                outputs.append(value)
            if index == self.indices[-1]:
                break
        return outputs


def normalized_mse(candidate: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    if candidate.shape != source.shape:
        raise ValueError("Loss operands must have equal shapes")
    target = source.detach()
    error = (candidate - target).square().flatten(1).mean(1)
    energy = target.square().flatten(1).mean(1).clamp_min(ENERGY_EPSILON)
    return (error / energy).mean()


class GSourceLoss(nn.Module):
    """Surface proxy + RGB/macro/joint/alpha losses, without optical verdicts."""
    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS):
        super().__init__()
        self.vgg = VGG16GramFeatures(weights_path)
        self.gram = GramMatrix()
        self.renderer = GGXEnvironment(ray_count=8)

    def gram_loss(self, candidate: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        candidate_features = self.vgg(candidate)
        with torch.no_grad():
            source_features = self.vgg(source.detach())
        terms = [normalized_mse(self.gram(predicted), self.gram(target))
                 for predicted, target in zip(candidate_features, source_features)]
        return torch.stack(terms).mean()

    def forward(self, candidate: torch.Tensor, source: torch.Tensor, semantics, condition=None):
        validate_nchw9(candidate)
        validate_nchw9(source)
        if candidate.shape != source.shape or candidate.device != source.device or candidate.dtype != source.dtype:
            raise ValueError("Candidate/source shape, device and dtype must match")
        if candidate.shape[-2] % 4 or candidate.shape[-1] % 4:
            raise ValueError("Native training tiles must have dimensions divisible by four")
        target = source.detach()
        macro = normalized_mse(F.avg_pool2d(candidate, 4, 4), F.avg_pool2d(target, 4, 4))
        rgb = self.gram_loss(candidate[:, :3], target[:, :3])
        rendered = linear_to_srgb(self.renderer(candidate, semantics, condition))
        with torch.no_grad():
            target_rendered = linear_to_srgb(self.renderer(target, semantics, condition))
        physical = self.gram_loss(rendered, target_rendered)
        joint = normalized_mse(self.gram(joint10(candidate)), self.gram(joint10(target)))
        alpha = normalized_mse(candidate[:, 8:9], target[:, 8:9])
        terms = {"macro9": macro, "rgb_gram": rgb, "render_gram": physical,
                 "joint_gram": joint, "alpha_mse": alpha}
        return torch.stack(list(terms.values())).sum(), terms

    def source_identity(self) -> dict:
        return {
            "format": "OEG_DIRECT_G_SOURCE_LOSS_V1",
            "tensor_layout": "NCHW UNORM9; RGB,Nx_enc,Ny_enc,AO,roughness,metallic,Aux",
            "loss_terms": ["macro9", "rgb_gram", "render_gram", "joint_gram", "alpha_mse"],
            "weights": [1., 1., 1., 1., 1.],
            "energy_normalization": "Per batch member, mean squared error / max(mean(source squared),1e-8); Gram per-layer normalized then mean",
            "energy_epsilon": ENERGY_EPSILON, "macro_area_stride": 4,
            "joint_channels": "sRGB3,signed canonical XYZ3,AO,roughness,metallic,Aux",
            "render_rgb_mapping": "Unclipped standard linear-to-sRGB, no tone map, no resizing",
            "vgg": {
                "architecture": "VGG16 ImageNet1K_V1 features only, no classifier",
                "weights_path": self.vgg.weights_path, "weights_sha256": self.vgg.weights_sha256,
                "indices": list(self.vgg.indices), "convolution_padding": 2,
                "padding_mode": "circular", "gram": "F F^T / (H W)",
                "henzler_revision": "95f2573f20d46b0bb5f67ae17c5c1cc3dc13343c",
                "adaptation": "VGG19 replaced by available VGG16, same block-end/Gram/circular conventions; not full author training reproduction",
            },
            "physics": self.renderer.source_identity(),
            "quality_scope": "Source-only surface-reflection/alpha proxy. Full emissive, transmission, geometry, dynamic optics and DISTS remain independent. No quality gate or compression claim.",
        }
