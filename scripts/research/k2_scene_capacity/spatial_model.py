"""Stage-B shared local PSGAN with ordinary root-condition concatenation.

The four original FAMOS NetG blocks retain nearest/Conv5/BN/ReLU/Tanh.
Only the input channel counts change. Runtime inference is canonical B=1;
mixed-owner training may use B=8 and common BatchNorm running statistics.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from spatial_numpy import prepare_inputs

PROTOCOL = "24c4406448ee4f23d32ff64807668e1c57e5bb8c"
UPSTREAM = Path(__file__).resolve().parent / "upstream/famos"
INPUT_CHANNELS = (40, 330, 170, 90)
OUTPUT_CHANNELS = (320, 160, 80, 9)


def author_initializer():
    """Execute the archived author initializer without unrelated imports."""
    manifest = json.loads((UPSTREAM / "manifest.json").read_bytes())
    for row in manifest["files"]:
        if hashlib.sha256((UPSTREAM / row["file"]).read_bytes()).hexdigest() != row["lf_sha256"]:
            raise ValueError("FAMOS archived source identity changed")
    source = (UPSTREAM / "network.py").read_text(encoding="utf-8")
    selected = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "weights_init")
    namespace = {}
    exec(compile(ast.get_source_segment(source, selected), str(UPSTREAM / "network.py"), "exec"), namespace)
    return namespace["weights_init"]


class SpatialG(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        for index, (inputs, outputs) in enumerate(zip(INPUT_CHANNELS, OUTPUT_CHANNELS)):
            layers = [nn.Upsample(scale_factor=2, mode="nearest"),
                      nn.Conv2d(inputs, outputs, 5, 1, 2)]
            if index == 3:
                layers.append(nn.Tanh())
            else:
                layers.extend([nn.BatchNorm2d(outputs), nn.ReLU(True)])
            self.blocks.append(nn.Sequential(*layers))
        self.apply(author_initializer())

    def forward_full(self, latent, conditions, *, return_layers=False):
        if latent.ndim != 4 or latent.shape[1:] != (30, 12, 12):
            raise ValueError("Expected canonical B30x12x12 latent")
        if len(conditions) != 4:
            raise ValueError("Expected C16/C8/C4/C2")
        value = latent
        observed = []
        for index, block in enumerate(self.blocks):
            condition = conditions[index]
            side = 12 * 2**index
            if condition.shape != (len(latent), 10, side, side):
                raise ValueError("Misaligned root condition shape")
            value = block(torch.cat((value, condition), dim=1))
            if return_layers:
                observed.append(value)
        return (value, observed) if return_layers else value

    def forward(self, latent, conditions):
        return self.forward_full(latent, conditions)[:, :, 32:160, 32:160]

    def numpy_layers(self):
        """Copy paid inference parameters and common frozen BN to CPU."""
        if self.training:
            raise ValueError("Inference export requires frozen common BatchNorm")
        result = []
        for index, block in enumerate(self.blocks):
            conv = block[1]
            item = {"weight": conv.weight.detach().cpu().numpy().astype(np.float32),
                    "bias": conv.bias.detach().cpu().numpy().astype(np.float32)}
            if index < 3:
                bn = block[2]
                item.update(gamma=bn.weight.detach().cpu().numpy().astype(np.float32),
                            beta=bn.bias.detach().cpu().numpy().astype(np.float32),
                            mean=bn.running_mean.detach().cpu().numpy().astype(np.float32),
                            variance=bn.running_var.detach().cpu().numpy().astype(np.float32),
                            eps=float(bn.eps))
            result.append(item)
        return result


def values_to_groups(values):
    """B9x128x128 Tanh -> Bx1024x16x9, row-major 4x4 leaves."""
    if values.ndim != 4 or values.shape[1:] != (9, 128, 128):
        raise ValueError("Expected B9x128x128")
    return values.reshape(-1, 9, 32, 4, 32, 4).permute(0, 2, 4, 3, 5, 1).reshape(-1, 1024, 16, 9)


def groups_to_nchw(values, height=128, width=128):
    if values.shape != (height // 4 * (width // 4), 16, 9):
        raise ValueError("Expected complete row-major native groups")
    return values.reshape(height // 4, width // 4, 4, 4, 9).permute(4, 0, 2, 1, 3).reshape(1, 9, height, width)
