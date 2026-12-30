"""Shared direct nine-field G, faithfully loading Henzler's archived MLP.

The only source adaptations are private import names and the original Conv2d
positional bool dilation converted to its numerically identical integer 1.
No owner-specific layer or weight is constructed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from stable_noise import evaluate_numpy, pack_queries

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / 'upstream/neuraltexture'
FORMAT = 'oegproc-direct-g-training-v1'
PROTOCOL = 'ef17843'
FEATURE_ORDER = ['style64', 'octave_seed_nearest_bilinear48',
                 'octave_seed_dNativeXY48', 'context81', 'cell_phase2']


def source_identity():
    files = ['mlp.py', 'core_layers.py', 'standard_block.py', 'LICENSE']
    return {name: hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() for name in files}


def original_mlp_class():
    """Load unchanged arithmetic in an isolated namespace, without models pollution."""
    namespace = '_oegproc_henzler_direct_g'
    if namespace + '.mlp' in sys.modules:
        return sys.modules[namespace + '.mlp'].MLP
    manifest = json.loads((UPSTREAM / 'manifest.json').read_bytes())
    for record in manifest['files']:
        file = record.get('file', record.get('path'))
        expected = record.get('lf_sha256', record.get('sha256'))
        if file and expected and hashlib.sha256((UPSTREAM / file).read_bytes()).hexdigest() != expected:
            raise ValueError('Archived Henzler source identity changed')
    package = types.ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    for name in ('core_layers', 'standard_block', 'mlp'):
        text = (UPSTREAM / (name + '.py')).read_text(encoding='utf-8')
        text = text.replace('from models.core_layers', 'from ' + namespace + '.core_layers')
        text = text.replace('from models.core_modules.standard_block', 'from ' + namespace + '.standard_block')
        # Original sixth Conv2d argument is dilation=True, equivalent to dilation=1.
        # Recent Torch rejects bool dilation at call time. Bias remains its original True.
        text = text.replace('kernel_size, stride, padding, bias, padding_mode=padding_mode)',
                            'kernel_size, stride, padding, int(bias), padding_mode=padding_mode)')
        module = types.ModuleType(namespace + '.' + name)
        module.__file__ = str(UPSTREAM / (name + '.py'))
        sys.modules[module.__name__] = module
        exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return sys.modules[namespace + '.mlp'].MLP


def build_original():
    config = types.SimpleNamespace(n_max_features=128, n_blocks=4, dropout_ratio=0.,
        non_linearity='relu', bias=True, encoding=64, noise=96,
        shape_in=[[243, 128, 128]], shape_out=[[9, 128, 128]])
    return original_mlp_class()(None, config)


def project_output(value):
    value = value.clamp(0, 1)
    xy = value[:, 3:5] * 2 - 1
    denominator = (xy.square().sum(dim=1, keepdim=True).clamp_min(1)).sqrt()
    return torch.cat([value[:, :3], (xy / denominator + 1) * .5, value[:, 5:]], dim=1)


class DirectG(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = build_original()
        nn.init.normal_(self.mlp.last_conv.layer.weight, std=.001)
        nn.init.zeros_(self.mlp.last_conv.layer.bias)

    def forward_head(self, features):
        if features.ndim == 2:
            return self.mlp(features[:, :, None, None])[:, :, 0, 0]
        if features.ndim != 4 or features.shape[1] != 243:
            raise ValueError('Expected N243 points or B243HW tile')
        return self.mlp(features)

    def forward(self, features, base9):
        return project_output(base9 + self.forward_head(features))


def features_numpy(style, noise, context81, phase):
    noise = np.asarray(noise, dtype=np.float32)
    count = len(noise)
    if noise.shape != (count, 8, 3, 4):
        raise ValueError('Noise must be N,8 octaves,3 seeds,4 channels')
    context81 = np.asarray(context81, dtype=np.float32)
    phase = np.asarray(phase, dtype=np.float32)
    style = np.broadcast_to(np.asarray(style, dtype=np.float32), (count, 64))
    if context81.shape != (count, 81) or phase.shape != (count, 2):
        raise ValueError('Paid context/phase shape mismatch')
    result = np.concatenate([style, noise[:, :, :, :2].reshape(count, 48),
        noise[:, :, :, 2:].reshape(count, 48), context81, phase], axis=1)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite generator input')
    return result


def noise_features_numpy(inputs, native_shape, xy):
    height, width = map(int, native_shape[:2])
    matrices = np.asarray(inputs['matrices'])
    seeds = np.asarray(inputs['seeds'])
    if matrices.shape != (8, 2, 2) or seeds.shape != (8, 3):
        raise ValueError('Owner noise input shape mismatch')
    xy = np.asarray(xy)
    if len(xy) > 288 ** 2:
        raise ValueError('Noise request exceeds bounded 288 window')
    repeated = np.repeat(xy, 3, axis=0)
    result = np.empty((len(xy), 8, 3, 4), np.float32)
    for octave in range(8):
        config = np.array([[width, height, octave, 0, *matrices[octave].reshape(-1)]], np.int32)
        query = pack_queries(repeated, np.tile(seeds[octave], len(xy)))
        words = evaluate_numpy(query, config)
        result[:, octave] = words[:, [6, 7, 4, 5]].copy().view(np.float32).reshape(len(xy), 3, 4)
    return result


class NoiseTileCache:
    """Bounded offline CPU LRU, never a runtime payload or full-map field."""
    def __init__(self, capacity_bytes=64 * 1024 ** 2):
        self.capacity_bytes = capacity_bytes
        self.items = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, inputs, native_shape, x, y, side=128):
        identity = hashlib.sha256(np.asarray(inputs['matrices'], '<i2').tobytes() +
            np.asarray(inputs['seeds'], '<u4').tobytes()).hexdigest()
        key = (identity, tuple(native_shape), int(x), int(y), side)
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        yy, xx = np.mgrid[y:y+side, x:x+side]
        value = noise_features_numpy(inputs, native_shape, np.stack([xx.ravel(), yy.ravel()], axis=1))
        if value.nbytes > self.capacity_bytes:
            raise ValueError('Single noise tile exceeds cache budget')
        while self.bytes + value.nbytes > self.capacity_bytes:
            _, old = self.items.popitem(last=False)
            self.bytes -= old.nbytes
        self.items[key] = value
        self.bytes += value.nbytes
        return value
