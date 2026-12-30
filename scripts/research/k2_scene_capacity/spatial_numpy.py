"""Source-free canonical spatial reference using SciPy's mature DGEMM.

Nearest upsampling, cross-correlation, frozen BN, ReLU and Tanh follow the
selected FAMOS NetG. Eight-row output stripes bound im2col temporaries. Every
runtime canonical block has the same shape, fixed stripe and B=1 arithmetic.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dgemm
from stable_noise import pcg3d_numpy

PROTOCOL = "24c4406448ee4f23d32ff64807668e1c57e5bb8c"
ARITHMETIC_PROTOCOL = "43d7e366630d38c1d06b39162143a01b251d5591"
STRIPE_ROWS = 8


def conditions_from_root(root):
    root = np.asarray(root, dtype=np.float32)
    if root.shape != (48, 48, 10) or not np.isfinite(root).all():
        raise ValueError("Expected finite globally aligned48x48x10 R4")
    # These are ordinary component means, not physical normal moments.
    c16 = root.reshape(12, 4, 12, 4, 10).mean(axis=(1, 3), dtype=np.float32)
    c8 = root.reshape(24, 2, 24, 2, 10).mean(axis=(1, 3), dtype=np.float32)
    c2 = root.repeat(2, axis=0).repeat(2, axis=1)
    return [np.ascontiguousarray(value.transpose(2, 0, 1)) for value in (c16, c8, root, c2)]


def noise_numpy(native_shape, tx, ty, seeds):
    shape = tuple(map(int, native_shape[:2]))
    if len(shape) != 2 or any(value not in (2048, 4096) for value in shape):
        raise ValueError("Periodic spatial noise requires declared2K/4K axes")
    seeds = np.asarray(seeds)
    if seeds.shape != (10,) or not np.issubdtype(seeds.dtype, np.integer) or np.any(seeds < 0) or np.any(seeds > 0xffffffff):
        raise ValueError("Expected ten explicit u32 seeds")
    yy, xx = np.mgrid[8 * int(ty) - 2:8 * int(ty) + 10, 8 * int(tx) - 2:8 * int(tx) + 10]
    xx, yy = xx % (shape[1] // 16), yy % (shape[0] // 16)
    return np.stack([(pcg3d_numpy(xx, yy, int(seed)) >> 16).astype(np.float32) * np.float32(2**-15) - np.float32(1)
                     for seed in seeds])


def prepare_inputs(reader, material, tx, ty, seeds):
    """Read only paid normalized roots. Style is concatenated by caller."""
    material = int(material)
    row = reader.materials[material]
    yy, xx = np.mgrid[0:48, 0:48]
    xy = np.column_stack(((128 * int(tx) - 32 + 4 * xx).ravel(),
                          (128 * int(ty) - 32 + 4 * yy).ravel()))
    response = reader.query(material, xy)
    root = np.asarray(response["root10"], dtype=np.float32).reshape(48, 48, 10)
    result = {"noise": None, "conditions": conditions_from_root(root),
              "root10": root[8:40, 8:40].copy().reshape(1024, 10),
              "read_receipt": response["read_receipt"],
              "ranges": reader.ranges(material), "constants": reader.constants(material),
              "canonical_block": [int(tx), int(ty)]}
    if tuple(row["native_shape"][:2]) == (64, 64):
        result["constant_only"] = True
    else:
        result["constant_only"] = False
        result["noise"] = noise_numpy(row["native_shape"], tx, ty, seeds)
    return result


def conv5(value, weight, bias):
    value, weight, bias = [np.asarray(item, dtype=np.float64) for item in (value, weight, bias)]
    if value.ndim != 3 or weight.shape[1:] != (value.shape[0], 5, 5) or bias.shape != (len(weight),):
        raise ValueError("Invalid Conv5 parameters")
    channels, height, width = value.shape
    if height % STRIPE_ROWS:
        raise ValueError("Canonical layer must contain whole fixed stripes")
    padded = np.pad(value, ((0, 0), (2, 2), (2, 2)))
    weight_matrix = np.asfortranarray(weight.reshape(len(weight), -1))
    output = np.empty((len(weight), height, width), dtype=np.float64)
    for y in range(0, height, STRIPE_ROWS):
        rows = padded[:, y:y + STRIPE_ROWS + 4]
        patches = np.lib.stride_tricks.sliding_window_view(rows, (5, 5), axis=(1, 2))
        columns = np.asfortranarray(patches.transpose(0, 3, 4, 1, 2).reshape(channels * 25, STRIPE_ROWS * width))
        product = dgemm(1., weight_matrix, columns)
        output[:, y:y + STRIPE_ROWS] = (product + bias[:, None]).reshape(len(weight), STRIPE_ROWS, width)
    return output


def forward_full(layers, latent, conditions, *, return_layers=False):
    value = np.asarray(latent, dtype=np.float64)
    if value.shape != (30, 12, 12) or len(layers) != 4 or len(conditions) != 4:
        raise ValueError("Expected one canonical30x12x12 input and four layers")
    observed = []
    for index, layer in enumerate(layers):
        condition = np.asarray(conditions[index], dtype=np.float64)
        if condition.shape != (10, 12 * 2**index, 12 * 2**index):
            raise ValueError("Misaligned condition")
        value = np.concatenate((value, condition), axis=0).repeat(2, axis=1).repeat(2, axis=2)
        value = conv5(value, layer["weight"], layer["bias"])
        if index < 3:
            # Exact promotion of paid F32 BN arrays, then F64 inference.
            scale = np.asarray(layer["gamma"], dtype=np.float64) / np.sqrt(np.asarray(layer["variance"], dtype=np.float64) + float(layer["eps"]))
            shift = np.asarray(layer["beta"], dtype=np.float64) - np.asarray(layer["mean"], dtype=np.float64) * scale
            value = value * scale[:, None, None] + shift[:, None, None]
            value = np.maximum(value, 0.)
        else:
            value = np.tanh(value)
        if return_layers:
            observed.append(value.copy())
    # The existing physical interface always consumes one explicit F32 Tanh.
    rounded = value.astype(np.float32)
    return (rounded, observed) if return_layers else rounded


def forward(layers, latent, conditions):
    return forward_full(layers, latent, conditions)[:, 32:160, 32:160].copy()


def values_to_groups(values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (9, 128, 128):
        raise ValueError("Expected9x128x128 Tanh output")
    return values.reshape(9, 32, 4, 32, 4).transpose(1, 3, 2, 4, 0).reshape(1024, 16, 9)


def groups_to_chw(values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (1024, 16, 9):
        raise ValueError("Expected1024x16x9 values")
    return values.reshape(32, 32, 4, 4, 9).transpose(4, 0, 2, 1, 3).reshape(9, 128, 128)


def query_window(block_function, x, y, width, height, native_shape):
    """Assemble≤288² using canonical B=1 blocks, with bounded local reuse."""
    if not (1 <= width <= 288 and 1 <= height <= 288):
        raise ValueError("Window outside bounded288 domain")
    h, w = map(int, native_shape[:2])
    result = np.empty((9, height, width), np.float32)
    cache = {}
    for ty in range(y // 128, (y + height - 1) // 128 + 1):
        for tx in range(x // 128, (x + width - 1) // 128 + 1):
            key = (tx % (w // 128), ty % (h // 128))
            if key not in cache:
                cache[key] = block_function(*key)
            left, top = max(x, tx * 128), max(y, ty * 128)
            right, bottom = min(x + width, (tx + 1) * 128), min(y + height, (ty + 1) * 128)
            result[:, top-y:bottom-y, left-x:right-x] = cache[key][:, top-ty*128:bottom-ty*128, left-tx*128:right-tx*128]
    return result, {"canonical_blocks": len(cache), "keys": [list(key) for key in cache]}
