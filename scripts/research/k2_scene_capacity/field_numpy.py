"""Source-free NumPy arithmetic for the scene-shared native field."""
from __future__ import annotations
import numpy as np
from field_scalar import calibrate


def network_to_native(network):
    native = np.asarray(network, dtype=np.float32).copy()
    native[..., 3:5] = native[..., 3:5] * 2 - 1
    return native


def dense(layers, values):
    for index, (weight, bias) in enumerate(layers):
        values = np.einsum("ni,oi->no", values, weight, optimize=False, dtype=np.float32) + bias
        if index + 1 < len(layers):
            values = np.where(values >= 0, values, np.float32(.2) * values)
    return values


def forward_head(layers, features, leaf_noise):
    features = np.asarray(features, dtype=np.float32)
    leaf_noise = np.asarray(leaf_noise, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 250 or leaf_noise.shape != (len(features), 16, 96):
        raise ValueError("Expected N250 group features and N16x96 noise")
    if not np.isfinite(features).all() or not np.isfinite(leaf_noise).all():
        raise ValueError("Nonfinite paid field inputs")
    body = dense(layers["body"], features)
    native = np.concatenate((np.broadcast_to(body[:, None], (len(body), 16, 64)), leaf_noise), axis=2)
    return dense(layers["head"], native.reshape(-1, 160)).reshape(-1, 16, 9), body


def decode_head(raw, roots, constant_mask=None, constant_native=None):
    raw = np.asarray(raw, dtype=np.float32)
    roots = np.asarray(roots, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (16, 9) or roots.shape != (len(raw), 10):
        raise ValueError("Expected N16x9 raw head and N10 paid roots")
    if not np.isfinite(raw).all() or not np.isfinite(roots).all():
        raise ValueError("Nonfinite shared field inputs")
    mean = roots[:, None, :2]
    sigma = roots[:, None, 2:3]
    if np.any(np.sum(mean.astype(np.float64) ** 2, axis=-1) > 1) or np.any((sigma < 0) | (sigma > 1)):
        raise ValueError("Invalid paid normal root")
    if np.any((roots[:, 3:] < 0) | (roots[:, 3:] > 1)):
        raise ValueError("Invalid paid bounded scalar root")
    raw_q = raw[..., :2]
    scale = np.max(np.abs(raw_q), axis=(1, 2), keepdims=True)
    scaled = raw_q / np.where(scale > 0, scale, np.float32(1))
    centered = scaled - scaled.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.sum(centered * centered, axis=2, keepdims=True), axis=1, keepdims=True))
    if np.any((sigma > 0) & (rms == 0)):
        raise ValueError("Positive dispersion with constant raw joint shape")
    normalized = centered / np.where(rms > 0, rms, np.float32(1))
    delta = sigma * normalized
    a = np.sum(delta * delta, axis=2)
    b = np.sum(delta * mean, axis=2)
    c = np.maximum(np.float32(0), np.float32(1) - np.sum(mean * mean, axis=2))
    radical = np.sqrt(b * b + a * c)
    denominator = radical + b
    positive = c / np.where(denominator != 0, denominator, np.float32(1))
    positive = np.where(denominator != 0, positive, np.float32(0))
    negative = (radical - b) / np.where(a > 0, a, np.float32(1))
    limits = np.where(a > 0, np.where(b >= 0, positive, negative), np.float32(np.inf))
    contraction = np.minimum(np.float32(1), limits.min(axis=1))
    points = mean + contraction[:, None, None] * delta
    squared = np.sum(points * points, axis=2, keepdims=True)
    normals = np.concatenate((2 * points, 1 - squared), axis=2) / (1 + squared)
    probability, logits, scalar_diag = calibrate(raw[..., 2:].transpose(0, 2, 1), roots[:, 3:])
    scalars = probability.transpose(0, 2, 1)
    rgb = scalars[..., :3]
    high = rgb > np.float32(.0031308)
    power = np.where(high, rgb, np.float32(1))
    rgb = np.where(high, np.float32(1.055) * power ** np.float32(1 / 2.4) - np.float32(.055), np.float32(12.92) * rgb)
    network = np.concatenate((rgb, (normals[..., :2] + 1) * np.float32(.5), scalars[..., 3:]), axis=2)
    if constant_mask is not None:
        mask = np.asarray(constant_mask, dtype=bool)
        values = np.asarray(constant_native, dtype=np.float32).copy()
        if mask.shape != (9,) or values.shape != (9,) or not np.isfinite(values[mask]).all():
            raise ValueError("Invalid paid constants")
        values[3:5] = (values[3:5] + 1) * np.float32(.5)
        network = np.where(mask[None, None], values[None, None], network)
    actual_rms = np.sqrt(np.mean(np.sum((points - mean) ** 2, axis=2), axis=1))
    return network, {"lambda": contraction, "actual_p_rms": actual_rms,
        "source_p_rms": roots[:, 2], "points": points, "normal_XYZ": normals,
        "linear_scalars": scalars, "scalar_logits": logits.transpose(0, 2, 1),
        "scalar_interior": scalar_diag["interior"], "scalar": scalar_diag}
