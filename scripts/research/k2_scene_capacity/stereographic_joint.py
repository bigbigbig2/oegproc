"""Registered atomic joint-sixteen stereographic normal representation.

Only NumPy basic reductions and elementary sphere coordinates are used.
This is a geometry reference, not a learned codec or physical Mip builder.
"""
from __future__ import annotations

import numpy as np


def array(value, shape, dtype, name):
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("Only F32 and F64 are qualified")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(value, dtype=dtype)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite, representable, and have shape {shape}")
    return result


def normal_to_p(normals, dtype=np.float64):
    normals = array(normals, (16, 3), dtype, "normal leaves")
    tolerance = 64 * np.finfo(dtype).eps
    if np.max(np.abs(np.sum(normals * normals, axis=1) - 1)) > tolerance:
        raise ValueError("Input normals must be unit length")
    if normals[:, 2].min() < -tolerance:
        raise ValueError("Input normals must be in the upper hemisphere")
    return normals[:, :2] / (1 + normals[:, 2:3])


def p_to_normal(points, dtype=np.float64):
    points = array(points, (16, 2), dtype, "stereographic leaves")
    squared = np.sum(points * points, axis=1, keepdims=True)
    if np.max(squared) > 1 + 64 * np.finfo(dtype).eps:
        raise ValueError("Stereographic leaves are outside the disk")
    return np.concatenate((2 * points, 1 - squared), axis=1) / (1 + squared)


def encode(normals, dtype=np.float64):
    """Stable source inverse. Every root/shape field is explicit information."""
    points = normal_to_p(normals, dtype)
    if np.all(points == points[0]):
        return {"mean": points[0].copy(), "sigma": np.asarray(0., dtype=dtype),
                "raw_q": np.zeros((16, 2), dtype=dtype)}
    mean = points.mean(axis=0)
    centered = points - mean
    scale = np.max(np.abs(centered))
    if scale == 0:
        raise ValueError("Nonconstant source lost its centered variation")
    scaled = centered / scale
    sigma = scale * np.sqrt(np.mean(np.sum(scaled * scaled, axis=1)))
    if sigma == 0 or not np.isfinite(sigma):
        raise ValueError("Source dispersion is not representable")
    return {"mean": mean, "sigma": sigma, "raw_q": centered / sigma}


def decode(mean, sigma, raw_q, dtype=np.float64):
    """One local mean/RMS normalization and one common disk contraction."""
    dtype = np.dtype(dtype)
    mean = array(mean, (2,), dtype, "root mean")
    sigma = array(sigma, (), dtype, "root sigma")
    raw_q = array(raw_q, (16, 2), dtype, "raw joint shape")
    # Test the stored mean as a real point, rather than hiding a disk violation
    # behind an F32 dot product that can round down to one.
    if np.dot(mean.astype(np.float64), mean.astype(np.float64)) > 1:
        raise ValueError("Stored root mean is outside the disk")
    if sigma < 0 or sigma > 1:
        raise ValueError("Disk RMS budget must be in [0,1]")
    if sigma == 0:
        points = np.tile(mean, (16, 1))
        return {"points": points, "normals": p_to_normal(points, dtype),
                "lambda": dtype.type(1), "normalized_q": np.zeros_like(raw_q),
                "actual_rms": dtype.type(0), "nominal_output_rms": dtype.type(0)}
    scale = np.max(np.abs(raw_q))
    if scale == 0:
        raise ValueError("Positive sigma with constant raw q is undefined")
    centered = raw_q / scale
    centered = centered - centered.mean(axis=0)
    rms = np.sqrt(np.mean(np.sum(centered * centered, axis=1)))
    if rms == 0 or not np.isfinite(rms):
        raise ValueError("Positive sigma with constant or invalid raw q is undefined")
    normalized = centered / rms
    delta = sigma * normalized
    a = np.sum(delta * delta, axis=1)
    b = np.sum(delta * mean, axis=1)
    c = np.maximum(dtype.type(0), dtype.type(1) - np.dot(mean, mean))
    radicand = b * b + a * c
    radical = np.sqrt(radicand)
    limits = np.full(16, np.inf, dtype=dtype)
    for index in range(16):
        if a[index] == 0:
            continue
        if b[index] >= 0:
            denominator = radical[index] + b[index]
            limits[index] = c / denominator if denominator != 0 else 0
        else:
            limits[index] = (radical[index] - b[index]) / a[index]
    contraction = np.minimum(dtype.type(1), limits.min())
    points = mean + contraction * delta
    if not np.isfinite(points).all() or not np.isfinite(contraction):
        raise FloatingPointError("Nonfinite joint reconstruction")
    actual = np.sqrt(np.mean(np.sum((points - mean) ** 2, axis=1)))
    return {"points": points, "normals": p_to_normal(points, dtype),
            "lambda": contraction, "normalized_q": normalized,
            "actual_rms": actual, "nominal_output_rms": contraction * sigma}
