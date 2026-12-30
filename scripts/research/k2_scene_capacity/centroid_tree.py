"""Finite binary centroid parameterization for sixteen physical samples.

This is the new geometric construction registered in protocol 816f87c.
It is not an optimal projection, a codec, or a physical Mip implementation.
Only final normal leaves are unit vectors. Internal states are raw means.
"""
from __future__ import annotations

import numpy as np

Z_MIN = 1.e-4
ROUNDING_ALLOWANCE = 64 * np.finfo(np.float64).eps


def finite_array(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def validate_mean(value, z_min=Z_MIN):
    """Reject geometry outside the closed spherical cap, allowing roundoff."""
    mean = finite_array(value, (3,), "normal mean")
    if not np.isfinite(z_min) or z_min < 0 or z_min > 1:
        raise ValueError("z_min must be in [0,1]")
    if np.dot(mean, mean) > 1 + ROUNDING_ALLOWANCE:
        raise ValueError("normal mean is outside the unit ball")
    if mean[2] < z_min - ROUNDING_ALLOWANCE:
        raise ValueError("normal mean is below z_min")
    return mean


def split_mean(mean, proposal, z_min=Z_MIN):
    """Radially shorten a proposal into both child balls and Z halfspaces.

    Work with the proposal direction to avoid squaring a huge finite vector.
    This is algebraically the registered stable lambda formula.
    """
    mean = validate_mean(mean, z_min)
    proposal = finite_array(proposal, (3,), "internal proposal")
    scale = float(np.max(np.abs(proposal)))
    if scale == 0:
        return np.stack((mean, mean))
    scaled = proposal / scale
    scaled_length = float(np.linalg.norm(scaled))
    direction = scaled / scaled_length
    length = scale * scaled_length
    gap = max(0., 1 - float(np.dot(mean, mean)))
    alignment = abs(float(np.dot(mean, direction)))
    denominator = np.sqrt(alignment * alignment + gap) + alignment
    ball_radius = gap / denominator if denominator != 0 else 0.
    z_radius = np.inf
    if direction[2] != 0:
        z_radius = max(0., mean[2] - z_min) / abs(direction[2])
    delta = direction * min(length, ball_radius, z_radius)
    return np.stack((mean + delta, mean - delta))


def pair_frame(mean):
    """Deterministic orthonormal frame perpendicular to a nonzero mean."""
    horizontal = float(np.hypot(mean[0], mean[1]))
    first = np.array([-mean[1], mean[0], 0.]) / horizontal if horizontal != 0 else np.array([1., 0., 0.])
    second = np.cross(mean / np.linalg.norm(mean), first)
    return first, second


def leaf_pair(mean, angle, horizontal_sign=1, pair_sign=1, z_min=Z_MIN):
    """All feasible two-unit-normal pairs with the specified raw mean.

    e2 coefficient = limit*sin(angle). The horizontal sign chooses either
    connected arc. pair_sign explicitly preserves/switches leaf order.
    """
    mean = validate_mean(mean, z_min)
    if not np.isfinite(angle) or horizontal_sign not in (-1, 1) or pair_sign not in (-1, 1):
        raise ValueError("invalid pair angle or signs")
    radius = np.sqrt(max(0., 1 - float(np.dot(mean, mean))))
    if radius == 0:
        return np.stack((mean, mean))
    first, second = pair_frame(mean)
    z_amplitude = radius * abs(second[2])
    limit = min(1., max(0., mean[2] - z_min) / z_amplitude) if z_amplitude != 0 else 1.
    coefficient = limit * np.sin(angle)
    direction = horizontal_sign * np.sqrt(max(0., 1 - coefficient * coefficient)) * first + coefficient * second
    delta = pair_sign * radius * direction
    return np.stack((mean + delta, mean - delta))


def encode_normals(leaves, z_min=Z_MIN):
    """Inverse-encode independent source leaves, preserving their order."""
    leaves = finite_array(leaves, (16, 3), "normal leaves")
    if np.max(np.abs(np.sum(leaves * leaves, axis=1) - 1)) > ROUNDING_ALLOWANCE:
        raise ValueError("source normals must be unit vectors")
    if np.min(leaves[:, 2]) < z_min - ROUNDING_ALLOWANCE:
        raise ValueError("source normals must satisfy z_min")
    root = np.mean(leaves, axis=0)
    proposals = []
    groups = [leaves]
    for _ in range(3):
        children = []
        for group in groups:
            left, right = np.split(group, 2)
            proposals.append((np.mean(left, axis=0) - np.mean(right, axis=0)) * .5)
            children.extend((left, right))
        groups = children
    angles = np.zeros(8)
    horizontal_signs = np.ones(8, dtype=np.int8)
    pair_signs = np.ones(8, dtype=np.int8)
    for index, group in enumerate(groups):
        mean = np.mean(group, axis=0)
        delta = (group[0] - group[1]) * .5
        delta_length = np.linalg.norm(delta)
        if delta_length == 0:
            continue
        first, second = pair_frame(mean)
        direction = delta / delta_length
        amplitude = delta_length * abs(second[2])
        limit = min(1., max(0., mean[2] - z_min) / amplitude) if amplitude != 0 else 1.
        coefficient = float(np.dot(direction, second))
        if limit == 0 and abs(coefficient) > ROUNDING_ALLOWANCE:
            raise ValueError("inverse pair direction violates positive Z")
        ratio = coefficient / limit if limit != 0 else 0.
        if abs(ratio) > 1 + ROUNDING_ALLOWANCE:
            raise ValueError("inverse pair angle is outside the feasible arc")
        angles[index] = np.arcsin(np.clip(ratio, -1., 1.))
        horizontal_signs[index] = 1 if np.dot(direction, first) >= 0 else -1
    return {"root": root, "internal_delta": np.asarray(proposals), "pair_angles": angles,
            "horizontal_sign": horizontal_signs, "pair_sign": pair_signs, "z_min": float(z_min)}


def decode_normals(parameters):
    means = [validate_mean(parameters["root"], parameters["z_min"])]
    proposals = finite_array(parameters["internal_delta"], (7, 3), "internal proposals")
    angles = finite_array(parameters["pair_angles"], (8,), "pair angles")
    horizontal = np.asarray(parameters["horizontal_sign"])
    order = np.asarray(parameters["pair_sign"])
    if horizontal.shape != (8,) or order.shape != (8,):
        raise ValueError("pair signs must have shape [8]")
    offset = 0
    for _ in range(3):
        children = []
        for mean in means:
            children.extend(split_mean(mean, proposals[offset], parameters["z_min"]))
            offset += 1
        means = children
    return np.concatenate([leaf_pair(mean, angles[i], horizontal[i], order[i], parameters["z_min"])
                           for i, mean in enumerate(means)], axis=0)


def encode_scalars(leaves):
    leaves = finite_array(leaves, (16, 7), "bounded scalar leaves")
    if np.min(leaves) < 0 or np.max(leaves) > 1:
        raise ValueError("scalar source outside [0,1]")
    root = np.mean(leaves, axis=0)
    groups = [leaves]
    parameters = []
    for _ in range(4):
        children = []
        for group in groups:
            left, right = np.split(group, 2)
            mean = np.mean(group, axis=0)
            delta = (np.mean(left, axis=0) - np.mean(right, axis=0)) * .5
            radius = np.minimum(mean, 1 - mean)
            parameter = np.divide(delta, radius, out=np.zeros(7), where=radius != 0)
            if np.max(np.abs(parameter)) > 1 + ROUNDING_ALLOWANCE:
                raise ValueError("source binary scalar split is infeasible")
            parameters.append(np.clip(parameter, -1., 1.))
            children.extend((left, right))
        groups = children
    return {"root": root, "split_parameters": np.asarray(parameters)}


def decode_scalars(parameters):
    root = finite_array(parameters["root"], (7,), "scalar root")
    splits = finite_array(parameters["split_parameters"], (15, 7), "scalar splits")
    if np.min(root) < 0 or np.max(root) > 1 or np.max(np.abs(splits)) > 1:
        raise ValueError("scalar parameters outside their bounded domain")
    means = [root]
    offset = 0
    for _ in range(4):
        children = []
        for mean in means:
            delta = splits[offset] * np.minimum(mean, 1 - mean)
            children.extend((mean + delta, mean - delta))
            offset += 1
        means = children
    return np.asarray(means)


def native9_roundtrip(normals, scalars):
    """Canonical signed-XY/native9 F32 conversion, separately from geometry."""
    normals = finite_array(normals, (16, 3), "normal leaves")
    scalars = finite_array(scalars, (16, 7), "scalar leaves")
    native = np.empty((16, 9), np.float32)
    linear_rgb = scalars[:, :3].astype(np.float32)
    native[:, :3] = np.where(linear_rgb <= .0031308, 12.92 * linear_rgb,
                            1.055 * linear_rgb ** (1 / 2.4) - .055)
    native[:, 3:5] = normals[:, :2]
    native[:, 5:] = scalars[:, 3:]
    xy = native[:, 3:5]
    nz = np.sqrt(np.maximum(np.float32(1.e-8), np.float32(1.) - np.sum(xy * xy, axis=1)))
    reconstructed = np.column_stack((xy, nz))
    reconstructed /= np.linalg.norm(reconstructed, axis=1, keepdims=True)
    rgb = native[:, :3]
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return native, reconstructed, np.column_stack((linear, native[:, 5:]))
