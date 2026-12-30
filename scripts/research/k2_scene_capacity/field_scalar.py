"""Source-free NumPy fixed-mean Bernoulli leaf field.

Protocol 8c12183c. The bracket, endpoint, sign and halving control faithfully
specializes SciPy bisect.c (e4e854e, BSD-3-Clause). The fixed 32-step budget
and floating-point-stall freeze are explicit adaptations for batched fields.
See upstream/scipy_bisect/bisect.c, LICENSE.txt and manifest.json.
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved. The accompanying BSD-3-Clause license applies to the
ported bisection control. No source paths, Torch or training data are used.
"""
from __future__ import annotations

import math
import numpy as np

CAP = math.log(2**24 - 1)
STEPS = 32
INTERIOR, FLAT, ZERO, ONE = 0, 1, 2, 3


def sum16(values):
    """Fixed adjacent-pair reduction of exactly sixteen ordered leaves."""
    values = np.asarray(values)
    if values.shape[-1] != 16:
        raise ValueError("Expected sixteen leaves")
    result = values[..., 0::2] + values[..., 1::2]
    result = result[..., 0::2] + result[..., 1::2]
    result = result[..., 0::2] + result[..., 1::2]
    return result[..., 0] + result[..., 1]


def tails(logits):
    exponential = np.exp(-np.abs(logits))
    return exponential / (1 + exponential)


def residual(logits, mu):
    tail = tails(logits)
    positive = logits >= 0
    count = sum16(positive.astype(logits.dtype))
    negative_tail = sum16(np.where(positive, 0, tail))
    positive_tail = sum16(np.where(positive, tail, 0))
    return (count - 16 * mu) + negative_tail - positive_tail


def calibrate(raw, mu):
    """Return p, finite calibrated logits, and row-local diagnostics.

    raw has shape [...,16], mu broadcasts to raw.shape[:-1]. F32/F64 is
    preserved. Branch codes are 0 interior, 1 flat interior, 2 mu0, 3 mu1.
    Endpoint logits are zero placeholders and must be excluded from BCE.
    """
    raw = np.asarray(raw)
    if raw.dtype not in (np.dtype("float32"), np.dtype("float64")) or raw.ndim < 1 or raw.shape[-1] != 16:
        raise ValueError("raw must be F32/F64 [...,16]")
    mu = np.broadcast_to(np.asarray(mu, dtype=raw.dtype), raw.shape[:-1])
    if not np.isfinite(raw).all() or not np.isfinite(mu).all() or np.any((mu < 0) | (mu > 1)):
        raise ValueError("Nonfinite raw or mean outside [0,1]")
    dtype = raw.dtype
    cap = dtype.type(CAP)
    z = cap * np.tanh(raw / cap)
    interior = (mu > 0) & (mu < 1)
    safe_mu = np.where(interior, mu, dtype.type(.5))
    logit_mu = np.log(safe_mu) - np.log1p(-safe_mu)
    flat = interior & np.all(z == z[..., :1], axis=-1)
    margin = dtype.type(8 * np.finfo(dtype).eps) * (1 + np.abs(logit_mu) + cap)
    xa = logit_mu - np.max(z, axis=-1) - margin
    xb = logit_mu - np.min(z, axis=-1) + margin
    fa = residual(z + xa[..., None], safe_mu)
    fb = residual(z + xb[..., None], safe_mu)
    requested = interior & ~flat
    if np.any(requested & ((fa > 0) | (fb < 0) | ~np.isfinite(fa) | ~np.isfinite(fb))):
        raise FloatingPointError("Stable root bracket failed")
    exact_a, exact_b = requested & (fa == 0), requested & (fb == 0)
    bias = np.where(exact_b, xb, xa)
    active = requested & ~exact_a & ~exact_b
    dm = xb - xa
    iterations = np.zeros(mu.shape, dtype=np.int32)
    exact_root = exact_a | exact_b
    stalled = np.zeros(mu.shape, dtype=bool)
    for unused in range(STEPS):
        dm = dm * dtype.type(.5)
        xm = xa + dm
        fm = residual(z + xm[..., None], safe_mu)
        iterations = iterations + active.astype(np.int32)
        zero = active & (fm == 0)
        collision = active & (xm == xa)
        same_sign = np.signbit(fm) == np.signbit(fa)
        xa = np.where(active & same_sign, xm, xa)
        bias = np.where(active, xa, bias)
        bias = np.where(zero | collision, xm, bias)
        exact_root |= zero
        stalled |= collision & ~zero
        active &= ~(zero | collision)
    bias = np.where(flat, logit_mu - z[..., 0], bias)
    bias = np.where(interior, bias, dtype.type(0))
    logits = z + bias[..., None]
    logits = np.where(flat[..., None], logit_mu[..., None], logits)
    logits = np.where(interior[..., None], logits, dtype.type(0))
    tail = tails(logits)
    sensitivity = tail * (1 - tail)
    if np.any(interior[..., None] & (tail == 0)) or np.any(interior & (sum16(sensitivity) == 0)):
        raise FloatingPointError("Interior sigmoid sensitivity underflow")
    p = np.where(logits >= 0, 1 - tail, tail)
    p = np.where(flat[..., None], mu[..., None], p)
    p = np.where(interior[..., None], p, mu[..., None])
    branch = np.where(flat, FLAT, INTERIOR)
    branch = np.where(mu == 0, ZERO, np.where(mu == 1, ONE, branch)).astype(np.int8)
    return p, logits, {"branch": branch, "bias": bias, "interior": interior,
                       "mass_error": sum16(p) / dtype.type(16) - mu,
                       "stable_residual": np.where(interior, residual(logits, safe_mu), dtype.type(0)),
                       "iterations": iterations, "exact_root": exact_root | flat,
                       "stalled": stalled, "budget_exhausted": active,
                       "minimum_tail": np.min(tail, axis=-1)}


def implicit_vjp(logits, interior, grad_p, grad_logits):
    """Independent NumPy combined implicit VJP, before the softcap chain."""
    logits = np.asarray(logits)
    interior = np.asarray(interior, dtype=bool)
    gp = np.broadcast_to(np.asarray(grad_p, dtype=logits.dtype), logits.shape)
    gt = np.broadcast_to(np.asarray(grad_logits, dtype=logits.dtype), logits.shape)
    tail = tails(logits)
    s = tail * (1 - tail)
    total = sum16(s)
    safe_total = np.where(interior, total, logits.dtype.type(1))
    weighted = sum16(s * gp)
    plain = sum16(gt)
    gz = s * (gp - (weighted / safe_total)[..., None]) + gt - s * (plain / safe_total)[..., None]
    gmu = 16 * (weighted + plain) / safe_total
    return np.where(interior[..., None], gz, 0), np.where(interior, gmu, 0)
