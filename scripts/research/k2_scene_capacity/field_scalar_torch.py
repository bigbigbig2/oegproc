"""Offline Torch autograd port of the qualified Bernoulli field operator.

The fixed-budget SciPy bisect control and stable algebra match field_scalar.
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved. The ported control is BSD-3-Clause, retained in
upstream/scipy_bisect/LICENSE.txt. This module is never a client dependency.
"""
from __future__ import annotations

import torch
from field_scalar import CAP, STEPS


def sum16(values):
    result = values[..., 0::2] + values[..., 1::2]
    result = result[..., 0::2] + result[..., 1::2]
    result = result[..., 0::2] + result[..., 1::2]
    return result[..., 0] + result[..., 1]


def tails(logits):
    exponential = torch.exp(-torch.abs(logits))
    return exponential / (1 + exponential)


def residual(logits, mu):
    tail = tails(logits)
    positive = logits >= 0
    count = sum16(positive.to(logits.dtype))
    negative_tail = sum16(torch.where(positive, 0, tail))
    positive_tail = sum16(torch.where(positive, tail, 0))
    return (count - 16 * mu) + negative_tail - positive_tail


class _Calibrated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, mu):
        interior = (mu > 0) & (mu < 1)
        safe_mu = torch.where(interior, mu, .5)
        logit_mu = torch.log(safe_mu) - torch.log1p(-safe_mu)
        flat = interior & torch.all(z == z[..., :1], dim=-1)
        margin = 8 * torch.finfo(z.dtype).eps * (1 + torch.abs(logit_mu) + CAP)
        xa = logit_mu - torch.amax(z, dim=-1) - margin
        xb = logit_mu - torch.amin(z, dim=-1) + margin
        fa = residual(z + xa[..., None], safe_mu)
        fb = residual(z + xb[..., None], safe_mu)
        requested = interior & ~flat
        if bool(torch.any(requested & ((fa > 0) | (fb < 0) | ~torch.isfinite(fa) | ~torch.isfinite(fb)))):
            raise FloatingPointError("Stable root bracket failed")
        exact_a, exact_b = requested & (fa == 0), requested & (fb == 0)
        bias = torch.where(exact_b, xb, xa)
        active = requested & ~exact_a & ~exact_b
        dm = xb - xa
        iterations = torch.zeros_like(mu, dtype=torch.int32)
        exact_root = exact_a | exact_b
        stalled = torch.zeros_like(interior)
        for unused in range(STEPS):
            dm = dm * .5
            xm = xa + dm
            fm = residual(z + xm[..., None], safe_mu)
            iterations = iterations + active.to(torch.int32)
            zero = active & (fm == 0)
            collision = active & (xm == xa)
            same_sign = torch.signbit(fm) == torch.signbit(fa)
            xa = torch.where(active & same_sign, xm, xa)
            bias = torch.where(active, xa, bias)
            bias = torch.where(zero | collision, xm, bias)
            exact_root = exact_root | zero
            stalled = stalled | (collision & ~zero)
            active = active & ~(zero | collision)
        bias = torch.where(flat, logit_mu - z[..., 0], bias)
        bias = torch.where(interior, bias, 0)
        logits = z + bias[..., None]
        logits = torch.where(flat[..., None], logit_mu[..., None], logits)
        logits = torch.where(interior[..., None], logits, 0)
        tail = tails(logits)
        s = tail * (1 - tail)
        if bool(torch.any(interior[..., None] & (tail == 0))) or bool(torch.any(interior & (sum16(s) == 0))):
            raise FloatingPointError("Interior sigmoid sensitivity underflow")
        p = torch.where(logits >= 0, 1 - tail, tail)
        p = torch.where(flat[..., None], mu[..., None], p)
        p = torch.where(interior[..., None], p, mu[..., None])
        branch = torch.where(flat, 1, 0)
        branch = torch.where(mu == 0, 2, torch.where(mu == 1, 3, branch)).to(torch.int8)
        mass_error = sum16(p) / 16 - mu
        stable_residual = torch.where(interior, residual(logits, safe_mu), 0)
        minimum_tail = torch.amin(tail, dim=-1)
        ctx.save_for_backward(s, interior)
        ctx.set_materialize_grads(False)
        diagnostics = (branch, bias, mass_error, stable_residual, iterations,
                       interior, exact_root | flat, stalled, active, minimum_tail)
        ctx.mark_non_differentiable(*diagnostics)
        return (p, logits, *diagnostics)

    @staticmethod
    def backward(ctx, grad_p, grad_logits, *unused):
        s, interior = ctx.saved_tensors
        gp = torch.zeros_like(s) if grad_p is None else grad_p
        gt = torch.zeros_like(s) if grad_logits is None else grad_logits
        total = sum16(s)
        safe_total = torch.where(interior, total, 1)
        weighted = sum16(s * gp)
        plain = sum16(gt)
        gz = s * (gp - (weighted / safe_total)[..., None]) + gt - s * (plain / safe_total)[..., None]
        gmu = 16 * (weighted + plain) / safe_total
        return torch.where(interior[..., None], gz, 0), torch.where(interior, gmu, 0)


def calibrate(raw, mu):
    """Same API as field_scalar.calibrate, with combined p/logits autograd."""
    if raw.dtype not in (torch.float32, torch.float64) or raw.ndim < 1 or raw.shape[-1] != 16:
        raise ValueError("raw must be F32/F64 [...,16]")
    mu = torch.as_tensor(mu, dtype=raw.dtype, device=raw.device)
    mu = torch.broadcast_to(mu, raw.shape[:-1])
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(mu).all()) or bool(torch.any((mu < 0) | (mu > 1))):
        raise ValueError("Nonfinite raw or mean outside [0,1]")
    # Keeping the softcap outside the custom function preserves its native
    # autograd chain. The custom function only differentiates calibration.
    z = CAP * torch.tanh(raw / CAP)
    result = _Calibrated.apply(z, mu)
    keys = ("branch", "bias", "mass_error", "stable_residual", "iterations",
            "interior", "exact_root", "stalled", "budget_exhausted", "minimum_tail")
    return result[0], result[1], dict(zip(keys, result[2:]))
