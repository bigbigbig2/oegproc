"""Train, freeze, and evaluate the Gate 1B directional multi-scale MatSynth micro-prior (v2).

Preserves `fit_micro.py` (`matsynth_micro_v1.oegprior`, 1,432 B) untouched as the isotropic v1
control baseline while upgrading S2 to a 32-archetype directional (HL/LH/HH x 7 physical channels
= 21-D) three-scale (8px -> 4px -> 2px) parity-conditioned wavelet GSM tree coupled to the
64-byte `int8` macroblock latent (`OEGPRIOR` num_sections=2, 429,248 B <= 4 MiB).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import math
import struct

import numpy as np

from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.data.matsynth_loader import iter_matsynth_crops
from oegproc.prior import fit_micro as fit_micro_v1


CHANNELS = 7
ORIENTS = 3
DETAIL_DIM = ORIENTS * CHANNELS  # 21: [HL(7), LH(7), HH(7)]
SCALES = 3                       # s=0 (8px), s=1 (4px), s=2 (2px)
ROUGH_BINS = 2                   # b=0 (<0.5), b=1 (>=0.5)
ARCHETYPES = 32
LATENT_DIM = 64

TRIL_INDICES = np.tril_indices(DETAIL_DIM)
TRIL_COUNT = len(TRIL_INDICES[0])        # 231
MAT_COUNT = DETAIL_DIM * DETAIL_DIM      # 441

HEADER_STRUCT = struct.Struct("<8sIIIIII32s")  # 64 B exact
VERSION = 0x00040000
NUM_SECTIONS = 2
BUNDLE_V2_NAME = "matsynth_micro_v2.oegprior"

PAYLOAD_FLOATS = (
    ROUGH_BINS * ARCHETYPES
    + ARCHETYPES * SCALES * 4
    + ARCHETYPES * SCALES * TRIL_COUNT
    + ARCHETYPES * 2 * 3 * MAT_COUNT
)  # 64 + 384 + 22176 + 84672 = 107,296 floats = 429,184 B
EXPECTED_BUNDLE_BYTES = HEADER_STRUCT.size + PAYLOAD_FLOATS * 4  # 429,248 B

QUANT_VARIANCE_FLOOR = 1.0 / (12.0 * 255.0 * 255.0)
RIDGE_LAMBDA = 0.05
SHRINKAGE_ALPHA = 0.02
GSM_MAX_STEPS = 128
GSM_STOP_TOL = 1e-7
TREE_EM_STEPS = 14
TREE_EM_TOL = 1e-4


def _physical_fields_from_u8(raw_u8: np.ndarray) -> np.ndarray:
    """Convert raw uint8 SVBRDF patch (..., 9) to 7 coupled physical channels [RGB_lin, sx, sy, AO, Rough]."""
    raw = raw_u8[..., :7].astype(np.float32) / np.float32(255.0)
    rgb = raw[..., :3]
    rgb_lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xy = 2.0 * raw[..., 3:5] - 1.0
    z = np.sqrt(np.maximum(1.0 - np.sum(xy * xy, axis=-1, keepdims=True), (2.0 / 255.0) ** 2))
    return np.concatenate((rgb_lin, xy / z, raw[..., 5:7]), axis=-1).astype(np.float32)


def extract_crop_trees(item: dict, ordinal: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 64 phase-rotated 8x8 three-level directional Haar trees from one 512x512 crop.

    Returns:
      u0: (N, 21)         scale 8px directional vector [HL(7), LH(7), HH(7)]
      u1: (N, 4, 21)      scale 4px children in quadrant order (qy=0..1, qx=0..1)
      u2: (N, 4, 4, 21)   scale 2px grandchildren in quadrant order (qy, qx), (ry, rx)
      rough_bin: (N,)     int64 in {0, 1} from 8x8 mean linear roughness >= 0.5
    """
    raw_u8 = item["raw_u8"]
    height, width = raw_u8.shape[:2]
    span = 8
    by, bx = height // span, width // span
    gy, gx = min(8, by), min(8, bx)
    if not gy or not gx:
        empty = np.zeros((0, DETAIL_DIM), dtype=np.float32)
        return (
            empty,
            np.zeros((0, 4, DETAIL_DIM), dtype=np.float32),
            np.zeros((0, 4, 4, DETAIL_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    sy, sx = by // gy, bx // gx
    ys = (np.arange(gy) * sy + (ordinal // sx) % sy) * span
    xs = (np.arange(gx) * sx + ordinal % sx) * span
    offs = np.arange(span)
    patches_u8 = raw_u8[
        ys[:, None, None, None] + offs[None, None, :, None],
        xs[None, :, None, None] + offs[None, None, None, :],
    ]  # (gy, gx, 8, 8, 9)
    fields = _physical_fields_from_u8(patches_u8).reshape(-1, 8, 8, CHANNELS)  # (N, 8, 8, 7)

    # Fine scale s=2 (2x2 pixels -> 4x4 grid of 2x2 blocks -> regrouped by 2x2 parent quadrant q and child r)
    f_s2 = fields.reshape(-1, 2, 2, 2, 2, 2, 2, CHANNELS)
    # Axes: (N, qy=2, ry=2, py=2, qx=2, rx=2, px=2, C) -> transpose to (N, qy, qx, ry, rx, py, px, C)
    f_s2_t = f_s2.transpose(0, 1, 4, 2, 5, 3, 6, 7)
    a2, b2, c2, d2 = f_s2_t[..., 0, 0, :], f_s2_t[..., 0, 1, :], f_s2_t[..., 1, 0, :], f_s2_t[..., 1, 1, :]
    u2 = (
        np.concatenate(((a2 - b2 + c2 - d2), (a2 + b2 - c2 - d2), (a2 - b2 - c2 + d2)), axis=-1)
        * np.float32(0.5)
    ).reshape(-1, 4, 4, DETAIL_DIM)
    m2 = (a2 + b2 + c2 + d2) * np.float32(0.25)  # (N, 2, 2, 2, 2, C): (N, qy, qx, ry, rx, C)

    # Mid scale s=1 (4x4 pixels: 2x2 means of m2 over ry, rx)
    a1, b1, c1, d1 = m2[..., 0, 0, :], m2[..., 0, 1, :], m2[..., 1, 0, :], m2[..., 1, 1, :]
    u1 = (
        np.concatenate(((a1 - b1 + c1 - d1), (a1 + b1 - c1 - d1), (a1 - b1 - c1 + d1)), axis=-1)
        * np.float32(0.5)
    ).reshape(-1, 4, DETAIL_DIM)
    m1 = (a1 + b1 + c1 + d1) * np.float32(0.25)  # (N, 2, 2, C): (N, qy, qx, C)

    # Coarse scale s=0 (8x8 pixels: 2x2 means of m1 over qy, qx)
    a0, b0, c0, d0 = m1[:, 0, 0, :], m1[:, 0, 1, :], m1[:, 1, 0, :], m1[:, 1, 1, :]
    u0 = (
        np.concatenate(((a0 - b0 + c0 - d0), (a0 + b0 - c0 - d0), (a0 - b0 - c0 + d0)), axis=-1)
        * np.float32(0.5)
    )
    dc = (a0 + b0 + c0 + d0) * np.float32(0.25)
    rough_bin = (dc[:, 6] >= 0.5).astype(np.int64)
    return u0, u1, u2, rough_bin


def _material_signature(u0: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Compute a 42-D translation-invariant directional & cross-channel signature for one material."""
    eps = 1e-8
    feats: list[float] = []
    for arr in (u0, u1.reshape(-1, DETAIL_DIM), u2.reshape(-1, DETAIL_DIM)):
        by_o = arr.reshape(-1, ORIENTS, CHANNELS)
        # 3 directional log-energies
        o_var = np.mean(by_o * by_o, axis=(0, 2)) + eps
        feats.extend(np.log(o_var).tolist())
        # Diagonal tilt correlation corr(HL, LH) averaged across channels
        hl_lh = float(np.mean(by_o[:, 0, :] * by_o[:, 1, :]) / np.sqrt(o_var[0] * o_var[1]))
        feats.append(hl_lh)
        # 7 physical channel log-energies
        c_var = np.mean(by_o * by_o, axis=(0, 1)) + eps
        feats.extend(np.log(c_var).tolist())
        # Physical normal-slope to luma/AO directional couplings + kurtosis proxy
        luma_hl = by_o[:, 0, :3].mean(axis=-1)
        luma_lh = by_o[:, 1, :3].mean(axis=-1)
        sx_hl = by_o[:, 0, 3]
        sy_lh = by_o[:, 1, 4]
        ao_all = by_o[:, :, 5].reshape(-1)
        luma_all = by_o[:, :, :3].mean(axis=-1).reshape(-1)
        c1 = float(np.mean(luma_hl * sx_hl) / (np.std(luma_hl) * np.std(sx_hl) + eps))
        c2 = float(np.mean(luma_lh * sy_lh) / (np.std(luma_lh) * np.std(sy_lh) + eps))
        c3 = float(np.mean(luma_all * ao_all) / (np.std(luma_all) * np.std(ao_all) + eps))
        feats.extend([c1, c2, c3])
    return np.asarray(feats, dtype=np.float64)


def _balanced_kmeans_init(signatures: np.ndarray, k: int, min_count: int = 8, seed: int = 20260402) -> np.ndarray:
    """Deterministic K-Means++ with minimum cluster occupancy enforcement on standardized material signatures."""
    n = signatures.shape[0]
    mean = signatures.mean(axis=0, keepdims=True)
    std = np.maximum(signatures.std(axis=0, keepdims=True), 1e-6)
    x = (signatures - mean) / std
    rng = np.random.default_rng(seed)

    best_labels = np.zeros(n, dtype=np.int64)
    best_inertia = math.inf
    for _ in range(8):
        centers = np.empty((k, x.shape[1]), dtype=np.float64)
        first = int(rng.integers(0, n))
        centers[0] = x[first]
        dist_sq = np.sum((x - centers[0]) ** 2, axis=1)
        for c in range(1, k):
            probs = dist_sq / max(float(dist_sq.sum()), 1e-12)
            idx = int(rng.choice(n, p=probs))
            centers[c] = x[idx]
            dist_sq = np.minimum(dist_sq, np.sum((x - centers[c]) ** 2, axis=1))

        labels = np.zeros(n, dtype=np.int64)
        for _step in range(80):
            dmat = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            new_labels = np.argmin(dmat, axis=1)
            if np.array_equal(new_labels, labels) and _step > 0:
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = x[mask].mean(axis=0)
                else:
                    farthest = int(np.argmax(np.min(dmat, axis=1)))
                    centers[c] = x[farthest]
                    labels[farthest] = c

        # Enforce minimum cluster size by reassigning closest points from surplus clusters.
        dmat = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        counts = np.bincount(labels, minlength=k)
        while np.any(counts < min_count):
            c_small = int(np.argmin(counts))
            candidates = np.where(counts[labels] > min_count + 2)[0]
            if candidates.size == 0:
                break
            pick = int(candidates[np.argmin(dmat[candidates, c_small])])
            counts[labels[pick]] -= 1
            labels[pick] = c_small
            counts[c_small] += 1

        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def _fit_1d_gsm_scales(torch, m_norm, weights):
    """Fit 2-component GSM variance multipliers (w0, s0, s1) on pre-whitened D-dimensional norms m_i = ||z_i||^2 / D.

    Under r ~ w0 N(0, s0^2 Sigma) + (1-w0) N(0, s1^2 Sigma), the log-density up to Sigma's constant is:
      log [ w0 * s0^(-D) * exp(-0.5 * D * m_i / s0^2) + (1-w0) * s1^(-D) * exp(-0.5 * D * m_i / s1^2) ].
    """
    d = float(DETAIL_DIM)
    w_sum = weights.sum().clamp_min(1e-12)
    w_norm = weights / w_sum
    w0 = m_norm.new_tensor(0.65)
    v0 = m_norm.new_tensor(0.45)
    v1 = m_norm.new_tensor(2.20)
    prev_ll = -math.inf
    converged = False
    steps_used = GSM_MAX_STEPS
    for step in range(1, GSM_MAX_STEPS + 1):
        lp0 = torch.log(w0) - 0.5 * d * (torch.log(v0) + m_norm / v0)
        lp1 = torch.log(1.0 - w0) - 0.5 * d * (torch.log(v1) + m_norm / v1)
        lmax = torch.maximum(lp0, lp1)
        ltot = lmax + torch.log(torch.exp(lp0 - lmax) + torch.exp(lp1 - lmax))
        ll = float((w_norm * ltot).sum())
        if abs(ll - prev_ll) <= GSM_STOP_TOL:
            converged = True
            steps_used = step
            break
        prev_ll = ll
        r0 = torch.exp(lp0 - ltot)
        r1 = 1.0 - r0
        mass0 = (w_norm * r0).sum().clamp(0.02, 0.98)
        mass1 = 1.0 - mass0
        v0 = ((w_norm * r0 * m_norm).sum() / mass0).clamp(1e-3, 50.0)
        v1 = ((w_norm * r1 * m_norm).sum() / mass1).clamp(1e-3, 100.0)
        if float(v0) > float(v1):
            v0, v1 = v1, v0
            mass0 = 1.0 - mass0
        w0 = mass0
    return float(w0), math.sqrt(float(v0)), math.sqrt(float(v1)), steps_used, converged


def _predict_quadrants(u_parent, pred_3x21x21, sx_q, sy_q):
    """Evaluate (A0 + sx*Ax + sy*Ay) u_parent across 4 quadrants without 63-col expansion."""
    p0 = u_parent @ pred_3x21x21[0].T
    px = u_parent @ pred_3x21x21[1].T
    py = u_parent @ pred_3x21x21[2].T
    return p0[:, None, :] + sx_q * px[:, None, :] + sy_q * py[:, None, :]


def _solve_orthogonal_quadrant_ridge(torch, u_parent, u_child_4, w_parent_norm, eye21):
    """Exact closed-form ridge solution exploiting quadrant parity orthogonality (1, sx, sy)."""
    sx_q = u_parent.new_tensor([1.0, -1.0, 1.0, -1.0]).reshape(1, 4, 1)
    sy_q = u_parent.new_tensor([1.0, 1.0, -1.0, -1.0]).reshape(1, 4, 1)
    b0 = u_child_4.mean(dim=1)
    bx = (sx_q * u_child_4).mean(dim=1)
    by = (sy_q * u_child_4).mean(dim=1)
    up_w = u_parent * w_parent_norm[:, None]
    gram = up_w.T @ u_parent
    ridge = RIDGE_LAMBDA * (torch.diagonal(gram).mean().clamp_min(1e-8))
    rhs = torch.cat((up_w.T @ b0, up_w.T @ bx, up_w.T @ by), dim=1)
    sol = torch.linalg.solve(gram + ridge * eye21, rhs)
    return sol.reshape(DETAIL_DIM, 3, DETAIL_DIM).permute(1, 2, 0).contiguous()


def _fit_archetype_parameters(torch, u0, u1, u2, resp, global_covs):
    """Closed-form M-step for all K=32 archetypes on CUDA float64 (< 300 MiB VRAM)."""
    k_count = resp.shape[1]
    eye21 = torch.eye(DETAIL_DIM, dtype=u0.dtype, device=u0.device)
    sx_q = u0.new_tensor([1.0, -1.0, 1.0, -1.0]).reshape(1, 4, 1)
    sy_q = u0.new_tensor([1.0, 1.0, -1.0, -1.0]).reshape(1, 4, 1)

    cholesky_out = torch.empty((k_count, SCALES, DETAIL_DIM, DETAIL_DIM), dtype=u0.dtype, device=u0.device)
    gsm_out = torch.empty((k_count, SCALES, 4), dtype=u0.dtype, device=u0.device)
    pred_out = torch.empty((k_count, 2, 3, DETAIL_DIM, DETAIL_DIM), dtype=u0.dtype, device=u0.device)

    u1_flat = u1.reshape(-1, DETAIL_DIM)
    u2_quad = u2.reshape(-1, 4, DETAIL_DIM)

    gsm_converged_count = 0
    gsm_max_step_seen = 0

    for k in range(k_count):
        wk0 = resp[:, k].clamp_min(1e-12)
        wk0_norm = wk0 / wk0.sum()

        # Scale 0 (8px root)
        cov0 = (u0 * wk0_norm[:, None]).T @ u0
        cov0 = (1.0 - SHRINKAGE_ALPHA) * cov0 + SHRINKAGE_ALPHA * global_covs[0] + QUANT_VARIANCE_FLOOR * eye21
        l0 = torch.linalg.cholesky(cov0)
        l0_inv = torch.linalg.solve_triangular(l0, eye21, upper=False)
        e0 = (u0 @ l0_inv.T).square().mean(dim=1)
        w0_0, s0_0, s1_0, st0, conv0 = _fit_1d_gsm_scales(torch, e0, wk0_norm)
        norm0 = math.sqrt(w0_0 * s0_0 * s0_0 + (1.0 - w0_0) * s1_0 * s1_0)
        l0 = l0 / norm0
        s0_0 *= norm0
        s1_0 *= norm0
        e0 = e0 * (norm0 * norm0)
        cholesky_out[k, 0] = l0
        gsm_out[k, 0] = u0.new_tensor([w0_0, s0_0, s1_0, 0.0])
        gsm_converged_count += int(conv0)
        gsm_max_step_seen = max(gsm_max_step_seen, st0)

        # Transition 0 -> 1 (8px -> 4px)
        pred1 = _solve_orthogonal_quadrant_ridge(torch, u0, u1, wk0_norm, eye21)
        pred_out[k, 0] = pred1
        res1 = (u1 - _predict_quadrants(u0, pred1, sx_q, sy_q)).reshape(-1, DETAIL_DIM)
        wk1_norm = wk0_norm.repeat_interleave(4) * 0.25

        cov1 = (res1 * wk1_norm[:, None]).T @ res1
        cov1 = (1.0 - SHRINKAGE_ALPHA) * cov1 + SHRINKAGE_ALPHA * global_covs[1] + QUANT_VARIANCE_FLOOR * eye21
        l1 = torch.linalg.cholesky(cov1)
        l1_inv = torch.linalg.solve_triangular(l1, eye21, upper=False)
        m1 = (res1 @ l1_inv.T).square().mean(dim=1)
        ep0 = e0.clamp_max(16.0).repeat_interleave(4)
        ep0_mean = (wk1_norm * ep0).sum()
        m1_mean = (wk1_norm * m1).sum()
        ep0_var = (wk1_norm * (ep0 - ep0_mean).square()).sum().clamp_min(1e-8)
        slope1 = ((wk1_norm * (ep0 - ep0_mean) * (m1 - m1_mean)).sum() / ep0_var).clamp(0.0, 2.0)
        base1 = (m1_mean - slope1 * ep0_mean).clamp_min(0.25 * m1_mean.clamp_min(1e-6))
        gamma1 = float((slope1 / base1).clamp(0.0, 1.5))
        vol1 = 1.0 + gamma1 * ep0
        m1_unvol = m1 / vol1
        vscale1 = math.sqrt(float((wk1_norm * m1_unvol).sum().clamp_min(1e-6)))
        l1 = l1 * vscale1
        m1_norm = m1_unvol / (vscale1 * vscale1)
        w0_1, s0_1, s1_1, st1, conv1 = _fit_1d_gsm_scales(torch, m1_norm, wk1_norm)
        norm1 = math.sqrt(w0_1 * s0_1 * s0_1 + (1.0 - w0_1) * s1_1 * s1_1)
        l1 = l1 / norm1
        s0_1 *= norm1
        s1_1 *= norm1
        e1 = (m1 / (vscale1 * vscale1)) * (norm1 * norm1)
        cholesky_out[k, 1] = l1
        gsm_out[k, 1] = u0.new_tensor([w0_1, s0_1, s1_1, gamma1])
        gsm_converged_count += int(conv1)
        gsm_max_step_seen = max(gsm_max_step_seen, st1)

        # Transition 1 -> 2 (4px -> 2px)
        pred2 = _solve_orthogonal_quadrant_ridge(torch, u1_flat, u2_quad, wk1_norm, eye21)
        pred_out[k, 1] = pred2
        res2 = (u2_quad - _predict_quadrants(u1_flat, pred2, sx_q, sy_q)).reshape(-1, DETAIL_DIM)
        wk2_norm = wk1_norm.repeat_interleave(4) * 0.25

        cov2 = (res2 * wk2_norm[:, None]).T @ res2
        cov2 = (1.0 - SHRINKAGE_ALPHA) * cov2 + SHRINKAGE_ALPHA * global_covs[2] + QUANT_VARIANCE_FLOOR * eye21
        l2 = torch.linalg.cholesky(cov2)
        l2_inv = torch.linalg.solve_triangular(l2, eye21, upper=False)
        m2 = (res2 @ l2_inv.T).square().mean(dim=1)
        ep1 = e1.clamp_max(16.0).repeat_interleave(4)
        ep1_mean = (wk2_norm * ep1).sum()
        m2_mean = (wk2_norm * m2).sum()
        ep1_var = (wk2_norm * (ep1 - ep1_mean).square()).sum().clamp_min(1e-8)
        slope2 = ((wk2_norm * (ep1 - ep1_mean) * (m2 - m2_mean)).sum() / ep1_var).clamp(0.0, 2.0)
        base2 = (m2_mean - slope2 * ep1_mean).clamp_min(0.25 * m2_mean.clamp_min(1e-6))
        gamma2 = float((slope2 / base2).clamp(0.0, 1.5))
        vol2 = 1.0 + gamma2 * ep1
        m2_unvol = m2 / vol2
        vscale2 = math.sqrt(float((wk2_norm * m2_unvol).sum().clamp_min(1e-6)))
        l2 = l2 * vscale2
        m2_norm = m2_unvol / (vscale2 * vscale2)
        w0_2, s0_2, s1_2, st2, conv2 = _fit_1d_gsm_scales(torch, m2_norm, wk2_norm)
        norm2 = math.sqrt(w0_2 * s0_2 * s0_2 + (1.0 - w0_2) * s1_2 * s1_2)
        l2 = l2 / norm2
        s0_2 *= norm2
        s1_2 *= norm2
        cholesky_out[k, 2] = l2
        gsm_out[k, 2] = u0.new_tensor([w0_2, s0_2, s1_2, gamma2])
        gsm_converged_count += int(conv2)
        gsm_max_step_seen = max(gsm_max_step_seen, st2)

    return cholesky_out, gsm_out, pred_out, gsm_converged_count, gsm_max_step_seen


def _poly_exp4(torch_or_np, v):
    """Exact C++20/WGSL degree-6 Horner polynomial (P_6(v/4))^4 matching client evaluation."""
    x = v * 0.25
    p = 1.0 + x * (
        1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x * ((1.0 / 120.0) + x * (1.0 / 720.0)))))
    )
    p2 = p * p
    return p2 * p2


def _decode_latent_modulators(torch, latent_i8, prior_weights_row, gsm_params):
    """Decode 64-byte int8 latent into normalized archetype weights, diagonal scale gains, and cross-scale gains."""
    z = torch.clamp(latent_i8.to(prior_weights_row.dtype) / 127.0, -1.0, 1.0)
    tilt = _poly_exp4(torch, 4.0 * z[:32])
    unnorm_w = prior_weights_row * tilt
    arch_weights = unnorm_w / unnorm_w.sum()

    orient_g = _poly_exp4(torch, 0.69314718 * z[32:41].reshape(SCALES, ORIENTS))
    cg = _poly_exp4(torch, 0.91629073 * z[41:56].reshape(SCALES, 5))
    rb_skew = _poly_exp4(torch, 0.35 * z[63])
    chan_g = torch.stack(
        (cg[:, 0] * rb_skew, cg[:, 0], cg[:, 0] / rb_skew, cg[:, 1], cg[:, 2], cg[:, 3], cg[:, 4]),
        dim=-1,
    )
    diag_gains = (orient_g[:, :, None] * chan_g[:, None, :]).reshape(SCALES, DETAIL_DIM)

    beta_cross = 1.0 + 0.5 * z[56:58]
    w0_base = gsm_params[:, :, 0].clamp(1e-4, 1.0 - 1e-4)
    w_num = w0_base * _poly_exp4(torch, 1.5 * z[58:61].unsqueeze(0))
    w0_mod = w_num / (w_num + (1.0 - w0_base))
    return arch_weights, diag_gains, beta_cross, w0_mod


def _tree_log_density_per_archetype(
    torch,
    u0,
    u1,
    u2,
    cholesky_factors,
    gsm_params,
    cross_pred,
    *,
    chol_inv=None,
    diag_gains=None,
    beta_cross=None,
    w0_override=None,
    chunk_trees: int = 512,
):
    """Exact normalized joint log-density log p_k(u0, u1, u2 | z) -> shape (N, K)."""
    n_trees = u0.shape[0]
    k_count = cholesky_factors.shape[0]
    const_21 = DETAIL_DIM * math.log(2.0 * math.pi)
    if chol_inv is None:
        eye21 = torch.eye(DETAIL_DIM, dtype=u0.dtype, device=u0.device)
        chol_inv = torch.linalg.solve_triangular(
            cholesky_factors, eye21.expand_as(cholesky_factors), upper=False
        )

    sx_4 = u0.new_tensor([1.0, -1.0, 1.0, -1.0]).reshape(1, 1, 4, 1)
    sy_4 = u0.new_tensor([1.0, 1.0, -1.0, -1.0]).reshape(1, 1, 4, 1)
    sx_5 = sx_4.reshape(1, 1, 1, 4, 1)
    sy_5 = sy_4.reshape(1, 1, 1, 4, 1)

    if diag_gains is None:
        inv_d = u0.new_ones((SCALES, DETAIL_DIM))
        log_d_sum = u0.new_zeros((SCALES,))
    else:
        inv_d = 1.0 / diag_gains
        log_d_sum = torch.log(diag_gains).sum(dim=-1)

    b0 = 1.0 if beta_cross is None else beta_cross[0]
    b1 = 1.0 if beta_cross is None else beta_cross[1]

    base_logdets = (
        2.0 * torch.diagonal(cholesky_factors, dim1=-2, dim2=-1).log().sum(dim=-1)
        + 2.0 * log_d_sum[None, :]
    )  # (K, 3)

    w0_all = gsm_params[:, :, 0] if w0_override is None else w0_override  # (K, 3)
    s0_all = gsm_params[:, :, 1]
    s1_all = gsm_params[:, :, 2]
    gamma_all = gsm_params[:, :, 3]

    def _gsm_logp(quad_sum, base_logdet, w0, s0, s1, vol_mult):
        v0 = (s0 * s0) * vol_mult
        v1 = (s1 * s1) * vol_mult
        lp0 = torch.log(w0) - 0.5 * (quad_sum / v0 + base_logdet + DETAIL_DIM * torch.log(v0) + const_21)
        lp1 = torch.log(1.0 - w0) - 0.5 * (quad_sum / v1 + base_logdet + DETAIL_DIM * torch.log(v1) + const_21)
        return torch.logaddexp(lp0, lp1)

    out_logp = torch.empty((n_trees, k_count), dtype=u0.dtype, device=u0.device)

    for start in range(0, n_trees, chunk_trees):
        end = min(start + chunk_trees, n_trees)
        b_sz = end - start
        u0_c = u0[start:end]  # (B, 21)
        u1_c = u1[start:end]  # (B, 4, 21)
        u2_c = u2[start:end].reshape(b_sz, 4, 4, DETAIL_DIM)  # (B, 4, 4, 21)

        # Root s=0 (B, K)
        u0_scaled = u0_c * inv_d[0]
        q0 = torch.einsum("bi,kji->bkj", u0_scaled, chol_inv[:, 0]).square().sum(dim=-1)
        e0 = (q0 / float(DETAIL_DIM)).clamp_max(16.0)
        lp_root = _gsm_logp(
            q0,
            base_logdets[None, :, 0],
            w0_all[None, :, 0],
            s0_all[None, :, 0],
            s1_all[None, :, 0],
            1.0,
        )

        # Mid s=1 (B, K, 4)
        if cross_pred is None:
            res1 = u1_c[:, None, :, :] * inv_d[1][None, None, None, :]
        else:
            p1 = torch.einsum("bi,kpji->bkpj", u0_c, cross_pred[:, 0])  # (B, K, 3, 21)
            pred1 = p1[:, :, 0:1, :] + sx_4 * p1[:, :, 1:2, :] + sy_4 * p1[:, :, 2:3, :]
            res1 = (u1_c[:, None, :, :] - b0 * pred1) * inv_d[1][None, None, None, :]
        q1 = torch.einsum("bkqi,kji->bkqj", res1, chol_inv[:, 1]).square().sum(dim=-1)
        vol1 = 1.0 + gamma_all[None, :, 1, None] * e0[:, :, None]
        lp_mid = _gsm_logp(
            q1,
            base_logdets[None, :, 1, None],
            w0_all[None, :, 1, None],
            s0_all[None, :, 1, None],
            s1_all[None, :, 1, None],
            vol1,
        )
        lp_mid_tree = lp_mid.sum(dim=2)
        e1 = (q1 / (float(DETAIL_DIM) * vol1)).clamp_max(16.0)

        # Fine s=2 (B, K, 4, 4)
        if cross_pred is None:
            res2 = u2_c[:, None, :, :, :] * inv_d[2][None, None, None, None, :]
        else:
            p2 = torch.einsum("bmi,kpji->bkmpj", u1_c, cross_pred[:, 1])  # (B, K, 4, 3, 21)
            pred2 = p2[:, :, :, 0:1, :] + sx_5 * p2[:, :, :, 1:2, :] + sy_5 * p2[:, :, :, 2:3, :]
            res2 = (u2_c[:, None, :, :, :] - b1 * pred2) * inv_d[2][None, None, None, None, :]
        q2 = torch.einsum("bkmfi,kji->bkmfj", res2, chol_inv[:, 2]).square().sum(dim=-1)
        vol2 = 1.0 + gamma_all[None, :, 2, None, None] * e1[:, :, :, None]
        lp_fine = _gsm_logp(
            q2,
            base_logdets[None, :, 2, None, None],
            w0_all[None, :, 2, None, None],
            s0_all[None, :, 2, None, None],
            s1_all[None, :, 2, None, None],
            vol2,
        )
        lp_fine_tree = lp_fine.sum(dim=(2, 3))

        out_logp[start:end] = lp_root + lp_mid_tree + lp_fine_tree

    return out_logp


def infer_macroblock_latent_i8(
    torch,
    u0,
    u1,
    u2,
    rough_bin: int,
    prior_weights,
    cholesky_factors,
    gsm_params,
    cross_pred,
    *,
    lp_k_precomputed=None,
    chol_inv=None,
) -> np.ndarray:
    """Closed-form moment + posterior encoder mapping a crop/macroblock's trees to int8[64] S2 latent."""
    latent = np.zeros(LATENT_DIM, dtype=np.int8)
    if u0.shape[0] == 0:
        return latent

    # 1. Archetype posterior tilt z[0..31] from zero-modulator tree log-likelihoods
    lp_k = (
        lp_k_precomputed
        if lp_k_precomputed is not None
        else _tree_log_density_per_archetype(
            torch, u0, u1, u2, cholesky_factors, gsm_params, cross_pred, chol_inv=chol_inv
        )
    )
    pi_row = prior_weights[rough_bin]
    log_post = lp_k + torch.log(pi_row)[None, :]
    post = torch.softmax(log_post - log_post.max(dim=1, keepdim=True).values, dim=1).mean(dim=0)  # (K,)
    ratio = torch.log((post + 1e-4) / (pi_row + 1e-4))
    ratio = ratio - ratio.mean()
    z_arch = torch.clamp(torch.round((ratio / 4.0) * 127.0), -127.0, 127.0)
    latent[:32] = z_arch.to(torch.int8).cpu().numpy()

    # 2. Expected directional & channel variance vs empirical patch directional & channel variance
    # Compute mixture-weighted expected diagonal variance at each scale from L_{k,s}
    diag_var_k = cholesky_factors.square().sum(dim=-1)  # (K, 3, 21)
    exp_var = (post[:, None, None] * diag_var_k).sum(dim=0)  # (3, 21)
    emp_vars = torch.stack(
        (
            u0.square().mean(dim=0),
            u1.reshape(-1, DETAIL_DIM).square().mean(dim=0),
            u2.reshape(-1, DETAIL_DIM).square().mean(dim=0),
        ),
        dim=0,
    ) + QUANT_VARIANCE_FLOOR

    emp_3 = emp_vars.reshape(SCALES, ORIENTS, CHANNELS)
    exp_3 = exp_var.reshape(SCALES, ORIENTS, CHANNELS) + QUANT_VARIANCE_FLOOR

    # Channel group amplitude gain (5 groups: RGB, sx, sy, AO, Rough)
    emp_cg = torch.stack(
        (
            emp_3[:, :, :3].mean(dim=(1, 2)),
            emp_3[:, :, 3].mean(dim=1),
            emp_3[:, :, 4].mean(dim=1),
            emp_3[:, :, 5].mean(dim=1),
            emp_3[:, :, 6].mean(dim=1),
        ),
        dim=-1,
    )  # (3, 5)
    exp_cg = torch.stack(
        (
            exp_3[:, :, :3].mean(dim=(1, 2)),
            exp_3[:, :, 3].mean(dim=1),
            exp_3[:, :, 4].mean(dim=1),
            exp_3[:, :, 5].mean(dim=1),
            exp_3[:, :, 6].mean(dim=1),
        ),
        dim=-1,
    )
    cg_log_gain = 0.5 * torch.log(emp_cg / exp_cg)
    z_cg = torch.clamp(torch.round((cg_log_gain / math.log(2.5)) * 127.0), -127.0, 127.0)
    latent[41:56] = z_cg.reshape(-1).to(torch.int8).cpu().numpy()

    # Residual directional anisotropy gain after accounting for channel-group gains
    cg_decoded = torch.exp(math.log(2.5) * (z_cg / 127.0))
    chan_scale_sq = torch.stack(
        (
            cg_decoded[:, 0],
            cg_decoded[:, 0],
            cg_decoded[:, 0],
            cg_decoded[:, 1],
            cg_decoded[:, 2],
            cg_decoded[:, 3],
            cg_decoded[:, 4],
        ),
        dim=-1,
    ).square()
    adj_exp_o = (exp_3 * chan_scale_sq[:, None, :]).mean(dim=2)
    emp_o = emp_3.mean(dim=2)
    o_log_gain = 0.5 * torch.log(emp_o / adj_exp_o)
    z_orient = torch.clamp(torch.round((o_log_gain / math.log(2.0)) * 127.0), -127.0, 127.0)
    latent[32:41] = z_orient.reshape(-1).to(torch.int8).cpu().numpy()

    # Red-Blue chroma balance z[63]
    r_std = math.sqrt(float(emp_3[:, :, 0].mean()) / float(exp_3[:, :, 0].mean()))
    b_std = math.sqrt(float(emp_3[:, :, 2].mean()) / float(exp_3[:, :, 2].mean()))
    rb_log = 0.5 * math.log(max(r_std, 1e-4) / max(b_std, 1e-4))
    latent[63] = np.int8(np.clip(round((rb_log / 0.35) * 127.0), -127, 127))
    return latent


def pack_v2_bundle(
    prior_weights: np.ndarray,
    gsm_params: np.ndarray,
    cholesky_factors: np.ndarray,
    cross_pred: np.ndarray,
) -> bytes:
    """Serialize frozen float32 v2 tables into the 429,248-byte OEGPRIOR binary bundle."""
    pw = np.asarray(prior_weights, dtype="<f4").reshape(ROUGH_BINS, ARCHETYPES)
    gp = np.asarray(gsm_params, dtype="<f4").reshape(ARCHETYPES, SCALES, 4)
    cf = np.asarray(cholesky_factors, dtype="<f4").reshape(ARCHETYPES, SCALES, DETAIL_DIM, DETAIL_DIM)
    tril = cf[:, :, TRIL_INDICES[0], TRIL_INDICES[1]]  # (32, 3, 231)
    cp = np.asarray(cross_pred, dtype="<f4").reshape(ARCHETYPES, 2, 3, MAT_COUNT)

    payload = b"".join((pw.tobytes(), gp.tobytes(), tril.tobytes(), cp.tobytes()))
    if len(payload) != PAYLOAD_FLOATS * 4:
        raise RuntimeError(f"Unexpected v2 payload size: {len(payload)}")
    digest = hashlib.sha256(payload).digest()
    header = HEADER_STRUCT.pack(
        b"OEGPRIOR",
        VERSION,
        HEADER_STRUCT.size + len(payload),
        NUM_SECTIONS,
        ARCHETYPES,
        SCALES,
        DETAIL_DIM,
        digest,
    )
    blob = header + payload
    if len(blob) != EXPECTED_BUNDLE_BYTES or len(blob) > 4_194_304:
        raise RuntimeError(f"Invalid v2 bundle byte count: {len(blob)}")
    return blob


def unpack_v2_bundle(blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verify SHA-256 and unpack a 429,248-byte OEGPRIOR v2 bundle into float32 numpy arrays."""
    raw = bytes(blob)
    if len(raw) != EXPECTED_BUNDLE_BYTES:
        raise ValueError(f"Expected {EXPECTED_BUNDLE_BYTES} B v2 bundle, got {len(raw)} B")
    magic, ver, total, sections, k_arch, n_scales, dim, digest = HEADER_STRUCT.unpack_from(raw, 0)
    if (
        magic != b"OEGPRIOR"
        or ver != VERSION
        or total != EXPECTED_BUNDLE_BYTES
        or sections != NUM_SECTIONS
        or (k_arch, n_scales, dim) != (ARCHETYPES, SCALES, DETAIL_DIM)
    ):
        raise ValueError("Invalid OEGPRIOR v2 header fields")
    payload = raw[HEADER_STRUCT.size :]
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("OEGPRIOR v2 payload SHA-256 mismatch")

    floats = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    off = 0
    pw = floats[off : off + ROUGH_BINS * ARCHETYPES].reshape(ROUGH_BINS, ARCHETYPES)
    off += ROUGH_BINS * ARCHETYPES
    gp = floats[off : off + ARCHETYPES * SCALES * 4].reshape(ARCHETYPES, SCALES, 4)
    off += ARCHETYPES * SCALES * 4
    tril = floats[off : off + ARCHETYPES * SCALES * TRIL_COUNT].reshape(ARCHETYPES, SCALES, TRIL_COUNT)
    off += ARCHETYPES * SCALES * TRIL_COUNT
    cp = floats[off : off + ARCHETYPES * 2 * 3 * MAT_COUNT].reshape(ARCHETYPES, 2, 3, DETAIL_DIM, DETAIL_DIM)

    cf = np.zeros((ARCHETYPES, SCALES, DETAIL_DIM, DETAIL_DIM), dtype=np.float32)
    cf[:, :, TRIL_INDICES[0], TRIL_INDICES[1]] = tril
    return pw, gp, cf, cp


def _score_v1_bundle_on_trees(torch, v1_blob: bytes, u0, u1, u2, rough_bin_tensor) -> float:
    """Evaluate frozen v1 (1,432 B) log-density sum across all 63 7D triples in each 8x8 tree."""
    if len(v1_blob) != 1432:
        raise ValueError("Expected 1,432 B v1 bundle")
    v1_floats = np.frombuffer(v1_blob[64:], dtype="<f4").astype(np.float64, copy=True).reshape(6, 57)
    lower7 = np.tril_indices(CHANNELS)
    factors = torch.zeros((6, 2, CHANNELS, CHANNELS), dtype=torch.float64, device=u0.device)
    weights = torch.as_tensor(v1_floats[:, 0], dtype=torch.float64, device=u0.device)
    factors[:, :, lower7[0], lower7[1]] = torch.as_tensor(
        v1_floats[:, 1:].reshape(6, 2, 28), dtype=torch.float64, device=u0.device
    )

    # Note: v1 level 0=2px (u2), level 1=4px (u1), level 2=8px (u0)
    total_ll = 0.0
    for v1_level, arr, rep in ((2, u0, 1), (1, u1.reshape(-1, DETAIL_DIM), 4), (0, u2.reshape(-1, DETAIL_DIM), 16)):
        rb = rough_bin_tensor.repeat_interleave(rep)
        triples = arr.reshape(-1, ORIENTS, CHANNELS)  # (M, 3, 7)
        for cond in (0, 1):
            mask = rb == cond
            if not bool(mask.any()):
                continue
            pts = triples[mask].reshape(-1, CHANNELS)
            key = 2 * v1_level + cond
            pair = torch.stack((weights[key], 1.0 - weights[key]))
            lp = fit_micro_v1._log_normal(torch, pts, factors[key]) + pair.log()[:, None]
            total_ll += float(torch.logsumexp(lp, dim=0).sum())
    return total_ll


def _score_holdout_v2(
    torch,
    v2_blob: bytes,
    v1_blob: bytes | None,
    single_gauss_chol,
) -> dict:
    """Evaluate frozen float32 v2 bundle on all 89 holdout materials / 445 holdout crops."""
    pw_np, gp_np, cf_np, cp_np = unpack_v2_bundle(v2_blob)
    device = single_gauss_chol[0].device
    eye21 = torch.eye(DETAIL_DIM, dtype=torch.float64, device=device)
    pw = torch.as_tensor(pw_np, dtype=torch.float64, device=device)
    gp = torch.as_tensor(gp_np, dtype=torch.float64, device=device)
    cf = torch.as_tensor(cf_np, dtype=torch.float64, device=device)
    cp = torch.as_tensor(cp_np, dtype=torch.float64, device=device)
    chol_inv = torch.linalg.solve_triangular(cf, eye21.expand_as(cf), upper=False)

    const_21 = DETAIL_DIM * math.log(2.0 * math.pi)
    sg_logdets = [2.0 * torch.diagonal(L).log().sum() for L in single_gauss_chol]
    sg_chol_inv = [torch.linalg.solve_triangular(L, eye21, upper=False) for L in single_gauss_chol]

    # Per-material accumulators: [ll_gauss, ll_v1, ll_v2_z0, ll_v2_z64_net, ll_v2_nocross, num_7d_triples]
    by_material = defaultdict(lambda: np.zeros(6, dtype=np.float64))
    crop_count = 0

    for index, item in enumerate(iter_matsynth_crops("test", verify_hashes=True)):
        crop_count += 1
        u0_np, u1_np, u2_np, rb_np = extract_crop_trees(item, index)
        if u0_np.shape[0] == 0:
            continue
        u0 = torch.as_tensor(u0_np, dtype=torch.float64, device=device)
        u1 = torch.as_tensor(u1_np, dtype=torch.float64, device=device)
        u2 = torch.as_tensor(u2_np, dtype=torch.float64, device=device)
        rb = torch.as_tensor(rb_np, dtype=torch.int64, device=device)
        n_trees = u0.shape[0]

        # Single-Gaussian tree baseline (joint 21-D per scale)
        ll_sg = 0.0
        for s_idx, arr in enumerate((u0, u1.reshape(-1, DETAIL_DIM), u2.reshape(-1, DETAIL_DIM))):
            q_sg = (arr @ sg_chol_inv[s_idx].T).square().sum(dim=1)
            ll_sg += float((-0.5 * (q_sg + sg_logdets[s_idx] + const_21)).sum())

        # Frozen v1 baseline (if present)
        ll_v1 = _score_v1_bundle_on_trees(torch, v1_blob, u0, u1, u2, rb) if v1_blob is not None else ll_sg

        # Frozen v2 (z = 0, zero per-material bits)
        lp_k_z0 = _tree_log_density_per_archetype(torch, u0, u1, u2, cf, gp, cp, chol_inv=chol_inv)
        log_pi_per_tree = torch.log(pw[rb])  # (N, K)
        ll_v2_z0 = float(torch.logsumexp(lp_k_z0 + log_pi_per_tree, dim=1).sum())

        # Ablation: zero cross-scale prediction (cross_pred=None)
        lp_k_nocross = _tree_log_density_per_archetype(torch, u0, u1, u2, cf, gp, None, chol_inv=chol_inv)
        ll_v2_nocross = float(torch.logsumexp(lp_k_nocross + log_pi_per_tree, dim=1).sum())

        # Frozen v2 + inferred 64-byte int8 macroblock latent (charged full 64*8 = 512 raw bits!)
        dominant_rb = int(rb_np.mean() >= 0.5)
        z_i8_np = infer_macroblock_latent_i8(
            torch,
            u0,
            u1,
            u2,
            dominant_rb,
            pw,
            cf,
            gp,
            cp,
            lp_k_precomputed=lp_k_z0,
            chol_inv=chol_inv,
        )
        z_i8 = torch.as_tensor(z_i8_np, dtype=torch.int8, device=device)
        arch_w, diag_g, beta_c, w0_mod = _decode_latent_modulators(torch, z_i8, pw[dominant_rb], gp)
        lp_k_z64 = _tree_log_density_per_archetype(
            torch,
            u0,
            u1,
            u2,
            cf,
            gp,
            cp,
            chol_inv=chol_inv,
            diag_gains=diag_g,
            beta_cross=beta_c,
            w0_override=w0_mod,
        )
        raw_rate_nats = 64.0 * 8.0 * math.log(2.0)  # Exact 512-bit worst-case uncoded latent penalty
        ll_v2_z64_raw = float(torch.logsumexp(lp_k_z64 + torch.log(arch_w)[None, :], dim=1).sum())
        # encoder chooses z_i8 when net MDL improves over z=0, else emits z=0 (1 flag bit in S2 header)
        ll_v2_z64_net = max(ll_v2_z64_raw - raw_rate_nats, ll_v2_z0 - math.log(2.0))

        acc = by_material[item["material_name"]]
        acc[0] += ll_sg
        acc[1] += ll_v1
        acc[2] += ll_v2_z0
        acc[3] += ll_v2_z64_net
        acc[4] += ll_v2_nocross
        acc[5] += float(n_trees * (1 + 4 + 16) * ORIENTS)  # 63 7D detail vectors per 8x8 tree
        if crop_count % 100 == 0:
            print(f"  holdout crops scored: {crop_count}/445", flush=True)

    if len(by_material) != 89 or crop_count != 445:
        raise RuntimeError(f"Unexpected holdout split size: {len(by_material)} materials, {crop_count} crops")

    mat_arr = np.stack(list(by_material.values()))
    denom = mat_arr[:, 5:6]
    norm_scores = mat_arr[:, :5] / denom  # nats per 7D detail vector

    def _paired_report(label: str, diff: np.ndarray) -> dict:
        wins = int(np.count_nonzero(diff > 0))
        losses = int(np.count_nonzero(diff < 0))
        n = wins + losses
        p_val = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2**n) if n > 0 else 1.0
        mean_gain = float(diff.mean())
        median_gain = float(np.median(diff))
        print(
            f"  {label}: wins={wins}/{n}, mean={mean_gain:+.6g} nat/7D, "
            f"median={median_gain:+.6g} nat/7D, p={p_val:.6g}",
            flush=True,
        )
        return {"wins": wins, "total": n, "mean_nat": mean_gain, "median_nat": median_gain, "p_value": p_val}

    print(f"holdout v2 evaluation: {len(by_material)} materials, {crop_count} crops", flush=True)
    rep_vs_sg = _paired_report("v2(z=0) vs single-Gaussian", norm_scores[:, 2] - norm_scores[:, 0])
    rep_vs_v1 = _paired_report("v2(z=0) vs frozen v1 (1,432 B)", norm_scores[:, 2] - norm_scores[:, 1])
    rep_z64_vs_z0 = _paired_report("v2(z64 net -512b) vs v2(z=0)", norm_scores[:, 3] - norm_scores[:, 2])
    rep_cross = _paired_report("v2(cross-scale) vs v2(no-cross)", norm_scores[:, 2] - norm_scores[:, 4])

    passed = (
        rep_vs_sg["p_value"] <= 0.01
        and rep_vs_sg["mean_nat"] > 0.0
        and rep_vs_v1["p_value"] <= 0.01
        and rep_vs_v1["mean_nat"] > 0.0
        and rep_z64_vs_z0["mean_nat"] > 0.0
        and rep_cross["mean_nat"] > 0.0
    )
    return {
        "passed": passed,
        "vs_single_gaussian": rep_vs_sg,
        "vs_v1": rep_vs_v1,
        "z64_net_vs_z0": rep_z64_vs_z0,
        "cross_scale_ablation": rep_cross,
    }


def train_v2(*, holdout: bool, overwrite: bool = False) -> dict:
    import torch

    with gpu_lock(holder="gate1b-shared-micro-prior-v2", timeout_sec=120):
        dest = paths.STATIC_BUNDLES_DIR / BUNDLE_V2_NAME
        if dest.exists() and not overwrite:
            raise FileExistsError(dest)

        u0_list, u1_list, u2_list, rb_list = [], [], [], []
        signatures = []
        materials = []

        for index, item in enumerate(iter_matsynth_crops("train", tags=("global",), verify_hashes=True)):
            materials.append(item["material_name"])
            u0_c, u1_c, u2_c, rb_c = extract_crop_trees(item, index)
            if u0_c.shape[0] != 64:
                raise RuntimeError(f"Expected 64 8x8 trees per 512x512 global crop, got {u0_c.shape[0]}")
            u0_list.append(u0_c)
            u1_list.append(u1_c)
            u2_list.append(u2_c)
            rb_list.append(rb_c)
            signatures.append(_material_signature(u0_c, u1_c, u2_c))
            if (index + 1) % 200 == 0:
                print(f"v2 training crops read: {index + 1}/800", flush=True)

        if len(set(materials)) != 800 or len(u0_list) != 800:
            raise RuntimeError(f"Expected 800 unique training materials, got {len(set(materials))}")

        mat_labels = _balanced_kmeans_init(np.stack(signatures), ARCHETYPES, min_count=8)
        cluster_counts = np.bincount(mat_labels, minlength=ARCHETYPES)
        print(
            f"K-Means++ material init: K={ARCHETYPES}, min={int(cluster_counts.min())} mats, "
            f"max={int(cluster_counts.max())} mats",
            flush=True,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        u0 = torch.as_tensor(np.concatenate(u0_list, axis=0), dtype=torch.float64, device=device)
        u1 = torch.as_tensor(np.concatenate(u1_list, axis=0), dtype=torch.float64, device=device)
        u2 = torch.as_tensor(np.concatenate(u2_list, axis=0), dtype=torch.float64, device=device)
        rb = torch.as_tensor(np.concatenate(rb_list, axis=0), dtype=torch.int64, device=device)
        n_trees = u0.shape[0]

        eye21 = torch.eye(DETAIL_DIM, dtype=torch.float64, device=device)
        global_covs = [
            (u0.T @ u0) / float(n_trees) + QUANT_VARIANCE_FLOOR * eye21,
            (u1.reshape(-1, DETAIL_DIM).T @ u1.reshape(-1, DETAIL_DIM)) / float(n_trees * 4)
            + QUANT_VARIANCE_FLOOR * eye21,
            (u2.reshape(-1, DETAIL_DIM).T @ u2.reshape(-1, DETAIL_DIM)) / float(n_trees * 16)
            + QUANT_VARIANCE_FLOOR * eye21,
        ]
        single_gauss_chol = [torch.linalg.cholesky(c) for c in global_covs]

        # Soft initial tree responsibilities from material cluster labels (0.85 on assigned cluster, 0.15/(K-1) elsewhere)
        tree_labels = torch.as_tensor(np.repeat(mat_labels, 64), dtype=torch.int64, device=device)
        resp = torch.full(
            (n_trees, ARCHETYPES), 0.15 / float(ARCHETYPES - 1), dtype=torch.float64, device=device
        )
        resp[torch.arange(n_trees, device=device), tree_labels] = 0.85

        prior_weights = torch.full((ROUGH_BINS, ARCHETYPES), 1.0 / ARCHETYPES, dtype=torch.float64, device=device)
        prev_tree_ll = -math.inf
        em_converged = False
        gsm_conv = 0
        gsm_max_st = 0

        for em_step in range(1, TREE_EM_STEPS + 1):
            for b_idx in range(ROUGH_BINS):
                mask_b = rb == b_idx
                counts_b = resp[mask_b].sum(dim=0) + 0.5
                prior_weights[b_idx] = counts_b / counts_b.sum()

            cholesky_f, gsm_p, cross_p, gsm_conv, gsm_max_st = _fit_archetype_parameters(
                torch, u0, u1, u2, resp, global_covs
            )
            lp_k = _tree_log_density_per_archetype(torch, u0, u1, u2, cholesky_f, gsm_p, cross_p)
            joint_lp = lp_k + torch.log(prior_weights[rb])
            tree_ll_vec = torch.logsumexp(joint_lp, dim=1)
            mean_ll_7d = float(tree_ll_vec.mean()) / 63.0
            print(
                f"v2 EM step {em_step}/{TREE_EM_STEPS}: train ll={mean_ll_7d:.6f} nat/7D, "
                f"GSM sub-fits converged={gsm_conv}/{ARCHETYPES * SCALES} (max_sub_step={gsm_max_st})",
                flush=True,
            )
            resp = torch.softmax(joint_lp - joint_lp.max(dim=1, keepdim=True).values, dim=1)
            if em_step > 1 and abs(mean_ll_7d - prev_tree_ll) <= TREE_EM_TOL:
                em_converged = True
                break
            prev_tree_ll = mean_ll_7d

        blob = pack_v2_bundle(
            prior_weights.float().cpu().numpy(),
            gsm_p.float().cpu().numpy(),
            cholesky_f.float().cpu().numpy(),
            cross_p.float().cpu().numpy(),
        )
        paths.STATIC_BUNDLES_DIR.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        bundle_sha = hashlib.sha256(blob).hexdigest()
        print(
            f"frozen {dest.name}: {len(blob)} B sha256={bundle_sha} "
            f"(em_converged={em_converged}, gsm_converged={gsm_conv}/{ARCHETYPES * SCALES})",
            flush=True,
        )

        result = {
            "bundle_path": str(dest),
            "bundle_bytes": len(blob),
            "bundle_sha256": bundle_sha,
            "em_converged": em_converged,
            "gsm_converged": gsm_conv,
            "gsm_total": ARCHETYPES * SCALES,
        }
        if holdout:
            v1_path = paths.STATIC_BUNDLES_DIR / fit_micro_v1.BUNDLE_NAME
            v1_blob = v1_path.read_bytes() if v1_path.is_file() else None
            holdout_rep = _score_holdout_v2(torch, blob, v1_blob, single_gauss_chol)
            if not holdout_rep["passed"]:
                raise RuntimeError("Gate 1B holdout evaluation did not satisfy predeclared criteria")
            result["holdout"] = holdout_rep
        return result


def evaluate_frozen_v2() -> dict:
    """Evaluate an already-frozen matsynth_micro_v2.oegprior bundle on all 445 holdout crops."""
    import torch

    with gpu_lock(holder="gate1b-eval-micro-prior-v2", timeout_sec=120):
        dest = paths.STATIC_BUNDLES_DIR / BUNDLE_V2_NAME
        if not dest.is_file():
            raise FileNotFoundError(dest)
        blob = dest.read_bytes()
        unpack_v2_bundle(blob)
        bundle_sha = hashlib.sha256(blob).hexdigest()
        print(f"verified frozen {dest.name}: {len(blob)} B sha256={bundle_sha}", flush=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        eye21 = torch.eye(DETAIL_DIM, dtype=torch.float64, device=device)
        cov_sums = [np.zeros((DETAIL_DIM, DETAIL_DIM), dtype=np.float64) for _ in range(SCALES)]
        n_trees_total = 0
        for index, item in enumerate(iter_matsynth_crops("train", tags=("global",), verify_hashes=True)):
            u0_c, u1_c, u2_c, _ = extract_crop_trees(item, index)
            u0_64 = u0_c.astype(np.float64)
            u1_64 = u1_c.reshape(-1, DETAIL_DIM).astype(np.float64)
            u2_64 = u2_c.reshape(-1, DETAIL_DIM).astype(np.float64)
            cov_sums[0] += u0_64.T @ u0_64
            cov_sums[1] += u1_64.T @ u1_64
            cov_sums[2] += u2_64.T @ u2_64
            n_trees_total += u0_c.shape[0]
            if (index + 1) % 200 == 0:
                print(f"train empirical single-Gaussian baseline accumulated: {index + 1}/800", flush=True)

        global_covs = [
            torch.as_tensor(cov_sums[0] / float(n_trees_total), dtype=torch.float64, device=device)
            + QUANT_VARIANCE_FLOOR * eye21,
            torch.as_tensor(cov_sums[1] / float(n_trees_total * 4), dtype=torch.float64, device=device)
            + QUANT_VARIANCE_FLOOR * eye21,
            torch.as_tensor(cov_sums[2] / float(n_trees_total * 16), dtype=torch.float64, device=device)
            + QUANT_VARIANCE_FLOOR * eye21,
        ]
        single_gauss_chol = [torch.linalg.cholesky(c) for c in global_covs]

        v1_path = paths.STATIC_BUNDLES_DIR / fit_micro_v1.BUNDLE_NAME
        v1_blob = v1_path.read_bytes() if v1_path.is_file() else None
        holdout_rep = _score_holdout_v2(torch, blob, v1_blob, single_gauss_chol)
        if not holdout_rep["passed"]:
            raise RuntimeError("Gate 1B holdout evaluation did not satisfy predeclared criteria")
        return {
            "bundle_path": str(dest),
            "bundle_bytes": len(blob),
            "bundle_sha256": bundle_sha,
            "holdout": holdout_rep,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Evaluate frozen v2 bundle on all 445 holdout crops")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing frozen v2 bundle without retraining")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing v2 bundle")
    args = parser.parse_args()
    if args.eval_only:
        evaluate_frozen_v2()
    else:
        train_v2(holdout=args.holdout, overwrite=args.overwrite)
