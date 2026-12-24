"""Fit and score a shared conditional distribution of MatSynth microstructure."""

from __future__ import annotations

import argparse
import hashlib
import math
import struct
from collections import defaultdict

import numpy as np

from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.data.matsynth_loader import iter_matsynth_crops


# 2, 4 and 8 px Haar supports. Each uses two roughness conditions.
LEVELS = (1, 2, 4)
CHANNELS = 7
BINS = 2 * len(LEVELS)
LOWER = np.tril_indices(CHANNELS)
HEADER = struct.Struct("<8sIII12x32s")
FLOATS_PER_BIN = 1 + 2 * len(LOWER[0])
VERSION = 0x00040000
BUNDLE_NAME = "matsynth_micro_v1.oegprior"
MAX_STEPS = 32
INITIAL_SCALE = (0.5, 1.5)  # Equal weights preserve the initial second moment.
# Per-coefficient improvement below one f32 unit roundoff for each feature.
STOP_GAIN = CHANNELS * np.finfo(np.float32).eps


def _fields(item, y, x):
    raw = item["raw_u8"][y, x].astype(np.float32) / 255.0
    rgb = raw[..., :3]
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xy = 2 * raw[..., 3:5] - 1
    # At the encoded normal horizon, use one normal code step as the minimum z.
    z = np.sqrt(np.maximum(1 - np.sum(xy * xy, axis=-1, keepdims=True), (2 / 255) ** 2))
    return np.concatenate((rgb, xy / z, raw[..., 5:7]), axis=-1)


def coefficient_batches(item, ordinal):
    """Equal-weight Haar detail triples on a phase-rotated 8x8 sampling lattice."""
    height, width = item["raw_u8"].shape[:2]
    for level, half in enumerate(LEVELS):
        span = 2 * half
        by, bx = height // span, width // span
        gy, gx = min(8, by), min(8, bx)
        if not gy or not gx:
            continue
        sy, sx = by // gy, bx // gx
        y = (np.arange(gy) * sy + (ordinal // sx) % sy) * span
        x = (np.arange(gx) * sx + ordinal % sx) * span
        offsets = np.arange(span)
        fields = _fields(item, y[:, None, None, None] + offsets[None, None, :, None],
                         x[None, :, None, None] + offsets[None, None, None, :])
        blocks = fields.reshape(gy, gx, 2, half, 2, half, CHANNELS).mean(axis=(3, 5))
        a, b, c, d = (blocks[:, :, j, i] for j, i in ((0, 0), (0, 1), (1, 0), (1, 1)))
        details = np.stack(((a - b + c - d), (a + b - c - d), (a - b - c + d)), axis=2) * .5
        rough = (a[..., -1] + b[..., -1] + c[..., -1] + d[..., -1]) * .25
        for condition in range(2):
            mask = (rough >= .5) == bool(condition)
            yield 2 * level + condition, details[mask].reshape(-1, CHANNELS)


def _regularize(torch, covariance):
    # Use the noise floor of a uniform one-code quantization error on [0,1].
    # This also defines the density for constant roughness or AO channels.
    floor = 1 / (12 * 255**2)
    return covariance + floor * torch.eye(CHANNELS, dtype=covariance.dtype, device=covariance.device)


def _log_normal(torch, x, factors):
    whitened = torch.linalg.solve_triangular(factors, x.T.unsqueeze(0), upper=False)
    logdet = 2 * factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return -.5 * (whitened.square().sum(dim=1) + logdet[:, None] + CHANNELS * math.log(2 * math.pi))


def _fit_bin(torch, data):
    covariance = _regularize(torch, data.T @ data / data.shape[0])
    weights = torch.full((2,), .5, dtype=data.dtype, device=data.device)
    scales = data.new_tensor(INITIAL_SCALE).reshape(2, 1, 1)
    factors = torch.linalg.cholesky(scales * covariance)
    previous = -math.inf
    for step in range(1, MAX_STEPS + 1):
        logp = _log_normal(torch, data, factors) + weights.log()[:, None]
        log_total = torch.logsumexp(logp, dim=0)
        score = float(log_total.mean())
        if abs(score - previous) <= STOP_GAIN:
            return weights, factors, covariance, step, True
        responsibilities = (logp - log_total).exp()
        mass = responsibilities.sum(dim=1)
        # Keep a vanishing component numerically defined without changing
        # any component that carries even one effective training sample.
        mass = mass.clamp_min(torch.finfo(data.dtype).eps)
        weighted = data.unsqueeze(0) * responsibilities.sqrt()[..., None]
        cov = weighted.transpose(1, 2) @ weighted / mass[:, None, None]
        weights = mass / mass.sum()
        factors = torch.linalg.cholesky(_regularize(torch, cov))
        previous = score
    return weights, factors, covariance, MAX_STEPS, False


def _save_bundle(bins):
    static = paths.STATIC_BUNDLES_DIR
    static.mkdir(parents=True, exist_ok=True)
    payload = np.stack(bins).astype("<f4").tobytes()
    digest = hashlib.sha256(payload).digest()
    blob = HEADER.pack(b"OEGPRIOR", VERSION, HEADER.size + len(payload), 1, digest) + payload
    if len(blob) != HEADER.size + BINS * FLOATS_PER_BIN * 4 or len(blob) > 4_194_304:
        raise RuntimeError("Invalid shared prior byte count")
    destination = static / BUNDLE_NAME
    with destination.open("xb") as output:
        output.write(blob)
    return destination, hashlib.sha256(blob).hexdigest(), len(blob)


def _score_holdout(torch, mixtures, equal_cov, refit_cov):
    # Decode the exported factors on device. The validation caller uses this
    # only after the training bundle has been written and its hash printed.
    factors = torch.zeros((BINS, 2, CHANNELS, CHANNELS), dtype=torch.float64, device="cuda")
    weights = torch.as_tensor(mixtures[:, 0], dtype=torch.float64, device="cuda")
    factors[:, :, LOWER[0], LOWER[1]] = torch.as_tensor(
        mixtures[:, 1:].reshape(BINS, 2, -1), dtype=torch.float64, device="cuda"
    )
    equal_cov = torch.linalg.cholesky(equal_cov).unsqueeze(1)
    refit_cov = torch.linalg.cholesky(refit_cov).unsqueeze(1)
    by_material = defaultdict(lambda: np.zeros(3))
    crop_count = 0
    for index, item in enumerate(iter_matsynth_crops("test", verify_hashes=True)):
        scores = by_material[item["material_name"]]
        crop_count += 1
        for key, chunk in coefficient_batches(item, index):
            if not chunk.size:
                continue
            data = torch.as_tensor(chunk, dtype=torch.float64, device="cuda")
            pair = torch.stack((weights[key], 1 - weights[key]))
            joint = torch.logsumexp(_log_normal(torch, data, factors[key]) + pair.log()[:, None], dim=0)
            joint_sum = joint.sum()
            scores[:2] += torch.stack((joint_sum - _log_normal(torch, data, equal_cov[key]).sum(),
                                       joint_sum - _log_normal(torch, data, refit_cov[key]).sum())).cpu().numpy()
            scores[2] += len(chunk)
    if len(by_material) != 89 or crop_count != 445:
        raise RuntimeError(f"Unexpected holdout size: {len(by_material)} materials, {crop_count} crops")
    per_material = np.stack(list(by_material.values()))
    gains = per_material[:, :2] / per_material[:, 2:3]
    print(f"holdout: {len(by_material)} materials, {crop_count} crops", flush=True)
    passed = True
    for i, label in enumerate(("matched covariance", "refitted Gaussian")):
        wins = int(np.count_nonzero(gains[:, i] > 0))
        losses = int(np.count_nonzero(gains[:, i] < 0))
        n = wins + losses
        p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
        print(f"{label}: wins={wins}/{n}, mean gain={gains[:, i].mean():.6g} nat, p={p:.6g}", flush=True)
        passed &= p <= .025 and gains[:, i].mean() > 0
    return passed


def train(*, holdout: bool):
    import torch

    with gpu_lock(holder="gate1-shared-micro-prior", timeout_sec=60):
        if (paths.STATIC_BUNDLES_DIR / BUNDLE_NAME).exists():
            raise FileExistsError(paths.STATIC_BUNDLES_DIR / BUNDLE_NAME)
        all_batches = [[] for _ in range(BINS)]
        materials = set()
        for index, item in enumerate(iter_matsynth_crops("train", tags=("global",), verify_hashes=True)):
            materials.add(item["material_name"])
            for key, coefficients in coefficient_batches(item, index):
                all_batches[key].append(coefficients)
            if (index + 1) % 100 == 0:
                print(f"training crops read: {index + 1}", flush=True)
        if len(materials) != 800 or len(all_batches[0]) != 800:
            raise RuntimeError("Expected one authenticated global crop for each of 800 training materials")
        records = []
        equal_cov, refit_cov = [], []
        for key, batches in enumerate(all_batches):
            data = torch.as_tensor(np.concatenate(batches), dtype=torch.float64, device="cuda")
            if data.size(0) < CHANNELS + 1:
                raise RuntimeError(f"Insufficient support for bin {key}")
            weight, factor, refit, steps, converged = _fit_bin(torch, data)
            print(f"bin {key}: n={len(data)}, steps={steps}, converged={converged}", flush=True)
            record = torch.cat((weight[:1], factor[:, LOWER[0], LOWER[1]].flatten())).float().cpu().numpy()
            records.append(record)
            deployed = torch.as_tensor(record[1:].reshape(2, -1), dtype=torch.float64, device="cuda")
            lower = factor.new_zeros((2, CHANNELS, CHANNELS))
            lower[:, LOWER[0], LOWER[1]] = deployed
            deployed_cov = lower @ lower.transpose(-1, -2)
            equal_cov.append(float(record[0]) * deployed_cov[0] + (1 - float(record[0])) * deployed_cov[1])
            refit_cov.append(refit)
        output, digest, size = _save_bundle(records)
        print(f"frozen {output.name}: {size} B sha256={digest}", flush=True)
        if holdout and not _score_holdout(torch, np.stack(records), torch.stack(equal_cov), torch.stack(refit_cov)):
            raise RuntimeError("Paired microstructure holdout did not meet the predeclared criterion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Score the frozen fit on all 445 holdout crops")
    train(holdout=parser.parse_args().holdout)
