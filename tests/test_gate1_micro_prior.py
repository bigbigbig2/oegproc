"""Tests for Gate 1 v1 baseline and Gate 1B v2 directional multi-scale micro-prior (C++20 & WebGPU)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.material import MicroPrior, MicroPriorV2


def test_micro_prior_samples_verified_bundle():
    """Preserve Gate 1 v1 (1,432 B) baseline ABI test untouched."""
    def triangle(scale):
        return [
            scale if row == col else 0.5 if col == 0 else 0.0
            for row in range(7)
            for col in range(row + 1)
        ]

    bins = b"".join(struct.pack("<57f", 0.25, *triangle(i + 1), *triangle(i + 2)) for i in range(6))
    header = struct.pack(
        "<8sIII12x32s",
        b"OEGPRIOR",
        0x00040000,
        64 + len(bins),
        1,
        hashlib.sha256(bins).digest(),
    )
    prior = MicroPrior(header + bins)
    z = (1.0,) * 7
    assert prior.sample(5, 0.0, z) == (6.0, *(6.5,) * 6)
    assert prior.sample(5, 0.25, z) == (7.0, *(7.5,) * 6)
    with pytest.raises(ValueError, match="SHA-256"):
        MicroPrior(header + bins[:-1] + bytes((bins[-1] ^ 1,)))
    with pytest.raises(ValueError, match="status"):
        prior.sample(0, 1.0, z)


FROZEN_V1_SHA256 = "a33d947493ed99405007a7685da2ab6d894c37732b76c52915a6ddd6c4a94f74"
FROZEN_V2_SHA256 = "78940c5f38b083d3dc50c145efb279d0a2b4388e7fb220a88cdf02c5ff652d7a"


def _load_frozen_v2_bundle() -> bytes:
    bundle_path = paths.STATIC_BUNDLES_DIR / "matsynth_micro_v2.oegprior"
    assert bundle_path.is_file(), f"Missing frozen Gate 1B v2 bundle: {bundle_path}"
    blob = bundle_path.read_bytes()
    assert len(blob) == 429248
    assert hashlib.sha256(blob).hexdigest() == FROZEN_V2_SHA256
    return blob


def test_micro_prior_v2_overlap_anisotropy_and_malicious_rejection():
    blob = _load_frozen_v2_bundle()
    # Both v1 and v2 frozen bundles must coexist intact with sealed SHA-256 digests.
    v1_path = paths.STATIC_BUNDLES_DIR / "matsynth_micro_v1.oegprior"
    assert v1_path.is_file() and v1_path.stat().st_size == 1432
    assert hashlib.sha256(v1_path.read_bytes()).hexdigest() == FROZEN_V1_SHA256

    prior = MicroPriorV2(blob)

    # 1. Tampered SHA-256 and non-positive Cholesky diagonal must be rejected.
    with pytest.raises(ValueError, match="SHA-256"):
        MicroPriorV2(blob[:-1] + bytes((blob[-1] ^ 1,)))

    bad_payload = bytearray(blob[64:])
    # Overwrite first Cholesky diagonal entry at float offset 448 with 0.0f and recompute SHA-256.
    struct.pack_into("<f", bad_payload, 448 * 4, 0.0)
    bad_header = struct.pack(
        "<8sIIIIII32s",
        b"OEGPRIOR",
        0x00040000,
        429248,
        2,
        32,
        3,
        21,
        hashlib.sha256(bad_payload).digest(),
    )
    with pytest.raises(ValueError, match="validation failed"):
        MicroPriorV2(bad_header + bytes(bad_payload))

    # 2. Adjacent 288x288 macroblocks (origin (0, 128) vs (256, 128)) share 32x35 = 1,120 overlap texels: exact 0.0 diff!
    latent_dielectric = [0] * 64
    latent_dielectric[0] = 64
    latent_dielectric[32] = 90   # Boost horizontal HL at 8px
    latent_dielectric[35] = 90   # Boost horizontal HL at 4px
    latent_dielectric[38] = 90   # Boost horizontal HL at 2px
    latent_dielectric[61] = 0    # Zero metallic micro-gate -> exact 0.0 on channel 7!
    latent_dielectric[62] = 48   # Non-zero Aux micro-gate

    for ly in range(-16, 19):
        for gx in range(240, 272):
            s_left = prior.eval(latent_dielectric, 0xA53C91E7, 1, (0, 128), (gx, ly))
            s_right = prior.eval(latent_dielectric, 0xA53C91E7, 1, (256, 128), (gx - 256, ly))
            assert s_left == s_right
            assert s_left[7] == 0.0  # Strict dielectric zero-metal-leak invariant

    # Enabling z[61] activates metallic micro-modulation cleanly.
    latent_metal = list(latent_dielectric)
    latent_metal[61] = 110
    metal_vals = [prior.eval(latent_metal, 1337, 0, (0, 0), (x, x))[7] for x in range(16)]
    assert max(abs(v) for v in metal_vals) > 1e-4

    # 3. Directional anisotropy control via 64 B latent (HL-tilted vs LH-tilted on a 48x48 patch).
    lat_hl = [0] * 64
    for s in range(3):
        lat_hl[32 + 3 * s + 0] = 120   # HL high (horizontal derivative -> vertical stripes)
        lat_hl[32 + 3 * s + 1] = -120  # LH low
    lat_lh = [0] * 64
    for s in range(3):
        lat_lh[32 + 3 * s + 0] = -120  # HL low
        lat_lh[32 + 3 * s + 1] = 120   # LH high (vertical derivative -> horizontal stripes)

    grid_hl = np.array(
        [[prior.eval(lat_hl, 2026, 1, (0, 0), (x, y))[0] for x in range(48)] for y in range(48)],
        dtype=np.float32,
    )
    grid_lh = np.array(
        [[prior.eval(lat_lh, 2026, 1, (0, 0), (x, y))[0] for x in range(48)] for y in range(48)],
        dtype=np.float32,
    )
    ratio_hl = float(np.mean(np.diff(grid_hl, axis=1) ** 2) / np.mean(np.diff(grid_hl, axis=0) ** 2))
    ratio_lh = float(np.mean(np.diff(grid_lh, axis=1) ** 2) / np.mean(np.diff(grid_lh, axis=0) ** 2))
    assert ratio_hl / ratio_lh > 4.0, f"Expected >4x directional anisotropy control, got {ratio_hl / ratio_lh:.3f}"


def test_micro_prior_v2_webgpu_hardware_parity():
    blob = _load_frozen_v2_bundle()
    prior = MicroPriorV2(blob)

    latent = [((i * 29 + 17) % 220) - 110 for i in range(64)]
    latent_bytes = struct.pack("<64b", *latent)
    latent_words = list(struct.unpack("<16I", latent_bytes))
    seed = 0x9E3779B9
    rough_bin = 1

    xy = [
        (x, y)
        for y in (-16, -9, -8, -1, 0, 1, 7, 8, 255, 256, 271)
        for x in (-16, -8, -1, 0, 3, 4, 8, 127, 256, 271)
    ]
    xy.append((2**20 + 5, -(2**20) - 3))

    expected = np.array(
        [prior.eval(latent, seed, rough_bin, (x, y), (0, 0)) for x, y in xy],
        dtype=np.float32,
    )

    payload = {
        "shader": (paths.RUNTIME_WGSL_DIR / "material_prior.wgsl").read_text("utf-8"),
        "payload_b64": base64.b64encode(prior.payload_bytes).decode("ascii"),
        "latent_words": latent_words,
        "seed": seed,
        "rough_bin": rough_bin,
        "xy": xy,
    }
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1b-prior-") as job:
        job_dir = Path(job)
        (job_dir / "inputs.json").write_text(json.dumps(payload), encoding="utf-8")
        with gpu_lock(holder="gate1b-material-prior"):
            subprocess.run(
                ["node", str(paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"), job, "--material-prior"],
                cwd=paths.REPO_ROOT,
                timeout=95,
                check=True,
            )
        report = json.loads((job_dir / "output.json").read_text("utf-8"))

    actual = np.array(report["result"], dtype=np.float32).reshape(expected.shape)
    max_err = float(np.max(np.abs(actual - expected)))
    print(f"S2 PriorV2 WebGPU ({report['vendor']} {report['adapter']}): {len(xy)} texels x 9 ch, max error {max_err:.9g}")
    assert max_err <= 5e-6
