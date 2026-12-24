"""Tests for Gate 1C S1 local 16x16 B Gabor/phasor parity and S3 slope-moment & 32 px Halo BC closure."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from oegproc import paths
from oegproc.bc_tail import (
    gpu_lock,
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
)
from oegproc.judge import audit_macro288_halo_consistency
from oegproc.material import (
    eval_canonical_halo_s3,
    eval_phasor16_kernel_grad,
    eval_phasors16,
    eval_slope_moments16,
    eval_upstream_gabor_impulse,
    pack_canonical_corner8,
    pack_canonical_edge32,
    pack_phasor16_record,
    pack_slope_moment16_record,
    validate_canonical_edges_s3,
)


def _glsl_ref_single_impulse(
    a: float,
    filter_sigma: float,
    jacob_col_major: tuple[float, float, float, float] | None,
    base_freq: float,
    mfreq: float,
    theta: float,
    phi_turns: float,
    dx: float,
    dy: float,
) -> float:
    """Direct independent Python transcription of third_party/src/webgl_gabor_noise/gnoise.glsl."""
    ainv = 1.0 / a
    ifreq = base_freq * mfreq
    mu = np.array([ifreq * math.cos(theta), ifreq * math.sin(theta)], dtype=np.float64)
    delta = np.array([dx, dy], dtype=np.float64)

    if not jacob_col_major or filter_sigma == 0.0:
        aps = a * a
        return float((1.0 / mfreq) * math.exp(-math.pi * aps * float(delta @ delta)) * math.cos(2.0 * math.pi * (float(delta @ mu) + phi_turns)))

    # GLSL mat2 is column-major: [[j0, j2], [j1, j3]]
    j0, j1, j2, j3 = jacob_col_major
    j_mat = np.array([[j0, j2], [j1, j3]], dtype=np.float64)
    sigma_f_inv = (4.0 * (math.pi ** 2) * (filter_sigma ** 2)) * (j_mat @ j_mat.T)
    sigma_f = np.linalg.inv(sigma_f_inv)
    sigma_g_inv = (2.0 * math.pi * ainv * ainv) * np.eye(2, dtype=np.float64)
    sigma_g = np.linalg.inv(sigma_g_inv)
    sigma_fg_inv = sigma_f_inv + sigma_g_inv
    sigma_fg = np.linalg.inv(sigma_fg_inv)

    filt_mat = sigma_fg @ sigma_g_inv
    sigma_f_plus_g_inv = np.linalg.inv(sigma_f + sigma_g)
    aps = 2.0 * math.pi * math.sqrt(float(np.linalg.det(sigma_fg)))
    filt_scale = aps * ainv * ainv
    filt_exp = -0.5 * float(mu @ (sigma_f_plus_g_inv @ mu))
    return float(
        (filt_scale / mfreq)
        * math.exp(-math.pi * aps * float(delta @ delta) + filt_exp)
        * math.cos(2.0 * math.pi * (float(delta @ (filt_mat @ mu)) + phi_turns))
    )


def _make_block_s3_edges128(ox: int, oy: int) -> bytes:
    """Construct canonical 4x32 B (West, East, North, South) S3 block from global coordinates only."""
    def corner(cx: int, cy: int) -> bytes:
        tag = ((cx // 256) * 131 + (cy // 256) * 977) & 0xFFFF
        return pack_canonical_corner8(
            cx,
            cy,
            dir_idx=tag & 0xF,
            freq_idx=((tag >> 4) % 6) + 1,
            phase_idx=(tag >> 8) & 0xF,
            warp_idx=((tag >> 12) % 6) + 1,
            luma_i8=40 + (tag % 55),
            pbr_s4=((tag % 11) - 5),
            metal_s4=0,
        )

    def edge(orient: int, ex: int, ey: int) -> bytes:
        tag = (orient * 7919 + (ex // 256) * 313 + (ey // 256) * 617) & 0xFFFF
        c0 = corner(ex, ey)
        c1 = corner(ex, ey + 256) if orient == 0 else corner(ex + 256, ey)
        kx = 1536 + ((tag % 7) - 3) * 512
        ky = -1024 + (((tag >> 3) % 7) - 3) * 512
        return pack_canonical_edge32(
            orient,
            ex,
            ey,
            c0,
            c1,
            kx_i16=kx,
            ky_i16=ky,
            phase_u16=(tag * 257) & 0xFFFF,
            log_cell=4 + (tag % 3),
            warp_u8=24 + (tag % 40),
            luma_i8=48 + (tag % 45),
            normal_i8=-42 + (tag % 85),
            ao_s4=(tag % 9) - 4,
            rough_s4=((tag >> 4) % 9) - 4,
            metal_s4=0,
            aux_s4=((tag >> 8) % 7) - 3,
        )

    return b"".join((
        edge(0, ox, oy),
        edge(0, ox + 256, oy),
        edge(1, ox, oy),
        edge(1, ox, oy + 256),
    ))


def test_s1_phasor16_upstream_glsl_parity_gradient_psd_and_anisotropy():
    # 1. Upstream MIT webgl-gabor-noise single-impulse verification (unfiltered & Jacobian-filtered).
    glsl_src = (paths.REPO_ROOT / "third_party" / "src" / "webgl_gabor_noise" / "gnoise.glsl").read_text("utf-8")
    assert "eval_cell" in glsl_src and "sigma_f_plus_g_inv" in glsl_src

    jacob = (1.15, -0.25, 0.35, 0.92)
    for fsigma, jac in ((0.0, None), (0.18, jacob)):
        for dx in (-5.5, -1.25, 0.0, 2.75, 6.5):
            for dy in (-4.25, 0.0, 3.125):
                cpp_val = eval_upstream_gabor_impulse(0.125, fsigma, jac, 0.25, 1.35, 0.85, 0.31, dx, dy)
                py_ref = _glsl_ref_single_impulse(0.125, fsigma, jac, 0.25, 1.35, 0.85, 0.31, dx, dy)
                assert abs(cpp_val - py_ref) <= 1e-6

    # 2. Local 16 B Gabor record vs upstream unfiltered impulse * Hann window + analytic gradient + C1 boundary.
    rec = pack_phasor16_record(
        128.0, 128.0, 0.62, 0.25, 1.15, 8.0, (127, 80, -40, 50, 0, 30),
        oct_shift=0, aniso_code=0, chroma_code=0, quadrature_normal=True,
    )
    geom = struct.unpack_from("<Q", rec, 0)[0]
    step12 = np.float32(320.0 / 4095.0)
    step10 = np.float32(1.0 / 1023.0)
    cx_pos = np.float32(geom & 0xFFF) * step12
    cy_pos = np.float32((geom >> 12) & 0xFFF) * step12
    theta_q = float((np.float32((geom >> 24) & 0x3FF) * step10) * np.float32(2.0 * math.pi))
    phi_turns_q = float(np.float32((geom >> 44) & 0x3FF) * step10)

    for gy in range(120, 137, 2):
        for gx in range(120, 137, 2):
            val, gx_a, gy_a = eval_phasor16_kernel_grad(rec, (0, 0), (gx, gy))
            dx = float(np.float32(gx + 16) - cx_pos)
            dy = float(np.float32(gy + 16) - cy_pos)
            q = (dx * dx + dy * dy) / 64.0
            up = eval_upstream_gabor_impulse(1.0 / 8.0, 0.0, None, 0.25, 1.0, theta_q, phi_turns_q, dx, dy)
            hann = 0.0 if q >= 1.0 else (0.5 + 0.5 * math.cos(math.pi * q))
            assert abs(val - up * hann) <= 4e-6
            if q >= 1.0:
                assert val == 0.0 and gx_a == 0.0 and gy_a == 0.0
            elif q < 0.90:
                eps = 1e-3
                vp_x = eval_phasor16_kernel_grad(rec, (0, 0), (gx, gy), (eps, 0.0))[0]
                vm_x = eval_phasor16_kernel_grad(rec, (0, 0), (gx, gy), (-eps, 0.0))[0]
                vp_y = eval_phasor16_kernel_grad(rec, (0, 0), (gx, gy), (0.0, eps))[0]
                vm_y = eval_phasor16_kernel_grad(rec, (0, 0), (gx, gy), (0.0, -eps))[0]
                assert abs(gx_a - (vp_x - vm_x) / (2.0 * eps)) <= 3e-4
                assert abs(gy_a - (vp_y - vm_y) / (2.0 * eps)) <= 3e-4

    # 3. 16-record field PSD roll-off, directional spectral anisotropy, seed sensitivity & input guards.
    def build_field_records(seed: int, angle_rad: float) -> bytes:
        rng = np.random.default_rng(seed)
        recs = []
        for idx in range(16):
            cx = 8.0 + (idx % 4) * 14.0 + float(rng.uniform(-2.0, 2.0))
            cy = 8.0 + (idx // 4) * 14.0 + float(rng.uniform(-2.0, 2.0))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            recs.append(
                pack_phasor16_record(
                    cx, cy, angle_rad, 0.50, ph, 8.0, (110, 75, -30, 40, 0, 20),
                    oct_shift=1, aniso_code=3, chroma_code=0, quadrature_normal=True,
                )
            )
        return b"".join(recs)

    recs_0 = build_field_records(20261224, 0.0)       # Horizontal wavevector -> energy concentrated along kx!
    recs_1 = build_field_records(99991234, 0.0)       # Distinct seed
    grid_0 = np.array(
        [[eval_phasors16(recs_0, (0, 0), (0, 0), (x, y))[0] for x in range(64)] for y in range(64)],
        dtype=np.float64,
    )
    grid_1 = np.array(
        [[eval_phasors16(recs_1, (0, 0), (0, 0), (x, y))[0] for x in range(64)] for y in range(64)],
        dtype=np.float64,
    )
    assert float(np.max(np.abs(grid_0 - grid_1))) > 0.15

    psd = np.abs(np.fft.fft2(grid_0)) ** 2
    freqs = np.fft.fftfreq(64)
    fx, fy = np.meshgrid(freqs, freqs)
    fr = np.hypot(fx, fy)
    carrier_energy = float(psd[(fr >= 0.06) & (fr <= 0.22)].mean())
    high_energy = float(psd[fr >= 0.36].mean())
    assert high_energy / carrier_energy < 0.03, f"Expected sharp Gabor PSD radial roll-off, got {high_energy / carrier_energy:.4f}"

    horiz_energy = float(psd[(np.abs(fx) >= 0.08) & (np.abs(fy) <= 0.05)].sum())
    vert_energy = float(psd[(np.abs(fy) >= 0.08) & (np.abs(fx) <= 0.05)].sum())
    assert horiz_energy / max(vert_energy, 1e-12) > 8.0

    # Invalid reserved flag bit must be rejected even outside the impulse support disk!
    bad_rec = bytearray(rec)
    bad_rec[15] = 0x04
    with pytest.raises(ValueError, match="status -2"):
        eval_phasors16(bytes(bad_rec), (0, 0), (0, 0), (0, 0))


def test_s1_phasors16_webgpu_hardware_parity():
    rng = np.random.default_rng(77123)
    recs = []
    for i in range(16):
        recs.append(
            pack_phasor16_record(
                -10.0 + (i % 4) * 85.0 + float(rng.uniform(-3.0, 3.0)),
                -8.0 + (i // 4) * 82.0 + float(rng.uniform(-3.0, 3.0)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(0.35, 3.5)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(3.5, 8.0)),
                (
                    int(rng.integers(-120, 121)),
                    int(rng.integers(-120, 121)),
                    int(rng.integers(-100, 101)),
                    int(rng.integers(-100, 101)),
                    0 if i % 2 == 0 else int(rng.integers(-90, 91)),
                    int(rng.integers(-80, 81)),
                ),
                oct_shift=i & 3,
                aniso_code=i & 7,
                chroma_code=(i * 3) & 7,
                quadrature_normal=bool(i & 1),
            )
        )
    stream = b"".join(recs)
    words = list(struct.unpack(f"<{len(stream) // 4}I", stream))
    anchor = (1 << 20, -(1 << 19))

    local_coords = [
        (lx, ly)
        for ly in (-16, -9, -1, 0, 75, 156, 240, 271)
        for lx in (-16, -10, 0, 74, 160, 245, 271)
    ]
    global_points = [[anchor[0] + lx, anchor[1] + ly] for lx, ly in local_coords]
    expected_ch = np.array(
        [eval_phasors16(stream, anchor, anchor, (lx, ly)) for lx, ly in local_coords],
        dtype=np.float32,
    )

    # Subpixel gradient probes around record 0's center.
    g0 = struct.unpack_from("<Q", recs[0], 0)[0]
    cx0 = int(round(-16.0 + ((g0 & 0xFFF) / 4095.0) * 320.0))
    cy0 = int(round(-16.0 + (((g0 >> 12) & 0xFFF) / 4095.0) * 320.0))
    grad_probes = [
        [anchor[0] + cx0 + dx, anchor[1] + cy0 + dy, 0.25 * dx, -0.125 * dy]
        for dy in (-4, -1, 0, 2, 5, 9)
        for dx in (-4, -1, 0, 3, 9)
    ]
    expected_gr = np.array(
        [eval_phasor16_kernel_grad(recs[0], anchor, (p[0], p[1]), (p[2], p[3])) for p in grad_probes],
        dtype=np.float32,
    )

    payload = {
        "shader": (paths.RUNTIME_WGSL_DIR / "material_phasor.wgsl").read_text("utf-8"),
        "records_words": words,
        "anchor": list(anchor),
        "points": global_points,
        "grad_probes": grad_probes,
    }
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1c-phasor-") as job:
        job_dir = Path(job)
        (job_dir / "inputs.json").write_text(json.dumps(payload), encoding="utf-8")
        with gpu_lock(holder="gate1c-material-phasor"):
            subprocess.run(
                ["node", str(paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"), job, "--material-phasor"],
                cwd=paths.REPO_ROOT,
                timeout=90,
                check=True,
            )
        rep = json.loads((job_dir / "output.json").read_text("utf-8"))

    actual_ch = np.array(rep["channels"], dtype=np.float32).reshape(expected_ch.shape)
    actual_gr = np.array(rep["grads"], dtype=np.float32).reshape(expected_gr.shape)
    max_ch_err = float(np.max(np.abs(actual_ch - expected_ch)))
    max_gr_err = float(np.max(np.abs(actual_gr - expected_gr)))
    print(
        f"S1 Phasor16 WebGPU ({rep['vendor']} {rep['adapter']}): "
        f"{len(local_coords)}x9 max_ch_err={max_ch_err:.9g}, {len(grad_probes)}x3 max_grad_err={max_gr_err:.9g}"
    )
    assert max_ch_err <= 4e-6
    assert max_gr_err <= 4e-6


def test_s3_slope_moments_o2_equivariance_bevel_variance_and_webgpu_parity():
    # Two opposing bevel slope records (+0.45, 0.15) and (-0.45, 0.15) blended equally must generate
    # positive macro-variance M - mu*mu^T = 0.45^2 = 0.2025 on cov_xx, and transform equivariantly under O(2)!
    r_pos = pack_slope_moment16_record(0.5, 0.125, 0.29, 0.0625, 0.045, region_spec=0, rough_coupling_q8=204, weight_q8=255)
    r_neg = pack_slope_moment16_record(-0.5, 0.125, 0.29, -0.0625, 0.045, region_spec=0, rough_coupling_q8=204, weight_q8=255)
    r_sdf = pack_slope_moment16_record(0.25, -0.25, 0.12, -0.04, 0.14, region_spec=1 | (16 << 2) | 0x80, rough_coupling_q8=128, weight_q8=180)
    r_int = pack_slope_moment16_record(0.0, 0.0, 0.03, 0.0, 0.03, region_spec=2 | (8 << 2), rough_coupling_q8=255, weight_q8=140)
    r_rad = pack_slope_moment16_record(0.125, 0.25, 0.06, 0.02, 0.11, cx_q8=140, cy_q8=120, region_spec=3 | (20 << 2), rough_coupling_q8=180, weight_q8=200)
    moments_stream = b"".join((r_pos, r_neg, r_sdf, r_int, r_rad))

    # Pure opposing-bevel variance test
    bevel_pair = r_pos + r_neg
    m_id = eval_slope_moments16(bevel_pair, (64.0, 64.0), 0.0, 0.0, (1.0, 0.0, 0.0, 1.0))
    assert abs(m_id[0]) <= 1e-6 and m_id[2] >= 0.285  # retains macro bevel variance 0.25 + micro 0.04!

    # Mirror O(2) reflection frame (det = -1)
    ang = 0.73
    ca, sa = math.cos(ang), math.sin(ang)
    q_mirror = (ca, sa, sa, -ca)
    m_o2 = eval_slope_moments16(moments_stream, (128.0, 110.0), 0.25, 0.45, q_mirror)
    m_base = eval_slope_moments16(moments_stream, (128.0, 110.0), 0.25, 0.45, (1.0, 0.0, 0.0, 1.0))
    q_mat = np.array([[ca, sa], [sa, -ca]], dtype=np.float64)
    cov_base = np.array([[m_base[2], m_base[3]], [m_base[3], m_base[4]]], dtype=np.float64)
    cov_rot = q_mat @ cov_base @ q_mat.T
    assert np.max(np.abs(np.array([[m_o2[2], m_o2[3]], [m_o2[3], m_o2[4]]]) - cov_rot)) <= 2e-6

    # Unphysical raw second moment (E[sx^2] = 0 while E[sx] = 0.5) must be rejected.
    bad_mom = pack_slope_moment16_record(0.5, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="status -2"):
        eval_slope_moments16(bad_mom, (0.0, 0.0), 0.0, 0.2)

    # WebGPU hardware parity for BOTH S3 slope moments and S3 canonical Halo!
    origin = (512, -256)
    edges128 = _make_block_s3_edges128(*origin)
    validate_canonical_edges_s3(edges128, origin)

    moment_probes = [
        [lx, ly, sdf, rough, q[0], q[1], q[2], q[3]]
        for (lx, ly, sdf, rough) in (
            (-12.0, -8.0, -6.0, 0.15),
            (0.0, 0.0, -0.25, 0.35),
            (128.0, 112.0, 0.1, 0.55),
            (245.0, 260.0, 3.5, 0.85),
        )
        for q in ((1.0, 0.0, 0.0, 1.0), (0.6, -0.8, 0.8, 0.6), (ca, sa, sa, -ca))
    ]
    exp_mom = np.array(
        [eval_slope_moments16(moments_stream, (p[0], p[1]), p[2], p[3], tuple(p[4:8])) for p in moment_probes],
        dtype=np.float32,
    )

    halo_coords = [
        (lx, ly)
        for ly in (-16, -1, 0, 15, 22, 128, 231, 240, 271)
        for lx in (-16, 0, 15, 24, 128, 229, 240, 271)
    ]
    halo_probes = [
        {
            "lx": lx,
            "ly": ly,
            "interior": [0.1 * ((c + lx + ly) % 7) for c in range(7)] + [0.0, 0.25],
        }
        for lx, ly in halo_coords
    ]
    exp_halo = np.array(
        [eval_canonical_halo_s3(edges128, origin, (hp["lx"], hp["ly"]), hp["interior"]) for hp in halo_probes],
        dtype=np.float32,
    )

    payload = {
        "shader": (paths.RUNTIME_WGSL_DIR / "material_halo_s3.wgsl").read_text("utf-8"),
        "moment_words": list(struct.unpack(f"<{len(moments_stream) // 4}I", moments_stream)),
        "moment_probes": moment_probes,
        "edges_words": list(struct.unpack("<32I", edges128)),
        "origin": list(origin),
        "halo_probes": halo_probes,
    }
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1c-s3-") as job:
        job_dir = Path(job)
        (job_dir / "inputs.json").write_text(json.dumps(payload), encoding="utf-8")
        with gpu_lock(holder="gate1c-material-s3"):
            subprocess.run(
                ["node", str(paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"), job, "--material-s3"],
                cwd=paths.REPO_ROOT,
                timeout=90,
                check=True,
            )
        rep = json.loads((job_dir / "output.json").read_text("utf-8"))

    act_mom = np.array(rep["moments_out"], dtype=np.float32).reshape(exp_mom.shape)
    act_halo = np.array(rep["halo_out"], dtype=np.float32).reshape(exp_halo.shape)
    max_mom_err = float(np.max(np.abs(act_mom - exp_mom)))
    max_halo_err = float(np.max(np.abs(act_halo - exp_halo)))
    print(
        f"S3 WebGPU ({rep['vendor']} {rep['adapter']}): "
        f"moments max_err={max_mom_err:.9g}, halo {len(halo_probes)}x9 max_err={max_halo_err:.9g}"
    )
    assert max_mom_err <= 2e-6
    assert max_halo_err <= 2e-6


def _separable_r8_filter_288(sheet_288: np.ndarray) -> np.ndarray:
    """Apply exact radius-8 (17-tap Hann) spatial filter to a (288, 288, 9) pre-filter sheet."""
    taps = np.array([0.5 + 0.5 * math.cos(math.pi * k / 9.0) for k in range(-8, 9)], dtype=np.float32)
    taps /= taps.sum()
    pad_x = np.pad(sheet_288, ((0, 0), (8, 8), (0, 0)), mode="edge")
    horiz = sum(taps[i] * pad_x[:, i : i + 288, :] for i in range(17))
    pad_y = np.pad(horiz, ((8, 8), (0, 0), (0, 0)), mode="edge")
    out = sum(taps[i] * pad_y[i : i + 288, :, :] for i in range(17))
    # Keep dielectric metallic channel 7 strictly zero when input channel 7 is zero.
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def test_s3_canonical_halo_4way_macro288_and_sealed_bc7_bc5_zero_byte_seam():
    """Verify 4 adjacent 288x288 macroblocks achieve 0.0 float Halo overlap AND 0-byte BC7/BC5 hardware seam!"""
    origins = [(0, 0), (256, 0), (0, 256), (256, 256)]
    base_bias = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.5, 0.0, 0.45], dtype=np.float32)

    pre_filter_sheets = []
    for blk_idx, (ox, oy) in enumerate(origins):
        edges128 = _make_block_s3_edges128(ox, oy)
        sheet = np.empty((288, 288, 9), dtype=np.float32)
        # Deliberately distinct interior textures per macroblock to prove S3 completely shields the 32 px Halo!
        ly_grid, lx_grid = np.indices((288, 288), dtype=np.float32)
        lx_grid -= 16.0
        ly_grid -= 16.0
        interior = np.zeros((288, 288, 9), dtype=np.float32)
        interior[..., 0] = 0.20 * np.sin(0.07 * lx_grid + blk_idx * 1.7)
        interior[..., 1] = 0.20 * np.cos(0.09 * ly_grid - blk_idx * 1.3)
        interior[..., 2] = 0.18 * np.sin(0.05 * (lx_grid + ly_grid) + blk_idx)
        interior[..., 3] = 0.15 * np.cos(0.08 * lx_grid + blk_idx * 0.9)
        interior[..., 4] = 0.15 * np.sin(0.08 * ly_grid + blk_idx * 1.1)
        interior[..., 5] = 0.10 * np.cos(0.06 * lx_grid)
        interior[..., 6] = -0.10 * np.sin(0.06 * ly_grid)
        interior[..., 7] = 0.0  # Strict dielectric zero metal
        interior[..., 8] = 0.15 * ((blk_idx - 1.5) / 1.5)

        # Evaluate boundary & collar rows/cols via native C++20 S3 evaluator (interior core [32, 224)^2 uses w=0).
        sheet[:] = base_bias + interior
        boundary_mask = (lx_grid < 32) | (lx_grid >= 224) | (ly_grid < 32) | (ly_grid >= 224)
        ys, xs = np.nonzero(boundary_mask)
        for iy, ix in zip(ys.tolist(), xs.tolist()):
            lx = ix - 16
            ly = iy - 16
            mod = eval_canonical_halo_s3(edges128, (ox, oy), (lx, ly), interior[iy, ix].tolist())
            sheet[iy, ix] = np.clip(base_bias + (0.35 * np.array(mod, dtype=np.float32)), 0.0, 1.0)
            sheet[iy, ix, 7] = 0.0
        pre_filter_sheets.append(sheet)

    b00, b10, b01, b11 = pre_filter_sheets
    # 1. Exact 0.0 float32 pre-filter overlap on all 32 px [-16, +16) shared input strips & 32x32 4-way corner!
    assert np.array_equal(b00[:, 256:288, :], b10[:, 0:32, :])
    assert np.array_equal(b01[:, 256:288, :], b11[:, 0:32, :])
    assert np.array_equal(b00[256:288, :, :], b01[0:32, :, :])
    assert np.array_equal(b10[256:288, :, :], b11[0:32, :, :])
    assert np.array_equal(b00[256:288, 256:288, :], b11[0:32, 0:32, :])

    # 2. Verify Judge's 32 px raw + WebGPU BC7/BC5 Halo consistency auditor across all 4 adjacent pairs & 4-way corner!
    raw_cases = [
        {"name": f"raw_{idx}", "pages_f32": slice_macro288_to_quadrant_pages(sheet)}
        for idx, sheet in enumerate(pre_filter_sheets)
    ]
    raw_bc_rep = run_webgpu_bc_tail_batch(raw_cases, measure_timing=False)
    rbc00, rbc10, rbc01, rbc11 = [item["blocks"] for item in raw_bc_rep["items"]]
    for pa, pb, ma, mb, step in (
        (rbc00, rbc10, b00, b10, (0, 256)),
        (rbc01, rbc11, b01, b11, (0, 256)),
        (rbc00, rbc01, b00, b01, (256, 0)),
        (rbc10, rbc11, b10, b11, (256, 0)),
        (rbc00, rbc11, b00, b11, (256, 256)),
    ):
        halo_audit = audit_macro288_halo_consistency(
            pages_a=pa.tobytes(), pages_b=pb.tobytes(), step_yx=step, macro_a_288=ma, macro_b_288=mb
        )
        assert halo_audit["passed"] and halo_audit["exact_zero_diff"], f"Halo audit failed for step={step}: {halo_audit}"

    # 3. Apply r = 8 px spatial filter independently to each 288x288 macroblock -> exact 0.0 on 16 px [-8, +8) output
    #    AND 0-byte difference on all overlapping [-8, +8) WebGPU BC7/BC5 hardware blocks!
    f_sheets = [_separable_r8_filter_288(s) for s in pre_filter_sheets]
    f00, f10, f01, f11 = f_sheets
    assert np.array_equal(f00[8:280, 264:280, :], f10[8:280, 8:24, :])
    assert np.array_equal(f01[8:280, 264:280, :], f11[8:280, 8:24, :])
    assert np.array_equal(f00[264:280, 8:280, :], f01[8:24, 8:280, :])
    assert np.array_equal(f10[264:280, 8:280, :], f11[8:24, 8:280, :])

    cases = [
        {"name": f"m_{idx}", "pages_f32": slice_macro288_to_quadrant_pages(sheet)}
        for idx, sheet in enumerate(f_sheets)
    ]
    bc_rep = run_webgpu_bc_tail_batch(cases, measure_timing=False)
    bc00, bc10, bc01, bc11 = [item["blocks"] for item in bc_rep["items"]]  # each (4, 3, 36, 36, 16) uint8

    # Verify Judge's BC-page Halo auditor on the post-r=8-filter WebGPU BC7/BC5 outputs across all 5 neighbor pairs!
    for pa, pb, step in (
        (bc00, bc10, (0, 256)),
        (bc01, bc11, (0, 256)),
        (bc00, bc01, (256, 0)),
        (bc10, bc11, (256, 0)),
        (bc00, bc11, (256, 256)),
    ):
        post_audit = audit_macro288_halo_consistency(pages_a=pa.tobytes(), pages_b=pb.tobytes(), step_yx=step)
        assert post_audit["passed"] and post_audit["exact_zero_diff"], f"Post-filter BC Halo failed: {post_audit}"

    # Note: slice_macro288_to_quadrant_pages slices [8:152] and [136:280], so [-8, +8) (indices 264..280 vs 8..24)
    # maps to BC block columns/rows 32..36 of East/South pages vs 0..4 of West/North pages across ALL 36 blocks!
    assert np.array_equal(bc00[1, :, :, 32:36, :], bc10[0, :, :, 0:4, :])
    assert np.array_equal(bc00[3, :, :, 32:36, :], bc10[2, :, :, 0:4, :])
    assert np.array_equal(bc01[1, :, :, 32:36, :], bc11[0, :, :, 0:4, :])
    assert np.array_equal(bc01[3, :, :, 32:36, :], bc11[2, :, :, 0:4, :])

    assert np.array_equal(bc00[2, :, 32:36, :, :], bc01[0, :, 0:4, :, :])
    assert np.array_equal(bc00[3, :, 32:36, :, :], bc01[1, :, 0:4, :, :])
    assert np.array_equal(bc10[2, :, 32:36, :, :], bc11[0, :, 0:4, :, :])
    assert np.array_equal(bc10[3, :, 32:36, :, :], bc11[1, :, 0:4, :, :])

    # 4-way shared 16x16 corner intersection = 4x4 BC blocks x 3 planes x 16 B = 768 B exact 0-byte diff across all 4!
    c_00 = bc00[3, :, 32:36, 32:36, :]
    assert np.array_equal(c_00, bc10[2, :, 32:36, 0:4, :])
    assert np.array_equal(c_00, bc01[1, :, 0:4, 32:36, :])
    assert np.array_equal(c_00, bc11[0, :, 0:4, 0:4, :])
    print(f"S3 4-macroblock Halo -> sealed WebGPU BC7/BC5 ({bc_rep['adapter']}): 0 mismatched BC bytes across all edges & 4-way corner!")
