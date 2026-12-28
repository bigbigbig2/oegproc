"""Comprehensive unit, Mapsynth parity, GEOM554/glTF UV mask, 0.0-Halo, and tamper tests for Stage-2A codec_s2a."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import pytest

PROBE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROBE_DIR.parents[2]
STEP1_PROBE_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
for _p in (REPO_ROOT / "src", STEP1_PROBE_DIR, PROBE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oegproc.asset import CLAMP, MIRROR, REPEAT  # noqa: E402
from oegproc.geometry.decoder import decode_geometry_pak  # noqa: E402
import codec_s2a as s2a  # noqa: E402


def test_codec_s2a_static_judge_and_asset_name_isolation() -> None:
    src_text = (PROBE_DIR / "codec_s2a.py").read_text("utf-8").lower()
    banned = (
        "judge_v3",
        "evaluate_svbrdf_judge_v3",
        "extract_phase_lock_mask",
        "flip_evaluator",
        "tiles089",
        "greyplaster",
        "fabrics0039",
        "metalplates011",
        "plastic015a",
        "buxus",
        "brick_large",
        "mainbalcony",
        "cobblestone",
        "objects/props",
        "objects/structures",
    )
    for tok in banned:
        assert tok not in src_text, f"Forbidden evaluation/asset token {tok!r} found in codec_s2a.py"


def test_upstream_mapsynth_rugged_trace_mips_and_variance_conserving_cov2x2_parity() -> None:
    rng = np.random.default_rng(20261227)
    # 1. Exact literal transcription of upstream `Mapsynth/src/shaders/trace_mips.wgsl:7-24` (f214b8b, MPL-2.0)
    H, W = 128, 128
    nxy_raw = rng.uniform(-0.68, 0.68, size=(H, W, 2)).astype(np.float32)
    n01 = (nxy_raw * 0.5 + 0.5).astype(np.float32)
    r01 = rng.uniform(0.08, 0.85, size=(H, W)).astype(np.float32)

    # Literal reference loop matching WGSL `for (var k = 0; k < 4; k++)`
    ref_n = np.zeros((H // 2, W // 2, 2), dtype=np.float32)
    ref_r = np.zeros((H // 2, W // 2), dtype=np.float32)
    for y in range(H // 2):
        for x in range(W // 2):
            sx_acc, sy_acc, al_acc = 0.0, 0.0, 0.0
            for k in range(4):
                qx, qy = 2 * x + (k & 1), 2 * y + (k >> 1)
                nx = float(n01[qy, qx, 0]) * 2.0 - 1.0
                ny = float(n01[qy, qx, 1]) * 2.0 - 1.0
                nz = max(1.0 - (nx * nx + ny * ny), 0.02) ** 0.5
                sx, sy = -nx / nz, -ny / nz
                sx_acc += sx * 0.25
                sy_acc += sy * 0.25
                a = float(r01[qy, qx]) ** 2
                al_acc += (a * a + sx * sx + sy * sy) * 0.25
            al_acc -= sx_acc * sx_acc + sy_acc * sy_acc
            inv_l = 1.0 / ((1.0 + sx_acc * sx_acc + sy_acc * sy_acc) ** 0.5)
            ref_n[y, x, 0] = -sx_acc * inv_l * 0.5 + 0.5
            ref_n[y, x, 1] = -sy_acc * inv_l * 0.5 + 0.5
            ref_r[y, x] = min(max(al_acc, 0.0001), 1.0) ** 0.25

    got_n, got_r = s2a.halve_maps_trace_mips_wgsl(n01, r01)
    assert float(np.max(np.abs(got_n - ref_n))) < 1e-6
    assert float(np.max(np.abs(got_r - ref_r))) < 1e-6

    # 2. Law-of-Total-Variance Mip 1..3 identity when folding exact 2x2 sub-texel `tr(DeltaSigma) == Scan::rugged`
    n_m1_gt, r_m1_gt = s2a.halve_maps_trace_mips_wgsl(n01, r01)
    n_m2_gt, r_m2_gt = s2a.halve_maps_trace_mips_wgsl(n_m1_gt, r_m1_gt)

    # Compute exact `2x2` mean slope + `2x2` `DeltaSigma` (`tr(DeltaSigma) == rugged`)
    n_s = n01 * 2.0 - 1.0
    s_full = -n_s / np.sqrt(np.maximum(1.0 - np.sum(n_s * n_s, axis=-1, keepdims=True), 0.02))
    s_b = s_full.reshape(H // 2, 2, W // 2, 2, 2)
    s_mean = s_b.mean(axis=(1, 3))
    ds = s_b - s_mean[:, None, :, None, :]
    cov_xx = (ds[..., 0] ** 2).mean(axis=(1, 3))
    cov_yy = (ds[..., 1] ** 2).mean(axis=(1, 3))
    rugged = (s_b[..., 0] ** 2 + s_b[..., 1] ** 2).mean(axis=(1, 3)) - (s_mean[..., 0] ** 2 + s_mean[..., 1] ** 2)
    assert float(np.max(np.abs((cov_xx + cov_yy) - rugged))) < 1e-6

    # Repeat mean normal over 2x2 (zero resolved 2x2 variance) + fold `tr(DeltaSigma)` -> must equal `GT` Mip 1 & Mip 2!
    n_mean_01 = s2a.slope_f32_to_normal_u8_float(s_mean) / 255.0
    n_rep = np.repeat(np.repeat(n_mean_01, 2, axis=0), 2, axis=1)
    n_m1_fold, r_m1_fold = s2a.halve_maps_trace_mips_wgsl(n_rep, r01, extra_subtexel_var_trace=(cov_xx + cov_yy))
    n_m2_fold, r_m2_fold = s2a.halve_maps_trace_mips_wgsl(n_m1_fold, r_m1_fold)
    assert float(np.max(np.abs(n_m1_fold - n_m1_gt))) < 1e-6
    assert float(np.max(np.abs(r_m1_fold - r_m1_gt))) < 1e-6
    assert float(np.max(np.abs(r_m2_fold - r_m2_gt))) < 1e-6

    # 3. Anisotropic rank-1 groove (`sy == 0`, `sx` oscillates +-0.4) & opposite-bevel variance conservation
    l00, l10, l11 = s2a.cov2x2_to_cholesky(np.array([0.16], np.float32), np.array([0.0], np.float32), np.array([0.0], np.float32))
    q00, q10, q11 = s2a.quantize_cholesky_u8(l00, l10, l11)
    dxx, dxy, dyy = s2a.dequantize_cholesky_to_cov2x2(q00, q10, q11)
    assert abs(float(dxx[0]) - 0.16) < 0.005 and float(dxy[0]) == 0.0 and float(dyy[0]) == 0.0

    # Opposite +45 / -45 deg bevel cells: L_A = [[0.5, 0], [+0.5, 0]], L_B = [[0.5, 0], [-0.5, 0]]
    # Midpoint bilinear interpolation of PSD Sigma conserves Sigma_yy = 0.25 (naive Cholesky lerp would drop to 0.0!)
    qa0, qa1, qa2 = s2a.quantize_cholesky_u8(
        np.array([[0.5, 0.5]], np.float32),
        np.array([[0.5, -0.5]], np.float32),
        np.array([[0.0, 0.0]], np.float32),
    )
    sxx_g, sxy_g, syy_g = s2a.dequantize_cholesky_to_cov2x2(qa0, qa1, qa2)
    mid_yy = 0.5 * (float(syy_g[0, 0]) + float(syy_g[0, 1]))
    assert mid_yy > 0.23


def test_orthogonal_2x2_microfacet_carrier_exact_zero_block_mean_unit_cov_and_halo() -> None:
    xi = s2a.eval_orthogonal_2x2_microfacet_carrier(211, np.arange(-16, 272, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
    assert xi.shape == (288, 288, 2)
    # Every aligned 2x2 cell (144x144 cells starting at -16, which is even!) MUST sum to 0.0 up to float32 rounding!
    blk_means = xi.reshape(144, 2, 144, 2, 2).mean(axis=(1, 3))
    assert float(np.max(np.abs(blk_means))) < 1e-6

    cov = (xi.reshape(-1, 2).T @ xi.reshape(-1, 2)) / float(288 * 288)
    assert abs(float(cov[0, 0]) - 1.0) < 0.03
    assert abs(float(cov[1, 1]) - 1.0) < 0.03
    assert abs(float(cov[0, 1])) < 0.03

    xi_right = s2a.eval_orthogonal_2x2_microfacet_carrier(211, np.arange(240, 528, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
    assert float(np.max(np.abs(xi[:, 256:288] - xi_right[:, 0:32]))) == 0.0


def test_conservative_uv_rasterizer_edge_cases_and_real_geom554_fixture() -> None:
    # 1. Empty triangles, degenerate collinear sliver, CLAMP / MIRROR / REPEAT
    m_empty = np.zeros((64, 64), dtype=np.uint8)
    assert s2a._rasterize_uv_triangles_conservative(
        m_empty, np.zeros((3, 2), np.float32), np.zeros((0, 3), np.int32), REPEAT, REPEAT
    ) is False
    assert int(np.count_nonzero(m_empty)) == 0

    # Non-finite UV must raise ValueError
    with pytest.raises(ValueError, match="Non-finite"):
        s2a._rasterize_uv_triangles_conservative(
            m_empty,
            np.array([[np.nan, 0.2], [0.4, 0.2], [0.3, 0.5]], np.float32),
            np.array([[0, 1, 2]], np.int32),
            REPEAT,
            REPEAT,
        )

    # 0.1-px thin degenerate collinear sliver triangle MUST still mark touched texels active!
    m_sliver = np.zeros((128, 128), dtype=np.uint8)
    uv_sliver = np.array([[0.25, 0.5000], [0.75, 0.5000], [0.50, 0.5004]], dtype=np.float32)
    s2a._rasterize_uv_triangles_conservative(m_sliver, uv_sliver, np.array([[0, 1, 2]], np.int32), CLAMP, CLAMP)
    assert int(np.count_nonzero(m_sliver)) >= 60

    # MIRROR and REPEAT out-of-[0, 1] wrapping + Sutherland-Hodgman zero-false-negative seam clipping!
    m_wrap = np.zeros((64, 64), dtype=np.uint8)
    uv_wrap = np.array([[0.90, 0.20], [1.15, 0.20], [1.02, 0.45]], dtype=np.float32)
    s2a._rasterize_uv_triangles_conservative(m_wrap, uv_wrap, np.array([[0, 1, 2]], np.int32), MIRROR, REPEAT)
    assert np.any(m_wrap[:, 56:]) and not np.any(m_wrap[:, :30])

    # Regression test for wrap/clamp-crossing wide triangle `[(0.90, 0.10), (1.90, 0.50), (0.90, 0.90)]`:
    # pre-vertex-clipping previously missed 2,319 active texels (1,178 outside 6-px M_safe) and leaked onto x=0 under CLAMP!
    uv_cross = np.array([[0.90, 0.10], [1.90, 0.50], [0.90, 0.90]], dtype=np.float32)
    m_rep = np.zeros((256, 256), dtype=np.uint8)
    s2a._rasterize_uv_triangles_conservative(m_rep, uv_cross, np.array([[0, 1, 2]], np.int32), REPEAT, REPEAT)
    m_rep_oracle = np.zeros((256, 256), dtype=np.uint8)
    for tx in (0, 1):
        pts_o = np.rint((uv_cross - np.array([float(tx), 0.0], np.float32)) * 256.0 - 0.5).astype(np.int32)
        cv2.fillConvexPoly(m_rep_oracle, pts_o, 1)
    assert int(np.count_nonzero((m_rep_oracle > 0) & (m_rep == 0))) == 0

    m_clmp = np.zeros((256, 256), dtype=np.uint8)
    s2a._rasterize_uv_triangles_conservative(m_clmp, uv_cross, np.array([[0, 1, 2]], np.int32), CLAMP, CLAMP)
    m_clmp_oracle = np.zeros((256, 256), dtype=np.uint8)
    cv2.fillConvexPoly(m_clmp_oracle, np.rint(uv_cross * 256.0 - 0.5).astype(np.int32), 1)
    assert int(np.count_nonzero((m_clmp_oracle > 0) & (m_clmp == 0))) == 0
    assert int(np.count_nonzero(m_clmp[:, 0])) == 0, "CLAMP triangle in [0.90, 1.90] must never wrap onto left border x=0"

    # 2. Dead-gutter conditioning preserves 0 LSB on M_safe (r=6 px) while smoothing Voronoi cliff in ~M_safe
    m_uv = np.zeros((256, 256), dtype=bool)
    m_uv[32:224, 32:110] = True
    m_uv[32:224, 150:224] = True
    src = np.zeros((256, 256, 3), dtype=np.uint8)
    src[:, :130] = 40
    src[:, 130:] = 220  # Razor-sharp artificial Voronoi bisector cliff at x=130 in empty gutter!
    cond, m_safe = s2a.condition_dead_uv_gutters(src, m_uv, safe_radius_px=6)
    assert np.array_equal(cond[m_safe], src[m_safe])
    raw_cliff_dx = float(np.max(np.abs(np.diff(src[128, 122:138, 0].astype(np.float32)))))
    cond_cliff_dx = float(np.max(np.abs(np.diff(cond[128, 122:138, 0].astype(np.float32)))))
    assert raw_cliff_dx == 180.0 and cond_cliff_dx < 30.0

    # 3. Real sealed V4.1 GEOM554 binary decode & conservative UV mask check
    v41_inputs = json.loads((REPO_ROOT / "benchmarks/v41_physical_source_v1/v41_inputs.json").read_text("utf-8"))
    wkey = next(k for k, v in v41_inputs.items() if v.get("geometry_scene_bytes"))
    meta = v41_inputs[wkey]
    with np.load(REPO_ROOT / f"artifacts/gate_reports/v41_physical_source_20261225/reference/{wkey}.npz") as z:
        geom_b = z["geometry"].tobytes()
        fx_act = z["active"].astype(bool)
    dec_scene = decode_geometry_pak(geom_b)
    nh, nw = meta["native_shape"]
    oy, ox = meta["origin"]
    m_g554 = s2a.rasterize_slot_uv_mask_from_geom554(dec_scene, list(meta["materials"]), nh, nw, slot="bc")
    crop_g = m_g554[oy : oy + 512, ox : ox + 512]
    # Conservative perimeter rasterization must cover >99.5% of active interior texels!
    recall = float(np.count_nonzero(crop_g & fx_act)) / float(max(1, np.count_nonzero(fx_act)))
    assert recall > 0.995


def test_bs2a_uv_purification_mode4_cov2x2_smooth_dome_halo_and_adversarial_tamper(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)

    # 1. Partial-UV 2048x2048 multi-island prop atlas with 1D Voronoi streaks in empty gutters:
    #    Without M_uv -> forced to mode=3; With M_uv -> unlocks mode=2 with 0 gain in empty gutters & 0.0 Halo!
    H, W = 2048, 2048
    m_uv = np.zeros((H, W), dtype=bool)
    m_uv[128:960, 128:960] = True     # Island A: rough weathered stone
    m_uv[1120:1880, 1120:1880] = True  # Island B: smooth dark painted metal

    atlas = np.zeros((H, W, 3), dtype=np.uint8)
    # Fill entire background (empty gutters) with strong 1D horizontal Voronoi streaks!
    row_streak = np.clip(110.0 + rng.normal(0.0, 22.0, size=(H, 1, 3)), 0, 255).astype(np.uint8)
    atlas[:] = np.broadcast_to(row_streak, (H, W, 3))
    # Fill Island A with isotropic rough grain around 175 and Island B with smooth metal around 55
    atlas[128:960, 128:960] = np.clip(175.0 + rng.normal(0.0, 9.0, size=(832, 832, 3)), 0, 255).astype(np.uint8)
    atlas[1120:1880, 1120:1880] = np.clip(55.0 + rng.normal(0.0, 0.4, size=(760, 760, 3)), 0, 255).astype(np.uint8)

    _, led_no_uv = s2a.encode_bs2a_multimodal_slot_packet(
        atlas, None, None, s2a.ROLE_BC, tmp_path, "atl_nouv", d_direct=5.5, d_meso=7.0, d_stat=3.0,
        m_uv=m_uv, enable_uv_purification=False, enable_slope_cov2x2=False,
    )
    assert led_no_uv["mode"] == 3

    pkt_uv, led_uv = s2a.encode_bs2a_multimodal_slot_packet(
        atlas, None, None, s2a.ROLE_BC, tmp_path, "atl_uv", d_direct=5.5, d_meso=7.0, d_stat=3.0,
        m_uv=m_uv, enable_uv_purification=True, enable_slope_cov2x2=False,
    )
    assert led_uv["mode"] == 2 and led_uv["savings_vs_same_tier_direct_bytes"] > 0
    ctx_uv = s2a.DecodedBs2aSlotContext(pkt_uv, tmp_path, "atl_uv_dec")
    assert ctx_uv.env_grid is not None
    # Empty top-right gutter corner (y=0..8, x=120..128 in 128x128 env_grid) MUST have exact 0.0 microtexture gain!
    assert float(np.max(ctx_uv.env_grid[0:6, 80:128])) == 0.0
    macros_uv = [ctx_uv.eval_window_u8(ox - 16, oy - 16, 288, 288)[0] for ox, oy in s2a.MACRO_ORIGINS_512]
    _, halo_uv = s2a.verify_and_stitch_4macro288(macros_uv)
    assert halo_uv["passed"] and halo_uv["max_full32_halo_abs_diff"] == 0.0

    # 2. Structured 2048x2048 ROLE_NM (`mode = 4`):
    #    Left half = smooth curved spherical dome (must have ~0 sub-interpolant DeltaSigma, no false frosting!);
    #    Right half = stone bevel trenches + anisotropic x-micro-facets (`sx` sub-texel oscillation)!
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx_dome = 0.35 * ((xx - 512.0) / 512.0)
    sy_dome = 0.35 * ((yy - 1024.0) / 1024.0)
    s_synth = np.stack([np.clip(sx_dome, -0.6, 0.6), np.clip(sy_dome, -0.6, 0.6)], axis=-1)
    # Add deterministic mortar trenches every 256 px so `has_struct == True`
    for y_tr in range(256, H, 256):
        s_synth[y_tr : y_tr + 6, :, 1] = 1.15
        s_synth[y_tr + 6 : y_tr + 12, :, 1] = -1.15
    # Add sub-texel anisotropic x-grain ONLY on right half (x >= 1024)
    sub_grain_x = 0.32 * np.where(((xx.astype(np.int32) & 1) == 0), 1.0, -1.0).astype(np.float32)
    s_synth[:, 1024:, 0] += sub_grain_x[:, 1024:]

    nm_u8 = s2a.slope_f32_to_normal_u8(s_synth)
    gloss_u8 = np.full((H, W), 210, dtype=np.uint8)
    gloss_u8[:, 1024:] = 170

    pkt_m4, led_m4 = s2a.encode_bs2a_multimodal_slot_packet(
        nm_u8, gloss_u8, None, s2a.ROLE_NM, tmp_path, "nm_m4", d_direct=5.5, d_meso=7.0, d_stat=3.0,
        m_uv=None, enable_uv_purification=True, enable_slope_cov2x2=True,
    )
    assert led_m4["mode"] == 4 and led_m4["savings_vs_same_tier_direct_bytes"] > 0

    ctx_m4 = s2a.DecodedBs2aSlotContext(pkt_m4, tmp_path, "nm_m4_d1")
    ctx_m4_dup = s2a.DecodedBs2aSlotContext(pkt_m4, tmp_path, "nm_m4_d2")
    assert ctx_m4.cov_xx_grid is not None and ctx_m4.cov_yy_grid is not None

    # Verify smooth dome interior (away from y=256 trenches, x in 16..96 of 256x256 cov grid) has near-zero DeltaSigma
    # while rough anisotropic right half (x in 150..240) preserves strong Sigma_xx >> Sigma_yy!
    dome_tr = float(np.median(ctx_m4.cov_xx_grid[8:24, 16:96] + ctx_m4.cov_yy_grid[8:24, 16:96]))
    rough_xx = float(np.median(ctx_m4.cov_xx_grid[8:24, 150:240]))
    rough_yy = float(np.median(ctx_m4.cov_yy_grid[8:24, 150:240]))
    assert dome_tr < 0.003
    assert rough_xx > 0.05 and rough_yy < 0.005

    # Verify double-decode determinism, unit-disk bound, and exact 0.0 288x288 Halo on mode=4!
    macros_m4 = []
    for ox, oy in s2a.MACRO_ORIGINS_512:
        p1, a1 = ctx_m4.eval_window_u8(1024 + ox - 16, oy - 16, 288, 288)
        p2, a2 = ctx_m4_dup.eval_window_u8(1024 + ox - 16, oy - 16, 288, 288)
        assert a1 is not None and a2 is not None
        assert np.array_equal(p1, p2) and np.array_equal(a1, a2)
        nxf = (p1[..., 0].astype(np.float32) / 255.0) * 2.0 - 1.0
        nyf = (p1[..., 1].astype(np.float32) / 255.0) * 2.0 - 1.0
        assert float(np.max(nxf * nxf + nyf * nyf)) <= 1.0001
        macros_m4.append(np.concatenate([p1, a1[..., None]], axis=-1))
    _, halo_m4 = s2a.verify_and_stitch_4macro288(macros_m4)
    assert halo_m4["passed"] and halo_m4["max_full32_halo_abs_diff"] == 0.0 and halo_m4["max_page16_halo_abs_diff"] == 0.0

    # Verify Mip >= 1 `trace_mips.wgsl` roughness folding matches GT 2K normal+roughness!
    gt_n01 = nm_u8.astype(np.float32) / 255.0
    gt_r01 = np.clip(1.0 - gloss_u8.astype(np.float32) / 255.0, 0.035, 1.0)
    _, gt_r_m1 = s2a.halve_maps_trace_mips_wgsl(gt_n01, gt_r01)
    _, m4_r_m1_fold = ctx_m4.eval_mip_normal_and_roughness(1, fold_cov2x2=True)
    _, m4_r_m1_nofold = ctx_m4.eval_mip_normal_and_roughness(1, fold_cov2x2=False)
    err_fold = float(np.mean(np.abs(m4_r_m1_fold[:, 512:] - gt_r_m1[:, 512:])))
    err_nofold = float(np.mean(np.abs(m4_r_m1_nofold[:, 512:] - gt_r_m1[:, 512:])))
    assert err_fold < err_nofold * 0.35

    # 3. Adversarial valid-outer-CRC tamper rejection suite on `.oegbs2a` (including mode=4 attacks!)
    body4 = pkt_m4[:-4]
    _, W0, H0, rc0, md0, fl0, rsv0, sd0, lb0, lah0, lmc0 = s2a.HEADER_BS2A.unpack_from(body4, 0)
    off = s2a.HEADER_BS2A.size
    bb0 = body4[off : off + lb0]; off += lb0
    bah0 = body4[off : off + lah0]; off += lah0
    bmc0 = body4[off : off + lmc0]

    def _resign(w: int, h: int, rc: int, md: int, fl: int, rsv: int, bb: bytes, bah: bytes, bmc: bytes) -> bytes:
        hd = s2a.HEADER_BS2A.pack(s2a.MAGIC_BS2A, w, h, rc, md, fl, rsv, sd0, len(bb), len(bah), len(bmc))
        bd = hd + bb + bah + bmc
        return bd + struct.pack("<I", s2a.crc32_u32(bd))

    const_base = s2a.c3.pack_compact_streams([(2, b"\x10\x20\x30")])
    corrupt_bmc = bytearray(bmc0)
    corrupt_bmc[-3] ^= 0xFF

    attacks = [
        pkt_m4[:14],
        pkt_m4[:-1] + bytes([pkt_m4[-1] ^ 0xFF]),
        _resign(65535, 65535, s2a.ROLE_BC, 3, 0, 0, const_base, b"", b""),   # OOM header bomb
        _resign(W0, H0, s2a.ROLE_BC, 4, fl0, 0, bb0, bah0, bmc0),            # mode=4 on non-NM role!
        _resign(2044, H0, rc0, 4, fl0, 0, bb0, bah0, bmc0),                  # mode=4 width not divisible by 8!
        _resign(32, 32, rc0, 4, fl0, 0, bb0, bah0, bmc0),                    # mode=4 below min dim 64!
        _resign(W0, H0, rc0, 4, fl0 & ~0x01, 0, bb0, bah0, bmc0),            # mode=4 without has_struct!
        _resign(W0, H0, rc0, 4, fl0 | 0x02, 0, bb0, bah0, bmc0),             # mode=4 with hairline flag!
        _resign(W0, H0, rc0, 4, fl0, 0, bb0, bah0, b""),                     # mode=4 empty cov2x2 section!
        _resign(W0, H0, rc0, 4, fl0, 0, bb0, b"junk", bmc0),                 # mode=4 unexpected sep_aux when synth_aux=1!
        _resign(W0, H0, rc0, 4, fl0, 0, bb0, bah0, bytes(corrupt_bmc)),      # mode=4 corrupted inner JXL cov stream!
        _resign(W0, H0, rc0, 5, fl0, 0, bb0, bah0, bmc0),                    # unknown mode=5!
        _resign(W0, H0, rc0, 4, fl0 | 0x40, 0, bb0, bah0, bmc0),             # reserved flag bit!
        _resign(W0, H0, rc0, 4, fl0, 1, bb0, bah0, bmc0),                    # non-zero reserved byte!
    ]
    for idx_a, atk in enumerate(attacks):
        with pytest.raises(ValueError, match="."):
            s2a.DecodedBs2aSlotContext(atk, tmp_path, f"s2a_atk_{idx_a}")


def test_mode0_mr_dielectric_f0_dither_ceiling_and_halo(tmp_path: Path) -> None:
    rng = np.random.default_rng(314)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    # 1. Smooth non-periodic dielectric specular map hovering in 57..61 sRGB U8 (<= 0.0467 lin < 0.048) -> mode=0, must never exceed 61!
    rad2 = ((xx - 190.0) / 360.0) ** 2 + ((yy - 310.0) / 360.0) ** 2
    grad = 2.2 * np.exp(-2.5 * rad2)
    spec_diel = np.clip(np.rint(58.5 + grad[..., None] + rng.normal(0.0, 0.55, size=(512, 512, 3))), 57, 61).astype(np.uint8)
    pkt_d, led_d = s2a.encode_bs2a_multimodal_slot_packet(
        spec_diel, None, None, s2a.ROLE_MR_RGB, tmp_path, "mr_f0_diel", d_direct=3.5, d_meso=5.0, d_stat=1.8
    )
    assert led_d["mode"] == 0
    ctx_d = s2a.DecodedBs2aSlotContext(pkt_d, tmp_path, "mr_f0_diel_dec")
    macros_d = [ctx_d.eval_window_u8(ox - 16, oy - 16, 288, 288)[0] for ox, oy in s2a.MACRO_ORIGINS_512]
    stitched_d, halo_d = s2a.verify_and_stitch_4macro288(macros_d)
    assert halo_d["passed"] and halo_d["max_full32_halo_abs_diff"] == 0.0
    assert int(stitched_d.max()) <= 61

    # 2. Partial-UV 2048x2048 dielectric ROLE_MR_GREY at Target d_stat=3.0 + sharp 45->61 step edge:
    #    Verifies d_use=d_stat, closed-loop VarDCT ringing guard, and 2x2 monotone Catmull-Rom clamping (0 texels >= 62 & 0.0 Halo)!
    m_uv_mr = np.zeros((2048, 2048), dtype=bool)
    m_uv_mr[256:1792, 512:1536] = True
    mr_grey = np.clip(np.rint(58.0 + rng.normal(0.0, 1.1, size=(2048, 2048, 1))), 53, 61).astype(np.uint8)
    mr_grey[:, :1024, 0] = np.clip(mr_grey[:, :1024, 0] - 12, 42, 49)  # Step transition 45 -> 61 across x=1024!
    pkt_g, led_g = s2a.encode_bs2a_multimodal_slot_packet(
        mr_grey, None, None, s2a.ROLE_MR_GREY, tmp_path, "mr_g_2k", d_direct=5.5, d_meso=7.0, d_stat=3.0,
        m_uv=m_uv_mr, enable_uv_purification=True, enable_slope_cov2x2=False,
    )
    assert led_g["mode"] == 0
    ctx_g = s2a.DecodedBs2aSlotContext(pkt_g, tmp_path, "mr_g_2k_dec")
    stitched_g, halo_g = s2a.verify_and_stitch_4macro288(
        [ctx_g.eval_window_u8(768 + ox - 16, 768 + oy - 16, 288, 288)[0] for ox, oy in s2a.MACRO_ORIGINS_512]
    )
    assert halo_g["passed"] and halo_g["max_full32_halo_abs_diff"] == 0.0
    assert int(stitched_g.max()) <= 61

    # 3. Smooth metallic specular map hovering in 177..183 sRGB U8 -> mode=0, retains full dither around 180
    spec_met = np.clip(np.rint(179.5 + grad[..., None] + rng.normal(0.0, 0.55, size=(512, 512, 3))), 178, 182).astype(np.uint8)
    pkt_m, led_m = s2a.encode_bs2a_multimodal_slot_packet(
        spec_met, None, None, s2a.ROLE_MR_RGB, tmp_path, "mr_f0_met", d_direct=3.5, d_meso=5.0, d_stat=1.8
    )
    assert led_m["mode"] == 0
    ctx_m = s2a.DecodedBs2aSlotContext(pkt_m, tmp_path, "mr_f0_met_dec")
    stitched_m, halo_m = s2a.verify_and_stitch_4macro288(
        [ctx_m.eval_window_u8(ox - 16, oy - 16, 288, 288)[0] for ox, oy in s2a.MACRO_ORIGINS_512]
    )
    assert halo_m["passed"] and int(stitched_m.max()) >= 181


def test_real_step2a_campaign_packets_and_bistro_ledgers() -> None:
    report_dir = REPO_ROOT / "artifacts/gate_reports/step2a_uv_cov2x2_bistro_20261227"
    dec_path = report_dir / "final_decision.json"
    assert dec_path.is_file(), "Expected Stage-2A final_decision.json"
    dec = json.loads(dec_path.read_text("utf-8"))

    v = dec["verdict"]
    # Verify stop-loss honestly fired on mode=4 and selected `s2a_uv_only_target`, which meets <= 0.250 bpp & 0.0 metal leak!
    assert v["mode4_slope_cov2x2_stop_loss_triggered"] is True
    assert v["selected_accepted_target_configuration"] == "s2a_uv_only_target"
    assert v["meets_le_0p25_bpp_svbrdf"] is True
    assert v["accepted_B_total_bytes"] <= 32_843_392
    assert v["accepted_bpp_svbrdf_1051M"] <= 0.25
    assert v["mat202_grazing82_flip_delta_uv_only_vs_direct_target"] <= 0.015
    assert v["active_uv_12win_rswd_delta_vs_direct_target"] <= 0.0015
    assert v["max_metal_leak_p99_f0_guard_accepted_15win"] == 0.0
    assert v["stage_2a_accepted_stop_loss_config_meets_0p25_and_visual_non_inferiority"] is True
    assert dec["aggregate_window_metrics"]["s2a_uv_only_hq"]["max_metal_leak_p99_f0_guard_15win"] == 0.0

    bsg_bytes = (REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg").stat().st_size
    assert bsg_bytes == 15241

    step1_dir = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227/bistro_slots"
    s2a_dir = PROBE_DIR / "bistro_slots_s2a"

    ref_sizes = {
        tier: {
            ent["im_id"]: ent["length"]
            for ent in s2a.unpack_bistro_slot_index((step1_dir / f"bistro_{tier}.oegidx").read_bytes())
        }
        for tier in ("direct_target", "direct_hq")
    }

    cfgs = (
        ("s2a_uv_only_target", "direct_target"),
        ("s2a_cov_only_target", "direct_target"),
        ("s2a_joint_target", "direct_target"),
        ("s2a_uv_only_hq", "direct_hq"),
        ("s2a_joint_hq", "direct_hq"),
    )
    for cfg_k, ref_tier in cfgs:
        idx_raw = (s2a_dir / f"bistro_{cfg_k}.oegidx").read_bytes()
        entries = s2a.unpack_bistro_slot_index(idx_raw)
        assert len(entries) == 329
        running_off = 0
        for ent in entries:
            im_id = ent["im_id"]
            p_raw = (s2a_dir / cfg_k / f"im_{im_id:03d}.oegbs2a").read_bytes()
            assert ent["offset"] == running_off
            assert ent["length"] == len(p_raw)
            assert ent["crc32"] == s2a.crc32_u32(p_raw)
            assert len(p_raw) <= ref_sizes[ref_tier][im_id]
            running_off += len(p_raw)
        cfg_led = dec["stage2a_whole_scene_configurations"][cfg_k]
        assert cfg_led["B_slot_packets_total_bytes"] == running_off
        assert cfg_led["B_total_bytes"] == bsg_bytes + len(idx_raw) + running_off

