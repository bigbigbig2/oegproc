"""Comprehensive unit, edge-case, 288x288 0.0-Halo, UV-gutter safety, and adversarial tamper tests for Step-1 codec_k2b3."""
from __future__ import annotations

from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import pytest

PROBE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROBE_DIR.parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import codec_k2b3 as c3  # noqa: E402

PRIOR_V2_PATH = REPO_ROOT / "artifacts/static_bundles/matsynth_micro_v2.oegprior"


@pytest.fixture(scope="module")
def prior_ctx() -> c3.PurifiedMicroPriorV2Context:
    return c3.PurifiedMicroPriorV2Context(PRIOR_V2_PATH)


def test_codec_static_judge_and_asset_name_isolation() -> None:
    src_text = (PROBE_DIR / "codec_k2b3.py").read_text("utf-8").lower()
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
    )
    for tok in banned:
        assert tok not in src_text, f"Forbidden evaluation/asset token {tok!r} found in codec_k2b3.py"


def test_global_catmull_rom_bilinear_and_tpdf_dither_exact_halo_invariance() -> None:
    rng = np.random.default_rng(42)
    for ch in (1, 3):
        grid = rng.integers(0, 256, size=(64, 128, ch), dtype=np.uint8)
        H, W = 512, 1024
        full = c3.sample_grid_catmull_rom_global(grid, H, W, np.arange(W, dtype=np.int32), np.arange(H, dtype=np.int32))
        assert full.shape == (H, W, ch)
        m0 = c3.sample_grid_catmull_rom_global(grid, H, W, np.arange(-16, 272, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
        m1 = c3.sample_grid_catmull_rom_global(grid, H, W, np.arange(240, 528, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
        assert float(np.max(np.abs(m0[:, 256:288] - m1[:, 0:32]))) == 0.0
        assert float(np.max(np.abs(m0[16:272, 16:272] - full[0:256, 0:256]))) == 0.0

    env = rng.integers(40, 220, size=(32, 64), dtype=np.uint8)
    e0 = c3.sample_grid_bilinear_global(env, 512, 1024, np.arange(-16, 272, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
    e1 = c3.sample_grid_bilinear_global(env, 512, 1024, np.arange(240, 528, dtype=np.int32), np.arange(-16, 272, dtype=np.int32))
    assert float(np.max(np.abs(e0[:, 256:288] - e1[:, 0:32]))) == 0.0

    d0 = c3.eval_global_tpdf_dither(211, np.arange(-16, 272, dtype=np.int32), np.arange(-16, 272, dtype=np.int32), 7)
    d1 = c3.eval_global_tpdf_dither(211, np.arange(240, 528, dtype=np.int32), np.arange(-16, 272, dtype=np.int32), 7)
    assert float(np.max(np.abs(d0[:, 256:288] - d1[:, 0:32]))) == 0.0
    assert float(np.max(np.abs(d0))) <= 0.96


def test_purifier_rejects_gouge_voronoi_uv_gutter_multi_region_and_routes_cutout_or_periodic() -> None:
    rng = np.random.default_rng(7)
    # 1. Stationary field where Q3 (768, 768) has a massive bright gouge, while Q1/Q2 are clean Gaussian grain
    base = np.full((1024, 1024, 9), 128, dtype=np.float32)
    noise = rng.normal(0.0, 9.0, size=(1024, 1024, 7)).astype(np.float32)
    C = np.empty((1024, 1024, 9), dtype=np.uint8)
    C[..., :7] = np.clip(np.rint(base[..., :7] + noise), 0, 255).astype(np.uint8)
    C[..., 7] = 0
    C[..., 8] = 255
    C[760:820, 780:786, 0:5] = 255

    quads = [
        ("Q1", C[0:512, 512:1024], C[0:512, 512:1024, 8]),
        ("Q2", C[512:1024, 0:512], C[512:1024, 0:512, 8]),
        ("Q3", C[512:1024, 512:1024], C[512:1024, 512:1024, 8]),
    ]
    rt = c3.screen_stationary_exemplar_and_route(
        quads, role="c9", target_hw=(512, 512), target_alpha_u8=C[0:512, 0:512, 8], target_ac_peak=0.05, micro_channels=7
    )
    assert rt["route_mode"] == 2
    assert rt["best_defect_score"] < 7.0
    assert int(rt["exemplar_u8"][..., 0].max()) < 200

    # 2. Cutout holes > 2% -> auto-routes to mode=3 Direct-JXL
    alpha_cut = np.full((512, 512), 255, dtype=np.uint8)
    alpha_cut[::2, ::2] = 0
    rt_cut = c3.screen_stationary_exemplar_and_route(
        quads, role="c9", target_hw=(512, 512), target_alpha_u8=alpha_cut, target_ac_peak=0.1, micro_channels=7
    )
    assert rt_cut["route_mode"] == 3 and "cutout" in rt_cut["reason"]

    # 3. High periodic lattice autocorrelation >= 0.72 -> auto-routes to mode=3 Direct-JXL
    yy, xx = np.mgrid[0:512, 0:512]
    periodic = np.full((512, 512, 9), 128, dtype=np.uint8)
    periodic[..., 0] = np.clip(128.0 + 80.0 * np.sin(2.0 * np.pi * xx / 32.0) * np.cos(2.0 * np.pi * yy / 32.0), 0, 255).astype(np.uint8)
    ac_p = c3.compute_max_periodic_autocorr(periodic, role="c9")
    assert ac_p >= 0.72
    rt_per = c3.screen_stationary_exemplar_and_route(
        [("self", periodic, None)], role="c9", target_hw=(512, 512), target_alpha_u8=None, target_ac_peak=ac_p, micro_channels=7
    )
    assert rt_per["route_mode"] == 3

    # 4. 3D UV-atlas 1D Voronoi gutter streaks (opaque, low-kurtosis horizontal edge extrusion!) -> MUST route to mode=3!
    uv_atlas = np.clip(128.0 + rng.normal(0.0, 5.0, size=(512, 512, 3)), 0, 255).astype(np.uint8)
    row_profile = np.clip(128.0 + rng.normal(0.0, 12.0, size=(200, 1, 3)), 0, 255).astype(np.uint8)
    uv_atlas[0:200, 0:256] = np.broadcast_to(row_profile, (200, 256, 3))
    rt_uv = c3.screen_stationary_exemplar_and_route(
        [("self", uv_atlas, None)], role="bc", target_hw=(512, 512), target_alpha_u8=None, target_ac_peak=0.05, micro_channels=3
    )
    assert rt_uv["route_mode"] == 3 and "uv_gutter" in rt_uv["reason"]

    # 5. Bimodal multi-region UV atlas (bright island + dark island) -> MUST route to mode=3!
    bimodal = np.clip(70.0 + rng.normal(0.0, 4.0, size=(512, 512, 3)), 0, 255).astype(np.uint8)
    bimodal[256:, :] = np.clip(180.0 + rng.normal(0.0, 4.0, size=(256, 512, 3)), 0, 255).astype(np.uint8)
    rt_bi = c3.screen_stationary_exemplar_and_route(
        [("self", bimodal, None)], role="bc", target_hw=(512, 512), target_alpha_u8=None, target_ac_peak=0.05, micro_channels=3
    )
    assert rt_bi["route_mode"] == 3 and "nonstationary_atlas" in rt_bi["reason"]


def test_k2b3_all_4_modes_crater_free_microprior_halo_and_adversarial_rejection(
    prior_ctx: c3.PurifiedMicroPriorV2Context, tmp_path: Path
) -> None:
    rng = np.random.default_rng(123)
    C_full = np.full((1024, 1024, 9), 128, dtype=np.uint8)
    grain = rng.normal(0.0, 10.0, size=(1024, 1024, 7))
    C_full[..., :7] = np.clip(np.rint(128.0 + grain), 0, 255).astype(np.uint8)
    C_full[..., 7] = 0
    C_full[..., 8] = 255
    C_full[120:128, 0:512, 0:3] = 45
    C_full[120:128, 0:512, 5] = 40
    line_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.line(line_mask, (40, 220), (310, 285), 1, thickness=2)
    C_full[0:512, 0:512][line_mask > 0] = np.array([35, 35, 35, 110, 145, 90, 150, 0, 255], dtype=np.uint8)

    tgt = C_full[0:512, 0:512].copy()
    quads = [
        ("Q1", C_full[0:512, 512:1024], C_full[0:512, 512:1024, 8]),
        ("Q2", C_full[512:1024, 0:512], C_full[512:1024, 0:512, 8]),
        ("Q3", C_full[512:1024, 512:1024], C_full[512:1024, 512:1024, 8]),
    ]
    fam = c3.encode_k2b3_family_for_material(tgt, quads, prior_ctx, tmp_path, "syn_brick")
    assert fam["gate_info"]["has_structure"] is True
    assert fam["gate_info"]["hairline_pixels"] > 0
    assert fam["route_info"]["route_mode"] == 2

    for cname, (pkt, led) in fam["packets"].items():
        dec1, meta1 = c3.decode_k2b3_packet_independent(pkt, prior_ctx, tmp_path, f"d1_{cname}")
        dec2, _ = c3.decode_k2b3_packet_independent(pkt, prior_ctx, tmp_path, f"d2_{cname}")
        assert dec1.shape == (512, 512, 9) and dec1.dtype == np.uint8
        assert np.array_equal(dec1, dec2), f"Non-deterministic decode on {cname}"
        assert meta1["halo_audit"]["passed"]
        assert meta1["halo_audit"]["max_full32_halo_abs_diff"] == 0.0
        assert meta1["halo_audit"]["max_page16_halo_abs_diff"] == 0.0
        nx = (dec1[..., 3].astype(np.float32) / 255.0) * 2.0 - 1.0
        ny = (dec1[..., 4].astype(np.float32) / 255.0) * 2.0 - 1.0
        assert float(np.max(nx * nx + ny * ny)) <= 1.0001
        assert led["total_bytes"] == len(pkt)

    # Smooth plastic regression: MicroPriorV2 must NOT produce +-100 U8 8x8 GSM normal craters!
    C_smooth = np.full((1024, 1024, 9), 127, dtype=np.uint8)
    C_smooth[..., :7] = np.clip(np.rint(127.0 + rng.normal(0.0, 0.8, size=(1024, 1024, 7))), 0, 255).astype(np.uint8)
    C_smooth[..., 7] = 0
    C_smooth[..., 8] = 255
    fam_sm = c3.encode_k2b3_family_for_material(
        C_smooth[:512, :512],
        [("Q1", C_smooth[:512, 512:], C_smooth[:512, 512:, 8])],
        prior_ctx,
        tmp_path,
        "syn_smooth",
    )
    assert fam_sm["route_info"]["route_mode"] == 0
    dec_sm_mp, _ = c3.decode_k2b3_packet_independent(fam_sm["packets"]["b3_microprior_v2"][0], prior_ctx, tmp_path, "d_sm_mp")
    assert int(dec_sm_mp[..., 3].min()) >= 110 and int(dec_sm_mp[..., 3].max()) <= 145

    dir_pkt, _ = c3.encode_k2b3_direct_mode3_packet(tgt, 5.5, tmp_path, "syn_dir")
    d_dir, m_dir = c3.decode_k2b3_packet_independent(dir_pkt, prior_ctx, tmp_path, "d_dir")
    assert d_dir.shape == (512, 512, 9) and m_dir["mode"] == 3 and m_dir["halo_audit"]["passed"]

    # Adversarial valid-outer-CRC & raw tamper rejection suite on `.oegk2b3`
    sample_pkt = fam["packets"]["b3_hextile"][0]
    body = sample_pkt[:-4]
    _, W, H, mode0, flags0, seed0, lb, lma, lhr, lmc = c3.HEADER_K2B3.unpack_from(body, 0)
    off = c3.HEADER_K2B3.size
    b_base = body[off : off + lb]; off += lb
    b_ma = body[off : off + lma]; off += lma
    b_hr = body[off : off + lhr]; off += lhr
    b_mc = body[off : off + lmc]

    def _resign(m: int, fl: int, bb: bytes, bm: bytes, bh: bytes, bmic: bytes, w: int = 512, h: int = 512) -> bytes:
        hd = c3.HEADER_K2B3.pack(c3.MAGIC_K2B3, w, h, m, fl, seed0, len(bb), len(bm), len(bh), len(bmic))
        bd = hd + bb + bm + bh + bmic
        return bd + struct.pack("<I", c3.crc32_u32(bd))

    base_recs = c3.unpack_compact_streams(b_base, 5)
    wrong_arr = np.zeros((128, 512, 3), dtype=np.uint8)
    wrong_arr[0, 0, 0] = 255
    wrong_dim_rgb = c3.encode_jxl_field(wrong_arr, 5.0, True, tmp_path, "wrong_dim")
    bad_base = c3.pack_compact_streams([wrong_dim_rgb] + base_recs[1:])

    corrupted_mc = bytearray(b_mc)
    corrupted_mc[7] ^= 0xFF
    nan_mp = bytes(64) + b"\x00" + np.full(7, np.nan, dtype="<f2").tobytes()
    bad_rb_mp = bytes(64) + b"\x03" + np.ones(7, dtype="<f2").tobytes()

    attacks = [
        sample_pkt[:12],
        sample_pkt[:-2],
        bytes([sample_pkt[0] ^ 0xFF]) + sample_pkt[1:],
        sample_pkt[:-1] + bytes([sample_pkt[-1] ^ 0xFF]),
        _resign(mode0, flags0 | 0x40, b_base, b_ma, b_hr, b_mc),
        _resign(mode0, flags0 & ~0x01, b_base, b_ma, b_hr, b_mc),
        _resign(0, flags0, b_base, b_ma, b_hr, b"extra"),
        _resign(3, 0, b_base, b_ma, b"", b""),
        _resign(mode0, flags0, bad_base, b_ma, b_hr, b_mc),
        _resign(mode0, flags0, b_base, b_ma, b_hr, bytes(corrupted_mc)),
        _resign(1, flags0, b_base, b_ma, b_hr, nan_mp),
        _resign(1, flags0, b_base, b_ma, b_hr, bad_rb_mp),
        _resign(mode0, flags0, b_base, b_ma, b_hr, b_mc, w=256, h=512),
    ]
    for idx_a, atk in enumerate(attacks):
        with pytest.raises(ValueError, match="."):
            c3.decode_k2b3_packet_independent(atk, prior_ctx, tmp_path, f"atk_{idx_a}")


def test_bs3_all_5_slot_roles_oversize_non_square_halo_and_adversarial_tamper(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)

    # 1. ROLE_MR_GREY >1024 non-square (1024x2048x1)
    g_spec = np.clip(120.0 + rng.normal(0.0, 8.0, size=(1024, 2048, 1)), 0, 255).astype(np.uint8)
    pkt_g, led_g = c3.encode_bs3_multimodal_slot_packet(
        g_spec, None, None, c3.ROLE_MR_GREY, tmp_path, "mr_g", d_direct=4.0, d_meso=6.0, d_stat=2.5
    )
    dir_g, _ = c3.encode_bs3_direct_slot_packet(g_spec, None, c3.ROLE_MR_GREY, 4.0, tmp_path, "mr_g_d")
    assert len(pkt_g) <= len(dir_g) and led_g["mode"] == 2
    ctx_g = c3.DecodedBs3SlotContext(pkt_g, tmp_path, "mr_g_dec")
    assert ctx_g.decode_full_slot_dict()["spec"].shape == (1024, 2048, 3)

    # 2. ROLE_MR_RGB (512x512x3) + gloss aux AND ROLE_MR_ORM (512x512x2)
    mr_rgb = np.clip(90.0 + rng.normal(0.0, 7.0, size=(512, 512, 3)), 0, 255).astype(np.uint8)
    mr_gl = np.clip(150.0 + rng.normal(0.0, 5.0, size=(512, 512)), 0, 255).astype(np.uint8)
    pkt_rgb, _ = c3.encode_bs3_multimodal_slot_packet(
        mr_rgb, mr_gl, None, c3.ROLE_MR_RGB, tmp_path, "mr_rgb", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    d_rgb = c3.DecodedBs3SlotContext(pkt_rgb, tmp_path, "mr_rgb_d").decode_full_slot_dict()
    assert d_rgb["spec"].shape == (512, 512, 3) and d_rgb["spec_gloss"].shape == (512, 512)

    mr_orm = np.clip(128.0 + rng.normal(0.0, 7.0, size=(512, 512, 2)), 0, 255).astype(np.uint8)
    pkt_orm, _ = c3.encode_bs3_multimodal_slot_packet(
        mr_orm, None, None, c3.ROLE_MR_ORM, tmp_path, "mr_orm", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    d_orm = c3.DecodedBs3SlotContext(pkt_orm, tmp_path, "mr_orm_d").decode_full_slot_dict()
    assert d_orm["orm_rough"].shape == (512, 512) and d_orm["orm_metal"].shape == (512, 512)

    # 3. Stationary ROLE_NM (512x512) with live Gloss aux + 4 x 288x288 exact 0.0 Halo verification
    nm = np.clip(128.0 + rng.normal(0.0, 11.0, size=(512, 512, 2)), 20, 235).astype(np.uint8)
    gloss = np.clip(140.0 + rng.normal(0.0, 6.0, size=(512, 512)), 0, 255).astype(np.uint8)
    pkt_nm, led_nm = c3.encode_bs3_multimodal_slot_packet(
        nm, gloss, None, c3.ROLE_NM, tmp_path, "nm_s", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    assert led_nm["mode"] == 2
    ctx_nm = c3.DecodedBs3SlotContext(pkt_nm, tmp_path, "nm_dec")
    macros_nm = []
    for ox, oy in c3.MACRO_ORIGINS_512:
        p_m, a_m = ctx_nm.eval_window_u8(ox - 16, oy - 16, 288, 288)
        assert a_m is not None
        macros_nm.append(np.concatenate([p_m, a_m[..., None]], axis=-1))
    _, halo_nm = c3.verify_and_stitch_4macro288(macros_nm)
    assert halo_nm["passed"] and halo_nm["max_full32_halo_abs_diff"] == 0.0

    # 4. Structured >=1024 ROLE_NM (deterministic 3D bevel relief) MUST route to mode=3 Direct-JXL!
    nm_1k = np.clip(128.0 + rng.normal(0.0, 6.0, size=(1024, 1024, 2)), 20, 235).astype(np.uint8)
    for y_line in range(128, 1024, 180):
        nm_1k[y_line : y_line + 12, :, 1] = 25
    _, led_nm_1k = c3.encode_bs3_multimodal_slot_packet(
        nm_1k, None, None, c3.ROLE_NM, tmp_path, "nm_1k", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    assert led_nm_1k["mode"] == 3 and "normal_relief" in led_nm_1k["reason"]

    # 5. Paired cutout alpha propagation onto ROLE_NM
    cut_a = np.full((512, 512), 255, dtype=np.uint8)
    cut_a[:200, :200] = 0
    _, led_nm_cut = c3.encode_bs3_multimodal_slot_packet(
        nm, gloss, cut_a, c3.ROLE_NM, tmp_path, "nm_cut", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    assert led_nm_cut["mode"] == 3 and "cutout" in led_nm_cut["reason"]

    # 6. Tiny 32x32 texture & exact constant texture
    tiny = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pkt_tiny, led_tiny = c3.encode_bs3_multimodal_slot_packet(
        tiny, None, None, c3.ROLE_BC, tmp_path, "tiny", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    assert led_tiny["mode"] == 3
    assert c3.DecodedBs3SlotContext(pkt_tiny, tmp_path, "tiny_d").decode_full_slot_dict()["diff"].shape == (32, 32, 3)

    const_rgb = np.full((512, 512, 3), 77, dtype=np.uint8)
    pkt_c, _ = c3.encode_bs3_multimodal_slot_packet(
        const_rgb, None, None, c3.ROLE_BC, tmp_path, "const", d_direct=3.5, d_meso=5.5, d_stat=2.5
    )
    assert len(pkt_c) < 60
    assert np.all(c3.DecodedBs3SlotContext(pkt_c, tmp_path, "const_d").decode_full_slot_dict()["diff"] == 77)

    # 7. Adversarial valid-outer-CRC tamper rejection directly on `.oegbs3` (`DecodedBs3SlotContext`)!
    body_nm = pkt_nm[:-4]
    _, W0, H0, rc0, md0, fl0, rsv0, sd0, lb0, lah0, lmc0 = c3.HEADER_BS3.unpack_from(body_nm, 0)
    off0 = c3.HEADER_BS3.size
    bb0 = body_nm[off0 : off0 + lb0]; off0 += lb0
    bah0 = body_nm[off0 : off0 + lah0]; off0 += lah0
    bmc0 = body_nm[off0 : off0 + lmc0]

    def _resign_bs3(w: int, h: int, rc: int, md: int, fl: int, rsv: int, bb: bytes, bah: bytes, bmc: bytes) -> bytes:
        hd = c3.HEADER_BS3.pack(c3.MAGIC_BS3, w, h, rc, md, fl, rsv, sd0, len(bb), len(bah), len(bmc))
        bd = hd + bb + bah + bmc
        return bd + struct.pack("<I", c3.crc32_u32(bd))

    const_base_1 = c3.pack_compact_streams([(2, b"\x10\x20\x30")])
    bad_bmc = bytearray(bmc0)
    bad_bmc[0] |= 0x80  # reserved micro bit

    bs3_attacks = [
        pkt_nm[:15],
        pkt_nm[:-1] + bytes([pkt_nm[-1] ^ 0xFF]),
        _resign_bs3(65535, 65535, c3.ROLE_BC, 3, 0, 0, const_base_1, b"", b""),  # 12.8 GB OOM header bomb!
        _resign_bs3(0, 512, rc0, md0, fl0, 0, bb0, bah0, bmc0),
        _resign_bs3(W0, H0, 99, md0, fl0, 0, bb0, bah0, bmc0),
        _resign_bs3(W0, H0, rc0, 1, fl0, 0, bb0, bah0, bmc0),
        _resign_bs3(W0, H0, rc0, md0, fl0 | 0x20, 0, bb0, bah0, bmc0),
        _resign_bs3(W0, H0, rc0, md0, fl0, 1, bb0, bah0, bmc0),
        _resign_bs3(W0, H0, c3.ROLE_BC, md0, fl0 | 0x0C, 0, bb0, bah0, bmc0),    # synth_aux forbidden on ROLE_BC!
        _resign_bs3(W0, H0, rc0, md0, (fl0 & ~0x01) | 0x02, 0, bb0, bah0, bmc0), # hair without struct!
        _resign_bs3(W0, H0, rc0, 0, fl0, 0, bb0, bah0, b"extra"),
        _resign_bs3(W0, H0, rc0, md0, fl0, 0, bb0, bah0, bytes(bad_bmc)),
    ]
    for idx_b, batk in enumerate(bs3_attacks):
        with pytest.raises(ValueError, match="."):
            c3.DecodedBs3SlotContext(batk, tmp_path, f"bs3_atk_{idx_b}")

    # 8. `.oegidx` roundtrip & tamper rejection
    idx_blob = c3.pack_bistro_slot_index([(29, 0, len(pkt_nm), c3.crc32_u32(pkt_nm)), (11, len(pkt_nm), len(pkt_c), c3.crc32_u32(pkt_c))])
    parsed = c3.unpack_bistro_slot_index(idx_blob)
    assert [e["im_id"] for e in parsed] == [11, 29]
    with pytest.raises(ValueError):
        c3.unpack_bistro_slot_index(idx_blob[:-1] + bytes([idx_blob[-1] ^ 1]))
    bad_idx_raw = c3.HEADER_BIDX.pack(c3.MAGIC_BIDX, 1, 2) + c3.ENTRY_BIDX.pack(5, 0, 10, 1) + c3.ENTRY_BIDX.pack(5, 10, 10, 1)
    with pytest.raises(ValueError):
        c3.unpack_bistro_slot_index(bad_idx_raw + struct.pack("<I", c3.crc32_u32(bad_idx_raw)))


def test_real_campaign_packets_and_whole_scene_bistro_ledgers() -> None:
    import json

    report_dir = REPO_ROOT / "artifacts/gate_reports/step1_purified_bistro_20261227"
    dec_path = report_dir / "final_decision.json"
    assert dec_path.is_file(), "Expected Step-1 final_decision.json"
    dec = json.loads(dec_path.read_text("utf-8"))

    pa = dec["part_a_nref1_k2b3"]
    assert pa["aggregate_primary_5_k2b2_materials"]["router_non_inferior_rswd_count"] == "5/5"
    assert pa["aggregate_all_8_nref1_materials"]["router_non_inferior_rswd_count"] == "8/8"
    assert pa["materials"]["Tiles089"]["paid_candidates"]["b3_router"]["ledger"]["bpp"] <= 0.35
    for aid, m_data in pa["materials"].items():
        for cname, c_info in m_data["paid_candidates"].items():
            pk_file = REPO_ROOT / c_info["packet_path"]
            raw = pk_file.read_bytes()
            assert len(raw) == c_info["ledger"]["total_bytes"]
            assert c3.sha256_bytes(raw) == c_info["packet_sha256"]
            led = c_info["ledger"]
            assert (
                led["framing_header_index_crc_bytes"]
                + led["meso_or_direct_base_bytes"]
                + led["ma_bytes"]
                + led["hairline_bytes"]
                + led["micro_bytes"]
                == len(raw)
            )
        assert (REPO_ROOT / m_data["contact_sheet"]).is_file()

    pb = dec["part_b_bistro_whole_scene_k1sg2"]
    bistro_dir = PROBE_DIR / "bistro_slots"
    bsg_bytes = (REPO_ROOT / "artifacts/tmp_probes/bistro_slot_sg2mr_20261226/bistro_254_material_bindings.oegbsg").stat().st_size
    assert bsg_bytes == 15241

    sizes_by_cfg: dict[str, dict[int, int]] = {}
    for cfg in ("direct_hq", "mm_hq", "direct_target", "mm_target"):
        idx_p = bistro_dir / f"bistro_{cfg}.oegidx"
        idx_raw = idx_p.read_bytes()
        entries = c3.unpack_bistro_slot_index(idx_raw)
        assert len(entries) == 329
        running_off = 0
        sizes_by_cfg[cfg] = {}
        for ent in entries:
            im_id = ent["im_id"]
            p_file = bistro_dir / cfg / f"im_{im_id:03d}.oegbs3"
            p_raw = p_file.read_bytes()
            assert ent["offset"] == running_off
            assert ent["length"] == len(p_raw)
            assert ent["crc32"] == c3.crc32_u32(p_raw)
            running_off += len(p_raw)
            sizes_by_cfg[cfg][im_id] = len(p_raw)
        cfg_led = pb["whole_scene_configurations"][cfg]
        assert cfg_led["B_slot_packets_total_bytes"] == running_off
        assert cfg_led["B_total_bytes"] == bsg_bytes + len(idx_raw) + running_off

    for im_id in sizes_by_cfg["direct_hq"]:
        assert sizes_by_cfg["mm_hq"][im_id] <= sizes_by_cfg["direct_hq"][im_id]
        assert sizes_by_cfg["mm_target"][im_id] <= sizes_by_cfg["direct_target"][im_id]
