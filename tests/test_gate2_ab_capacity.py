"""Gate 2 Group A/B dual parity, C++20 ABI safety, and 0-byte BC7/BC5 Halo tests."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from oegproc import paths
from oegproc.bc_tail.webgpu_bc import (
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
)
from oegproc.codec.gate2_ab_fitter import (
    DEFAULT_GATE2_FIT_CONFIG,
    ExactSealedBc7Bc5Surrogate,
    Gate2Window512Model,
    encode_macro288_sheets_through_sealed_bc,
    extract_window512_macro288_sheets,
    preprocess_svbrdf_raw9_u8,
)
from oegproc.data.v4_fixtures import load_v4_fixture
from oegproc.judge import audit_macro288_halo_consistency
from oegproc.material import MicroPriorV2, eval_macroblock_b_f32_grid


@pytest.fixture(scope="module")
def micro_prior_v2() -> MicroPriorV2:
    bundle = (paths.STATIC_BUNDLES_DIR / "matsynth_micro_v2.oegprior").read_bytes()
    return MicroPriorV2(bundle)


def test_cpp20_golden_macroblock_synthesizer_bounds_and_malicious_inputs(
    micro_prior_v2: MicroPriorV2,
) -> None:
    fx = load_v4_fixture("WetFloorSign_01_0")
    prep_u8 = preprocess_svbrdf_raw9_u8(fx["raw_u8"])
    device = torch.device("cpu")
    model = Gate2Window512Model(
        prep_u8,
        fx["active"],
        micro_prior_v2,
        cfg=DEFAULT_GATE2_FIT_CONFIG,
        device=device,
    )
    blk = model.blocks[0]
    base_param = blk.export_cpp_param(model.material_base, model.halo_s3)

    # Valid evaluation succeeds and stays strictly in [0, 1]
    out_ok = eval_macroblock_b_f32_grid(base_param, blk.s0_stream, micro_prior_v2)
    assert out_ok.shape == (288, 288, 9)
    assert float(out_ok.min()) >= 0.0 and float(out_ok.max()) <= 1.0

    # 1. NaN scalar parameter must be deterministically rejected
    bad_nan = blk.export_cpp_param(model.material_base, model.halo_s3)
    bad_nan.header_dc[0] = float("nan")
    with pytest.raises(ValueError):
        eval_macroblock_b_f32_grid(bad_nan, blk.s0_stream, micro_prior_v2)

    # 2. Out-of-support Phasor16 radius (> 8.0 px) must be rejected
    bad_rad = blk.export_cpp_param(model.material_base, model.halo_s3)
    bad_rad.phasor_radius[0] = 8.5
    with pytest.raises(ValueError):
        eval_macroblock_b_f32_grid(bad_rad, blk.s0_stream, micro_prior_v2)

    # 3. Degenerate S0 bevel width (< 0.20 px) must be rejected
    bad_s0 = blk.export_cpp_param(model.material_base, model.halo_s3)
    bad_s0.s0_meta[7] = 0.05
    with pytest.raises(ValueError):
        eval_macroblock_b_f32_grid(bad_s0, blk.s0_stream, micro_prior_v2)

    # 4. Oversized S0 stream (> 320 B quota) must be rejected
    with pytest.raises(ValueError):
        eval_macroblock_b_f32_grid(base_param, b"\x00" * 324, micro_prior_v2)


def test_pytorch_vs_cpp20_golden_synthesizer_pointwise_parity_and_halo(
    micro_prior_v2: MicroPriorV2,
) -> None:
    fx = load_v4_fixture("WetFloorSign_01_0")
    prep_u8 = preprocess_svbrdf_raw9_u8(fx["raw_u8"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Gate2Window512Model(
        prep_u8,
        fx["active"],
        micro_prior_v2,
        cfg=DEFAULT_GATE2_FIT_CONFIG,
        device=device,
    )

    # Verify nominal <= 2,048 B quota on all 4 macroblocks
    ledgers = [b.quota_ledger() for b in model.blocks]
    assert all(q["within_2048_budget"] and q["total_nominal_bytes"] <= 2048 for q in ledgers)

    # Perturb every learnable parameter simultaneously so all S0+S1+S2+S3 branches fire
    gen = torch.Generator(device=device)
    gen.manual_seed(20261224)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=gen, device=device, dtype=p.dtype) * 0.12)

    cpp_sheets, max_diff = model.eval_golden_cpp_sheets_and_verify_parity()
    assert max_diff <= 2.0e-6

    # Verify 0-byte post-BC Halo consistency across all 4 macroblock seams on real WebGPU silicon
    bc_out = encode_macro288_sheets_through_sealed_bc(cpp_sheets, tag_prefix="test_g2_halo")
    assert bc_out["max_hw_vs_sw_decode_diff"] <= 2.0e-6
    bc_blocks = bc_out["bc_blocks"]
    for ia, ib, step_yx in ((0, 1, (0, 256)), (2, 3, (0, 256)), (0, 2, (256, 0)), (1, 3, (256, 0))):
        rep = audit_macro288_halo_consistency(pages_a=bc_blocks[ia], pages_b=bc_blocks[ib], step_yx=step_yx)
        assert rep["passed"] is True
        assert rep["mismatched_elements"] == 0


def test_native_order_micro_prior_categorical_boundary(micro_prior_v2: MicroPriorV2) -> None:
    """Actual frozen prior, actual native grid. A 1-ULP CDF mismatch formerly caused 0.29 error."""
    from oegproc.codec.gate2_ab_fitter import DifferentiableMicroPriorV2Sheet
    latent = bytes.fromhex(
        "f635222e23ed18dc4628cbe11300393b8c1761ed6737718efaf631e8635cc80e5"
        "fbe9febf9dabafb3519445b79c6c98a82be66bfe56c90a21cf4e95d5037ea89"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = torch.tensor(np.frombuffer(latent, dtype=np.int8).astype(np.float32) * np.float32(1.0/127.0),
                     device=device, requires_grad=True)
    model = DifferentiableMicroPriorV2Sheet(micro_prior_v2, seed=19019, rough_bin=1,
                                             origin=(0, 0), device=device)
    synth = model(z)
    native = micro_prior_v2.eval_grid(latent, 19019, 1, (0, 0))
    # Raw slope is unbounded (here >20), so use a float32-scale error bound
    # just for this intermediate; the [0,1] Group B gate remains abs 2e-6.
    actual = synth.detach().cpu().numpy()
    np.testing.assert_allclose(actual, native, rtol=1e-6, atol=2e-6)
    def project(raw):
        from oegproc.codec.gate2_ab_fitter import _add_linear_rgb_detail_torch
        d = torch.tensor(raw)
        rgb = _add_linear_rgb_detail_torch(torch.full_like(d[..., :3], .5), d[..., :3])
        xy = d[..., 3:5]
        normal = 0.5 + 0.5*torch.clamp(xy*torch.rsqrt(1 + xy.square().sum(-1, keepdim=True)), -.98, .98)
        return torch.cat([rgb, normal, (d[..., 5:] + .5).clamp(0,1)], dim=-1).numpy()
    np.testing.assert_allclose(project(actual), project(native), rtol=0, atol=2e-6)
    synth.square().mean().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_shared_s3_trained_prior_cpp_webgpu_parity(micro_prior_v2: MicroPriorV2) -> None:
    fx = load_v4_fixture("denim_fabric")
    prep_u8 = preprocess_svbrdf_raw9_u8(fx["raw_u8"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = replace(DEFAULT_GATE2_FIT_CONFIG, enable_s3_shared_micro=True)
    model = Gate2Window512Model(prep_u8, fx["active"], micro_prior_v2, cfg=cfg, device=device)
    assert model.halo_s3.shared_micro_tree_count > 0
    assert np.any(model.halo_s3.shared_micro_latent != 0)
    assert all(b.quota_ledger()["within_2048_budget"] for b in model.blocks)
    assert all(b.quota_ledger()["s3_shared_micro_bytes"] == 64 for b in model.blocks)
    cpp_sheets, max_diff = model.eval_golden_cpp_sheets_and_verify_parity()
    assert max_diff <= 2.0e-6
    assert float(np.std(cpp_sheets[0][116:144, 256:272, 0])) > 0.0
    bc_out = encode_macro288_sheets_through_sealed_bc(cpp_sheets, tag_prefix="test_g2_shared_micro")
    assert bc_out["max_hw_vs_sw_decode_diff"] <= 2.0e-6
    for ia, ib, step_yx in ((0, 1, (0, 256)), (2, 3, (0, 256)), (0, 2, (256, 0)),
                            (1, 3, (256, 0)), (0, 3, (256, 256))):
        rep = audit_macro288_halo_consistency(
            pages_a=bc_out["bc_blocks"][ia], pages_b=bc_out["bc_blocks"][ib], step_yx=step_yx)
        assert rep["passed"] and rep["mismatched_elements"] == 0


def test_native_s0_candidate_search_actual_support_and_parity(micro_prior_v2: MicroPriorV2) -> None:
    fx = load_v4_fixture("WetFloorSign_01_0")
    # Test once on frozen real data, not a synthetic contour proxy.
    cfg = replace(DEFAULT_GATE2_FIT_CONFIG, enable_s0_native_search=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Gate2Window512Model(fx["raw_u8"], fx["active"], micro_prior_v2, cfg=cfg, device=device)
    for blk in model.blocks:
        q = blk.quota_ledger()
        assert q["within_2048_budget"] and q["s0_stream_bytes"] <= 320
        assert blk.s0_info["support_rank"] >= blk.s0_info["baseline_support_rank"]
    assert any(blk.s0_info["support_rank"] > blk.s0_info["baseline_support_rank"] for blk in model.blocks)
    sheets, max_diff = model.eval_golden_cpp_sheets_and_verify_parity()
    assert max_diff <= 2e-6
    bc_out = encode_macro288_sheets_through_sealed_bc(sheets, tag_prefix="test_g2_s0_native_search")
    assert bc_out["max_hw_vs_sw_decode_diff"] <= 2e-6
    for ia, ib, step_yx in ((0,1,(0,256)),(2,3,(0,256)),(0,2,(256,0)),(1,3,(256,0)),(0,3,(256,256))):
        report = audit_macro288_halo_consistency(pages_a=bc_out["bc_blocks"][ia], pages_b=bc_out["bc_blocks"][ib], step_yx=step_yx)
        assert report["passed"] and report["mismatched_elements"] == 0


def test_sealed_bc7_bc5_surrogate_webgpu_silicon_parity() -> None:
    fx = load_v4_fixture("WetFloorSign_01_0")
    prep_u8 = preprocess_svbrdf_raw9_u8(fx["raw_u8"])
    sh0 = extract_window512_macro288_sheets(prep_u8)[0]
    pg_u8 = slice_macro288_to_quadrant_pages(sh0)

    hw_rep = run_webgpu_bc_tail_batch([{"name": "wfs_b0", "pages_u8": pg_u8}], measure_timing=False)
    hw_dec = hw_rep["items"][0]["hw_decoded"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sur = ExactSealedBc7Bc5Surrogate(device=device)
    in_t = torch.tensor(pg_u8.astype(np.float32) / 255.0, dtype=torch.float32, device=device, requires_grad=True)
    out_t = sur(in_t)
    loss = torch.mean((out_t - 0.25) ** 2)
    loss.backward()

    assert in_t.grad is not None
    assert bool(torch.isfinite(in_t.grad).all().item())
    assert float(in_t.grad.abs().sum().item()) > 0.0

    sur_dec = out_t.detach().cpu().numpy()
    abs_err = np.abs(sur_dec - hw_dec)
    assert float(np.mean(abs_err)) <= 2.0e-5
    # BC5 normal channels (3, 4) and BC7 Aux channel (8) must match hardware 0-ULP
    assert float(np.max(abs_err[..., 3:5])) <= 1.0e-6
    assert float(np.max(abs_err[..., 8])) <= 1.0e-6
