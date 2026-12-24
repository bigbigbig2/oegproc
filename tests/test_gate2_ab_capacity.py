"""Gate 2 Group A/B dual parity, C++20 ABI safety, and 0-byte BC7/BC5 Halo tests."""

from __future__ import annotations

import math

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
