"""Fast analytical and diagnostic tests; no real fixtures, training or GPU."""
import numpy as np
import pytest

from scripts.run_gate2_p0 import regional_masks, region_diagnostics, maps_from_float

def test_regions_partition_macroblocks_and_report_expected_coverage():
    masks = regional_masks((512, 512))
    total = np.stack(list(masks.values())).sum(0)
    assert np.all(total == 1)
    assert masks["interior"].sum() == 4 * 192 * 192
    fully_replaced = masks["edge_shared"] | masks["corner_shared"] | masks["corner_shared_transition"]
    assert fully_replaced.sum() == 4 * (256**2 - 224**2)

def test_region_diagnostic_localizes_shared_corner_errors():
    src = np.full((256, 256, 9), .5, dtype=np.float32)
    dst = src.copy()
    masks = regional_masks(src.shape[:2])
    dst[..., 7][masks["corner_shared"]] = .8
    rep = region_diagnostics(maps_from_float(src), maps_from_float(dst), np.ones((256,256), bool))
    assert rep["corner_shared"]["metal_mae"] == pytest.approx(.3)
    assert all(row["metal_mae"] == 0 for key, row in rep.items() if key != "corner_shared")

def test_physical_units_torch_analytical_and_gradient():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from oegproc.codec.gate2_ab_fitter import _add_linear_rgb_detail_torch, _add_prior_to_height_slope_torch
    base = torch.tensor([0., .2, .5, 1.], dtype=torch.float32)
    delta = torch.tensor([0., .05, -.03, .1], dtype=torch.float32, requires_grad=True)
    out = _add_linear_rgb_detail_torch(base, delta)
    def expected(s, d):
        q = s / 12.92 if s <= .04045 else ((s+.055)/1.055)**2.4
        q = min(1., max(0., q+d))
        return 12.92*q if q <= .0031308 else 1.055*q**(1/2.4)-.055
    np.testing.assert_allclose(out.detach().numpy(), [expected(s,d) for s,d in zip(base.tolist(),delta.tolist())],
                               rtol=0, atol=2e-6)
    out.sum().backward()
    assert torch.isfinite(delta.grad).all()
    p = torch.tensor([-.3, 0., .1])
    h = _add_prior_to_height_slope_torch(torch.zeros_like(p), torch.ones_like(p), p, torch.zeros_like(p))
    assert torch.equal(h, -p)

def test_gpu_lock_nested_same_thread_retains_owner(tmp_path):
    from oegproc.bc_tail.webgpu_bc import gpu_lock
    p = tmp_path / "gpu-lock.json"
    with gpu_lock("outer", lock_path=p):
        before = p.read_bytes()
        with gpu_lock("inner", lock_path=p, timeout_sec=.2):
            assert p.read_bytes() == before
        assert p.read_bytes() == before
    assert not p.exists()

def test_a_four_controls_are_distinct_and_preserve_source(monkeypatch):
    import scripts.run_gate2_p0 as runner
    raw = np.zeros((2, 2, 9), dtype=np.uint8)
    raw[..., 7] = [[0, 5], [6, 255]]
    base = raw.copy()
    bc_inputs = []
    def fake_bc(pixels, label):
        bc_inputs.append((label, pixels.copy()))
        return {"maps": runner.maps_from_float(pixels.astype(np.float32) / 255.)}
    def fake_eval(fx, maps, bc=None):
        return {"metal": maps["metal"].copy(), "uses_bc": bc is not None}
    # This is only a control-input wiring test: no fake hardware receipt or gate.
    monkeypatch.setattr(runner, "a_baseline_bc", fake_bc)
    monkeypatch.setattr(runner, "evaluate", fake_eval)
    result = dict(runner.iter_a({"raw_u8": raw, "maps": runner.maps_from_float(raw.astype(np.float32) / 255.)}))
    assert tuple(result) == ("A0_raw_self", "A1_prep_only", "A2_raw_bc", "A3_prep_bc")
    np.testing.assert_array_equal(bc_inputs[0][1], base)
    np.testing.assert_array_equal(bc_inputs[1][1][..., 7], [[0,0],[6,255]])
    np.testing.assert_array_equal(raw, base)
    np.testing.assert_array_equal(result["A0_raw_self"]["metal"], result["A2_raw_bc"]["metal"])
    np.testing.assert_array_equal(result["A1_prep_only"]["metal"], result["A3_prep_bc"]["metal"])
    assert result["A2_raw_bc"]["uses_bc"] and result["A3_prep_bc"]["uses_bc"]
