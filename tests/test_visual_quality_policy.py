"""Policy regressions only: no simulated images claim material quality."""
from __future__ import annotations
import pytest
from oegproc.judge.visual_quality import assess_quality

LEGACY_BAD = {"all_gates_passed": False, "veto_reasons": ["G1_LOCK_FLIP", "G3_LEAN_MEAN_SLOPE"]}
SUPPLEMENTARY_BAD = {"all_diagnostics_passed": False, "veto_reasons": ["DIAG_O2_SLOPE_MEAN_JUMP_P95"]}
LEGACY_GOOD = {"all_gates_passed": True, "veto_reasons": []}
SUPPLEMENTARY_GOOD = {"all_diagnostics_passed": True, "veto_reasons": []}


def test_reviewed_visual_equivalence_not_vetoed_by_legacy_phase_sensitive_scores():
    # Independent assessor's equivalent-phase verdict, not a claim that
    # a synthetic image or actual research candidate passed a visual test.
    result = assess_quality(
        legacy_judge=LEGACY_BAD, legacy_supplementary=SUPPLEMENTARY_BAD,
        visual_review={"verdict": "EQUIVALENT", "scope": "reviewed paired views",
                       "evidence": ["reviewed full A/B comparison"]},
        halo_exact=True, hardware_exact=True,
    )
    assert result["visual"]["verdict"] == "EQUIVALENT"
    assert not result["legacy_diagnostics"]["judge_passed_under_old_contract"]
    assert result["legacy_diagnostics"]["diagnostic_only"]
    assert result["engineering"]["halo_reconstruction_consistency"] == "PASS"
    assert result["product_certification"] == "NOT_CERTIFIED"


def test_legacy_pass_does_not_approve_unreviewed_or_visibly_wrong_candidate():
    arguments = dict(legacy_judge=LEGACY_GOOD, legacy_supplementary=SUPPLEMENTARY_GOOD)
    result = assess_quality(**arguments)
    assert result["visual"]["verdict"] == "NOT_REVIEWED"
    assert result["engineering"]["halo_reconstruction_consistency"] == "NOT_MEASURED"
    rejected = assess_quality(
        **arguments, visual_review={"verdict": "VISIBLE_DEGRADATION",
        "scope": "normal light", "evidence": ["paired image visible structural defect"]})
    assert rejected["visual"]["verdict"] == "VISIBLE_DEGRADATION"


def test_engineering_failure_remains_independent_of_visual_observation():
    result = assess_quality(
        legacy_judge=LEGACY_GOOD, legacy_supplementary=SUPPLEMENTARY_GOOD,
        visual_review={"verdict": "EQUIVALENT", "scope": "observed view",
                       "evidence": ["paired visual comparison"]},
        halo_exact=False, hardware_exact=False,
    )
    assert result["visual"]["verdict"] == "EQUIVALENT"
    assert result["engineering"]["halo_reconstruction_consistency"] == "FAIL"
    assert result["engineering"]["same_bc_bytes_hardware_software_consistency"] == "FAIL"
    assert result["product_certification"] == "NOT_CERTIFIED"


def test_no_review_without_scope_and_evidence():
    with pytest.raises(ValueError):
        assess_quality(legacy_judge=LEGACY_GOOD, legacy_supplementary=SUPPLEMENTARY_GOOD,
                       visual_review={"verdict": "EQUIVALENT"})


def test_legacy_stage_execution_requires_explicit_opt_in(monkeypatch):
    import sys
    from scripts import run_stage_gates
    monkeypatch.setattr(sys, "argv", ["run_stage_gates.py", "--stage", "step3"])
    monkeypatch.setattr(run_stage_gates, "run_single_stage",
                        lambda stage: pytest.fail("legacy suite launched"))
    with pytest.raises(SystemExit) as exc:
        run_stage_gates.main()
    assert exc.value.code == 2


def test_actual_gate2_report_keeps_legacy_findings_out_of_visual_verdict(monkeypatch):
    import numpy as np
    import oegproc.judge as old_judge
    from scripts import run_gate2_p0
    monkeypatch.setattr(old_judge, "evaluate_svbrdf_judge_v3",
                        lambda *args, **kwargs: LEGACY_BAD)
    monkeypatch.setattr(old_judge, "evaluate_supplementary_diagnostics",
                        lambda *args, **kwargs: SUPPLEMENTARY_BAD)
    pixels = np.full((32, 32, 9), 0.5, dtype=np.float32)
    maps = run_gate2_p0.maps_from_float(pixels)
    record = run_gate2_p0.evaluate(
        {"maps": maps, "active": np.ones((32, 32), dtype=bool),
         "pairs": None, "mirror": None}, maps,
        visual_review={"verdict": "EQUIVALENT", "scope": "paired view",
                       "evidence": ["observed comparison reference"]},
    )
    assert "all_quality_gates_passed" not in record
    assert record["legacy_quality_gates_passed"] is False
    assert record["quality"]["visual"]["verdict"] == "EQUIVALENT"
    assert record["quality"]["product_certification"] == "NOT_CERTIFIED"


def test_real_visual_review_does_not_require_running_legacy_numeric_metrics():
    result = assess_quality(
        visual_review={"verdict": "EQUIVALENT", "scope": "actual reviewed normal views",
                       "evidence": ["full native A/B reference"]},
        halo_exact=True,
    )
    assert result["visual"]["verdict"] == "EQUIVALENT"
    assert result["legacy_diagnostics"]["judge_run"] is False
    assert result["legacy_diagnostics"]["supplementary_run"] is False
    assert result["legacy_diagnostics"]["judge_passed_under_old_contract"] is None
    assert result["product_certification"] == "NOT_CERTIFIED"
