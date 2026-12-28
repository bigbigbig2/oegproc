"""Independent visual review and legacy diagnostics are separate.
No image algorithm, numerical acceptance threshold, or product certificate.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
from typing import Any

_VISUAL_VERDICTS = frozenset({"EQUIVALENT", "VISIBLE_DEGRADATION", "INCONCLUSIVE"})


def assess_quality(
    *,
    legacy_judge: Mapping[str, Any] | None = None,
    legacy_supplementary: Mapping[str, Any] | None = None,
    visual_review: Mapping[str, Any] | None = None,
    dists_measurements: Sequence[Mapping[str, Any]] | None = None,
    halo_exact: bool | None = None,
    hardware_exact: bool | None = None,
) -> dict[str, Any]:
    """Record a scoped observed visual conclusion, never infer it from scores.

    Engineering consistency compares the same reconstruction, not equality
    to the source. Missing review/checks remain explicitly unmeasured.
    """
    if visual_review is None:
        visual = {"verdict": "NOT_REVIEWED", "scope": None, "evidence": []}
    else:
        verdict = visual_review.get("verdict")
        scope = visual_review.get("scope")
        evidence = visual_review.get("evidence")
        if verdict not in _VISUAL_VERDICTS:
            raise ValueError("Invalid visual review verdict")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("Visual review needs its observed scope")
        if not isinstance(evidence, (tuple, list)) or not evidence or not all(
            isinstance(item, str) and item.strip() for item in evidence
        ):
            raise ValueError("Visual review needs actual comparison evidence references")
        visual = {"verdict": verdict, "scope": scope, "evidence": list(evidence)}

    def exact_status(value: bool | None) -> str:
        if value is None:
            return "NOT_MEASURED"
        if value is True:
            return "PASS"
        if value is False:
            return "FAIL"
        raise TypeError("Exact consistency status must be bool or None")

    # One primary metric, only measured results from paired rendered observations.
    # A numeric perceptual score is NOT an independently observed human verdict.
    measurements = []
    for item in dists_measurements or ():
        if item.get("metric") != "DISTS" or item.get("status") != "MEASURED":
            raise ValueError("Expected an actual DISTS measurement")
        score = item.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("Expected a finite DISTS score")
        if not item.get("view") or not item.get("display_scale") or not item.get("size_wh"):
            raise ValueError("DISTS needs view, actual scale and dimensions")
        if item.get("mode") not in {"WHOLE_IMAGE", "TILE_AREA_WEIGHTED_DISTS"}:
            raise ValueError("DISTS must declare whole or tiled measurement mode")
        measurements.append(dict(item))

    # Legacy diagnostics are optional: they are not a mandatory research run.
    judge = legacy_judge if legacy_judge is not None else {}
    supplementary = legacy_supplementary if legacy_supplementary is not None else {}
    return {
        "policy": "rendered_visual_equivalence_v1",
        "visual": visual,
        "primary_perceptual_metric": {
            "name": "DISTS", "status": "MEASURED" if measurements else "NOT_MEASURED",
            "measurements": measurements, "threshold": None,
            "human_verdict_inferred": False,
        },
        "legacy_diagnostics": {
            "diagnostic_only": True,
            "judge_run": legacy_judge is not None,
            "supplementary_run": legacy_supplementary is not None,
            "judge_passed_under_old_contract": judge.get("all_gates_passed"),
            "judge_findings": list(judge.get("veto_reasons", ())),
            "supplementary_passed_under_old_contract": supplementary.get("all_diagnostics_passed"),
            "supplementary_findings": list(supplementary.get("veto_reasons", ())),
        },
        "engineering": {
            "halo_reconstruction_consistency": exact_status(halo_exact),
            "same_bc_bytes_hardware_software_consistency": exact_status(hardware_exact),
        },
        "product_certification": "NOT_CERTIFIED",
    }
