"""Sealed Judge V3 & Supplementary Blind-Spot Diagnostics (`oegproc.judge`)."""
from __future__ import annotations

from oegproc.judge.diagnostics import (
    DEFAULT_DIAGNOSTIC_THRESHOLDS,
    RAW_MACRO288_BC_BYTES,
    DiagnosticThresholds,
    audit_deduplicated_g5_seams,
    audit_macro288_halo_consistency,
    audit_o2_reflected_seams,
    evaluate_supplementary_diagnostics,
    extract_quadrant_pages_from_macro288,
)
from oegproc.judge.judge_v3 import (
    DEFAULT_V3_THRESHOLDS,
    JudgeV3Thresholds,
    evaluate_3d_uv_seam_continuity,
    evaluate_svbrdf_judge_v3,
    extract_phase_lock_mask,
)

try:
    from oegproc.judge.judge_v3 import DifferentiableJudgeV3Loss
except ImportError:  # pragma: no cover - PyTorch-free runtime environment
    DifferentiableJudgeV3Loss = None  # type: ignore[assignment]

__all__ = [
    "DEFAULT_DIAGNOSTIC_THRESHOLDS",
    "DEFAULT_V3_THRESHOLDS",
    "DifferentiableJudgeV3Loss",
    "DiagnosticThresholds",
    "JudgeV3Thresholds",
    "RAW_MACRO288_BC_BYTES",
    "audit_deduplicated_g5_seams",
    "audit_macro288_halo_consistency",
    "audit_o2_reflected_seams",
    "evaluate_3d_uv_seam_continuity",
    "evaluate_supplementary_diagnostics",
    "evaluate_svbrdf_judge_v3",
    "extract_phase_lock_mask",
    "extract_quadrant_pages_from_macro288",
]
