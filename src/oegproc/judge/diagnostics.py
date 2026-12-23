"""Supplementary Blind-Spot Diagnostics for OEG-PROC v4 (`oegproc.judge.diagnostics`).

Complements the byte-sealed `Judge V3` (`src/oegproc/judge/judge_v3.py`, 56,861 B)
without modifying a single byte of `judge_v3.py`, closing three known geometric and
virtual-texture hardware blind spots (`docs/ARCHITECTURE_AND_ABI_CONTRACT.md` §4.2):

  1. Deduplicated Distinct-Texel `G5` Cross-Seam Audit (`audit_deduplicated_g5_seams`):
     Eliminates integer-rounded same-texel collisions (`(iya, ixa) == (iyb, ixb)`, ~48%
     of raw `G5` pairs across `v4_fixtures`, up to 95.8% on `vintage_radio_transceiver_1`)
     and repeated integer pairs so true cross-island `CIELAB` and `LEAN` covariance jumps
     cannot be diluted below the 95th percentile.

  2. Full `O(2)` Reflected Seam (`det = -1`) Tangent & Chirality Audit (`audit_o2_reflected_seams`):
     Transports glTF OpenGL `+Y`-up MikkTSpace tangent slopes via `T_nrm = F @ T_uv @ F`
     (`F = diag(1, -1)`) and 2D image-space structure-tensor gradients via `T_uv` across
     mirror-reflected 3D UV seams (`seam_surface.edge_samples` / `fixture['mirror']`),
     preventing herringbone anisotropy and normal-chirality inversions.

  3. WebGPU `288x288 -> 12x 144x144` BC Page `16 px` Halo Zero-Diff Audit
     (`audit_macro288_halo_consistency`):
     Verifies bit-exact (`0` diff / `0 Bytes`) consistency across all intra-macroblock and
     inter-macroblock `16 px` (`4` BC7/BC5 block) Halo overlap strips on both decoded texel
     buffers and raw `248,832`-byte hardware BC7/BC5 page payloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from oegproc.judge.judge_v3 import _srgb_to_cielab

RAW_MACRO288_BC_BYTES = 248_832  # 4 quadrants * 3 planes * 36 * 36 * 16 B


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Hard pass/veto thresholds for OEG-PROC v4 supplementary diagnostics."""

    dedup_g5_lab_de_p95_max: float = 1.20
    dedup_g5_lean_cov_jump_max: float = 0.080

    o2_lab_de_p95_max: float = 1.20
    o2_slope_mean_jump_p95_max: float = 0.120
    o2_lean_cov_jump_max: float = 0.080
    o2_struct_aniso_jump_max: float = 0.100

    halo_max_abs_diff_max: float = 0.0


DEFAULT_DIAGNOSTIC_THRESHOLDS = DiagnosticThresholds()


def _slopes_and_r4(maps: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx = np.clip(maps["nx"].astype(np.float32, copy=False), -0.98, 0.98)
    ny = np.clip(maps["ny"].astype(np.float32, copy=False), -0.98, 0.98)
    nz = np.maximum(np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 1e-4)), 0.18)
    bx = (-nx / nz).astype(np.float32)
    by = (-ny / nz).astype(np.float32)
    r4h = (0.5 * (np.clip(maps["rough"].astype(np.float32, copy=False), 0.03, 1.0) ** 4)).astype(np.float32)
    return bx, by, r4h


def _patch_lean_cov(bx_p: np.ndarray, by_p: np.ndarray, r4_p: np.ndarray) -> np.ndarray:
    mx = float(np.mean(bx_p))
    my = float(np.mean(by_p))
    vx = float(np.mean((bx_p - mx) ** 2) + np.mean(r4_p))
    vy = float(np.mean((by_p - my) ** 2) + np.mean(r4_p))
    vxy = float(np.mean((bx_p - mx) * (by_p - my)))
    return np.array([[vx, vxy], [vxy, vy]], dtype=np.float64)


def _image_structure_gradients(
    maps: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gradients separately on luminance and roughness (Di Zenzo multi-channel form)."""
    alb = np.clip(maps["albedo"].astype(np.float32, copy=False), 0.0, 1.0)
    lum = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).astype(np.float32)
    rough = np.clip(maps["rough"].astype(np.float32, copy=False), 0.0, 1.0)
    lx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT101) * np.float32(0.125)
    ly = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT101) * np.float32(0.125)
    rx = cv2.Sobel(rough, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT101) * np.float32(0.125)
    ry = cv2.Sobel(rough, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT101) * np.float32(0.125)
    return lx, ly, rx, ry


def _patch_grad_tensor(
    lx_p: np.ndarray,
    ly_p: np.ndarray,
    rx_p: np.ndarray,
    ry_p: np.ndarray,
) -> np.ndarray:
    """Di Zenzo multi-channel unit-trace 2x2 structure tensor `(0.7 J_lum + 0.3 J_rough) / (tr + eps)`."""
    jxx = float(0.70 * np.mean(lx_p * lx_p) + 0.30 * np.mean(rx_p * rx_p))
    jyy = float(0.70 * np.mean(ly_p * ly_p) + 0.30 * np.mean(ry_p * ry_p))
    jxy = float(0.70 * np.mean(lx_p * ly_p) + 0.30 * np.mean(rx_p * ry_p))
    denom = jxx + jyy + 5.0e-6
    return np.array([[jxx / denom, jxy / denom], [jxy / denom, jyy / denom]], dtype=np.float64)


def audit_deduplicated_g5_seams(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    seam_pairs: Optional[np.ndarray],
    uv_active: Optional[np.ndarray] = None,
    patch_radius: int = 8,
    thresholds: DiagnosticThresholds = DEFAULT_DIAGNOSTIC_THRESHOLDS,
) -> Dict[str, Any]:
    """Audit `G5` 3D cross-seam continuity on deduplicated distinct-integer-texel pairs."""
    if seam_pairs is None:
        sp = np.empty((0, 6), dtype=np.float32)
    else:
        sp = np.asarray(seam_pairs, dtype=np.float32)

    if sp.ndim != 2 or sp.shape[1] != 6 or sp.shape[0] == 0:
        return {
            "raw_num_pairs": 0,
            "same_texel_dropped": 0,
            "duplicate_distinct_dropped": 0,
            "distinct_evaluated_pairs": 0,
            "same_texel_dilution_frac": 0.0,
            "dedup_seam3d_lab_de_mean": 0.0,
            "dedup_seam3d_lab_de_p95": 0.0,
            "dedup_seam3d_lab_de_max": 0.0,
            "dedup_seam3d_lean_cov_jump": 0.0,
            "passed": True,
            "veto_reasons": [],
        }

    H, W = gt_maps["albedo"].shape[:2]
    act = np.ones((H, W), dtype=bool) if uv_active is None else uv_active.astype(bool)
    gt_lab = _srgb_to_cielab(gt_maps["albedo"])
    pr_lab = _srgb_to_cielab(pr_maps["albedo"])
    gbx, gby, gr4 = _slopes_and_r4(gt_maps)
    pbx, pby, pr4 = _slopes_and_r4(pr_maps)

    r = int(max(3, patch_radius))
    r_cov = max(r, 14)

    raw_n = int(sp.shape[0])
    same_dropped = 0
    dup_dropped = 0
    seen_undirected: set[Tuple[int, int, int, int]] = set()

    lab_jumps: List[float] = []
    cov_jumps: List[float] = []

    seg_ga_bx: List[np.ndarray] = []
    seg_ga_by: List[np.ndarray] = []
    seg_ga_r4: List[np.ndarray] = []
    seg_gb_bx: List[np.ndarray] = []
    seg_gb_by: List[np.ndarray] = []
    seg_gb_r4: List[np.ndarray] = []
    seg_pa_bx: List[np.ndarray] = []
    seg_pa_by: List[np.ndarray] = []
    seg_pa_r4: List[np.ndarray] = []
    seg_pb_bx: List[np.ndarray] = []
    seg_pb_by: List[np.ndarray] = []
    seg_pb_r4: List[np.ndarray] = []

    def _flush_cov_segment() -> None:
        if not seg_ga_bx:
            return
        cov_ga = _patch_lean_cov(np.concatenate(seg_ga_bx), np.concatenate(seg_ga_by), np.concatenate(seg_ga_r4))
        cov_gb = _patch_lean_cov(np.concatenate(seg_gb_bx), np.concatenate(seg_gb_by), np.concatenate(seg_gb_r4))
        cov_pa = _patch_lean_cov(np.concatenate(seg_pa_bx), np.concatenate(seg_pa_by), np.concatenate(seg_pa_r4))
        cov_pb = _patch_lean_cov(np.concatenate(seg_pb_bx), np.concatenate(seg_pb_by), np.concatenate(seg_pb_r4))
        diff_cov = (cov_pa - cov_pb) - (cov_ga - cov_gb)
        ref_scale = max(0.5 * (np.linalg.norm(cov_ga) + np.linalg.norm(cov_gb)), 0.04) + 0.05
        cov_jumps.append(float(np.linalg.norm(diff_cov) / ref_scale))
        seg_ga_bx.clear()
        seg_ga_by.clear()
        seg_ga_r4.clear()
        seg_gb_bx.clear()
        seg_gb_by.clear()
        seg_gb_r4.clear()
        seg_pa_bx.clear()
        seg_pa_by.clear()
        seg_pa_r4.clear()
        seg_pb_bx.clear()
        seg_pb_by.clear()
        seg_pb_r4.clear()

    for i in range(raw_n):
        ya, xa, yb, xb, cd, sd = sp[i]
        iya, ixa = int(round(float(ya))), int(round(float(xa)))
        iyb, ixb = int(round(float(yb))), int(round(float(xb)))

        if iya == iyb and ixa == ixb:
            same_dropped += 1
            continue

        pa_key = (iya, ixa)
        pb_key = (iyb, ixb)
        undir_key = (*pa_key, *pb_key) if pa_key <= pb_key else (*pb_key, *pa_key)
        if undir_key in seen_undirected:
            dup_dropped += 1
            continue
        seen_undirected.add(undir_key)

        ya0, ya1 = max(0, iya - r), min(H, iya + r + 1)
        xa0, xa1 = max(0, ixa - r), min(W, ixa + r + 1)
        yb0, yb1 = max(0, iyb - r), min(H, iyb + r + 1)
        xb0, xb1 = max(0, ixb - r), min(W, ixb + r + 1)

        ma = act[ya0:ya1, xa0:xa1]
        mb = act[yb0:yb1, xb0:xb1]
        if int(ma.sum()) < 9 or int(mb.sum()) < 9:
            continue

        gl_a = np.mean(gt_lab[ya0:ya1, xa0:xa1][ma], axis=0)
        gl_b = np.mean(gt_lab[yb0:yb1, xb0:xb1][mb], axis=0)
        pl_a = np.mean(pr_lab[ya0:ya1, xa0:xa1][ma], axis=0)
        pl_b = np.mean(pr_lab[yb0:yb1, xb0:xb1][mb], axis=0)
        lab_jumps.append(float(np.linalg.norm((pl_a - pl_b) - (gl_a - gl_b))))

        cya0, cya1 = max(0, iya - r_cov), min(H, iya + r_cov + 1)
        cxa0, cxa1 = max(0, ixa - r_cov), min(W, ixa + r_cov + 1)
        cyb0, cyb1 = max(0, iyb - r_cov), min(H, iyb + r_cov + 1)
        cxb0, cxb1 = max(0, ixb - r_cov), min(W, ixb + r_cov + 1)
        cma = act[cya0:cya1, cxa0:cxa1]
        cmb = act[cyb0:cyb1, cxb0:cxb1]
        if int(cma.sum()) >= 16 and int(cmb.sum()) >= 16:
            c_f = float(cd)
            s_f = float(sd)
            gbx_b = gbx[cyb0:cyb1, cxb0:cxb1][cmb]
            gby_b = gby[cyb0:cyb1, cxb0:cxb1][cmb]
            pbx_b = pbx[cyb0:cyb1, cxb0:cxb1][cmb]
            pby_b = pby[cyb0:cyb1, cxb0:cxb1][cmb]

            seg_ga_bx.append(gbx[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_by.append(gby[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_r4.append(gr4[cya0:cya1, cxa0:cxa1][cma])
            seg_gb_bx.append(gbx_b * c_f - gby_b * s_f)
            seg_gb_by.append(gbx_b * s_f + gby_b * c_f)
            seg_gb_r4.append(gr4[cyb0:cyb1, cxb0:cxb1][cmb])

            seg_pa_bx.append(pbx[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_by.append(pby[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_r4.append(pr4[cya0:cya1, cxa0:cxa1][cma])
            seg_pb_bx.append(pbx_b * c_f - pby_b * s_f)
            seg_pb_by.append(pbx_b * s_f + pby_b * c_f)
            seg_pb_r4.append(pr4[cyb0:cyb1, cxb0:cxb1][cmb])

            if len(seg_ga_bx) >= 8:
                _flush_cov_segment()

    _flush_cov_segment()

    de_mean = round(float(np.mean(lab_jumps)), 4) if lab_jumps else 0.0
    de_p95 = round(float(np.percentile(lab_jumps, 95.0)), 4) if lab_jumps else 0.0
    de_max = round(float(np.max(lab_jumps)), 4) if lab_jumps else 0.0
    cov_jump = round(float(np.mean(cov_jumps)), 5) if cov_jumps else 0.0

    vetoes: List[str] = []
    if de_p95 > thresholds.dedup_g5_lab_de_p95_max:
        vetoes.append(
            f"DIAG_DEDUP_G5_LAB_DE_P95({de_p95:.4f} > {thresholds.dedup_g5_lab_de_p95_max:.4f})"
        )
    if cov_jump > thresholds.dedup_g5_lean_cov_jump_max:
        vetoes.append(
            f"DIAG_DEDUP_G5_LEAN_COV_JUMP({cov_jump:.5f} > {thresholds.dedup_g5_lean_cov_jump_max:.5f})"
        )

    return {
        "raw_num_pairs": raw_n,
        "same_texel_dropped": same_dropped,
        "duplicate_distinct_dropped": dup_dropped,
        "distinct_evaluated_pairs": len(lab_jumps),
        "same_texel_dilution_frac": round(float(same_dropped) / float(max(1, raw_n)), 5),
        "dedup_seam3d_lab_de_mean": de_mean,
        "dedup_seam3d_lab_de_p95": de_p95,
        "dedup_seam3d_lab_de_max": de_max,
        "dedup_seam3d_lean_cov_jump": cov_jump,
        "passed": len(vetoes) == 0,
        "veto_reasons": vetoes,
    }


def audit_o2_reflected_seams(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    o2_seam_samples: Optional[np.ndarray],
    uv_active: Optional[np.ndarray] = None,
    patch_radius: int = 8,
    only_reflections: bool = False,
    thresholds: DiagnosticThresholds = DEFAULT_DIAGNOSTIC_THRESHOLDS,
) -> Dict[str, Any]:
    """Audit `O(2)` (especially `det = -1` mirror-reflected) 3D seam continuity.

    `o2_seam_samples`: `[M, 8]` float32 array `[yA, xA, yB, xB, T00, T01, T10, T11]`
    from `uv.seam_surface.edge_samples` or `fixture['mirror']`, where `T_uv` maps
    Chart B's image-space `(dx, dy) = (+dU, +dV)` differential into Chart A's frame,
    and `T_nrm = F @ T_uv @ F` (`F = diag(1, -1)`) maps Chart B's glTF OpenGL `+Y`-up
    MikkTSpace tangent-normal slopes `(bx, by)` into Chart A's tangent-normal frame.
    """
    if o2_seam_samples is None:
        sm = np.empty((0, 8), dtype=np.float32)
    else:
        sm = np.asarray(o2_seam_samples, dtype=np.float32)

    if sm.ndim != 2 or sm.shape[1] != 8 or sm.shape[0] == 0:
        return {
            "raw_num_samples": 0,
            "num_reflected_samples": 0,
            "num_proper_samples": 0,
            "evaluated_samples": 0,
            "disjoint_color_pairs": 0,
            "o2_lab_de_p95": 0.0,
            "o2_slope_mean_jump_p95": 0.0,
            "o2_lean_cov_jump": 0.0,
            "o2_struct_aniso_jump": 0.0,
            "passed": True,
            "veto_reasons": [],
        }

    H, W = gt_maps["albedo"].shape[:2]
    act = np.ones((H, W), dtype=bool) if uv_active is None else uv_active.astype(bool)
    gt_lab = _srgb_to_cielab(gt_maps["albedo"])
    pr_lab = _srgb_to_cielab(pr_maps["albedo"])
    gbx, gby, gr4 = _slopes_and_r4(gt_maps)
    pbx, pby, pr4 = _slopes_and_r4(pr_maps)
    glx, gly, grx, gry = _image_structure_gradients(gt_maps)
    plx, ply, prx, pry = _image_structure_gradients(pr_maps)

    r = int(max(3, patch_radius))
    r_cov = max(r, 14)

    raw_n = int(sm.shape[0])
    n_refl = 0
    n_prop = 0
    seen_keys: set[Tuple[int, int, int, int, int]] = set()

    lab_jumps: List[float] = []
    slope_mean_jumps: List[float] = []
    lean_cov_jumps: List[float] = []
    struct_aniso_jumps: List[float] = []

    seg_ga_bx: List[np.ndarray] = []
    seg_ga_by: List[np.ndarray] = []
    seg_ga_r4: List[np.ndarray] = []
    seg_gb_bx: List[np.ndarray] = []
    seg_gb_by: List[np.ndarray] = []
    seg_gb_r4: List[np.ndarray] = []
    seg_pa_bx: List[np.ndarray] = []
    seg_pa_by: List[np.ndarray] = []
    seg_pa_r4: List[np.ndarray] = []
    seg_pb_bx: List[np.ndarray] = []
    seg_pb_by: List[np.ndarray] = []
    seg_pb_r4: List[np.ndarray] = []

    seg_ga_lx: List[np.ndarray] = []
    seg_ga_ly: List[np.ndarray] = []
    seg_ga_rx: List[np.ndarray] = []
    seg_ga_ry: List[np.ndarray] = []
    seg_gb_lx: List[np.ndarray] = []
    seg_gb_ly: List[np.ndarray] = []
    seg_gb_rx: List[np.ndarray] = []
    seg_gb_ry: List[np.ndarray] = []
    seg_pa_lx: List[np.ndarray] = []
    seg_pa_ly: List[np.ndarray] = []
    seg_pa_rx: List[np.ndarray] = []
    seg_pa_ry: List[np.ndarray] = []
    seg_pb_lx: List[np.ndarray] = []
    seg_pb_ly: List[np.ndarray] = []
    seg_pb_rx: List[np.ndarray] = []
    seg_pb_ry: List[np.ndarray] = []

    def _flush_o2_segment() -> None:
        if not seg_ga_bx:
            return
        cov_ga = _patch_lean_cov(np.concatenate(seg_ga_bx), np.concatenate(seg_ga_by), np.concatenate(seg_ga_r4))
        cov_gb = _patch_lean_cov(np.concatenate(seg_gb_bx), np.concatenate(seg_gb_by), np.concatenate(seg_gb_r4))
        cov_pa = _patch_lean_cov(np.concatenate(seg_pa_bx), np.concatenate(seg_pa_by), np.concatenate(seg_pa_r4))
        cov_pb = _patch_lean_cov(np.concatenate(seg_pb_bx), np.concatenate(seg_pb_by), np.concatenate(seg_pb_r4))
        diff_cov = (cov_pa - cov_pb) - (cov_ga - cov_gb)
        ref_cov = max(0.5 * (np.linalg.norm(cov_ga) + np.linalg.norm(cov_gb)), 0.04) + 0.05
        lean_cov_jumps.append(float(np.linalg.norm(diff_cov) / ref_cov))

        j_ga = _patch_grad_tensor(
            np.concatenate(seg_ga_lx),
            np.concatenate(seg_ga_ly),
            np.concatenate(seg_ga_rx),
            np.concatenate(seg_ga_ry),
        )
        j_gb = _patch_grad_tensor(
            np.concatenate(seg_gb_lx),
            np.concatenate(seg_gb_ly),
            np.concatenate(seg_gb_rx),
            np.concatenate(seg_gb_ry),
        )
        j_pa = _patch_grad_tensor(
            np.concatenate(seg_pa_lx),
            np.concatenate(seg_pa_ly),
            np.concatenate(seg_pa_rx),
            np.concatenate(seg_pa_ry),
        )
        j_pb = _patch_grad_tensor(
            np.concatenate(seg_pb_lx),
            np.concatenate(seg_pb_ly),
            np.concatenate(seg_pb_rx),
            np.concatenate(seg_pb_ry),
        )
        diff_j = (j_pa - j_pb) - (j_ga - j_gb)
        struct_aniso_jumps.append(float(np.linalg.norm(diff_j)))

        for lst in (
            seg_ga_bx, seg_ga_by, seg_ga_r4,
            seg_gb_bx, seg_gb_by, seg_gb_r4,
            seg_pa_bx, seg_pa_by, seg_pa_r4,
            seg_pb_bx, seg_pb_by, seg_pb_r4,
            seg_ga_lx, seg_ga_ly, seg_ga_rx, seg_ga_ry,
            seg_gb_lx, seg_gb_ly, seg_gb_rx, seg_gb_ry,
            seg_pa_lx, seg_pa_ly, seg_pa_rx, seg_pa_ry,
            seg_pb_lx, seg_pb_ly, seg_pb_rx, seg_pb_ry,
        ):
            lst.clear()

    eval_count = 0
    for i in range(raw_n):
        ya, xa, yb, xb, t00, t01, t10, t11 = [float(v) for v in sm[i]]
        det = t00 * t11 - t01 * t10
        if abs(abs(det) - 1.0) > 0.05:
            continue
        det_sign = -1 if det < 0.0 else 1
        if det_sign < 0:
            n_refl += 1
        else:
            n_prop += 1
        if only_reflections and det_sign > 0:
            continue

        iya, ixa = int(round(ya)), int(round(xa))
        iyb, ixb = int(round(yb)), int(round(xb))
        pa_k = (iya, ixa)
        pb_k = (iyb, ixb)
        key = (*pa_k, *pb_k, det_sign) if pa_k <= pb_k else (*pb_k, *pa_k, det_sign)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        ya0, ya1 = max(0, iya - r), min(H, iya + r + 1)
        xa0, xa1 = max(0, ixa - r), min(W, ixa + r + 1)
        yb0, yb1 = max(0, iyb - r), min(H, iyb + r + 1)
        xb0, xb1 = max(0, ixb - r), min(W, ixb + r + 1)
        ma = act[ya0:ya1, xa0:xa1]
        mb = act[yb0:yb1, xb0:xb1]
        if int(ma.sum()) < 9 or int(mb.sum()) < 9:
            continue

        eval_count += 1

        # Only disjoint UV coordinates contribute to scalar CIELAB jump so folded in-place
        # mirror seams (iya==iyb and ixa==ixb) cannot dilute P95 with identical 0s.
        if not (iya == iyb and ixa == ixb):
            gl_a = np.mean(gt_lab[ya0:ya1, xa0:xa1][ma], axis=0)
            gl_b = np.mean(gt_lab[yb0:yb1, xb0:xb1][mb], axis=0)
            pl_a = np.mean(pr_lab[ya0:ya1, xa0:xa1][ma], axis=0)
            pl_b = np.mean(pr_lab[yb0:yb1, xb0:xb1][mb], axis=0)
            lab_jumps.append(float(np.linalg.norm((pl_a - pl_b) - (gl_a - gl_b))))

        # OpenGL +Y-up MikkTSpace tangent-normal transport matrix: T_nrm = F @ T_uv @ F
        n00, n01, n10, n11 = t00, -t01, -t10, t11

        gb_a_mean = np.array(
            [np.mean(gbx[ya0:ya1, xa0:xa1][ma]), np.mean(gby[ya0:ya1, xa0:xa1][ma])],
            dtype=np.float64,
        )
        gb_b_raw_x = float(np.mean(gbx[yb0:yb1, xb0:xb1][mb]))
        gb_b_raw_y = float(np.mean(gby[yb0:yb1, xb0:xb1][mb]))
        gb_b_tr = np.array(
            [n00 * gb_b_raw_x + n01 * gb_b_raw_y, n10 * gb_b_raw_x + n11 * gb_b_raw_y],
            dtype=np.float64,
        )

        pb_a_mean = np.array(
            [np.mean(pbx[ya0:ya1, xa0:xa1][ma]), np.mean(pby[ya0:ya1, xa0:xa1][ma])],
            dtype=np.float64,
        )
        pb_b_raw_x = float(np.mean(pbx[yb0:yb1, xb0:xb1][mb]))
        pb_b_raw_y = float(np.mean(pby[yb0:yb1, xb0:xb1][mb]))
        pb_b_tr = np.array(
            [n00 * pb_b_raw_x + n01 * pb_b_raw_y, n10 * pb_b_raw_x + n11 * pb_b_raw_y],
            dtype=np.float64,
        )
        slope_mean_jumps.append(float(np.linalg.norm((pb_a_mean - pb_b_tr) - (gb_a_mean - gb_b_tr))))

        cya0, cya1 = max(0, iya - r_cov), min(H, iya + r_cov + 1)
        cxa0, cxa1 = max(0, ixa - r_cov), min(W, ixa + r_cov + 1)
        cyb0, cyb1 = max(0, iyb - r_cov), min(H, iyb + r_cov + 1)
        cxb0, cxb1 = max(0, ixb - r_cov), min(W, ixb + r_cov + 1)
        cma = act[cya0:cya1, cxa0:cxa1]
        cmb = act[cyb0:cyb1, cxb0:cxb1]
        if int(cma.sum()) >= 16 and int(cmb.sum()) >= 16:
            gbx_b = gbx[cyb0:cyb1, cxb0:cxb1][cmb]
            gby_b = gby[cyb0:cyb1, cxb0:cxb1][cmb]
            pbx_b = pbx[cyb0:cyb1, cxb0:cxb1][cmb]
            pby_b = pby[cyb0:cyb1, cxb0:cxb1][cmb]

            seg_ga_bx.append(gbx[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_by.append(gby[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_r4.append(gr4[cya0:cya1, cxa0:cxa1][cma])
            seg_gb_bx.append(n00 * gbx_b + n01 * gby_b)
            seg_gb_by.append(n10 * gbx_b + n11 * gby_b)
            seg_gb_r4.append(gr4[cyb0:cyb1, cxb0:cxb1][cmb])

            seg_pa_bx.append(pbx[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_by.append(pby[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_r4.append(pr4[cya0:cya1, cxa0:cxa1][cma])
            seg_pb_bx.append(n00 * pbx_b + n01 * pby_b)
            seg_pb_by.append(n10 * pbx_b + n11 * pby_b)
            seg_pb_r4.append(pr4[cyb0:cyb1, cxb0:cxb1][cmb])

            # Image-space structure gradients transform directly under T_uv (Di Zenzo per-channel)
            glx_b = glx[cyb0:cyb1, cxb0:cxb1][cmb]
            gly_b = gly[cyb0:cyb1, cxb0:cxb1][cmb]
            grx_b = grx[cyb0:cyb1, cxb0:cxb1][cmb]
            gry_b = gry[cyb0:cyb1, cxb0:cxb1][cmb]

            plx_b = plx[cyb0:cyb1, cxb0:cxb1][cmb]
            ply_b = ply[cyb0:cyb1, cxb0:cxb1][cmb]
            prx_b = prx[cyb0:cyb1, cxb0:cxb1][cmb]
            pry_b = pry[cyb0:cyb1, cxb0:cxb1][cmb]

            seg_ga_lx.append(glx[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_ly.append(gly[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_rx.append(grx[cya0:cya1, cxa0:cxa1][cma])
            seg_ga_ry.append(gry[cya0:cya1, cxa0:cxa1][cma])
            seg_gb_lx.append(t00 * glx_b + t01 * gly_b)
            seg_gb_ly.append(t10 * glx_b + t11 * gly_b)
            seg_gb_rx.append(t00 * grx_b + t01 * gry_b)
            seg_gb_ry.append(t10 * grx_b + t11 * gry_b)

            seg_pa_lx.append(plx[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_ly.append(ply[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_rx.append(prx[cya0:cya1, cxa0:cxa1][cma])
            seg_pa_ry.append(pry[cya0:cya1, cxa0:cxa1][cma])
            seg_pb_lx.append(t00 * plx_b + t01 * ply_b)
            seg_pb_ly.append(t10 * plx_b + t11 * ply_b)
            seg_pb_rx.append(t00 * prx_b + t01 * pry_b)
            seg_pb_ry.append(t10 * prx_b + t11 * pry_b)

            if len(seg_ga_bx) >= 8:
                _flush_o2_segment()

    _flush_o2_segment()

    de_p95 = round(float(np.percentile(lab_jumps, 95.0)), 4) if lab_jumps else 0.0
    slp_p95 = round(float(np.percentile(slope_mean_jumps, 95.0)), 5) if slope_mean_jumps else 0.0
    cov_jump = round(float(np.mean(lean_cov_jumps)), 5) if lean_cov_jumps else 0.0
    aniso_jump = round(float(np.mean(struct_aniso_jumps)), 5) if struct_aniso_jumps else 0.0

    vetoes: List[str] = []
    if de_p95 > thresholds.o2_lab_de_p95_max:
        vetoes.append(f"DIAG_O2_LAB_DE_P95({de_p95:.4f} > {thresholds.o2_lab_de_p95_max:.4f})")
    if slp_p95 > thresholds.o2_slope_mean_jump_p95_max:
        vetoes.append(
            f"DIAG_O2_SLOPE_MEAN_JUMP_P95({slp_p95:.5f} > {thresholds.o2_slope_mean_jump_p95_max:.5f})"
        )
    if cov_jump > thresholds.o2_lean_cov_jump_max:
        vetoes.append(f"DIAG_O2_LEAN_COV_JUMP({cov_jump:.5f} > {thresholds.o2_lean_cov_jump_max:.5f})")
    if aniso_jump > thresholds.o2_struct_aniso_jump_max:
        vetoes.append(
            f"DIAG_O2_STRUCT_ANISO_JUMP({aniso_jump:.5f} > {thresholds.o2_struct_aniso_jump_max:.5f})"
        )

    return {
        "raw_num_samples": raw_n,
        "num_reflected_samples": n_refl,
        "num_proper_samples": n_prop,
        "evaluated_samples": eval_count,
        "disjoint_color_pairs": len(lab_jumps),
        "o2_lab_de_p95": de_p95,
        "o2_slope_mean_jump_p95": slp_p95,
        "o2_lean_cov_jump": cov_jump,
        "o2_struct_aniso_jump": aniso_jump,
        "passed": len(vetoes) == 0,
        "veto_reasons": vetoes,
    }


def extract_quadrant_pages_from_macro288(macro_288: np.ndarray) -> np.ndarray:
    """Slice a `(288, 288, ...)` synthesis buffer into `(4, 144, 144, ...)` physical pages.

    Matches the WGSL virtual-texture page layout `mx = qx * 128 + 8 + page_px`,
    `my = qy * 128 + 8 + page_py` (`q = qy * 2 + qx in {0, 1, 2, 3}`):
      - `q = 0`: `[8:152, 8:152]`
      - `q = 1`: `[8:152, 136:280]`
      - `q = 2`: `[136:280, 8:152]`
      - `q = 3`: `[136:280, 136:280]`
    """
    arr = np.asarray(macro_288)
    if arr.ndim < 2 or arr.shape[0] != 288 or arr.shape[1] != 288:
        raise ValueError(f"Expected macroblock shape (288, 288, ...), got {arr.shape}")
    return np.stack(
        [
            arr[8:152, 8:152],
            arr[8:152, 136:280],
            arr[136:280, 8:152],
            arr[136:280, 136:280],
        ],
        axis=0,
    )


def _normalize_quadrant_pages(
    pages: Union[bytes, bytearray, memoryview, np.ndarray],
) -> Tuple[np.ndarray, str]:
    """Normalize quadrant page payload into either:
      - `("bc_blocks", arr)` of shape `(4, 3, 36, 36, 16)` `uint8` (raw `248,832 B` BC7/BC5 pages), or
      - `("texels", arr)` of shape `(4, 144, 144, C)` (`float64` / numeric).
    """
    if isinstance(pages, (bytes, bytearray, memoryview)):
        if len(pages) != RAW_MACRO288_BC_BYTES:
            raise ValueError(
                f"Raw BC page buffer must be exactly {RAW_MACRO288_BC_BYTES} bytes, got {len(pages)}"
            )
        arr = np.frombuffer(pages, dtype=np.uint8).reshape(4, 3, 36, 36, 16)
        return arr, "bc_blocks"

    arr = np.asarray(pages)
    if arr.dtype == np.uint8 and arr.ndim == 1 and arr.size == RAW_MACRO288_BC_BYTES:
        return arr.reshape(4, 3, 36, 36, 16), "bc_blocks"
    if arr.ndim == 5 and arr.shape == (4, 3, 36, 36, 16):
        return arr, "bc_blocks"
    if arr.ndim == 4 and arr.shape[:3] == (12, 36, 36) and arr.shape[3] == 16:
        return arr.reshape(4, 3, 36, 36, 16), "bc_blocks"

    if arr.ndim == 3 and arr.shape == (4, 144, 144):
        return arr[..., None], "texels"
    if arr.ndim == 4 and arr.shape[:3] == (4, 144, 144):
        return arr, "texels"
    if arr.ndim == 4 and arr.shape[:3] == (12, 144, 144):
        # (4 quadrants * 3 planes, 144, 144, C) -> (4, 144, 144, 3 * C)
        c = arr.shape[3]
        reshaped = arr.reshape(4, 3, 144, 144, c).transpose(0, 2, 3, 1, 4).reshape(4, 144, 144, 3 * c)
        return reshaped, "texels"

    raise ValueError(
        f"Unsupported quadrant page shape {arr.shape} (dtype={arr.dtype}); expected "
        f"(4, 144, 144[, C]) texels or {RAW_MACRO288_BC_BYTES}-byte (4, 3, 36, 36, 16) BC blocks."
    )


def audit_macro288_halo_consistency(
    pages_a: Optional[Union[bytes, bytearray, memoryview, np.ndarray]] = None,
    pages_b: Optional[Union[bytes, bytearray, memoryview, np.ndarray]] = None,
    step_yx: Tuple[int, int] = (0, 256),
    macro_a_288: Optional[np.ndarray] = None,
    macro_b_288: Optional[np.ndarray] = None,
    thresholds: DiagnosticThresholds = DEFAULT_DIAGNOSTIC_THRESHOLDS,
) -> Dict[str, Any]:
    """Audit bit-exact (`0` diff) consistency across `16 px` (`4` BC block) Halo overlaps.

    Checks:
      1. Intra-macroblock 4 quadrant overlaps on `pages_a` (and `pages_b` if provided):
         `q0 <-> q1` (horizontal `16 px`), `q2 <-> q3` (horizontal `16 px`),
         `q0 <-> q2` (vertical `16 px`), `q1 <-> q3` (vertical `16 px`).
      2. Inter-macroblock boundary Halo overlaps when `pages_b` (or `macro_b_288`) is
         supplied at macroblock stride `step_yx` (`(0, 256)`, `(256, 0)`, `(0, -256)`,
         `(-256, 0)`, or `(+-256, +-256)`).
      3. Optional full `32 px` synthesis buffer overlap when both `macro_a_288` and
         `macro_b_288` are supplied.
    """
    if pages_a is None and macro_a_288 is None:
        raise ValueError("Provide at least `pages_a` or `macro_a_288` for Halo consistency audit.")

    if pages_a is None and macro_a_288 is not None:
        pages_a = extract_quadrant_pages_from_macro288(macro_a_288)
    if pages_b is None and macro_b_288 is not None:
        pages_b = extract_quadrant_pages_from_macro288(macro_b_288)

    norm_a, mode_a = _normalize_quadrant_pages(pages_a)  # type: ignore[arg-type]
    norm_b: Optional[np.ndarray] = None
    if pages_b is not None:
        norm_b, mode_b = _normalize_quadrant_pages(pages_b)
        if mode_b != mode_a:
            raise ValueError(f"Mismatched page representations: pages_a={mode_a} vs pages_b={mode_b}")

    max_abs_diff = 0.0
    mismatched_elements = 0
    num_seams_checked = 0
    first_violation: Optional[Dict[str, Any]] = None

    def _compare_strips(seam_name: str, lhs: np.ndarray, rhs: np.ndarray) -> None:
        nonlocal max_abs_diff, mismatched_elements, num_seams_checked, first_violation
        num_seams_checked += 1
        diff = np.abs(lhs.astype(np.float64) - rhs.astype(np.float64))
        cur_max = float(np.max(diff)) if diff.size else 0.0
        bad_mask = diff > thresholds.halo_max_abs_diff_max
        bad_cnt = int(np.count_nonzero(bad_mask))
        mismatched_elements += bad_cnt
        if cur_max > max_abs_diff:
            max_abs_diff = cur_max
        if bad_cnt > 0 and first_violation is None:
            flat_idx = int(np.argmax(diff))
            coord = tuple(int(c) for c in np.unravel_index(flat_idx, diff.shape))
            first_violation = {
                "seam": seam_name,
                "mode": mode_a,
                "local_coord": list(coord),
                "lhs_val": float(lhs.astype(np.float64)[coord]),
                "rhs_val": float(rhs.astype(np.float64)[coord]),
                "abs_diff": float(diff[coord]),
            }

    def _check_intra(tag: str, q_arr: np.ndarray) -> None:
        if mode_a == "bc_blocks":
            # q_arr: (4, 3, 36, 36, 16) -> 4 BC blocks == 16 px Halo
            _compare_strips(f"{tag}:intra_q0_right_vs_q1_left", q_arr[0, :, :, 32:36, :], q_arr[1, :, :, 0:4, :])
            _compare_strips(f"{tag}:intra_q2_right_vs_q3_left", q_arr[2, :, :, 32:36, :], q_arr[3, :, :, 0:4, :])
            _compare_strips(f"{tag}:intra_q0_bottom_vs_q2_top", q_arr[0, :, 32:36, :, :], q_arr[2, :, 0:4, :, :])
            _compare_strips(f"{tag}:intra_q1_bottom_vs_q3_top", q_arr[1, :, 32:36, :, :], q_arr[3, :, 0:4, :, :])
        else:
            # q_arr: (4, 144, 144, C) -> 16 px Halo
            _compare_strips(f"{tag}:intra_q0_right_vs_q1_left", q_arr[0, :, 128:144, :], q_arr[1, :, 0:16, :])
            _compare_strips(f"{tag}:intra_q2_right_vs_q3_left", q_arr[2, :, 128:144, :], q_arr[3, :, 0:16, :])
            _compare_strips(f"{tag}:intra_q0_bottom_vs_q2_top", q_arr[0, 128:144, :, :], q_arr[2, 0:16, :, :])
            _compare_strips(f"{tag}:intra_q1_bottom_vs_q3_top", q_arr[1, 128:144, :, :], q_arr[3, 0:16, :, :])

    _check_intra("macroA", norm_a)

    if norm_b is not None:
        _check_intra("macroB", norm_b)
        dy, dx = int(step_yx[0]), int(step_yx[1])
        if (dy, dx) == (0, 256):
            if mode_a == "bc_blocks":
                _compare_strips("inter_A_q1_right_vs_B_q0_left", norm_a[1, :, :, 32:36, :], norm_b[0, :, :, 0:4, :])
                _compare_strips("inter_A_q3_right_vs_B_q2_left", norm_a[3, :, :, 32:36, :], norm_b[2, :, :, 0:4, :])
            else:
                _compare_strips("inter_A_q1_right_vs_B_q0_left", norm_a[1, :, 128:144, :], norm_b[0, :, 0:16, :])
                _compare_strips("inter_A_q3_right_vs_B_q2_left", norm_a[3, :, 128:144, :], norm_b[2, :, 0:16, :])
        elif (dy, dx) == (0, -256):
            if mode_a == "bc_blocks":
                _compare_strips("inter_B_q1_right_vs_A_q0_left", norm_b[1, :, :, 32:36, :], norm_a[0, :, :, 0:4, :])
                _compare_strips("inter_B_q3_right_vs_A_q2_left", norm_b[3, :, :, 32:36, :], norm_a[2, :, :, 0:4, :])
            else:
                _compare_strips("inter_B_q1_right_vs_A_q0_left", norm_b[1, :, 128:144, :], norm_a[0, :, 0:16, :])
                _compare_strips("inter_B_q3_right_vs_A_q2_left", norm_b[3, :, 128:144, :], norm_a[2, :, 0:16, :])
        elif (dy, dx) == (256, 0):
            if mode_a == "bc_blocks":
                _compare_strips("inter_A_q2_bottom_vs_B_q0_top", norm_a[2, :, 32:36, :, :], norm_b[0, :, 0:4, :, :])
                _compare_strips("inter_A_q3_bottom_vs_B_q1_top", norm_a[3, :, 32:36, :, :], norm_b[1, :, 0:4, :, :])
            else:
                _compare_strips("inter_A_q2_bottom_vs_B_q0_top", norm_a[2, 128:144, :, :], norm_b[0, 0:16, :, :])
                _compare_strips("inter_A_q3_bottom_vs_B_q1_top", norm_a[3, 128:144, :, :], norm_b[1, 0:16, :, :])
        elif (dy, dx) == (-256, 0):
            if mode_a == "bc_blocks":
                _compare_strips("inter_B_q2_bottom_vs_A_q0_top", norm_b[2, :, 32:36, :, :], norm_a[0, :, 0:4, :, :])
                _compare_strips("inter_B_q3_bottom_vs_A_q1_top", norm_b[3, :, 32:36, :, :], norm_a[1, :, 0:4, :, :])
            else:
                _compare_strips("inter_B_q2_bottom_vs_A_q0_top", norm_b[2, 128:144, :, :], norm_a[0, 0:16, :, :])
                _compare_strips("inter_B_q3_bottom_vs_A_q1_top", norm_b[3, 128:144, :, :], norm_a[1, 0:16, :, :])
        elif (dy, dx) == (256, 256):
            if mode_a == "bc_blocks":
                _compare_strips(
                    "inter_A_q3_corner_vs_B_q0_corner",
                    norm_a[3, :, 32:36, 32:36, :],
                    norm_b[0, :, 0:4, 0:4, :],
                )
            else:
                _compare_strips(
                    "inter_A_q3_corner_vs_B_q0_corner",
                    norm_a[3, 128:144, 128:144, :],
                    norm_b[0, 0:16, 0:16, :],
                )
        else:
            raise ValueError(
                f"Unsupported inter-macroblock step_yx={step_yx}; expected cardinal (+-256) or diagonal (256, 256)."
            )

    if macro_a_288 is not None and macro_b_288 is not None:
        ma288 = np.asarray(macro_a_288)
        mb288 = np.asarray(macro_b_288)
        if ma288.shape != mb288.shape or ma288.shape[:2] != (288, 288):
            raise ValueError(f"Expected matching (288, 288, ...) macro buffers, got {ma288.shape} vs {mb288.shape}")
        dy, dx = int(step_yx[0]), int(step_yx[1])
        if (dy, dx) == (0, 256):
            _compare_strips("macro288_raw_32px_right_vs_left", ma288[:, 256:288], mb288[:, 0:32])
        elif (dy, dx) == (0, -256):
            _compare_strips("macro288_raw_32px_left_vs_right", mb288[:, 256:288], ma288[:, 0:32])
        elif (dy, dx) == (256, 0):
            _compare_strips("macro288_raw_32px_bottom_vs_top", ma288[256:288, :], mb288[0:32, :])
        elif (dy, dx) == (-256, 0):
            _compare_strips("macro288_raw_32px_top_vs_bottom", mb288[256:288, :], ma288[0:32, :])
        elif (dy, dx) == (256, 256):
            _compare_strips("macro288_raw_32x32_corner", ma288[256:288, 256:288], mb288[0:32, 0:32])

    exact_zero = max_abs_diff <= thresholds.halo_max_abs_diff_max
    vetoes: List[str] = []
    if not exact_zero:
        seam_lbl = first_violation["seam"] if first_violation else "unknown"
        vetoes.append(
            f"DIAG_HALO_NONZERO_DIFF(max_abs_diff={max_abs_diff:.6g} > "
            f"{thresholds.halo_max_abs_diff_max:.6g} at {seam_lbl})"
        )

    return {
        "mode": mode_a,
        "num_seams_checked": num_seams_checked,
        "exact_zero_diff": exact_zero,
        "max_abs_diff": max_abs_diff,
        "mismatched_elements": mismatched_elements,
        "first_violation": first_violation,
        "passed": exact_zero,
        "veto_reasons": vetoes,
    }


def evaluate_supplementary_diagnostics(
    gt_maps: Dict[str, np.ndarray],
    pr_maps: Dict[str, np.ndarray],
    uv_active: Optional[np.ndarray] = None,
    seam_pairs: Optional[np.ndarray] = None,
    o2_seam_samples: Optional[np.ndarray] = None,
    pages_a: Optional[Union[bytes, bytearray, memoryview, np.ndarray]] = None,
    pages_b: Optional[Union[bytes, bytearray, memoryview, np.ndarray]] = None,
    step_yx: Tuple[int, int] = (0, 256),
    macro_a_288: Optional[np.ndarray] = None,
    macro_b_288: Optional[np.ndarray] = None,
    thresholds: DiagnosticThresholds = DEFAULT_DIAGNOSTIC_THRESHOLDS,
) -> Dict[str, Any]:
    """Run all three OEG-PROC v4 supplementary blind-spot audits in one deterministic pass."""
    g5_rep = audit_deduplicated_g5_seams(
        gt_maps,
        pr_maps,
        seam_pairs=seam_pairs,
        uv_active=uv_active,
        thresholds=thresholds,
    )
    o2_rep = audit_o2_reflected_seams(
        gt_maps,
        pr_maps,
        o2_seam_samples=o2_seam_samples,
        uv_active=uv_active,
        thresholds=thresholds,
    )

    halo_rep: Optional[Dict[str, Any]] = None
    if pages_a is not None or macro_a_288 is not None:
        halo_rep = audit_macro288_halo_consistency(
            pages_a=pages_a,
            pages_b=pages_b,
            step_yx=step_yx,
            macro_a_288=macro_a_288,
            macro_b_288=macro_b_288,
            thresholds=thresholds,
        )

    vetoes: List[str] = list(g5_rep["veto_reasons"]) + list(o2_rep["veto_reasons"])
    if halo_rep is not None:
        vetoes.extend(halo_rep["veto_reasons"])

    return {
        "all_diagnostics_passed": len(vetoes) == 0,
        "veto_reasons": vetoes,
        "dedup_g5": g5_rep,
        "o2_reflected_seams": o2_rep,
        "halo_consistency": halo_rep,
    }
