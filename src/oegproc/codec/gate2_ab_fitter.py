"""Gate 2 Group A & Group B Analysis-by-Synthesis Fitter (`oegproc.codec.gate2_ab_fitter`).

Strictly follows `docs/RESEARCH_PROTOCOL.md`, `docs/MASTER_EXECUTION_PLAN.md` (§S2-2, §S2-3, §S2-5),
and `docs/GATE0_OPERATOR_AND_RATE_CONTRACT.md`:
  1. Zero-PyTorch C++20 Golden Forward Reference First:
     Every macroblock parameter state exports directly to `MacroblockBParamF32` and is verified
     pointwise (`<= 2.0e-6` max abs error over all `288x288x9 = 746,496` values) against
     `eval_macroblock_b_f32_grid` in `oegproc_asset.dll` (`csrc/material_macroblock_b.cpp`).
     Zero whole-macroblock `mean`/`std` normalization; strictly stateless pointwise/local `<= 8 px` evaluation.
  2. 1:1 Line-by-Line Port of Sealed `bc7_bc5_multimode_tail.wgsl` (`ExactSealedBc7Bc5Surrogate`):
     Implements Plane 1 BC5 (`fit_normal` including `1 < span <= 9` roughness-weighted `unit` 1-LSB mode
     and round-to-even `nearest_step` + Turing 16-bit decode) and Plane 0 / Plane 2 BC7
     (`fit_bc7_multimode` principal-axis endpoint pixel selection, shared-index Mode 4/5 `fit_separate`,
     Plane-0 inverse-variance selection + binary-search `refit_color`, Mode 6 `even`/`odd` 4D shared
     `p-bit` + `p.z==0 -> decoded.z==0` dielectric guard, and Pareto dominance selection), verified
     directly against real WebGPU silicon before attaching straight-through estimator (STE) gradients.
  3. Mature Hybrid Second-Order Optimization (`Adam` warmup + `torch.optim.LBFGS` with Strong-Wolfe
     line search + controlled open-loop `B_open` vs post-BC closed-loop `B_postbc` comparison).
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from oegproc import paths
from oegproc.bc_tail.webgpu_bc import (
    decode_macro288_bc_pages_software,
    run_webgpu_bc_tail_batch,
    slice_macro288_to_quadrant_pages,
    stitch_quadrant_pages_to_256,
)
from oegproc.material import (
    MacroblockBParamF32,
    MicroPriorV2,
    canonical_corner_key,
    canonical_edge_key,
    eval_macroblock_b_f32_grid,
    eval_macroblock_b_shared_s3_f32_grid,
    eval_support_s0_grid,
    material_noise2d_grid,
)

# Exact IEEE-754 constants matching `csrc/material_macroblock_b.cpp` & `csrc/material_prior.cpp`
_PI = 3.14159265358979323846
_QUARTER_PI = 0.78539816339744830962
_TURNS_PER_UNIT = 1.0 / 65536.0
_LN2 = 0.69314718
_LN2P5 = 0.91629073
_OCTAVE_SCALE = (1.0, 0.5, 0.25, 0.125)
_CHROMA_R = (1.0, 1.15, 0.85, 1.10, 0.90, 1.12, 0.88, 1.05)
_CHROMA_G = (1.0, 1.00, 1.00, 1.05, 0.95, 0.94, 1.06, 0.98)
_CHROMA_B = (1.0, 0.85, 1.15, 0.85, 1.15, 0.94, 1.06, 0.97)
_DIR_COS16 = (
    1.0, 0.92387953, 0.70710678, 0.38268343,
    0.0, -0.38268343, -0.70710678, -0.92387953,
    -1.0, -0.92387953, -0.70710678, -0.38268343,
    0.0, 0.38268343, 0.70710678, 0.92387953,
)
_DIR_SIN16 = (
    0.0, 0.38268343, 0.70710678, 0.92387953,
    1.0, 0.92387953, 0.70710678, 0.38268343,
    0.0, -0.38268343, -0.70710678, -0.92387953,
    -1.0, -0.92387953, -0.70710678, -0.38268343,
)
_BASE_KX16 = (512, 473, 362, 196, 0, -196, -362, -473, -512, -473, -362, -196, 0, 196, 362, 473)
_BASE_KY16 = (0, 196, 362, 473, 512, 473, 362, 196, 0, -196, -362, -473, -512, -473, -362, -196)
_WIN8 = np.array([0.19509032, 0.55557023, 0.83146961, 0.98078528, 0.98078528, 0.83146961, 0.55557023, 0.19509032], dtype=np.float32)
_LATTICE_OX = (0, 4, 1, 5)
_LATTICE_OY = (0, 1, 4, 5)


@dataclass(frozen=True)
class Gate2FitConfig:
    """Frozen universal quota and solver contract for Gate 2 Group B."""

    s0_max_bytes: int = 320
    s0_max_rings: int = 12
    s0_max_segs: int = 38
    s0_meta_scalars: int = 16
    s1_band_count: int = 4
    s1_phasor_count: int = 16
    s1_max_radius_px: float = 8.0
    s2_latent_dim: int = 64
    s2_cond_band_count: int = 16
    s2_mix_rank: int = 8
    s3_moment_count: int = 8
    s3_edge_count: int = 4

    # Unified 3-stage optimization schedule:
    #   Stage 1: `warmup_adam_iters` first-order Adam warmup
    #   Stage 2: `lbfgs_max_iter` Strong-Wolfe L-BFGS quasi-Newton polishing (shared seed state)
    #   Stage 3: `tail_refine_iters` controlled split (`B_open` open-loop vs `B_postbc` 1:1 BC STE + real WebGPU ranking)
    warmup_adam_iters: int = 80
    lbfgs_max_iter: int = 45
    tail_refine_iters: int = 80
    adam_lr: float = 0.025
    tail_lr: float = 0.010
    grad_clip_norm: float = 2.0
    candidate_checkpoints: Tuple[int, ...] = (20, 40, 60, 80)
    dielectric_floor_u8: int = 5
    enable_s3_canonical_halo: bool = True
    enable_s3_shared_micro: bool = False
    enable_s0_native_search: bool = False
    cpp_parity_tol: float = 2.0e-6


DEFAULT_GATE2_FIT_CONFIG = Gate2FitConfig()


def raw9_float_to_svbrdf_maps(sheet_f32: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert `(H, W, 9)` float32 `[0, 1]` tensor into SVBRDF physical maps."""
    f = np.clip(np.asarray(sheet_f32, dtype=np.float32), 0.0, 1.0)
    if f.ndim != 3 or f.shape[2] != 9:
        raise ValueError(f"Expected (H, W, 9) float32 tensor, got {f.shape}")
    return {
        "albedo": np.clip(f[..., 0:3], 0.0, 1.0),
        "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ao": np.clip(f[..., 5], 0.0, 1.0),
        "rough": np.clip(f[..., 6], 0.03, 1.0),
        "metal": np.clip(f[..., 7], 0.0, 1.0),
        "aux": np.clip(f[..., 8], 0.0, 1.0),
    }


def preprocess_svbrdf_raw9_u8(
    raw_u8: np.ndarray,
    *,
    dielectric_floor_u8: int = 5,
) -> np.ndarray:
    """Universal fixed physical preprocessing (`A1_prep` / `A3_prep_bc`): zero sub-floor dielectric noise."""
    arr = np.asarray(raw_u8, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[2] != 9:
        raise ValueError(f"Expected (H, W, 9) uint8 input, got {arr.shape}")
    arr[..., 7] = np.where(arr[..., 7] <= int(dielectric_floor_u8), np.uint8(0), arr[..., 7])
    return arr


def extract_window512_macro288_sheets(sheet_512: np.ndarray) -> List[np.ndarray]:
    """Slice a `(512, 512, 9)` window into 4 `(288, 288, 9)` macroblock sheets with 16 px Halo."""
    arr = np.asarray(sheet_512)
    if arr.shape != (512, 512, 9):
        raise ValueError(f"Expected (512, 512, 9) window, got {arr.shape}")
    padded = np.pad(arr, ((16, 16), (16, 16), (0, 0)), mode="edge")
    return [np.ascontiguousarray(padded[oy : oy + 288, ox : ox + 288, :]) for oy in (0, 256) for ox in (0, 256)]


def encode_macro288_sheets_through_sealed_bc(
    sheets_4x288: Sequence[np.ndarray],
    *,
    tag_prefix: str = "g2",
) -> Dict[str, Any]:
    """Encode 4 `(288, 288, 9)` macroblocks (`float32` `[0,1]` or `uint8`) via sealed WebGPU BC7/BC5 tail."""
    if len(sheets_4x288) != 4:
        raise ValueError(f"Expected 4 macroblocks for 512x512 window, got {len(sheets_4x288)}")
    cases: List[Dict[str, Any]] = []
    for idx, sh in enumerate(sheets_4x288):
        arr = np.asarray(sh)
        if arr.shape != (288, 288, 9):
            raise ValueError(f"Expected (288, 288, 9) macroblock, got {arr.shape}")
        pages = slice_macro288_to_quadrant_pages(arr)
        if arr.dtype == np.uint8:
            cases.append({"name": f"{tag_prefix}_b{idx}", "pages_u8": pages})
        else:
            cases.append({"name": f"{tag_prefix}_b{idx}", "pages_f32": np.clip(pages, 0.0, 1.0).astype(np.float32)})

    rep = run_webgpu_bc_tail_batch(cases, measure_timing=False)
    blocks_list: List[np.ndarray] = []
    cores_256: List[np.ndarray] = []
    max_hw_sw_diff = 0.0
    for item in rep["items"]:
        blk = item["blocks"]
        hw_dec = item["hw_decoded"]
        sw_dec = decode_macro288_bc_pages_software(blk)
        max_hw_sw_diff = max(max_hw_sw_diff, float(np.max(np.abs(hw_dec - sw_dec))))
        blocks_list.append(blk)
        cores_256.append(stitch_quadrant_pages_to_256(hw_dec))

    top = np.concatenate([cores_256[0], cores_256[1]], axis=1)
    bot = np.concatenate([cores_256[2], cores_256[3]], axis=1)
    full_512 = np.ascontiguousarray(np.concatenate([top, bot], axis=0), dtype=np.float32)
    return {
        "adapter": rep["adapter"],
        "tail_sha256": rep["tail_sha256"],
        "max_hw_vs_sw_decode_diff": max_hw_sw_diff,
        "bc_blocks": blocks_list,
        "reconstructed_512_f32": full_512,
        "maps": raw9_float_to_svbrdf_maps(full_512),
    }


def stitch_macro288_sheets_prebc_to_512(sheets_4x288_f32: Sequence[np.ndarray]) -> np.ndarray:
    """Stitch inner `[16:272, 16:272]` cores of 4 `(288, 288, 9)` sheets into `(512, 512, 9)` float32."""
    cores = [np.clip(np.asarray(s, dtype=np.float32)[16:272, 16:272, :], 0.0, 1.0) for s in sheets_4x288_f32]
    top = np.concatenate([cores[0], cores[1]], axis=1)
    bot = np.concatenate([cores[2], cores[3]], axis=1)
    return np.ascontiguousarray(np.concatenate([top, bot], axis=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Offline C++20 S0 Contour Fitting Bridge (`oegproc_material_offline.dll`)
# ---------------------------------------------------------------------------

def _ensure_offline_s0_dll() -> Path:
    build_dir = paths.REPO_ROOT / "build"
    dll_path = build_dir / "oegproc_material_offline.dll"
    if dll_path.is_file():
        return dll_path
    opencv_dir = Path("D:/Devtool/source/build")
    opencv_bin = opencv_dir / "bin"
    build_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{opencv_bin};D:/Devtool/mingw64/bin;D:/Devtool/cmake/bin;" + env.get("PATH", "")
    subprocess.run(
        [
            "cmake",
            "-S",
            str(paths.REPO_ROOT),
            "-B",
            str(build_dir),
            "-G",
            "MinGW Makefiles",
            "-DOEGPROC_BUILD_OFFLINE_MATERIAL=ON",
            f"-DOpenCV_DIR={opencv_dir.as_posix()}",
            "-DBUILD_TESTING=OFF",
        ],
        cwd=paths.REPO_ROOT,
        env=env,
        timeout=90,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "oegproc_material_offline", "--parallel", "4"],
        cwd=paths.REPO_ROOT,
        env=env,
        timeout=120,
        check=True,
        capture_output=True,
    )
    return dll_path


def _native_s0_support_score(stream: bytes, source_fields: np.ndarray, active: np.ndarray) -> float:
    """Source-only geometry ranking using the actual C++ S0 decoder.

    Explained variance of a two-level partition is an encoder selection
    criterion, NOT a Group B predictor, Judge loss, or capacity bound.
    """
    mask = active[16:272, 16:272]
    if not mask.any():
        return 0.0
    src = source_fields[16:272, 16:272][mask].astype(np.float64)
    sdf = eval_support_s0_grid(stream, -16.0, -16.0, 288, 288)[16:272,16:272,0]
    inside = sdf[mask] > 0.0
    if not inside.any() or inside.all():
        return 0.0
    base = float(np.sum((src-src.mean(axis=0))**2))
    pred = np.where(inside[:,None], src[inside].mean(axis=0), src[~inside].mean(axis=0))
    return float(max(0.0, 1.0 - np.sum((src-pred)**2) / max(base, 1e-12)))


def _native_s0_source_candidates(sheet: np.ndarray, active: np.ndarray, floor: float):
    """Use established OpenCV Otsu/PCA, never Judge or phase-lock masks."""
    fields = sheet.copy()
    rgb = fields[..., :3]
    fields[..., :3] = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    fields[..., 7] = np.where(fields[...,7] <= floor, 0.0, fields[...,7])
    candidate_fields = {
        "luminance_linear": fields[..., :3] @ np.array([.2126,.7152,.0722],np.float32),
        "normal_x": sheet[...,3], "normal_y": sheet[...,4], "ao": sheet[...,5],
        "roughness": sheet[...,6], "metallic": fields[...,7],
    }
    source = np.ascontiguousarray(fields[active], np.float32)
    if len(source) >= 2:
        mean, vec, _ = cv2.PCACompute2(source, None, maxComponents=1)
        proj = cv2.PCAProject(np.ascontiguousarray(fields.reshape(-1,9)), mean, vec).reshape(288,288)
        lo, hi = float(proj[active].min()), float(proj[active].max())
        if hi-lo > 1e-6:
            candidate_fields["physical_pc1"] = np.clip((proj-lo)/(hi-lo),0.0,1.0)
    candidates = []
    for name, field in candidate_fields.items():
        z = field[active]
        if len(z) == 0 or np.ptp(z) < .015:
            continue
        u8 = np.round(np.clip(z,0.,1.)*255.).astype(np.uint8)
        threshold, _ = cv2.threshold(u8.reshape(-1,1), 0, 255, cv2.THRESH_BINARY|cv2.THRESH_OTSU)
        iso = (float(threshold)+.5)/255.0
        # Both polarities describe the same source partition, but the native
        # even-odd ring topology can spend fewer bytes in either orientation.
        candidates.append((name+":high", field, iso))
        candidates.append((name+":low", 1.0-field, 1.0-iso))
    return fields, candidates


def fit_macroblock_s0_stream(
    sheet_288_f32: np.ndarray,
    active_288: np.ndarray,
    *,
    max_bytes: int = 320,
    dielectric_floor: float = 5.0 / 255.0,
    native_candidate_selection: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    """Extract <= 320 B S0 chained quadratic curve stream via OpenCV 4.6.0 + msdfgen v1.13."""
    dll_path = _ensure_offline_s0_dll()
    guards = []
    if hasattr(os, "add_dll_directory"):
        for extra in (Path("D:/Devtool/source/build/bin"), Path("D:/Devtool/mingw64/bin")):
            if extra.is_dir():
                guards.append(os.add_dll_directory(str(extra)))
    offline = ct.CDLL(str(dll_path))
    try:
        offline.oegproc_fit_support_s0.argtypes = [
            ct.POINTER(ct.c_float),
            ct.c_int32,
            ct.c_int32,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            ct.POINTER(ct.c_uint8),
            ct.c_int32,
        ]
        offline.oegproc_fit_support_s0.restype = ct.c_int32

        rgb = sheet_288_f32[..., 0:3]
        lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
        rough = sheet_288_f32[..., 6].astype(np.float32)
        met = sheet_288_f32[..., 7].astype(np.float32)
        act = active_288.astype(bool)
        if not np.any(act):
            return b"", {"selected_field": "empty", "bytes": 0, "rings": 0, "segs": 0}

        candidates: List[Tuple[str, np.ndarray, float, float]] = []
        met_clean = np.where(met > dielectric_floor, met, 0.0).astype(np.float32)
        if float(np.max(met_clean[act])) > dielectric_floor:
            pos_vals = met_clean[act & (met_clean > dielectric_floor)]
            iso_m = float(max(dielectric_floor + 0.004, min(0.35, 0.5 * float(np.median(pos_vals)))))
            gx_m = cv2.Sobel(met_clean, cv2.CV_32F, 1, 0, ksize=3)
            gy_m = cv2.Sobel(met_clean, cv2.CV_32F, 0, 1, ksize=3)
            score_m = float(np.percentile(np.hypot(gx_m, gy_m)[act], 97.0)) * 2.5
            candidates.append(("metallic", met_clean, iso_m, score_m))

        if float(np.std(lum[act])) > 0.015:
            gx_l = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
            gy_l = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
            score_l = float(np.percentile(np.hypot(gx_l, gy_l)[act], 97.0))
            candidates.append(("luminance", lum, float(np.median(lum[act])), score_l))

        if float(np.std(rough[act])) > 0.015:
            gx_r = cv2.Sobel(rough, cv2.CV_32F, 1, 0, ksize=3)
            gy_r = cv2.Sobel(rough, cv2.CV_32F, 0, 1, ksize=3)
            score_r = float(np.percentile(np.hypot(gx_r, gy_r)[act], 97.0)) * 0.85
            candidates.append(("roughness", rough, float(np.median(rough[act])), score_r))

        def native_fit(fld, iso):
            fld_c = np.ascontiguousarray(np.clip(fld, 0.0, 1.0), dtype=np.float32)
            out_buf = (ct.c_uint8 * int(max_bytes))()
            nb = int(offline.oegproc_fit_support_s0(
                fld_c.ctypes.data_as(ct.POINTER(ct.c_float)), 288, 288, float(iso),
                1.15, 4.0, out_buf, int(max_bytes)))
            return bytes(out_buf[:nb]) if 28 <= nb <= max_bytes else b""

        candidates.sort(key=lambda item: item[3], reverse=True)
        baseline = b""
        baseline_info = {"selected_field": "none", "bytes": 0, "rings": 0, "segs": 0}
        for tag, fld, iso, score in candidates:
            stream = native_fit(fld, iso)
            if stream:
                baseline = stream
                baseline_info = {"selected_field": tag, "score": round(score, 5), "iso": round(iso, 5),
                                 "bytes": len(stream), "rings": int(stream[0]), "segs": int(stream[1])}
                break
        if not native_candidate_selection:
            return baseline, baseline_info

        # P2: fixed candidate set, actual native fitted streams, unchanged
        # record limits. Compare using source-only decoded support, then run
        # the same full optimizer and genuine BC tail on the selected stream.
        source_fields, alternatives = _native_s0_source_candidates(sheet_288_f32, act, dielectric_floor)
        base_rank = _native_s0_support_score(baseline, source_fields, act)
        ranked = [(baseline, dict(baseline_info, support_rank=base_rank, kind="baseline"))]
        for name, field, iso in alternatives:
            stream = native_fit(field, iso)
            if stream:
                rank = _native_s0_support_score(stream, source_fields, act)
                ranked.append((stream, {"selected_field": "otsu:"+name, "iso": round(iso, 5),
                                       "bytes": len(stream), "rings": int(stream[0]), "segs": int(stream[1]),
                                       "support_rank": rank, "kind": "native_search"}))
        ranked.sort(key=lambda x: x[1]["support_rank"], reverse=True)
        stream, chosen = ranked[0]
        return stream, dict(chosen, baseline_support_rank=base_rank,
                            ranked_native_candidates=[info for _, info in ranked])
    finally:
        ct.windll.kernel32.FreeLibrary(ct.c_void_p(offline._handle))
        for g in guards:
            g.close()


# ---------------------------------------------------------------------------
# Bit-Exact Vendor-Independent Math Primitives (Matching `csrc/*.cpp` 1:1)
# ---------------------------------------------------------------------------

def _sincos_turns_scalar(turns: float) -> Tuple[float, float]:
    """Python scalar mirror of `sincos_turns` in `csrc/material_macroblock_b.cpp`."""
    t = float(turns)
    u = t - math.floor(t)
    u8 = u * 8.0
    oct_i = int(math.floor(u8)) & 7
    frac = u8 - float(oct_i)
    if (oct_i & 1) != 0:
        frac = 1.0 - frac
    x = _QUARTER_PI * frac
    x2 = x * x
    s = x * (1.0 + x2 * (-1.66666667e-1 + x2 * (8.33333333e-3 + x2 * (-1.98412698e-4 + x2 * 2.75573192e-6))))
    c = 1.0 + x2 * (-0.5 + x2 * (4.16666667e-2 + x2 * (-1.38888889e-3 + x2 * 2.48015873e-5)))
    swap_sc = ((oct_i + 1) & 2) != 0
    cs = s if swap_sc else c
    sn = c if swap_sc else s
    if ((oct_i + 2) & 4) != 0:
        cs = -cs
    if (oct_i & 4) != 0:
        sn = -sn
    return float(np.float32(sn)), float(np.float32(cs))


def _sincos_turns_torch(turns: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch mirror of `sincos_turns`: exact octant-folded forward + analytic `2*pi` derivative!"""
    with torch.no_grad():
        u = turns - torch.floor(turns)
        u8 = u * 8.0
        oct_f = torch.floor(u8)
        oct_i = torch.remainder(oct_f.to(torch.int64), 8)
        frac = u8 - oct_f
        odd_m = (oct_i & 1) != 0
        frac = torch.where(odd_m, 1.0 - frac, frac)
        x = float(_QUARTER_PI) * frac
        x2 = x * x
        s = x * (1.0 + x2 * (-1.66666667e-1 + x2 * (8.33333333e-3 + x2 * (-1.98412698e-4 + x2 * 2.75573192e-6))))
        c = 1.0 + x2 * (-0.5 + x2 * (4.16666667e-2 + x2 * (-1.38888889e-3 + x2 * 2.48015873e-5)))
        swap_m = ((oct_i + 1) & 2) != 0
        cs = torch.where(swap_m, s, c)
        sn = torch.where(swap_m, c, s)
        cs = torch.where(((oct_i + 2) & 4) != 0, -cs, cs)
        sn = torch.where((oct_i & 4) != 0, -sn, sn)
    ang = (2.0 * _PI) * turns
    sn_diff = torch.sin(ang)
    cs_diff = torch.cos(ang)
    return sn_diff + (sn - sn_diff).detach(), cs_diff + (cs - cs_diff).detach()


def _exp_neg_torch(y: torch.Tensor) -> torch.Tensor:
    """Differentiable PyTorch mirror of `exp_neg` in `csrc/material_macroblock_b.cpp`."""
    yc = torch.clamp(y, 0.0, 80.0)
    with torch.no_grad():
        k_f = torch.floor(yc * 1.44269504)
        r = yc - k_f * 0.69314718
        p = 1.0 + r * (
            -1.0
            + r
            * (
                0.5
                + r
                * (
                    -1.66666667e-1
                    + r * (4.16666667e-2 + r * (-8.33333333e-3 + r * (1.38888889e-3 + r * (-1.98412698e-4 + r * 2.48015873e-5))))
                )
            )
        )
        val = torch.where(k_f >= 126.0, torch.zeros_like(p), p * torch.pow(2.0, -k_f))
    smooth = torch.exp(-yc)
    return smooth + (val - smooth).detach()


def _add_linear_rgb_detail_torch(base_srgb: torch.Tensor, detail_linear: torch.Tensor) -> torch.Tensor:
    """Match material_physical_units.h: decode code values, add linear detail, encode."""
    base = torch.clamp(base_srgb, 0.0, 1.0)
    linear = torch.where(base <= 0.04045, base / 12.92, torch.pow((base + 0.055) / 1.055, 2.4))
    linear = torch.clamp(linear + detail_linear, 0.0, 1.0)
    # Clamp the inactive power branch away from zero to keep its gradient finite.
    encoded = 1.055 * torch.pow(torch.clamp_min(linear, 0.0031308), 1.0 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, 12.92 * linear, encoded)


def _add_prior_to_height_slope_torch(
    normal_component: torch.Tensor, normal_z: torch.Tensor, prior_slope: torch.Tensor, height_slope: torch.Tensor
) -> torch.Tensor:
    """Training slope +Nxy/Nz is the negative of the existing S3 height slope."""
    return (-normal_component / normal_z) - prior_slope + height_slope


def _hermite01_torch(t: torch.Tensor) -> torch.Tensor:
    c = torch.clamp(t, 0.0, 1.0)
    return (c * c) * (3.0 - 2.0 * c)


def _softsign_torch(u: torch.Tensor) -> torch.Tensor:
    return u / (1.0 + torch.abs(u))


def _poly_exp4_torch(v: torch.Tensor) -> torch.Tensor:
    x = v * 0.25
    p = x * (1.0 / 720.0) + (1.0 / 120.0)
    p = p * x + (1.0 / 24.0)
    p = p * x + (1.0 / 6.0)
    p = p * x + 0.5
    p = p * x + 1.0
    p = p * x + 1.0
    p2 = p * p
    return p2 * p2


def _modulate_w0_torch(base_w0: torch.Tensor, z_s: torch.Tensor) -> torch.Tensor:
    w = torch.clamp(base_w0, 1.0e-4, 1.0 - 1.0e-4)
    tilt = _poly_exp4_torch(1.5 * z_s)
    num = w * tilt
    return num / (num + (1.0 - w))


def _mix_u32_np(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.uint32, copy=True)
    u ^= u >> np.uint32(16)
    u = (u.astype(np.uint64) * np.uint64(0x7FEB352D) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    u ^= u >> np.uint32(15)
    u = (u.astype(np.uint64) * np.uint64(0x846CA68B) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    u ^= u >> np.uint32(16)
    return u


def _node_hash_np(seed: int, tag: int, bx: np.ndarray, by: np.ndarray, dim: int) -> np.ndarray:
    h = np.uint32(int(seed) & 0xFFFFFFFF) ^ np.uint32((int(tag) * 0x9E3779B9) & 0xFFFFFFFF)
    bx_u = bx.astype(np.int32).view(np.uint32)
    by_u = by.astype(np.int32).view(np.uint32)
    h1 = _mix_u32_np(np.uint32(h) ^ bx_u)
    h2 = _mix_u32_np(h1 ^ by_u)
    s3 = np.uint32((int(dim) * 0x85EBCA6B) & 0xFFFFFFFF)
    return _mix_u32_np(h2 ^ s3)


def _uniform_01_np(h: np.ndarray) -> np.ndarray:
    return ((h >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)


def _normal_draw_np(seed: int, tag: int, bx: np.ndarray, by: np.ndarray, dim: int) -> np.ndarray:
    h0 = _node_hash_np(seed, tag, bx, by, 2 * dim)
    h1 = _node_hash_np(seed, tag, bx, by, 2 * dim + 1)
    u0 = (((h0 & np.uint32(65535)).astype(np.int32) - np.int32(32768)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 32768.0)
    u1 = ((((h0 >> np.uint32(16)) & np.uint32(65535)).astype(np.int32) - np.int32(32768)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 32768.0)
    u2 = (((h1 & np.uint32(65535)).astype(np.int32) - np.int32(32768)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 32768.0)
    u3 = ((((h1 >> np.uint32(16)) & np.uint32(65535)).astype(np.int32) - np.int32(32768)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 32768.0)
    s = np.float32(0.86602540) * (u0 + u1 + u2 + u3)
    return (s * (np.float32(0.94897168) + np.float32(0.01866483) * (s * s))).astype(np.float32)


def _fastnoise_phase_perturbation_np(seed: int, gx: np.ndarray, gy: np.ndarray, log_cell: int) -> np.ndarray:
    """Exact FastNoiseLite integer-lattice Hermite Value perturbation matching `material_band.cpp`."""
    cell = 1 << int(log_cell)
    mask = np.uint32(cell - 1)
    gx_i = gx.astype(np.int32)
    gy_i = gy.astype(np.int32)
    rx = (gx_i.view(np.uint32) & mask).astype(np.int32)
    ry = (gy_i.view(np.uint32) & mask).astype(np.int32)
    ix = (gx_i - rx) // cell
    iy = (gy_i - ry) // cell

    def _lv(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        xu = x_arr.astype(np.int32).view(np.uint32).astype(np.uint64)
        yu = y_arr.astype(np.int32).view(np.uint32).astype(np.uint64)
        px = (xu * np.uint64(501125321)) & np.uint64(0xFFFFFFFF)
        py = (yu * np.uint64(1136930381)) & np.uint64(0xFFFFFFFF)
        h = ((np.uint64(int(seed) & 0xFFFFFFFF) ^ px ^ py) * np.uint64(0x27D4EB2D)) & np.uint64(0xFFFFFFFF)
        h = (h * h) & np.uint64(0xFFFFFFFF)
        h = (h ^ ((h << np.uint64(19)) & np.uint64(0xFFFFFFFF))).astype(np.uint32)
        return h.view(np.int32).astype(np.float32) * np.float32(2.0 ** -31)

    tx = rx.astype(np.float32) / np.float32(cell)
    ty = ry.astype(np.float32) / np.float32(cell)
    sx = (tx * tx) * (np.float32(3.0) - np.float32(2.0) * tx)
    sy = (ty * ty) * (np.float32(3.0) - np.float32(2.0) * ty)
    v00 = _lv(ix, iy)
    v10 = _lv(ix + 1, iy)
    v01 = _lv(ix, iy + 1)
    v11 = _lv(ix + 1, iy + 1)
    r0 = v00 + (v10 - v00) * sx
    r1 = v01 + (v11 - v01) * sx
    return (r0 + (r1 - r0) * sy).astype(np.float32)


def _eval_lobe_weight_det_np(
    cx_q8: int,
    cy_q8: int,
    region_spec: int,
    weight_q8: int,
    lx: np.ndarray,
    ly: np.ndarray,
    s0_sdf: np.ndarray,
) -> np.ndarray:
    """Exact NumPy precomputation of `eval_lobe_weight_det` in `csrc/material_macroblock_b.cpp`."""
    base_w = np.float32(weight_q8) / np.float32(255.0)
    mode = int(region_spec) & 3
    if mode == 0:
        atten = (int(region_spec) >> 2) & 0x3F
        return np.full(lx.shape, base_w / (1.0 + 0.125 * float(atten)), dtype=np.float32)

    def _cos_half_turn(arr: np.ndarray) -> np.ndarray:
        t_arr = (0.5 * arr).astype(np.float32)
        u = t_arr - np.floor(t_arr)
        u8 = u * np.float32(8.0)
        oct_f = np.floor(u8)
        oct_i = (oct_f.astype(np.int32)) & 7
        frac = u8 - oct_f
        frac = np.where((oct_i & 1) != 0, np.float32(1.0) - frac, frac)
        x = np.float32(_QUARTER_PI) * frac
        x2 = x * x
        s = x * (1.0 + x2 * (-1.66666667e-1 + x2 * (8.33333333e-3 + x2 * (-1.98412698e-4 + x2 * 2.75573192e-6))))
        c = 1.0 + x2 * (-0.5 + x2 * (4.16666667e-2 + x2 * (-1.38888889e-3 + x2 * 2.48015873e-5)))
        cs = np.where(((oct_i + 1) & 2) != 0, s, c)
        cs = np.where(((oct_i + 2) & 4) != 0, -cs, cs)
        return cs.astype(np.float32)

    if mode == 1:
        d0 = np.float32(-4.0 + float((int(region_spec) >> 2) & 0x1F) * (8.0 / 31.0))
        half_w = np.float32(2.0 if (int(region_spec) & 0x80) != 0 else 1.0)
        t = np.abs(s0_sdf - d0) / half_w
        c_t = _cos_half_turn(np.minimum(t, np.float32(1.0)))
        return np.where(t >= 1.0, np.float32(0.0), base_w * (np.float32(0.5) + np.float32(0.5) * c_t)).astype(np.float32)
    if mode == 2:
        width = np.float32(1.0 + 0.25 * float((int(region_spec) >> 2) & 0x1F))
        signed_d = -s0_sdf if (int(region_spec) & 0x80) != 0 else s0_sdf
        c = np.clip(np.float32(0.5) + np.float32(0.5) * (signed_d / width), np.float32(0.0), np.float32(1.0))
        return (base_w * (c * c) * (np.float32(3.0) - np.float32(2.0) * c)).astype(np.float32)
    cx = np.float32(-16.0 + float(cx_q8) * (288.0 / 255.0))
    cy = np.float32(-16.0 + float(cy_q8) * (288.0 / 255.0))
    rad = np.float32(4.0 + 2.0 * float((int(region_spec) >> 2) & 0x3F))
    dx = lx - cx
    dy = ly - cy
    q = (dx * dx + dy * dy) / (rad * rad)
    c_q = _cos_half_turn(np.minimum(q, np.float32(1.0)))
    return np.where(q >= 1.0, np.float32(0.0), base_w * (np.float32(0.5) + np.float32(0.5) * c_q)).astype(np.float32)


class DifferentiableMicroPriorV2Sheet(nn.Module):
    """Exact PyTorch CUDA replica of `oegproc_eval_micro_prior_v2_f32` (`<= 1.91e-6` vs C++20)."""

    def __init__(
        self,
        prior_v2: MicroPriorV2,
        *,
        seed: int,
        rough_bin: int,
        origin: Tuple[int, int],
        height: int = 288,
        width: int = 288,
        local0: Tuple[int, int] = (-16, -16),
        device: torch.device,
    ) -> None:
        super().__init__()
        self._native_prior = prior_v2
        self._rough_bin = int(rough_bin)
        raw_f = np.frombuffer(prior_v2.payload_bytes, dtype="<f4").copy()
        prior_w = raw_f[0:64].reshape(2, 32)[int(rough_bin)]
        gsm_p = raw_f[64 : 64 + 384].reshape(32, 3, 4)
        tril = raw_f[448 : 448 + 22176].reshape(32, 3, 231)
        L_mats = np.zeros((32, 3, 21, 21), dtype=np.float32)
        rows, cols = np.tril_indices(21)
        L_mats[:, :, rows, cols] = tril
        cross_p = raw_f[22624 : 22624 + 84672].reshape(32, 2, 3, 21, 21)

        self.register_buffer("pi_k", torch.tensor(prior_w, dtype=torch.float32, device=device))
        self.register_buffer("gsm_p", torch.tensor(gsm_p, dtype=torch.float32, device=device))
        self.register_buffer("L_mats", torch.tensor(L_mats, dtype=torch.float32, device=device))
        self.register_buffer("cross_p", torch.tensor(cross_p, dtype=torch.float32, device=device))

        ly, lx = np.meshgrid(
            np.arange(local0[1], local0[1] + height, dtype=np.int32),
            np.arange(local0[0], local0[0] + width, dtype=np.int32),
            indexing="ij",
        )
        gy = int(origin[1]) + ly
        gx = int(origin[0]) + lx

        wm_list = []
        ps0_list, ps1_list, ps2_list = [], [], []
        self._num_lattices = 4
        self._height = height
        self._width = width

        for m in range(4):
            sx_c = gx - _LATTICE_OX[m]
            sy_c = gy - _LATTICE_OY[m]
            lx_m = (sx_c.view(np.uint32) & np.uint32(7)).astype(np.int32)
            ly_m = (sy_c.view(np.uint32) & np.uint32(7)).astype(np.int32)
            bx_m = (sx_c - lx_m) // 8
            by_m = (sy_c - ly_m) // 8
            wm_list.append(_WIN8[lx_m] * _WIN8[ly_m])

            qx = (lx_m >> 2) & 1
            qy = (ly_m >> 2) & 1
            qid = (qy * 2 + qx).astype(np.int32)
            rx = (lx_m >> 1) & 1
            ry = (ly_m >> 1) & 1
            rid = (ry * 2 + rx).astype(np.int32)
            px = lx_m & 1
            py = ly_m & 1

            psx0, psy0 = (1 - 2 * qx).astype(np.float32), (1 - 2 * qy).astype(np.float32)
            psx1, psy1 = (1 - 2 * rx).astype(np.float32), (1 - 2 * ry).astype(np.float32)
            psx2, psy2 = (1 - 2 * px).astype(np.float32), (1 - 2 * py).astype(np.float32)
            ps0_list.append(np.stack([psx0, psy0, psx0 * psy0], axis=-1))
            ps1_list.append(np.stack([psx1, psy1, psx1 * psy1], axis=-1))
            ps2_list.append(np.stack([psx2, psy2, psx2 * psy2], axis=-1))

            bx_min, bx_max = int(bx_m.min()), int(bx_m.max())
            by_min, by_max = int(by_m.min()), int(by_m.max())
            bw = bx_max - bx_min + 1
            bh = by_max - by_min + 1
            by_g, bx_g = np.meshgrid(
                np.arange(by_min, by_max + 1, dtype=np.int32),
                np.arange(bx_min, bx_max + 1, dtype=np.int32),
                indexing="ij",
            )
            b_flat_idx = (by_m - by_min) * bw + (bx_m - bx_min)

            u_arch_b = _uniform_01_np(_node_hash_np(seed, m * 16 + 1, bx_g, by_g, 0)).reshape(bh * bw)
            u_c0_b = _uniform_01_np(_node_hash_np(seed, m * 16 + 2, bx_g, by_g, 0)).reshape(bh * bw)
            z0_b = np.stack([_normal_draw_np(seed, m * 16 + 3, bx_g, by_g, d).reshape(bh * bw) for d in range(21)], axis=-1)
            e0_b = np.minimum(np.sum(z0_b * z0_b, axis=-1) * np.float32(1.0 / 21.0), np.float32(16.0))
            u_c1_q = np.stack([_uniform_01_np(_node_hash_np(seed, m * 16 + 4 + q, bx_g, by_g, 100)).reshape(bh * bw) for q in range(4)], axis=1)
            z1_q = np.stack(
                [np.stack([_normal_draw_np(seed, m * 16 + 4 + q, bx_g, by_g, d).reshape(bh * bw) for d in range(21)], axis=-1) for q in range(4)],
                axis=1,
            )
            e1_q = np.minimum(np.sum(z1_q * z1_q, axis=-1) * np.float32(1.0 / 21.0), np.float32(16.0))
            u_c2_l = np.stack([_uniform_01_np(_node_hash_np(seed, m * 256 + 64 + lf, bx_g, by_g, 100)).reshape(bh * bw) for lf in range(16)], axis=1)
            z2_l = np.stack(
                [np.stack([_normal_draw_np(seed, m * 256 + 64 + lf, bx_g, by_g, d).reshape(bh * bw) for d in range(21)], axis=-1) for lf in range(16)],
                axis=1,
            )

            self.register_buffer(f"_ua_{m}", torch.tensor(u_arch_b, dtype=torch.float32, device=device))
            self.register_buffer(f"_uc0_{m}", torch.tensor(u_c0_b, dtype=torch.float32, device=device))
            self.register_buffer(f"_z0_{m}", torch.tensor(z0_b, dtype=torch.float32, device=device))
            self.register_buffer(f"_e0_{m}", torch.tensor(e0_b, dtype=torch.float32, device=device))
            self.register_buffer(f"_uc1_{m}", torch.tensor(u_c1_q, dtype=torch.float32, device=device))
            self.register_buffer(f"_z1_{m}", torch.tensor(z1_q, dtype=torch.float32, device=device))
            self.register_buffer(f"_e1_{m}", torch.tensor(e1_q, dtype=torch.float32, device=device))
            self.register_buffer(f"_uc2_{m}", torch.tensor(u_c2_l, dtype=torch.float32, device=device))
            self.register_buffer(f"_z2_{m}", torch.tensor(z2_l, dtype=torch.float32, device=device))
            self.register_buffer(f"_bidx_{m}", torch.tensor(b_flat_idx.reshape(-1), dtype=torch.long, device=device))
            self.register_buffer(f"_qidx_{m}", torch.tensor(qid.reshape(-1), dtype=torch.long, device=device))
            self.register_buffer(f"_lidx_{m}", torch.tensor((qid * 4 + rid).reshape(-1), dtype=torch.long, device=device))

        wm_stack = np.stack(wm_list, axis=0)
        wm_norm = wm_stack / np.sqrt(np.sum(wm_stack * wm_stack, axis=0, keepdims=True))
        self.register_buffer("w_lat", torch.tensor(wm_norm, dtype=torch.float32, device=device))
        self.register_buffer("ps0", torch.tensor(np.stack(ps0_list, axis=0), dtype=torch.float32, device=device))
        self.register_buffer("ps1", torch.tensor(np.stack(ps1_list, axis=0), dtype=torch.float32, device=device))
        self.register_buffer("ps2", torch.tensor(np.stack(ps2_list, axis=0), dtype=torch.float32, device=device))

    def forward(self, z_raw: torch.Tensor) -> torch.Tensor:
        z = torch.clamp(z_raw, -1.0, 1.0)
        weights_k = self.pi_k * _poly_exp4_torch(4.0 * z[0:32])
        probs_k = weights_k / torch.sum(weights_k)
        cdf = torch.cumsum(probs_k, dim=0)
        # Hard selections are noncontinuous, so even a 1-ULP difference in
        # GPU division or reduction can select an entirely different GSM
        # component. Reuse the exact native tables, independent of smooth
        # Torch backward. This transfers only 128 floats per prior sheet.
        with torch.no_grad():
            cdf_np, w0_np = self._native_prior.hard_sampling_tables_f32(
                z.detach().cpu().numpy(), self._rough_bin)
            hard_cdf = torch.as_tensor(cdf_np, device=z.device)
            hard_w0 = torch.as_tensor(w0_np, device=z.device)

        rb_skew = _poly_exp4_torch(0.35 * z[63])
        inv_rb = 1.0 / rb_skew
        diag_gains: List[torch.Tensor] = []
        for s in range(3):
            og = _poly_exp4_torch(_LN2 * z[32 + 3 * s : 35 + 3 * s])
            cg5 = _poly_exp4_torch(_LN2P5 * z[41 + 5 * s : 46 + 5 * s])
            ch_g = torch.stack([cg5[0] * rb_skew, cg5[0], cg5[0] * inv_rb, cg5[1], cg5[2], cg5[3], cg5[4]])
            diag_gains.append((og[:, None] * ch_g[None, :]).reshape(21))
        dg0, dg1, dg2 = diag_gains[0], diag_gains[1], diag_gains[2]
        beta0 = 1.0 + 0.5 * z[56]
        beta1 = 1.0 + 0.5 * z[57]

        q_signs = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], dtype=torch.float32, device=z.device)
        f7 = torch.zeros((self._height * self._width, 7), dtype=torch.float32, device=z.device)

        for m in range(self._num_lattices):
            ua = getattr(self, f"_ua_{m}")
            uc0 = getattr(self, f"_uc0_{m}")
            z0 = getattr(self, f"_z0_{m}")
            e0 = getattr(self, f"_e0_{m}")
            uc1 = getattr(self, f"_uc1_{m}")
            z1 = getattr(self, f"_z1_{m}")
            e1 = getattr(self, f"_e1_{m}")
            uc2 = getattr(self, f"_uc2_{m}")
            z2 = getattr(self, f"_z2_{m}")

            cond = ua[:, None] < hard_cdf[None, :-1]
            any_hit = cond.any(dim=1)
            first_hit = torch.argmax(cond.to(torch.int32), dim=1)
            k_idx = torch.where(any_hit, first_hit, torch.full_like(first_hit, 31))
            onehot_hard = F.one_hot(k_idx, num_classes=32).to(torch.float32)
            cdf_pad = torch.cat([torch.zeros(1, device=z.device), cdf[:-1]])
            mid = 0.5 * (cdf_pad + cdf)
            width = torch.clamp(probs_k, min=0.02)
            onehot_soft = torch.softmax(-torch.square((ua[:, None] - mid[None, :]) / width[None, :]), dim=-1)
            # Exact hard forward; unchanged STE backward.
            w_arch = onehot_hard + (onehot_soft - onehot_soft.detach())

            g0 = w_arch @ self.gsm_p[:, 0, :]
            w0_0 = _modulate_w0_torch(g0[:, 0], z[58])
            sel0_s = torch.sigmoid((w0_0 - uc0) * 18.0)
            sel0 = (uc0 < hard_w0[k_idx,0]).to(torch.float32) + (sel0_s - sel0_s.detach())
            scale0 = sel0 * g0[:, 1] + (1.0 - sel0) * g0[:, 2]
            L0 = torch.einsum("bk,kij->bij", w_arch, self.L_mats[:, 0])
            chol0 = torch.bmm(L0, z0.unsqueeze(-1)).squeeze(-1)
            u0 = dg0[None, :] * (scale0[:, None] * chol0)

            g1 = w_arch @ self.gsm_p[:, 1, :]
            w0_1 = _modulate_w0_torch(g1[:, 0], z[59])[:, None]
            vol1 = torch.sqrt(1.0 + torch.clamp(g1[:, 3], min=0.0) * e0)[:, None]
            sel1_s = torch.sigmoid((w0_1 - uc1) * 18.0)
            sel1 = (uc1 < hard_w0[k_idx,1][:, None]).to(torch.float32) + (sel1_s - sel1_s.detach())
            scale1 = (sel1 * g1[:, 1:2] + (1.0 - sel1) * g1[:, 2:3]) * vol1
            P0 = torch.einsum("bk,kcij->bcij", w_arch, self.cross_p[:, 0])
            M0_q = P0[:, None, 0] + q_signs[None, :, 0, None, None] * P0[:, None, 1] + q_signs[None, :, 1, None, None] * P0[:, None, 2]
            pred1 = torch.einsum("bqij,bj->bqi", M0_q, u0)
            L1 = torch.einsum("bk,kij->bij", w_arch, self.L_mats[:, 1])
            chol1 = torch.einsum("bij,bqj->bqi", L1, z1)
            u1 = beta0 * pred1 + dg1[None, None, :] * (scale1[:, :, None] * chol1)

            g2 = w_arch @ self.gsm_p[:, 2, :]
            w0_2 = _modulate_w0_torch(g2[:, 0], z[60])[:, None]
            e1_leaf = e1.repeat_interleave(4, dim=1)
            vol2 = torch.sqrt(1.0 + torch.clamp(g2[:, 3], min=0.0)[:, None] * e1_leaf)
            sel2_s = torch.sigmoid((w0_2 - uc2) * 18.0)
            sel2 = (uc2 < hard_w0[k_idx,2][:, None]).to(torch.float32) + (sel2_s - sel2_s.detach())
            scale2 = (sel2 * g2[:, 1:2] + (1.0 - sel2) * g2[:, 2:3]) * vol2
            P1 = torch.einsum("bk,kcij->bcij", w_arch, self.cross_p[:, 1])
            r_signs = q_signs.repeat(4, 1)
            M1_l = P1[:, None, 0] + r_signs[None, :, 0, None, None] * P1[:, None, 1] + r_signs[None, :, 1, None, None] * P1[:, None, 2]
            u1_leaf = u1.repeat_interleave(4, dim=1)
            pred2 = torch.einsum("blij,blj->bli", M1_l, u1_leaf)
            L2 = torch.einsum("bk,kij->bij", w_arch, self.L_mats[:, 2])
            chol2 = torch.einsum("bij,blj->bli", L2, z2)
            u2 = beta1 * pred2 + dg2[None, None, :] * (scale2[:, :, None] * chol2)

            bidx = getattr(self, f"_bidx_{m}")
            qidx = getattr(self, f"_qidx_{m}")
            lidx = getattr(self, f"_lidx_{m}")
            u0_px = u0[bidx].view(-1, 3, 7)
            u1_px = u1[bidx, qidx].view(-1, 3, 7)
            u2_px = u2[bidx, lidx].view(-1, 3, 7)
            d_sum = torch.sum(
                self.ps0[m].view(-1, 3, 1) * u0_px + self.ps1[m].view(-1, 3, 1) * u1_px + self.ps2[m].view(-1, 3, 1) * u2_px,
                dim=1,
            )
            f7 = f7 + self.w_lat[m].view(-1, 1) * (0.5 * d_sum)

        luma_micro = (f7[:, 0] + f7[:, 1] + f7[:, 2]) * (1.0 / 3.0)
        gate_sig = 0.5 * luma_micro - 0.5 * f7[:, 6]
        out9 = torch.cat([f7, ((0.25 * z[61]) * gate_sig)[:, None], ((0.25 * z[62]) * luma_micro)[:, None]], dim=-1)
        return out9.view(self._height, self._width, 9)


# ---------------------------------------------------------------------------
# 1:1 Line-by-Line Port of Sealed `bc7_bc5_multimode_tail.wgsl` + STE
# ---------------------------------------------------------------------------

class ExactSealedBc7Bc5Surrogate(nn.Module):
    """Bit-faithful PyTorch port of `runtime_wgsl/bc7_bc5_multimode_tail.wgsl` (`1..406`) + STE."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("bc5_w0_8", torch.tensor([257, 0, 221, 185, 144, 113, 72, 36], dtype=torch.int64, device=device))
        self.register_buffer("bc5_w1_8", torch.tensor([0, 257, 36, 72, 113, 144, 185, 221], dtype=torch.int64, device=device))
        self.register_buffer("bc5_w0_6", torch.tensor([257, 0, 209, 161, 96, 48, 0, 0], dtype=torch.int64, device=device))
        self.register_buffer("bc5_w1_6", torch.tensor([0, 257, 48, 96, 161, 209, 0, 0], dtype=torch.int64, device=device))
        self.register_buffer("bc5_codes", torch.tensor([0, 2, 3, 4, 5, 6, 7, 1], dtype=torch.int64, device=device))
        self.register_buffer("w2", torch.tensor([0, 21, 43, 64], dtype=torch.int64, device=device))
        self.register_buffer("w3", torch.tensor([0, 9, 18, 27, 37, 46, 55, 64], dtype=torch.int64, device=device))
        self.register_buffer(
            "w4",
            torch.tensor([0, 4, 9, 13, 17, 21, 26, 30, 34, 39, 43, 47, 51, 55, 60, 64], dtype=torch.int64, device=device),
        )
        # Hardware Khronos BC7 Mode-6 4-bit weight table (`aWeight4[9] == 38`, whereas WGSL `fit_mode6` uses `39` for internal SSE)
        self.register_buffer(
            "w4_hw",
            torch.tensor([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], dtype=torch.int64, device=device),
        )
        self.register_buffer("idx16_range", torch.arange(16, dtype=torch.int64, device=device)[None, :])

    def _encode_bc5(self, rg_f32: torch.Tensor, rough_f32: torch.Tensor) -> torch.Tensor:
        """Exact port of `fit_normal` (`bc7_bc5_multimode_tail.wgsl:31-94`) + Turing 16-bit decode."""
        B, H, W, _ = rg_f32.shape
        rg_c = torch.clamp(rg_f32, 0.0, 1.0)
        blks_cont = rg_c.view(B, H // 4, 4, W // 4, 4, 2).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 2)
        rgh_blks = torch.clamp(rough_f32, 0.0, 1.0).view(B, H // 4, 4, W // 4, 4, 1).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 1)

        with torch.no_grad():
            xy = torch.round(255.0 * blks_cont)  # [N, 16, 2]
            r = torch.clamp(torch.round(255.0 * rgh_blks) / 255.0, min=0.035)  # [N, 16, 1]
            lo = torch.amin(xy, dim=1)  # [N, 2]
            hi = torch.amax(xy, dim=1)  # [N, 2]
            span = hi - lo
            sum_lh = lo + hi
            first = torch.clamp(
                torch.floor((sum_lh - 7.0 + torch.where(sum_lh < 255.0, torch.ones_like(sum_lh), torch.zeros_like(sum_lh))) * 0.5),
                0.0,
                248.0,
            )
            safe = torch.clamp(span, min=1.0)
            n = xy / 127.5 - 1.0
            denom_n = torch.sum(n * n, dim=-1, keepdim=True) + (r ** 4)
            distance = (xy - lo[:, None, :]) * 7.0
            rem = distance - torch.floor(distance / safe[:, None, :]) * safe[:, None, :]
            err = torch.minimum(rem, span[:, None, :] - rem)
            off = xy - first[:, None, :]
            clip = (off - torch.clamp(off, 0.0, 7.0)) * 7.0
            gain = torch.sum((err * err - clip * clip) / denom_n, dim=1)
            unit = (span > 1.0) & (span <= 9.0) & (gain > 0.0)

            hi_sel = torch.where(unit, first + 7.0, hi)
            lo_sel = torch.where(unit, first, lo)
            width = torch.clamp(hi_sel - lo_sel, min=1.0)

            delta_i = torch.clamp(hi_sel[:, None, :] - xy, min=0.0).to(torch.int64)
            den_i = width[:, None, :].to(torch.int64)
            delta_i = torch.minimum(delta_i, den_i)
            num_i = delta_i * 7
            q = torch.div(num_i, den_i, rounding_mode="trunc")
            twice = 2 * (num_i - q * den_i)
            odd = (q & 1) == 1
            step = torch.clamp(q + torch.where((twice > den_i) | ((twice == den_i) & odd), 1, 0), 0, 7)
            index = self.bc5_codes[step]  # [N, 16, 2]

            hi_i = hi_sel.to(torch.int64)[:, None, :]
            lo_i = lo_sel.to(torch.int64)[:, None, :]
            mode8 = hi_i > lo_i
            u16_8 = self.bc5_w0_8[index] * hi_i + self.bc5_w1_8[index] * lo_i
            u16_6 = self.bc5_w0_6[index] * hi_i + self.bc5_w1_6[index] * lo_i
            u16_6 = torch.where(index == 7, torch.full_like(u16_6, 65535), u16_6)
            y_hard = torch.where(mode8, u16_8, u16_6).to(torch.float32) / 65535.0
            w0_f = torch.where(mode8, self.bc5_w0_8[index], self.bc5_w0_6[index]).to(torch.float32)
            w1_f = torch.where(mode8, self.bc5_w1_8[index], self.bc5_w1_6[index]).to(torch.float32)

        # Differentiable endpoint-coupled STE surrogate
        p255_soft = blks_cont * 255.0
        hi_soft = torch.amax(p255_soft, dim=1, keepdim=True)
        lo_soft = torch.amin(p255_soft, dim=1, keepdim=True)
        y_ep_soft = (w0_f * hi_soft + w1_f * lo_soft) / 65535.0
        y_soft = 0.5 * blks_cont + 0.5 * y_ep_soft
        out = y_soft + (y_hard - y_soft).detach()
        return out.view(B, H // 4, W // 4, 4, 4, 2).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, 2)

    @staticmethod
    def _nearest_rgb_int(num: torch.Tensor, det: torch.Tensor, shift: int) -> torch.Tensor:
        """Exact binary-search `nearest_rgb` (`bc7_bc5_multimode_tail.wgsl:191-200`)."""
        low = torch.zeros_like(num)
        ext_shift = 8 - 2 * shift
        for bit in range(8 - shift, 0, -1):
            high = low + (1 << (bit - 1))
            hm1 = high - 1
            e0 = (hm1 << shift) | (hm1 >> ext_shift)
            e1 = (high << shift) | (high >> ext_shift)
            twice_mid = e0 + e1
            low = torch.where(2 * num > det[:, None] * twice_mid, high, low)
        return low

    def _fit_separate_hard(
        self,
        p_rot: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        mode4: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact port of `fit_separate` (`bc7_bc5_multimode_tail.wgsl:112-177`)."""
        shift = 3 if mode4 else 1
        ext_shift = 8 - 2 * shift
        qa = a[:, :3] >> shift
        qb = b[:, :3] >> shift
        sa = a[:, 3] >> (2 if mode4 else 0)
        sb = b[:, 3] >> (2 if mode4 else 0)

        pa = (qa << shift) | (qa >> ext_shift)
        pb = (qb << shift) | (qb >> ext_shift)
        la = ((sa << 2) | (sa >> 4)) if mode4 else sa
        lb = ((sb << 2) | (sb >> 4)) if mode4 else sb

        axis = (pb - pa).to(torch.float32)  # [N, 3]
        proj = axis * (3.0 / torch.clamp(torch.sum(axis * axis, dim=-1, keepdim=True), min=1.0))
        ci = torch.round(
            torch.clamp(
                torch.sum((p_rot[:, :, :3].to(torch.float32) - pa[:, None, :].to(torch.float32)) * proj[:, None, :], dim=-1),
                0.0,
                3.0,
            )
        ).to(torch.int64)  # [N, 16]

        scale = 7 if mode4 else 3
        inv = float(scale) / torch.clamp((lb - la).to(torch.float32), min=1.0)
        si = torch.round(
            torch.clamp((p_rot[:, :, 3].to(torch.float32) - la[:, None].to(torch.float32)) * inv[:, None], 0.0, float(scale))
        ).to(torch.int64)  # [N, 16]

        w_c = self.w2[ci]  # [N, 16]
        cr = (pa[:, None, :] * (64 - w_c[:, :, None]) + pb[:, None, :] * w_c[:, :, None] + 32) >> 6
        w_s = self.w3[si] if mode4 else self.w2[si & 3]
        sr = (la[:, None] * (64 - w_s) + lb[:, None] * w_s + 32) >> 6

        dec = torch.cat([cr, sr.unsqueeze(-1)], dim=-1)  # [N, 16, 4]
        diff = p_rot - dec
        cost = torch.sum(diff * diff, dim=1)  # [N, 4]

        flip_rgb = ci[:, 0] >= 2
        c_stream = torch.where(flip_rgb[:, None], 3 - ci, ci)
        return dec, cost, c_stream

    def _encode_bc7_plane(self, rgba_f32: torch.Tensor, *, is_plane2: bool) -> torch.Tensor:
        """Exact port of `fit_bc7_multimode` + `refit_color` + `fit_mode6` (`bc7_bc5_multimode_tail.wgsl:96-406`)."""
        B, H, W, _ = rgba_f32.shape
        rgba_c = torch.clamp(rgba_f32, 0.0, 1.0)
        blks_cont = rgba_c.view(B, H // 4, 4, W // 4, 4, 4).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 4)
        N = blks_cont.shape[0]

        with torch.no_grad():
            p = torch.round(blks_cont * 255.0).to(torch.int64)
            if is_plane2:
                p[:, :, 3] = 255
            squared = torch.sum(p * p, dim=1)
            total = torch.sum(p, dim=1)
            lo = torch.amin(p, dim=1)
            hi = torch.amax(p, dim=1)

            if is_plane2:
                rot2_m = lo[:, 2] == hi[:, 2]  # rotation=2 (`xwzy`) vs rotation=3 (`xywz`)
                lo_r2 = torch.stack([lo[:, 0], lo[:, 3], lo[:, 2], lo[:, 1]], dim=-1)
                hi_r2 = torch.stack([hi[:, 0], hi[:, 3], hi[:, 2], hi[:, 1]], dim=-1)
                lo_r3 = torch.stack([lo[:, 0], lo[:, 1], lo[:, 3], lo[:, 2]], dim=-1)
                hi_r3 = torch.stack([hi[:, 0], hi[:, 1], hi[:, 3], hi[:, 2]], dim=-1)
                lo_w = torch.where(rot2_m[:, None], lo_r2, lo_r3)
                hi_w = torch.where(rot2_m[:, None], hi_r2, hi_r3)
                p_r2 = torch.stack([p[:, :, 0], p[:, :, 3], p[:, :, 2], p[:, :, 1]], dim=-1)
                p_r3 = torch.stack([p[:, :, 0], p[:, :, 1], p[:, :, 3], p[:, :, 2]], dim=-1)
                p_work = torch.where(rot2_m[:, None, None], p_r2, p_r3)
            else:
                rot2_m = None
                lo_w = lo
                hi_w = hi
                p_work = p

            # Principal axis & exact last-matching pixel endpoints `a, b` (WGSL lines 373-384)
            span = hi_w[:, :3] - lo_w[:, :3]
            axis = torch.where(
                span[:, 2] > torch.maximum(span[:, 0], span[:, 1]),
                torch.full_like(span[:, 0], 2),
                torch.where(span[:, 1] > span[:, 0], torch.ones_like(span[:, 0]), torch.zeros_like(span[:, 0])),
            )  # [N]
            p_ax = torch.gather(p_work[:, :, :3], 2, axis[:, None, None].expand(-1, 16, 1)).squeeze(-1)  # [N, 16]
            lo_ax = torch.gather(lo_w[:, :3], 1, axis[:, None]).squeeze(-1)  # [N]
            hi_ax = torch.gather(hi_w[:, :3], 1, axis[:, None]).squeeze(-1)  # [N]
            idx_a = torch.amax(torch.where(p_ax == lo_ax[:, None], self.idx16_range, torch.full_like(p_ax, -1)), dim=1)
            idx_b = torch.amax(torch.where(p_ax == hi_ax[:, None], self.idx16_range, torch.full_like(p_ax, -1)), dim=1)
            row_ids = torch.arange(N, dtype=torch.int64, device=p.device)
            a_ep = torch.cat([p_work[row_ids, idx_a, :3], lo_w[:, 3:4]], dim=-1)
            b_ep = torch.cat([p_work[row_ids, idx_b, :3], hi_w[:, 3:4]], dim=-1)

            four_dec, four_err, four_c = self._fit_separate_hard(p_work, a_ep, b_ep, mode4=True)
            five_dec, five_err, five_c = self._fit_separate_hard(p_work, a_ep, b_ep, mode4=False)

            if not is_plane2:
                variance = (16 * squared - total * total).to(torch.float32) / 256.0
                floor_v = torch.tensor([64.0, 64.0, 64.0, 16.0], dtype=torch.float32, device=p.device) / 12.0
                w_var = 1.0 / torch.maximum(variance, floor_v[None, :])
                choose_four = torch.sum(four_err.to(torch.float32) * w_var, dim=-1) < torch.sum(five_err.to(torch.float32) * w_var, dim=-1)
                best_dec = torch.where(choose_four[:, None, None], four_dec, five_dec)
                best_err = torch.where(choose_four[:, None], four_err, five_err)
                best_c = torch.where(choose_four[:, None], four_c, five_c)

                # Exact `refit_color` (WGSL lines 202-250)
                w_rf = self.w2[best_c]  # [N, 16]
                s_rf = torch.sum(w_rf, dim=1)
                t_rf = torch.sum(w_rf * w_rf, dim=1)
                u_rf = torch.sum(p[:, :, :3], dim=1)
                v_rf = torch.sum(w_rf[:, :, None] * p[:, :, :3], dim=1)
                det_rf = 16 * t_rf - s_rf * s_rf
                nz_det = det_rf != 0
                safe_det_rf = torch.where(nz_det, det_rf, torch.ones_like(det_rf))
                a_num = t_rf[:, None] * u_rf - s_rf[:, None] * v_rf
                b_num = a_num + 64 * (16 * v_rf - s_rf[:, None] * u_rf)

                qa_4 = self._nearest_rgb_int(a_num, safe_det_rf, 3)
                qb_4 = self._nearest_rgb_int(b_num, safe_det_rf, 3)
                pa_4 = (qa_4 << 3) | (qa_4 >> 2)
                pb_4 = (qb_4 << 3) | (qb_4 >> 2)

                qa_5 = self._nearest_rgb_int(a_num, safe_det_rf, 1)
                qb_5 = self._nearest_rgb_int(b_num, safe_det_rf, 1)
                pa_5 = (qa_5 << 1) | (qa_5 >> 6)
                pb_5 = (qb_5 << 1) | (qb_5 >> 6)

                pa_rf = torch.where(choose_four[:, None], pa_4, pa_5)
                pb_rf = torch.where(choose_four[:, None], pb_4, pb_5)
                rgb_rf = ((64 - w_rf[:, :, None]) * pa_rf[:, None, :] + w_rf[:, :, None] * pb_rf[:, None, :] + 32) >> 6
                cost_rf = torch.sum((rgb_rf - p[:, :, :3]) ** 2, dim=1)  # [N, 3]
                improve = nz_det[:, None] & (cost_rf < best_err[:, :3])
                best_rgb = torch.where(improve[:, None, :], rgb_rf, best_dec[:, :, :3])
                best_dec = torch.cat([best_rgb, best_dec[:, :, 3:4]], dim=-1)
                best_err = torch.cat([torch.where(improve, cost_rf, best_err[:, :3]), best_err[:, 3:4]], dim=-1)
            else:
                choose_four = torch.sum(four_err.to(torch.float32), dim=-1) < torch.sum(five_err.to(torch.float32), dim=-1)
                dec_w = torch.where(choose_four[:, None, None], four_dec, five_dec)
                err_w = torch.where(choose_four[:, None], four_err, five_err)
                assert rot2_m is not None
                unrot2_d = torch.stack([dec_w[:, :, 0], dec_w[:, :, 3], dec_w[:, :, 2], dec_w[:, :, 1]], dim=-1)
                unrot3_d = torch.stack([dec_w[:, :, 0], dec_w[:, :, 1], dec_w[:, :, 3], dec_w[:, :, 2]], dim=-1)
                best_dec = torch.where(rot2_m[:, None, None], unrot2_d, unrot3_d)
                unrot2_e = torch.stack([err_w[:, 0], err_w[:, 3], err_w[:, 2], err_w[:, 1]], dim=-1)
                unrot3_e = torch.stack([err_w[:, 0], err_w[:, 1], err_w[:, 3], err_w[:, 2]], dim=-1)
                best_err = torch.where(rot2_m[:, None], unrot2_e, unrot3_e)

            # Exact `fit_mode6` (WGSL lines 254-346)
            p_f = p[:, :, :3].to(torch.float32)
            mean_v = torch.mean(p_f, dim=1, keepdim=True)
            d_m6 = p_f - mean_v
            seed = torch.tensor(
                [0.40825, -0.70711, 0.57735] if is_plane2 else [0.57735, 0.57735, 0.57735],
                dtype=torch.float32,
                device=p.device,
            )[None, None, :]
            cov_v = torch.sum(d_m6 * torch.sum(d_m6 * seed, dim=-1, keepdim=True), dim=1, keepdim=True)
            cv2_n = torch.sum(cov_v * cov_v, dim=-1, keepdim=True)
            axis_m6 = torch.where(cv2_n > 1.0e-10, cov_v * torch.rsqrt(torch.clamp(cv2_n, min=1.0e-10)), seed)
            tv = torch.sum(d_m6 * axis_m6, dim=-1)  # [N, 16]
            t_min = torch.amin(tv, dim=1, keepdim=True)
            t_max = torch.amax(tv, dim=1, keepdim=True)
            inv_span = 15.0 / torch.clamp(t_max - t_min, min=1.0e-5)
            idx_m6 = torch.clamp(torch.round((tv - t_min) * inv_span), 0.0, 15.0).to(torch.int64)
            flip_m6 = idx_m6[:, 0] >= 8
            iv = torch.where(flip_m6[:, None], 15 - idx_m6, idx_m6)
            w_m6 = self.w4[iv]  # [N, 16]

            sum_w = torch.sum(w_m6, dim=1)
            sum_ww = torch.sum(w_m6 * w_m6, dim=1)
            sum_c = torch.sum(p, dim=1)
            sum_wc = torch.sum(w_m6[:, :, None] * p, dim=1)
            det_m6 = 16 * sum_ww - sum_w * sum_w
            valid_m6 = det_m6 != 0
            safe_det_m6 = torch.where(valid_m6, det_m6, torch.ones_like(det_m6)).to(torch.float32)
            a_m6 = (sum_ww[:, None] * sum_c - sum_w[:, None] * sum_wc).to(torch.float32) / safe_det_m6[:, None]
            b_m6 = (
                (sum_ww[:, None] * sum_c - sum_w[:, None] * sum_wc) + 64 * (16 * sum_wc - sum_w[:, None] * sum_c)
            ).to(torch.float32) / safe_det_m6[:, None]

            def _shared_ep(val4: torch.Tensor) -> torch.Tensor:
                ev = 2.0 * torch.clamp(torch.round(val4 * 0.5), 0.0, 127.0)
                od = 2.0 * torch.clamp(torch.round((val4 - 1.0) * 0.5), 0.0, 127.0) + 1.0
                use_od = torch.sum((od - val4) ** 2, dim=-1, keepdim=True) < torch.sum((ev - val4) ** 2, dim=-1, keepdim=True)
                return torch.where(use_od, od, ev).to(torch.int64)

            q0_m6 = _shared_ep(a_m6)
            q1_m6 = _shared_ep(b_m6)
            dec_m6_enc = ((64 - w_m6[:, :, None]) * q0_m6[:, None, :] + w_m6[:, :, None] * q1_m6[:, None, :] + 32) >> 6
            err_m6 = torch.sum((p - dec_m6_enc) ** 2, dim=1)  # [N, 4]
            w_m6_hw = self.w4_hw[iv]
            dec_m6_hw = ((64 - w_m6_hw[:, :, None]) * q0_m6[:, None, :] + w_m6_hw[:, :, None] * q1_m6[:, None, :] + 32) >> 6

            if is_plane2:
                diel_bad = torch.any((p[:, :, 2] == 0) & (dec_m6_enc[:, :, 2] != 0), dim=1)
                ok_m6 = valid_m6 & (~diel_bad)
                use_six = ok_m6 & torch.all(err_m6[:, :3] <= best_err[:, :3], dim=-1) & torch.any(err_m6[:, :3] < best_err[:, :3], dim=-1)
            else:
                use_six = valid_m6 & torch.all(err_m6 <= best_err, dim=-1) & torch.any(err_m6 < best_err, dim=-1)

            win_hard = torch.where(use_six[:, None, None], dec_m6_hw, best_dec).to(torch.float32) / 255.0

            # Compute normalized effective interpolation weight per texel/channel for smooth block-endpoint STE
            lo_f = lo.to(torch.float32)[:, None, :]
            hi_f = hi.to(torch.float32)[:, None, :]
            span_f = torch.clamp(hi_f - lo_f, min=1.0)
            alpha_eff = torch.clamp((win_hard * 255.0 - lo_f) / span_f, 0.0, 1.0)

        p255_soft = blks_cont * 255.0
        lo_soft = torch.amin(p255_soft, dim=1, keepdim=True)
        hi_soft = torch.amax(p255_soft, dim=1, keepdim=True)
        ep_soft = ((1.0 - alpha_eff) * lo_soft + alpha_eff * hi_soft) / 255.0
        y_soft = 0.5 * blks_cont + 0.5 * ep_soft
        out = y_soft + (win_hard - y_soft).detach()
        return out.view(B, H // 4, W // 4, 4, 4, 4).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, 4)

    def forward(self, pages_9ch: torch.Tensor) -> torch.Tensor:
        """Pass `(N_pages, 144, 144, 9)` float32 `[0, 1]` pages through 1:1 ported BC7+BC5+BC7 + STE."""
        p0_in = torch.cat([pages_9ch[..., 0:3], pages_9ch[..., 8:9]], dim=-1)
        p1_in = pages_9ch[..., 3:5]
        rgh_in = pages_9ch[..., 6:7]
        p2_in = torch.cat([pages_9ch[..., 5:8], torch.ones_like(pages_9ch[..., 8:9])], dim=-1)

        p0_dec = self._encode_bc7_plane(p0_in, is_plane2=False)
        p1_dec = self._encode_bc5(p1_in, rgh_in)
        p2_dec = self._encode_bc7_plane(p2_in, is_plane2=True)
        return torch.cat([p0_dec[..., 0:3], p1_dec, p2_dec[..., 0:3], p0_dec[..., 3:4]], dim=-1)


# ---------------------------------------------------------------------------
# Bit-Aligned PyTorch Counterpart of `csrc/material_macroblock_b.cpp`
# ---------------------------------------------------------------------------

def _encode_shared_micro_latent(raw_u8, valid, prior_v2, rough_bin):
    """Reuse the frozen prior's existing moment/posterior encoder on valid source trees."""
    from oegproc.prior.fit_micro_v2 import extract_crop_trees, infer_macroblock_latent_i8, unpack_v2_bundle

    # The existing extractor samples an 8x8 phase grid (ordinal 0). Keep only
    # complete source-valid 8x8 trees; no evaluation-derived masks enter here.
    height, width = raw_u8.shape[:2]
    gy, gx = min(8, height // 8), min(8, width // 8)
    if not gy or not gx:
        return np.zeros(64, np.int8), 0
    ys = np.arange(gy) * (height // 8 // gy) * 8
    xs = np.arange(gx) * (width // 8 // gx) * 8
    off = np.arange(8)
    patches = valid[ys[:, None, None, None] + off[None, None, :, None],
                    xs[None, :, None, None] + off[None, None, None, :]]
    use = patches.reshape(-1, 64).all(axis=1)
    u0, u1, u2, _ = extract_crop_trees({"raw_u8": raw_u8}, 0)
    if not use.any():
        return np.zeros(64, np.int8), 0
    pw, gp, cf, cp = unpack_v2_bundle(prior_v2.bundle_bytes)
    to64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device="cpu")
    with torch.no_grad():
        z = infer_macroblock_latent_i8(torch, to64(u0[use]), to64(u1[use]), to64(u2[use]),
                                     int(rough_bin), to64(pw), to64(cf), to64(gp), to64(cp))
    # Metal/Aux proxy gains are fixed zero: carry 62 latent bytes plus a
    # 16-bit enable/mask word within S3's existing 64-byte reserve.
    z[61:63] = 0
    return z, int(use.sum())


class _CanonicalHaloSharedParams(nn.Module):
    """Shared S3 canonical edge (12 unique on 2x2 grid) & corner (9 unique) continuous parameters."""

    def __init__(
        self,
        window_512_f32: np.ndarray,
        material_base: np.ndarray,
        *,
        is_dielectric: bool,
        device: torch.device,
        shared_micro: Optional[Tuple[np.ndarray, np.ndarray, MicroPriorV2]] = None,
    ) -> None:
        super().__init__()
        self._is_dielectric = bool(is_dielectric)
        self.shared_micro_enabled = shared_micro is not None
        self.shared_micro_latent = np.zeros(64, np.int8)
        self.shared_micro_mask = 0
        self.shared_micro_tree_count = 0
        self._shared_native_prior_grids: List[np.ndarray] = []
        if shared_micro is not None:
            raw_u8, valid, prior_v2 = shared_micro
            rough_bin = 0 if float(material_base[6]) < 0.5 else 1
            self.shared_micro_latent, self.shared_micro_tree_count = _encode_shared_micro_latent(
                raw_u8, valid, prior_v2, rough_bin)
            varying = np.ptp(raw_u8[valid].astype(np.int16), axis=0) != 0
            if is_dielectric:
                varying[7] = False
            self.shared_micro_mask = sum((1 << c) for c in range(9) if varying[c])
            self.register_buffer("_shared_base", torch.tensor(material_base, dtype=torch.float32, device=device))
            # The shared latent is fixed, not differentiated. Use the actual
            # native int8 prior grid once, rather than an independently
            # rounded Torch replica whose tiny error can be amplified in
            # dark sRGB after cancellation in the linear-light domain.
            const_mask = torch.as_tensor(varying.astype(np.float32), device=device)
            with torch.no_grad():
                for bi, origin in enumerate(((0,0),(256,0),(0,256),(256,256))):
                    native = prior_v2.eval_grid(self.shared_micro_latent.tobytes(),
                                                0x6a09e667, rough_bin, origin)
                    self._shared_native_prior_grids.append(np.ascontiguousarray(native, dtype=np.float32))
                    self.register_buffer(f"_shared_detail_{bi}",
                                         torch.tensor(native, dtype=torch.float32, device=device) * const_mask)
        self.edge_index_map: Dict[Tuple[int, int, int], int] = {}
        edge_seeds: List[int] = []
        edge_log_cells: List[int] = []
        edge_init_kxy: List[Tuple[float, float]] = []
        edge_init_amp: List[List[float]] = []

        padded = np.pad(window_512_f32 - material_base[None, None, :], ((16, 16), (16, 16), (0, 0)), mode="edge")
        for orient, xs, ys in ((0, (0, 256, 512), (0, 256)), (1, (0, 256), (0, 256, 512))):
            for ex in xs:
                for ey in ys:
                    idx = len(self.edge_index_map)
                    self.edge_index_map[(orient, ex, ey)] = idx
                    edge_seeds.append(canonical_edge_key(orient, ex, ey))
                    edge_log_cells.append(5)
                    strip = padded[ey + 16 : ey + 272, ex : ex + 32, :] if orient == 0 else padded[ey : ey + 32, ex + 16 : ex + 272, :]
                    mean_ac = np.mean(strip, axis=(0, 1))
                    luma = float(np.clip((mean_ac[0] + mean_ac[1] + mean_ac[2]) / 3.0, -0.45, 0.45))
                    edge_init_kxy.append((0.0, 0.0))
                    edge_init_amp.append([
                        luma,
                        0.0,
                        float(np.clip(mean_ac[5], -0.45, 0.45)),
                        float(np.clip(mean_ac[6], -0.45, 0.45)),
                        0.0 if is_dielectric else float(np.clip(mean_ac[7], -0.45, 0.45)),
                        float(np.clip(mean_ac[8], -0.45, 0.45)),
                    ])

        self.corner_index_map: Dict[Tuple[int, int], int] = {}
        corner_seeds: List[int] = []
        corner_dir_freq: List[Tuple[int, int]] = []
        corner_init_amp: List[List[float]] = []
        for cx in (0, 256, 512):
            for cy in (0, 256, 512):
                cidx = len(self.corner_index_map)
                self.corner_index_map[(cx, cy)] = cidx
                corner_seeds.append(canonical_corner_key(cx, cy))
                corner_dir_freq.append((0, 0))
                patch = padded[cy : cy + 32, cx : cx + 32, :]
                mac = np.mean(patch, axis=(0, 1))
                luma_c = float(np.clip((mac[0] + mac[1] + mac[2]) / 3.0, -0.45, 0.45))
                corner_init_amp.append([luma_c, 0.0, 0.0 if is_dielectric else float(np.clip(mac[7], -0.45, 0.45))])

        self.edge_seeds = edge_seeds
        self.edge_log_cells = edge_log_cells
        self.corner_seeds = corner_seeds
        self.corner_dir_freq = corner_dir_freq

        self.edge_kxy_raw = nn.Parameter(torch.tensor(edge_init_kxy, dtype=torch.float32, device=device))
        self.edge_phase_turns = nn.Parameter(torch.zeros((12,), dtype=torch.float32, device=device))
        self.edge_warp_raw = nn.Parameter(torch.full((12,), -3.0, dtype=torch.float32, device=device))
        self.edge_amps_raw = nn.Parameter(torch.tensor(np.arctanh(np.clip(edge_init_amp, -0.9, 0.9)), dtype=torch.float32, device=device))

        self.corner_phase_turns = nn.Parameter(torch.zeros((9,), dtype=torch.float32, device=device))
        self.corner_warp_raw = nn.Parameter(torch.full((9,), -3.0, dtype=torch.float32, device=device))
        self.corner_amps_raw = nn.Parameter(torch.tensor(np.arctanh(np.clip(corner_init_amp, -0.9, 0.9)), dtype=torch.float32, device=device))

        loc = np.arange(-16, 272, dtype=np.int32)
        off = np.where(loc >= 128, loc - 256, loc)
        rad = np.abs(off.astype(np.float32) + np.float32(0.5))
        t_col = np.clip((32.0 - rad) / 16.0, 0.0, 1.0)
        w1d = np.where(rad <= 16.0, 1.0, np.where(rad >= 32.0, 0.0, (t_col * t_col) * (3.0 - 2.0 * t_col))).astype(np.float32)
        wx = w1d[None, :]
        wy = w1d[:, None]
        self.register_buffer("w00", torch.tensor((1.0 - wx) * (1.0 - wy), dtype=torch.float32, device=device).unsqueeze(-1))
        self.register_buffer("w10", torch.tensor(wx * (1.0 - wy), dtype=torch.float32, device=device).unsqueeze(-1))
        self.register_buffer("w01", torch.tensor((1.0 - wx) * wy, dtype=torch.float32, device=device).unsqueeze(-1))
        self.register_buffer("w11", torch.tensor(wx * wy, dtype=torch.float32, device=device).unsqueeze(-1))
        self.register_buffer("use_east", torch.tensor((loc >= 128)[None, :, None], dtype=torch.bool, device=device))
        self.register_buffer("use_south", torch.tensor((loc >= 128)[:, None, None], dtype=torch.bool, device=device))

        loc_y2d, loc_x2d = np.meshgrid(loc, loc, indexing="ij")
        for bi, (ox, oy) in enumerate(((0, 0), (256, 0), (0, 256), (256, 256))):
            gx = ox + loc_x2d
            gy = oy + loc_y2d
            self.register_buffer(f"_gx_{bi}", torch.tensor(gx.astype(np.float32), dtype=torch.float32, device=device))
            self.register_buffer(f"_gy_{bi}", torch.tensor(gy.astype(np.float32), dtype=torch.float32, device=device))
            ew_id = self.edge_index_map[(0, ox, oy)]
            ee_id = self.edge_index_map[(0, ox + 256, oy)]
            en_id = self.edge_index_map[(1, ox, oy)]
            es_id = self.edge_index_map[(1, ox, oy + 256)]
            cnw_id = self.corner_index_map[(ox, oy)]
            cne_id = self.corner_index_map[(ox + 256, oy)]
            csw_id = self.corner_index_map[(ox, oy + 256)]
            cse_id = self.corner_index_map[(ox + 256, oy + 256)]
            setattr(self, f"_ids_{bi}", (ew_id, ee_id, en_id, es_id, cnw_id, cne_id, csw_id, cse_id))

            for tag_nm, eid in (("ew", ew_id), ("ee", ee_id), ("en", en_id), ("es", es_id)):
                pert = _fastnoise_phase_perturbation_np(self.edge_seeds[eid], gx, gy, self.edge_log_cells[eid])
                self.register_buffer(f"_p_{bi}_{tag_nm}", torch.tensor(pert, dtype=torch.float32, device=device))
            for tag_nm, cid in (("cnw", cnw_id), ("cne", cne_id), ("csw", csw_id), ("cse", cse_id)):
                pert = _fastnoise_phase_perturbation_np(self.corner_seeds[cid], gx, gy, 4)
                self.register_buffer(f"_p_{bi}_{tag_nm}", torch.tensor(pert, dtype=torch.float32, device=device))

    def decoded_edge_params(self, eid: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kx = 0.25 * _softsign_torch(self.edge_kxy_raw[eid, 0])
        ky = 0.25 * _softsign_torch(self.edge_kxy_raw[eid, 1])
        ph = self.edge_phase_turns[eid]
        warp = 0.25 * torch.sigmoid(self.edge_warp_raw[eid])
        amps = _softsign_torch(self.edge_amps_raw[eid])
        return kx, ky, ph, warp, amps

    def decoded_corner_params(self, cid: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ph = self.corner_phase_turns[cid]
        warp = 0.1171875 * torch.sigmoid(self.corner_warp_raw[cid])
        amps = _softsign_torch(self.corner_amps_raw[cid])
        return ph, warp, amps

    @torch.no_grad()
    def export_cpp_halo(self, blk_idx: int, p: Optional[MacroblockBParamF32] = None) -> MacroblockBParamF32:
        """One parameter export for both full native and exact shared-only forward."""
        if p is None:
            if not self.shared_micro_enabled:
                raise ValueError("shared-only native export requires the P1 candidate")
            p = MacroblockBParamF32()
            p.origin_x, p.origin_y = (blk_idx % 2)*256, (blk_idx // 2)*256
            p.is_dielectric = int(self._is_dielectric)
            p.enable_s3_halo = 1
            for c, value in enumerate(self._shared_base.detach().cpu().numpy()):
                p.material_base[c] = 0.0 if self._is_dielectric and c==7 else float(value)
        p.enable_s3_shared_micro = int(self.shared_micro_enabled)
        p.shared_micro_channel_mask = int(self.shared_micro_mask)
        for i in range(64):
            p.shared_micro_latent[i] = int(self.shared_micro_latent[i])
        ew, ee, en, es, cnw, cne, csw, cse = getattr(self, f"_ids_{blk_idx}")
        edge_ids = (ew, ee, en, es)
        edge_values = []
        for e in edge_ids:
            kx, ky, phase, warp, amp = self.decoded_edge_params(e)
            edge_values.append(torch.cat([torch.stack([kx,ky,phase,warp]), amp]))
        edges = torch.stack(edge_values).cpu().numpy()
        for slot,e in enumerate(edge_ids):
            p.edge_seed[slot] = int(self.edge_seeds[e])
            p.edge_log_cell[slot] = int(self.edge_log_cells[e])
            p.edge_kx_turns[slot], p.edge_ky_turns[slot], p.edge_phase_turns[slot], p.edge_warp_turns[slot] = map(float,edges[slot,:4])
            for a in range(6):
                p.edge_amp[slot][a] = 0.0 if self._is_dielectric and a==4 else float(edges[slot,4+a])
        corner_ids = (cnw,cne,csw,cse)
        corner_values = []
        for cid in corner_ids:
            phase, warp, amp = self.decoded_corner_params(cid)
            corner_values.append(torch.cat([torch.stack([phase,warp]),amp]))
        corners = torch.stack(corner_values).cpu().numpy()
        for slot,cid in enumerate(corner_ids):
            d_idx,f_idx = self.corner_dir_freq[cid]
            p.corner_seed[slot],p.corner_dir_idx[slot],p.corner_freq_idx[slot] = int(self.corner_seeds[cid]),int(d_idx),int(f_idx)
            p.corner_phase_turns[slot],p.corner_warp_turns[slot] = map(float,corners[slot,:2])
            for a in range(3):
                p.corner_amp[slot][a] = 0.0 if self._is_dielectric and a==2 else float(corners[slot,2+a])
        return p

    def _eval_edge_field(self, eid: int, gx: torch.Tensor, gy: torch.Tensor, pert: torch.Tensor) -> torch.Tensor:
        kx, ky, ph, warp, amps = self.decoded_edge_params(eid)
        turns = kx * gx + ky * gy + ph + warp * pert
        s_ang, c_ang = _sincos_turns_torch(turns)
        carrier = c_ang
        quad = -s_ang
        ksq = kx * kx + ky * ky
        safe_ksq = torch.where(ksq > 1.0e-14, ksq, torch.ones_like(ksq))
        klen = torch.sqrt(safe_ksq)
        ux = torch.where(ksq > 1.0e-14, kx / klen, torch.ones_like(kx))
        uy = torch.where(ksq > 1.0e-14, ky / klen, torch.zeros_like(ky))
        luma, nrm, ao, rough, metal_raw, aux = amps[0], amps[1], amps[2], amps[3], amps[4], amps[5]
        metal = torch.zeros_like(metal_raw) if self._is_dielectric else metal_raw
        return torch.stack(
            [
                luma * carrier,
                luma * carrier,
                luma * carrier,
                (nrm * ux) * quad,
                (nrm * uy) * quad,
                ao * carrier,
                rough * carrier,
                metal * carrier,
                aux * carrier,
            ],
            dim=-1,
        )

    def _eval_corner_field(self, cid: int, gx: torch.Tensor, gy: torch.Tensor, pert: torch.Tensor) -> torch.Tensor:
        d_idx, f_idx = self.corner_dir_freq[cid]
        kx = float(_BASE_KX16[d_idx] * (f_idx + 1)) * _TURNS_PER_UNIT
        ky = float(_BASE_KY16[d_idx] * (f_idx + 1)) * _TURNS_PER_UNIT
        ph, warp, amps = self.decoded_corner_params(cid)
        turns = kx * gx + ky * gy + ph + warp * pert
        s_ang, c_ang = _sincos_turns_torch(turns)
        carrier = c_ang
        quad = -s_ang
        luma, pbr, metal_raw = amps[0], amps[1], amps[2]
        metal = torch.zeros_like(metal_raw) if self._is_dielectric else metal_raw
        return torch.stack(
            [
                luma * carrier,
                luma * carrier,
                luma * carrier,
                (pbr * float(_DIR_COS16[d_idx])) * quad,
                (pbr * float(_DIR_SIN16[d_idx])) * quad,
                (0.5 * pbr) * carrier,
                (-0.5 * pbr) * carrier,
                metal * carrier,
                torch.zeros_like(carrier),
            ],
            dim=-1,
        )

    def forward(self, blk_idx: int, interior_ac: torch.Tensor) -> torch.Tensor:
        gx = getattr(self, f"_gx_{blk_idx}")
        gy = getattr(self, f"_gy_{blk_idx}")
        ew_id, ee_id, en_id, es_id, cnw_id, cne_id, csw_id, cse_id = getattr(self, f"_ids_{blk_idx}")

        f_ew = self._eval_edge_field(ew_id, gx, gy, getattr(self, f"_p_{blk_idx}_ew"))
        f_ee = self._eval_edge_field(ee_id, gx, gy, getattr(self, f"_p_{blk_idx}_ee"))
        f_en = self._eval_edge_field(en_id, gx, gy, getattr(self, f"_p_{blk_idx}_en"))
        f_es = self._eval_edge_field(es_id, gx, gy, getattr(self, f"_p_{blk_idx}_es"))

        f_cnw = self._eval_corner_field(cnw_id, gx, gy, getattr(self, f"_p_{blk_idx}_cnw"))
        f_cne = self._eval_corner_field(cne_id, gx, gy, getattr(self, f"_p_{blk_idx}_cne"))
        f_csw = self._eval_corner_field(csw_id, gx, gy, getattr(self, f"_p_{blk_idx}_csw"))
        f_cse = self._eval_corner_field(cse_id, gx, gy, getattr(self, f"_p_{blk_idx}_cse"))

        f_ev = torch.where(self.use_east, f_ee, f_ew)
        f_eh = torch.where(self.use_south, f_es, f_en)
        f_top_c = torch.where(self.use_east, f_cne, f_cnw)
        f_bot_c = torch.where(self.use_east, f_cse, f_csw)
        f_c = torch.where(self.use_south, f_bot_c, f_top_c)
        if not self.shared_micro_enabled:
            return self.w00 * interior_ac + self.w10 * f_ev + self.w01 * f_eh + self.w11 * f_c
        wb = 1.0 - self.w00
        safe_wb = torch.where(wb > 0.0, wb, torch.ones_like(wb))
        base = self._shared_base[None, None, :]
        border = base + (self.w10 * f_ev + self.w01 * f_eh + self.w11 * f_c) / safe_wb
        detail = getattr(self, f"_shared_detail_{blk_idx}")
        rgb = _add_linear_rgb_detail_torch(border[..., :3], detail[..., :3])
        nx = torch.clamp(border[..., 3] * 2.0 - 1.0, -0.97, 0.97)
        ny = torch.clamp(border[..., 4] * 2.0 - 1.0, -0.97, 0.97)
        nz = torch.sqrt(torch.clamp(1.0 - nx*nx - ny*ny, min=0.0324))
        sx = _add_prior_to_height_slope_torch(nx, nz, detail[..., 3], torch.zeros_like(nx))
        sy = _add_prior_to_height_slope_torch(ny, nz, detail[..., 4], torch.zeros_like(ny))
        inv_n = torch.rsqrt(1.0 + sx*sx + sy*sy)
        nnx = torch.clamp(-sx*inv_n, -0.98, 0.98)*0.5 + 0.5
        nny = torch.clamp(-sy*inv_n, -0.98, 0.98)*0.5 + 0.5
        scalars = border[..., 5:] + detail[..., 5:]
        if self._is_dielectric:
            scalars = torch.cat([scalars[..., :2], torch.zeros_like(scalars[..., 2:3]), scalars[..., 3:]], dim=-1)
        border = torch.cat([rgb, nnx[..., None], nny[..., None], scalars], dim=-1)
        soft_shared = wb*(border - base)
        # Use the exact same native S3 kernel for forward when its nonlinear
        # sRGB cancellation is sensitive to float rounding. Torch provides
        # the analytic backward; it cannot alter the native forward values.
        # The cached underlying grid is itself entirely native prior output.
        with torch.no_grad():
            p = self.export_cpp_halo(blk_idx)
            hard_np = eval_macroblock_b_shared_s3_f32_grid(p, self._shared_native_prior_grids[blk_idx])
            hard_shared = torch.as_tensor(hard_np, dtype=torch.float32, device=interior_ac.device)
        return self.w00*interior_ac + (hard_shared + (soft_shared-soft_shared.detach()))


class _SingleMacroblockSynthesizer(nn.Module):
    """Bit-aligned PyTorch counterpart of `csrc/material_macroblock_b.cpp` (`<= 2.0e-6` parity)."""

    def __init__(
        self,
        target_288: np.ndarray,
        active_288: np.ndarray,
        material_base: np.ndarray,
        prior_v2: MicroPriorV2,
        *,
        origin: Tuple[int, int],
        blk_idx: int,
        is_dielectric: bool,
        cfg: Gate2FitConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.origin = origin
        self.blk_idx = blk_idx
        self.is_dielectric = bool(is_dielectric)
        self.cfg = cfg

        act = active_288.astype(bool)
        if not np.any(act):
            act = np.ones((288, 288), dtype=bool)
        core_act = act[16:272, 16:272]
        if not np.any(core_act):
            core_act = np.ones((256, 256), dtype=bool)

        # 1. Header (`<= 64 B` nominal)
        seed_bytes = hashlib.sha256(f"g2:{origin[0]}:{origin[1]}".encode("ascii")).digest()
        self.seed = int.from_bytes(seed_bytes[:4], "little")
        med_rough = float(np.median(target_288[16:272, 16:272, 6][core_act]))
        self.rough_bin = 0 if med_rough < 0.5 else 1

        local_dc = np.mean(target_288[16:272, 16:272][core_act], axis=0) - material_base
        if self.is_dielectric:
            local_dc[7] = 0.0
        self.header_dc = nn.Parameter(torch.tensor(local_dc, dtype=torch.float32, device=device))
        self.header_bilinear = nn.Parameter(torch.zeros((8, 4), dtype=torch.float32, device=device))

        ly, lx = np.meshgrid(
            np.arange(-16, 272, dtype=np.float32),
            np.arange(-16, 272, dtype=np.float32),
            indexing="ij",
        )
        u_grid = np.clip(lx / 256.0, 0.0, 1.0)
        v_grid = np.clip(ly / 256.0, 0.0, 1.0)
        b_weights = np.stack([(1 - u_grid) * (1 - v_grid), u_grid * (1 - v_grid), (1 - u_grid) * v_grid, u_grid * v_grid], axis=-1)
        self.register_buffer("bilinear_basis", torch.tensor(b_weights, dtype=torch.float32, device=device))
        self.register_buffer("rel_x16", torch.tensor(lx + 16.0, dtype=torch.float32, device=device))
        self.register_buffer("rel_y16", torch.tensor(ly + 16.0, dtype=torch.float32, device=device))
        gx = float(origin[0]) + lx
        gy = float(origin[1]) + ly
        self.register_buffer("gx_f", torch.tensor(gx, dtype=torch.float32, device=device))
        self.register_buffer("gy_f", torch.tensor(gy, dtype=torch.float32, device=device))

        # 2. S0 (`<= 320 B` stream + `16` continuous metadata floats)
        s0_stream, s0_info = fit_macroblock_s0_stream(
            target_288,
            act,
            max_bytes=cfg.s0_max_bytes,
            dielectric_floor=cfg.dielectric_floor_u8 / 255.0,
            native_candidate_selection=cfg.enable_s0_native_search,
        )
        self.s0_stream = s0_stream
        self.s0_info = s0_info
        s0_grid = eval_support_s0_grid(s0_stream, -16.0, -16.0, 288, 288)
        self.register_buffer("s0_sdf", torch.tensor(s0_grid[..., 0], dtype=torch.float32, device=device))
        self.register_buffer("s0_gx", torch.tensor(s0_grid[..., 1], dtype=torch.float32, device=device))
        self.register_buffer("s0_gy", torch.tensor(s0_grid[..., 2], dtype=torch.float32, device=device))

        s0_init = np.zeros(16, dtype=np.float32)
        ins = act & (s0_grid[..., 0] > 0.5)
        outs = act & (s0_grid[..., 0] < -0.5)
        if np.any(ins) and np.any(outs):
            diff_io = np.mean(target_288[ins], axis=0) - np.mean(target_288[outs], axis=0)
            s0_init[0:3] = diff_io[0:3]
            s0_init[3] = diff_io[5]
            s0_init[4] = diff_io[6]
            if not self.is_dielectric:
                s0_init[12] = max(0.0, float(np.mean(target_288[ins, 7])))
        s0_init[7] = 1.0
        s0_init[10] = 1.4
        s0_init[15] = 1.0
        self.s0_raw = nn.Parameter(torch.tensor(s0_init, dtype=torch.float32, device=device))

        # 3. S1a: 4 x Band32 global carriers
        res_luma = (
            0.299 * target_288[16:272, 16:272, 0]
            + 0.587 * target_288[16:272, 16:272, 1]
            + 0.114 * target_288[16:272, 16:272, 2]
            + 0.35 * (target_288[16:272, 16:272, 3] - 0.5)
            + 0.35 * (target_288[16:272, 16:272, 4] - 0.5)
        ).astype(np.float32)
        res_luma -= float(np.mean(res_luma))
        spec = np.abs(np.fft.fft2(res_luma * np.outer(np.hanning(256), np.hanning(256))))
        FY, FX = np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256), indexing="ij")
        valid_f = ((FX > 0.0) | ((FX == 0.0) & (FY > 0.0))) & (np.abs(FX) <= 0.22) & (np.abs(FY) <= 0.22) & ((FX * FX + FY * FY) >= (1.5 / 256.0) ** 2)
        flat_order = np.argsort(np.where(valid_f, spec, -1.0).ravel())[::-1]
        chosen_kxy: List[Tuple[float, float]] = []
        for fidx in flat_order:
            iy_f, ix_f = divmod(int(fidx), 256)
            cand = (float(FX[iy_f, ix_f]), float(FY[iy_f, ix_f]))
            if all((cand[0] - px) ** 2 + (cand[1] - py) ** 2 > (3.0 / 256.0) ** 2 for px, py in chosen_kxy):
                chosen_kxy.append(cand)
            if len(chosen_kxy) == cfg.s1_band_count:
                break
        while len(chosen_kxy) < cfg.s1_band_count:
            chosen_kxy.append((0.02 * (len(chosen_kxy) + 1), 0.015 * (len(chosen_kxy) + 1)))

        self.band_seeds: List[int] = []
        self.band_log_cells: List[int] = []
        band_pert_list = []
        for b in range(cfg.s1_band_count):
            b_seed = int((self.seed ^ ((b + 1) * 0x9E3779B9)) & 0xFFFFFFFF)
            log_cell = 5 + (b % 3)
            self.band_seeds.append(b_seed)
            self.band_log_cells.append(log_cell)
            band_pert_list.append(_fastnoise_phase_perturbation_np(b_seed, gx.astype(np.int32), gy.astype(np.int32), log_cell))
        self.register_buffer("band_pert", torch.tensor(np.stack(band_pert_list, axis=0), dtype=torch.float32, device=device))

        # Inverse softsign: u = y / (1 - |y|)
        kxy_arr = np.clip(np.array(chosen_kxy, dtype=np.float32) / 0.25, -0.92, 0.92)
        kxy_inv = kxy_arr / (1.0 - np.abs(kxy_arr))
        self.band_kxy_raw = nn.Parameter(torch.tensor(kxy_inv, dtype=torch.float32, device=device))
        self.band_phase_turns = nn.Parameter(torch.zeros((cfg.s1_band_count,), dtype=torch.float32, device=device))
        self.band_warp_raw = nn.Parameter(torch.full((cfg.s1_band_count,), -2.5, dtype=torch.float32, device=device))
        self.band_gain = nn.Parameter(torch.zeros((cfg.s1_band_count, 9), dtype=torch.float32, device=device))

        # 4. S1b: 16 x Phasor16 local Gabor kernels (`radius in [1.0, 8.0] px`)
        gx_s = cv2.Sobel(res_luma, cv2.CV_32F, 1, 0, ksize=3)
        gy_s = cv2.Sobel(res_luma, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx_s, gy_s) * core_act.astype(np.float32)
        p_cxy_pos: List[Tuple[float, float]] = []
        p_dir_turns: List[float] = []
        g_work = gmag.copy()
        for _ in range(cfg.s1_phasor_count):
            idx_max = int(np.argmax(g_work))
            py_m, px_m = divmod(idx_max, 256)
            # Note: `cx_pos = lx + 16`, so `lx in [0..255] -> cx_pos in [16..271]`!
            p_cxy_pos.append((float(px_m + 16), float(py_m + 16)))
            ang_turns = (math.atan2(float(gy_s[py_m, px_m]), float(gx_s[py_m, px_m])) / (2.0 * _PI)) % 1.0
            p_dir_turns.append(float(ang_turns))
            y0_s, y1_s = max(0, py_m - 10), min(256, py_m + 11)
            x0_s, x1_s = max(0, px_m - 10), min(256, px_m + 11)
            g_work[y0_s:y1_s, x0_s:x1_s] = -1.0

        self.phasor_oct_shift = [2 if (k % 2 == 0) else 3 for k in range(cfg.s1_phasor_count)]  # 0.25x / 0.125x sub-Nyquist carrier scale
        self.phasor_chroma_code = [0] * cfg.s1_phasor_count
        self.phasor_quad_normal = [1] * cfg.s1_phasor_count
        self.register_buffer(
            "phasor_oct_scale",
            torch.tensor([_OCTAVE_SCALE[o] for o in self.phasor_oct_shift], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "phasor_chroma_rgb",
            torch.tensor(
                [[_CHROMA_R[c], _CHROMA_G[c], _CHROMA_B[c]] for c in self.phasor_chroma_code],
                dtype=torch.float32,
                device=device,
            ),
        )
        cxy_norm = np.clip((np.array(p_cxy_pos, dtype=np.float32) - 160.0) / 160.0, -0.95, 0.95)
        self.phasor_cxy_raw = nn.Parameter(torch.tensor(cxy_norm / (1.0 - np.abs(cxy_norm)), dtype=torch.float32, device=device))
        self.phasor_dir_turns = nn.Parameter(torch.tensor(p_dir_turns, dtype=torch.float32, device=device))
        self.phasor_freq_raw = nn.Parameter(torch.full((cfg.s1_phasor_count,), -1.5, dtype=torch.float32, device=device))
        self.phasor_phase_turns = nn.Parameter(torch.zeros((cfg.s1_phasor_count,), dtype=torch.float32, device=device))
        self.phasor_rad_raw = nn.Parameter(torch.full((cfg.s1_phasor_count,), 1.6, dtype=torch.float32, device=device))
        self.phasor_beta_raw = nn.Parameter(torch.full((cfg.s1_phasor_count,), -1.0, dtype=torch.float32, device=device))
        self.phasor_amp = nn.Parameter(torch.zeros((cfg.s1_phasor_count, 6), dtype=torch.float32, device=device))

        # 5. S2a: 64-dim MicroPriorV2 latent
        self.micro_prior_sheet = DifferentiableMicroPriorV2Sheet(
            prior_v2,
            seed=self.seed,
            rough_bin=self.rough_bin,
            origin=origin,
            height=288,
            width=288,
            local0=(-16, -16),
            device=device,
        )
        z_init = np.zeros((64,), dtype=np.float32)
        for s_idx in range(3):
            z_init[41 + 5 * s_idx : 46 + 5 * s_idx] = -0.35
        self.s2_latent_raw = nn.Parameter(torch.tensor(z_init, dtype=torch.float32, device=device))

        # 6. S2b: 16 STATELESS global FastNoiseLite (OpenSimplex2S=0 / Cellular=1) bands (ZERO whole-block mean/std!)
        dom_turns = float(p_dir_turns[0]) if p_dir_turns else 0.0
        cond_specs: List[Tuple[int, float, float, float]] = [
            (0, 1.0 / 96.0, 0.0, 1.0),
            (0, 1.0 / 48.0, 0.0, 1.0),
            (0, 1.0 / 24.0, 0.0, 1.0),
            (0, 1.0 / 12.0, 0.0, 1.0),
            (0, 1.0 / 6.0, dom_turns, 2.5),
            (0, 1.0 / 3.5, dom_turns, 3.0),
            (0, 1.0 / 6.0, (dom_turns + 0.25) % 1.0, 2.5),
            (0, 1.0 / 2.5, 0.125, 1.8),
            (1, 1.0 / 80.0, 0.0, 1.0),
            (1, 1.0 / 44.0, 0.0, 1.0),
            (1, 1.0 / 24.0, 0.0, 1.0),
            (1, 1.0 / 14.0, 0.0, 1.0),
            (1, 1.0 / 8.0, dom_turns, 1.6),
            (1, 1.0 / 5.0, (dom_turns + 0.25) % 1.0, 1.6),
            (1, 1.0 / 3.5, 0.0, 1.0),
            (1, 1.0 / 2.2, 0.0, 1.0),
        ]
        self.cond_modes: List[int] = []
        self.cond_seeds: List[int] = []
        self.cond_freqs: List[float] = []
        self.cond_angles: List[float] = []
        self.cond_aspects: List[float] = []
        cond_maps: List[np.ndarray] = []
        init_biases: List[float] = []
        for idx_c, (mode_c, freq_c, ang_t, asp_c) in enumerate(cond_specs):
            c_seed = int((self.seed ^ ((idx_c + 17) * 0x85EBCA6B)) & 0x7FFFFFFF)
            self.cond_modes.append(mode_c)
            self.cond_seeds.append(c_seed)
            self.cond_freqs.append(float(np.float32(freq_c)))
            self.cond_angles.append(float(np.float32(ang_t)))
            self.cond_aspects.append(float(np.float32(asp_c)))
            # Use exact f32 `sincos_turns` rotation so `(xr, yr)` matches `csrc/material_macroblock_b.cpp` to 0 ULP!
            sn_t, cs_t = _sincos_turns_torch(torch.tensor(np.float32(ang_t), dtype=torch.float32))
            sn_c = np.float32(float(sn_t.item()))
            cs_c = np.float32(float(cs_t.item()))
            xr = (cs_c * gx.astype(np.float32) + sn_c * gy.astype(np.float32)).astype(np.float32)
            yr = ((-sn_c * gx.astype(np.float32) + cs_c * gy.astype(np.float32)) * np.float32(asp_c)).astype(np.float32)
            raw_n = material_noise2d_grid(mode_c, c_seed, float(np.float32(freq_c)), np.stack([xr, yr], axis=-1))
            cond_maps.append(raw_n)
            # Fixed stateless prior bias: OpenSimplex2S is centered at 0.0; Cellular EuclideanSq Distance centers around -0.70!
            init_biases.append(0.0 if mode_c == 0 else -0.70)

        self.register_buffer("s2_cond_raw", torch.tensor(np.stack(cond_maps, axis=-1), dtype=torch.float32, device=device))
        self.cond_bias = nn.Parameter(torch.tensor(init_biases, dtype=torch.float32, device=device))
        self.cond_gain_raw = nn.Parameter(torch.ones((cfg.s2_cond_band_count,), dtype=torch.float32, device=device))
        self.cond_ridge_raw = nn.Parameter(torch.full((cfg.s2_cond_band_count,), -1.0, dtype=torch.float32, device=device))
        self.cond_s0_gate_raw = nn.Parameter(torch.zeros((cfg.s2_cond_band_count,), dtype=torch.float32, device=device))
        self.cond_proj = nn.Parameter(torch.zeros((cfg.s2_cond_band_count, cfg.s2_mix_rank), dtype=torch.float32, device=device))
        self.s2_cross_mix = nn.Parameter(torch.eye(cfg.s2_mix_rank, 9, dtype=torch.float32, device=device) * 0.05)

        # 7. S3a: 8 x SlopeMoment16 exact `material_halo_s3.cpp` lobes & raw 2nd-moment parameterization
        # Lobes: 0 = global (mode 0, atten 4 -> spec = 4<<2 = 16),
        #        1..3 = S0 bevel bands (mode 1, half_w=2 -> bit7=0x80, idx in {8, 15, 23} -> d0 in {-1.94, -0.13, +1.94}),
        #        4..7 = 4 quadrant Hann lobes (mode 3, rad=108 -> idx=52 -> 0x80|(52<<2)|3 = 211)
        self.mom_cx_q8 = [128, 128, 128, 128, 71, 184, 71, 184]
        self.mom_cy_q8 = [128, 128, 128, 128, 71, 71, 184, 184]
        self.mom_region_spec = [16, 0x80 | (8 << 2) | 1, 0x80 | (15 << 2) | 1, 0x80 | (23 << 2) | 1, 211, 211, 211, 211]
        self.mom_weight_q8 = [128, 255, 255, 255, 192, 192, 192, 192]

        lobe_ws = [
            _eval_lobe_weight_det_np(
                self.mom_cx_q8[ml],
                self.mom_cy_q8[ml],
                self.mom_region_spec[ml],
                self.mom_weight_q8[ml],
                lx,
                ly,
                s0_grid[..., 0],
            )
            for ml in range(cfg.s3_moment_count)
        ]
        lw_stack = np.stack(lobe_ws, axis=-1)  # [288, 288, 8]
        lw_sum = np.sum(lw_stack, axis=-1, keepdims=True)
        lw_norm = np.where(lw_sum > 1.0e-7, lw_stack / np.maximum(lw_sum, 1.0e-7), 0.0).astype(np.float32)
        self.register_buffer("s3_lobe_norm", torch.tensor(lw_norm, dtype=torch.float32, device=device))

        # Parameterize PSD raw moments via Cholesky: E[s] = (ex, ey), Cov = L L^T -> M = mu mu^T + Cov >= mu mu^T!
        self.mom_mean_raw = nn.Parameter(torch.zeros((cfg.s3_moment_count, 2), dtype=torch.float32, device=device))
        self.mom_chol_raw = nn.Parameter(torch.tensor([[-2.5, 0.0, -2.5]] * cfg.s3_moment_count, dtype=torch.float32, device=device))
        self.mom_k_rough_raw = nn.Parameter(torch.full((cfg.s3_moment_count,), -2.5, dtype=torch.float32, device=device))

    def decoded_s0_meta(self) -> torch.Tensor:
        r = self.s0_raw
        return torch.stack(
            [
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                0.35 + F.softplus(r[7]),
                r[8],
                r[9],
                0.45 + F.softplus(r[10]),
                r[11],
                F.relu(r[12]),
                F.relu(r[13]),
                r[14],
                0.35 + F.softplus(r[15]),
            ],
            dim=0,
        )

    def decoded_phasor_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cxy = 160.0 + 159.0 * _softsign_torch(self.phasor_cxy_raw)  # strictly in (1.0, 319.0) <= [0, 320]
        freq0 = 0.25 + 7.75 * torch.sigmoid(self.phasor_freq_raw)  # strictly in (0.25, 8.0)
        rad = 1.0 + 7.0 * torch.sigmoid(self.phasor_rad_raw)  # strictly in (1.0, 8.0) px!
        beta = 1.0 + 3.5 * torch.sigmoid(self.phasor_beta_raw)  # strictly in (1.0, 4.5)
        return cxy[:, 0], cxy[:, 1], freq0, rad, beta

    def decoded_raw_moments(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ex = 0.85 * _softsign_torch(self.mom_mean_raw[:, 0])
        ey = 0.85 * _softsign_torch(self.mom_mean_raw[:, 1])
        l11 = 0.65 * torch.sigmoid(self.mom_chol_raw[:, 0])
        l21 = 0.45 * _softsign_torch(self.mom_chol_raw[:, 1])
        l22 = 0.65 * torch.sigmoid(self.mom_chol_raw[:, 2])
        exx = ex * ex + l11 * l11
        exy = ex * ey + l11 * l21
        eyy = ey * ey + l21 * l21 + l22 * l22
        k_r = torch.sigmoid(self.mom_k_rough_raw)
        return ex, ey, exx, exy, eyy, k_r

    def synthesize_interior_ac(self, material_base_t: torch.Tensor) -> torch.Tensor:
        # 1. Local Header
        bil_8 = torch.einsum("hwk,ck->hwc", self.bilinear_basis, self.header_bilinear)  # [288, 288, 8]
        bil_9 = torch.cat([bil_8[..., 0:7], torch.zeros_like(bil_8[..., 0:1]), bil_8[..., 7:8]], dim=-1)
        dc = self.header_dc
        if self.is_dielectric:
            dc = torch.cat([dc[:7], dc.new_zeros(1), dc[8:]], dim=0)
        acc = dc[None, None, :] + bil_9

        # 2. S0
        d = self.s0_sdf
        m = self.decoded_s0_meta()
        step_c = _hermite01_torch(0.5 + 0.5 * ((d - m[6]) / m[7])) - 0.5
        bev_t = (d - m[9]) / m[10]
        bev_bell = _exp_neg_torch(0.5 * bev_t * bev_t) * (1.0 + 0.5 * _softsign_torch(m[11]) * bev_t)

        s0_rgb = step_c.unsqueeze(-1) * m[0:3][None, None, :]
        s0_nx = (m[8] * bev_bell) * self.s0_gx
        s0_ny = (m[8] * bev_bell) * self.s0_gy
        s0_ao = step_c * m[3]
        s0_rgh = step_c * m[4] + bev_bell * m[5]
        if self.is_dielectric:
            s0_met = torch.zeros_like(d)
        else:
            u_met = (d - m[14]) / m[15]
            met_step = _hermite01_torch(0.5 * (u_met + 1.0))
            rim_t = torch.clamp(1.0 - torch.abs(u_met), 0.0, 1.0)
            s0_met = m[12] * met_step + m[13] * (rim_t * rim_t)
        acc = acc + torch.stack(
            [s0_rgb[..., 0], s0_rgb[..., 1], s0_rgb[..., 2], s0_nx, s0_ny, s0_ao, s0_rgh, s0_met, torch.zeros_like(d)],
            dim=-1,
        )

        # 3. S1a: 4 x Band32
        kxy = 0.25 * _softsign_torch(self.band_kxy_raw)
        warp = 0.25 * torch.sigmoid(self.band_warp_raw)
        turns_b = (
            kxy[:, 0, None, None] * self.gx_f[None, :, :]
            + kxy[:, 1, None, None] * self.gy_f[None, :, :]
            + self.band_phase_turns[:, None, None]
            + warp[:, None, None] * self.band_pert
        )
        _, carriers_b = _sincos_turns_torch(turns_b)
        bgain = self.band_gain
        if self.is_dielectric:
            bgain = torch.cat([bgain[:, :7], torch.zeros_like(bgain[:, 7:8]), bgain[:, 8:9]], dim=-1)
        acc = acc + torch.einsum("bhw,bc->hwc", carriers_b, bgain)

        # 4. S1b: 16 x Phasor16 (exact `csrc/material_phasor.cpp` formula!)
        cx_pos, cy_pos, freq0, rad, beta = self.decoded_phasor_params()
        dx = self.rel_x16[None, :, :] - cx_pos[:, None, None]
        dy = self.rel_y16[None, :, :] - cy_pos[:, None, None]
        rad_sq = (rad * rad)[:, None, None]
        dist_sq = dx * dx + dy * dy
        in_supp = (dist_sq < rad_sq).to(torch.float32)

        uy_p, ux_p = _sincos_turns_torch(self.phasor_dir_turns)
        ux = ux_p[:, None, None]
        uy = uy_p[:, None, None]
        u_par = dx * ux + dy * uy
        u_perp = -dx * uy + dy * ux
        inv_rad_sq = 1.0 / rad_sq
        q = torch.clamp(dist_sq * inv_rad_sq, 0.0, 1.0)
        beta_sq = (beta * beta)[:, None, None]
        qa = (u_par * u_par + beta_sq * (u_perp * u_perp)) * inv_rad_sq

        env = _exp_neg_torch(_PI * qa)
        _, cq = _sincos_turns_torch(0.5 * q)
        win = env * (0.5 + 0.5 * cq) * in_supp

        freq = (freq0 * self.phasor_oct_scale)[:, None, None]
        sp, cp = _sincos_turns_torch(freq * u_par + self.phasor_phase_turns[:, None, None])
        psi = win * cp
        psi_quad = -win * sp

        pa = self.phasor_amp
        p_met = torch.zeros_like(pa[:, 4]) if self.is_dielectric else pa[:, 4]
        rgb_gain = pa[:, 0:1] * self.phasor_chroma_rgb  # [16, 3]
        ph_rgb = torch.einsum("khw,kc->hwc", psi, rgb_gain)
        # `phasor_quad_normal` is 1 for all 16 records
        ph_nx = torch.einsum("khw,k->hw", psi_quad * ux, pa[:, 1])
        ph_ny = torch.einsum("khw,k->hw", psi_quad * uy, pa[:, 1])
        ph_ao = torch.einsum("khw,k->hw", psi, pa[:, 2])
        ph_rgh = torch.einsum("khw,k->hw", psi, pa[:, 3])
        ph_met = torch.einsum("khw,k->hw", psi, p_met)
        ph_aux = torch.einsum("khw,k->hw", psi, pa[:, 5])
        acc = acc + torch.cat(
            [ph_rgb, ph_nx[..., None], ph_ny[..., None], ph_ao[..., None], ph_rgh[..., None], ph_met[..., None], ph_aux[..., None]],
            dim=-1,
        )

        # 5. S2a: 64-dim MicroPriorV2
        z_lat = _softsign_torch(self.s2_latent_raw)
        if self.is_dielectric:
            z_lat = torch.cat([z_lat[:61], z_lat.new_zeros(1), z_lat[62:]], dim=0)
        micro_detail = self.micro_prior_sheet(z_lat)
        # First five channels are linear RGB and +Nxy/Nz, not code values.
        # Defer to physical composition; scalar AO/Rough/Metal/Aux remain linear.
        acc = acc + torch.cat([torch.zeros_like(micro_detail[..., :5]), micro_detail[..., 5:]], dim=-1)

        # 6. S2b: 16 stateless global FastNoiseLite bands + 8x9 mixer
        d_soft = (d / (3.0 + torch.abs(d))).unsqueeze(-1)
        gain_b = F.softplus(self.cond_gain_raw)
        rmix_b = torch.sigmoid(self.cond_ridge_raw)
        s0g_b = _softsign_torch(self.cond_s0_gate_raw)
        u_act = (self.s2_cond_raw - self.cond_bias[None, None, :]) * gain_b[None, None, :]
        n_lin = _softsign_torch(u_act)
        n_ridge = 1.0 - 2.0 * torch.abs(n_lin)
        shaped = ((1.0 - rmix_b[None, None, :]) * n_lin + rmix_b[None, None, :] * n_ridge) * (1.0 + s0g_b[None, None, :] * d_soft)
        feat8 = shaped @ self.cond_proj
        cmix = self.s2_cross_mix
        if self.is_dielectric:
            cmix = torch.cat([cmix[:, :7], torch.zeros_like(cmix[:, 7:8]), cmix[:, 8:9]], dim=-1)
        acc = acc + (feat8 @ cmix)

        # 7. S3a: 8 x SlopeMoment16 exact PSD covariance & Toksvig/LEAN effective roughness
        ex, ey, exx, exy, eyy, k_r = self.decoded_raw_moments()
        mom_stack = torch.stack([ex, ey, exx, exy, eyy, k_r], dim=-1)  # [8, 6]
        mom_px = torch.einsum("hwl,lp->hwp", self.s3_lobe_norm, mom_stack)  # [288, 288, 6]
        mu_x, mu_y = mom_px[..., 0], mom_px[..., 1]
        s_xx = mom_px[..., 2] - mu_x * mu_x
        s_xy = mom_px[..., 3] - mu_x * mu_y
        s_yy = mom_px[..., 4] - mu_y * mu_y
        k_rough = mom_px[..., 5]

        tr = 0.5 * (s_xx + s_yy)
        diff_s = 0.5 * (s_xx - s_yy)
        rad_s = torch.sqrt(diff_s * diff_s + s_xy * s_xy + 1.0e-18)
        l_max = torch.clamp(tr + rad_s, min=0.0)
        l_min = torch.clamp(tr - rad_s, min=0.0)
        iso_cov = 0.5 * (l_max + l_min)  # == 0.5 * (psd_xx + psd_yy) identically!

        base_full = material_base_t[None, None, :] + acc
        nx_cur = torch.clamp(base_full[..., 3] * 2.0 - 1.0, -0.97, 0.97)
        ny_cur = torch.clamp(base_full[..., 4] * 2.0 - 1.0, -0.97, 0.97)
        nz_cur = torch.sqrt(torch.clamp(1.0 - nx_cur * nx_cur - ny_cur * ny_cur, min=0.0324))
        rgb_new = _add_linear_rgb_detail_torch(base_full[..., :3], micro_detail[..., :3])
        sx_new = _add_prior_to_height_slope_torch(nx_cur, nz_cur, micro_detail[..., 3], mu_x)
        sy_new = _add_prior_to_height_slope_torch(ny_cur, nz_cur, micro_detail[..., 4], mu_y)
        inv_nlen = torch.rsqrt(1.0 + sx_new * sx_new + sy_new * sy_new)
        nx_new = torch.clamp(-sx_new * inv_nlen, -0.98, 0.98) * 0.5 + 0.5
        ny_new = torch.clamp(-sy_new * inv_nlen, -0.98, 0.98) * 0.5 + 0.5

        r_cur = torch.clamp(base_full[..., 6], 0.03, 1.0)
        r2 = r_cur * r_cur
        r4_eff = torch.clamp((r2 * r2) * (1.0 + k_rough) + 2.0 * iso_cov, 0.0009 * 0.0009, 1.0)
        r_eff = torch.sqrt(torch.sqrt(r4_eff))

        out_full = torch.cat(
            [rgb_new, nx_new[..., None], ny_new[..., None], base_full[..., 5:6], r_eff[..., None], base_full[..., 7:9]],
            dim=-1,
        )
        return out_full - material_base_t[None, None, :]

    @torch.no_grad()
    def export_cpp_param(self, material_base_t: torch.Tensor, halo_s3: _CanonicalHaloSharedParams) -> MacroblockBParamF32:
        """Export current float32 parameters into exact C ABI `MacroblockBParamF32` struct."""
        p = MacroblockBParamF32()
        p.origin_x = int(self.origin[0])
        p.origin_y = int(self.origin[1])
        p.seed = int(self.seed)
        p.rough_bin = int(self.rough_bin)
        p.is_dielectric = 1 if self.is_dielectric else 0
        p.enable_s3_halo = 1 if self.cfg.enable_s3_canonical_halo else 0
        p.enable_s3_shared_micro = int(halo_s3.shared_micro_enabled)
        p.shared_micro_channel_mask = int(halo_s3.shared_micro_mask)
        for i in range(64):
            p.shared_micro_latent[i] = int(halo_s3.shared_micro_latent[i])

        mb = material_base_t.detach().cpu().numpy()
        dc = self.header_dc.detach().cpu().numpy()
        for c in range(9):
            p.material_base[c] = 0.0 if (self.is_dielectric and c == 7) else float(mb[c])
            p.header_dc[c] = 0.0 if (self.is_dielectric and c == 7) else float(dc[c])

        hb = self.header_bilinear.detach().cpu().numpy()
        for c in range(8):
            for k in range(4):
                p.header_bilinear[c][k] = float(hb[c, k])

        s0m = self.decoded_s0_meta().detach().cpu().numpy()
        for i in range(16):
            p.s0_meta[i] = float(s0m[i])

        kxy_b = (0.25 * _softsign_torch(self.band_kxy_raw)).detach().cpu().numpy()
        ph_b = self.band_phase_turns.detach().cpu().numpy()
        wp_b = (0.25 * torch.sigmoid(self.band_warp_raw)).detach().cpu().numpy()
        gn_b = self.band_gain.detach().cpu().numpy()
        for b in range(4):
            p.band_seed[b] = int(self.band_seeds[b])
            p.band_log_cell[b] = int(self.band_log_cells[b])
            p.band_kx_turns[b] = float(kxy_b[b, 0])
            p.band_ky_turns[b] = float(kxy_b[b, 1])
            p.band_phase_turns[b] = float(ph_b[b])
            p.band_warp_turns[b] = float(wp_b[b])
            for c in range(9):
                p.band_gain[b][c] = 0.0 if (self.is_dielectric and c == 7) else float(gn_b[b, c])

        cx_p, cy_p, f0_p, rad_p, beta_p = [t.detach().cpu().numpy() for t in self.decoded_phasor_params()]
        dir_p = self.phasor_dir_turns.detach().cpu().numpy()
        ph_p = self.phasor_phase_turns.detach().cpu().numpy()
        amp_p = self.phasor_amp.detach().cpu().numpy()
        for k in range(16):
            p.phasor_oct_shift[k] = int(self.phasor_oct_shift[k])
            p.phasor_chroma_code[k] = int(self.phasor_chroma_code[k])
            p.phasor_quad_normal[k] = int(self.phasor_quad_normal[k])
            p.phasor_cx_pos[k] = float(cx_p[k])
            p.phasor_cy_pos[k] = float(cy_p[k])
            p.phasor_dir_turns[k] = float(dir_p[k])
            p.phasor_freq0[k] = float(f0_p[k])
            p.phasor_phase_turns[k] = float(ph_p[k])
            p.phasor_radius[k] = float(rad_p[k])
            p.phasor_beta_perp[k] = float(beta_p[k])
            for a in range(6):
                p.phasor_amp[k][a] = 0.0 if (self.is_dielectric and a == 4) else float(amp_p[k, a])

        z_lat = _softsign_torch(self.s2_latent_raw).detach().cpu().numpy()
        for i in range(64):
            p.s2_latent[i] = 0.0 if (self.is_dielectric and i == 61) else float(z_lat[i])

        cb = self.cond_bias.detach().cpu().numpy()
        cg = F.softplus(self.cond_gain_raw).detach().cpu().numpy()
        cr = torch.sigmoid(self.cond_ridge_raw).detach().cpu().numpy()
        csg = _softsign_torch(self.cond_s0_gate_raw).detach().cpu().numpy()
        cpj = self.cond_proj.detach().cpu().numpy()
        cmx = self.s2_cross_mix.detach().cpu().numpy()
        for b in range(16):
            p.cond_mode[b] = int(self.cond_modes[b])
            p.cond_seed[b] = int(self.cond_seeds[b])
            p.cond_freq[b] = float(self.cond_freqs[b])
            p.cond_angle_turns[b] = float(self.cond_angles[b])
            p.cond_aspect[b] = float(self.cond_aspects[b])
            p.cond_bias[b] = float(cb[b])
            p.cond_gain[b] = float(cg[b])
            p.cond_ridge_mix[b] = float(cr[b])
            p.cond_s0_gate[b] = float(csg[b])
            for r in range(8):
                p.cond_proj[b][r] = float(cpj[b, r])
        for r in range(8):
            for c in range(9):
                p.s2_cross_mix[r][c] = 0.0 if (self.is_dielectric and c == 7) else float(cmx[r, c])

        ex, ey, exx, exy, eyy, k_r = [t.detach().cpu().numpy() for t in self.decoded_raw_moments()]
        for m in range(8):
            p.mom_cx_q8[m] = int(self.mom_cx_q8[m])
            p.mom_cy_q8[m] = int(self.mom_cy_q8[m])
            p.mom_region_spec[m] = int(self.mom_region_spec[m])
            p.mom_weight_q8[m] = int(self.mom_weight_q8[m])
            p.mom_ex[m] = float(ex[m])
            p.mom_ey[m] = float(ey[m])
            p.mom_exx[m] = float(exx[m])
            p.mom_exy[m] = float(exy[m])
            p.mom_eyy[m] = float(eyy[m])
            p.mom_k_rough[m] = float(k_r[m])

        return halo_s3.export_cpp_halo(self.blk_idx,p)

    def quota_ledger(self) -> Dict[str, Any]:
        header_b = 8 + 56
        s0_b = len(self.s0_stream) + 32 + 32
        s1_b = self.cfg.s1_band_count * 32 + self.cfg.s1_phasor_count * 16 + 64
        s2_b = self.cfg.s2_latent_dim + self.cfg.s2_cond_band_count * 16 + 64 + 448
        s3_b = self.cfg.s3_moment_count * 16 + self.cfg.s3_edge_count * 32 + 64
        total_b = header_b + s0_b + s1_b + s2_b + s3_b
        return {
            "origin": list(self.origin),
            "header_bytes": header_b,
            "s0_stream_bytes": len(self.s0_stream),
            "s0_slot_bytes": s0_b,
            "s0_info": self.s0_info,
            "s1_slot_bytes": s1_b,
            "s2_slot_bytes": s2_b,
            "s3_slot_bytes": s3_b,
            "s3_shared_micro_bytes": 64 if self.cfg.enable_s3_shared_micro else 0,
            "s3_shared_micro_latent_bytes": 62 if self.cfg.enable_s3_shared_micro else 0,
            "s3_shared_micro_mask_bytes": 2 if self.cfg.enable_s3_shared_micro else 0,
            "s3_entropy_reserve_bytes": 0 if self.cfg.enable_s3_shared_micro else 64,
            "total_nominal_bytes": total_b,
            "within_2048_budget": total_b <= 2048,
        }


class Gate2Window512Model(nn.Module):
    """Joint 2x2 macroblock window model with mandatory zero-PyTorch C++20 golden synthesis parity."""

    def __init__(
        self,
        window_512_u8: np.ndarray,
        active_512: np.ndarray,
        prior_v2: MicroPriorV2,
        *,
        cfg: Gate2FitConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.prior_v2 = prior_v2
        w_f32 = window_512_u8.astype(np.float32) / 255.0
        act = active_512.astype(bool)
        if not np.any(act):
            act = np.ones((512, 512), dtype=bool)

        floor_f = cfg.dielectric_floor_u8 / 255.0
        self.is_pure_dielectric = bool(float(np.max(w_f32[..., 7][act])) <= floor_f)
        mat_base = np.median(w_f32[act], axis=0).astype(np.float32)
        if self.is_pure_dielectric or mat_base[7] <= floor_f:
            mat_base[7] = 0.0
        self.register_buffer("material_base", torch.tensor(mat_base, dtype=torch.float32, device=device))

        sheets_288 = extract_window512_macro288_sheets(w_f32)
        act_pad = np.pad(act, ((16, 16), (16, 16)), mode="edge")
        acts_288 = [act_pad[oy : oy + 288, ox : ox + 288] for oy in (0, 256) for ox in (0, 256)]
        origins = [(0, 0), (256, 0), (0, 256), (256, 256)]

        self.blocks = nn.ModuleList(
            [
                _SingleMacroblockSynthesizer(
                    sheets_288[i],
                    acts_288[i],
                    mat_base,
                    prior_v2,
                    origin=origins[i],
                    blk_idx=i,
                    is_dielectric=self.is_pure_dielectric,
                    cfg=cfg,
                    device=device,
                )
                for i in range(4)
            ]
        )
        if cfg.enable_s3_shared_micro and not cfg.enable_s3_canonical_halo:
            raise ValueError("Shared S3 micro-field requires canonical Halo")
        self.halo_s3 = _CanonicalHaloSharedParams(
            w_f32,
            mat_base,
            is_dielectric=self.is_pure_dielectric,
            device=device,
            shared_micro=(window_512_u8, act, prior_v2) if cfg.enable_s3_shared_micro else None,
        )

    def forward_sheets_288(self) -> List[torch.Tensor]:
        sheets: List[torch.Tensor] = []
        use_ckpt = torch.is_grad_enabled()
        for i, blk in enumerate(self.blocks):
            if use_ckpt:
                ac = torch_checkpoint(blk.synthesize_interior_ac, self.material_base, use_reentrant=False)
            else:
                ac = blk.synthesize_interior_ac(self.material_base)
            if self.cfg.enable_s3_canonical_halo:
                ac = self.halo_s3(i, ac)
            sh = torch.clamp(self.material_base[None, None, :] + ac, 0.0, 1.0)
            if self.is_pure_dielectric:
                sh = torch.cat([sh[..., :7], torch.zeros_like(sh[..., 7:8]), sh[..., 8:9]], dim=-1)
            sheets.append(sh)
        return sheets

    @torch.no_grad()
    def eval_golden_cpp_sheets_and_verify_parity(self) -> Tuple[List[np.ndarray], float]:
        """Synthesize all 4 `(288, 288, 9)` sheets via zero-PyTorch C++20 `oegproc_asset.dll` and verify PyTorch parity!"""
        torch_sheets = self.forward_sheets_288()
        cpp_sheets: List[np.ndarray] = []
        max_diff = 0.0
        worst = None
        worst_prior = None
        for i, blk in enumerate(self.blocks):
            c_param = blk.export_cpp_param(self.material_base, self.halo_s3)
            c_grid = eval_macroblock_b_f32_grid(c_param, blk.s0_stream, self.prior_v2)
            t_grid = torch_sheets[i].detach().cpu().numpy()
            abs_error = np.abs(t_grid - c_grid)
            diff = float(np.max(abs_error))
            if diff > max_diff:
                y, x, c = np.unravel_index(np.argmax(abs_error), abs_error.shape)
                worst = (i, int(y)-16, int(x)-16, int(c), float(t_grid[y,x,c]),
                         float(c_grid[y,x,c]), int(np.count_nonzero(abs_error > self.cfg.cpp_parity_tol)))
                worst_prior = (int(c_param.seed), int(c_param.rough_bin), list(blk.origin),
                               np.asarray(list(c_param.s2_latent), dtype="<f4").tobytes().hex())
            max_diff = max(max_diff, diff)
            cpp_sheets.append(c_grid)
        if max_diff > self.cfg.cpp_parity_tol:
            raise AssertionError(
                f"PyTorch vs C++20 golden forward synthesis parity exceeded {self.cfg.cpp_parity_tol}: max_diff={max_diff:.9g}; worst (block, y, x, channel, torch, cpp, failed_values)={worst}; prior replay (seed, rough_bin, origin, latent_f32_hex)={worst_prior}"
            )
        return cpp_sheets, max_diff


# ---------------------------------------------------------------------------
# Pure Physical SVBRDF Analysis-by-Synthesis Loss (Zero Judge / Zero Mask!)
# ---------------------------------------------------------------------------

class _PhysicalSvbrdfLoss(nn.Module):
    """Universal physical SVBRDF objective (Oklab, gradients, 1D W1, 2D PSD, multi-scale LEAN, GGX)."""

    def __init__(self, target_u8: np.ndarray, active_mask: np.ndarray, *, floor_u8: int, device: torch.device) -> None:
        super().__init__()
        tgt_f = target_u8.astype(np.float32) / 255.0
        self.floor_f = float(floor_u8) / 255.0
        diel_m = tgt_f[..., 7] <= self.floor_f
        tgt_clean = tgt_f.copy()
        tgt_clean[..., 7] = np.where(diel_m, 0.0, tgt_f[..., 7])

        act = active_mask.astype(bool)
        if not np.any(act):
            act = np.ones(target_u8.shape[:2], dtype=bool)
        self.register_buffer("target", torch.tensor(tgt_clean, dtype=torch.float32, device=device))
        self.register_buffer("act_f", torch.tensor(act.astype(np.float32), dtype=torch.float32, device=device))
        self.register_buffer("diel_f", torch.tensor((act & diel_m).astype(np.float32), dtype=torch.float32, device=device))
        self._act_bool = torch.tensor(act, dtype=torch.bool, device=device)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        lights = []
        for k in range(7):
            az = k * 2.39996323
            el = 0.45 + 0.12 * (k % 3)
            vx, vy, vz = math.sin(el) * math.cos(az), math.sin(el) * math.sin(az), math.cos(el)
            lights.append((vx, vy, vz, -vx, -vy, vz, 2.5))
        s80, c80 = math.sin(math.radians(80.0)), math.cos(math.radians(80.0))
        lights.append((0.0, -s80, c80, 0.0, s80, c80, 3.0))
        self._lights = lights

        wy = np.hanning(512).astype(np.float32)[:, None]
        wx = np.hanning(512).astype(np.float32)[None, :]
        self.register_buffer("hann2d", torch.tensor(wy * wx, dtype=torch.float32, device=device))

        with torch.no_grad():
            tgt_t = self.target
            ok_t = self._srgb_to_oklab(tgt_t[..., 0:3])
            struct_t = torch.stack([ok_t[..., 0], tgt_t[..., 3], tgt_t[..., 4], tgt_t[..., 6], tgt_t[..., 7] * 3.0], dim=-1)
            gx_t, gy_t = self._sobel_xy(struct_t)
            g_mag_t = torch.sqrt(gx_t * gx_t + gy_t * gy_t + 1.0e-6)
            edge_w = 1.0 + 4.0 * torch.clamp(g_mag_t / 0.15, 0.0, 2.0)
            mom_t = self._lean_moments(tgt_t)
            sig_t = (ok_t[..., 0] + 0.45 * (tgt_t[..., 3] + tgt_t[..., 4] - 1.0) + 0.35 * tgt_t[..., 6]) * self.hann2d
            amp_t = torch.log1p(torch.sqrt(torch.abs(torch.fft.rfft2(sig_t)) ** 2 + 1.0e-8) * 0.05)
            ggx_t = self._ggx_render_flat(tgt_t[self._act_bool])
            gt_s, _ = torch.sort(ggx_t[:, -3:], dim=0)
            self.register_buffer("_ok_t", ok_t)
            self.register_buffer("_gx_t", gx_t)
            self.register_buffer("_gy_t", gy_t)
            self.register_buffer("_edge_w", edge_w)
            self.register_buffer("_mom_t", mom_t)
            self.register_buffer("_amp_t", amp_t)
            self.register_buffer("_ggx_t", ggx_t)
            self.register_buffer("_gt_s", gt_s)

    @staticmethod
    def _srgb_to_linear_t(x: torch.Tensor) -> torch.Tensor:
        c = torch.clamp(x, 0.0, 1.0)
        return torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))

    def _srgb_to_oklab(self, rgb: torch.Tensor) -> torch.Tensor:
        lin = self._srgb_to_linear_t(rgb)
        r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
        l = torch.pow(torch.clamp(0.41222147 * r + 0.53633254 * g + 0.05144599 * b, min=1.0e-6), 1.0 / 3.0)
        m = torch.pow(torch.clamp(0.21190350 * r + 0.68069955 * g + 0.10739696 * b, min=1.0e-6), 1.0 / 3.0)
        s = torch.pow(torch.clamp(0.08830246 * r + 0.28171884 * g + 0.62997870 * b, min=1.0e-6), 1.0 / 3.0)
        return torch.stack(
            [
                0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
                1.97799850 * l - 2.42859220 * m + 0.45059371 * s,
                0.02590404 * l + 0.78277177 * m - 0.80867577 * s,
            ],
            dim=-1,
        )

    def _sobel_xy(self, img_hwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = img_hwc.shape[-1]
        t = img_hwc.permute(2, 0, 1).unsqueeze(0)
        tp = F.pad(t, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(tp, self.sobel_x.expand(c, 1, 3, 3), groups=c).squeeze(0).permute(1, 2, 0)
        gy = F.conv2d(tp, self.sobel_y.expand(c, 1, 3, 3), groups=c).squeeze(0).permute(1, 2, 0)
        return gx, gy

    @staticmethod
    def _lean_moments(sheet: torch.Tensor) -> torch.Tensor:
        nx = torch.clamp(sheet[..., 3] * 2.0 - 1.0, -0.98, 0.98)
        ny = torch.clamp(sheet[..., 4] * 2.0 - 1.0, -0.98, 0.98)
        nz = torch.clamp(torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=1.0e-4)), min=0.18)
        bx = -nx / nz
        by = -ny / nz
        r4h = 0.5 * (torch.clamp(sheet[..., 6], 0.03, 1.0) ** 4)
        return torch.stack([bx, by, bx * bx + r4h, by * by + r4h, bx * by], dim=-1)

    def _ggx_render_flat(self, sheet_flat: torch.Tensor) -> torch.Tensor:
        c_lin = self._srgb_to_linear_t(sheet_flat[:, 0:3])
        metal = torch.clamp(sheet_flat[:, 7:8], 0.0, 1.0)
        ao = torch.clamp(sheet_flat[:, 5:6], 0.0, 1.0)
        rough = torch.clamp(sheet_flat[:, 6], 0.035, 1.0)
        nx = torch.clamp(sheet_flat[:, 3] * 2.0 - 1.0, -0.99, 0.99)
        ny = torch.clamp(sheet_flat[:, 4] * 2.0 - 1.0, -0.99, 0.99)
        nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=1.0e-4))
        c_diff = c_lin * (1.0 - metal)
        f0 = 0.04 * (1.0 - metal) + c_lin * metal
        a2 = (rough * rough) ** 2
        kg = ((rough + 1.0) ** 2) * 0.125
        inv_pi = 1.0 / math.pi
        outs = []
        for vx, vy, vz, lx, ly, lz, rad in self._lights:
            hx, hy, hz = vx + lx, vy + ly, vz + lz
            hn = math.sqrt(hx * hx + hy * hy + hz * hz)
            hx, hy, hz = hx / hn, hy / hn, hz / hn
            ndl = torch.clamp(nx * lx + ny * ly + nz * lz, min=1.0e-4)
            ndv = torch.clamp(nx * vx + ny * vy + nz * vz, min=0.04)
            ndh = torch.clamp(nx * hx + ny * hy + nz * hz, min=0.0)
            vdh = max(0.0, vx * hx + vy * hy + vz * hz)
            denom = ndh * ndh * (a2 - 1.0) + 1.0
            d_ggx = a2 * inv_pi / torch.clamp(denom * denom, min=1.0e-5)
            gv = ndv / torch.clamp(ndv * (1.0 - kg) + kg, min=1.0e-4)
            gl = ndl / torch.clamp(ndl * (1.0 - kg) + kg, min=1.0e-4)
            ft = f0 + (1.0 - f0) * ((1.0 - vdh) ** 5)
            spec = (d_ggx * gv * gl) / torch.clamp(4.0 * ndv * ndl, min=0.035)
            lo = rad * ndl.unsqueeze(-1) * (c_diff * inv_pi * ao + ft * spec.unsqueeze(-1))
            outs.append(torch.sqrt(torch.clamp(lo / (1.0 + lo), 0.0, 1.0) + 1.0e-6))
        return torch.cat(outs, dim=-1)

    def forward(self, pred_512: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        tgt = self.target
        w_act = self.act_f
        act_denom = torch.clamp(torch.sum(w_act), min=1.0)

        ok_p = self._srgb_to_oklab(pred_512[..., 0:3])
        ok_t = self._ok_t

        l_color = torch.sum(w_act.unsqueeze(-1) * torch.sqrt(torch.square(ok_p - ok_t) + 1.0e-6)) / act_denom
        c_diff = pred_512 - tgt
        l_surf = torch.sum(
            w_act
            * (
                1.5 * torch.sqrt(c_diff[..., 3] ** 2 + 1.0e-6)
                + 1.5 * torch.sqrt(c_diff[..., 4] ** 2 + 1.0e-6)
                + 0.8 * torch.sqrt(c_diff[..., 5] ** 2 + 1.0e-6)
                + 1.6 * torch.sqrt(c_diff[..., 6] ** 2 + 1.0e-6)
                + 3.5 * torch.sqrt(c_diff[..., 7] ** 2 + 1.0e-6)
                + 0.5 * torch.sqrt(c_diff[..., 8] ** 2 + 1.0e-6)
            )
        ) / act_denom

        diel_denom = torch.clamp(torch.sum(self.diel_f), min=1.0)
        l_diel = 80.0 * torch.sum(self.diel_f * torch.square(F.relu(pred_512[..., 7] - 0.0015))) / diel_denom

        struct_p = torch.stack([ok_p[..., 0], pred_512[..., 3], pred_512[..., 4], pred_512[..., 6], pred_512[..., 7] * 3.0], dim=-1)
        gx_p, gy_p = self._sobel_xy(struct_p)
        l_grad = torch.sum(
            w_act.unsqueeze(-1)
            * self._edge_w
            * (torch.sqrt((gx_p - self._gx_t) ** 2 + 1.0e-6) + torch.sqrt((gy_p - self._gy_t) ** 2 + 1.0e-6))
        ) / act_denom

        mom_p = self._lean_moments(pred_512)
        mom_t = self._mom_t
        l_lean = pred_512.new_tensor(0.0)
        for blk_sz in (4, 8, 16, 128):
            mp_b = F.avg_pool2d(mom_p.permute(2, 0, 1).unsqueeze(0), blk_sz, blk_sz).squeeze(0).permute(1, 2, 0)
            mt_b = F.avg_pool2d(mom_t.permute(2, 0, 1).unsqueeze(0), blk_sz, blk_sz).squeeze(0).permute(1, 2, 0)
            va_b = F.avg_pool2d(w_act[None, None], blk_sz, blk_sz).squeeze() >= 0.70
            if torch.any(va_b):
                psxx = torch.clamp(mp_b[..., 2] - mp_b[..., 0] ** 2, min=1.0e-6)
                psyy = torch.clamp(mp_b[..., 3] - mp_b[..., 1] ** 2, min=1.0e-6)
                psxy = mp_b[..., 4] - mp_b[..., 0] * mp_b[..., 1]
                tsxx = torch.clamp(mt_b[..., 2] - mt_b[..., 0] ** 2, min=1.0e-6)
                tsyy = torch.clamp(mt_b[..., 3] - mt_b[..., 1] ** 2, min=1.0e-6)
                tsxy = mt_b[..., 4] - mt_b[..., 0] * mt_b[..., 1]
                frob = torch.sqrt((psxx - tsxx) ** 2 + (psyy - tsyy) ** 2 + 2.0 * (psxy - tsxy) ** 2 + 1.0e-8)
                ref_f = torch.sqrt(tsxx ** 2 + tsyy ** 2 + 2.0 * tsxy ** 2) + 0.020
                mean_err = torch.sqrt((mp_b[..., 0] - mt_b[..., 0]) ** 2 + (mp_b[..., 1] - mt_b[..., 1]) ** 2 + 1.0e-8)
                if blk_sz == 128:
                    l_lean = l_lean + 2.5 * torch.mean((frob / ref_f)[va_b]) + 4.0 * torch.mean(mean_err[va_b])
                else:
                    ptr_s, _ = torch.sort((psxx + psyy)[va_b])
                    ttr_s, _ = torch.sort((tsxx + tsyy)[va_b])
                    l_lean = l_lean + 1.2 * torch.mean(torch.sqrt((ptr_s - ttr_s) ** 2 + 1.0e-8)) / (torch.mean(ttr_s) + 0.020)

        sig_p = (ok_p[..., 0] + 0.45 * (pred_512[..., 3] + pred_512[..., 4] - 1.0) + 0.35 * pred_512[..., 6]) * self.hann2d
        amp_p = torch.log1p(torch.sqrt(torch.abs(torch.fft.rfft2(sig_p)) ** 2 + 1.0e-8) * 0.05)
        l_psd = 0.6 * torch.mean(torch.sqrt((amp_p - self._amp_t) ** 2 + 1.0e-8))

        l_w1 = pred_512.new_tensor(0.0)
        w1_cnt = 0
        for ty in range(0, 512, 128):
            for tx in range(0, 512, 128):
                m_sub = self._act_bool[ty : ty + 128, tx : tx + 128]
                if int(m_sub.sum().item()) >= 64:
                    op_s, _ = torch.sort(ok_p[ty : ty + 128, tx : tx + 128][m_sub], dim=0)
                    ot_s, _ = torch.sort(ok_t[ty : ty + 128, tx : tx + 128][m_sub], dim=0)
                    rp_s, _ = torch.sort(pred_512[ty : ty + 128, tx : tx + 128, 6][m_sub])
                    rt_s, _ = torch.sort(tgt[ty : ty + 128, tx : tx + 128, 6][m_sub])
                    l_w1 = l_w1 + torch.mean(torch.sqrt((op_s - ot_s) ** 2 + 1.0e-8)) + 0.5 * torch.mean(torch.sqrt((rp_s - rt_s) ** 2 + 1.0e-8))
                    w1_cnt += 1
        if w1_cnt > 0:
            l_w1 = l_w1 / float(w1_cnt)

        pred_flat = pred_512[self._act_bool]
        if torch.is_grad_enabled():
            ggx_p = torch_checkpoint(self._ggx_render_flat, pred_flat, use_reentrant=False)
        else:
            ggx_p = self._ggx_render_flat(pred_flat)
        l_ggx_pt = torch.mean(torch.sqrt((ggx_p - self._ggx_t) ** 2 + 1.0e-8))
        gp_s, _ = torch.sort(ggx_p[:, -3:], dim=0)
        l_ggx = 1.2 * l_ggx_pt + 1.5 * torch.mean(torch.sqrt((gp_s - self._gt_s) ** 2 + 1.0e-8))

        total = 1.8 * l_color + 1.4 * l_surf + l_diel + 1.3 * l_grad + 1.4 * l_lean + l_psd + 1.6 * l_w1 + l_ggx
        parts = {
            "total": float(total.detach().item()),
            "color": float(l_color.detach().item()),
            "surf": float(l_surf.detach().item()),
            "diel": float(l_diel.detach().item()),
            "grad": float(l_grad.detach().item()),
            "lean": float(l_lean.detach().item()),
            "psd": float(l_psd.detach().item()),
            "w1": float(l_w1.detach().item()),
            "ggx": float(l_ggx.detach().item()),
        }
        return total, parts


def _sheets288_torch_to_pages16(sheets_4x288: List[torch.Tensor]) -> torch.Tensor:
    pages = []
    for sh in sheets_4x288:
        pages.extend([sh[8:152, 8:152], sh[8:152, 136:280], sh[136:280, 8:152], sh[136:280, 136:280]])
    return torch.stack(pages, dim=0)


def _pages16_torch_to_512(pages_16: torch.Tensor) -> torch.Tensor:
    cores = []
    for b in range(4):
        q = pages_16[4 * b : 4 * b + 4, 8:136, 8:136, :]
        cores.append(torch.cat([torch.cat([q[0], q[1]], dim=1), torch.cat([q[2], q[3]], dim=1)], dim=0))
    return torch.cat([torch.cat([cores[0], cores[1]], dim=1), torch.cat([cores[2], cores[3]], dim=1)], dim=0)


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 1.0
    rx = np.argsort(np.argsort(np.asarray(xs, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(ys, dtype=np.float64))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1.0e-12 else 1.0


def fit_window512_gate2_group_b(
    window_512_u8: np.ndarray,
    active_512: np.ndarray,
    prior_v2: MicroPriorV2,
    *,
    cfg: Gate2FitConfig = DEFAULT_GATE2_FIT_CONFIG,
    tag_prefix: str = "win",
) -> Dict[str, Any]:
    """Run controlled Group B open-loop (`B_open`) vs post-BC closed-loop (`B_postbc`) with C++20 golden synthesis."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261224)

    seed_model = Gate2Window512Model(window_512_u8, active_512, prior_v2, cfg=cfg, device=device)
    # 1. Verify PyTorch vs C++20 golden synthesis parity at initialization (`<= 2.0e-6`)!
    _, init_cpp_parity_diff = seed_model.eval_golden_cpp_sheets_and_verify_parity()
    quota_ledgers = [blk.quota_ledger() for blk in seed_model.blocks]
    assert all(item["within_2048_budget"] for item in quota_ledgers)

    loss_fn = _PhysicalSvbrdfLoss(window_512_u8, active_512, floor_u8=cfg.dielectric_floor_u8, device=device)
    bc_surrogate = ExactSealedBc7Bc5Surrogate(device=device)

    # Shared Stage 1 (`Adam` warmup) + Stage 2 (`L-BFGS` Strong-Wolfe quasi-Newton polishing)
    t_shared0 = time.perf_counter()
    opt_warm = torch.optim.Adam(seed_model.parameters(), lr=cfg.adam_lr)
    sched_warm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_warm, T_max=cfg.warmup_adam_iters, eta_min=cfg.adam_lr * 0.25)
    shared_trace: List[Dict[str, Any]] = []

    for step in range(1, cfg.warmup_adam_iters + 1):
        opt_warm.zero_grad(set_to_none=True)
        pg = _sheets288_torch_to_pages16(seed_model.forward_sheets_288())
        loss, parts = loss_fn(_pages16_torch_to_512(pg))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(seed_model.parameters(), cfg.grad_clip_norm)
        opt_warm.step()
        sched_warm.step()
        if step == 1 or step == cfg.warmup_adam_iters:
            shared_trace.append({"phase": "adam_warmup", "step": step, **parts})

    # Stage 2: Trust-region damped Strong-Wolfe L-BFGS second-order quasi-Newton polishing
    lbfgs_evals = 0
    lbfgs_params = [p for p in seed_model.parameters() if p.requires_grad]
    anchor_params = [p.detach().clone() for p in lbfgs_params]
    with torch.no_grad():
        best_lbfgs_loss_t, _ = loss_fn(_pages16_torch_to_512(_sheets288_torch_to_pages16(seed_model.forward_sheets_288())))
    best_lbfgs_loss = float(best_lbfgs_loss_t.item())
    best_lbfgs_state = {k: v.detach().clone() for k, v in seed_model.state_dict().items()}

    if cfg.lbfgs_max_iter > 0:
        n_chunks = 3 if cfg.lbfgs_max_iter >= 9 else 1
        chunk_iters = max(1, (cfg.lbfgs_max_iter + n_chunks - 1) // n_chunks)
        lbfgs = torch.optim.LBFGS(
            lbfgs_params,
            lr=0.5,
            max_iter=chunk_iters,
            history_size=12,
            tolerance_grad=1.0e-6,
            tolerance_change=1.0e-7,
            line_search_fn="strong_wolfe",
        )

        def _make_closure(opt_obj: torch.optim.Optimizer):
            def _closure() -> torch.Tensor:
                nonlocal lbfgs_evals
                lbfgs_evals += 1
                opt_obj.zero_grad(set_to_none=True)
                pg_c = _sheets288_torch_to_pages16(seed_model.forward_sheets_288())
                l_c, _ = loss_fn(_pages16_torch_to_512(pg_c))
                reg = sum(torch.mean((p - a) ** 2) for p, a in zip(lbfgs_params, anchor_params))
                l_tot = l_c + 1.0e-4 * reg
                l_tot.backward()
                torch.nn.utils.clip_grad_norm_(lbfgs_params, cfg.grad_clip_norm * 2.5)
                return l_tot

            return _closure

        sw_closure = _make_closure(lbfgs)
        use_damped_fallback = False
        for _ in range(n_chunks):
            try:
                lbfgs.step(sw_closure)
                all_finite = all(bool(torch.isfinite(p).all().item()) for p in lbfgs_params)
                if not all_finite:
                    raise RuntimeError("Non-finite parameter encountered during Strong-Wolfe line search")
                with torch.no_grad():
                    cur_l_t, _ = loss_fn(_pages16_torch_to_512(_sheets288_torch_to_pages16(seed_model.forward_sheets_288())))
                    cur_l = float(cur_l_t.item())
                if math.isfinite(cur_l) and cur_l <= best_lbfgs_loss:
                    best_lbfgs_loss = cur_l
                    best_lbfgs_state = {k: v.detach().clone() for k, v in seed_model.state_dict().items()}
                elif not math.isfinite(cur_l):
                    seed_model.load_state_dict(best_lbfgs_state)
                    use_damped_fallback = True
                    break
            except RuntimeError:
                seed_model.load_state_dict(best_lbfgs_state)
                use_damped_fallback = True
                break

        if use_damped_fallback:
            lbfgs_fb = torch.optim.LBFGS(
                lbfgs_params,
                lr=0.15,
                max_iter=chunk_iters,
                history_size=10,
                tolerance_grad=1.0e-6,
                tolerance_change=1.0e-7,
                line_search_fn=None,
            )
            fb_closure = _make_closure(lbfgs_fb)
            try:
                lbfgs_fb.step(fb_closure)
                if all(bool(torch.isfinite(p).all().item()) for p in lbfgs_params):
                    with torch.no_grad():
                        cur_l_t, _ = loss_fn(_pages16_torch_to_512(_sheets288_torch_to_pages16(seed_model.forward_sheets_288())))
                        cur_l = float(cur_l_t.item())
                    if math.isfinite(cur_l) and cur_l <= best_lbfgs_loss:
                        best_lbfgs_loss = cur_l
                        best_lbfgs_state = {k: v.detach().clone() for k, v in seed_model.state_dict().items()}
            except RuntimeError:
                pass
        seed_model.load_state_dict(best_lbfgs_state)

    with torch.no_grad():
        _, post_lbfgs_parts = loss_fn(_pages16_torch_to_512(_sheets288_torch_to_pages16(seed_model.forward_sheets_288())))
    shared_trace.append({"phase": "lbfgs_strong_wolfe", "lbfgs_evals": lbfgs_evals, **post_lbfgs_parts})
    _, post_lbfgs_cpp_diff = seed_model.eval_golden_cpp_sheets_and_verify_parity()
    shared_elapsed = time.perf_counter() - t_shared0
    shared_params_cpu = {n: p.detach().cpu().clone() for n, p in seed_model.named_parameters()}
    del opt_warm, anchor_params, best_lbfgs_state
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 3: Controlled single-variable branch split (`B_open` without BC vs `B_postbc` with 1:1 BC STE)
    # Reuses `seed_model` in-place so zero duplicate model buffers or S0 contour fits occur!
    def _run_stage3_branch(closed_loop_bc: bool) -> Dict[str, Any]:
        model = seed_model
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(shared_params_cpu[n].to(device=device))
        opt = torch.optim.Adam(model.parameters(), lr=cfg.tail_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.tail_refine_iters, eta_min=cfg.tail_lr * 0.1)

        t0 = time.perf_counter()
        branch_trace: List[Dict[str, Any]] = list(shared_trace)
        candidates: List[Dict[str, Any]] = []
        open_param_snapshots: List[Tuple[int, float, Dict[str, torch.Tensor]]] = []

        for step in range(1, cfg.tail_refine_iters + 1):
            opt.zero_grad(set_to_none=True)
            sheets_t = model.forward_sheets_288()
            pages_t = _sheets288_torch_to_pages16(sheets_t)
            eval_pages = bc_surrogate(pages_t) if closed_loop_bc else pages_t
            loss, parts = loss_fn(_pages16_torch_to_512(eval_pages))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            opt.step()
            sched.step()

            if step in cfg.candidate_checkpoints:
                if not closed_loop_bc:
                    with torch.no_grad():
                        pg_t = _sheets288_torch_to_pages16(model.forward_sheets_288())
                        open_l, _ = loss_fn(_pages16_torch_to_512(pg_t))
                    open_param_snapshots.append(
                        (step, float(open_l.item()), {n: p.detach().cpu().clone() for n, p in model.named_parameters()})
                    )
                else:
                    # Synthesize candidate sheets strictly via ZERO-PYTORCH C++20 `eval_macroblock_b_f32_grid`!
                    cpp_sheets, cpp_diff = model.eval_golden_cpp_sheets_and_verify_parity()
                    with torch.no_grad():
                        sh_t = [torch.tensor(s, dtype=torch.float32, device=device) for s in cpp_sheets]
                        pg_t = _sheets288_torch_to_pages16(sh_t)
                        open_l, _ = loss_fn(_pages16_torch_to_512(pg_t))
                        sur_l, _ = loss_fn(_pages16_torch_to_512(bc_surrogate(pg_t)))
                    candidates.append(
                        {
                            "tail_step": step,
                            "cpp_vs_torch_max_diff": cpp_diff,
                            "open_phys_loss": float(open_l.item()),
                            "surrogate_bc_loss": float(sur_l.item()),
                            "cpp_sheets_288": cpp_sheets,
                        }
                    )
            if step == 1 or step == cfg.tail_refine_iters:
                branch_trace.append({"phase": "tail_postbc" if closed_loop_bc else "tail_open", "step": step, **parts})

        del opt, sched
        if device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed_sec = shared_elapsed + (time.perf_counter() - t0)

        if not closed_loop_bc:
            best_idx = int(np.argmin([item[1] for item in open_param_snapshots]))
            win_step, _, win_snap = open_param_snapshots[best_idx]
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(win_snap[n].to(device=device))
            cpp_sheets, cpp_diff = model.eval_golden_cpp_sheets_and_verify_parity()
            with torch.no_grad():
                sh_t = [torch.tensor(s, dtype=torch.float32, device=device) for s in cpp_sheets]
                open_l, _ = loss_fn(_pages16_torch_to_512(_sheets288_torch_to_pages16(sh_t)))
            win_cand = {
                "tail_step": win_step,
                "cpp_vs_torch_max_diff": cpp_diff,
                "open_phys_loss": float(open_l.item()),
                "cpp_sheets_288": cpp_sheets,
            }
            bc_out = encode_macro288_sheets_through_sealed_bc(win_cand["cpp_sheets_288"], tag_prefix=f"{tag_prefix}_bopen")
            pre_512 = stitch_macro288_sheets_prebc_to_512(win_cand["cpp_sheets_288"])
            with torch.no_grad():
                real_postbc_loss, _ = loss_fn(torch.tensor(bc_out["reconstructed_512_f32"], dtype=torch.float32, device=device))
            return {
                "mode": "B_open",
                "elapsed_sec": round(elapsed_sec, 3),
                "selected_tail_step": win_cand["tail_step"],
                "cpp_vs_torch_max_diff": max(init_cpp_parity_diff, post_lbfgs_cpp_diff, win_cand["cpp_vs_torch_max_diff"]),
                "initial_loss": shared_trace[0]["total"],
                "post_lbfgs_loss": shared_trace[-1]["total"],
                "final_prebc_phys_loss": round(win_cand["open_phys_loss"], 5),
                "final_postbc_phys_loss": round(float(real_postbc_loss.item()), 5),
                "trace": branch_trace,
                "sheets_288_f32": win_cand["cpp_sheets_288"],
                "prebc_512_f32": pre_512,
                "prebc_maps": raw9_float_to_svbrdf_maps(pre_512),
                "postbc": bc_out,
            }

        # Evaluate all C++20-synthesized `B_postbc` candidates through REAL sealed WebGPU BC7/BC5 tail!
        batch_cases: List[Dict[str, Any]] = []
        for c_idx, cand in enumerate(candidates):
            for b_idx, sh in enumerate(cand["cpp_sheets_288"]):
                batch_cases.append({"name": f"{tag_prefix}_cand{c_idx}_b{b_idx}", "pages_f32": slice_macro288_to_quadrant_pages(sh)})
        rep_all = run_webgpu_bc_tail_batch(batch_cases, measure_timing=False)

        sur_losses: List[float] = []
        real_losses: List[float] = []
        best_cand_idx = 0
        best_real_loss = float("inf")
        best_cand_bc: Optional[Dict[str, Any]] = None

        for c_idx, cand in enumerate(candidates):
            items_4 = rep_all["items"][4 * c_idx : 4 * c_idx + 4]
            blks_4 = [it["blocks"] for it in items_4]
            cores_4 = [stitch_quadrant_pages_to_256(it["hw_decoded"]) for it in items_4]
            rec_512 = np.ascontiguousarray(
                np.concatenate([np.concatenate([cores_4[0], cores_4[1]], axis=1), np.concatenate([cores_4[2], cores_4[3]], axis=1)], axis=0),
                dtype=np.float32,
            )
            with torch.no_grad():
                r_loss_t, _ = loss_fn(torch.tensor(rec_512, dtype=torch.float32, device=device))
            r_loss = float(r_loss_t.item())
            sur_losses.append(cand["surrogate_bc_loss"])
            real_losses.append(r_loss)
            if r_loss < best_real_loss:
                best_real_loss = r_loss
                best_cand_idx = c_idx
                best_cand_bc = {
                    "adapter": rep_all["adapter"],
                    "tail_sha256": rep_all["tail_sha256"],
                    "max_hw_vs_sw_decode_diff": max(
                        float(np.max(np.abs(it["hw_decoded"] - decode_macro288_bc_pages_software(it["blocks"])))) for it in items_4
                    ),
                    "bc_blocks": blks_4,
                    "reconstructed_512_f32": rec_512,
                    "maps": raw9_float_to_svbrdf_maps(rec_512),
                }

        assert best_cand_bc is not None
        win_cand = candidates[best_cand_idx]
        pre_512 = stitch_macro288_sheets_prebc_to_512(win_cand["cpp_sheets_288"])
        return {
            "mode": "B_postbc",
            "elapsed_sec": round(elapsed_sec, 3),
            "selected_tail_step": win_cand["tail_step"],
            "cpp_vs_torch_max_diff": max(init_cpp_parity_diff, post_lbfgs_cpp_diff, *(c["cpp_vs_torch_max_diff"] for c in candidates)),
            "initial_loss": shared_trace[0]["total"],
            "post_lbfgs_loss": shared_trace[-1]["total"],
            "final_prebc_phys_loss": round(win_cand["open_phys_loss"], 5),
            "final_postbc_phys_loss": round(best_real_loss, 5),
            "surrogate_ranking": {
                "tail_steps": [c["tail_step"] for c in candidates],
                "surrogate_losses": [round(v, 5) for v in sur_losses],
                "real_bc_losses": [round(v, 5) for v in real_losses],
                "spearman_rho": round(_spearman_rank_corr(sur_losses, real_losses), 4),
                "mean_abs_gap": round(float(np.mean(np.abs(np.asarray(sur_losses) - np.asarray(real_losses)))), 6),
            },
            "trace": branch_trace,
            "sheets_288_f32": win_cand["cpp_sheets_288"],
            "prebc_512_f32": pre_512,
            "prebc_maps": raw9_float_to_svbrdf_maps(pre_512),
            "postbc": best_cand_bc,
        }

    is_pure_diel = seed_model.is_pure_dielectric
    shared_micro_info = {
        "enabled": cfg.enable_s3_shared_micro,
        "latent_i8_hex": seed_model.halo_s3.shared_micro_latent.tobytes().hex() if cfg.enable_s3_shared_micro else None,
        "channel_mask": seed_model.halo_s3.shared_micro_mask if cfg.enable_s3_shared_micro else None,
        "valid_trees": seed_model.halo_s3.shared_micro_tree_count if cfg.enable_s3_shared_micro else None,
    }
    b_open = _run_stage3_branch(closed_loop_bc=False)
    b_postbc = _run_stage3_branch(closed_loop_bc=True)
    del seed_model, loss_fn, bc_surrogate, shared_params_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "config": asdict(cfg),
        "device": str(device),
        "is_pure_dielectric": is_pure_diel,
        "quota_ledgers": quota_ledgers,
        "shared_micro": shared_micro_info,
        "B_open": b_open,
        "B_postbc": b_postbc,
    }


__all__ = [
    "DEFAULT_GATE2_FIT_CONFIG",
    "DifferentiableMicroPriorV2Sheet",
    "ExactSealedBc7Bc5Surrogate",
    "Gate2FitConfig",
    "Gate2Window512Model",
    "encode_macro288_sheets_through_sealed_bc",
    "extract_window512_macro288_sheets",
    "fit_macroblock_s0_stream",
    "fit_window512_gate2_group_b",
    "preprocess_svbrdf_raw9_u8",
    "raw9_float_to_svbrdf_maps",
    "stitch_macro288_sheets_prebc_to_512",
]
