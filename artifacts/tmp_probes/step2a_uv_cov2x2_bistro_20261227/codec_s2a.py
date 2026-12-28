"""Stage-2A (K2-S2A) Zero-Judge Mesh-Active UV & 2x2 Slope-Covariance Multimodal Codec (.oegbs2a).

Strictly source-only offline encoder and zero-source bounded 288x288 / Mip-chain decoder:
1. Mechanism 1 — Mesh-Active UV Occupancy Mask Purification (`M_uv`):
   - Conservative UV triangle + 1-px perimeter rasterization directly from legal glTF 2.0 / GEOM554 scene meshes
     (`KHR_texture_transform`, `texCoord`, `CLAMP` / `MIRROR` / `REPEAT`).
   - 6-px hardware filter moat `M_safe = Dilate_13x13(M_uv)` (exact 0 LSB modification inside `M_safe`,
     smooth low-pass conditioning in dead empty gutters `~M_safe`).
   - `M_uv`-restricted 1D directional gutter screening, `I_eroded = Erode_9x9(M_uv & I_stat)` stationary-interior
     exemplar purification, and force-enabled `1/16`-scale `M_uv`-zeroed local variance gain envelope `E_env`.
2. Mechanism 2 — 2x2 Sub-Texel Slope-Covariance Preserving Structured Normal Coding (`mode = 4`):
   - Faithful anisotropic 2x2 generalization of upstream `xirtus/Mapsynth` (`f214b8b`, `MPL-2.0`)
     `Scan::rugged` (`src/trace.rs:55-62`) and `trace_mips.wgsl` (`src/shaders/trace_mips.wgsl:7-24`).
   - 1/2-resolution closed-loop Catmull-Rom pre-corrected mean-slope normal grid + 3 quantized PSD Cholesky
     components `(L_00, L_10, L_11)` of local 8x8 sub-interpolant lost slope covariance `DeltaSigma`.
   - At `Mip 0`: variance-conserving PSD covariance bilinear interpolation + exact 2x2-zero-sum orthogonal
     Haar micro-facet carrier modulation inside bounded `288x288` (`0.0` Halo difference).
   - At `Mip >= 1`: exact `trace_mips.wgsl` Law-of-Total-Variance roughness folding
     `al = E[rough^4 + |s|^2 + tr(DeltaSigma)] - |E[s]|^2`, `rough_mip = clamp(al, 1e-4, 1.0)^(1/4)`.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import sys
import time
import zlib

import cv2
import numpy as np

PROBE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROBE_DIR.parents[2]
STEP1_PROBE_DIR = REPO_ROOT / "artifacts/tmp_probes/step1_purified_bistro_20261227"
for _p in (REPO_ROOT / "src", STEP1_PROBE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from oegproc.asset import CLAMP, MIRROR, REPEAT, Sampler, transform_uv  # noqa: E402
import codec_k2b3 as c3  # noqa: E402

MAGIC_BS2A = b"OEGBS2A1"
HEADER_BS2A = struct.Struct("<8sHHBBBBHIII")  # 30 B header + 4 B outer CRC32 = 34 B framing (same as .oegbs3)
MAX_BS2A_DIM = c3.MAX_BS3_DIM
MAX_BS2A_PIXELS = c3.MAX_BS3_PIXELS

ROLE_BC = c3.ROLE_BC
ROLE_NM = c3.ROLE_NM
ROLE_MR_GREY = c3.ROLE_MR_GREY
ROLE_MR_RGB = c3.ROLE_MR_RGB
ROLE_MR_ORM = c3.ROLE_MR_ORM

SEED_FIXED = c3.SEED_FIXED
MACRO_ORIGINS_512 = c3.MACRO_ORIGINS_512

# Upstream Mapsynth (f214b8b, MPL-2.0) trace_mips.wgsl:16 `max(1.0 - dot(n, n), 0.02)`
MAPSYNTH_NZ2_FLOOR = np.float32(0.02)
CHOLESKY_L_MAX = np.float32(1.25)

sha256_bytes = c3.sha256_bytes
sha256_file = c3.sha256_file
crc32_u32 = c3.crc32_u32
pack_bistro_slot_index = c3.pack_bistro_slot_index
unpack_bistro_slot_index = c3.unpack_bistro_slot_index
verify_and_stitch_4macro288 = c3.verify_and_stitch_4macro288


# ---------------------------------------------------------------------------
# 1. Conservative Mesh-Active UV Occupancy Mask Rasterizer (glTF & GEOM554)
# ---------------------------------------------------------------------------
UV_RASTERIZER_VERSION = 2


def _clip_poly_halfplane(
    poly: list[tuple[float, float]],
    axis: int,
    val: float,
    keep_ge: bool,
) -> list[tuple[float, float]]:
    """Exact Sutherland-Hodgman convex polygon clip against `p[axis] >= val` (or `<= val`)."""
    n = len(poly)
    if n == 0:
        return []
    out: list[tuple[float, float]] = []
    a = poly[-1]
    in_a = (a[axis] >= val) if keep_ge else (a[axis] <= val)
    for b in poly:
        in_b = (b[axis] >= val) if keep_ge else (b[axis] <= val)
        if in_a != in_b:
            denom = b[axis] - a[axis]
            t = min(max((val - a[axis]) / denom, 0.0), 1.0) if abs(denom) > 1e-12 else 0.0
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        if in_b:
            out.append(b)
        a, in_a = b, in_b
    return out


def _clip_poly_unit_square(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    p = _clip_poly_halfplane(poly, 0, 0.0, True)
    p = _clip_poly_halfplane(p, 0, 1.0, False)
    p = _clip_poly_halfplane(p, 1, 0.0, True)
    return _clip_poly_halfplane(p, 1, 1.0, False)


def _rasterize_uv_triangles_conservative(
    mask_u8: np.ndarray,
    uv_coords: np.ndarray,
    triangles: np.ndarray,
    wrap_s: int,
    wrap_t: int,
) -> bool:
    """Conservatively rasterize UV triangles (interior + 1-px perimeter) into `mask_u8`.
    Uses exact Sutherland-Hodgman `[0, 1]^2` polygon clipping + exact `CLAMP` border projection
    so triangles crossing wrap/clamp seams never suffer pre-clipping edge-slope distortion.
    Returns True early if a large tiling triangle covers >= 4x4 wrap periods (full 100% occupancy).
    """
    if len(triangles) == 0:
        return False
    if not np.all(np.isfinite(uv_coords)):
        raise ValueError("Non-finite UV coordinates in mesh primitive")
    H, W = mask_u8.shape
    scale_xy = np.array([float(W), float(H)], dtype=np.float32)

    t_uv = uv_coords[triangles].astype(np.float32, copy=False)  # (T, 3, 2)
    t_min = np.floor(t_uv.min(axis=1)).astype(np.int32)
    t_max = np.floor(t_uv.max(axis=1)).astype(np.int32)
    eff_span_x = np.zeros(len(triangles), dtype=np.int32) if wrap_s == CLAMP else (t_max[:, 0] - t_min[:, 0])
    eff_span_y = np.zeros(len(triangles), dtype=np.int32) if wrap_t == CLAMP else (t_max[:, 1] - t_min[:, 1])
    if np.any((eff_span_x >= 4) & (eff_span_y >= 4)):
        mask_u8[:] = 1
        return True

    def _draw_unit_batch(uv_3x2: np.ndarray) -> None:
        pts = np.rint(uv_3x2 * scale_xy - np.float32(0.5)).astype(np.int32)
        pts[..., 0] = np.clip(pts[..., 0], 0, W - 1)
        pts[..., 1] = np.clip(pts[..., 1], 0, H - 1)
        for p3 in pts:
            cv2.fillConvexPoly(mask_u8, p3, 1)
        cv2.polylines(mask_u8, [p.reshape(3, 1, 2) for p in pts], isClosed=True, color=1, thickness=1)

    in_s = (
        ((t_uv[..., 0].min(axis=1) >= 0.0) & (t_uv[..., 0].max(axis=1) <= 1.0))
        if wrap_s == CLAMP
        else (t_min[:, 0] == t_max[:, 0])
    )
    in_t = (
        ((t_uv[..., 1].min(axis=1) >= 0.0) & (t_uv[..., 1].max(axis=1) <= 1.0))
        if wrap_t == CLAMP
        else (t_min[:, 1] == t_max[:, 1])
    )
    same = in_s & in_t
    if np.any(same):
        tm = t_min[same].copy()
        if wrap_s == CLAMP:
            tm[:, 0] = 0
        if wrap_t == CLAMP:
            tm[:, 1] = 0
        sh = t_uv[same] - tm[:, None, :]
        if wrap_s == MIRROR:
            odd_x = (tm[:, 0] & 1) == 1
            sh[odd_x, :, 0] = np.float32(1.0) - sh[odd_x, :, 0]
        if wrap_t == MIRROR:
            odd_y = (tm[:, 1] & 1) == 1
            sh[odd_y, :, 1] = np.float32(1.0) - sh[odd_y, :, 1]
        _draw_unit_batch(sh)

    cross_indices = np.flatnonzero(~same)
    poly_lines: list[np.ndarray] = []
    for ti in cross_indices:
        x0, x1 = (0, 0) if wrap_s == CLAMP else (int(t_min[ti, 0]), int(t_max[ti, 0]))
        y0, y1 = (0, 0) if wrap_t == CLAMP else (int(t_min[ti, 1]), int(t_max[ti, 1]))
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 36:
            mask_u8[:] = 1
            return True
        base_tri = t_uv[ti]
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                sh1 = base_tri.copy()
                if wrap_s != CLAMP:
                    sh1[:, 0] -= np.float32(tx)
                    if wrap_s == MIRROR and (tx & 1):
                        sh1[:, 0] = np.float32(1.0) - sh1[:, 0]
                if wrap_t != CLAMP:
                    sh1[:, 1] -= np.float32(ty)
                    if wrap_t == MIRROR and (ty & 1):
                        sh1[:, 1] = np.float32(1.0) - sh1[:, 1]

                poly0 = [(float(sh1[0, 0]), float(sh1[0, 1])), (float(sh1[1, 0]), float(sh1[1, 1])), (float(sh1[2, 0]), float(sh1[2, 1]))]
                c_in = _clip_poly_unit_square(poly0)
                if len(c_in) >= 2:
                    pts_c = np.rint(np.asarray(c_in, dtype=np.float32) * scale_xy - np.float32(0.5)).astype(np.int32)
                    pts_c[:, 0] = np.clip(pts_c[:, 0], 0, W - 1)
                    pts_c[:, 1] = np.clip(pts_c[:, 1], 0, H - 1)
                    if len(pts_c) >= 3:
                        cv2.fillConvexPoly(mask_u8, pts_c, 1)
                    poly_lines.append(pts_c.reshape(-1, 1, 2))

                if wrap_s == CLAMP:
                    for bnd_val, keep_ge, col_x in ((0.0, False, 0), (1.0, True, W - 1)):
                        if (any(p[0] > 1.0 for p in poly0) if keep_ge else any(p[0] < 0.0 for p in poly0)):
                            ps = _clip_poly_halfplane(poly0, 0, bnd_val, keep_ge)
                            if wrap_t != CLAMP:
                                ps = _clip_poly_halfplane(_clip_poly_halfplane(ps, 1, 0.0, True), 1, 1.0, False)
                            if ps:
                                vs = [min(max(p[1], 0.0), 1.0) for p in ps]
                                y_lo = max(0, min(H - 1, int(round(min(vs) * float(H) - 0.5))))
                                y_hi = max(0, min(H - 1, int(round(max(vs) * float(H) - 0.5))))
                                mask_u8[y_lo : y_hi + 1, col_x] = 1

                if wrap_t == CLAMP:
                    for bnd_val, keep_ge, row_y in ((0.0, False, 0), (1.0, True, H - 1)):
                        if (any(p[1] > 1.0 for p in poly0) if keep_ge else any(p[1] < 0.0 for p in poly0)):
                            pt = _clip_poly_halfplane(poly0, 1, bnd_val, keep_ge)
                            if wrap_s != CLAMP:
                                pt = _clip_poly_halfplane(_clip_poly_halfplane(pt, 0, 0.0, True), 0, 1.0, False)
                            if pt:
                                us = [min(max(p[0], 0.0), 1.0) for p in pt]
                                x_lo = max(0, min(W - 1, int(round(min(us) * float(W) - 0.5))))
                                x_hi = max(0, min(W - 1, int(round(max(us) * float(W) - 0.5))))
                                mask_u8[row_y, x_lo : x_hi + 1] = 1

    if poly_lines:
        cv2.polylines(mask_u8, poly_lines, isClosed=True, color=1, thickness=1)
    return False


def build_gltf_uv_raster_index(scene) -> tuple[dict[int, list], dict[int, list]]:
    """Pre-index `(mat_id -> primitives)` and `(image_id -> bindings)` for fast multi-slot UV rasterization."""
    mat_meshes: dict[int, list] = {}
    for m_idx in range(len(scene.gltf["meshes"])):
        pr = scene.read_primitive(m_idx, tangents=False)
        if pr.material >= 0:
            mat_meshes.setdefault(pr.material, []).append(pr)

    im_bindings: dict[int, list] = {}
    for mi in range(len(scene.gltf["materials"])):
        mat = scene.material(mi)
        for role, b in mat.bindings.items():
            if role in ("bc", "nm", "mr", "oc"):
                im_bindings.setdefault(b.image, []).append((mi, role, b))
    return mat_meshes, im_bindings


def rasterize_slot_uv_mask_from_gltf(
    im_i: int,
    H: int,
    W: int,
    mat_meshes: dict[int, list],
    im_bindings: dict[int, list],
) -> np.ndarray:
    """Conservatively rasterize active mesh UV mask `M_uv` (`bool`, `(H, W)`) for image `im_i` from glTF."""
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid UV mask dimensions {W}x{H}")
    bindings = im_bindings.get(im_i, [])
    if not bindings:
        return np.ones((H, W), dtype=bool)
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    has_any_tri = False
    for mi, _role, b in bindings:
        ws, wt = b.sampler.wrap_s, b.sampler.wrap_t
        for pr in mat_meshes.get(mi, []):
            if len(pr.triangles) == 0:
                continue
            has_any_tri = True
            uv = b.sampled_uv(pr.uv_sets)
            if _rasterize_uv_triangles_conservative(mask_u8, uv, pr.triangles, ws, wt):
                return np.ones((H, W), dtype=bool)
    if not has_any_tri or not np.any(mask_u8):
        return np.ones((H, W), dtype=bool)
    return mask_u8 > 0


def rasterize_material_uv_mask_from_gltf(
    mat_idx: int,
    H: int,
    W: int,
    mat_meshes: dict[int, list],
    scene,
) -> np.ndarray:
    """Conservatively rasterize active mesh UV mask `M_uv` (`bool`, `(H, W)`) strictly for material `mat_idx`'s own primitives."""
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid UV mask dimensions {W}x{H}")
    prims = mat_meshes.get(int(mat_idx), [])
    if not prims:
        return np.ones((H, W), dtype=bool)
    mat_obj = scene.material(int(mat_idx))
    bindings = [b for role, b in mat_obj.bindings.items() if role in ("bc", "nm", "mr", "oc")]
    if not bindings:
        return np.ones((H, W), dtype=bool)
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    has_any_tri = False
    for b in bindings:
        ws, wt = b.sampler.wrap_s, b.sampler.wrap_t
        for pr in prims:
            if len(pr.triangles) == 0:
                continue
            has_any_tri = True
            uv = b.sampled_uv(pr.uv_sets)
            if _rasterize_uv_triangles_conservative(mask_u8, uv, pr.triangles, ws, wt):
                return np.ones((H, W), dtype=bool)
    if not has_any_tri or not np.any(mask_u8):
        return np.ones((H, W), dtype=bool)
    return mask_u8 > 0


def rasterize_slot_uv_mask_from_geom554(
    decoded_geom_scene: dict,
    mat_indices: list[int],
    H: int,
    W: int,
    slot: str = "bc",
) -> np.ndarray:
    """Conservatively rasterize active mesh UV mask `M_uv` directly from a decoded `GEOM554` scene dict."""
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid UV mask dimensions {W}x{H}")
    mat_set = {int(m) for m in mat_indices}
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    has_any = False
    for mesh in decoded_geom_scene.get("meshes", []):
        mat_id = int(mesh.get("mat_id", -1))
        if mat_id not in mat_set:
            continue
        tris = np.asarray(mesh["tris"], dtype=np.int32)
        if len(tris) == 0:
            continue
        has_any = True
        md = decoded_geom_scene["materials"][mat_id] if 0 <= mat_id < len(decoded_geom_scene.get("materials", [])) else {}
        uv_sets = mesh.get("uv_sets", {0: mesh["uv"]})
        tf = md.get("tex_transforms", {}).get(slot, {})
        settings = md.get("bindings", {}).get(slot, {})
        uv_set = tf.get("texCoord", settings.get("texCoord", 0))
        uv = transform_uv(uv_sets[uv_set], tf)
        sampler = Sampler.parse(settings.get("sampler", {}))
        if _rasterize_uv_triangles_conservative(mask_u8, uv, tris, sampler.wrap_s, sampler.wrap_t):
            return np.ones((H, W), dtype=bool)
    if not has_any or not np.any(mask_u8):
        return np.ones((H, W), dtype=bool)
    return mask_u8 > 0


def condition_dead_uv_gutters(arr_u8: np.ndarray, m_uv: np.ndarray, safe_radius_px: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Smooth high-frequency Voronoi cliffs/noise strictly outside `M_safe = Dilate(M_uv, r=6 px)`.
    Guarantees 0 LSB modification everywhere inside `M_safe`.
    """
    H, W = arr_u8.shape[:2]
    assert m_uv.shape == (H, W)
    d_sz = 2 * int(safe_radius_px) + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_sz, d_sz))
    m_safe = cv2.dilate(m_uv.astype(np.uint8), ker, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if bool(np.all(m_safe)):
        return arr_u8.copy(), m_safe

    dist_out = cv2.distanceTransform((~m_safe).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    w_keep = np.clip(1.0 - dist_out / np.float32(3.0), 0.0, 1.0).astype(np.float32)
    w_keep[m_safe] = np.float32(1.0)

    f_src = arr_u8.astype(np.float32)
    f_smooth = c3._blur_keep_ch(f_src, 5.0)
    if arr_u8.ndim == 3:
        blended = f_smooth + w_keep[..., None] * (f_src - f_smooth)
    else:
        blended = f_smooth + w_keep * (f_src - f_smooth)
    out = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    out[m_safe] = arr_u8[m_safe]
    return out, m_safe


# ---------------------------------------------------------------------------
# 2. Upstream Mapsynth (f214b8b, MPL-2.0) Slope & 2x2 Covariance Operators
# ---------------------------------------------------------------------------
def normal_u8_to_slope_f32(nxy_u8: np.ndarray) -> np.ndarray:
    """Convert U8 tangent normal XY `[..., 2]` to exact Mapsynth `trace_mips.wgsl:16` slopes `(-nx/nz, -ny/nz)`."""
    nxy = (nxy_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.float32(2.0) - np.float32(1.0)
    nz = np.sqrt(np.maximum(np.float32(1.0) - nxy[..., 0] ** 2 - nxy[..., 1] ** 2, MAPSYNTH_NZ2_FLOOR))
    return (-nxy / nz[..., None]).astype(np.float32)


def normal_f32_u8_to_slope_f32(nxy_f32_u8: np.ndarray) -> np.ndarray:
    """Convert continuous `[0, 255]` float32 tangent normal XY `[..., 2]` to Mapsynth slopes."""
    nxy = (np.clip(nxy_f32_u8, 0.0, 255.0) * np.float32(1.0 / 255.0)) * np.float32(2.0) - np.float32(1.0)
    nz = np.sqrt(np.maximum(np.float32(1.0) - nxy[..., 0] ** 2 - nxy[..., 1] ** 2, MAPSYNTH_NZ2_FLOOR))
    return (-nxy / nz[..., None]).astype(np.float32)


def slope_f32_to_normal_u8_float(slope_xy: np.ndarray) -> np.ndarray:
    """Inverse of `normal_f32_u8_to_slope_f32` matching `trace_mips.wgsl:22-23`: `normalize((-s, 1)).xy * 0.5 + 0.5`."""
    sx = slope_xy[..., 0]
    sy = slope_xy[..., 1]
    inv_len = np.float32(1.0) / np.sqrt(np.float32(1.0) + sx * sx + sy * sy)
    nx_01 = np.float32(0.5) * (-sx * inv_len) + np.float32(0.5)
    ny_01 = np.float32(0.5) * (-sy * inv_len) + np.float32(0.5)
    return (np.stack([nx_01, ny_01], axis=-1) * np.float32(255.0)).astype(np.float32)


def slope_f32_to_normal_u8(slope_xy: np.ndarray) -> np.ndarray:
    q = np.clip(np.rint(slope_f32_to_normal_u8_float(slope_xy)), 0, 255).astype(np.uint8)
    qx, qy, _ = c3.clamp_unit_disk_xy_u8(q[..., 0], q[..., 1])
    return np.stack([qx, qy], axis=-1)


def project_psd_2x2_array(
    s_xx: np.ndarray,
    s_xy: np.ndarray,
    s_yy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized eigenvalue projection onto the 2x2 PSD cone (1:1 with `csrc/material_halo_s3.cpp:150`)."""
    tr = np.float32(0.5) * (s_xx + s_yy)
    diff = np.float32(0.5) * (s_xx - s_yy)
    rad = np.sqrt(np.maximum(diff * diff + s_xy * s_xy, np.float32(0.0)))
    l_max = np.maximum(tr + rad, np.float32(0.0))
    l_min = np.maximum(tr - rad, np.float32(0.0))
    avg_new = np.float32(0.5) * (l_max + l_min)
    half_span = np.float32(0.5) * (l_max - l_min)
    safe_rad = np.where(rad > np.float32(1e-12), rad, np.float32(1.0))
    scale = np.where(rad > np.float32(1e-12), half_span / safe_rad, np.float32(0.0))
    out_xx = np.where(rad > np.float32(1e-12), avg_new + scale * diff, np.maximum(tr, np.float32(0.0)))
    out_yy = np.where(rad > np.float32(1e-12), avg_new - scale * diff, np.maximum(tr, np.float32(0.0)))
    out_xy = np.where(rad > np.float32(1e-12), scale * s_xy, np.float32(0.0))
    return out_xx.astype(np.float32), out_xy.astype(np.float32), out_yy.astype(np.float32)


def cov2x2_to_cholesky(
    s_xx: np.ndarray,
    s_xy: np.ndarray,
    s_yy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form lower-triangular 2x2 Cholesky `L = [[L_00, 0], [L_10, L_11]]` with `L L^T = Sigma`."""
    pxx, pxy, pyy = project_psd_2x2_array(s_xx, s_xy, s_yy)
    l00 = np.sqrt(np.maximum(pxx, np.float32(0.0)))
    l10 = np.where(l00 > np.float32(1e-5), pxy / np.maximum(l00, np.float32(1e-5)), np.float32(0.0))
    l11 = np.sqrt(np.maximum(pyy - l10 * l10, np.float32(0.0)))
    return l00.astype(np.float32), l10.astype(np.float32), l11.astype(np.float32)


def quantize_cholesky_u8(
    l00: np.ndarray,
    l10: np.ndarray,
    l11: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square-root companded U8 quantization of `(L_00 >= 0, L_10 signed, L_11 >= 0)` (`q=(0,128,0)` -> exact 0)."""
    inv_m = np.float32(1.0) / CHOLESKY_L_MAX
    q00 = np.clip(np.rint(np.float32(255.0) * np.sqrt(np.clip(l00 * inv_m, 0.0, 1.0))), 0, 255).astype(np.uint8)
    q11 = np.clip(np.rint(np.float32(255.0) * np.sqrt(np.clip(l11 * inv_m, 0.0, 1.0))), 0, 255).astype(np.uint8)
    s_l10 = np.sign(l10) * np.sqrt(np.clip(np.abs(l10) * inv_m, 0.0, 1.0))
    q10 = np.clip(np.rint(np.float32(128.0) + np.float32(127.0) * s_l10), 1, 255).astype(np.uint8)
    return q00, q10, q11


def dequantize_cholesky_to_cov2x2(
    q00: np.ndarray,
    q10: np.ndarray,
    q11: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover guaranteed-PSD `(Sigma_xx, Sigma_xy, Sigma_yy) = L L^T` at coarse cells prior to bilinear interpolation."""
    u00 = q00.astype(np.float32) * np.float32(1.0 / 255.0)
    u11 = q11.astype(np.float32) * np.float32(1.0 / 255.0)
    u10 = (np.maximum(q10.astype(np.float32), np.float32(1.0)) - np.float32(128.0)) * np.float32(1.0 / 127.0)
    l00 = CHOLESKY_L_MAX * (u00 * u00)
    l11 = CHOLESKY_L_MAX * (u11 * u11)
    l10 = CHOLESKY_L_MAX * np.sign(u10) * (u10 * u10)
    s_xx = l00 * l00
    s_xy = l00 * l10
    s_yy = l10 * l10 + l11 * l11
    return s_xx.astype(np.float32), s_xy.astype(np.float32), s_yy.astype(np.float32)


def eval_orthogonal_2x2_microfacet_carrier(seed: int, gx_1d: np.ndarray, gy_1d: np.ndarray) -> np.ndarray:
    """Stateless global-coordinate 2x2-zero-sum orthogonal Haar detail micro-facet carrier `xi` `(H_win, W_win, 2)`.

    Properties on every aligned 2x2 cell `(2*bx + dx, 2*by + dy)`:
      1. `sum_{dx,dy in {0,1}} xi(2*bx+dx, 2*by+dy) == (0, 0)` identically (0.0 low-band leakage into 1/2 base).
      2. `E[xi xi^T] = I_2` with directional weights `(0.42, 0.42, 0.16)` avoiding `(pi, pi)` checkerboard spikes.
      3. Pure function of global `(gx, gy)` -> exact `0.0` Halo across all `288x288` macroblock overlaps.
    """
    height = len(gy_1d)
    width = len(gx_1d)
    gx_hw = np.broadcast_to(gx_1d[None, :], (height, width))
    gy_hw = np.broadcast_to(gy_1d[:, None], (height, width))

    bx = np.floor_divide(gx_hw, 2)
    by = np.floor_divide(gy_hw, 2)
    dx = np.bitwise_and(gx_hw, 1)
    dy = np.bitwise_and(gy_hw, 1)

    hx = np.where(dx == 0, np.float32(1.0), np.float32(-1.0))
    hy = np.where(dy == 0, np.float32(1.0), np.float32(-1.0))
    hd = hx * hy

    w1 = np.float32(math.sqrt(0.42))
    w2 = np.float32(math.sqrt(0.42))
    w3 = np.float32(math.sqrt(0.16))
    # Uniform[-sqrt(3), +sqrt(3)] has exact mean 0 and variance 1!
    scale_u = np.float32(2.0 * math.sqrt(3.0) / 16777216.0)
    bias_u = np.float32(math.sqrt(3.0))

    def _u_unit_var(h_u32: np.ndarray) -> np.ndarray:
        return ((h_u32 >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * scale_u - bias_u

    h_a1, h_a2 = c3.splitmix32_pair((seed ^ 0x13579BDF) & 0xFFFFFFFF, bx, by)
    h_b1, h_b2 = c3.splitmix32_pair((seed ^ 0x2468ACE1) & 0xFFFFFFFF, bx, by)
    h_c1, h_c2 = c3.splitmix32_pair((seed ^ 0x5A3C96E7) & 0xFFFFFFFF, bx, by)

    xi_x = w1 * _u_unit_var(h_a1) * hx + w2 * _u_unit_var(h_b1) * hy + w3 * _u_unit_var(h_c1) * hd
    xi_y = w1 * _u_unit_var(h_a2) * hx + w2 * _u_unit_var(h_b2) * hy + w3 * _u_unit_var(h_c2) * hd
    return np.stack([xi_x, xi_y], axis=-1).astype(np.float32)


def halve_maps_trace_mips_wgsl(
    normal_01: np.ndarray,
    rough_01: np.ndarray,
    extra_subtexel_var_trace: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1:1 port of `open_source_refs/Mapsynth/src/shaders/trace_mips.wgsl:7-24` (`MPL-2.0`).

    Inputs:
      - `normal_01`: `(2*Hm, 2*Wm, 2)` float32 in `[0, 1]` (`n.xy * 0.5 + 0.5`)
      - `rough_01`:  `(2*Hm, 2*Wm)` float32 in `[0, 1]`
      - `extra_subtexel_var_trace`: optional `(2*Hm, 2*Wm)` or `(Hm, Wm)` unresolved `tr(DeltaSigma)` to fold in.
    Returns `(normal_01_half [Hm, Wm, 2], rough_01_half [Hm, Wm])`.
    """
    H, W = rough_01.shape
    assert H >= 2 and W >= 2 and (H % 2 == 0) and (W % 2 == 0)
    Hm, Wm = H // 2, W // 2

    n = normal_01.astype(np.float32) * np.float32(2.0) - np.float32(1.0)
    dot_nn = n[..., 0] * n[..., 0] + n[..., 1] * n[..., 1]
    s = -n / np.sqrt(np.maximum(np.float32(1.0) - dot_nn, MAPSYNTH_NZ2_FLOOR))[..., None]

    a = rough_01.astype(np.float32) ** 2
    s_dot = s[..., 0] * s[..., 0] + s[..., 1] * s[..., 1]
    raw_second = a * a + s_dot
    if extra_subtexel_var_trace is not None:
        if extra_subtexel_var_trace.shape == (H, W):
            raw_second = raw_second + np.maximum(extra_subtexel_var_trace.astype(np.float32), np.float32(0.0))

    slope_half = s.reshape(Hm, 2, Wm, 2, 2).mean(axis=(1, 3))
    al = raw_second.reshape(Hm, 2, Wm, 2).mean(axis=(1, 3)) - (
        slope_half[..., 0] * slope_half[..., 0] + slope_half[..., 1] * slope_half[..., 1]
    )
    if extra_subtexel_var_trace is not None and extra_subtexel_var_trace.shape == (Hm, Wm):
        al = al + np.maximum(extra_subtexel_var_trace.astype(np.float32), np.float32(0.0))

    inv_len = np.float32(1.0) / np.sqrt(
        np.float32(1.0) + slope_half[..., 0] * slope_half[..., 0] + slope_half[..., 1] * slope_half[..., 1]
    )
    n_half_01 = np.stack(
        [
            np.float32(0.5) * (-slope_half[..., 0] * inv_len) + np.float32(0.5),
            np.float32(0.5) * (-slope_half[..., 1] * inv_len) + np.float32(0.5),
        ],
        axis=-1,
    ).astype(np.float32)
    rough_half = np.power(np.clip(al, np.float32(0.0001), np.float32(1.0)), np.float32(0.25)).astype(np.float32)
    return n_half_01, rough_half


# ---------------------------------------------------------------------------
# 3. Mesh-Active UV-Aware Screening, Exemplar Purification & Gain Envelope
# ---------------------------------------------------------------------------
def compute_uv_gutter_and_macro_stationarity_s2a(
    arr_u8: np.ndarray,
    m_uv: np.ndarray | None = None,
    max_dim: int = 512,
) -> dict:
    """32x32-tile directional streak & macro stationarity screen evaluated strictly inside active `M_uv` islands."""
    if m_uv is None or bool(np.all(m_uv)):
        return c3.compute_uv_gutter_and_macro_stationarity(arr_u8, max_dim=max_dim)

    H, W = arr_u8.shape[:2]
    if min(H, W) < 64:
        return {"gutter_1d_frac": 0.0, "rms_p90_p10": 1.0, "dc_block_std": 0.0}
    scale = min(1.0, float(max_dim) / float(max(H, W)))
    if scale < 1.0:
        sh = max(64, int(round(H * scale)))
        sw = max(64, int(round(W * scale)))
        sub = c3._resize_keep_ch(arr_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        sub_m = cv2.resize(m_uv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sh, sw = H, W
        sub = arr_u8.astype(np.float32)
        sub_m = m_uv.astype(np.float32)
    if sub.ndim == 2:
        sub = sub[..., None]

    dx = np.zeros_like(sub)
    dy = np.zeros_like(sub)
    dx[:, 1:] = np.abs(sub[:, 1:] - sub[:, :-1])
    dy[1:, :] = np.abs(sub[1:, :] - sub[:-1, :])
    ax = np.mean(dx, axis=-1)
    ay = np.mean(dy, axis=-1)

    bh_n, bw_n = max(1, sh // 32), max(1, sw // 32)
    ch_h, ch_w = bh_n * 32, bw_n * 32
    blk_occ = sub_m[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32).mean(axis=(1, 3))
    act_blk = blk_occ >= np.float32(0.85)
    if int(np.count_nonzero(act_blk)) < 4:
        act_blk = blk_occ >= np.float32(0.50)
    if not np.any(act_blk):
        return {"gutter_1d_frac": 0.0, "rms_p90_p10": 1.0, "dc_block_std": 0.0}

    med_x = np.median(ax[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32), axis=(1, 3))[act_blk]
    med_y = np.median(ay[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32), axis=(1, 3))[act_blk]
    med_hi = np.maximum(med_x, med_y)
    med_lo = np.minimum(med_x, med_y)
    aniso_med = med_hi / (med_lo + np.float32(0.15))
    gutter_1d_frac = float(np.mean((med_hi > np.float32(1.2)) & (aniso_med > np.float32(5.5))))

    hp = sub - c3._blur_keep_ch(sub, 4.0)
    b_rms_all = np.sqrt(np.mean(hp * hp, axis=-1)[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32).mean(axis=(1, 3)))[act_blk]
    act_b = b_rms_all[b_rms_all > np.float32(0.5)]
    rms_ratio = (
        float(np.percentile(act_b, 90.0) / max(float(np.percentile(act_b, 10.0)), 0.35))
        if len(act_b) >= 6
        else 1.0
    )

    dc_ch = min(3, sub.shape[2])
    b_dc = sub[:ch_h, :ch_w, :dc_ch].reshape(bh_n, 32, bw_n, 32, dc_ch).mean(axis=(1, 3))[act_blk]
    dc_std = float(np.max(np.std(b_dc, axis=0))) if len(b_dc) >= 4 else 0.0
    return {
        "gutter_1d_frac": round(gutter_1d_frac, 4),
        "rms_p90_p10": round(rms_ratio, 4),
        "dc_block_std": round(dc_std, 4),
    }


def screen_stationary_exemplar_and_route_s2a(
    dom_u8: np.ndarray,
    dom_alpha: np.ndarray | None,
    m_uv: np.ndarray | None,
    role: str,
    target_ac_peak: float,
    *,
    micro_channels: int,
    target_u8_for_macro_screen: np.ndarray,
    w_dom_precomputed: np.ndarray | None = None,
) -> dict:
    """Purify 64x64 exemplar strictly inside `Erode_9x9(M_uv & I_stat)` and route deterministically."""
    H, W = dom_u8.shape[:2]
    if min(H, W) < 512:
        return {"route_mode": 3, "reason": "small_dimension_lt_512", "clean_candidates": 0}

    if dom_alpha is not None:
        if m_uv is not None and np.any(m_uv):
            cutout_frac = float(np.mean(dom_alpha[m_uv] <= 240))
        else:
            cutout_frac = float(np.mean(dom_alpha <= 240))
        if cutout_frac > 0.02:
            return {
                "route_mode": 3,
                "reason": "alpha_cutout_or_translucent",
                "cutout_frac": round(cutout_frac, 5),
                "clean_candidates": 0,
            }

    occ_uv = float(np.mean(m_uv)) if m_uv is not None else 1.0
    is_partial_uv = (m_uv is not None) and (occ_uv < 0.98) and (int(np.count_nonzero(m_uv)) >= 64)

    if not is_partial_uv and target_ac_peak >= 0.72:
        return {
            "route_mode": 3,
            "reason": "macro_periodic_lattice_autocorr",
            "ac_peak": round(target_ac_peak, 4),
            "clean_candidates": 0,
        }

    macro_st = compute_uv_gutter_and_macro_stationarity_s2a(
        target_u8_for_macro_screen[..., :micro_channels], m_uv=m_uv if is_partial_uv else None
    )
    if macro_st["gutter_1d_frac"] > 0.020:
        return {
            "route_mode": 3,
            "reason": "active_uv_1d_streaks" if is_partial_uv else "uv_gutter_or_1d_extruded_streaks",
            **macro_st,
            "clean_candidates": 0,
        }

    is_multi_island_uv_atlas = False
    if macro_st["rms_p90_p10"] > 2.60 or macro_st["dc_block_std"] > 11.5:
        if is_partial_uv and min(H, W) >= 2048:
            # 2K/4K partial-UV 3D prop/building atlas: allow 1/2 Meso-Base + sub-grid micro + 1/16 M_uv envelope!
            is_multi_island_uv_atlas = True
        else:
            return {
                "route_mode": 3,
                "reason": "multi_region_nonstationary_atlas",
                **macro_st,
                "clean_candidates": 0,
            }

    if w_dom_precomputed is not None:
        w_dom = w_dom_precomputed
    else:
        _, w_dom, _, _ = c3.extract_meso_structure_gate(dom_u8, role=role, per_channel_norm=False)

    alpha_ok = (dom_alpha > 240) if dom_alpha is not None else np.ones((H, W), dtype=bool)
    uv_ok = m_uv if is_partial_uv else np.ones((H, W), dtype=bool)
    i_stat = (w_dom == 0.0) & alpha_ok & uv_ok

    active_dom_px = int(np.count_nonzero(uv_ok))
    total_stat_px = int(np.count_nonzero(i_stat))
    stat_frac = float(total_stat_px) / float(max(active_dom_px, 1))

    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    i_eroded = cv2.erode(i_stat.astype(np.uint8), k9, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    integ = cv2.integral(i_eroded)
    win_sum = integ[64:, 64:] - integ[:-64, 64:] - integ[64:, :-64] + integ[:-64, :-64]
    clean_frac = win_sum / float(64 * 64)

    sigma_hp = 1.2 if is_multi_island_uv_atlas else 4.0
    dom_f = dom_u8[..., :micro_channels].astype(np.float32)
    dom_blur = c3._blur_keep_ch(dom_f, sigma_hp)
    dom_hp = dom_f - dom_blur

    stride = max(8, min(H, W) // 64)
    ys, xs = np.nonzero(clean_frac[::stride, ::stride] >= 0.98)
    candidates = []
    for yi, xi in zip(ys * stride, xs * stride):
        y0, x0 = int(yi), int(xi)
        hp_p = dom_hp[y0 : y0 + 64, x0 : x0 + 64]
        px_gx = hp_p[:, 1:] - hp_p[:, :-1]
        px_gy = hp_p[1:, :] - hp_p[:-1, :]
        p_ex = float(np.mean(px_gx * px_gx))
        p_ey = float(np.mean(px_gy * px_gy))
        if (p_ex + p_ey) > 1.0 and (max(p_ex, p_ey) / max(min(p_ex, p_ey), 1e-4)) > 6.0:
            continue
        # On partial-UV atlases, also check periodic autocorrelation locally on the 64x64 candidate patch!
        rms = float(np.sqrt(np.mean(hp_p * hp_p)))
        candidates.append((y0, x0, dom_u8[y0 : y0 + 64, x0 : x0 + 64].copy(), hp_p.copy(), rms))

    min_stat_req = 0.12 if is_partial_uv else 0.25
    if stat_frac < min_stat_req or len(candidates) == 0:
        return {
            "route_mode": 3,
            "reason": "no_clean_64x64_active_uv_interior" if is_partial_uv else "no_clean_64x64_stationary_interior",
            "stationary_frac": round(stat_frac, 4),
            "uv_occupancy": round(occ_uv, 4),
            "clean_candidates": len(candidates),
            **macro_st,
        }

    all_rms = np.array([c[4] for c in candidates], dtype=np.float64)
    med_rms = float(np.median(all_rms))
    smooth_rms_thr = 0.95 if is_multi_island_uv_atlas else 1.25
    if med_rms < smooth_rms_thr and not is_multi_island_uv_atlas:
        best_c = min(candidates, key=lambda c: abs(c[4] - med_rms))
        return {
            "route_mode": 0,
            "reason": "smooth_stationary_surface_zero_micro",
            "stationary_frac": round(stat_frac, 4),
            "uv_occupancy": round(occ_uv, 4),
            "clean_candidates": len(candidates),
            "median_hp_rms": round(med_rms, 4),
            "sigma_hp": sigma_hp,
            "is_multi_island_uv_atlas": False,
            "exemplar_u8": best_c[2],
            "exemplar_origin": f"self:({best_c[1]},{best_c[0]})",
            "best_defect_score": 0.0,
            **macro_st,
        }
    if med_rms < 0.70 and is_multi_island_uv_atlas:
        # Multi-island 2K/4K UV atlas whose active interior is universally smooth (still keeps 1/2 Meso-Base!)
        best_c = min(candidates, key=lambda c: abs(c[4] - med_rms))
        return {
            "route_mode": 0,
            "reason": "smooth_uv_atlas_half_meso_zero_micro",
            "stationary_frac": round(stat_frac, 4),
            "uv_occupancy": round(occ_uv, 4),
            "clean_candidates": len(candidates),
            "median_hp_rms": round(med_rms, 4),
            "sigma_hp": sigma_hp,
            "is_multi_island_uv_atlas": True,
            "exemplar_u8": best_c[2],
            "exemplar_origin": f"self:({best_c[1]},{best_c[0]})",
            "best_defect_score": 0.0,
            **macro_st,
        }

    lo_rms = 0.65 * med_rms
    hi_rms = 1.35 * med_rms
    rep_cands = [c for c in candidates if lo_rms <= c[4] <= hi_rms]
    if not rep_cands:
        rep_cands = candidates

    best_raw_j = 1e18
    best_entry = None
    for y0, x0, p_u8, hp_p, rms in rep_cands:
        var_c = np.mean(hp_p * hp_p, axis=(0, 1)) + np.float32(1e-3)
        std_c = np.sqrt(var_c)
        kurt_c = np.mean(hp_p ** 4, axis=(0, 1)) / (var_c * var_c)
        crest_c = np.max(np.abs(hp_p), axis=(0, 1)) / (std_c + np.float32(0.25))
        raw_j = float(np.max(kurt_c) + 0.5 * np.max(crest_c))
        if raw_j < best_raw_j:
            best_raw_j = raw_j
            best_entry = (y0, x0, p_u8, hp_p, rms, float(np.max(kurt_c)))

    assert best_entry is not None
    if best_raw_j > 11.5:
        return {
            "route_mode": 3,
            "reason": "non_gaussian_anisotropic_interior",
            "stationary_frac": round(stat_frac, 4),
            "uv_occupancy": round(occ_uv, 4),
            "clean_candidates": len(candidates),
            "median_hp_rms": round(med_rms, 4),
            "best_defect_score": round(best_raw_j, 4),
            **macro_st,
        }

    return {
        "route_mode": 2,
        "reason": "uv_purified_multi_island_hextile" if is_multi_island_uv_atlas else "purified_stationary_interior_hextile",
        "stationary_frac": round(stat_frac, 4),
        "uv_occupancy": round(occ_uv, 4),
        "clean_candidates": len(candidates),
        "median_hp_rms": round(med_rms, 4),
        "sigma_hp": sigma_hp,
        "is_multi_island_uv_atlas": is_multi_island_uv_atlas,
        "best_defect_score": round(best_raw_j, 4),
        "best_max_kurtosis": round(best_entry[5], 4),
        "exemplar_u8": best_entry[2],
        "exemplar_hp": best_entry[3],
        "exemplar_rms": round(best_entry[4], 4),
        "exemplar_origin": f"self:({best_entry[1]},{best_entry[0]})",
        **macro_st,
    }


def compute_stationary_envelope_grid_s2a(
    target_u8: np.ndarray,
    w_struct: np.ndarray,
    exemplar_rms: float,
    micro_channels: int,
    *,
    m_uv: np.ndarray | None = None,
    sigma_hp: float = 4.0,
    force_enable: bool = False,
) -> tuple[bool, np.ndarray]:
    """Compute 1/16-scale local microtexture amplitude envelope, zeroing inactive `~M_uv` empty UV gutters."""
    if (m_uv is None or bool(np.all(m_uv))) and not force_enable and sigma_hp == 4.0:
        return c3.compute_stationary_envelope_grid(target_u8, w_struct, exemplar_rms, micro_channels)

    H, W = target_u8.shape[:2]
    eh = max(8, H // 16)
    ew = max(8, W // 16)
    if exemplar_rms < 0.45 and not force_enable:
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    scale = min(1.0, 1024.0 / float(max(H, W)))
    if scale < 1.0:
        sh, sw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
        sub = c3._resize_keep_ch(target_u8[..., :micro_channels], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        w_s = cv2.resize(w_struct, (sw, sh), interpolation=cv2.INTER_LINEAR)
        m_sub = (
            cv2.resize(m_uv.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
            if m_uv is not None
            else np.ones((sh, sw), dtype=np.float32)
        )
        sig_eff = max(0.8, sigma_hp * scale)
    else:
        sub = target_u8[..., :micro_channels].astype(np.float32)
        w_s = w_struct
        m_sub = m_uv.astype(np.float32) if m_uv is not None else np.ones((H, W), dtype=np.float32)
        sig_eff = sigma_hp

    hp = sub - c3._blur_keep_ch(sub, sig_eff)
    e_sq = np.mean(hp * hp, axis=-1)
    stat_mask = ((w_s < 0.15) & (m_sub >= 0.5)).astype(np.float32)

    num = cv2.resize(e_sq * stat_mask, (ew, eh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(stat_mask, (ew, eh), interpolation=cv2.INTER_AREA)
    occ_grid = cv2.resize(m_sub, (ew, eh), interpolation=cv2.INTER_AREA)

    valid = den >= 0.08
    if int(np.count_nonzero(valid)) < 4:
        if force_enable:
            q_occ = np.where(occ_grid < 0.05, 0, np.clip(np.rint(127.5 * np.clip(occ_grid / 0.50, 0.0, 1.0)), 0, 255)).astype(np.uint8)
            return True, q_occ
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    cell_rms = np.zeros((eh, ew), dtype=np.float32)
    cell_rms[valid] = np.sqrt(np.maximum(num[valid] / den[valid], 0.0))
    med_act = float(np.median(cell_rms[valid]))
    # Fill active-UV cells lacking stationary interior (e.g. dense ridge cells) with median active RMS, keep empty gutters 0!
    need_fill = (~valid) & (occ_grid >= 0.05)
    if np.any(need_fill):
        cell_rms[need_fill] = med_act

    cell_rms = cv2.GaussianBlur(cell_rms, (3, 3), sigmaX=0.75, sigmaY=0.75, borderType=cv2.BORDER_REPLICATE)
    occ_taper = np.where(occ_grid < 0.05, np.float32(0.0), np.clip(occ_grid / np.float32(0.45), 0.0, 1.0))

    active_vals = cell_rms[valid]
    iqr_ratio = float(np.percentile(active_vals, 75.0) / max(float(np.percentile(active_vals, 25.0)), 0.5))
    if not force_enable and (m_uv is None or float(np.mean(occ_grid >= 0.95)) >= 0.98) and iqr_ratio < 1.65:
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    gain = np.clip((cell_rms / float(max(exemplar_rms, 0.45))) * occ_taper, 0.0, 2.0)
    q_env = np.clip(np.rint(gain * 127.5), 0, 255).astype(np.uint8)
    q_env[occ_grid < 0.05] = 0
    return True, q_env


def _select_active_uv_check_tiles(m_uv: np.ndarray | None, H: int, W: int, max_tiles: int = 3) -> list[tuple[int, int, int, int]]:
    """Pick up to `max_tiles` highest-UV-occupancy `512x512` windows for source-only Meso-Fidelity verification."""
    th, tw = min(H, 512), min(W, 512)
    if m_uv is None or bool(np.all(m_uv)) or (H <= 512 and W <= 512):
        return [(0, 0, th, tw)]
    scored = []
    for y0 in range(0, H - th + 1, th):
        for x0 in range(0, W - tw + 1, tw):
            occ = float(np.mean(m_uv[y0 : y0 + th, x0 : x0 + tw]))
            if occ >= 0.10:
                scored.append((occ, y0, x0))
    if not scored:
        return [(0, 0, th, tw)]
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(y0, x0, th, tw) for _, y0, x0 in scored[:max_tiles]]


def sample_grid_catmull_rom_monotone_2x2_global(
    grid: np.ndarray,
    full_h: int,
    full_w: int,
    gx_1d: np.ndarray,
    gy_1d: np.ndarray,
) -> np.ndarray:
    """Global-coordinate Keys Catmull-Rom sampler clamped to the enclosing 2x2 coarse cell `[min, max]`.

    Eliminates negative-lobe (`-0.0625`) ringing across dielectric/metallic specular `F0` transitions
    while preserving exact `0.0` `288x288` Halo invariance (`<= 4 px <= 8 px` local support).
    """
    squeeze = grid.ndim == 2
    g3 = grid[..., None].astype(np.float32) if squeeze else grid.astype(np.float32)
    gh, gw, _ = g3.shape
    raw = c3.sample_grid_catmull_rom_global(g3, full_h, full_w, gx_1d, gy_1d)
    if gh == full_h and gw == full_w:
        return raw[..., 0] if squeeze else raw

    cx = np.clip(gx_1d.astype(np.float64), 0.0, float(full_w - 1))
    cy = np.clip(gy_1d.astype(np.float64), 0.0, float(full_h - 1))
    ix_f = np.floor((cx + 0.5) * (float(gw) / float(full_w)) - 0.5).astype(np.int32)
    iy_f = np.floor((cy + 0.5) * (float(gh) / float(full_h)) - 0.5).astype(np.int32)
    i0 = np.clip(ix_f, 0, gw - 1)
    i1 = np.clip(ix_f + 1, 0, gw - 1)
    j0 = np.clip(iy_f, 0, gh - 1)
    j1 = np.clip(iy_f + 1, 0, gh - 1)

    v00 = g3[j0[:, None], i0[None, :]]
    v01 = g3[j0[:, None], i1[None, :]]
    v10 = g3[j1[:, None], i0[None, :]]
    v11 = g3[j1[:, None], i1[None, :]]
    lo = np.minimum(np.minimum(v00, v01), np.minimum(v10, v11))
    hi = np.maximum(np.maximum(v00, v01), np.maximum(v10, v11))
    out = np.clip(raw, lo, hi).astype(np.float32)
    return out[..., 0] if squeeze else out


# ---------------------------------------------------------------------------
# 4. `.oegbs2a` Encoder (Modes 0, 2, 3, and Mode 4 `structured_nm_cov2x2`)
# ---------------------------------------------------------------------------
def _slot_meso_dims_s2a(H: int, W: int, has_struct: bool, force_half_meso: bool = False) -> tuple[int, int]:
    if force_half_meso or has_struct:
        mh = min(H, max(128, min(2048, H // 2)))
        mw = min(W, max(128, min(2048, W // 2)))
    else:
        mh = min(H, max(64, min(512, H // 8)))
        mw = min(W, max(64, min(512, W // 8)))
    return int(mh), int(mw)


def encode_bs2a_direct_slot_packet(
    primary_u8: np.ndarray,
    aux_u8: np.ndarray | None,
    role_code: int,
    d_direct: float,
    work_dir: Path,
    tag: str,
    *,
    effort: int = 7,
    precomputed_bs3_direct: tuple[bytes, dict] | None = None,
) -> tuple[bytes, dict]:
    """Encode `mode=3` Direct-JXL inside `.oegbs2a` (34 B framing identical in byte count to `.oegbs3`)."""
    if precomputed_bs3_direct is not None:
        raw3, led3 = precomputed_bs3_direct
        body3 = raw3[:-4]
        magic, W, H, rc, md, fl, rsv, sd, lb, lah, lmc = c3.HEADER_BS3.unpack_from(body3, 0)
        assert magic == c3.MAGIC_BS3 and md == 3 and rsv == 0 and lmc == 0
        hdr2a = HEADER_BS2A.pack(MAGIC_BS2A, W, H, rc, 3, fl, 0, sd, lb, lah, 0)
        body2a = hdr2a + body3[c3.HEADER_BS3.size :]
        full2a = body2a + struct.pack("<I", crc32_u32(body2a))
        assert len(full2a) == len(raw3)
        return full2a, {**led3, "total_bytes": len(full2a)}

    raw3, led3 = c3.encode_bs3_direct_slot_packet(primary_u8, aux_u8, role_code, d_direct, work_dir, tag, effort=effort)
    return encode_bs2a_direct_slot_packet(
        primary_u8, aux_u8, role_code, d_direct, work_dir, tag, effort=effort, precomputed_bs3_direct=(raw3, led3)
    )


def _encode_bs2a_mode4_structured_nm_cov2x2(
    primary_u8: np.ndarray,
    aux_u8: np.ndarray | None,
    m_uv: np.ndarray | None,
    is_partial_uv: bool,
    work_dir: Path,
    tag: str,
    *,
    d_direct: float,
    dir_pkt: bytes,
    dir_led: dict,
    gate_info: dict,
) -> tuple[bytes, dict]:
    """Encode `>= 2048` structured `ROLE_NM` via 1/2 closed-loop mean-slope grid + 3-ch PSD Cholesky `DeltaSigma`."""
    H, W = primary_u8.shape[:2]
    assert primary_u8.shape == (H, W, 2) and (H % 8 == 0) and (W % 8 == 0) and min(H, W) >= 2048

    if is_partial_uv and m_uv is not None:
        prim_cond, _ = condition_dead_uv_gutters(primary_u8, m_uv, safe_radius_px=6)
        aux_cond = condition_dead_uv_gutters(aux_u8, m_uv, safe_radius_px=6)[0] if aux_u8 is not None else None
    else:
        prim_cond = primary_u8
        aux_cond = aux_u8

    has_aux = aux_cond is not None
    synth_aux = has_aux and int(aux_cond.max() - aux_cond.min()) > 0
    mh, mw = H // 2, W // 2
    ch, cw = H // 8, W // 8

    # 1. Exact Mapsynth slope mapping + 1-step closed-loop Catmull-Rom pre-corrected 1/2 slope grid
    s_true = normal_u8_to_slope_f32(prim_cond)  # (H, W, 2)
    s0 = s_true.reshape(mh, 2, mw, 2, 2).mean(axis=(1, 3))
    n0_u8 = slope_f32_to_normal_u8(s0)

    e0 = np.empty((mh, mw, 2), dtype=np.float32)
    gx_all = np.arange(W, dtype=np.int32)
    for y0 in range(0, H, 512):
        y1 = min(H, y0 + 512)
        gy_s = np.arange(y0, y1, dtype=np.int32)
        n0_up = c3.sample_grid_catmull_rom_global(n0_u8, H, W, gx_all, gy_s)
        s0_up = normal_f32_u8_to_slope_f32(n0_up)
        diff_s = s_true[y0:y1] - s0_up
        e0[y0 // 2 : y1 // 2] = diff_s.reshape((y1 - y0) // 2, 2, mw, 2, 2).mean(axis=(1, 3))

    s_half = s0 + np.float32(0.65) * e0
    n_half_u8 = slope_f32_to_normal_u8(s_half)

    d_nm_half = max(1.5, 0.90 * float(d_direct))
    b_streams: list[tuple[int, bytes]] = [
        c3.encode_jxl_field(n_half_u8[..., 0], d_nm_half, False, work_dir, f"{tag}_m4nx", effort=7),
        c3.encode_jxl_field(n_half_u8[..., 1], d_nm_half, False, work_dir, f"{tag}_m4ny", effort=7),
    ]
    if synth_aux:
        assert aux_cond is not None
        g0 = aux_cond.astype(np.float32).reshape(mh, 2, mw, 2).mean(axis=(1, 3))
        g0_u8 = np.clip(np.rint(g0), 0, 255).astype(np.uint8)
        ge0 = np.empty((mh, mw), dtype=np.float32)
        for y0 in range(0, H, 512):
            y1 = min(H, y0 + 512)
            g_up = c3.sample_grid_catmull_rom_global(g0_u8, H, W, gx_all, np.arange(y0, y1, dtype=np.int32))
            ge0[y0 // 2 : y1 // 2] = (aux_cond[y0:y1].astype(np.float32) - g_up).reshape((y1 - y0) // 2, 2, mw, 2).mean(axis=(1, 3))
        g_half_u8 = np.clip(np.rint(g0 + np.float32(0.50) * ge0), 0, 255).astype(np.uint8)
        b_streams.append(c3.encode_jxl_field(g_half_u8, d_nm_half, False, work_dir, f"{tag}_m4gl", effort=7))
    base_blob = c3.pack_compact_streams(b_streams)

    sep_aux_blob = b""
    if has_aux and not synth_aux:
        assert aux_cond is not None
        am, apl = c3.encode_jxl_field(aux_cond, d_direct, False, work_dir, f"{tag}_m4caux", effort=7)
        sep_aux_blob = c3.pack_compact_streams([(am, apl)])

    # 2. Decode exact paid 1/2 base grid and extract 8x8 sub-interpolant 2x2 PSD slope covariance DeltaSigma
    B_dec = c3._decode_bs3_meso_grid(base_blob, ROLE_NM, synth_aux, mh, mw, work_dir, f"{tag}_m4bchk")
    s_xx_8 = np.empty((ch, cw), dtype=np.float32)
    s_xy_8 = np.empty((ch, cw), dtype=np.float32)
    s_yy_8 = np.empty((ch, cw), dtype=np.float32)

    for y0 in range(0, H, 512):
        y1 = min(H, y0 + 512)
        nb_up = c3.sample_grid_catmull_rom_global(B_dec[..., :2], H, W, gx_all, np.arange(y0, y1, dtype=np.int32))
        sb_up = normal_f32_u8_to_slope_f32(nb_up)
        r_sub = s_true[y0:y1] - sb_up
        # Soft-winsorize isolated 1-px cliff alignment spikes so sharp rims never frost with wide random noise
        rw = np.tanh(r_sub).astype(np.float32)
        bh_s = (y1 - y0) // 8
        rw_b = rw.reshape(bh_s, 8, cw, 8, 2)
        mu_b = rw_b.mean(axis=(1, 3))
        m_xx = (rw_b[..., 0] * rw_b[..., 0]).mean(axis=(1, 3)) - mu_b[..., 0] * mu_b[..., 0]
        m_yy = (rw_b[..., 1] * rw_b[..., 1]).mean(axis=(1, 3)) - mu_b[..., 1] * mu_b[..., 1]
        m_xy = (rw_b[..., 0] * rw_b[..., 1]).mean(axis=(1, 3)) - mu_b[..., 0] * mu_b[..., 1]
        c0, c1 = y0 // 8, y1 // 8
        s_xx_8[c0:c1], s_xy_8[c0:c1], s_yy_8[c0:c1] = project_psd_2x2_array(m_xx, m_xy, m_yy)

    if is_partial_uv and m_uv is not None:
        occ_8 = cv2.resize(m_uv.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
        w_occ = np.where(occ_8 < np.float32(0.05), np.float32(0.0), np.clip(occ_8 / np.float32(0.35), 0.0, 1.0))
        s_xx_8 *= w_occ
        s_xy_8 *= w_occ
        s_yy_8 *= w_occ

    l00, l10, l11 = cov2x2_to_cholesky(s_xx_8, s_xy_8, s_yy_8)
    q00, q10, q11 = quantize_cholesky_u8(l00, l10, l11)
    cov_streams = [
        c3.encode_jxl_field(q00, 2.5, False, work_dir, f"{tag}_c00", effort=7),
        c3.encode_jxl_field(q10, 2.5, False, work_dir, f"{tag}_c10", effort=7),
        c3.encode_jxl_field(q11, 2.5, False, work_dir, f"{tag}_c11", effort=7),
    ]
    micro_blob = c3.pack_compact_streams(cov_streams)

    flags = (
        0x01  # has_struct always True for mode=4
        | (0x04 if has_aux else 0x00)
        | (0x08 if synth_aux else 0x00)
    )
    hdr = HEADER_BS2A.pack(
        MAGIC_BS2A, W, H, int(ROLE_NM), 4, int(flags), 0, SEED_FIXED, len(base_blob), len(sep_aux_blob), len(micro_blob)
    )
    body = hdr + base_blob + sep_aux_blob + micro_blob
    m4_pkt = body + struct.pack("<I", crc32_u32(body))

    if len(m4_pkt) >= len(dir_pkt):
        return dir_pkt, {
            **dir_led,
            "reason": f"mode4_byte_dominance_guard({len(m4_pkt)}>={len(dir_pkt)})",
            "gate_info": gate_info,
        }

    mean_tr = float(np.mean(s_xx_8 + s_yy_8))
    return m4_pkt, {
        "mode": 4,
        "mode_name": "structured_nm_cov2x2",
        "reason": "structured_nm_half_slope_plus_cov2x2",
        "total_bytes": len(m4_pkt),
        "framing_bytes": HEADER_BS2A.size + 4,
        "base_or_meso_bytes": len(base_blob),
        "aux_and_hairline_bytes": len(sep_aux_blob),
        "micro_bytes": len(micro_blob),
        "savings_vs_same_tier_direct_bytes": len(dir_pkt) - len(m4_pkt),
        "mean_subtexel_cov_trace": round(mean_tr, 6),
        "uv_occupancy": round(float(np.mean(m_uv)) if (is_partial_uv and m_uv is not None) else 1.0, 4),
        "gate_info": gate_info,
    }


def encode_bs2a_multimodal_slot_packet(
    primary_u8: np.ndarray,
    aux_u8: np.ndarray | None,
    paired_cutout_alpha_u8: np.ndarray | None,
    role_code: int,
    work_dir: Path,
    tag: str,
    *,
    d_direct: float,
    d_meso: float,
    d_stat: float,
    d_hair: float = 4.5,
    m_uv: np.ndarray | None = None,
    enable_uv_purification: bool = True,
    enable_slope_cov2x2: bool = True,
    direct_packet_precomputed: tuple[bytes, dict] | None = None,
) -> tuple[bytes, dict]:
    """Encode a live Bistro source slot under Stage-2A (`M_uv` purification + `mode=4` 2x2 slope-covariance normal)."""
    H, W = primary_u8.shape[:2]
    p_ch = c3._slot_primary_channel_count(role_code)
    assert primary_u8.shape == (H, W, p_ch) and primary_u8.dtype == np.uint8

    dir_pkt, dir_led = encode_bs2a_direct_slot_packet(
        primary_u8, aux_u8, role_code, d_direct, work_dir, f"{tag}_dir", precomputed_bs3_direct=direct_packet_precomputed
    )

    if int(primary_u8.max() - primary_u8.min()) == 0 and (aux_u8 is None or int(aux_u8.max() - aux_u8.min()) == 0):
        return dir_pkt, {**dir_led, "reason": "exact_constant_slot"}

    use_uv = m_uv if (enable_uv_purification and m_uv is not None) else None
    occ_uv = float(np.mean(use_uv)) if use_uv is not None else 1.0
    is_partial_uv = (use_uv is not None) and (occ_uv < 0.98) and (int(np.count_nonzero(use_uv)) >= 64)

    eff_alpha = None
    if role_code == ROLE_BC and aux_u8 is not None:
        eff_alpha = aux_u8
    if paired_cutout_alpha_u8 is not None:
        pa = (
            paired_cutout_alpha_u8
            if paired_cutout_alpha_u8.shape == (H, W)
            else cv2.resize(paired_cutout_alpha_u8, (W, H), interpolation=cv2.INTER_NEAREST)
        )
        eff_alpha = pa if eff_alpha is None else np.minimum(eff_alpha, pa)

    # Check cutout alpha early before heavy conditioning
    if eff_alpha is not None:
        c_frac = float(np.mean(eff_alpha[use_uv] <= 240)) if is_partial_uv else float(np.mean(eff_alpha <= 240))
        if c_frac > 0.02:
            return dir_pkt, {**dir_led, "reason": "alpha_cutout_or_translucent", "cutout_frac": round(c_frac, 5)}

    if is_partial_uv and use_uv is not None:
        prim_work, m_safe = condition_dead_uv_gutters(primary_u8, use_uv, safe_radius_px=6)
        aux_work = condition_dead_uv_gutters(aux_u8, use_uv, safe_radius_px=6)[0] if aux_u8 is not None else None
    else:
        prim_work = primary_u8
        aux_work = aux_u8
        m_safe = None

    synth_aux_in_micro = aux_work is not None and role_code != ROLE_BC and int(aux_work.max() - aux_work.min()) > 0
    full_ch_u8 = np.concatenate([prim_work, aux_work[..., None]], axis=-1) if synth_aux_in_micro else prim_work
    m_ch = full_ch_u8.shape[2]

    role_str = c3._slot_role_string(role_code)
    core_u8, w_s, has_struct, gate_info = c3.extract_meso_structure_gate(full_ch_u8, role=role_str)
    if is_partial_uv and m_safe is not None:
        # Strip dead-gutter Voronoi bisector detections outside M_safe!
        core_u8 = np.where(m_safe, core_u8, np.uint8(0))
        w_s = np.where(m_safe, w_s, np.float32(0.0))
        act_px = max(1, int(np.count_nonzero(use_uv)))
        core_frac_uv = float(np.count_nonzero(core_u8 & use_uv)) / float(act_px)
        has_struct = core_frac_uv >= 0.002
        if not has_struct:
            core_u8[:] = 0
            w_s[:] = 0.0
        gate_info["has_structure"] = bool(has_struct)
        gate_info["core_frac_active_uv"] = round(core_frac_uv, 6)

    # Mechanism 2: Structured 3D normal maps
    if role_code == ROLE_NM and has_struct and min(H, W) >= 1024:
        if enable_slope_cov2x2 and min(H, W) >= 2048 and (H % 8 == 0) and (W % 8 == 0):
            return _encode_bs2a_mode4_structured_nm_cov2x2(
                primary_u8,
                aux_u8,
                use_uv,
                is_partial_uv,
                work_dir,
                tag,
                d_direct=d_direct,
                dir_pkt=dir_pkt,
                dir_led=dir_led,
                gate_info=gate_info,
            )
        return dir_pkt, {
            **dir_led,
            "reason": "phase_locked_structured_normal_relief",
            "gate_info": gate_info,
        }

    ac_peak = c3.compute_max_periodic_autocorr(prim_work, role=role_str)
    route_info = screen_stationary_exemplar_and_route_s2a(
        full_ch_u8,
        eff_alpha,
        use_uv,
        role=role_str,
        target_ac_peak=ac_peak,
        micro_channels=m_ch,
        target_u8_for_macro_screen=prim_work,
        w_dom_precomputed=w_s,
    )
    rmode = int(route_info["route_mode"])
    if rmode == 3:
        return dir_pkt, {**dir_led, "reason": route_info["reason"], "gate_info": gate_info}

    is_multi_uv = bool(route_info.get("is_multi_island_uv_atlas", False))
    sigma_hp = float(route_info.get("sigma_hp", 4.0))
    force_half_meso = bool(is_partial_uv and min(H, W) >= 2048)

    f_all = full_ch_u8.astype(np.float32)
    mh, mw = _slot_meso_dims_s2a(H, W, has_struct, force_half_meso=force_half_meso)
    if not has_struct and not force_half_meso:
        m_sub = c3._resize_keep_ch(full_ch_u8, (mw, mh), interpolation=cv2.INTER_AREA)
        d_use = d_stat
        S_clean = full_ch_u8
    else:
        b_ref = c3._blur_keep_ch(f_all, sigma_hp)
        S_clean = np.clip(np.rint(b_ref + w_s[..., None] * (f_all - b_ref)), 0, 255).astype(np.uint8)
        m_sub = c3._resize_keep_ch(S_clean, (mw, mh), interpolation=cv2.INTER_AREA)
        if not has_struct and not is_multi_uv:
            d_use = d_stat
        elif force_half_meso and is_multi_uv:
            d_use = max(d_stat, 0.85 * d_meso)
        else:
            d_use = d_meso

    def _pack_meso_base_streams(grid_u8: np.ndarray) -> bytes:
        bs: list[tuple[int, bytes]] = []
        if role_code in (ROLE_BC, ROLE_MR_RGB):
            bs.append(c3.encode_jxl_field(grid_u8[..., 0:3], d_use, True, work_dir, f"{tag}_mb3", effort=7))
            if synth_aux_in_micro:
                bs.append(c3.encode_jxl_field(grid_u8[..., 3], d_use, False, work_dir, f"{tag}_mba", effort=7))
        elif role_code == ROLE_MR_GREY:
            bs.append(c3.encode_jxl_field(grid_u8[..., 0], d_use, True, work_dir, f"{tag}_mb1", effort=7))
            if synth_aux_in_micro:
                bs.append(c3.encode_jxl_field(grid_u8[..., 1], d_use, False, work_dir, f"{tag}_mba", effort=7))
        else:
            for c in range(m_ch):
                bs.append(c3.encode_jxl_field(grid_u8[..., c], d_use, False, work_dir, f"{tag}_mbc{c}", effort=7))
        return c3.pack_compact_streams(bs)

    base_blob = _pack_meso_base_streams(m_sub)

    # Source-only Meso-Fidelity Check evaluated strictly on active M_uv tiles!
    B_grid_dec = c3._decode_bs3_meso_grid(base_blob, role_code, synth_aux_in_micro, mh, mw, work_dir, f"{tag}_mbchk")
    if role_code in (ROLE_MR_GREY, ROLE_MR_RGB) and np.any((m_sub[..., :p_ch] <= 61) & (B_grid_dec[..., :p_ch] >= 62)):
        # Closed-loop JXL VarDCT ringing headroom guard on sub-threshold dielectric F0 (<= 61 sRGB U8 = 0.0467 lin < 0.048):
        # smoothly cap sub-threshold dielectric plateau at 59 U8 (0.0437 lin) so +-2 LSB VarDCT ringing never crosses 62 U8!
        m_sub_guarded = m_sub.copy()
        m_p = m_sub_guarded[..., :p_ch]
        m_sub_guarded[..., :p_ch] = np.where(m_p <= 61, np.minimum(m_p, np.uint8(59)), m_p)
        base_blob = _pack_meso_base_streams(m_sub_guarded)
        B_grid_dec = c3._decode_bs3_meso_grid(base_blob, role_code, synth_aux_in_micro, mh, mw, work_dir, f"{tag}_mbchk2")

    chk_tiles = _select_active_uv_check_tiles(use_uv if is_partial_uv else None, H, W, max_tiles=3)
    p95_errs = []
    for y0_c, x0_c, th_c, tw_c in chk_tiles:
        gx_c = np.arange(x0_c, x0_c + tw_c, dtype=np.int32)
        gy_c = np.arange(y0_c, y0_c + th_c, dtype=np.int32)
        B_chk = (
            sample_grid_catmull_rom_monotone_2x2_global(B_grid_dec[..., :p_ch], H, W, gx_c, gy_c)
            if role_code in (ROLE_MR_GREY, ROLE_MR_RGB)
            else c3.sample_grid_catmull_rom_global(B_grid_dec, H, W, gx_c, gy_c)[..., :p_ch]
        )
        src_low = c3._blur_keep_ch(prim_work[y0_c : y0_c + th_c, x0_c : x0_c + tw_c].astype(np.float32), 3.0)
        rec_low = c3._blur_keep_ch(B_chk, 3.0)
        diff_low = np.abs(src_low - rec_low)
        if is_partial_uv and use_uv is not None:
            m_tile = use_uv[y0_c : y0_c + th_c, x0_c : x0_c + tw_c]
            if np.any(m_tile):
                p95_errs.append(float(np.percentile(diff_low[m_tile], 95.0)))
                continue
        p95_errs.append(float(np.percentile(diff_low, 95.0)))
    meso_p95_err = max(p95_errs) if p95_errs else 0.0
    meso_lim = 5.5 if role_code == ROLE_NM else 9.0
    if (not has_struct and not force_half_meso) and meso_p95_err > meso_lim:
        return dir_pkt, {
            **dir_led,
            "reason": f"meso_fidelity_guard(p95={meso_p95_err:.2f}>{meso_lim})",
            "gate_info": gate_info,
        }
    if force_half_meso and meso_p95_err > (meso_lim + 2.5):
        return dir_pkt, {
            **dir_led,
            "reason": f"uv_atlas_meso_fidelity_guard(p95={meso_p95_err:.2f})",
            "gate_info": gate_info,
        }

    has_aux = aux_work is not None
    sep_aux_streams: list[tuple[int, bytes]] = []
    if has_aux and not synth_aux_in_micro:
        assert aux_work is not None
        sep_aux_streams.append(
            c3.encode_jxl_field(aux_work, max(1.5, 0.55 * d_direct), False, work_dir, f"{tag}_saux", effort=7)
        )

    header_has_struct_flag = bool(has_struct or force_half_meso)
    has_hair = False
    hair_streams: list[tuple[int, bytes]] = []
    if has_struct and (mh < H or mw < W):
        B_paid = np.empty((H, W, B_grid_dec.shape[2]), dtype=np.float32)
        gx_all = np.arange(W, dtype=np.int32)
        for y0 in range(0, H, 512):
            y1 = min(H, y0 + 512)
            gy_s = np.arange(y0, y1, dtype=np.int32)
            b_strip = c3.sample_grid_catmull_rom_global(B_grid_dec, H, W, gx_all, gy_s)
            if role_code in (ROLE_MR_GREY, ROLE_MR_RGB):
                b_strip[..., :p_ch] = sample_grid_catmull_rom_monotone_2x2_global(
                    B_grid_dec[..., :p_ch], H, W, gx_all, gy_s
                )
            B_paid[y0:y1] = b_strip
        if role_code in (ROLE_BC, ROLE_MR_RGB):
            y_sc = 0.2126 * S_clean[..., 0].astype(np.float32) + 0.7152 * S_clean[..., 1].astype(np.float32) + 0.0722 * S_clean[..., 2].astype(np.float32)
            y_bp = 0.2126 * B_paid[..., 0] + 0.7152 * B_paid[..., 1] + 0.0722 * B_paid[..., 2]
            r_list = [y_sc - y_bp]
        elif role_code == ROLE_MR_GREY:
            r_list = [S_clean[..., 0].astype(np.float32) - B_paid[..., 0]]
        else:
            r_list = [S_clean[..., 0].astype(np.float32) - B_paid[..., 0], S_clean[..., 1].astype(np.float32) - B_paid[..., 1]]

        r_mag = r_list[0] if len(r_list) == 1 else np.maximum(np.abs(r_list[0]), np.abs(r_list[1]))
        r_abs = np.abs(r_mag)
        h_cand = (core_u8 > 0) & (r_abs >= np.float32(18.0))
        if is_partial_uv and use_uv is not None:
            h_cand &= use_uv
        nc_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(h_cand.astype(np.uint8), connectivity=8)
        h_core = np.zeros((H, W), dtype=np.uint8)
        if nc_h > 1:
            ar = st_h[1:, cv2.CC_STAT_AREA]
            sp = np.maximum(st_h[1:, cv2.CC_STAT_WIDTH], st_h[1:, cv2.CC_STAT_HEIGHT])
            v_i = np.flatnonzero((ar >= 16) & (sp >= 12)) + 1
            if len(v_i) > 0:
                kp = np.zeros(nc_h, dtype=np.uint8)
                kp[v_i] = 1
                h_core = kp[lbl_h]
        act_area = int(np.count_nonzero(use_uv)) if (is_partial_uv and use_uv is not None) else (H * W)
        max_hc = int(0.020 * act_area)
        if int(np.count_nonzero(h_core)) > max_hc and max_hc > 0:
            fi = np.flatnonzero(h_core)
            ord_i = np.lexsort((fi, -r_abs.ravel()[fi]))
            h_core[:] = 0
            h_core.ravel()[fi[ord_i[:max_hc]]] = 1
        if int(np.count_nonzero(h_core)) >= max(128, int(0.0003 * act_area)):
            has_hair = True
            w_h = cv2.GaussianBlur(h_core.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT_101)
            w_h = np.clip(w_h * np.float32(1.8), 0.0, 1.0)
            w_h[h_core > 0] = 1.0
            for ri, r_ch in enumerate(r_list):
                qh = np.clip(np.rint(128.0 + w_h * r_ch), 0, 255).astype(np.uint8)
                hair_streams.append(c3.encode_jxl_field(qh, d_hair, True, work_dir, f"{tag}_hr{ri}", effort=7))

    aux_hair_blob = c3.pack_compact_streams(sep_aux_streams + hair_streams) if (sep_aux_streams or hair_streams) else b""

    micro_blob = b""
    if rmode == 2:
        ex_u8 = route_info["exemplar_u8"]
        ex_rms = float(route_info["exemplar_rms"])
        has_env, q_env = compute_stationary_envelope_grid_s2a(
            full_ch_u8,
            w_s,
            ex_rms,
            micro_channels=m_ch,
            m_uv=use_uv if is_partial_uv else None,
            sigma_hp=sigma_hp,
            force_enable=is_partial_uv,
        )
        ex_f = ex_u8.astype(np.float32)
        res = c3.soft_winsorize_residual64(ex_f - c3._blur_keep_ch(ex_f, sigma_hp))
        q_ex = np.clip(np.rint(res) + np.float32(128.0), 0, 255).astype(np.uint8)
        m_streams: list[tuple[int, bytes]] = []
        act_bits = 0x40 if has_env else 0x00
        min_std_ch = 0.85 if is_multi_uv else 1.1
        if role_code in (ROLE_BC, ROLE_MR_RGB):
            if float(np.std(res[..., 0:3])) >= min_std_ch:
                act_bits |= 1 << 0
                m_streams.append(c3.encode_jxl_field(q_ex[..., 0:3], 2.5, False, work_dir, f"{tag}_mx3", effort=7))
            if synth_aux_in_micro and float(np.std(res[..., 3])) >= min_std_ch:
                act_bits |= 1 << 1
                m_streams.append(c3.encode_jxl_field(q_ex[..., 3], 3.0, False, work_dir, f"{tag}_mxa", effort=7))
        else:
            for c in range(m_ch):
                if float(np.std(res[..., c])) >= min_std_ch:
                    act_bits |= 1 << c
                    dc = 2.0 if (role_code == ROLE_NM and c < 2) else 3.0
                    m_streams.append(c3.encode_jxl_field(q_ex[..., c], dc, False, work_dir, f"{tag}_mxc{c}", effort=7))
        if has_env:
            m_streams.append(c3.encode_jxl_field(q_env, 2.8, False, work_dir, f"{tag}_menv", effort=7))
        micro_blob = bytes([act_bits]) + c3.pack_compact_streams(m_streams)

    flags = (
        (0x01 if header_has_struct_flag else 0x00)
        | (0x02 if has_hair else 0x00)
        | (0x04 if has_aux else 0x00)
        | (0x08 if synth_aux_in_micro else 0x00)
    )
    hdr = HEADER_BS2A.pack(
        MAGIC_BS2A, W, H, int(role_code), int(rmode), int(flags), 0, SEED_FIXED, len(base_blob), len(aux_hair_blob), len(micro_blob)
    )
    body = hdr + base_blob + aux_hair_blob + micro_blob
    mm_pkt = body + struct.pack("<I", crc32_u32(body))

    if len(mm_pkt) >= len(dir_pkt):
        return dir_pkt, {
            **dir_led,
            "reason": f"byte_dominance_guard({len(mm_pkt)}>={len(dir_pkt)})",
            "gate_info": gate_info,
        }

    return mm_pkt, {
        "mode": int(rmode),
        "mode_name": "no_micro" if rmode == 0 else "purified_hextile",
        "reason": route_info["reason"],
        "total_bytes": len(mm_pkt),
        "framing_bytes": HEADER_BS2A.size + 4,
        "base_or_meso_bytes": len(base_blob),
        "aux_and_hairline_bytes": len(aux_hair_blob),
        "micro_bytes": len(micro_blob),
        "savings_vs_same_tier_direct_bytes": len(dir_pkt) - len(mm_pkt),
        "uv_occupancy": round(occ_uv, 4),
        "gate_info": gate_info,
        "meso_p95_err": round(meso_p95_err, 3),
        "exemplar_origin": route_info.get("exemplar_origin"),
        "best_defect_score": route_info.get("best_defect_score"),
    }


# ---------------------------------------------------------------------------
# 5. Zero-Source `.oegbs2a` Decoder (Bounded 288x288 0.0-Halo & Mip>=1 Folding)
# ---------------------------------------------------------------------------
class DecodedBs2aSlotContext:
    """Zero-source `.oegbs2a` decoder supporting bounded 288x288 `Mip 0` evaluation & `Mip >= 1` `trace_mips.wgsl` folding."""

    def __init__(self, pkt: bytes, work_dir: Path, tag: str) -> None:
        if len(pkt) < HEADER_BS2A.size + 4:
            raise ValueError("Truncated .oegbs2a packet")
        body, (crc_s,) = pkt[:-4], struct.unpack("<I", pkt[-4:])
        if crc32_u32(body) != crc_s:
            raise ValueError(".oegbs2a outer CRC32 mismatch")
        magic, W, H, role_code, mode, flags, rsv, seed, l_base, l_ah, l_mic = HEADER_BS2A.unpack_from(body, 0)
        if (
            magic != MAGIC_BS2A
            or W <= 0
            or H <= 0
            or W > MAX_BS2A_DIM
            or H > MAX_BS2A_DIM
            or int(W) * int(H) > MAX_BS2A_PIXELS
            or role_code not in (ROLE_BC, ROLE_NM, ROLE_MR_GREY, ROLE_MR_RGB, ROLE_MR_ORM)
            or mode not in (0, 2, 3, 4)
            or rsv != 0
            or (flags & ~0x0F) != 0
        ):
            raise ValueError("Invalid .oegbs2a header")
        if HEADER_BS2A.size + l_base + l_ah + l_mic != len(body):
            raise ValueError(".oegbs2a section length mismatch")

        self.W, self.H = int(W), int(H)
        self.role_code = int(role_code)
        self.mode = int(mode)
        self.flags = int(flags)
        self.seed = int(seed)
        self.p_ch = c3._slot_primary_channel_count(self.role_code)
        self.has_struct = bool(flags & 0x01)
        self.has_hair = bool(flags & 0x02)
        self.has_aux = bool(flags & 0x04)
        self.synth_aux = bool(flags & 0x08)

        off = HEADER_BS2A.size
        b_base = body[off : off + l_base]; off += l_base
        b_ah = body[off : off + l_ah]; off += l_ah
        b_mic = body[off : off + l_mic]

        self.direct_primary: np.ndarray | None = None
        self.sep_aux: np.ndarray | None = None
        self.meso_grid: np.ndarray | None = None
        self.hair_fields: list[np.ndarray] = []
        self.res64: np.ndarray | None = None
        self.env_grid: np.ndarray | None = None
        self.cov_xx_grid: np.ndarray | None = None
        self.cov_xy_grid: np.ndarray | None = None
        self.cov_yy_grid: np.ndarray | None = None

        if self.mode == 3:
            if (flags & ~0x04) != 0 or l_mic != 0 or (not self.has_aux and l_ah != 0):
                raise ValueError("Invalid flags/sections in mode=3 .oegbs2a packet")
            if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                recs = c3.unpack_compact_streams(b_base, 1)
                self.direct_primary = c3.decode_jxl_field(recs[0][0], recs[0][1], H, W, 3, work_dir, f"{tag}_dp3")
            else:
                recs = c3.unpack_compact_streams(b_base, self.p_ch)
                self.direct_primary = np.stack(
                    [c3.decode_jxl_field(recs[c][0], recs[c][1], H, W, 1, work_dir, f"{tag}_dpc{c}") for c in range(self.p_ch)],
                    axis=-1,
                )
            if self.has_aux:
                arecs = c3.unpack_compact_streams(b_ah, 1)
                self.sep_aux = c3.decode_jxl_field(arecs[0][0], arecs[0][1], H, W, 1, work_dir, f"{tag}_daux")
            return

        if self.synth_aux and (not self.has_aux or self.role_code == ROLE_BC):
            raise ValueError("Invalid synth_aux flag in .oegbs2a")
        if not self.has_struct and self.has_hair:
            raise ValueError("Hairline flag set without has_struct in .oegbs2a")

        if self.mode == 4:
            if (
                self.role_code != ROLE_NM
                or not self.has_struct
                or self.has_hair
                or min(H, W) < 64
                or (H % 8 != 0)
                or (W % 8 != 0)
                or l_mic == 0
            ):
                raise ValueError("Invalid mode=4 structured_nm_cov2x2 header/dimensions")
            mh, mw = H // 2, W // 2
            ch, cw = H // 8, W // 8
            self.meso_grid = c3._decode_bs3_meso_grid(b_base, ROLE_NM, self.synth_aux, mh, mw, work_dir, f"{tag}_m4g")
            if self.has_aux and not self.synth_aux:
                arecs = c3.unpack_compact_streams(b_ah, 1)
                self.sep_aux = c3.decode_jxl_field(arecs[0][0], arecs[0][1], H, W, 1, work_dir, f"{tag}_m4saux")
            elif l_ah != 0:
                raise ValueError("Unexpected aux/hair payload in mode=4 .oegbs2a")
            crecs = c3.unpack_compact_streams(b_mic, 3)
            q00 = c3.decode_jxl_field(crecs[0][0], crecs[0][1], ch, cw, 1, work_dir, f"{tag}_c00")
            q10 = c3.decode_jxl_field(crecs[1][0], crecs[1][1], ch, cw, 1, work_dir, f"{tag}_c10")
            q11 = c3.decode_jxl_field(crecs[2][0], crecs[2][1], ch, cw, 1, work_dir, f"{tag}_c11")
            self.cov_xx_grid, self.cov_xy_grid, self.cov_yy_grid = dequantize_cholesky_to_cov2x2(q00, q10, q11)
            return

        mh, mw = _slot_meso_dims_s2a(H, W, self.has_struct)
        self.meso_grid = c3._decode_bs3_meso_grid(b_base, self.role_code, self.synth_aux, mh, mw, work_dir, f"{tag}_mg")

        n_sep_aux = 1 if (self.has_aux and not self.synth_aux) else 0
        n_hair = (2 if self.role_code in (ROLE_NM, ROLE_MR_ORM) else 1) if self.has_hair else 0
        if n_sep_aux + n_hair == 0:
            if l_ah != 0:
                raise ValueError("Unexpected non-empty aux/hairline section in .oegbs2a")
        else:
            ah_recs = c3.unpack_compact_streams(b_ah, n_sep_aux + n_hair)
            pos = 0
            if n_sep_aux:
                self.sep_aux = c3.decode_jxl_field(ah_recs[pos][0], ah_recs[pos][1], H, W, 1, work_dir, f"{tag}_saux")
                pos += 1
            for hi in range(n_hair):
                qh = c3.decode_jxl_field(ah_recs[pos][0], ah_recs[pos][1], H, W, 1, work_dir, f"{tag}_hr{hi}").astype(np.float32)
                self.hair_fields.append(qh - np.float32(128.0))
                pos += 1

        m_ch = self.p_ch + int(self.synth_aux)
        if self.mode == 0:
            if l_mic != 0:
                raise ValueError("Non-empty micro section in mode=0 .oegbs2a")
        else:
            if len(b_mic) < 2:
                raise ValueError("Truncated micro section in mode=2 .oegbs2a")
            act = b_mic[0]
            has_env = bool(act & 0x40)
            if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                valid_bits = 0x41 | (0x02 if self.synth_aux else 0x00)
                if (act & ~valid_bits) != 0:
                    raise ValueError("Invalid micro active bits for RGB slot")
                exp_m = int(bool(act & 1)) + int(bool(act & 2)) + int(has_env)
                mrecs = c3.unpack_compact_streams(b_mic[1:], exp_m)
                mi = 0
                self.res64 = np.zeros((64, 64, m_ch), dtype=np.float32)
                if act & 1:
                    qr = c3.decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 3, work_dir, f"{tag}_mx3").astype(np.float32) - np.float32(128.0)
                    self.res64[..., 0:3] = qr - np.mean(qr, axis=(0, 1), keepdims=True)
                    mi += 1
                if act & 2:
                    qa = c3.decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 1, work_dir, f"{tag}_mxa").astype(np.float32) - np.float32(128.0)
                    self.res64[..., 3] = qa - float(np.mean(qa))
                    mi += 1
            else:
                valid_bits = 0x40 | ((1 << m_ch) - 1)
                if (act & ~valid_bits) != 0:
                    raise ValueError("Invalid micro active bits for scalar/normal slot")
                exp_m = sum(1 for c in range(m_ch) if (act & (1 << c))) + int(has_env)
                mrecs = c3.unpack_compact_streams(b_mic[1:], exp_m)
                mi = 0
                self.res64 = np.zeros((64, 64, m_ch), dtype=np.float32)
                for c in range(m_ch):
                    if act & (1 << c):
                        qc = c3.decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 1, work_dir, f"{tag}_mxc{c}").astype(np.float32) - np.float32(128.0)
                        self.res64[..., c] = qc - float(np.mean(qc))
                        mi += 1
            if has_env:
                eh, ew = max(8, H // 16), max(8, W // 16)
                qe = c3.decode_jxl_field(mrecs[mi][0], mrecs[mi][1], eh, ew, 1, work_dir, f"{tag}_menv").astype(np.float32)
                self.env_grid = qe / np.float32(127.5)

    def eval_window_u8(self, x0: int, y0: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate any bounded window `[x0..x0+width, y0..y0+height)` (including negative Halo offsets!) purely from global coords."""
        gx_pad = np.arange(x0 - 2, x0 + width + 2, dtype=np.int32)
        gy_pad = np.arange(y0 - 2, y0 + height + 2, dtype=np.int32)
        gx = gx_pad[2:-2]
        gy = gy_pad[2:-2]
        ix = np.clip(gx, 0, self.W - 1)
        iy = np.clip(gy, 0, self.H - 1)

        if self.mode == 3:
            assert self.direct_primary is not None
            p_out = self.direct_primary[iy[:, None], ix[None, :]].copy()
            a_out = self.sep_aux[iy[:, None], ix[None, :]].copy() if self.sep_aux is not None else None
            return p_out, a_out

        assert self.meso_grid is not None
        b_pad = c3.sample_grid_catmull_rom_global(self.meso_grid, self.H, self.W, gx_pad, gy_pad)
        if self.role_code in (ROLE_MR_GREY, ROLE_MR_RGB):
            b_pad[..., : self.p_ch] = sample_grid_catmull_rom_monotone_2x2_global(
                self.meso_grid[..., : self.p_ch], self.H, self.W, gx_pad, gy_pad
            )
        B_win = b_pad[2:-2, 2:-2].copy()

        if self.mode == 4:
            assert self.cov_xx_grid is not None and self.cov_xy_grid is not None and self.cov_yy_grid is not None
            alpha_dec = c3.compute_local_alpha_dec_padded(b_pad[..., :2], None, True)
            s_base = normal_f32_u8_to_slope_f32(B_win[..., :2])

            # Variance-conserving bilinear interpolation of PSD covariance matrix BEFORE local 2x2 Cholesky!
            s_xx = c3.sample_grid_bilinear_global(self.cov_xx_grid, self.H, self.W, gx, gy)
            s_xy = c3.sample_grid_bilinear_global(self.cov_xy_grid, self.H, self.W, gx, gy)
            s_yy = c3.sample_grid_bilinear_global(self.cov_yy_grid, self.H, self.W, gx, gy)
            l00, l10, l11 = cov2x2_to_cholesky(s_xx, s_xy, s_yy)

            xi = eval_orthogonal_2x2_microfacet_carrier(self.seed, gx, gy)
            w_m = np.float32(1.0) - alpha_dec
            ds_x = w_m * (l00 * xi[..., 0])
            ds_y = w_m * (l10 * xi[..., 0] + l11 * xi[..., 1])
            s_tot = np.stack([s_base[..., 0] + ds_x, s_base[..., 1] + ds_y], axis=-1)

            n_u8_f = slope_f32_to_normal_u8_float(s_tot)
            tpdf = c3.eval_global_tpdf_dither(self.seed, gx, gy, B_win.shape[2])
            q_xy = np.clip(np.rint(n_u8_f + np.float32(0.5) * tpdf[..., :2]), 0.0, 255.0).astype(np.uint8)
            qx, qy, _ = c3.clamp_unit_disk_xy_u8(q_xy[..., 0], q_xy[..., 1])
            p_out = np.stack([qx, qy], axis=-1)

            if self.synth_aux:
                g_out = np.clip(np.rint(B_win[..., 2] + tpdf[..., 2]), 0.0, 255.0).astype(np.uint8)
                return p_out, g_out
            a_out = self.sep_aux[iy[:, None], ix[None, :]].copy() if self.sep_aux is not None else None
            return p_out, a_out

        if self.has_hair:
            ix_p = np.clip(gx_pad, 0, self.W - 1)
            iy_p = np.clip(gy_pad, 0, self.H - 1)
            if len(self.hair_fields) == 1:
                h_pad = self.hair_fields[0][iy_p[:, None], ix_p[None, :]]
                alpha_dec = c3.compute_local_alpha_dec_padded(b_pad, np.abs(h_pad), self.has_struct)
                if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                    B_win[..., 0:3] = c3.apply_proportional_luma_hairline(B_win[..., 0:3], h_pad[2:-2, 2:-2])
                else:
                    B_win[..., 0] = np.clip(B_win[..., 0] + h_pad[2:-2, 2:-2], 0.0, 255.0)
            else:
                hx_pad = self.hair_fields[0][iy_p[:, None], ix_p[None, :]]
                hy_pad = self.hair_fields[1][iy_p[:, None], ix_p[None, :]]
                alpha_dec = c3.compute_local_alpha_dec_padded(b_pad, np.maximum(np.abs(hx_pad), np.abs(hy_pad)), self.has_struct)
                B_win[..., 0] = np.clip(B_win[..., 0] + hx_pad[2:-2, 2:-2], 0.0, 255.0)
                B_win[..., 1] = np.clip(B_win[..., 1] + hy_pad[2:-2, 2:-2], 0.0, 255.0)
        else:
            alpha_dec = c3.compute_local_alpha_dec_padded(b_pad, None, self.has_struct)

        if self.mode == 2:
            assert self.res64 is not None
            d_u8 = c3.eval_hextile_global_coords(self.res64, self.seed, gx, gy)
            if self.env_grid is not None:
                d_u8 = d_u8 * c3.sample_grid_bilinear_global(self.env_grid, self.H, self.W, gx, gy)[..., None]
            zero_chs = np.max(np.abs(self.res64), axis=(0, 1)) == 0.0
            if np.any(zero_chs):
                tpdf_c = c3.eval_global_tpdf_dither(self.seed, gx, gy, B_win.shape[2])
                d_u8[..., zero_chs] = tpdf_c[..., zero_chs]
            Y = np.clip(B_win + (np.float32(1.0) - alpha_dec)[..., None] * d_u8, 0.0, 255.0)
        else:
            Y = np.clip(B_win + c3.eval_global_tpdf_dither(self.seed, gx, gy, B_win.shape[2]), 0.0, 255.0)

        if self.role_code in (ROLE_MR_GREY, ROLE_MR_RGB):
            # Prevent dither or microtexture from pushing sub-threshold dielectric F0 (<=61 sRGB U8 -> 0.0467 lin < 0.048) across 62 U8!
            p_sub = Y[..., : self.p_ch]
            b_sub = B_win[..., : self.p_ch]
            Y[..., : self.p_ch] = np.where(b_sub <= np.float32(61.5), np.minimum(p_sub, np.float32(61.0)), p_sub)

        q_out = np.clip(np.rint(Y), 0, 255).astype(np.uint8)
        if self.role_code == ROLE_NM:
            q_out[..., 0], q_out[..., 1], _ = c3.clamp_unit_disk_xy_u8(q_out[..., 0], q_out[..., 1])

        p_out = q_out[..., : self.p_ch].copy()
        if self.synth_aux:
            a_out = q_out[..., self.p_ch].copy()
        elif self.sep_aux is not None:
            a_out = self.sep_aux[iy[:, None], ix[None, :]].copy()
        else:
            a_out = None
        return p_out, a_out

    def eval_mip_normal_and_roughness(
        self,
        mip_level: int,
        *,
        gloss_factor: float = 1.0,
        fallback_roughness_01: float = 0.5,
        fold_cov2x2: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate `Mip >= 1` `(normal_01, rough_01)` via exact `Mapsynth` `trace_mips.wgsl` folding of `DeltaSigma`."""
        if self.role_code != ROLE_NM or mip_level < 1:
            raise ValueError("eval_mip_normal_and_roughness requires ROLE_NM and mip_level >= 1")

        if self.mode == 4:
            assert self.meso_grid is not None and self.cov_xx_grid is not None and self.cov_yy_grid is not None
            # Evaluate paid Mip 0 Catmull-Rom base normal & base roughness + fold sub-interpolant tr(DeltaSigma) into Mip 1!
            Hm1, Wm1 = self.H // 2, self.W // 2
            n_m1 = np.empty((Hm1, Wm1, 2), dtype=np.float32)
            r_m1 = np.empty((Hm1, Wm1), dtype=np.float32)
            gx_all = np.arange(self.W, dtype=np.int32)
            tr_cov_grid = self.cov_xx_grid + self.cov_yy_grid
            for y0 in range(0, self.H, 512):
                y1 = min(self.H, y0 + 512)
                gy_s = np.arange(y0, y1, dtype=np.int32)
                b_strip = c3.sample_grid_catmull_rom_global(self.meso_grid, self.H, self.W, gx_all, gy_s)
                n0_01 = np.clip(b_strip[..., :2] * np.float32(1.0 / 255.0), 0.0, 1.0)
                if self.synth_aux:
                    g0_01 = np.clip(b_strip[..., 2] * np.float32(1.0 / 255.0), 0.0, 1.0) * np.float32(gloss_factor)
                    r0_01 = np.clip(np.float32(1.0) - g0_01, 0.035, 1.0)
                elif self.sep_aux is not None:
                    g0_01 = (self.sep_aux[y0:y1].astype(np.float32) * np.float32(1.0 / 255.0)) * np.float32(gloss_factor)
                    r0_01 = np.clip(np.float32(1.0) - g0_01, 0.035, 1.0)
                else:
                    r0_01 = np.full((y1 - y0, self.W), fallback_roughness_01, dtype=np.float32)

                extra_tr = (
                    c3.sample_grid_bilinear_global(tr_cov_grid, self.H, self.W, gx_all, gy_s)
                    if fold_cov2x2
                    else None
                )
                n_h, r_h = halve_maps_trace_mips_wgsl(n0_01, r0_01, extra_subtexel_var_trace=extra_tr)
                n_m1[y0 // 2 : y1 // 2] = n_h
                r_m1[y0 // 2 : y1 // 2] = r_h

            cur_n, cur_r = n_m1, r_m1
            for _ in range(2, mip_level + 1):
                cur_n, cur_r = halve_maps_trace_mips_wgsl(cur_n, cur_r)
            return cur_n, cur_r

        full_d = self.decode_full_slot_dict()
        n0 = np.stack([full_d["nx"], full_d["ny"]], axis=-1).astype(np.float32) * np.float32(1.0 / 255.0)
        if "gloss" in full_d:
            r0 = np.clip(np.float32(1.0) - (full_d["gloss"].astype(np.float32) / np.float32(255.0)) * np.float32(gloss_factor), 0.035, 1.0)
        else:
            r0 = np.full((self.H, self.W), fallback_roughness_01, dtype=np.float32)
        cur_n, cur_r = n0, r0
        for _ in range(1, mip_level + 1):
            cur_n, cur_r = halve_maps_trace_mips_wgsl(cur_n, cur_r)
        return cur_n, cur_r

    def decode_full_slot_dict(self) -> dict[str, np.ndarray]:
        """Reconstruct full `(H, W)` live slot channels matching `run_bistro_sg2mr.py` online shader keys."""
        p_strips = []
        a_strips = []
        for y0 in range(0, self.H, 512):
            hs = min(512, self.H - y0)
            ps, as_ = self.eval_window_u8(0, y0, self.W, hs)
            p_strips.append(ps)
            if as_ is not None:
                a_strips.append(as_)
        p_full = np.concatenate(p_strips, axis=0)
        a_full = np.concatenate(a_strips, axis=0) if a_strips else None

        out: dict[str, np.ndarray] = {}
        if self.role_code == ROLE_BC:
            out["diff"] = p_full
            if a_full is not None:
                out["alpha"] = a_full
        elif self.role_code == ROLE_NM:
            out["nx"] = p_full[..., 0]
            out["ny"] = p_full[..., 1]
            if a_full is not None:
                out["gloss"] = a_full
        elif self.role_code == ROLE_MR_GREY:
            l_ch = p_full[..., 0]
            out["spec"] = np.stack([l_ch, l_ch, l_ch], axis=-1)
            if a_full is not None:
                out["spec_gloss"] = a_full
        elif self.role_code == ROLE_MR_RGB:
            out["spec"] = p_full
            if a_full is not None:
                out["spec_gloss"] = a_full
        elif self.role_code == ROLE_MR_ORM:
            out["orm_rough"] = p_full[..., 0]
            out["orm_metal"] = p_full[..., 1]
        return out
