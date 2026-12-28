"""Step-1 (K2-B3 + K1-SG2) Zero-Judge Purified Multimodal Codec (.oegk2b3 & .oegbs3).

Strictly source-only encoder and zero-source bounded 288x288 decoder:
1. Source-only dimensionless non-stationary meso-structure gate (wide meso structures in Meso-Base)
   + 5x5 morphological BlackHat/TopHat thin-filament detector (sharp 1-2 px hairline cracks via lossless Modular JXL).
2. Eroded opaque stationary-interior (`I_eroded = Erode_9x9((~band) & (Alpha > 240))`) 64x64 exemplar purification
   penalizing thin micro-fissures and minimizing `max_c(Kurtosis_c) + 0.5 * max_c(Crest_c)` within the representative variance band.
3. Deterministic 4-mode source-only router (`mode=0` No-Micro with global-coord TPDF de-banding dither,
   `mode=1` Purified C++20 MicroPriorV2 79B with global soft-winsorized GSM heavy-tail suppression,
   `mode=2` Purified Envelope-Modulated Simplicial Hex-Tiling, `mode=3` Direct-JXL) with:
   - 1D Voronoi UV-gutter extrusion screen (`gutter_1d_frac > 0.020 -> mode=3`),
   - Macro 32x32 block non-stationarity screen (`rms_p90/p10 > 2.35` or `dc_std > 11.5 -> mode=3`),
   - Phase-locked structured 3D normal-map relief screen (`ROLE_NM & has_structure -> mode=3`),
   - Source-only Meso-Base physical fidelity guard + strict byte-dominance non-inferiority guard.
4. Two-tier Pore-Stripped Meso-Base + Zero-Mask-Tax 1:1 Sharp Hairline Layer + Global-Coordinate 288x288 0.0-Halo Synthesis.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
import subprocess
import time
import zlib

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_BIN = REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin"
CJXL_EXE = TOOLS_BIN / "cjxl.exe"
DJXL_EXE = TOOLS_BIN / "djxl.exe"

from oegproc.material import MicroPriorV2  # noqa: E402
from oegproc.prior.fit_micro_v2 import (  # noqa: E402
    _physical_fields_from_u8,
    extract_crop_trees,
    infer_macroblock_latent_i8,
    unpack_v2_bundle,
)

MAGIC_K2B3 = b"OEGK2B3\x00"
HEADER_K2B3 = struct.Struct("<8sHHBBHIIII")  # 32 B header + 4 B outer CRC32 = 36 B framing

MAGIC_BS3 = b"OEGBS301"
HEADER_BS3 = struct.Struct("<8sHHBBBBHIII")  # 30 B header + 4 B outer CRC32 = 34 B framing
MAX_BS3_DIM = 16384
MAX_BS3_PIXELS = 67_108_864  # 8192 x 8192 upper safety bound against OOM header bombs

MAGIC_BIDX = b"OEGBIDX1"
HEADER_BIDX = struct.Struct("<8sII")  # magic(8), version(4), count(4)
ENTRY_BIDX = struct.Struct("<HQII")   # im_id(2), offset(8), length(4), crc32(4) = 18 B

ROLE_BC = 1
ROLE_NM = 2
ROLE_MR_GREY = 3
ROLE_MR_RGB = 4
ROLE_MR_ORM = 5

SEED_FIXED = 211
MACRO_ORIGINS_512 = [(0, 0), (256, 0), (0, 256), (256, 256)]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def crc32_u32(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def _blur_keep_ch(arr: np.ndarray, sigma: float) -> np.ndarray:
    out = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    if arr.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out


def _resize_keep_ch(arr: np.ndarray, size_wh: tuple[int, int], interpolation: int) -> np.ndarray:
    out = cv2.resize(arr, size_wh, interpolation=interpolation)
    if arr.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out


def b7_u8_float_to_phys7(b7: np.ndarray) -> np.ndarray:
    raw = np.clip(b7.astype(np.float32) / np.float32(255.0), 0.0, 1.0)
    rgb = raw[..., :3]
    rgb_lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xy = 2.0 * raw[..., 3:5] - 1.0
    z = np.sqrt(np.maximum(1.0 - np.sum(xy * xy, axis=-1, keepdims=True), (2.0 / 255.0) ** 2))
    return np.concatenate((rgb_lin, xy / z, raw[..., 5:7]), axis=-1).astype(np.float32)


def phys7_to_b7_u8_float(phys7: np.ndarray) -> np.ndarray:
    rgb_srgb = linear_to_srgb(np.clip(phys7[..., 0:3], 0.0, 1.0)) * np.float32(255.0)
    sx = phys7[..., 3]
    sy = phys7[..., 4]
    inv_len = np.float32(1.0) / np.sqrt(np.float32(1.0) + sx * sx + sy * sy)
    nx_u8 = (np.float32(0.5) * (sx * inv_len + np.float32(1.0))) * np.float32(255.0)
    ny_u8 = (np.float32(0.5) * (sy * inv_len + np.float32(1.0))) * np.float32(255.0)
    ao_r_u8 = np.clip(phys7[..., 5:7], 0.0, 1.0) * np.float32(255.0)
    return np.concatenate((rgb_srgb, nx_u8[..., None], ny_u8[..., None], ao_r_u8), axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Strict PNM + libjxl v0.13.0 Codestream Helpers
# ---------------------------------------------------------------------------
def parse_pnm_u8(raw: bytes, expected_magic: bytes, expected_h: int, expected_w: int, expected_ch: int) -> np.ndarray:
    n = len(raw)
    i = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i >= n:
            raise ValueError("Truncated PNM header")
        if raw[i : i + 1] == b"#":
            while i < n and raw[i : i + 1] != b"\n":
                i += 1
            continue
        start = i
        while i < n and raw[i] not in b" \t\r\n#":
            i += 1
        tokens.append(raw[start:i])
    if i >= n or raw[i] not in b" \t\r\n":
        raise ValueError("Missing single whitespace separator after PNM maxval")
    i += 1
    magic, w_tok, h_tok, max_tok = tokens
    if magic != expected_magic:
        raise ValueError(f"PNM magic mismatch: got {magic!r}, expected {expected_magic!r}")
    try:
        got_w, got_h, maxval = int(w_tok), int(h_tok), int(max_tok)
    except ValueError as exc:
        raise ValueError("Invalid PNM dimensions/maxval") from exc
    if (got_h, got_w) != (expected_h, expected_w) or maxval != 255:
        raise ValueError(
            f"PNM geometry/maxval mismatch: got {got_w}x{got_h}/{maxval}, expected {expected_w}x{expected_h}/255"
        )
    body = raw[i:]
    exp_len = expected_h * expected_w * expected_ch
    if len(body) != exp_len:
        raise ValueError(f"PNM payload length {len(body)} != {exp_len}")
    shape = (expected_h, expected_w, expected_ch) if expected_ch > 1 else (expected_h, expected_w)
    return np.frombuffer(body, dtype=np.uint8).reshape(shape).copy()


def encode_jxl_field(
    arr: np.ndarray,
    distance: float,
    is_srgb: bool,
    work_dir: Path,
    tag: str,
    *,
    effort: int = 7,
) -> tuple[int, bytes]:
    """Encode 2D scalar or 3D RGB uint8 array; exact constants return 1B/3B literal mode (0 or 2).
    Note: `distance == 0.0` invokes lossless libjxl Modular mode automatically without `-x color_space` lossy conversion.
    """
    assert arr.dtype == np.uint8
    d_clamped = float(min(max(distance, 0.0), 25.0))
    if arr.ndim == 2:
        vmin = int(arr.min())
        if vmin == int(arr.max()):
            return 0, bytes([vmin])
        h, w = arr.shape
        pgm = work_dir / f"{tag}.pgm"
        jxl = work_dir / f"{tag}.jxl"
        pgm.write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(arr).tobytes())
        cmd = [str(CJXL_EXE), str(pgm), str(jxl), "-d", f"{d_clamped:.6g}", "-e", str(int(effort)), "--num_threads=2"]
        if not is_srgb and d_clamped > 0.0:
            cmd.extend(["-x", "color_space=Gra_D65_Rel_Lin"])
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            data = jxl.read_bytes()
        finally:
            pgm.unlink(missing_ok=True)
            jxl.unlink(missing_ok=True)
        return 1, data
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if int(arr.max() - arr.min()) == 0 or bool(np.all(arr == arr[0, 0])):
            return 2, bytes(int(v) for v in arr[0, 0])
        h, w, _ = arr.shape
        ppm = work_dir / f"{tag}.ppm"
        jxl = work_dir / f"{tag}.jxl"
        ppm.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(arr).tobytes())
        cmd = [str(CJXL_EXE), str(ppm), str(jxl), "-d", f"{d_clamped:.6g}", "-e", str(int(effort)), "--num_threads=2"]
        if not is_srgb and d_clamped > 0.0:
            cmd.extend(["-x", "color_space=RGB_D65_SRG_Rel_Lin"])
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            data = jxl.read_bytes()
        finally:
            ppm.unlink(missing_ok=True)
            jxl.unlink(missing_ok=True)
        return 3, data
    else:
        raise ValueError(f"Unsupported array shape for JXL field: {arr.shape}")


def decode_jxl_field(
    mode: int,
    payload: bytes,
    expected_h: int,
    expected_w: int,
    expected_ch: int,
    work_dir: Path,
    tag: str,
) -> np.ndarray:
    if expected_h <= 0 or expected_w <= 0:
        raise ValueError("Invalid target dimensions in decode_jxl_field")
    if expected_ch == 1:
        if mode == 0:
            if len(payload) != 1:
                raise ValueError("Invalid 1-channel constant literal length")
            return np.full((expected_h, expected_w), payload[0], dtype=np.uint8)
        if mode != 1:
            raise ValueError(f"Invalid scalar field mode {mode}")
        ext, magic = "pgm", b"P5"
    elif expected_ch == 3:
        if mode == 2:
            if len(payload) != 3:
                raise ValueError("Invalid 3-channel constant literal length")
            out = np.empty((expected_h, expected_w, 3), dtype=np.uint8)
            out[...] = np.frombuffer(payload, dtype=np.uint8)
            return out
        if mode != 3:
            raise ValueError(f"Invalid RGB field mode {mode}")
        ext, magic = "ppm", b"P6"
    else:
        raise ValueError(f"Unsupported expected_ch={expected_ch}")

    if len(payload) < 2:
        raise ValueError("Truncated JXL codestream")
    is_codestream = payload[:2] == b"\xff\x0a"
    is_container = len(payload) >= 12 and payload[:12] == b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
    if not (is_codestream or is_container):
        raise ValueError("Invalid JXL magic signature")
    jxl = work_dir / f"{tag}_dec.jxl"
    out_p = work_dir / f"{tag}_dec.{ext}"
    jxl.write_bytes(payload)
    try:
        subprocess.run([str(DJXL_EXE), str(jxl), str(out_p), "--num_threads=2"], check=True, capture_output=True)
        if not out_p.is_file():
            raise ValueError("djxl produced no output file")
        raw = out_p.read_bytes()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Corrupted JXL stream rejected by djxl (rc={exc.returncode})") from exc
    finally:
        jxl.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)
    return parse_pnm_u8(raw, magic, expected_h, expected_w, expected_ch)


def pack_compact_streams(streams: list[tuple[int, bytes]]) -> bytes:
    """Compact stream framing: count_u8 + count * (mode_u8 + len_u32) + concatenated payloads."""
    if len(streams) > 32:
        raise ValueError("Too many streams")
    hdr = bytearray([len(streams)])
    body = bytearray()
    for mode, pl in streams:
        hdr.extend(struct.pack("<BI", int(mode), len(pl)))
        body.extend(pl)
    return bytes(hdr) + bytes(body)


def unpack_compact_streams(blob: bytes, expected_count: int) -> list[tuple[int, bytes]]:
    if len(blob) < 1:
        raise ValueError("Empty compact stream container")
    cnt = blob[0]
    if cnt != expected_count:
        raise ValueError(f"Stream count mismatch: got {cnt}, expected {expected_count}")
    off = 1
    meta = []
    if off + cnt * 5 > len(blob):
        raise ValueError("Truncated compact stream header table")
    for _ in range(cnt):
        mode, slen = struct.unpack_from("<BI", blob, off)
        off += 5
        meta.append((mode, slen))
    out = []
    for mode, slen in meta:
        if off + slen > len(blob):
            raise ValueError("Truncated compact stream payload")
        out.append((mode, blob[off : off + slen]))
        off += slen
    if off != len(blob):
        raise ValueError("Trailing bytes in compact stream container")
    return out


# ---------------------------------------------------------------------------
# 2. Global-Coordinate Separable Catmull-Rom, Bilinear & TPDF Dither (0.0 Halo!)
# ---------------------------------------------------------------------------
def _catmull_rom_1d_weights_and_indices(coords_int: np.ndarray, full_n: int, grid_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-center aligned separable Keys Catmull-Rom (a=-0.5) 4-tap stencil depending ONLY on global integer coords."""
    c_clamped = np.clip(coords_int.astype(np.float64), 0.0, float(full_n - 1))
    u = (c_clamped + 0.5) * (float(grid_n) / float(full_n)) - 0.5
    i0 = np.floor(u).astype(np.int32)
    t = (u - i0).astype(np.float32)
    t2 = t * t
    t3 = t2 * t
    w_m1 = -0.5 * t + t2 - 0.5 * t3
    w_0 = 1.0 - 2.5 * t2 + 1.5 * t3
    w_p1 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w_p2 = -0.5 * t2 + 0.5 * t3
    weights = np.stack([w_m1, w_0, w_p1, w_p2], axis=0).astype(np.float32)  # (4, L)
    idxs = np.stack([
        np.clip(i0 - 1, 0, grid_n - 1),
        np.clip(i0, 0, grid_n - 1),
        np.clip(i0 + 1, 0, grid_n - 1),
        np.clip(i0 + 2, 0, grid_n - 1),
    ], axis=0)  # (4, L)
    return idxs, weights


def sample_grid_catmull_rom_global(
    grid: np.ndarray,
    full_h: int,
    full_w: int,
    gx_1d: np.ndarray,
    gy_1d: np.ndarray,
) -> np.ndarray:
    """Evaluate 2D/3D grid at global integer ranges `gx_1d` (W_win,), `gy_1d` (H_win,) with exact 0.0 Halo invariance."""
    squeeze = grid.ndim == 2
    g3 = grid[..., None].astype(np.float32) if squeeze else grid.astype(np.float32)
    gh, gw, _ = g3.shape
    if gh == full_h and gw == full_w:
        iy = np.clip(gy_1d, 0, full_h - 1)
        ix = np.clip(gx_1d, 0, full_w - 1)
        res = g3[iy[:, None], ix[None, :]]
        return res[..., 0] if squeeze else res

    iy4, wy4 = _catmull_rom_1d_weights_and_indices(gy_1d, full_h, gh)  # (4, H_win)
    ix4, wx4 = _catmull_rom_1d_weights_and_indices(gx_1d, full_w, gw)  # (4, W_win)

    tmp = (
        wy4[0][:, None, None] * g3[iy4[0]]
        + wy4[1][:, None, None] * g3[iy4[1]]
        + wy4[2][:, None, None] * g3[iy4[2]]
        + wy4[3][:, None, None] * g3[iy4[3]]
    )
    res = (
        wx4[0][None, :, None] * tmp[:, ix4[0]]
        + wx4[1][None, :, None] * tmp[:, ix4[1]]
        + wx4[2][None, :, None] * tmp[:, ix4[2]]
        + wx4[3][None, :, None] * tmp[:, ix4[3]]
    )
    res = np.clip(res, 0.0, 255.0).astype(np.float32)
    return res[..., 0] if squeeze else res


def sample_grid_bilinear_global(
    grid_2d: np.ndarray,
    full_h: int,
    full_w: int,
    gx_1d: np.ndarray,
    gy_1d: np.ndarray,
) -> np.ndarray:
    """Global-coordinate bilinear sampler for 1/16-scale local micro-variance envelope."""
    gh, gw = grid_2d.shape
    g_f = grid_2d.astype(np.float32)
    cx = np.clip(gx_1d.astype(np.float64), 0.0, float(full_w - 1))
    cy = np.clip(gy_1d.astype(np.float64), 0.0, float(full_h - 1))
    u = (cx + 0.5) * (float(gw) / float(full_w)) - 0.5
    v = (cy + 0.5) * (float(gh) / float(full_h)) - 0.5
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    fx = (u - x0).astype(np.float32)[None, :]
    fy = (v - y0).astype(np.float32)[:, None]
    x1 = np.clip(x0 + 1, 0, gw - 1)
    y1 = np.clip(y0 + 1, 0, gh - 1)
    x0 = np.clip(x0, 0, gw - 1)
    y0 = np.clip(y0, 0, gh - 1)
    v00 = g_f[y0[:, None], x0[None, :]]
    v01 = g_f[y0[:, None], x1[None, :]]
    v10 = g_f[y1[:, None], x0[None, :]]
    v11 = g_f[y1[:, None], x1[None, :]]
    top = (1.0 - fx) * v00 + fx * v01
    bot = (1.0 - fx) * v10 + fx * v11
    return ((1.0 - fy) * top + fy * bot).astype(np.float32)


def splitmix32_pair(seed: int, iv: np.ndarray, jv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = (
        np.uint32(seed & 0xFFFFFFFF)
        ^ (iv.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) * np.uint32(0x9E3779B1)
        ^ (jv.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) * np.uint32(0x85EBCA77)
    )
    z1 = (x ^ (x >> np.uint32(16))) * np.uint32(0x7FEB352D)
    z1 = (z1 ^ (z1 >> np.uint32(15))) * np.uint32(0x846CA68B)
    h1 = z1 ^ (z1 >> np.uint32(16))

    z2 = h1 + np.uint32(0x9E3779B9)
    z2 = (z2 ^ (z2 >> np.uint32(16))) * np.uint32(0x7FEB352D)
    z2 = (z2 ^ (z2 >> np.uint32(15))) * np.uint32(0x846CA68B)
    h2 = z2 ^ (z2 >> np.uint32(16))
    return h1, h2


def eval_global_tpdf_dither(seed: int, gx_1d: np.ndarray, gy_1d: np.ndarray, n_ch: int) -> np.ndarray:
    """Stateless global-coordinate `(gx, gy)` TPDF `[-0.95, +0.95]` LSB dither eliminating U8 spline contour banding with 0.0 Halo."""
    height = len(gy_1d)
    width = len(gx_1d)
    gx_hw = np.broadcast_to(gx_1d[None, :], (height, width))
    gy_hw = np.broadcast_to(gy_1d[:, None], (height, width))
    out = np.empty((height, width, n_ch), dtype=np.float32)
    inv24 = np.float32(1.0 / 16777216.0)
    for c in range(n_ch):
        h1, h2 = splitmix32_pair((seed + 0x5A17C3 * (c + 1)) & 0xFFFFFFFF, gx_hw, gy_hw)
        u1 = ((h1 >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * inv24
        u2 = ((h2 >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * inv24
        out[..., c] = (u1 + u2 - np.float32(1.0)) * np.float32(0.95)
    return out


# ---------------------------------------------------------------------------
# 3. Source-Only Dimensionless Structure Gate, Thin Hairlines & UV-Safe Router
# ---------------------------------------------------------------------------
def _extract_feature_channels(arr_u8: np.ndarray, role: str) -> list[np.ndarray]:
    """Return perceptual/physical scalar [0, 255] float32 feature fields for ridge analysis."""
    f = arr_u8.astype(np.float32)
    if role == "c9":
        y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        return [y, f[..., 3], f[..., 4], f[..., 5], f[..., 6], f[..., 7]]
    if role == "bc" or role == "mr_rgb":
        y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        return [y]
    return [f[..., c] for c in range(f.shape[2])]


def extract_meso_structure_gate(
    arr_u8: np.ndarray,
    role: str = "c9",
    max_analysis_dim: int = 1024,
    *,
    per_channel_norm: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool, dict]:
    """Dimensionless non-stationary meso-structure gate with topological span pruning (Section 2.1)."""
    H, W = arr_u8.shape[:2]
    scale = min(1.0, float(max_analysis_dim) / float(max(H, W)))
    if scale < 1.0:
        ah = max(64, int(round(H * scale)))
        aw = max(64, int(round(W * scale)))
        sub = _resize_keep_ch(arr_u8, (aw, ah), interpolation=cv2.INTER_AREA)
    else:
        ah, aw = H, W
        sub = arr_u8

    feats = _extract_feature_channels(sub, role)
    b_feats = [cv2.GaussianBlur(ch, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101) for ch in feats]

    d_max = np.zeros((ah, aw), dtype=np.float32)
    G_max = np.zeros((ah, aw), dtype=np.float32)
    Z_max = np.zeros((ah, aw), dtype=np.float32)
    for f_u8, bf_u8 in zip(feats, b_feats):
        d_max = np.maximum(d_max, np.abs(f_u8 - bf_u8))
        f01 = f_u8 * np.float32(1.0 / 255.0)
        ridges = []
        sigs = (0.9, 2.2) if per_channel_norm else (1.0, 2.5)
        for sig in sigs:
            sm = cv2.GaussianBlur(f01, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
            ev = cv2.cornerEigenValsAndVecs(sm, blockSize=5, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            l1 = np.maximum(ev[..., 0], ev[..., 1])
            l2 = np.minimum(ev[..., 0], ev[..., 1])
            aniso = np.clip((l1 - l2) / (np.maximum(l1 + l2, 0.0) + np.float32(1e-12)), 0.0, 1.0)
            ridges.append(np.sqrt(np.maximum(l1, 0.0)) * aniso)
        g_ch = np.sqrt(np.maximum(ridges[0] * ridges[1], 0.0))
        G_max = np.maximum(G_max, g_ch)
        if per_channel_norm:
            Z_max = np.maximum(Z_max, g_ch / np.float32(float(np.median(g_ch)) + 0.0035))

    med_g = float(np.median(G_max))
    Z = Z_max if per_channel_norm else (G_max / np.float32(med_g + 0.004))
    g_floor = np.float32(0.012 if per_channel_norm else 0.015)
    cand = (Z >= np.float32(3.2)) & (d_max >= np.float32(8.0)) & (G_max >= g_floor)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    core_sub = np.zeros((ah, aw), dtype=np.uint8)
    if n_comp > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        spans = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
        min_ar = 16 if per_channel_norm else 18
        min_sp = 11 if per_channel_norm else 12
        valid_ids = np.flatnonzero((areas >= min_ar) & (spans >= min_sp)) + 1
        if len(valid_ids) > 0:
            keep = np.zeros(n_comp, dtype=np.uint8)
            keep[valid_ids] = 1
            core_sub = keep[labels]

    core_frac = float(np.count_nonzero(core_sub)) / float(ah * aw)
    has_structure = core_frac >= 0.002
    if not has_structure:
        core_sub[:] = 0
        w_sub = np.zeros((ah, aw), dtype=np.float32)
    else:
        inv = np.where(core_sub > 0, np.uint8(0), np.uint8(1))
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        w_sub = np.clip(1.0 - dist / np.float32(3.0), 0.0, 1.0).astype(np.float32)
        w_sub[core_sub > 0] = 1.0

    if scale < 1.0:
        if has_structure:
            w_full = cv2.resize(w_sub, (W, H), interpolation=cv2.INTER_LINEAR)
            core_full = (w_full >= 0.85).astype(np.uint8)
        else:
            w_full = np.zeros((H, W), dtype=np.float32)
            core_full = np.zeros((H, W), dtype=np.uint8)
    else:
        core_full = core_sub
        w_full = w_sub

    info = {
        "median_G": round(med_g, 6),
        "p99_Z": round(float(np.percentile(Z, 99.0)), 4),
        "has_structure": bool(has_structure),
        "core_frac": round(float(np.mean(core_full)), 6),
        "band_frac": round(float(np.mean(w_full > 0)), 6),
    }
    return core_full, w_full, has_structure, info


def detect_thin_hairline_filaments(
    rgb_or_y_true: np.ndarray,
    rgb_or_y_base: np.ndarray,
    has_structure: bool,
    *,
    is_linear_rgb: bool = False,
    w_struct: np.ndarray | None = None,
    max_frac: float = 0.011,
) -> np.ndarray:
    """Detect jagged/branching 1-3 px hairline cracks/scratches missed by Meso-Base while excluding wide mortar grooves & round specks."""
    if rgb_or_y_true.ndim == 3:
        yt = np.clip(
            0.2126 * rgb_or_y_true[..., 0].astype(np.float32)
            + 0.7152 * rgb_or_y_true[..., 1].astype(np.float32)
            + 0.0722 * rgb_or_y_true[..., 2].astype(np.float32),
            0.0,
            255.0,
        )
        yb = np.clip(
            0.2126 * rgb_or_y_base[..., 0].astype(np.float32)
            + 0.7152 * rgb_or_y_base[..., 1].astype(np.float32)
            + 0.0722 * rgb_or_y_base[..., 2].astype(np.float32),
            0.0,
            255.0,
        )
    else:
        yt = np.clip(rgb_or_y_true.astype(np.float32), 0.0, 255.0)
        yb = np.clip(rgb_or_y_base.astype(np.float32), 0.0, 255.0)
    if not has_structure:
        return np.zeros(yt.shape, dtype=np.uint8)
    if is_linear_rgb:
        yp_t = np.sqrt(yt * np.float32(1.0 / 255.0)) * np.float32(255.0)
        yp_b = np.sqrt(yb * np.float32(1.0 / 255.0)) * np.float32(255.0)
    else:
        yp_t, yp_b = yt, yb
    k7e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bh = cv2.morphologyEx(yp_t, cv2.MORPH_BLACKHAT, k7e)
    th = cv2.morphologyEx(yp_t, cv2.MORPH_TOPHAT, k7e)
    med = cv2.medianBlur(np.clip(np.rint(yp_t), 0, 255).astype(np.uint8), 7).astype(np.float32)
    # 7x7 median + 7x7 BlackHat/TopHat vs decoded Meso-Base `yp_b` passes 1-3 px cracks (even high-contrast
    # trunks inside w_struct==1 that 256^2 d=9.5 smeared!) while wide >=7 px mortar grooves have med-yp_t ~ 0 & yp_b ~ yp_t.
    _ = w_struct
    dark_cand = ((yp_b - yp_t) >= np.float32(13.0)) & (bh >= np.float32(15.0)) & ((med - yp_t) >= np.float32(7.5))
    bright_cand = ((yp_t - yp_b) >= np.float32(24.0)) & (th >= np.float32(26.0)) & ((yp_t - med) >= np.float32(16.0))
    cand = dark_cand | bright_cand
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    h_core = np.zeros(yt.shape, dtype=np.uint8)
    if n_comp > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        spans = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
        valid_ids = np.flatnonzero((areas >= 14) & (spans >= 12) & ((spans * spans) >= 2 * areas)) + 1
        if len(valid_ids) > 0:
            keep = np.zeros(n_comp, dtype=np.uint8)
            keep[valid_ids] = 1
            h_core = keep[labels]
    max_hc = int(max_frac * yt.size)
    if int(np.count_nonzero(h_core)) > max_hc:
        interior_prio = (np.float32(1.0) - np.float32(0.75) * w_struct) if w_struct is not None else np.float32(1.0)
        score = interior_prio * np.maximum(
            bh * np.maximum(yp_b - yp_t, np.float32(0.0)),
            np.float32(0.5) * th * np.maximum(yp_t - yp_b, np.float32(0.0)),
        )
        fi = np.flatnonzero(h_core)
        ord_i = np.lexsort((fi, -score.ravel()[fi]))
        h_core[:] = 0
        h_core.ravel()[fi[ord_i[:max_hc]]] = 1
    return h_core


def compute_uv_gutter_and_macro_stationarity(arr_u8: np.ndarray, max_dim: int = 512) -> dict:
    """Source-only 32x32-tile screen for area-filling 1D Voronoi UV-gutter streaks and multi-region UV-atlas heterogeneity."""
    H, W = arr_u8.shape[:2]
    if min(H, W) < 64:
        return {"gutter_1d_frac": 0.0, "rms_p90_p10": 1.0, "dc_block_std": 0.0}
    scale = min(1.0, float(max_dim) / float(max(H, W)))
    if scale < 1.0:
        sh = max(64, int(round(H * scale)))
        sw = max(64, int(round(W * scale)))
        sub = _resize_keep_ch(arr_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        sh, sw = H, W
        sub = arr_u8.astype(np.float32)
    if sub.ndim == 2:
        sub = sub[..., None]

    # Use finite pixel differences + per-block PIXEL MEDIAN so localized horizontal/vertical step edges
    # (which affect only 1-2 rows of a 32x32 block) never masquerade as area-filling 1D Voronoi gutter streaks!
    dx = np.zeros_like(sub)
    dy = np.zeros_like(sub)
    dx[:, 1:] = np.abs(sub[:, 1:] - sub[:, :-1])
    dy[1:, :] = np.abs(sub[1:, :] - sub[:-1, :])
    ax = np.mean(dx, axis=-1)
    ay = np.mean(dy, axis=-1)

    bh_n, bw_n = max(1, sh // 32), max(1, sw // 32)
    ch_h, ch_w = bh_n * 32, bw_n * 32
    med_x = np.median(ax[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32), axis=(1, 3))
    med_y = np.median(ay[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32), axis=(1, 3))
    med_hi = np.maximum(med_x, med_y)
    med_lo = np.minimum(med_x, med_y)
    aniso_med = med_hi / (med_lo + np.float32(0.15))
    gutter_1d_frac = float(np.mean((med_hi > np.float32(1.2)) & (aniso_med > np.float32(5.5))))

    hp = sub - _blur_keep_ch(sub, 4.0)
    b_rms = np.sqrt(np.mean(hp * hp, axis=-1)[:ch_h, :ch_w].reshape(bh_n, 32, bw_n, 32).mean(axis=(1, 3)))
    act_b = b_rms[b_rms > np.float32(0.5)]
    rms_ratio = float(np.percentile(act_b, 90.0) / max(float(np.percentile(act_b, 10.0)), 0.35)) if len(act_b) >= 8 else 1.0

    dc_ch = min(3, sub.shape[2])
    b_dc = sub[:ch_h, :ch_w, :dc_ch].reshape(bh_n, 32, bw_n, 32, dc_ch).mean(axis=(1, 3)).reshape(-1, dc_ch)
    dc_std = float(np.max(np.std(b_dc, axis=0)))
    return {
        "gutter_1d_frac": round(gutter_1d_frac, 4),
        "rms_p90_p10": round(rms_ratio, 4),
        "dc_block_std": round(dc_std, 4),
    }


def compute_max_periodic_autocorr(arr_u8: np.ndarray, role: str, max_dim: int = 512) -> float:
    """Compute max normalized 2D FFT autocorrelation peak in annular lags 16 <= r <= min(192, min_dim//3)."""
    H, W = arr_u8.shape[:2]
    if min(H, W) < 64:
        return 0.0
    scale = min(1.0, float(max_dim) / float(max(H, W)))
    sub = _resize_keep_ch(arr_u8, (max(64, int(W * scale)), max(64, int(H * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else arr_u8
    sh, sw = sub.shape[:2]
    r_max = min(192, min(sh, sw) // 3)
    if r_max <= 16:
        return 0.0

    feats = _extract_feature_channels(sub, role)[:3]
    cy, cx = sh // 2, sw // 2
    yy, xx = np.ogrid[:sh, :sw]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    annulus = (r2 >= 16 * 16) & (r2 <= r_max * r_max)
    if not np.any(annulus):
        return 0.0

    peak = 0.0
    for ch in feats:
        z = ch - float(np.mean(ch))
        var = float(np.sum(z * z))
        if var < 1e-2:
            continue
        f = np.fft.rfft2(z)
        ac = np.fft.irfft2(f * np.conj(f), s=z.shape) / var
        ac_s = np.fft.fftshift(ac)
        peak = max(peak, float(np.max(ac_s[annulus])))
    return peak


def screen_stationary_exemplar_and_route(
    search_domains: list[tuple[str, np.ndarray, np.ndarray | None]],
    role: str,
    target_hw: tuple[int, int],
    target_alpha_u8: np.ndarray | None,
    target_ac_peak: float,
    *,
    micro_channels: int,
    target_u8_for_macro_screen: np.ndarray | None = None,
) -> dict:
    """Purify 64x64 exemplar strictly on eroded stationary interior and execute deterministic 4-mode routing."""
    th, tw = target_hw
    if min(th, tw) < 512:
        return {"route_mode": 3, "reason": "small_dimension_lt_512", "clean_candidates": 0}

    cutout_frac = float(np.mean(target_alpha_u8 <= 240)) if target_alpha_u8 is not None else 0.0
    if cutout_frac > 0.02:
        return {
            "route_mode": 3,
            "reason": "alpha_cutout_or_translucent",
            "cutout_frac": round(cutout_frac, 5),
            "clean_candidates": 0,
        }

    if target_ac_peak >= 0.72:
        return {
            "route_mode": 3,
            "reason": "macro_periodic_lattice_autocorr",
            "ac_peak": round(target_ac_peak, 4),
            "clean_candidates": 0,
        }

    # Screen target for 1D Voronoi UV-gutter extrusion streaks and multi-island UV-atlas heterogeneity
    macro_src = target_u8_for_macro_screen if target_u8_for_macro_screen is not None else search_domains[0][1][..., :micro_channels]
    macro_st = compute_uv_gutter_and_macro_stationarity(macro_src[..., :micro_channels])
    if macro_st["gutter_1d_frac"] > 0.020:
        return {
            "route_mode": 3,
            "reason": "uv_gutter_or_1d_extruded_streaks",
            **macro_st,
            "clean_candidates": 0,
        }
    if macro_st["rms_p90_p10"] > 2.60 or macro_st["dc_block_std"] > 11.5:
        return {
            "route_mode": 3,
            "reason": "multi_region_nonstationary_atlas",
            **macro_st,
            "clean_candidates": 0,
        }

    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    candidates = []  # (dom_tag, y0, x0, patch_u8, hp_patch, rms, fiss_frac)
    total_stat_px = 0
    total_dom_px = 0

    for dom_tag, dom_u8, dom_alpha in search_domains:
        dh, dw = dom_u8.shape[:2]
        if dh < 64 or dw < 64:
            continue
        _, w_dom, dom_has_st, _ = extract_meso_structure_gate(dom_u8, role=role, per_channel_norm=False)
        alpha_ok = (dom_alpha > 240) if dom_alpha is not None else np.ones((dh, dw), dtype=bool)
        i_stat = (w_dom == 0.0) & alpha_ok
        total_stat_px += int(np.count_nonzero(i_stat))
        total_dom_px += dh * dw

        i_eroded = cv2.erode(i_stat.astype(np.uint8), k9, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        integ = cv2.integral(i_eroded)
        win_sum = integ[64:, 64:] - integ[:-64, 64:] - integ[64:, :-64] + integ[:-64, :-64]
        clean_frac = win_sum / float(64 * 64)

        dom_f = dom_u8[..., :micro_channels].astype(np.float32)
        dom_blur = _blur_keep_ch(dom_f, 4.0)
        dom_hp = dom_f - dom_blur

        # Thin micro-fissure map so 64x64 patch selection avoids natural crack fragments
        if dom_f.shape[2] >= 3 and max(dh, dw) <= 1024:
            fiss_map = detect_thin_hairline_filaments(
                dom_f[..., :3],
                dom_blur[..., :3],
                True,
                is_linear_rgb=(role == "c9"),
                w_struct=w_dom,
                max_frac=0.025,
            )
        else:
            fiss_map = None

        stride = max(8, min(dh, dw) // 64)
        ys, xs = np.nonzero(clean_frac[::stride, ::stride] >= 0.98)
        for yi, xi in zip(ys * stride, xs * stride):
            y0, x0 = int(yi), int(xi)
            hp_p = dom_hp[y0 : y0 + 64, x0 : x0 + 64]
            # Also reject any individual 64x64 patch that is itself a 1D gutter streak!
            px_gx = hp_p[:, 1:] - hp_p[:, :-1]
            px_gy = hp_p[1:, :] - hp_p[:-1, :]
            p_ex = float(np.mean(px_gx * px_gx))
            p_ey = float(np.mean(px_gy * px_gy))
            if (p_ex + p_ey) > 1.0 and (max(p_ex, p_ey) / max(min(p_ex, p_ey), 1e-4)) > 6.0:
                continue
            rms = float(np.sqrt(np.mean(hp_p * hp_p)))
            fiss_f = float(np.mean(fiss_map[y0 : y0 + 64, x0 : x0 + 64])) if fiss_map is not None else 0.0
            candidates.append((dom_tag, y0, x0, dom_u8[y0 : y0 + 64, x0 : x0 + 64].copy(), hp_p.copy(), rms, fiss_f))

    stat_frac = float(total_stat_px) / float(max(total_dom_px, 1))
    if stat_frac < 0.25 or len(candidates) == 0:
        return {
            "route_mode": 3,
            "reason": "no_clean_64x64_stationary_interior",
            "stationary_frac": round(stat_frac, 4),
            "clean_candidates": len(candidates),
            **macro_st,
        }

    all_rms = np.array([c[5] for c in candidates], dtype=np.float64)
    med_rms = float(np.median(all_rms))
    if med_rms < 1.25:
        best_c = min(candidates, key=lambda c: abs(c[5] - med_rms))
        return {
            "route_mode": 0,
            "reason": "smooth_stationary_surface_zero_micro",
            "stationary_frac": round(stat_frac, 4),
            "clean_candidates": len(candidates),
            "median_hp_rms": round(med_rms, 4),
            "exemplar_u8": best_c[3],
            "exemplar_origin": f"{best_c[0]}:({best_c[2]},{best_c[1]})",
            "best_defect_score": 0.0,
            **macro_st,
        }

    lo_rms = 0.65 * med_rms
    hi_rms = 1.35 * med_rms
    rep_cands = [c for c in candidates if lo_rms <= c[5] <= hi_rms]
    if not rep_cands:
        rep_cands = candidates

    best_score = 1e18
    best_raw_j = 1e18
    best_entry = None
    for dom_tag, y0, x0, p_u8, hp_p, rms, fiss_f in rep_cands:
        var_c = np.mean(hp_p * hp_p, axis=(0, 1)) + np.float32(1e-3)
        std_c = np.sqrt(var_c)
        kurt_c = np.mean(hp_p ** 4, axis=(0, 1)) / (var_c * var_c)
        crest_c = np.max(np.abs(hp_p), axis=(0, 1)) / (std_c + np.float32(0.25))
        raw_j = float(np.max(kurt_c) + 0.5 * np.max(crest_c))
        score = raw_j + 60.0 * fiss_f
        if score < best_score:
            best_score = score
            best_raw_j = raw_j
            best_entry = (dom_tag, y0, x0, p_u8, hp_p, rms, float(np.max(kurt_c)), fiss_f)

    assert best_entry is not None
    if best_raw_j > 11.5:
        return {
            "route_mode": 3,
            "reason": "non_gaussian_anisotropic_interior",
            "stationary_frac": round(stat_frac, 4),
            "clean_candidates": len(candidates),
            "median_hp_rms": round(med_rms, 4),
            "best_defect_score": round(best_raw_j, 4),
            **macro_st,
        }

    return {
        "route_mode": 2,
        "reason": "purified_stationary_interior_hextile",
        "stationary_frac": round(stat_frac, 4),
        "clean_candidates": len(candidates),
        "median_hp_rms": round(med_rms, 4),
        "best_defect_score": round(best_raw_j, 4),
        "best_fissure_frac": round(best_entry[7], 5),
        "best_max_kurtosis": round(best_entry[6], 4),
        "exemplar_u8": best_entry[3],
        "exemplar_hp": best_entry[4],
        "exemplar_rms": round(best_entry[5], 4),
        "exemplar_origin": f"{best_entry[0]}:({best_entry[2]},{best_entry[1]})",
        **macro_st,
    }


def compute_stationary_envelope_grid(
    target_u8: np.ndarray,
    w_struct: np.ndarray,
    exemplar_rms: float,
    micro_channels: int,
) -> tuple[bool, np.ndarray]:
    """Compute optional 1/16-scale local microtexture amplitude envelope (q=128 -> gain 1.0)."""
    H, W = target_u8.shape[:2]
    eh = max(8, H // 16)
    ew = max(8, W // 16)
    if exemplar_rms < 0.75:
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    scale = min(1.0, 1024.0 / float(max(H, W)))
    if scale < 1.0:
        sh, sw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
        sub = _resize_keep_ch(target_u8[..., :micro_channels], (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        w_s = cv2.resize(w_struct, (sw, sh), interpolation=cv2.INTER_LINEAR)
    else:
        sub = target_u8[..., :micro_channels].astype(np.float32)
        w_s = w_struct

    hp = sub - _blur_keep_ch(sub, 4.0)
    e_sq = np.mean(hp * hp, axis=-1)
    stat_mask = (w_s < 0.15).astype(np.float32)

    num = cv2.resize(e_sq * stat_mask, (ew, eh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(stat_mask, (ew, eh), interpolation=cv2.INTER_AREA)
    valid = den >= 0.15
    if int(np.count_nonzero(valid)) < 4:
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    cell_rms = np.full((eh, ew), exemplar_rms, dtype=np.float32)
    cell_rms[valid] = np.sqrt(np.maximum(num[valid] / den[valid], 0.0))
    if not np.all(valid):
        cell_rms[~valid] = float(np.median(cell_rms[valid]))
    cell_rms = cv2.GaussianBlur(cell_rms, (3, 3), sigmaX=0.8, sigmaY=0.8, borderType=cv2.BORDER_REPLICATE)

    active_vals = cell_rms[valid]
    iqr_ratio = float(np.percentile(active_vals, 75.0) / max(float(np.percentile(active_vals, 25.0)), 0.5))
    if iqr_ratio < 1.65:
        return False, np.full((eh, ew), 128, dtype=np.uint8)

    gain = np.clip(cell_rms / float(max(exemplar_rms, 0.5)), 0.0, 2.0)
    q_env = np.clip(np.rint(gain * 127.5), 0, 255).astype(np.uint8)
    return True, q_env


# ---------------------------------------------------------------------------
# 4. Bounded 288x288 Simplicial Hex-Tiling, Local Alpha-Gate & MicroPriorV2
# ---------------------------------------------------------------------------
def eval_hextile_global_coords(
    res64_f32: np.ndarray,  # (64, 64, C)
    seed: int,
    gx_1d: np.ndarray,
    gy_1d: np.ndarray,
) -> np.ndarray:
    """Interior-anchored variance-preserving simplicial Hex-Tiling evaluated strictly on global (gx, gy)."""
    assert res64_f32.shape[:2] == (64, 64)
    n_ch = res64_f32.shape[2]
    height = len(gy_1d)
    width = len(gx_1d)
    gx_hw = np.broadcast_to(gx_1d[None, :], (height, width))
    gy_hw = np.broadcast_to(gy_1d[:, None], (height, width))

    L = 16.0
    half_s3 = math.sqrt(3.0) * 0.5
    inv_h = 1.0 / (L * half_s3)
    s = gy_hw.astype(np.float64) * inv_h
    t = gx_hw.astype(np.float64) / L - 0.5 * s

    i0 = np.floor(t).astype(np.int32)
    j0 = np.floor(s).astype(np.int32)
    ft = (t - i0).astype(np.float32)
    fs = (s - j0).astype(np.float32)

    upper = ft >= fs
    iv1, jv1 = i0, j0
    iv2, jv2 = i0 + 1, j0 + 1
    iv3 = np.where(upper, i0 + 1, i0)
    jv3 = np.where(upper, j0, j0 + 1)

    b1 = np.where(upper, 1.0 - ft, 1.0 - fs).astype(np.float32)
    b2 = np.where(upper, fs, ft).astype(np.float32)
    b3 = np.where(upper, ft - fs, fs - ft).astype(np.float32)

    w1 = b1 * b1
    w2 = b2 * b2
    w3 = b3 * b3
    inv_l2 = np.float32(1.0) / np.sqrt(np.maximum(w1 * w1 + w2 * w2 + w3 * w3, np.float32(1e-12)))
    W1, W2, W3 = w1 * inv_l2, w2 * inv_l2, w3 * inv_l2

    out = np.zeros((height, width, n_ch), dtype=np.float32)
    for iv_k, jv_k, W_k in ((iv1, jv1, W1), (iv2, jv2, W2), (iv3, jv3, W3)):
        h1, h2 = splitmix32_pair(seed, iv_k, jv_k)
        cx = 24 + (h1 % np.uint32(16)).astype(np.int32)
        cy = 14 + (h2 % np.uint32(36)).astype(np.int32)
        vx = np.rint(L * (iv_k.astype(np.float64) + 0.5 * jv_k.astype(np.float64))).astype(np.int32)
        vy = np.rint(L * half_s3 * jv_k.astype(np.float64)).astype(np.int32)
        sx = np.clip(cx + (gx_hw - vx), 0, 63)
        sy = np.clip(cy + (gy_hw - vy), 0, 63)
        out += W_k[..., None] * res64_f32[sy, sx]
    return out


def soft_winsorize_residual64(res: np.ndarray) -> np.ndarray:
    """Soft-limit >3.5 sigma single-pixel outliers so isolated dust specks never tile periodically."""
    out = res.copy().astype(np.float32)
    for c in range(out.shape[2]):
        ch = out[..., c]
        ch = ch - float(np.mean(ch))
        sd = float(np.std(ch))
        if sd > 1e-3:
            lim = np.float32(3.5 * sd)
            ch = lim * np.tanh(ch / lim)
        out[..., c] = ch - float(np.mean(ch))
    return out


def apply_proportional_luma_hairline(rgb_base: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Apply scalar Luma hairline `dy` preserving chromaticity on dark crevices (dy < 0) and adding bright scratches (dy > 0)."""
    y_b = 0.2126 * rgb_base[..., 0] + 0.7152 * rgb_base[..., 1] + 0.0722 * rgb_base[..., 2]
    scale_dark = np.clip((y_b + dy) / np.maximum(y_b, np.float32(12.0)), np.float32(0.05), np.float32(1.0))
    dark_rgb = rgb_base * scale_dark[..., None]
    bright_rgb = rgb_base + dy[..., None]
    return np.clip(np.where((dy < 0.0)[..., None], dark_rgb, bright_rgb), 0.0, 255.0).astype(np.float32)


def compute_local_alpha_dec_padded(B_pad: np.ndarray, hair_abs_pad: np.ndarray | None, has_structure: bool) -> np.ndarray:
    """Zero-mask-tax local r=2 px (5x5 <= 8 px Halo moat!) structure protection weight derived on (H+4, W+4) padded window."""
    if not has_structure:
        return np.zeros((B_pad.shape[0] - 4, B_pad.shape[1] - 4), dtype=np.float32)
    k5 = np.ones((5, 5), dtype=np.uint8)
    raw_span = cv2.dilate(B_pad, k5) - cv2.erode(B_pad, k5)
    span_2d = np.max(raw_span, axis=-1) if raw_span.ndim == 3 else raw_span
    span_b = span_2d[2:-2, 2:-2]
    a_base = np.clip((span_b - np.float32(28.0)) / np.float32(36.0), 0.0, 1.0)
    if hair_abs_pad is not None:
        k3 = np.ones((3, 3), dtype=np.uint8)
        h_max = cv2.dilate(hair_abs_pad, k3)[2:-2, 2:-2]
        a_hair = np.clip((h_max - np.float32(6.0)) / np.float32(10.0), 0.0, 1.0)
        return np.maximum(a_base, a_hair).astype(np.float32)
    return a_base.astype(np.float32)


def clamp_unit_disk_xy_u8(nx_u8: np.ndarray, ny_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Pointwise deterministic projection of (NX, NY) U8 onto the unit disk (0.0 Halo invariant)."""
    nx = (nx_u8.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    ny = (ny_u8.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    r2 = nx * nx + ny * ny
    over = r2 > np.float32(1.0)
    pre_cnt = int(np.count_nonzero(over))
    out_x = nx_u8.copy()
    out_y = ny_u8.copy()
    if pre_cnt > 0:
        inv_r = np.float32(1.0) / np.sqrt(r2[over])
        out_x[over] = np.clip(np.rint((0.5 * (nx[over] * inv_r + 1.0)) * 255.0), 0, 255).astype(np.uint8)
        out_y[over] = np.clip(np.rint((0.5 * (ny[over] * inv_r + 1.0)) * 255.0), 0, 255).astype(np.uint8)
        for _ in range(2):
            nx2 = (out_x.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
            ny2 = (out_y.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
            still = (nx2 * nx2 + ny2 * ny2) > np.float32(1.0)
            if not np.any(still):
                break
            choose_x = np.abs(out_x[still].astype(np.float32) - 127.5) >= np.abs(out_y[still].astype(np.float32) - 127.5)
            ys, xs = np.nonzero(still)
            for idx_p in range(len(ys)):
                yy, xx = ys[idx_p], xs[idx_p]
                if choose_x[idx_p]:
                    v = int(out_x[yy, xx])
                    out_x[yy, xx] = np.uint8(v - 1 if v > 127 else v + 1)
                else:
                    v = int(out_y[yy, xx])
                    out_y[yy, xx] = np.uint8(v - 1 if v > 127 else v + 1)
    return out_x, out_y, pre_cnt


def verify_and_stitch_4macro288(macros: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Verify exact 0.0 across ALL 5 seams on BOTH 32 px [-16,+16) full overlap AND 16 px [-8,+8) physical page Halo."""
    assert len(macros) == 4 and all(m.shape[:2] == (288, 288) for m in macros)
    m00, m10, m01, m11 = macros
    full32_diffs = [
        float(np.max(np.abs(m00[:, 256:288].astype(np.float32) - m10[:, 0:32].astype(np.float32)))),
        float(np.max(np.abs(m01[:, 256:288].astype(np.float32) - m11[:, 0:32].astype(np.float32)))),
        float(np.max(np.abs(m00[256:288, :].astype(np.float32) - m01[0:32, :].astype(np.float32)))),
        float(np.max(np.abs(m10[256:288, :].astype(np.float32) - m11[0:32, :].astype(np.float32)))),
        float(np.max(np.abs(m00[256:288, 256:288].astype(np.float32) - m11[0:32, 0:32].astype(np.float32)))),
    ]
    page16_diffs = [
        float(np.max(np.abs(m00[8:280, 264:280].astype(np.float32) - m10[8:280, 8:24].astype(np.float32)))),
        float(np.max(np.abs(m01[8:280, 264:280].astype(np.float32) - m11[8:280, 8:24].astype(np.float32)))),
        float(np.max(np.abs(m00[264:280, 8:280].astype(np.float32) - m01[8:24, 8:280].astype(np.float32)))),
        float(np.max(np.abs(m10[264:280, 8:280].astype(np.float32) - m11[8:24, 8:280].astype(np.float32)))),
        float(np.max(np.abs(m00[264:280, 264:280].astype(np.float32) - m11[8:24, 8:24].astype(np.float32)))),
    ]
    max32 = max(full32_diffs)
    max16 = max(page16_diffs)
    if max32 != 0.0 or max16 != 0.0:
        raise AssertionError(f"288x288 Halo mismatch: max32={max32}, max16={max16}")
    top = np.concatenate([m00[16:272, 16:272], m10[16:272, 16:272]], axis=1)
    bot = np.concatenate([m01[16:272, 16:272], m11[16:272, 16:272]], axis=1)
    return np.concatenate([top, bot], axis=0), {
        "passed": True,
        "seams_checked": 5,
        "max_page16_halo_abs_diff": max16,
        "max_full32_halo_abs_diff": max32,
    }


class PurifiedMicroPriorV2Context:
    def __init__(self, bundle_path: Path) -> None:
        self.blob = bundle_path.read_bytes()
        self.bundle_sha256 = sha256_bytes(self.blob)
        self.native = MicroPriorV2(self.blob)
        pw_np, gp_np, cf_np, cp_np = unpack_v2_bundle(self.blob)
        self.device = torch.device("cpu")
        self.pw = torch.as_tensor(pw_np, dtype=torch.float64, device=self.device)
        self.gp = torch.as_tensor(gp_np, dtype=torch.float64, device=self.device)
        self.cf = torch.as_tensor(cf_np, dtype=torch.float64, device=self.device)
        self.cp = torch.as_tensor(cp_np, dtype=torch.float64, device=self.device)
        eye21 = torch.eye(21, dtype=torch.float64, device=self.device)
        self.chol_inv = torch.linalg.solve_triangular(self.cf, eye21.expand_as(self.cf), upper=False)

    def compute_global_prior_soft_limits(self, z_bytes: bytes, seed: int, rough_bin: int) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic global soft-winsorization limit & post-clamp RMS from `(z_bytes, seed, rough_bin)` (0.0 Halo, no GSM craters)."""
        ref256 = self.native.eval_grid(
            z_bytes, seed, rough_bin, origin=(0, 0), local0=(-16, -16), width=288, height=288
        )[16:272, 16:272, :7]
        pr_med = np.median(ref256, axis=(0, 1), keepdims=True)
        pr_mad_sig = np.maximum(1.4826 * np.median(np.abs(ref256 - pr_med), axis=(0, 1)), 1e-4).astype(np.float32)
        lim7 = (np.float32(3.2) * pr_mad_sig)[None, None, :]
        clamped = lim7 * np.tanh(ref256 / lim7)
        pr_rms = np.sqrt(np.mean(clamped * clamped, axis=(0, 1)) + np.float32(1e-8)).astype(np.float64)
        return lim7, pr_rms

    def fit_purified_descriptor_79b(self, C9_purified_64: np.ndarray, seed: int) -> bytes:
        """Fit 79B MicroPriorV2 descriptor strictly on the purified stationary-interior 64x64 patch."""
        assert C9_purified_64.shape == (64, 64, 9) and C9_purified_64.dtype == np.uint8
        u0_np, u1_np, u2_np, rb_np = extract_crop_trees({"raw_u8": C9_purified_64}, 0)
        rough_bin = int(rb_np.mean() >= 0.5)
        u0 = torch.as_tensor(u0_np, dtype=torch.float64, device=self.device)
        u1 = torch.as_tensor(u1_np, dtype=torch.float64, device=self.device)
        u2 = torch.as_tensor(u2_np, dtype=torch.float64, device=self.device)
        z_i8 = infer_macroblock_latent_i8(
            torch, u0, u1, u2, rough_bin, self.pw, self.cf, self.gp, self.cp, chol_inv=self.chol_inv
        )
        z_bytes = z_i8.astype(np.int8).tobytes()
        assert len(z_bytes) == 64

        ex_phys = _physical_fields_from_u8(C9_purified_64)  # (64, 64, 7)
        ex_low = cv2.GaussianBlur(ex_phys, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
        ex_hp = ex_phys - ex_low
        ex_med = np.median(ex_hp, axis=(0, 1), keepdims=True)
        ex_sigma = (1.4826 * np.median(np.abs(ex_hp - ex_med), axis=(0, 1))).astype(np.float64)

        _, pr_rms = self.compute_global_prior_soft_limits(z_bytes, seed, rough_bin)
        gains_f16 = np.clip(ex_sigma / np.maximum(pr_rms, 1e-4), 0.0, 16.0).astype("<f2")
        desc = z_bytes + struct.pack("<B", rough_bin) + gains_f16.tobytes()
        assert len(desc) == 79
        return desc


# ---------------------------------------------------------------------------
# 5. `.oegk2b3` 9-Channel Self-Contained Packet Encoder & Zero-Source Decoder
# ---------------------------------------------------------------------------
def _encode_k2b3_hextile_micro_blob(
    C7_ex64: np.ndarray,
    has_env: bool,
    q_env: np.ndarray,
    work_dir: Path,
    tag: str,
) -> bytes:
    ex_f = C7_ex64.astype(np.float32)
    res = soft_winsorize_residual64(
        ex_f - cv2.GaussianBlur(ex_f, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
    )
    q = np.clip(np.rint(res) + np.float32(128.0), 0, 255).astype(np.uint8)
    active_mask = 0x20 if has_env else 0x00
    streams: list[tuple[int, bytes]] = []
    if float(np.std(res[..., 0:3])) >= 1.1:
        active_mask |= 1 << 0
        streams.append(encode_jxl_field(q[..., 0:3], 2.5, False, work_dir, f"{tag}_hxr"))
    for bit_i, (ch_i, dc) in enumerate(((3, 2.0), (4, 2.0), (5, 3.0), (6, 3.0)), start=1):
        if float(np.std(res[..., ch_i])) >= 1.1:
            active_mask |= 1 << bit_i
            streams.append(encode_jxl_field(q[..., ch_i], dc, False, work_dir, f"{tag}_hxc{ch_i}"))
    if has_env:
        streams.append(encode_jxl_field(q_env, 3.0, False, work_dir, f"{tag}_env"))
    return bytes([active_mask]) + pack_compact_streams(streams)


def _decode_k2b3_hextile_micro_blob(
    blob: bytes,
    full_h: int,
    full_w: int,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    if len(blob) < 2:
        raise ValueError("Truncated K2-B3 hextile micro payload")
    active_mask = blob[0]
    if (active_mask & ~0x3F) != 0:
        raise ValueError(f"Invalid reserved bits in K2-B3 hextile mask {active_mask:#x}")
    has_env = bool(active_mask & 0x20)
    exp_cnt = int(bool(active_mask & 1)) + sum(1 for b in range(1, 5) if (active_mask & (1 << b))) + int(has_env)
    streams = unpack_compact_streams(blob[1:], exp_cnt)
    idx = 0
    res64 = np.zeros((64, 64, 7), dtype=np.float32)
    if active_mask & 1:
        m, pl = streams[idx]; idx += 1
        qr = decode_jxl_field(m, pl, 64, 64, 3, work_dir, f"{tag}_hxr").astype(np.float32) - np.float32(128.0)
        res64[..., 0:3] = qr - np.mean(qr, axis=(0, 1), keepdims=True)
    for bit_i, ch_i in enumerate((3, 4, 5, 6), start=1):
        if active_mask & (1 << bit_i):
            m, pl = streams[idx]; idx += 1
            qc = decode_jxl_field(m, pl, 64, 64, 1, work_dir, f"{tag}_hxc{ch_i}").astype(np.float32) - np.float32(128.0)
            res64[..., ch_i] = qc - float(np.mean(qc))
    env_gain = None
    if has_env:
        m, pl = streams[idx]; idx += 1
        eh, ew = max(8, full_h // 16), max(8, full_w // 16)
        q_env = decode_jxl_field(m, pl, eh, ew, 1, work_dir, f"{tag}_env").astype(np.float32)
        env_gain = q_env / np.float32(127.5)
    assert idx == len(streams)
    return res64, env_gain


def encode_k2b3_direct_mode3_packet(C9_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> tuple[bytes, dict]:
    """Encode 512x512 C9 in compact mode=3 Direct-JXL inside `.oegk2b3` (zero 23 B framing penalty vs `.oegjxl`)."""
    H, W, _ = C9_u8.shape
    streams = [encode_jxl_field(C9_u8[..., 0:3], distance, True, work_dir, f"{tag}_drgb", effort=7)]
    for c in range(3, 9):
        streams.append(encode_jxl_field(C9_u8[..., c], distance, False, work_dir, f"{tag}_dc{c}", effort=7))
    base_blob = pack_compact_streams(streams)
    hdr = HEADER_K2B3.pack(MAGIC_K2B3, W, H, 3, 0, SEED_FIXED, len(base_blob), 0, 0, 0)
    body = hdr + base_blob
    full = body + struct.pack("<I", crc32_u32(body))
    ledger = {
        "mode": 3,
        "mode_name": "direct_jxl",
        "total_bytes": len(full),
        "bpp": round(8.0 * len(full) / float(H * W), 6),
        "framing_header_index_crc_bytes": HEADER_K2B3.size + 4,
        "meso_or_direct_base_bytes": len(base_blob),
        "ma_bytes": 0,
        "hairline_bytes": 0,
        "micro_bytes": 0,
    }
    return full, ledger


def encode_k2b3_family_for_material(
    C9_tgt: np.ndarray,
    non_overlap_domains: list[tuple[str, np.ndarray, np.ndarray | None]],
    prior_ctx: PurifiedMicroPriorV2Context,
    work_dir: Path,
    tag: str,
    *,
    direct_router_distance: float = 5.5,
) -> dict:
    """Encode all K2-B3 candidates (`b3_no_micro`, `b3_microprior_v2`, `b3_hextile`, and pure source-only `b3_router`)."""
    assert C9_tgt.shape == (512, 512, 9) and C9_tgt.dtype == np.uint8
    H, W = 512, 512

    # 1. Source-only Meso-Structure Gate (wide meso grooves/seams in Meso-Base)
    core_u8, w_s, has_struct, gate_info = extract_meso_structure_gate(C9_tgt, role="c9", per_channel_norm=False)
    ac_peak = compute_max_periodic_autocorr(C9_tgt, role="c9")

    # 2. Source-only Stationary-Interior Exemplar Purification & 4-Mode Router
    route_info = screen_stationary_exemplar_and_route(
        non_overlap_domains,
        role="c9",
        target_hw=(H, W),
        target_alpha_u8=C9_tgt[..., 8],
        target_ac_peak=ac_peak,
        micro_channels=7,
        target_u8_for_macro_screen=C9_tgt[..., :7],
    )
    route_info["target_ac_peak"] = round(ac_peak, 4)

    # Fallback clean/least-bad patch from non-overlapping quadrants ONLY for fixed diagnostic modes 1 & 2 when router picks mode 3
    if "exemplar_u8" in route_info:
        ex_u8 = route_info["exemplar_u8"]
        ex_rms = float(route_info.get("exemplar_rms", route_info.get("median_hp_rms", 0.0)))
    else:
        best_fb = None
        best_fb_sc = 1e18
        for _, d_arr, _ in non_overlap_domains:
            df = d_arr[..., :7].astype(np.float32)
            dhp = df - _blur_keep_ch(df, 4.0)
            for y0 in range(0, d_arr.shape[0] - 63, 32):
                for x0 in range(0, d_arr.shape[1] - 63, 32):
                    a_sub = d_arr[y0 : y0 + 64, x0 : x0 + 64, 8]
                    hole_pen = 100.0 * float(np.mean(a_sub <= 240))
                    hp_s = dhp[y0 : y0 + 64, x0 : x0 + 64]
                    vc = np.mean(hp_s * hp_s, axis=(0, 1)) + 1e-3
                    kc = float(np.max(np.mean(hp_s ** 4, axis=(0, 1)) / (vc * vc))) + hole_pen
                    if kc < best_fb_sc:
                        best_fb_sc = kc
                        best_fb = (d_arr[y0 : y0 + 64, x0 : x0 + 64].copy(), float(np.sqrt(np.mean(hp_s * hp_s))))
        assert best_fb is not None
        ex_u8, ex_rms = best_fb

    # 3. Encode Two-Tier Meso-Base + Zero-Mask-Tax Sharp Modular Hairline Layer
    c_f = C9_tgt[..., :7].astype(np.float32)
    if not has_struct:
        m64 = cv2.resize(C9_tgt[..., :7], (64, 64), interpolation=cv2.INTER_AREA)
        b_streams = [encode_jxl_field(m64[..., 0:3], 1.8, True, work_dir, f"{tag}_b64r")]
        for c in range(3, 7):
            b_streams.append(encode_jxl_field(m64[..., c], 1.8, False, work_dir, f"{tag}_b64c{c}"))
        base_blob = pack_compact_streams(b_streams)
        hair_blob = b""
        has_hair = False
        hair_stats = {"hairline_pixels": 0, "hairline_frac": 0.0}
    else:
        b_ref = cv2.GaussianBlur(c_f, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
        S_clean = np.clip(np.rint(b_ref + w_s[..., None] * (c_f - b_ref)), 0, 255).astype(np.uint8)
        m256 = cv2.resize(S_clean[..., :5], (256, 256), interpolation=cv2.INTER_AREA)
        m128 = cv2.resize(S_clean[..., 5:7], (128, 128), interpolation=cv2.INTER_AREA)
        s_rgb = encode_jxl_field(m256[..., 0:3], 9.5, True, work_dir, f"{tag}_m256r")
        s_nx = encode_jxl_field(m256[..., 3], 9.5, False, work_dir, f"{tag}_m256x")
        s_ny = encode_jxl_field(m256[..., 4], 9.5, False, work_dir, f"{tag}_m256y")
        s_ao = encode_jxl_field(m128[..., 0], 7.5, False, work_dir, f"{tag}_m128a")
        s_rg = encode_jxl_field(m128[..., 1], 8.5, False, work_dir, f"{tag}_m128g")
        base_blob = pack_compact_streams([s_rgb, s_nx, s_ny, s_ao, s_rg])

        # Reconstruct exact decoded B_paid via the identical global Catmull-Rom operator
        B_paid = _decode_k2b3_meso_base_full(base_blob, True, H, W, work_dir, f"{tag}_bchk")
        y_true = 0.2126 * c_f[..., 0] + 0.7152 * c_f[..., 1] + 0.0722 * c_f[..., 2]
        y_bp = 0.2126 * B_paid[..., 0] + 0.7152 * B_paid[..., 1] + 0.0722 * B_paid[..., 2]
        ry_true = y_true - y_bp

        h_core = detect_thin_hairline_filaments(
            c_f[..., 0:3], B_paid[..., 0:3], True, is_linear_rgb=True, w_struct=w_s, max_frac=0.011
        )
        n_hc = int(np.count_nonzero(h_core))
        if n_hc >= 96:
            has_hair = True
            step_q = np.float32(12.0)
            q_step = np.rint(((h_core > 0).astype(np.float32) * ry_true) / step_q) * step_q
            qy = np.clip(np.float32(128.0) + q_step, 0.0, 255.0).astype(np.uint8)
            # Lossless libjxl Modular (d=0.0) preserves 1-2 px crack filaments sharply without 8x8 VarDCT smearing!
            hm, hpl = encode_jxl_field(qy, 0.0, False, work_dir, f"{tag}_hair")
            hair_blob = pack_compact_streams([(hm, hpl)])
        else:
            has_hair = False
            hair_blob = b""
        hair_stats = {"hairline_pixels": n_hc, "hairline_frac": round(n_hc / float(H * W), 6)}

    # 4. Compact M/A (full-res with dielectric guard on M)
    s_m = encode_jxl_field(C9_tgt[..., 7], 3.0, False, work_dir, f"{tag}_M")
    s_a = encode_jxl_field(C9_tgt[..., 8], 1.5, False, work_dir, f"{tag}_A")
    ma_blob = pack_compact_streams([s_m, s_a])

    # 5. Purified Microtexture Payloads (mode 1: 79B MicroPriorV2, mode 2: Purified Hex-Tile + optional Envelope)
    # Calibrate under-energized channels ONLY when fissure-free exemplar RMS sits significantly below median interior RMS
    ex_cal7 = ex_u8[..., :7].copy()
    med_hp_rms = float(route_info.get("median_hp_rms", ex_rms))
    k9_cal = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    stat_mask_t = cv2.erode((w_s == 0.0).astype(np.uint8), k9_cal, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if ex_rms > 0.0 and med_hp_rms > 0.0 and ex_rms < 0.88 * med_hp_rms and int(np.count_nonzero(stat_mask_t)) >= 256:
        ex_f7 = ex_cal7.astype(np.float32)
        ex_b7 = cv2.GaussianBlur(ex_f7, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
        res_ex7 = soft_winsorize_residual64(ex_f7 - ex_b7)
        hp_t7 = c_f - cv2.GaussianBlur(c_f, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
        for c_i in range(7):
            vt = hp_t7[..., c_i][stat_mask_t]
            med_vt = float(np.median(vt))
            lim_vt = 3.5 * max(1.4826 * float(np.median(np.abs(vt - med_vt))), 1e-3)
            tgt_sd = float(np.std(lim_vt * np.tanh((vt - med_vt) / lim_vt)))
            cur_sd = float(np.std(res_ex7[..., c_i]))
            if cur_sd > 0.35:
                res_ex7[..., c_i] *= np.float32(np.clip(tgt_sd / cur_sd, 1.0, 2.25))
        ex_cal7 = np.clip(np.rint(ex_b7 + res_ex7), 0.0, 255.0).astype(np.uint8)
    ex_for_mp = ex_u8.copy()
    ex_for_mp[..., :7] = ex_cal7

    mp_blob = prior_ctx.fit_purified_descriptor_79b(ex_for_mp, SEED_FIXED)
    has_env, q_env = compute_stationary_envelope_grid(C9_tgt, w_s, ex_rms, micro_channels=7)
    hex_blob = _encode_k2b3_hextile_micro_blob(ex_cal7, has_env, q_env, work_dir, f"{tag}_hex")

    def _pack_mode(mode_id: int, m_name: str, m_blob: bytes) -> tuple[bytes, dict]:
        flags = (0x01 if has_struct else 0x00) | (0x02 if has_hair else 0x00)
        hdr = HEADER_K2B3.pack(
            MAGIC_K2B3, W, H, int(mode_id), int(flags), SEED_FIXED, len(base_blob), len(ma_blob), len(hair_blob), len(m_blob)
        )
        body = hdr + base_blob + ma_blob + hair_blob + m_blob
        full = body + struct.pack("<I", crc32_u32(body))
        ledger = {
            "mode": int(mode_id),
            "mode_name": m_name,
            "total_bytes": len(full),
            "bpp": round(8.0 * len(full) / float(H * W), 6),
            "framing_header_index_crc_bytes": HEADER_K2B3.size + 4,
            "meso_or_direct_base_bytes": len(base_blob),
            "ma_bytes": len(ma_blob),
            "hairline_bytes": len(hair_blob),
            "micro_bytes": len(m_blob),
        }
        assert (
            ledger["framing_header_index_crc_bytes"]
            + ledger["meso_or_direct_base_bytes"]
            + ledger["ma_bytes"]
            + ledger["hairline_bytes"]
            + ledger["micro_bytes"]
            == len(full)
        )
        return full, ledger

    pkt_no_micro, led_no_micro = _pack_mode(0, "no_micro", b"")
    pkt_mp, led_mp = _pack_mode(1, "purified_microprior_v2", mp_blob)
    pkt_hex, led_hex = _pack_mode(2, "purified_hextile", hex_blob)

    rmode = int(route_info["route_mode"])
    direct_ref_pkt, direct_ref_led = encode_k2b3_direct_mode3_packet(C9_tgt, direct_router_distance, work_dir, f"{tag}_dir_rt")
    if rmode == 3:
        pkt_router, led_router = direct_ref_pkt, direct_ref_led
    elif rmode == 0:
        if len(pkt_no_micro) < len(direct_ref_pkt):
            pkt_router, led_router = pkt_no_micro, {**led_no_micro}
        else:
            pkt_router, led_router = direct_ref_pkt, direct_ref_led
            route_info["route_mode"] = 3
            route_info["reason"] = "byte_dominance_fallback_to_direct"
    else:
        if len(pkt_hex) < len(direct_ref_pkt):
            pkt_router, led_router = pkt_hex, {**led_hex}
        else:
            pkt_router, led_router = direct_ref_pkt, direct_ref_led
            route_info["route_mode"] = 3
            route_info["reason"] = "byte_dominance_fallback_to_direct"

    return {
        "gate_info": {**gate_info, **hair_stats, "has_envelope": has_env},
        "route_info": {k: v for k, v in route_info.items() if not isinstance(v, np.ndarray)},
        "packets": {
            "b3_no_micro": (pkt_no_micro, led_no_micro),
            "b3_microprior_v2": (pkt_mp, led_mp),
            "b3_hextile": (pkt_hex, led_hex),
            "b3_router": (pkt_router, led_router),
        },
    }


def _decode_k2b3_meso_base_grids(base_blob: bytes, has_struct: bool, work_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    recs = unpack_compact_streams(base_blob, 5)
    if not has_struct:
        g64 = np.empty((64, 64, 7), dtype=np.uint8)
        g64[..., 0:3] = decode_jxl_field(recs[0][0], recs[0][1], 64, 64, 3, work_dir, f"{tag}_b64r")
        for i, c in enumerate(range(3, 7), start=1):
            g64[..., c] = decode_jxl_field(recs[i][0], recs[i][1], 64, 64, 1, work_dir, f"{tag}_b64c{c}")
        return g64[..., :5], g64[..., 5:7]
    g256 = np.empty((256, 256, 5), dtype=np.uint8)
    g128 = np.empty((128, 128, 2), dtype=np.uint8)
    g256[..., 0:3] = decode_jxl_field(recs[0][0], recs[0][1], 256, 256, 3, work_dir, f"{tag}_m256r")
    g256[..., 3] = decode_jxl_field(recs[1][0], recs[1][1], 256, 256, 1, work_dir, f"{tag}_m256x")
    g256[..., 4] = decode_jxl_field(recs[2][0], recs[2][1], 256, 256, 1, work_dir, f"{tag}_m256y")
    g128[..., 0] = decode_jxl_field(recs[3][0], recs[3][1], 128, 128, 1, work_dir, f"{tag}_m128a")
    g128[..., 1] = decode_jxl_field(recs[4][0], recs[4][1], 128, 128, 1, work_dir, f"{tag}_m128g")
    return g256, g128


def _decode_k2b3_meso_base_full(base_blob: bytes, has_struct: bool, H: int, W: int, work_dir: Path, tag: str) -> np.ndarray:
    g_main, g_aux = _decode_k2b3_meso_base_grids(base_blob, has_struct, work_dir, tag)
    gx = np.arange(W, dtype=np.int32)
    gy = np.arange(H, dtype=np.int32)
    b_main = sample_grid_catmull_rom_global(g_main, H, W, gx, gy)
    b_aux = sample_grid_catmull_rom_global(g_aux, H, W, gx, gy)
    return np.concatenate([b_main, b_aux], axis=-1)


def decode_k2b3_packet_independent(
    pack_bytes: bytes,
    prior_ctx: PurifiedMicroPriorV2Context,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, dict]:
    """Zero-source independent `.oegk2b3` decoder reconstructing 512x512x9 via 4 bounded 288x288 macroblocks."""
    t0 = time.perf_counter()
    if len(pack_bytes) < HEADER_K2B3.size + 4:
        raise ValueError("Packet shorter than K2-B3 header + CRC32")
    body, (crc_stored,) = pack_bytes[:-4], struct.unpack("<I", pack_bytes[-4:])
    if crc32_u32(body) != crc_stored:
        raise ValueError("K2-B3 outer CRC32 mismatch")

    magic, W, H, mode, flags, seed, l_base, l_ma, l_hair, l_micro = HEADER_K2B3.unpack_from(body, 0)
    if magic != MAGIC_K2B3 or (W, H) != (512, 512) or mode not in (0, 1, 2, 3) or (flags & ~0x03) != 0:
        raise ValueError("Invalid K2-B3 header fields")
    if HEADER_K2B3.size + l_base + l_ma + l_hair + l_micro != len(body):
        raise ValueError("K2-B3 section length sum mismatch")

    off = HEADER_K2B3.size
    b_base = body[off : off + l_base]; off += l_base
    b_ma = body[off : off + l_ma]; off += l_ma
    b_hair = body[off : off + l_hair]; off += l_hair
    b_micro = body[off : off + l_micro]

    if mode == 3:
        if flags != 0 or l_ma != 0 or l_hair != 0 or l_micro != 0:
            raise ValueError("Non-zero auxiliary sections in mode=3 Direct-JXL K2-B3 packet")
        recs = unpack_compact_streams(b_base, 7)
        full9 = np.empty((H, W, 9), dtype=np.uint8)
        full9[..., 0:3] = decode_jxl_field(recs[0][0], recs[0][1], H, W, 3, work_dir, f"{tag}_drgb")
        for i, c in enumerate(range(3, 9), start=1):
            full9[..., c] = decode_jxl_field(recs[i][0], recs[i][1], H, W, 1, work_dir, f"{tag}_dc{c}")
        macros = []
        for ox, oy in MACRO_ORIGINS_512:
            gx = np.clip(np.arange(ox - 16, ox + 272, dtype=np.int32), 0, W - 1)
            gy = np.clip(np.arange(oy - 16, oy + 272, dtype=np.int32), 0, H - 1)
            macros.append(full9[gy[:, None], gx[None, :]].copy())
        stitched, halo_audit = verify_and_stitch_4macro288(macros)
        return stitched, {
            "mode": 3,
            "decode_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "halo_audit": halo_audit,
            "unit_disk_clamped_pixels": 0,
        }

    has_struct = bool(flags & 0x01)
    has_hair = bool(flags & 0x02)
    if not has_struct and (has_hair or l_hair != 0):
        raise ValueError("Hairline section present when has_structure=0")
    if has_hair and l_hair == 0:
        raise ValueError("Empty hairline section when has_hair=1")
    if not has_hair and l_hair != 0:
        raise ValueError("Non-empty hairline section when has_hair=0")

    g_main, g_aux = _decode_k2b3_meso_base_grids(b_base, has_struct, work_dir, f"{tag}_base")
    ma_recs = unpack_compact_streams(b_ma, 2)
    M_full = decode_jxl_field(ma_recs[0][0], ma_recs[0][1], H, W, 1, work_dir, f"{tag}_M")
    M_full = np.where(M_full <= 5, np.uint8(0), M_full)
    A_full = decode_jxl_field(ma_recs[1][0], ma_recs[1][1], H, W, 1, work_dir, f"{tag}_A")

    hair_dy_full = None
    if has_hair:
        h_recs = unpack_compact_streams(b_hair, 1)
        qy = decode_jxl_field(h_recs[0][0], h_recs[0][1], H, W, 1, work_dir, f"{tag}_hair").astype(np.float32)
        hair_dy_full = qy - np.float32(128.0)

    mp_lim7 = None
    if mode == 0:
        if l_micro != 0:
            raise ValueError("Non-empty micro section in mode=0")
    elif mode == 1:
        if l_micro != 79:
            raise ValueError(f"Expected 79B MicroPriorV2 payload, got {l_micro}")
        z_bytes = b_micro[:64]
        rough_bin = b_micro[64]
        if rough_bin not in (0, 1):
            raise ValueError("Invalid rough_bin in MicroPriorV2 payload")
        mp_gains = np.frombuffer(b_micro[65:79], dtype="<f2").astype(np.float32)
        if not np.all(np.isfinite(mp_gains)):
            raise ValueError("Non-finite float16 gains in MicroPriorV2 payload")
        mp_lim7, _ = prior_ctx.compute_global_prior_soft_limits(z_bytes, seed, rough_bin)
    elif mode == 2:
        res64, env_grid = _decode_k2b3_hextile_micro_blob(b_micro, H, W, work_dir, f"{tag}_hex")

    # Synthesize strictly inside 4 independent bounded 288x288 macroblocks (local0=(-16,-16), r<=2px <= 8px Halo moat!)
    macros_u8 = []
    clamped_total = 0
    for ox, oy in MACRO_ORIGINS_512:
        gx_pad = np.arange(ox - 18, ox + 274, dtype=np.int32)
        gy_pad = np.arange(oy - 18, oy + 274, dtype=np.int32)
        gx = gx_pad[2:-2]  # (288,)
        gy = gy_pad[2:-2]  # (288,)

        b_pad = np.concatenate([
            sample_grid_catmull_rom_global(g_main, H, W, gx_pad, gy_pad),
            sample_grid_catmull_rom_global(g_aux, H, W, gx_pad, gy_pad),
        ], axis=-1)
        B_win = b_pad[2:-2, 2:-2].copy()  # (288, 288, 7)

        if hair_dy_full is not None:
            ix_p = np.clip(gx_pad, 0, W - 1)
            iy_p = np.clip(gy_pad, 0, H - 1)
            dy_pad = hair_dy_full[iy_p[:, None], ix_p[None, :]]
            dy_win = dy_pad[2:-2, 2:-2]
            alpha_dec = compute_local_alpha_dec_padded(b_pad, np.abs(dy_pad), has_struct)
            B_win[..., 0:3] = apply_proportional_luma_hairline(B_win[..., 0:3], dy_win)
            # Pointwise dark-crevice AO coupling restores sharp ambient occlusion inside hairline cracks (0.0 Halo!)
            ao_scale = np.where(
                dy_win < np.float32(-8.0),
                np.clip(np.float32(1.0) + np.float32(1.25) * dy_win / np.float32(255.0), np.float32(0.35), np.float32(1.0)),
                np.float32(1.0),
            )
            B_win[..., 5] = B_win[..., 5] * ao_scale
        else:
            alpha_dec = compute_local_alpha_dec_padded(b_pad, None, has_struct)

        w_micro = (np.float32(1.0) - alpha_dec)[..., None]
        if mode == 0:
            Y7 = np.clip(B_win + eval_global_tpdf_dither(seed, gx, gy, 7), 0.0, 255.0)
        elif mode == 1:
            assert mp_lim7 is not None
            g9 = prior_ctx.native.eval_grid(z_bytes, seed, rough_bin, origin=(ox, oy), local0=(-16, -16), width=288, height=288)
            g7_clamped = mp_lim7 * np.tanh(g9[..., :7] / mp_lim7)
            d_phys = g7_clamped * mp_gains[None, None, :]
            Y_raw = phys7_to_b7_u8_float(b7_u8_float_to_phys7(B_win) + d_phys)
            Y7 = B_win + w_micro * (Y_raw - B_win)
        else:
            d_u8 = eval_hextile_global_coords(res64, seed, gx, gy)
            if env_grid is not None:
                env_win = sample_grid_bilinear_global(env_grid, H, W, gx, gy)[..., None]
                d_u8 = d_u8 * env_win
            zero_chs = np.max(np.abs(res64), axis=(0, 1)) == 0.0
            if np.any(zero_chs):
                tpdf7 = eval_global_tpdf_dither(seed, gx, gy, 7)
                d_u8[..., zero_chs] = tpdf7[..., zero_chs]
            Y7 = np.clip(B_win + w_micro * d_u8, 0.0, 255.0)

        m_out = np.empty((288, 288, 9), dtype=np.uint8)
        m_out[..., :7] = np.clip(np.rint(Y7), 0, 255).astype(np.uint8)
        m_out[..., 3], m_out[..., 4], n_cl = clamp_unit_disk_xy_u8(m_out[..., 3], m_out[..., 4])
        clamped_total += n_cl
        ix = np.clip(gx, 0, W - 1)
        iy = np.clip(gy, 0, H - 1)
        m_out[..., 7] = M_full[iy[:, None], ix[None, :]]
        m_out[..., 8] = A_full[iy[:, None], ix[None, :]]
        macros_u8.append(m_out)

    stitched, halo_audit = verify_and_stitch_4macro288(macros_u8)
    return stitched, {
        "mode": int(mode),
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "halo_audit": halo_audit,
        "unit_disk_clamped_pixels": clamped_total,
    }


# ---------------------------------------------------------------------------
# 6. `.oegbs3` Arbitrary-(H, W) Live Source-Slot Codec & `.oegidx` Scene Index
# ---------------------------------------------------------------------------
def _slot_role_string(role_code: int) -> str:
    if role_code == ROLE_BC:
        return "bc"
    if role_code == ROLE_NM:
        return "nm"
    if role_code == ROLE_MR_RGB:
        return "mr_rgb"
    return "mr_scalar"


def _slot_primary_channel_count(role_code: int) -> int:
    if role_code in (ROLE_BC, ROLE_MR_RGB):
        return 3
    if role_code in (ROLE_NM, ROLE_MR_ORM):
        return 2
    if role_code == ROLE_MR_GREY:
        return 1
    raise ValueError(f"Unknown role_code={role_code}")


def _slot_meso_dims(H: int, W: int, has_struct: bool) -> tuple[int, int]:
    if not has_struct:
        mh = min(H, max(64, min(512, H // 8)))
        mw = min(W, max(64, min(512, W // 8)))
    else:
        # True 1/2 resolution up to 2048^2 on 4K structured maps so wide mortar/stone geometry is never 4x crushed!
        mh = min(H, max(128, min(2048, H // 2)))
        mw = min(W, max(128, min(2048, W // 2)))
    return int(mh), int(mw)


def encode_bs3_direct_slot_packet(
    primary_u8: np.ndarray,
    aux_u8: np.ndarray | None,
    role_code: int,
    d_direct: float,
    work_dir: Path,
    tag: str,
    *,
    effort: int = 7,
) -> tuple[bytes, dict]:
    """Encode a live Bistro source slot (`bc`, `nm`, or `mr`) in `mode=3` Direct-JXL inside `.oegbs3`."""
    H, W = primary_u8.shape[:2]
    p_ch = _slot_primary_channel_count(role_code)
    has_aux = aux_u8 is not None
    streams: list[tuple[int, bytes]] = []
    if role_code in (ROLE_BC, ROLE_MR_RGB):
        streams.append(encode_jxl_field(primary_u8, d_direct, True, work_dir, f"{tag}_p3", effort=effort))
    elif role_code == ROLE_MR_GREY:
        streams.append(encode_jxl_field(primary_u8[..., 0], d_direct, True, work_dir, f"{tag}_p1", effort=effort))
    else:
        assert primary_u8.shape[2] == p_ch
        for c in range(p_ch):
            streams.append(encode_jxl_field(primary_u8[..., c], d_direct, False, work_dir, f"{tag}_pc{c}", effort=effort))
    base_blob = pack_compact_streams(streams)

    aux_blob = b""
    if has_aux:
        d_aux = max(1.5, 0.55 * d_direct) if role_code == ROLE_BC else d_direct
        am, apl = encode_jxl_field(aux_u8, d_aux, False, work_dir, f"{tag}_aux", effort=effort)
        aux_blob = pack_compact_streams([(am, apl)])

    flags = 0x04 if has_aux else 0x00
    hdr = HEADER_BS3.pack(MAGIC_BS3, W, H, int(role_code), 3, flags, 0, SEED_FIXED, len(base_blob), len(aux_blob), 0)
    body = hdr + base_blob + aux_blob
    full = body + struct.pack("<I", crc32_u32(body))
    return full, {
        "mode": 3,
        "mode_name": "direct_jxl",
        "reason": "direct_jxl_baseline",
        "total_bytes": len(full),
        "framing_bytes": HEADER_BS3.size + 4,
        "base_or_meso_bytes": len(base_blob),
        "aux_and_hairline_bytes": len(aux_blob),
        "micro_bytes": 0,
    }


def encode_bs3_multimodal_slot_packet(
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
    direct_packet_precomputed: tuple[bytes, dict] | None = None,
) -> tuple[bytes, dict]:
    """Encode an arbitrary-(H, W) live Bistro source slot via UV-safe multimodal router + meso-fidelity & byte guards."""
    H, W = primary_u8.shape[:2]
    p_ch = _slot_primary_channel_count(role_code)
    assert primary_u8.shape == (H, W, p_ch) and primary_u8.dtype == np.uint8

    if direct_packet_precomputed is not None:
        dir_pkt, dir_led = direct_packet_precomputed
    else:
        dir_pkt, dir_led = encode_bs3_direct_slot_packet(primary_u8, aux_u8, role_code, d_direct, work_dir, f"{tag}_dir")

    if int(primary_u8.max() - primary_u8.min()) == 0 and (aux_u8 is None or int(aux_u8.max() - aux_u8.min()) == 0):
        return dir_pkt, {**dir_led, "reason": "exact_constant_slot"}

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

    synth_aux_in_micro = aux_u8 is not None and role_code != ROLE_BC and int(aux_u8.max() - aux_u8.min()) > 0
    full_ch_u8 = np.concatenate([primary_u8, aux_u8[..., None]], axis=-1) if synth_aux_in_micro else primary_u8
    m_ch = full_ch_u8.shape[2]

    role_str = _slot_role_string(role_code)
    core_u8, w_s, has_struct, gate_info = extract_meso_structure_gate(full_ch_u8, role=role_str)

    # Phase-locked 3D normal maps with macro/meso structure (`ROLE_NM & has_struct`) cannot substitute deterministic
    # stone/moulding normal bevels with random-phase Hex-Tiling without degrading grazing specular shading!
    if role_code == ROLE_NM and has_struct and min(H, W) >= 1024:
        return dir_pkt, {
            **dir_led,
            "reason": "phase_locked_structured_normal_relief",
            "gate_info": gate_info,
        }

    ac_peak = compute_max_periodic_autocorr(primary_u8, role=role_str)
    route_info = screen_stationary_exemplar_and_route(
        [("self", full_ch_u8, eff_alpha)],
        role=role_str,
        target_hw=(H, W),
        target_alpha_u8=eff_alpha,
        target_ac_peak=ac_peak,
        micro_channels=m_ch,
        target_u8_for_macro_screen=primary_u8,
    )
    rmode = int(route_info["route_mode"])
    if rmode == 3:
        return dir_pkt, {**dir_led, "reason": route_info["reason"], "gate_info": gate_info}

    # Build Pore-Stripped Meso-Base
    f_all = full_ch_u8.astype(np.float32)
    mh, mw = _slot_meso_dims(H, W, has_struct)
    if not has_struct:
        m_sub = _resize_keep_ch(full_ch_u8, (mw, mh), interpolation=cv2.INTER_AREA)
        d_use = d_stat
        S_clean = full_ch_u8
    else:
        b_ref = _blur_keep_ch(f_all, 4.0)
        S_clean = np.clip(np.rint(b_ref + w_s[..., None] * (f_all - b_ref)), 0, 255).astype(np.uint8)
        m_sub = _resize_keep_ch(S_clean, (mw, mh), interpolation=cv2.INTER_AREA)
        d_use = d_meso

    b_streams: list[tuple[int, bytes]] = []
    if role_code in (ROLE_BC, ROLE_MR_RGB):
        b_streams.append(encode_jxl_field(m_sub[..., 0:3], d_use, True, work_dir, f"{tag}_mb3", effort=7))
        if synth_aux_in_micro:
            b_streams.append(encode_jxl_field(m_sub[..., 3], d_use, False, work_dir, f"{tag}_mba", effort=7))
    elif role_code == ROLE_MR_GREY:
        b_streams.append(encode_jxl_field(m_sub[..., 0], d_use, True, work_dir, f"{tag}_mb1", effort=7))
        if synth_aux_in_micro:
            b_streams.append(encode_jxl_field(m_sub[..., 1], d_use, False, work_dir, f"{tag}_mba", effort=7))
    else:
        for c in range(m_ch):
            b_streams.append(encode_jxl_field(m_sub[..., c], d_use, False, work_dir, f"{tag}_mbc{c}", effort=7))
    base_blob = pack_compact_streams(b_streams)

    # Source-only Meso-Fidelity Check on representative top-left 512x512 crop: reject if deterministic sigma=3
    # meso structure (e.g. 4K spalled brick craters missed by Z>=3.2) suffers excessive low-band erasure!
    B_grid_dec = _decode_bs3_meso_grid(base_blob, role_code, synth_aux_in_micro, mh, mw, work_dir, f"{tag}_mbchk")
    ch_chk = min(H, 512)
    cw_chk = min(W, 512)
    B_chk = sample_grid_catmull_rom_global(
        B_grid_dec, H, W, np.arange(cw_chk, dtype=np.int32), np.arange(ch_chk, dtype=np.int32)
    )[..., :p_ch]
    src_low_chk = _blur_keep_ch(primary_u8[:ch_chk, :cw_chk].astype(np.float32), 3.0)
    rec_low_chk = _blur_keep_ch(B_chk, 3.0)
    meso_p95_err = float(np.percentile(np.abs(src_low_chk - rec_low_chk), 95.0))
    meso_lim = 5.5 if role_code == ROLE_NM else 9.0
    if not has_struct and meso_p95_err > meso_lim:
        return dir_pkt, {
            **dir_led,
            "reason": f"meso_fidelity_guard(p95={meso_p95_err:.2f}>{meso_lim})",
            "gate_info": gate_info,
        }

    has_aux = aux_u8 is not None
    sep_aux_streams: list[tuple[int, bytes]] = []
    if has_aux and not synth_aux_in_micro:
        sep_aux_streams.append(encode_jxl_field(aux_u8, max(1.5, 0.55 * d_direct), False, work_dir, f"{tag}_saux", effort=7))

    has_hair = False
    hair_streams: list[tuple[int, bytes]] = []
    if has_struct and (mh < H or mw < W):
        B_paid = sample_grid_catmull_rom_global(B_grid_dec, H, W, np.arange(W, dtype=np.int32), np.arange(H, dtype=np.int32))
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
        max_hc = int(0.020 * H * W)
        if int(np.count_nonzero(h_core)) > max_hc:
            fi = np.flatnonzero(h_core)
            ord_i = np.lexsort((fi, -r_abs.ravel()[fi]))
            h_core[:] = 0
            h_core.ravel()[fi[ord_i[:max_hc]]] = 1
        if int(np.count_nonzero(h_core)) >= max(128, int(0.0003 * H * W)):
            has_hair = True
            w_h = cv2.GaussianBlur(h_core.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT_101)
            w_h = np.clip(w_h * np.float32(1.8), 0.0, 1.0)
            w_h[h_core > 0] = 1.0
            for ri, r_ch in enumerate(r_list):
                qh = np.clip(np.rint(128.0 + w_h * r_ch), 0, 255).astype(np.uint8)
                hair_streams.append(encode_jxl_field(qh, d_hair, True, work_dir, f"{tag}_hr{ri}", effort=7))

    aux_hair_blob = pack_compact_streams(sep_aux_streams + hair_streams) if (sep_aux_streams or hair_streams) else b""

    micro_blob = b""
    if rmode == 2:
        ex_u8 = route_info["exemplar_u8"]
        ex_rms = float(route_info["exemplar_rms"])
        has_env, q_env = compute_stationary_envelope_grid(full_ch_u8, w_s, ex_rms, micro_channels=m_ch)
        ex_f = ex_u8.astype(np.float32)
        res = soft_winsorize_residual64(ex_f - _blur_keep_ch(ex_f, 4.0))
        q_ex = np.clip(np.rint(res) + np.float32(128.0), 0, 255).astype(np.uint8)
        m_streams: list[tuple[int, bytes]] = []
        act_bits = 0x40 if has_env else 0x00
        if role_code in (ROLE_BC, ROLE_MR_RGB):
            if float(np.std(res[..., 0:3])) >= 1.1:
                act_bits |= 1 << 0
                m_streams.append(encode_jxl_field(q_ex[..., 0:3], 2.5, False, work_dir, f"{tag}_mx3", effort=7))
            if synth_aux_in_micro and float(np.std(res[..., 3])) >= 1.1:
                act_bits |= 1 << 1
                m_streams.append(encode_jxl_field(q_ex[..., 3], 3.0, False, work_dir, f"{tag}_mxa", effort=7))
        else:
            for c in range(m_ch):
                if float(np.std(res[..., c])) >= 1.1:
                    act_bits |= 1 << c
                    dc = 2.0 if (role_code == ROLE_NM and c < 2) else 3.0
                    m_streams.append(encode_jxl_field(q_ex[..., c], dc, False, work_dir, f"{tag}_mxc{c}", effort=7))
        if has_env:
            m_streams.append(encode_jxl_field(q_env, 3.0, False, work_dir, f"{tag}_menv", effort=7))
        micro_blob = bytes([act_bits]) + pack_compact_streams(m_streams)

    flags = (
        (0x01 if has_struct else 0x00)
        | (0x02 if has_hair else 0x00)
        | (0x04 if has_aux else 0x00)
        | (0x08 if synth_aux_in_micro else 0x00)
    )
    hdr = HEADER_BS3.pack(
        MAGIC_BS3, W, H, int(role_code), int(rmode), int(flags), 0, SEED_FIXED, len(base_blob), len(aux_hair_blob), len(micro_blob)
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
        "framing_bytes": HEADER_BS3.size + 4,
        "base_or_meso_bytes": len(base_blob),
        "aux_and_hairline_bytes": len(aux_hair_blob),
        "micro_bytes": len(micro_blob),
        "savings_vs_same_tier_direct_bytes": len(dir_pkt) - len(mm_pkt),
        "gate_info": gate_info,
        "meso_p95_err": round(meso_p95_err, 3),
        "exemplar_origin": route_info.get("exemplar_origin"),
        "best_defect_score": route_info.get("best_defect_score"),
    }


def _decode_bs3_meso_grid(
    base_blob: bytes,
    role_code: int,
    synth_aux_in_micro: bool,
    mh: int,
    mw: int,
    work_dir: Path,
    tag: str,
) -> np.ndarray:
    p_ch = _slot_primary_channel_count(role_code)
    m_ch = p_ch + int(synth_aux_in_micro)
    if role_code in (ROLE_BC, ROLE_MR_RGB):
        exp_n = 1 + int(synth_aux_in_micro)
        recs = unpack_compact_streams(base_blob, exp_n)
        out = np.empty((mh, mw, m_ch), dtype=np.uint8)
        out[..., 0:3] = decode_jxl_field(recs[0][0], recs[0][1], mh, mw, 3, work_dir, f"{tag}_mb3")
        if synth_aux_in_micro:
            out[..., 3] = decode_jxl_field(recs[1][0], recs[1][1], mh, mw, 1, work_dir, f"{tag}_mba")
        return out
    recs = unpack_compact_streams(base_blob, m_ch)
    out = np.empty((mh, mw, m_ch), dtype=np.uint8)
    for c in range(m_ch):
        out[..., c] = decode_jxl_field(recs[c][0], recs[c][1], mh, mw, 1, work_dir, f"{tag}_mbc{c}")
    return out


class DecodedBs3SlotContext:
    """Zero-source decoded `.oegbs3` slot context supporting both arbitrary-(H, W) crops and bounded 288x288 Halo evaluation."""

    def __init__(self, pkt: bytes, work_dir: Path, tag: str) -> None:
        if len(pkt) < HEADER_BS3.size + 4:
            raise ValueError("Truncated .oegbs3 packet")
        body, (crc_s,) = pkt[:-4], struct.unpack("<I", pkt[-4:])
        if crc32_u32(body) != crc_s:
            raise ValueError(".oegbs3 outer CRC32 mismatch")
        magic, W, H, role_code, mode, flags, rsv, seed, l_base, l_ah, l_mic = HEADER_BS3.unpack_from(body, 0)
        if (
            magic != MAGIC_BS3
            or W <= 0
            or H <= 0
            or W > MAX_BS3_DIM
            or H > MAX_BS3_DIM
            or int(W) * int(H) > MAX_BS3_PIXELS
            or role_code not in (ROLE_BC, ROLE_NM, ROLE_MR_GREY, ROLE_MR_RGB, ROLE_MR_ORM)
            or mode not in (0, 2, 3)
            or rsv != 0
            or (flags & ~0x0F) != 0
        ):
            raise ValueError("Invalid .oegbs3 header")
        if HEADER_BS3.size + l_base + l_ah + l_mic != len(body):
            raise ValueError(".oegbs3 section length mismatch")

        self.W, self.H = int(W), int(H)
        self.role_code = int(role_code)
        self.mode = int(mode)
        self.flags = int(flags)
        self.seed = int(seed)
        self.p_ch = _slot_primary_channel_count(self.role_code)
        self.has_struct = bool(flags & 0x01)
        self.has_hair = bool(flags & 0x02)
        self.has_aux = bool(flags & 0x04)
        self.synth_aux = bool(flags & 0x08)

        off = HEADER_BS3.size
        b_base = body[off : off + l_base]; off += l_base
        b_ah = body[off : off + l_ah]; off += l_ah
        b_mic = body[off : off + l_mic]

        self.direct_primary: np.ndarray | None = None
        self.sep_aux: np.ndarray | None = None
        self.meso_grid: np.ndarray | None = None
        self.hair_fields: list[np.ndarray] = []
        self.res64: np.ndarray | None = None
        self.env_grid: np.ndarray | None = None

        if self.mode == 3:
            if (flags & ~0x04) != 0 or l_mic != 0 or (not self.has_aux and l_ah != 0):
                raise ValueError("Invalid flags/sections in mode=3 .oegbs3 packet")
            if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                recs = unpack_compact_streams(b_base, 1)
                self.direct_primary = decode_jxl_field(recs[0][0], recs[0][1], H, W, 3, work_dir, f"{tag}_dp3")
            else:
                recs = unpack_compact_streams(b_base, self.p_ch)
                self.direct_primary = np.stack(
                    [decode_jxl_field(recs[c][0], recs[c][1], H, W, 1, work_dir, f"{tag}_dpc{c}") for c in range(self.p_ch)],
                    axis=-1,
                )
            if self.has_aux:
                arecs = unpack_compact_streams(b_ah, 1)
                self.sep_aux = decode_jxl_field(arecs[0][0], arecs[0][1], H, W, 1, work_dir, f"{tag}_daux")
            return

        if self.synth_aux and (not self.has_aux or self.role_code == ROLE_BC):
            raise ValueError("Invalid synth_aux flag in .oegbs3")
        if not self.has_struct and self.has_hair:
            raise ValueError("Hairline flag set without has_struct in .oegbs3")

        mh, mw = _slot_meso_dims(H, W, self.has_struct)
        self.meso_grid = _decode_bs3_meso_grid(b_base, self.role_code, self.synth_aux, mh, mw, work_dir, f"{tag}_mg")

        n_sep_aux = 1 if (self.has_aux and not self.synth_aux) else 0
        n_hair = (2 if self.role_code in (ROLE_NM, ROLE_MR_ORM) else 1) if self.has_hair else 0
        if n_sep_aux + n_hair == 0:
            if l_ah != 0:
                raise ValueError("Unexpected non-empty aux/hairline section in .oegbs3")
        else:
            ah_recs = unpack_compact_streams(b_ah, n_sep_aux + n_hair)
            pos = 0
            if n_sep_aux:
                self.sep_aux = decode_jxl_field(ah_recs[pos][0], ah_recs[pos][1], H, W, 1, work_dir, f"{tag}_saux")
                pos += 1
            for hi in range(n_hair):
                qh = decode_jxl_field(ah_recs[pos][0], ah_recs[pos][1], H, W, 1, work_dir, f"{tag}_hr{hi}").astype(np.float32)
                self.hair_fields.append(qh - np.float32(128.0))
                pos += 1

        m_ch = self.p_ch + int(self.synth_aux)
        if self.mode == 0:
            if l_mic != 0:
                raise ValueError("Non-empty micro section in mode=0 .oegbs3")
        else:
            if len(b_mic) < 2:
                raise ValueError("Truncated micro section in mode=2 .oegbs3")
            act = b_mic[0]
            has_env = bool(act & 0x40)
            if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                valid_bits = 0x41 | (0x02 if self.synth_aux else 0x00)
                if (act & ~valid_bits) != 0:
                    raise ValueError("Invalid micro active bits for RGB slot")
                exp_m = int(bool(act & 1)) + int(bool(act & 2)) + int(has_env)
                mrecs = unpack_compact_streams(b_mic[1:], exp_m)
                mi = 0
                self.res64 = np.zeros((64, 64, m_ch), dtype=np.float32)
                if act & 1:
                    qr = decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 3, work_dir, f"{tag}_mx3").astype(np.float32) - np.float32(128.0)
                    self.res64[..., 0:3] = qr - np.mean(qr, axis=(0, 1), keepdims=True)
                    mi += 1
                if act & 2:
                    qa = decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 1, work_dir, f"{tag}_mxa").astype(np.float32) - np.float32(128.0)
                    self.res64[..., 3] = qa - float(np.mean(qa))
                    mi += 1
            else:
                valid_bits = 0x40 | ((1 << m_ch) - 1)
                if (act & ~valid_bits) != 0:
                    raise ValueError("Invalid micro active bits for scalar/normal slot")
                exp_m = sum(1 for c in range(m_ch) if (act & (1 << c))) + int(has_env)
                mrecs = unpack_compact_streams(b_mic[1:], exp_m)
                mi = 0
                self.res64 = np.zeros((64, 64, m_ch), dtype=np.float32)
                for c in range(m_ch):
                    if act & (1 << c):
                        qc = decode_jxl_field(mrecs[mi][0], mrecs[mi][1], 64, 64, 1, work_dir, f"{tag}_mxc{c}").astype(np.float32) - np.float32(128.0)
                        self.res64[..., c] = qc - float(np.mean(qc))
                        mi += 1
            if has_env:
                eh, ew = max(8, H // 16), max(8, W // 16)
                qe = decode_jxl_field(mrecs[mi][0], mrecs[mi][1], eh, ew, 1, work_dir, f"{tag}_menv").astype(np.float32)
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
        b_pad = sample_grid_catmull_rom_global(self.meso_grid, self.H, self.W, gx_pad, gy_pad)
        B_win = b_pad[2:-2, 2:-2].copy()

        if self.has_hair:
            ix_p = np.clip(gx_pad, 0, self.W - 1)
            iy_p = np.clip(gy_pad, 0, self.H - 1)
            if len(self.hair_fields) == 1:
                h_pad = self.hair_fields[0][iy_p[:, None], ix_p[None, :]]
                alpha_dec = compute_local_alpha_dec_padded(b_pad, np.abs(h_pad), self.has_struct)
                if self.role_code in (ROLE_BC, ROLE_MR_RGB):
                    B_win[..., 0:3] = apply_proportional_luma_hairline(B_win[..., 0:3], h_pad[2:-2, 2:-2])
                else:
                    B_win[..., 0] = np.clip(B_win[..., 0] + h_pad[2:-2, 2:-2], 0.0, 255.0)
            else:
                hx_pad = self.hair_fields[0][iy_p[:, None], ix_p[None, :]]
                hy_pad = self.hair_fields[1][iy_p[:, None], ix_p[None, :]]
                alpha_dec = compute_local_alpha_dec_padded(b_pad, np.maximum(np.abs(hx_pad), np.abs(hy_pad)), self.has_struct)
                B_win[..., 0] = np.clip(B_win[..., 0] + hx_pad[2:-2, 2:-2], 0.0, 255.0)
                B_win[..., 1] = np.clip(B_win[..., 1] + hy_pad[2:-2, 2:-2], 0.0, 255.0)
        else:
            alpha_dec = compute_local_alpha_dec_padded(b_pad, None, self.has_struct)

        if self.mode == 2:
            assert self.res64 is not None
            d_u8 = eval_hextile_global_coords(self.res64, self.seed, gx, gy)
            if self.env_grid is not None:
                d_u8 = d_u8 * sample_grid_bilinear_global(self.env_grid, self.H, self.W, gx, gy)[..., None]
            zero_chs = np.max(np.abs(self.res64), axis=(0, 1)) == 0.0
            if np.any(zero_chs):
                tpdf_c = eval_global_tpdf_dither(self.seed, gx, gy, B_win.shape[2])
                d_u8[..., zero_chs] = tpdf_c[..., zero_chs]
            Y = np.clip(B_win + (np.float32(1.0) - alpha_dec)[..., None] * d_u8, 0.0, 255.0)
        else:
            Y = np.clip(B_win + eval_global_tpdf_dither(self.seed, gx, gy, B_win.shape[2]), 0.0, 255.0)

        q_out = np.clip(np.rint(Y), 0, 255).astype(np.uint8)
        if self.role_code == ROLE_NM:
            q_out[..., 0], q_out[..., 1], _ = clamp_unit_disk_xy_u8(q_out[..., 0], q_out[..., 1])

        p_out = q_out[..., : self.p_ch].copy()
        if self.synth_aux:
            a_out = q_out[..., self.p_ch].copy()
        elif self.sep_aux is not None:
            a_out = self.sep_aux[iy[:, None], ix[None, :]].copy()
        else:
            a_out = None
        return p_out, a_out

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


def pack_bistro_slot_index(entries: list[tuple[int, int, int, int]]) -> bytes:
    """Pack explicit `(im_id, offset_u64, length_u32, crc32_u32)` whole-scene slot directory with outer CRC32."""
    s_ent = sorted(entries, key=lambda x: x[0])
    buf = bytearray(HEADER_BIDX.pack(MAGIC_BIDX, 1, len(s_ent)))
    for im_id, off, ln, crc in s_ent:
        buf.extend(ENTRY_BIDX.pack(int(im_id), int(off), int(ln), int(crc)))
    raw = bytes(buf)
    return raw + struct.pack("<I", crc32_u32(raw))


def unpack_bistro_slot_index(blob: bytes) -> list[dict]:
    if len(blob) < HEADER_BIDX.size + 4:
        raise ValueError("Truncated .oegidx slot index")
    raw, (crc_s,) = blob[:-4], struct.unpack("<I", blob[-4:])
    if crc32_u32(raw) != crc_s:
        raise ValueError(".oegidx outer CRC32 mismatch")
    magic, ver, cnt = HEADER_BIDX.unpack_from(raw, 0)
    if magic != MAGIC_BIDX or ver != 1 or HEADER_BIDX.size + cnt * ENTRY_BIDX.size != len(raw):
        raise ValueError("Invalid .oegidx header or entry length")
    out = []
    pos = HEADER_BIDX.size
    prev_id = -1
    for _ in range(cnt):
        im_id, off, ln, crc = ENTRY_BIDX.unpack_from(raw, pos)
        pos += ENTRY_BIDX.size
        if im_id <= prev_id or ln == 0:
            raise ValueError("Non-increasing im_id or zero-length packet in .oegidx")
        prev_id = im_id
        out.append({"im_id": im_id, "offset": off, "length": ln, "crc32": crc})
    return out
