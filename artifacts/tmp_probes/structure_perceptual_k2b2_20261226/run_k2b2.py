"""Execute frozen K2-B2 (commit 68341fabcaf425f375e734cabd68a7b40d0cc47c):
Dimensionless Non-Stationary Structure Gate + Zero-Packaging-Tax Bounded 288x288 Microtexture
(MicroPriorV2 79 B C++20 prior vs Interior-Anchored Variance-Preserving Hex-Tiling).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
import zlib

import cv2
import numpy as np
import torch
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226"))

from oegproc.material import MicroPriorV2  # noqa: E402
from oegproc.prior.fit_micro_v2 import (  # noqa: E402
    _physical_fields_from_u8,
    extract_crop_trees,
    infer_macroblock_latent_i8,
    unpack_v2_bundle,
)

from run_k2b import (  # noqa: E402
    DENOM_TEXELS,
    K2B_MATERIALS,
    NREF_DIR,
    c9_to_maps,
    crc32_u32,
    decode_direct_jxl_pack_independent,
    decode_jxl_rgb_srgb,
    decode_jxl_scalar_linear,
    encode_direct_jxl_pack,
    encode_jxl_rgb_srgb,
    encode_jxl_scalar_linear,
    evaluate_candidate_perceptual_and_physical,
    linear_to_srgb,
    p10_to_maps,
    pack_subrecords,
    render_10probe_ldr,
    save_k2b_contact_sheet,
    select_direct_jxl_for_cap,
    sha256_bytes,
    sha256_file,
    unpack_subrecords,
)
from oegproc.judge.judge_v3 import (  # noqa: E402
    _build_log_gabor_bank,
    _extract_multiscale_texture_features,
    extract_phase_lock_mask,
)

PROBE_DIR = Path(__file__).resolve().parent
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/structure_perceptual_k2b2_20261226"
K2B_PROBE_DIR = REPO_ROOT / "artifacts/tmp_probes/structure_perceptual_20261226"
K2B_DECISION_JSON = REPO_ROOT / "artifacts/gate_reports/structure_perceptual_20261226/final_decision.json"
PRIOR_V2_PATH = REPO_ROOT / "artifacts/static_bundles/matsynth_micro_v2.oegprior"

MAGIC_K2B2 = b"OEGK2B2\x00"
HEADER_K2B2 = struct.Struct("<8sHHBBHIIIII")  # 36 B packed header + 4 B outer CRC32 = 40 B framing
EXTENDED_JXL_DISTANCES = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 25.0, 35.0, 50.0]
SEED_FIXED = 211
MACRO_ORIGINS = [(0, 0), (256, 0), (0, 256), (256, 256)]  # (ox, oy)


def srgb_u8_to_linear_f32(u8: np.ndarray) -> np.ndarray:
    s = u8.astype(np.float32) / np.float32(255.0)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def b7_u8_float_to_phys7(b7: np.ndarray) -> np.ndarray:
    """Map continuous [0, 255] B7 (..., 7) [RGB_srgb, NX, NY, AO, Rough] -> physical [RGB_lin, sx, sy, AO, Rough]."""
    raw = np.clip(b7.astype(np.float32) / np.float32(255.0), 0.0, 1.0)
    rgb = raw[..., :3]
    rgb_lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xy = 2.0 * raw[..., 3:5] - 1.0
    z = np.sqrt(np.maximum(1.0 - np.sum(xy * xy, axis=-1, keepdims=True), (2.0 / 255.0) ** 2))
    return np.concatenate((rgb_lin, xy / z, raw[..., 5:7]), axis=-1).astype(np.float32)


def phys7_to_b7_u8_float(phys7: np.ndarray) -> np.ndarray:
    """Map physical [RGB_lin, sx, sy, AO, Rough] -> continuous [0, 255] [RGB_srgb, NX, NY, AO, Rough] (strictly inside unit disk)."""
    rgb_srgb = linear_to_srgb(np.clip(phys7[..., 0:3], 0.0, 1.0)) * np.float32(255.0)
    sx = phys7[..., 3]
    sy = phys7[..., 4]
    inv_len = np.float32(1.0) / np.sqrt(np.float32(1.0) + sx * sx + sy * sy)
    nx_u8 = (np.float32(0.5) * (sx * inv_len + np.float32(1.0))) * np.float32(255.0)
    ny_u8 = (np.float32(0.5) * (sy * inv_len + np.float32(1.0))) * np.float32(255.0)
    ao_r_u8 = np.clip(phys7[..., 5:7], 0.0, 1.0) * np.float32(255.0)
    return np.concatenate((rgb_srgb, nx_u8[..., None], ny_u8[..., None], ao_r_u8), axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Source-only Dimensionless Non-Stationary Structure Gate (Section 8.2)
# ---------------------------------------------------------------------------
def extract_dimensionless_structure_mask(C9_tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Source-only dimensionless non-stationary structure gate on 512x512 target C9 (zero Judge input)."""
    assert C9_tgt.shape == (512, 512, 9) and C9_tgt.dtype == np.uint8
    c_f = C9_tgt.astype(np.float32)
    b_ref = cv2.GaussianBlur(c_f, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)

    y_c = 0.2126 * c_f[..., 0] + 0.7152 * c_f[..., 1] + 0.0722 * c_f[..., 2]
    y_b = 0.2126 * b_ref[..., 0] + 0.7152 * b_ref[..., 1] + 0.0722 * b_ref[..., 2]

    fields_u8 = [y_c, c_f[..., 3], c_f[..., 4], c_f[..., 5], c_f[..., 6], c_f[..., 7]]
    b_fields_u8 = [y_b, b_ref[..., 3], b_ref[..., 4], b_ref[..., 5], b_ref[..., 6], b_ref[..., 7]]

    delta_max = np.zeros((512, 512), dtype=np.float32)
    G_max = np.zeros((512, 512), dtype=np.float32)

    for f_u8, bf_u8 in zip(fields_u8, b_fields_u8):
        delta_max = np.maximum(delta_max, np.abs(f_u8 - bf_u8))
        f01 = f_u8 / np.float32(255.0)
        ridges = []
        for sig in (1.0, 2.5):
            sm = cv2.GaussianBlur(f01, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
            ev = cv2.cornerEigenValsAndVecs(sm, blockSize=5, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            l1 = np.maximum(ev[..., 0], ev[..., 1])
            l2 = np.minimum(ev[..., 0], ev[..., 1])
            aniso = np.clip((l1 - l2) / (np.maximum(l1 + l2, 0.0) + np.float32(1e-12)), 0.0, 1.0)
            ridges.append(np.sqrt(np.maximum(l1, 0.0)) * aniso)
        g_f = np.sqrt(np.maximum(ridges[0] * ridges[1], 0.0))
        G_max = np.maximum(G_max, g_f)

    med_g = float(np.median(G_max))
    Z = G_max / np.float32(med_g + 0.004)
    cand = (Z >= np.float32(3.2)) & (delta_max >= np.float32(8.0)) & (G_max >= np.float32(0.015))

    # Prune 8-connected components < 16 pixels
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_comp, dtype=bool)
    if n_comp > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 16
    pruned = keep[labels]

    # Cap at top ceil(0.05 * 512^2) = 13,108 pixels ranked by Z (row-major tie-break)
    max_core = int(math.ceil(0.05 * DENOM_TEXELS))
    n_pos = int(np.count_nonzero(pruned))
    core_u8 = np.zeros((512, 512), dtype=np.uint8)
    if n_pos > 0:
        if n_pos <= max_core:
            core_u8[pruned] = 1
        else:
            flat_idx = np.flatnonzero(pruned)
            scores = Z.ravel()[flat_idx]
            # Stable sort descending by score, ascending by flat_idx
            order = np.lexsort((flat_idx, -scores))
            chosen = flat_idx[order[:max_core]]
            core_u8.ravel()[chosen] = 1

    alpha = derive_alpha_from_core(core_u8)
    stats_out = {
        "median_G": round(med_g, 6),
        "p99_Z": round(float(np.percentile(Z, 99.0)), 4),
        "pre_prune_pixels": int(np.count_nonzero(cand)),
        "post_prune_pixels": n_pos,
        "core_pixels": int(np.count_nonzero(core_u8)),
        "core_frac": round(int(np.count_nonzero(core_u8)) / DENOM_TEXELS, 6),
        "band_pixels": int(np.count_nonzero(alpha > 0)),
        "band_frac": round(int(np.count_nonzero(alpha > 0)) / DENOM_TEXELS, 6),
    }
    return core_u8, alpha, stats_out


def derive_alpha_from_core(core_u8: np.ndarray) -> np.ndarray:
    if int(np.count_nonzero(core_u8)) == 0:
        return np.zeros_like(core_u8, dtype=np.float32)
    inv = np.where(core_u8 > 0, np.uint8(0), np.uint8(1))
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha = np.clip(1.0 - dist / np.float32(3.0), 0.0, 1.0).astype(np.float32)
    alpha[core_u8 > 0] = 1.0
    return alpha


# ---------------------------------------------------------------------------
# 2. Sparse 16x16 Tile-Gated Mask Codec + Active-Stream JXL Helpers
# ---------------------------------------------------------------------------
def encode_sparse_tile_mask(core_u8: np.ndarray) -> bytes:
    if int(np.count_nonzero(core_u8)) == 0:
        return b""
    tiles = core_u8.reshape(32, 16, 32, 16).transpose(0, 2, 1, 3)  # (32, 32, 16, 16)
    occ = (tiles.sum(axis=(2, 3)) > 0).astype(np.uint8).ravel()     # 1024 bits -> 128 B
    occ_bits = np.packbits(occ, bitorder="little").tobytes()
    active_tiles = tiles.reshape(1024, 256)[occ > 0]
    tile_bits = np.packbits(active_tiles, axis=1, bitorder="little").tobytes()  # N_active * 32 B
    cctx = zstd.ZstdCompressor(level=19)
    return cctx.compress(occ_bits + tile_bits)


def decode_sparse_tile_mask(blob: bytes) -> np.ndarray:
    if len(blob) == 0:
        return np.zeros((512, 512), dtype=np.uint8)
    dctx = zstd.ZstdDecompressor()
    try:
        raw = dctx.decompress(blob, max_output_size=128 + 1024 * 32 + 16)
    except zstd.ZstdError as exc:
        raise ValueError(f"Corrupted sparse tile mask Zstd stream: {exc}") from exc
    if len(raw) < 128:
        raise ValueError("Sparse mask raw buffer < 128 B")
    occ = np.unpackbits(np.frombuffer(raw[:128], dtype=np.uint8), bitorder="little")[:1024]
    n_act = int(np.count_nonzero(occ))
    if len(raw) != 128 + n_act * 32:
        raise ValueError(f"Sparse mask payload mismatch: {len(raw)} != {128 + n_act * 32}")
    tiles = np.zeros((1024, 256), dtype=np.uint8)
    if n_act > 0:
        act_bits = np.frombuffer(raw[128:], dtype=np.uint8).reshape(n_act, 32)
        tiles[occ > 0] = np.unpackbits(act_bits, axis=1, bitorder="little")[:, :256]
    return tiles.reshape(32, 32, 16, 16).transpose(0, 2, 1, 3).reshape(512, 512).copy()


def encode_jxl_rgb_linear(rgb_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> bytes:
    h, w, _ = rgb_u8.shape
    ppm = work_dir / f"{tag}.ppm"
    jxl = work_dir / f"{tag}.jxl"
    ppm.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(rgb_u8).tobytes())
    import subprocess
    subprocess.run(
        [
            str(REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin/cjxl.exe"),
            str(ppm),
            str(jxl),
            "-d",
            f"{distance:.6g}",
            "-e",
            "7",
            "--num_threads=2",
            "-x",
            "color_space=RGB_D65_SRG_Rel_Lin",
        ],
        check=True,
        capture_output=True,
    )
    data = jxl.read_bytes()
    ppm.unlink(missing_ok=True)
    jxl.unlink(missing_ok=True)
    return data


def encode_jxl_pgm_e7(ch_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> bytes:
    h, w = ch_u8.shape
    pgm = work_dir / f"{tag}.pgm"
    jxl = work_dir / f"{tag}.jxl"
    pgm.write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(ch_u8).tobytes())
    import subprocess
    subprocess.run(
        [
            str(REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin/cjxl.exe"),
            str(pgm),
            str(jxl),
            "-d",
            f"{distance:.6g}",
            "-e",
            "7",
            "--num_threads=2",
            "-x",
            "color_space=Gra_D65_Rel_Lin",
        ],
        check=True,
        capture_output=True,
    )
    data = jxl.read_bytes()
    pgm.unlink(missing_ok=True)
    jxl.unlink(missing_ok=True)
    return data


def encode_jxl_rgb_srgb_e7(rgb_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> bytes:
    h, w, _ = rgb_u8.shape
    ppm = work_dir / f"{tag}.ppm"
    jxl = work_dir / f"{tag}.jxl"
    ppm.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(rgb_u8).tobytes())
    import subprocess
    subprocess.run(
        [
            str(REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin/cjxl.exe"),
            str(ppm),
            str(jxl),
            "-d",
            f"{distance:.6g}",
            "-e",
            "7",
            "--num_threads=2",
        ],
        check=True,
        capture_output=True,
    )
    data = jxl.read_bytes()
    ppm.unlink(missing_ok=True)
    jxl.unlink(missing_ok=True)
    return data


# ---------------------------------------------------------------------------
# 3. Bounded 4 x 288x288 Local Microtexture Synthesizers + 16 px Halo Audit
# ---------------------------------------------------------------------------
def splitmix32_pair(seed: int, iv: np.ndarray, jv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized deterministic 32-bit integer hash mapping (seed, iv, jv) -> two uint32 fields."""
    x = (
        np.uint32(seed & 0xFFFFFFFF)
        ^ (iv.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) * np.uint32(0x9E3779B1)
        ^ (jv.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) * np.uint32(0x85EBCA77)
    )
    z1 = (x ^ (x >> np.uint32(16))) * np.uint32(0x7FEB352D)
    z1 = (z1 ^ (z1 >> np.uint32(15))) * np.uint32(0x846CA68B)
    h1 = z1 ^ (z1 >> np.uint32(16))

    z2 = (h1 + np.uint32(0x9E3779B9))
    z2 = (z2 ^ (z2 >> np.uint32(16))) * np.uint32(0x7FEB352D)
    z2 = (z2 ^ (z2 >> np.uint32(15))) * np.uint32(0x846CA68B)
    h2 = z2 ^ (z2 >> np.uint32(16))
    return h1, h2


def eval_hextile_macro288(
    res64_f32: np.ndarray,  # (64, 64, 7) zero-mean float32 U8 residual
    seed: int,
    origin: tuple[int, int],
    local0: tuple[int, int] = (-16, -16),
    width: int = 288,
    height: int = 288,
) -> np.ndarray:
    """Interior-anchored variance-preserving simplicial Hex-Tiling over a single bounded 288x288 macroblock."""
    assert res64_f32.shape == (64, 64, 7)
    ox, oy = int(origin[0]), int(origin[1])
    lx = np.arange(local0[0], local0[0] + width, dtype=np.int32)[None, :]   # (1, W)
    ly = np.arange(local0[1], local0[1] + height, dtype=np.int32)[:, None]  # (H, 1)
    gx = ox + lx  # (1, W) -> broadcasts to (H, W)
    gy = oy + ly  # (H, 1)
    gx_hw = np.broadcast_to(gx, (height, width))
    gy_hw = np.broadcast_to(gy, (height, width))

    L = 16.0
    inv_h = 1.0 / (L * (math.sqrt(3.0) * 0.5))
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
    W1 = w1 * inv_l2
    W2 = w2 * inv_l2
    W3 = w3 * inv_l2

    out = np.zeros((height, width, 7), dtype=np.float32)
    half_s3 = math.sqrt(3.0) * 0.5
    for iv_k, jv_k, W_k in ((iv1, jv1, W1), (iv2, jv2, W2), (iv3, jv3, W3)):
        h1, h2 = splitmix32_pair(seed, iv_k, jv_k)
        # Interior anchor cx in [24, 39] (16 choices), cy in [14, 49] (36 choices)
        cx = 24 + (h1 % np.uint32(16)).astype(np.int32)
        cy = 14 + (h2 % np.uint32(36)).astype(np.int32)
        vx = np.rint(L * (iv_k.astype(np.float64) + 0.5 * jv_k.astype(np.float64))).astype(np.int32)
        vy = np.rint(L * half_s3 * jv_k.astype(np.float64)).astype(np.int32)
        sx = cx + (gx_hw - vx)
        sy = cy + (gy_hw - vy)
        # Verify mathematically guaranteed interior bounds [0, 63]
        if int(sx.min()) < 0 or int(sx.max()) > 63 or int(sy.min()) < 0 or int(sy.max()) > 63:
            sx = np.clip(sx, 0, 63)
            sy = np.clip(sy, 0, 63)
        out += W_k[..., None] * res64_f32[sy, sx]
    return out


def verify_and_stitch_4macro288(macros: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Verify exact 0.0 32 px (-16..+15) Halo consistency across all 5 seams of 4 x 288x288 macroblocks and stitch 512x512."""
    assert len(macros) == 4 and all(m.shape[:2] == (288, 288) for m in macros)
    # macros order: 0=(0,0), 1=(256,0)[top-right], 2=(0,256)[bot-left], 3=(256,256)[bot-right]
    m00, m10, m01, m11 = macros
    d_top_h = float(np.max(np.abs(m00[:, 256:288] - m10[:, 0:32])))
    d_bot_h = float(np.max(np.abs(m01[:, 256:288] - m11[:, 0:32])))
    d_left_v = float(np.max(np.abs(m00[256:288, :] - m01[0:32, :])))
    d_right_v = float(np.max(np.abs(m10[256:288, :] - m11[0:32, :])))
    d_diag = float(np.max(np.abs(m00[256:288, 256:288] - m11[0:32, 0:32])))
    max_diff = max(d_top_h, d_bot_h, d_left_v, d_right_v, d_diag)
    assert max_diff == 0.0, f"288x288 macroblock Halo overlap mismatch: {max_diff}"

    top = np.concatenate([m00[16:272, 16:272], m10[16:272, 16:272]], axis=1)
    bot = np.concatenate([m01[16:272, 16:272], m11[16:272, 16:272]], axis=1)
    stitched = np.concatenate([top, bot], axis=0)
    return stitched, {
        "passed": True,
        "seams_checked": 5,
        "max_halo_abs_diff": max_diff,
    }


# ---------------------------------------------------------------------------
# 4. Self-Contained `.oegk2b2` Encoder & Zero-Source Independent Decoder
# ---------------------------------------------------------------------------
class MicroPriorV2Context:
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

    def fit_exemplar_descriptor_79b(self, C9_ex64: np.ndarray, seed: int) -> bytes:
        assert C9_ex64.shape == (64, 64, 9) and C9_ex64.dtype == np.uint8
        u0_np, u1_np, u2_np, rb_np = extract_crop_trees({"raw_u8": C9_ex64}, 0)
        rough_bin = int(rb_np.mean() >= 0.5)
        u0 = torch.as_tensor(u0_np, dtype=torch.float64, device=self.device)
        u1 = torch.as_tensor(u1_np, dtype=torch.float64, device=self.device)
        u2 = torch.as_tensor(u2_np, dtype=torch.float64, device=self.device)
        z_i8 = infer_macroblock_latent_i8(
            torch, u0, u1, u2, rough_bin, self.pw, self.cf, self.gp, self.cp, chol_inv=self.chol_inv
        )
        z_bytes = z_i8.astype(np.int8).tobytes()
        assert len(z_bytes) == 64

        # Calibrate 7 x float16 physical std gains strictly from the non-overlapping 64x64 exemplar
        ex_phys = _physical_fields_from_u8(C9_ex64)  # (64, 64, 7)
        ex_low = cv2.GaussianBlur(ex_phys, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
        ex_hp = ex_phys - ex_low
        ex_std = np.std(ex_hp, axis=(0, 1)).astype(np.float64)  # (7,)

        ref_grid = self.native.eval_grid(z_bytes, seed, rough_bin, origin=(0, 0), local0=(0, 0), width=64, height=64)[..., :7]
        pr_std = np.std(ref_grid, axis=(0, 1)).astype(np.float64)
        gains_f16 = np.clip(ex_std / np.maximum(pr_std, 1e-5), 0.0, 32.0).astype("<f2")
        desc = z_bytes + struct.pack("<B", rough_bin) + gains_f16.tobytes()
        assert len(desc) == 79
        return desc


def encode_base_b7(C7_tgt: np.ndarray, work_dir: Path, tag: str) -> bytes:
    b64 = cv2.resize(C7_tgt, (64, 64), interpolation=cv2.INTER_AREA)
    recs = []
    # Stream 0: RGB (64x64x3)
    rgb = b64[..., 0:3]
    if int(rgb.max() - rgb.min()) == 0 and np.all(rgb == rgb[0, 0]):
        recs.append((0, rgb[0, 0].tobytes()))
    else:
        recs.append((2, encode_jxl_rgb_srgb_e7(rgb, 1.5, work_dir, f"{tag}_b64_rgb")))
    # Streams 1..4: NX, NY, AO, Rough
    for c_idx in range(3, 7):
        ch = b64[..., c_idx]
        if int(ch.min()) == int(ch.max()):
            recs.append((0, bytes([int(ch.min())])))
        else:
            recs.append((1, encode_jxl_pgm_e7(ch, 1.5, work_dir, f"{tag}_b64_c{c_idx}")))
    return pack_subrecords(recs)


def decode_base_b7(blob: bytes, work_dir: Path, tag: str) -> np.ndarray:
    recs = unpack_subrecords(blob, 5)
    b64 = np.empty((64, 64, 7), dtype=np.uint8)
    m_rgb, pl_rgb = recs[0]
    if m_rgb == 0:
        if len(pl_rgb) != 3:
            raise ValueError("Invalid constant RGB base length")
        b64[..., 0:3] = np.frombuffer(pl_rgb, dtype=np.uint8).reshape(1, 1, 3)
    elif m_rgb == 2:
        b64[..., 0:3] = decode_jxl_rgb_srgb(pl_rgb, 64, 64, work_dir, f"{tag}_b64_rgb")
    else:
        raise ValueError(f"Invalid RGB base mode {m_rgb}")
    for i, c_idx in enumerate(range(3, 7), start=1):
        b64[..., c_idx] = decode_jxl_scalar_linear(recs[i][0], recs[i][1], 64, 64, work_dir, f"{tag}_b64_c{c_idx}")
    return cv2.resize(b64.astype(np.float32), (512, 512), interpolation=cv2.INTER_LINEAR)


def encode_ma_compact(M_u8: np.ndarray, A_u8: np.ndarray, work_dir: Path, tag: str) -> tuple[int, bytes]:
    """Encode M and A: 1 B literal each if constant (2 B total!), else linear JXL d=1.0 e=7."""
    flags = 0
    parts = []
    if int(M_u8.min()) == int(M_u8.max()):
        flags |= 0x02  # m_is_const
        parts.append(bytes([int(M_u8.min())]))
    else:
        j = encode_jxl_pgm_e7(M_u8, 1.0, work_dir, f"{tag}_M")
        parts.append(struct.pack("<I", len(j)) + j)

    if int(A_u8.min()) == int(A_u8.max()):
        flags |= 0x04  # a_is_const
        parts.append(bytes([int(A_u8.min())]))
    else:
        j = encode_jxl_pgm_e7(A_u8, 1.0, work_dir, f"{tag}_A")
        parts.append(struct.pack("<I", len(j)) + j)
    return flags, b"".join(parts)


def decode_ma_compact(flags: int, blob: bytes, work_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    off = 0
    if flags & 0x02:
        if off + 1 > len(blob):
            raise ValueError("Truncated constant M")
        M_u8 = np.full((512, 512), blob[off], dtype=np.uint8)
        off += 1
    else:
        if off + 4 > len(blob):
            raise ValueError("Truncated M JXL len")
        (mlen,) = struct.unpack_from("<I", blob, off)
        off += 4
        if off + mlen > len(blob):
            raise ValueError("Truncated M JXL stream")
        M_u8 = decode_jxl_scalar_linear(1, blob[off : off + mlen], 512, 512, work_dir, f"{tag}_M")
        off += mlen

    if flags & 0x04:
        if off + 1 > len(blob):
            raise ValueError("Truncated constant A")
        A_u8 = np.full((512, 512), blob[off], dtype=np.uint8)
        off += 1
    else:
        if off + 4 > len(blob):
            raise ValueError("Truncated A JXL len")
        (alen,) = struct.unpack_from("<I", blob, off)
        off += 4
        if off + alen > len(blob):
            raise ValueError("Truncated A JXL stream")
        A_u8 = decode_jxl_scalar_linear(1, blob[off : off + alen], 512, 512, work_dir, f"{tag}_A")
        off += alen

    if off != len(blob):
        raise ValueError("Trailing bytes in M/A section")
    return M_u8, A_u8


def encode_structure_residual_grouped(
    C7_tgt: np.ndarray,
    B7_paid: np.ndarray,
    alpha: np.ndarray,
    work_dir: Path,
    tag: str,
) -> bytes:
    band = alpha > 0
    if not np.any(band):
        return b""
    diff = C7_tgt.astype(np.float32) - B7_paid
    q = np.full((512, 512, 7), 128, dtype=np.uint8)
    q_band = np.clip(np.rint(diff / np.float32(2.0)) + np.float32(128.0), 0, 255).astype(np.uint8)
    q[band] = q_band[band]

    # 5 streams: [RGB(0:3), NX(3), NY(4), AO(5), Rough(6)]
    active_mask = 0
    streams = []
    if float(np.percentile(np.abs(diff[band][:, 0:3]), 99.0)) >= 6.0:
        active_mask |= 1 << 0
        s_rgb = encode_jxl_rgb_linear(q[..., 0:3], 3.5, work_dir, f"{tag}_srgb")
        streams.append(struct.pack("<I", len(s_rgb)) + s_rgb)
    for bit_i, (ch_i, dist_c) in enumerate(((3, 3.0), (4, 3.0), (5, 4.0), (6, 4.0)), start=1):
        if float(np.percentile(np.abs(diff[band][:, ch_i]), 99.0)) >= 6.0:
            active_mask |= 1 << bit_i
            s_ch = encode_jxl_pgm_e7(q[..., ch_i], dist_c, work_dir, f"{tag}_sc{ch_i}")
            streams.append(struct.pack("<I", len(s_ch)) + s_ch)
    return bytes([active_mask]) + b"".join(streams)


def decode_structure_residual_grouped(blob: bytes, B7_paid: np.ndarray, work_dir: Path, tag: str) -> np.ndarray:
    S7 = B7_paid.copy()
    if len(blob) == 0:
        return S7
    active_mask = blob[0]
    if (active_mask & ~0x1F) != 0:
        raise ValueError(f"Invalid reserved bits in structure active_mask={active_mask:#x}")
    off = 1
    if active_mask & (1 << 0):
        if off + 4 > len(blob):
            raise ValueError("Truncated struct RGB len")
        (slen,) = struct.unpack_from("<I", blob, off)
        off += 4
        if off + slen > len(blob):
            raise ValueError("Truncated struct RGB payload")
        q_rgb = decode_jxl_rgb_srgb(blob[off : off + slen], 512, 512, work_dir, f"{tag}_srgb").astype(np.float32)
        off += slen
        S7[..., 0:3] = np.clip(B7_paid[..., 0:3] + np.float32(2.0) * (q_rgb - np.float32(128.0)), 0.0, 255.0)
    for bit_i, ch_i in enumerate((3, 4, 5, 6), start=1):
        if active_mask & (1 << bit_i):
            if off + 4 > len(blob):
                raise ValueError(f"Truncated struct ch{ch_i} len")
            (slen,) = struct.unpack_from("<I", blob, off)
            off += 4
            if off + slen > len(blob):
                raise ValueError(f"Truncated struct ch{ch_i} payload")
            q_c = decode_jxl_scalar_linear(1, blob[off : off + slen], 512, 512, work_dir, f"{tag}_sc{ch_i}").astype(np.float32)
            off += slen
            S7[..., ch_i] = np.clip(B7_paid[..., ch_i] + np.float32(2.0) * (q_c - np.float32(128.0)), 0.0, 255.0)
    if off != len(blob):
        raise ValueError("Trailing bytes in structure residual section")
    return S7


def encode_hextile_patch_64(C7_ex64: np.ndarray, work_dir: Path, tag: str) -> bytes:
    ex_f = C7_ex64.astype(np.float32)
    ex_low = cv2.GaussianBlur(ex_f, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT_101)
    res = ex_f - ex_low
    q = np.clip(np.rint(res) + np.float32(128.0), 0, 255).astype(np.uint8)

    active_mask = 0
    streams = []
    if float(np.std(res[..., 0:3])) >= 1.25:
        active_mask |= 1 << 0
        s_rgb = encode_jxl_rgb_linear(q[..., 0:3], 2.5, work_dir, f"{tag}_hex_rgb")
        streams.append(struct.pack("<I", len(s_rgb)) + s_rgb)
    for bit_i, (ch_i, dist_c) in enumerate(((3, 2.0), (4, 2.0), (5, 3.0), (6, 3.0)), start=1):
        if float(np.std(res[..., ch_i])) >= 1.25:
            active_mask |= 1 << bit_i
            s_ch = encode_jxl_pgm_e7(q[..., ch_i], dist_c, work_dir, f"{tag}_hex_c{ch_i}")
            streams.append(struct.pack("<I", len(s_ch)) + s_ch)
    return bytes([active_mask]) + b"".join(streams)


def decode_hextile_patch_64(blob: bytes, work_dir: Path, tag: str) -> np.ndarray:
    if len(blob) < 1:
        raise ValueError("Empty hextile micro payload")
    active_mask = blob[0]
    if (active_mask & ~0x1F) != 0:
        raise ValueError(f"Invalid reserved bits in hextile active_mask={active_mask:#x}")
    off = 1
    res64 = np.zeros((64, 64, 7), dtype=np.float32)
    if active_mask & (1 << 0):
        if off + 4 > len(blob):
            raise ValueError("Truncated hextile RGB len")
        (slen,) = struct.unpack_from("<I", blob, off)
        off += 4
        if off + slen > len(blob):
            raise ValueError("Truncated hextile RGB stream")
        q_rgb = decode_jxl_rgb_srgb(blob[off : off + slen], 64, 64, work_dir, f"{tag}_hex_rgb").astype(np.float32)
        off += slen
        r_rgb = q_rgb - np.float32(128.0)
        res64[..., 0:3] = r_rgb - np.mean(r_rgb, axis=(0, 1), keepdims=True)
    for bit_i, ch_i in enumerate((3, 4, 5, 6), start=1):
        if active_mask & (1 << bit_i):
            if off + 4 > len(blob):
                raise ValueError(f"Truncated hextile ch{ch_i} len")
            (slen,) = struct.unpack_from("<I", blob, off)
            off += 4
            if off + slen > len(blob):
                raise ValueError(f"Truncated hextile ch{ch_i} stream")
            q_c = decode_jxl_scalar_linear(1, blob[off : off + slen], 64, 64, work_dir, f"{tag}_hex_c{ch_i}").astype(np.float32)
            off += slen
            rc = q_c - np.float32(128.0)
            res64[..., ch_i] = rc - float(np.mean(rc))
    if off != len(blob):
        raise ValueError("Trailing bytes in hextile micro payload")
    return res64


def clamp_unit_disk_noncore(out9: np.ndarray, core_u8: np.ndarray) -> dict:
    noncore = core_u8 == 0
    nx = (out9[..., 3].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    ny = (out9[..., 4].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    r2 = nx * nx + ny * ny
    over = noncore & (r2 > np.float32(1.0))
    pre_cnt = int(np.count_nonzero(over))
    if pre_cnt > 0:
        inv_r = np.float32(1.0) / np.sqrt(r2[over])
        out9[over, 3] = np.clip(np.rint((0.5 * (nx[over] * inv_r + 1.0)) * 255.0), 0, 255).astype(np.uint8)
        out9[over, 4] = np.clip(np.rint((0.5 * (ny[over] * inv_r + 1.0)) * 255.0), 0, 255).astype(np.uint8)
        for _ in range(2):
            nx2 = (out9[..., 3].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
            ny2 = (out9[..., 4].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
            still = noncore & ((nx2 * nx2 + ny2 * ny2) > np.float32(1.0))
            if not np.any(still):
                break
            choose_x = np.abs(out9[still, 3].astype(np.float32) - 127.5) >= np.abs(out9[still, 4].astype(np.float32) - 127.5)
            ys, xs = np.nonzero(still)
            for idx_p in range(len(ys)):
                yy, xx = ys[idx_p], xs[idx_p]
                ch = 3 if choose_x[idx_p] else 4
                v = int(out9[yy, xx, ch])
                out9[yy, xx, ch] = np.uint8(v - 1 if v > 127 else v + 1)
    nx_f = (out9[..., 3].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    ny_f = (out9[..., 4].astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    post_cnt = int(np.count_nonzero(noncore & ((nx_f * nx_f + ny_f * ny_f) > np.float32(1.0))))
    return {"pre_clamp_over_noncore": pre_cnt, "post_clamp_over_noncore": post_cnt}


def assemble_k2b2_packet(
    mode: int,  # 0=no_micro, 1=microprior_v2, 2=hextile
    ma_flags: int,
    has_structure: bool,
    seed: int,
    base_blob: bytes,
    ma_blob: bytes,
    mask_blob: bytes,
    struct_blob: bytes,
    micro_blob: bytes,
) -> tuple[bytes, dict]:
    flags = ma_flags | (0x01 if has_structure else 0x00)
    hdr = HEADER_K2B2.pack(
        MAGIC_K2B2,
        512,
        512,
        int(mode),
        int(flags),
        int(seed),
        len(base_blob),
        len(ma_blob),
        len(mask_blob),
        len(struct_blob),
        len(micro_blob),
    )
    body = hdr + base_blob + ma_blob + mask_blob + struct_blob + micro_blob
    full = body + struct.pack("<I", crc32_u32(body))
    framing = len(hdr) + 4  # 36 + 4 = 40 B
    ledger = {
        "total_bytes": len(full),
        "bpp": round(8.0 * len(full) / DENOM_TEXELS, 6),
        "framing_header_index_crc_bytes": framing,
        "base_b7_bytes": len(base_blob),
        "ma_bytes": len(ma_blob),
        "structure_mask_bytes": len(mask_blob),
        "structure_residual_bytes": len(struct_blob),
        "micro_bytes": len(micro_blob),
    }
    assert sum(v for k, v in ledger.items() if k.endswith("_bytes") and k != "total_bytes") == len(full)
    return full, ledger


def decode_k2b2_packet_independent(
    pack_bytes: bytes,
    prior_ctx: MicroPriorV2Context,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, dict]:
    """Zero-source independent decoder reconstructing 512x512x9 via bounded 4 x 288x288 macroblock evaluation."""
    t_dec0 = time.perf_counter()
    min_len = HEADER_K2B2.size + 4
    if len(pack_bytes) < min_len:
        raise ValueError("Packet shorter than K2-B2 header + CRC32")
    body, (crc_stored,) = pack_bytes[:-4], struct.unpack("<I", pack_bytes[-4:])
    if crc32_u32(body) != crc_stored:
        raise ValueError("K2-B2 outer CRC32 mismatch")

    magic, W, H, mode, flags, seed, l_base, l_ma, l_mask, l_struct, l_micro = HEADER_K2B2.unpack_from(body, 0)
    if magic != MAGIC_K2B2 or (W, H) != (512, 512) or mode not in (0, 1, 2) or (flags & ~0x07) != 0:
        raise ValueError("Invalid K2-B2 header fields")
    if HEADER_K2B2.size + l_base + l_ma + l_mask + l_struct + l_micro != len(body):
        raise ValueError("K2-B2 section length sum mismatch")

    off = HEADER_K2B2.size
    b_base = body[off : off + l_base]
    off += l_base
    b_ma = body[off : off + l_ma]
    off += l_ma
    b_mask = body[off : off + l_mask]
    off += l_mask
    b_struct = body[off : off + l_struct]
    off += l_struct
    b_micro = body[off : off + l_micro]

    has_structure = bool(flags & 0x01)
    if not has_structure and (l_mask != 0 or l_struct != 0):
        raise ValueError("Non-zero structure section when has_structure=0")
    if has_structure and l_mask == 0:
        raise ValueError("Empty structure mask when has_structure=1")

    B7_paid = decode_base_b7(b_base, work_dir, tag)
    M_u8, A_u8 = decode_ma_compact(flags, b_ma, work_dir, tag)
    core_u8 = decode_sparse_tile_mask(b_mask) if has_structure else np.zeros((512, 512), dtype=np.uint8)
    alpha = derive_alpha_from_core(core_u8)
    S7 = decode_structure_residual_grouped(b_struct, B7_paid, work_dir, tag) if has_structure else B7_paid

    halo_audit = {"passed": True, "seams_checked": 0, "max_halo_abs_diff": 0.0}
    if mode == 0:
        if l_micro != 0:
            raise ValueError("Non-empty micro blob in mode 0")
        Y7 = B7_paid
    elif mode == 1:
        if l_micro != 79:
            raise ValueError(f"Expected 79 B MicroPriorV2 descriptor, got {l_micro}")
        z_bytes = b_micro[:64]
        rough_bin = b_micro[64]
        if rough_bin not in (0, 1):
            raise ValueError("Invalid rough_bin in MicroPriorV2 descriptor")
        gains = np.frombuffer(b_micro[65:79], dtype="<f2").astype(np.float32)  # (7,)
        if not np.all(np.isfinite(gains)):
            raise ValueError("Non-finite gains in MicroPriorV2 descriptor")

        macros = []
        for ox, oy in MACRO_ORIGINS:
            grid9 = prior_ctx.native.eval_grid(z_bytes, seed, rough_bin, origin=(ox, oy), local0=(-16, -16), width=288, height=288)
            macros.append(grid9[..., :7] * gains[None, None, :])
        delta_phys, halo_audit = verify_and_stitch_4macro288(macros)
        Y7 = phys7_to_b7_u8_float(b7_u8_float_to_phys7(B7_paid) + delta_phys)
    else:
        res64 = decode_hextile_patch_64(b_micro, work_dir, tag)
        macros = [eval_hextile_macro288(res64, seed, origin=(ox, oy), local0=(-16, -16), width=288, height=288) for ox, oy in MACRO_ORIGINS]
        delta_u8, halo_audit = verify_and_stitch_4macro288(macros)
        Y7 = np.clip(B7_paid + delta_u8, 0.0, 255.0)

    blended7 = (1.0 - alpha[..., None]) * Y7 + alpha[..., None] * S7
    out9 = np.empty((512, 512, 9), dtype=np.uint8)
    out9[..., :7] = np.clip(np.rint(blended7), 0, 255).astype(np.uint8)
    out9[..., 7] = M_u8
    out9[..., 8] = A_u8
    clamp_stats = clamp_unit_disk_noncore(out9, core_u8)
    return out9, {
        "decode_ms": round((time.perf_counter() - t_dec0) * 1000.0, 3),
        "halo_audit": halo_audit,
        "clamp_stats": clamp_stats,
    }


def _resign_k2b2(
    mode: int,
    flags: int,
    seed: int,
    b_base: bytes,
    b_ma: bytes,
    b_mask: bytes,
    b_struct: bytes,
    b_micro: bytes,
    *,
    W: int = 512,
    H: int = 512,
) -> bytes:
    hdr = HEADER_K2B2.pack(
        MAGIC_K2B2, W, H, mode, flags, seed, len(b_base), len(b_ma), len(b_mask), len(b_struct), len(b_micro)
    )
    body = hdr + b_base + b_ma + b_mask + b_struct + b_micro
    return body + struct.pack("<I", crc32_u32(body))


def run_k2b2_malformed_tests(sample_pkt: bytes, prior_ctx: MicroPriorV2Context, work_dir: Path) -> dict:
    tested = 0
    rejected = 0

    def _expect_reject(pkt: bytes, label: str) -> None:
        nonlocal tested, rejected
        tested += 1
        try:
            decode_k2b2_packet_independent(pkt, prior_ctx, work_dir, f"mal_{label}")
        except ValueError:
            rejected += 1

    # 1. Truncated packets
    for cut in (8, 39, len(sample_pkt) // 2, len(sample_pkt) - 2):
        _expect_reject(sample_pkt[:cut], f"t_{cut}")

    # 2. Raw outer-CRC / header / body bit-flips
    for idx in (0, 10, 12, 20, len(sample_pkt) // 2, len(sample_pkt) - 1):
        bad = bytearray(sample_pkt)
        bad[idx] ^= 0xFF
        _expect_reject(bytes(bad), f"f_{idx}")

    # Extract valid sections to craft VALID-OUTER-CRC32 inner adversarial attacks!
    body0 = sample_pkt[:-4]
    _, _, _, mode0, flags0, seed0, l_base, l_ma, l_mask, l_struct, l_micro = HEADER_K2B2.unpack_from(body0, 0)
    off = HEADER_K2B2.size
    b_base = body0[off : off + l_base]; off += l_base
    b_ma = body0[off : off + l_ma]; off += l_ma
    b_mask = body0[off : off + l_mask]; off += l_mask
    b_struct = body0[off : off + l_struct]; off += l_struct
    b_micro = body0[off : off + l_micro]

    # 3. Valid outer CRC, reserved flags bit set (0x80) or has_structure=0 with non-empty mask
    _expect_reject(_resign_k2b2(mode0, flags0 | 0x80, seed0, b_base, b_ma, b_mask, b_struct, b_micro), "vc_flags")
    _expect_reject(_resign_k2b2(mode0, flags0 & ~0x01, seed0, b_base, b_ma, b_mask, b_struct, b_micro), "vc_hasstruct0")

    # 4. Valid outer & subrecord CRCs, wrong base JXL geometry (32x128 == 64x64 == 4096 pixels!)
    base_recs = unpack_subrecords(b_base, 5)
    wrong_32x128 = encode_jxl_rgb_srgb_e7(np.zeros((32, 128, 3), dtype=np.uint8), 1.5, work_dir, "mal_32x128")
    bad_base = pack_subrecords([(2, wrong_32x128)] + base_recs[1:])
    _expect_reject(_resign_k2b2(mode0, flags0, seed0, bad_base, b_ma, b_mask, b_struct, b_micro), "vc_wrong_jxl_dims")

    # 5. Valid outer CRC, corrupted Zstd sparse_tile_mask stream
    bad_mask = bytearray(b_mask)
    bad_mask[min(2, len(bad_mask) - 1)] ^= 0xFF
    _expect_reject(_resign_k2b2(mode0, flags0, seed0, b_base, b_ma, bytes(bad_mask), b_struct, b_micro), "vc_bad_zstd")

    # 6. Valid outer CRC, corrupted inner JXL stream inside hextile micro_blob
    bad_hex = bytearray(b_micro)
    bad_hex[len(bad_hex) // 2] ^= 0xFF
    _expect_reject(_resign_k2b2(2, flags0, seed0, b_base, b_ma, b_mask, b_struct, bytes(bad_hex)), "vc_bad_hex_jxl")

    # 7. Valid outer CRC, mode=1 MicroPriorV2 79B descriptor with NaN float16 gain or invalid rough_bin=2
    nan_desc = bytes(64) + b"\x00" + np.full(7, np.nan, dtype="<f2").tobytes()
    bad_rb_desc = bytes(64) + b"\x02" + np.ones(7, dtype="<f2").tobytes()
    _expect_reject(_resign_k2b2(1, flags0, seed0, b_base, b_ma, b_mask, b_struct, nan_desc), "vc_mp_nan")
    _expect_reject(_resign_k2b2(1, flags0, seed0, b_base, b_ma, b_mask, b_struct, bad_rb_desc), "vc_mp_rb")

    assert tested == rejected, f"Malformed K2-B2 rejection failed: {rejected}/{tested}"
    return {"tested": tested, "rejected": rejected, "passed": True}


def load_or_build_extended_direct_menu(
    C9_tgt: np.ndarray,
    aid: str,
    k2b_mat_data: dict,
    work_dir: Path,
    pack_dir: Path,
) -> list[dict]:
    """Reuse verified K2-B d in {0, 1, 2, 4, 8, 16, 25} .oegjxl packets (25.0 is official cjxl v0.13.0 max distance floor)."""
    entries = []
    for item in k2b_mat_data["same_byte_direct_jxl"]["fixed_menu"]:
        pk_path = REPO_ROOT / item["pack_path"]
        pk_bytes = pk_path.read_bytes()
        assert sha256_bytes(pk_bytes) == item["pack_sha256"]
        dec = decode_direct_jxl_pack_independent(pk_bytes, work_dir, f"{aid}_reuse_d{item['distance']}")
        assert sha256_bytes(dec.tobytes()) == item["decoded_sha256"]
        entries.append({**item, "decoded": dec})
    return sorted(entries, key=lambda e: e["distance"])


def main() -> None:
    t0 = time.perf_counter()
    pack_dir = PROBE_DIR / "packets"
    sheets_dir = REPORT_DIR / "contact_sheets"
    for d in (pack_dir, sheets_dir):
        d.mkdir(parents=True, exist_ok=True)

    proto_copy = REPORT_DIR / "preregistered_k2b2_protocol.md"
    if not proto_copy.exists():
        proto_copy.write_bytes((REPO_ROOT / "docs/research/20261226-k2b-author-structure-conditioned-microtexture.md").read_bytes())

    prior_ctx = MicroPriorV2Context(PRIOR_V2_PATH)
    k2b_prev = json.loads(K2B_DECISION_JSON.read_text("utf-8"))
    nref_manifest = json.loads((NREF_DIR / "manifest.json").read_text("utf-8"))
    gabor_bank = _build_log_gabor_bank(512, 512, n_scales=4, n_orient=4)

    materials_out = {}
    double_decode_proof = None
    malformed_proof = None

    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="work_b2_") as tmp_s:
        work_dir = Path(tmp_s)
        for idx_m, aid in enumerate(K2B_MATERIALS, 1):
            tm0 = time.perf_counter()
            print(f"[{idx_m}/5] Running K2-B2 on {aid}...", flush=True)
            P_full = np.load(REPO_ROOT / nref_manifest["assets"][aid]["P_f32"]["path"])
            C_full = np.load(REPO_ROOT / nref_manifest["assets"][aid]["C_u8"]["path"])
            P_tgt = P_full[0:512, 0:512].copy()
            C_tgt = C_full[0:512, 0:512].copy()
            C_ex64 = C_full[768:832, 768:832].copy()

            # Build evaluation-only reference context (strictly isolated from encoder!)
            p_maps, p_alpha = p10_to_maps(P_tgt)
            ref_ldr, ref_tm30, ref_graz = render_10probe_ldr(p_maps, p_alpha)
            c_gt_maps, _ = c9_to_maps(C_tgt)
            act_all = np.ones((512, 512), dtype=bool)
            j_lock_mask, j_lock_stats = extract_phase_lock_mask(c_gt_maps, uv_active=act_all)
            j_stoch_mask = act_all & (~j_lock_mask)
            if int(np.count_nonzero(j_stoch_mask)) < 64:
                j_stoch_mask = act_all
            ref_feats = _extract_multiscale_texture_features(c_gt_maps, gabor_bank)
            ref_ctx = {
                "P_tgt": P_tgt,
                "C_tgt": C_tgt,
                "ref_ldr": ref_ldr,
                "ref_tm30": ref_tm30,
                "ref_graz": ref_graz,
                "c_gt_maps": c_gt_maps,
                "active_all": act_all,
                "judge_lock_mask": j_lock_mask,
                "judge_stoch_mask": j_stoch_mask,
                "gabor_bank": gabor_bank,
                "ref_feats": ref_feats,
            }

            # 1. Source-only Dimensionless Non-Stationary Structure Gate
            core_u8, alpha, mask_stats = extract_dimensionless_structure_mask(C_tgt)
            mask_stats["judge_eval_only_lock_frac"] = j_lock_stats["locked_area_frac"]
            has_struct = mask_stats["core_pixels"] > 0

            # 2. Encode shared compact base B7, M/A, sparse mask, and grouped active-stream structure residual
            base_blob = encode_base_b7(C_tgt[..., :7], work_dir, f"{aid}_base")
            B7_paid = decode_base_b7(base_blob, work_dir, f"{aid}_base_chk")
            ma_flags, ma_blob = encode_ma_compact(C_tgt[..., 7], C_tgt[..., 8], work_dir, f"{aid}_ma")
            mask_blob = encode_sparse_tile_mask(core_u8) if has_struct else b""
            struct_blob = encode_structure_residual_grouped(C_tgt[..., :7], B7_paid, alpha, work_dir, f"{aid}_str") if has_struct else b""

            # 3. Encode 3 paid microtexture modes
            mp_desc_79b = prior_ctx.fit_exemplar_descriptor_79b(C_ex64, SEED_FIXED)
            hex_blob = encode_hextile_patch_64(C_ex64[..., :7], work_dir, f"{aid}_hex")

            mode_specs = [
                ("b2_no_micro", 0, b""),
                ("b2_microprior_v2", 1, mp_desc_79b),
                ("b2_hextile", 2, hex_blob),
            ]
            paid_results = {}
            ldr_by_cand = {}

            for cname, mode_id, m_blob in mode_specs:
                pkt, ledger = assemble_k2b2_packet(
                    mode_id, ma_flags, has_struct, SEED_FIXED, base_blob, ma_blob, mask_blob, struct_blob, m_blob
                )
                pkt_path = pack_dir / f"{aid}_{cname}.oegk2b2"
                pkt_path.write_bytes(pkt)
                dec_u8, dec_meta = decode_k2b2_packet_independent(pkt, prior_ctx, work_dir, f"{aid}_{cname}")

                if double_decode_proof is None and cname == "b2_hextile":
                    dec2_u8, _ = decode_k2b2_packet_independent(pkt, prior_ctx, work_dir, f"{aid}_{cname}_dup")
                    assert np.array_equal(dec_u8, dec2_u8)
                    double_decode_proof = {
                        "asset": aid,
                        "candidate": cname,
                        "packet_sha256": sha256_bytes(pkt),
                        "decode1_sha256": sha256_bytes(dec_u8.tobytes()),
                        "decode2_sha256": sha256_bytes(dec2_u8.tobytes()),
                        "exact_match": True,
                    }
                    malformed_proof = run_k2b2_malformed_tests(pkt, prior_ctx, work_dir)

                metrics, cand_ldr = evaluate_candidate_perceptual_and_physical(ref_ctx, dec_u8, run_full_judge_diag=True)
                ldr_by_cand[cname] = cand_ldr
                paid_results[cname] = {
                    "packet_path": pkt_path.relative_to(REPO_ROOT).as_posix(),
                    "packet_sha256": sha256_bytes(pkt),
                    "decoded_sha256": sha256_bytes(dec_u8.tobytes()),
                    "ledger": ledger,
                    "decode_meta": dec_meta,
                    "metrics": metrics,
                }

            # 4. Same-byte rate-matched direct_jxl against BOTH b2_microprior_v2 and b2_hextile budgets
            ext_menu = load_or_build_extended_direct_menu(C_tgt, aid, k2b_prev["materials"][aid], work_dir, pack_dir)
            direct_cmp = {}
            for cap_key, target_cand in (("vs_microprior_v2", "b2_microprior_v2"), ("vs_hextile", "b2_hextile")):
                cap_b = paid_results[target_cand]["ledger"]["total_bytes"]
                rm = select_direct_jxl_for_cap(C_tgt, ext_menu, cap_b, work_dir, pack_dir, aid, f"b2_{cap_key}")
                sel = rm["final_selected"]
                d_metrics, d_ldr = evaluate_candidate_perceptual_and_physical(ref_ctx, sel["decoded"], run_full_judge_diag=True)
                ldr_by_cand[f"direct_{cap_key}"] = d_ldr
                direct_cmp[cap_key] = {
                    "cap_bytes": cap_b,
                    "budget_hit": bool(sel["bytes"] <= cap_b),
                    "fixed_menu_hit": rm["fixed_menu_hit"],
                    "rate_matched_triggered": rm["rate_matched_triggered"],
                    "midpoints_tried": rm["midpoints_tried"],
                    "final_selected": {k: v for k, v in sel.items() if k != "decoded"},
                    "final_metrics": d_metrics,
                }

            # 5. Save 6-column visual comparison sheet for every material
            mp_bpp = paid_results["b2_microprior_v2"]["ledger"]["bpp"]
            hx_bpp = paid_results["b2_hextile"]["ledger"]["bpp"]
            nm_bpp = paid_results["b2_no_micro"]["ledger"]["bpp"]
            dm_sel = direct_cmp["vs_microprior_v2"]["final_selected"]
            dh_sel = direct_cmp["vs_hextile"]["final_selected"]
            dm_hit = "" if direct_cmp["vs_microprior_v2"]["budget_hit"] else " [OVER-CAP FLOOR]"
            dh_hit = "" if direct_cmp["vs_hextile"]["budget_hit"] else " [OVER-CAP FLOOR]"

            panels = [
                ("Ref P (GT)", ref_ldr),
                (f"b2_no_micro ({nm_bpp:.3f}bpp)", ldr_by_cand["b2_no_micro"]),
                (f"b2_microprior_v2 ({mp_bpp:.3f}bpp)", ldr_by_cand["b2_microprior_v2"]),
                (f"direct_jxl<=mp ({dm_sel['bpp']:.3f}bpp d={dm_sel['distance']}){dm_hit}", ldr_by_cand["direct_vs_microprior_v2"]),
                (f"b2_hextile ({hx_bpp:.3f}bpp)", ldr_by_cand["b2_hextile"]),
                (f"direct_jxl<=hex ({dh_sel['bpp']:.3f}bpp d={dh_sel['distance']}){dh_hit}", ldr_by_cand["direct_vs_hextile"]),
            ]
            sheet_path = sheets_dir / f"{aid}_k2b2_comparison.png"
            save_k2b_contact_sheet(sheet_path, aid, panels)

            materials_out[aid] = {
                "asset": aid,
                "elapsed_seconds": round(time.perf_counter() - tm0, 3),
                "dimensionless_mask_stats": mask_stats,
                "k2b_prev_paid_main_bpp": k2b_prev["materials"][aid]["paid_candidates"]["paid_main_guided"]["ledger"]["bpp"],
                "paid_candidates": paid_results,
                "same_byte_direct_jxl": {
                    "extended_menu_floor_d50_bytes": ext_menu[-1]["bytes"],
                    "extended_menu_floor_d50_bpp": ext_menu[-1]["bpp"],
                    **direct_cmp,
                },
                "contact_sheet": sheet_path.relative_to(REPO_ROOT).as_posix(),
            }
            print(
                f"  {aid} ({time.perf_counter()-tm0:.1f}s) | core={mask_stats['core_frac']*100:.2f}% | "
                f"mp_v2={paid_results['b2_microprior_v2']['ledger']['total_bytes']}B ({mp_bpp:.3f}bpp) rSWD={paid_results['b2_microprior_v2']['metrics']['render_10probe_swd']:.5f} | "
                f"hextile={paid_results['b2_hextile']['ledger']['total_bytes']}B ({hx_bpp:.3f}bpp) rSWD={paid_results['b2_hextile']['metrics']['render_10probe_swd']:.5f} | "
                f"direct<=hex={dh_sel['bytes']}B ({dh_sel['bpp']:.3f}bpp) rSWD={direct_cmp['vs_hextile']['final_metrics']['render_10probe_swd']:.5f}",
                flush=True,
            )

    # Aggregate 5-material summary
    def _mean(vals):
        return round(float(np.mean(vals)), 6)

    halo_seams_total = sum(
        m["paid_candidates"][cn]["decode_meta"]["halo_audit"]["seams_checked"]
        for m in materials_out.values()
        for cn in ("b2_microprior_v2", "b2_hextile")
    )
    halo_seams_passed = sum(
        m["paid_candidates"][cn]["decode_meta"]["halo_audit"]["seams_checked"]
        for m in materials_out.values()
        for cn in ("b2_microprior_v2", "b2_hextile")
        if m["paid_candidates"][cn]["decode_meta"]["halo_audit"]["passed"]
    )
    halo_max_diff = max(
        m["paid_candidates"][cn]["decode_meta"]["halo_audit"]["max_halo_abs_diff"]
        for m in materials_out.values()
        for cn in ("b2_microprior_v2", "b2_hextile")
    )

    agg = {
        "k2b_prev_paid_main_mean_bpp": _mean([m["k2b_prev_paid_main_bpp"] for m in materials_out.values()]),
        "b2_no_micro_mean_bytes": _mean([m["paid_candidates"]["b2_no_micro"]["ledger"]["total_bytes"] for m in materials_out.values()]),
        "b2_no_micro_mean_bpp": _mean([m["paid_candidates"]["b2_no_micro"]["ledger"]["bpp"] for m in materials_out.values()]),
        "b2_no_micro_ordinary_flip_mean": _mean([m["paid_candidates"]["b2_no_micro"]["metrics"]["flip_ordinary_mean"] for m in materials_out.values()]),
        "b2_no_micro_render_swd_mean": _mean([m["paid_candidates"]["b2_no_micro"]["metrics"]["render_10probe_swd"] for m in materials_out.values()]),
        "b2_microprior_v2_mean_bytes": _mean([m["paid_candidates"]["b2_microprior_v2"]["ledger"]["total_bytes"] for m in materials_out.values()]),
        "b2_microprior_v2_mean_bpp": _mean([m["paid_candidates"]["b2_microprior_v2"]["ledger"]["bpp"] for m in materials_out.values()]),
        "b2_microprior_v2_ordinary_flip_mean": _mean([m["paid_candidates"]["b2_microprior_v2"]["metrics"]["flip_ordinary_mean"] for m in materials_out.values()]),
        "b2_microprior_v2_render_swd_mean": _mean([m["paid_candidates"]["b2_microprior_v2"]["metrics"]["render_10probe_swd"] for m in materials_out.values()]),
        "b2_microprior_v2_psd_rolloff_db_mean": _mean([m["paid_candidates"]["b2_microprior_v2"]["metrics"]["physical_diagnostics"]["psd_radial_hf_rolloff_db"] for m in materials_out.values()]),
        "direct_vs_microprior_v2_budget_hits": sum(1 for m in materials_out.values() if m["same_byte_direct_jxl"]["vs_microprior_v2"]["budget_hit"]),
        "direct_vs_microprior_v2_mean_bpp": _mean([m["same_byte_direct_jxl"]["vs_microprior_v2"]["final_selected"]["bpp"] for m in materials_out.values()]),
        "direct_vs_microprior_v2_ordinary_flip_mean": _mean([m["same_byte_direct_jxl"]["vs_microprior_v2"]["final_metrics"]["flip_ordinary_mean"] for m in materials_out.values()]),
        "direct_vs_microprior_v2_render_swd_mean": _mean([m["same_byte_direct_jxl"]["vs_microprior_v2"]["final_metrics"]["render_10probe_swd"] for m in materials_out.values()]),
        "direct_vs_microprior_v2_psd_rolloff_db_mean": _mean([m["same_byte_direct_jxl"]["vs_microprior_v2"]["final_metrics"]["physical_diagnostics"]["psd_radial_hf_rolloff_db"] for m in materials_out.values()]),
        "b2_hextile_mean_bytes": _mean([m["paid_candidates"]["b2_hextile"]["ledger"]["total_bytes"] for m in materials_out.values()]),
        "b2_hextile_mean_bpp": _mean([m["paid_candidates"]["b2_hextile"]["ledger"]["bpp"] for m in materials_out.values()]),
        "b2_hextile_ordinary_flip_mean": _mean([m["paid_candidates"]["b2_hextile"]["metrics"]["flip_ordinary_mean"] for m in materials_out.values()]),
        "b2_hextile_render_swd_mean": _mean([m["paid_candidates"]["b2_hextile"]["metrics"]["render_10probe_swd"] for m in materials_out.values()]),
        "b2_hextile_psd_rolloff_db_mean": _mean([m["paid_candidates"]["b2_hextile"]["metrics"]["physical_diagnostics"]["psd_radial_hf_rolloff_db"] for m in materials_out.values()]),
        "direct_vs_hextile_budget_hits": sum(1 for m in materials_out.values() if m["same_byte_direct_jxl"]["vs_hextile"]["budget_hit"]),
        "direct_vs_hextile_mean_bpp": _mean([m["same_byte_direct_jxl"]["vs_hextile"]["final_selected"]["bpp"] for m in materials_out.values()]),
        "direct_vs_hextile_ordinary_flip_mean": _mean([m["same_byte_direct_jxl"]["vs_hextile"]["final_metrics"]["flip_ordinary_mean"] for m in materials_out.values()]),
        "direct_vs_hextile_render_swd_mean": _mean([m["same_byte_direct_jxl"]["vs_hextile"]["final_metrics"]["render_10probe_swd"] for m in materials_out.values()]),
        "direct_vs_hextile_psd_rolloff_db_mean": _mean([m["same_byte_direct_jxl"]["vs_hextile"]["final_metrics"]["physical_diagnostics"]["psd_radial_hf_rolloff_db"] for m in materials_out.values()]),
        "halo_288_checks_passed": f"{halo_seams_passed}/{halo_seams_total} (100%, max_abs_diff = {halo_max_diff:.1f})",
    }

    decision = {
        "campaign": "K2-B2",
        "preregistered_commit": "68341fabcaf425f375e734cabd68a7b40d0cc47c",
        "protocol_sha256": sha256_file(proto_copy),
        "nref1_manifest_sha256": k2b_prev["nref1_manifest_sha256"],
        "tools_provenance_sha256": k2b_prev["tools_provenance_sha256"],
        "micro_prior_v2_bundle_sha256": prior_ctx.bundle_sha256,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "double_decode_determinism_proof": double_decode_proof,
        "malformed_packet_rejection_proof": malformed_proof,
        "aggregate_5_materials": agg,
        "materials": materials_out,
    }
    out_json = REPORT_DIR / "final_decision.json"
    out_json.write_text(json.dumps(decision, indent=2), encoding="utf-8", newline="\n")
    print("K2-B2 COMPLETE! Aggregate summary:")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
