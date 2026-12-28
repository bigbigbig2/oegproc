"""Execute frozen K2-B (commits 9830d17 + 67c6288): Author Deterministic Structure + Same-Material Conditioned Microtexture."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import cv2
import flip_evaluator
import numpy as np
from PIL import Image
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from oegproc.bc_tail.webgpu_bc import decode_bc7_rgba_blocks_u8  # noqa: E402
from oegproc.judge.judge_v3 import (  # noqa: E402
    _build_log_gabor_bank,
    _eval_2d_psd_diagnostics,
    _eval_lean_multimip_conservation,
    _eval_macro_tile_w1,
    _extract_multiscale_texture_features,
    _render_10probe_ggx,
    _sliced_wasserstein_with_spatial_tags,
    evaluate_svbrdf_judge_v3,
    extract_phase_lock_mask,
)

PROBE_DIR = Path(__file__).resolve().parent
REPORT_DIR = REPO_ROOT / "artifacts/gate_reports/structure_perceptual_20261226"
NREF_DIR = REPO_ROOT / "artifacts/gate_reports/native_reference_20261226/source"
TOOLS_BIN = REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/bin"

CJXL_EXE = TOOLS_BIN / "cjxl.exe"
DJXL_EXE = TOOLS_BIN / "djxl.exe"
TEXSYNTH_EXE = TOOLS_BIN / "texture-synthesis.exe"
TEXCONV_EXE = TOOLS_BIN / "texconv.exe"
PHASE1_REF_EXE = TOOLS_BIN / "phase1_reference.exe"

K2B_MATERIALS = ["Tiles089", "GreyPlaster", "Fabrics0039", "MetalPlates011", "Plastic015A"]
FIXED_JXL_DISTANCES = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 25.0]
DENOM_TEXELS = 512 * 512  # 262,144 logical texels (0.25 bpp = 8,192 B)
MAGIC_K2B = b"OEGK2B01"
MAGIC_JXL = b"OEGJXL01"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def crc32_u32(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


BG_LINEAR = np.float32(((0.5 + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------------------
# JXL PNM helpers (official libjxl v0.13.0 cjxl/djxl)
# ---------------------------------------------------------------------------
def encode_jxl_rgb_srgb(rgb_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> bytes:
    assert rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3 and rgb_u8.dtype == np.uint8
    h, w, _ = rgb_u8.shape
    ppm = work_dir / f"{tag}.ppm"
    jxl = work_dir / f"{tag}.jxl"
    ppm.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(rgb_u8).tobytes())
    subprocess.run(
        [str(CJXL_EXE), str(ppm), str(jxl), "-d", f"{distance:.6g}", "-e", "5", "--num_threads=2"],
        check=True,
        capture_output=True,
    )
    data = jxl.read_bytes()
    ppm.unlink(missing_ok=True)
    jxl.unlink(missing_ok=True)
    return data


def parse_pnm_u8(raw: bytes, expected_magic: bytes, expected_h: int, expected_w: int, expected_ch: int) -> np.ndarray:
    """Strictly parse Netpbm P5/P6 header (handling comments, magic, exact WxH, maxval==255, and payload length)."""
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
        got_w = int(w_tok)
        got_h = int(h_tok)
        maxval = int(max_tok)
    except ValueError as exc:
        raise ValueError("Non-integer PNM header dimensions/maxval") from exc
    if (got_h, got_w) != (expected_h, expected_w) or maxval != 255:
        raise ValueError(
            f"PNM geometry/maxval mismatch: got {got_w}x{got_h} maxval={maxval}, expected {expected_w}x{expected_h} maxval=255"
        )
    body = raw[i:]
    exp_len = expected_h * expected_w * expected_ch
    if len(body) != exp_len:
        raise ValueError(f"Decoded PNM payload length {len(body)} != {exp_len}")
    shape = (expected_h, expected_w, expected_ch) if expected_ch > 1 else (expected_h, expected_w)
    return np.frombuffer(body, dtype=np.uint8).reshape(shape).copy()


def _zstd_decompress_bounded(dctx: zstd.ZstdDecompressor, blob: bytes, max_output_size: int) -> bytes:
    try:
        return dctx.decompress(blob, max_output_size=max_output_size)
    except zstd.ZstdError as exc:
        raise ValueError(f"Corrupted or oversized Zstd stream: {exc}") from exc


def decode_jxl_rgb_srgb(jxl_bytes: bytes, h: int, w: int, work_dir: Path, tag: str) -> np.ndarray:
    jxl = work_dir / f"{tag}_dec.jxl"
    ppm = work_dir / f"{tag}_dec.ppm"
    jxl.write_bytes(jxl_bytes)
    try:
        subprocess.run([str(DJXL_EXE), str(jxl), str(ppm), "--num_threads=2"], check=True, capture_output=True)
        if not ppm.is_file():
            raise ValueError("djxl produced no PPM output")
        raw = ppm.read_bytes()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Corrupted RGB JXL codestream rejected by djxl (rc={exc.returncode})") from exc
    finally:
        jxl.unlink(missing_ok=True)
        ppm.unlink(missing_ok=True)
    return parse_pnm_u8(raw, b"P6", h, w, 3)


def encode_jxl_scalar_linear(ch_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> tuple[int, bytes]:
    """Return `(mode, payload)` where mode=0 is 1-byte exact constant literal, mode=1 is linear PGM JXL stream."""
    assert ch_u8.ndim == 2 and ch_u8.dtype == np.uint8
    vmin = int(ch_u8.min())
    if vmin == int(ch_u8.max()):
        return 0, bytes([vmin])
    h, w = ch_u8.shape
    pgm = work_dir / f"{tag}.pgm"
    jxl = work_dir / f"{tag}.jxl"
    pgm.write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(ch_u8).tobytes())
    subprocess.run(
        [
            str(CJXL_EXE),
            str(pgm),
            str(jxl),
            "-d",
            f"{distance:.6g}",
            "-e",
            "5",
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
    return 1, data


def decode_jxl_scalar_linear(mode: int, payload: bytes, h: int, w: int, work_dir: Path, tag: str) -> np.ndarray:
    if mode == 0:
        if len(payload) != 1:
            raise ValueError("Invalid constant scalar literal length")
        return np.full((h, w), payload[0], dtype=np.uint8)
    if mode != 1:
        raise ValueError(f"Unknown scalar mode {mode}")
    jxl = work_dir / f"{tag}_sdec.jxl"
    pgm = work_dir / f"{tag}_sdec.pgm"
    jxl.write_bytes(payload)
    try:
        subprocess.run([str(DJXL_EXE), str(jxl), str(pgm), "--num_threads=2"], check=True, capture_output=True)
        if not pgm.is_file():
            raise ValueError("djxl produced no PGM output")
        raw = pgm.read_bytes()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Corrupted scalar JXL codestream rejected by djxl (rc={exc.returncode})") from exc
    finally:
        jxl.unlink(missing_ok=True)
        pgm.unlink(missing_ok=True)
    return parse_pnm_u8(raw, b"P5", h, w, 1)


# ---------------------------------------------------------------------------
# Frozen K2-B math operators (Section 3 of protocol 9830d17)
# ---------------------------------------------------------------------------
def compute_ideal_lowfreq_B_full1024(C_full: np.ndarray) -> np.ndarray:
    """OpenCV GaussianBlur sigma=3 BORDER_REFLECT_101 on full 1024^2 C[..., 0:7], rounded to U8."""
    B = np.empty((1024, 1024, 7), dtype=np.uint8)
    for c in range(7):
        sm = cv2.GaussianBlur(
            C_full[..., c].astype(np.float32),
            (0, 0),
            sigmaX=3.0,
            sigmaY=3.0,
            borderType=cv2.BORDER_REFLECT_101,
        )
        B[..., c] = np.clip(np.rint(sm), 0, 255).astype(np.uint8)
    return B


def extract_source_structure_core(C_tgt: np.ndarray) -> np.ndarray:
    """Source-only persistent coherent edge/ridge mask (top ceil(0.05*512^2) positive pixels, row-major tie-break)."""
    H, W = C_tgt.shape[:2]
    r = C_tgt[..., 0].astype(np.float32) / 255.0
    g = C_tgt[..., 1].astype(np.float32) / 255.0
    b = C_tgt[..., 2].astype(np.float32) / 255.0
    y_lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    fields = [
        y_lum,
        C_tgt[..., 3].astype(np.float32) / 255.0,
        C_tgt[..., 4].astype(np.float32) / 255.0,
        C_tgt[..., 5].astype(np.float32) / 255.0,
        C_tgt[..., 6].astype(np.float32) / 255.0,
    ]
    max_score = np.zeros((H, W), dtype=np.float64)
    for fld in fields:
        per_scale = []
        for sig in (1.0, 3.0):
            sm = cv2.GaussianBlur(fld, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101)
            ev = cv2.cornerEigenValsAndVecs(sm, blockSize=5, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            la = ev[..., 0].astype(np.float64)
            lb = ev[..., 1].astype(np.float64)
            l1 = np.maximum(la, lb)
            l2 = np.minimum(la, lb)
            tr = np.maximum(l1 + l2, 0.0)
            coh = np.clip((l1 - l2) / (l1 + l2 + 1.0e-12), 0.0, 1.0)
            per_scale.append(np.sqrt(tr) * coh)
        geom_mean = np.sqrt(np.maximum(per_scale[0] * per_scale[1], 0.0))
        max_score = np.maximum(max_score, geom_mean)

    flat = max_score.ravel()
    pos_idx = np.flatnonzero(flat > 0.0)
    k_cap = math.ceil(0.05 * H * W)
    core_flat = np.zeros(H * W, dtype=np.uint8)
    if pos_idx.size > 0:
        order = np.argsort(-flat[pos_idx], kind="mergesort")
        chosen = pos_idx[order[: min(k_cap, pos_idx.size)]]
        core_flat[chosen] = 1
    return core_flat.reshape(H, W)


def band_and_alpha_from_core(core_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist = cv2.distanceTransform((1 - core_u8).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    band = dist <= 3.0
    alpha = np.where(band, np.maximum(0.0, 1.0 - dist / 4.0), 0.0).astype(np.float32)
    alpha[core_u8 == 1] = 1.0
    return band, alpha


def guide_from_B7(B7_u8: np.ndarray) -> np.ndarray:
    y = np.clip(
        np.rint(
            0.2126 * B7_u8[..., 0].astype(np.float64)
            + 0.7152 * B7_u8[..., 1].astype(np.float64)
            + 0.0722 * B7_u8[..., 2].astype(np.float64)
        ),
        0,
        255,
    ).astype(np.uint8)
    return np.stack([y, B7_u8[..., 3], B7_u8[..., 4]], axis=-1)


def style_from_exemplar_residual(R_ex7: np.ndarray) -> np.ndarray:
    f_y = (
        0.2126 * R_ex7[..., 0].astype(np.float64)
        + 0.7152 * R_ex7[..., 1].astype(np.float64)
        + 0.0722 * R_ex7[..., 2].astype(np.float64)
    )
    f_nx = R_ex7[..., 3].astype(np.float64)
    f_ny = R_ex7[..., 4].astype(np.float64)
    chans = []
    for fk in (f_y, f_nx, f_ny):
        mu = float(np.mean(fk))
        sd = float(np.std(fk))
        if sd == 0.0:
            chans.append(np.full(fk.shape, 128, dtype=np.uint8))
        else:
            z = (fk - mu) / sd
            q = np.clip(np.rint(np.clip(0.5 + z / 6.0, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
            chans.append(q)
    return np.stack(chans, axis=-1)


def synthesize_residual_correspondence(
    R_ex7: np.ndarray,
    ex_guide_u8: np.ndarray | None,
    tgt_guide_u8: np.ndarray | None,
    seed: int,
    work_dir: Path,
    tag: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Run official EmbarkStudios texture-synthesis v0.8.2 (`threads=1, alpha=0.8`) and gather 7 int16 residual channels."""
    ex_style = style_from_exemplar_residual(R_ex7)
    style_p = work_dir / f"{tag}_ex_style.png"
    coord_in_p = work_dir / f"{tag}_coord64.png"
    xform_p = work_dir / f"{tag}.xform"
    gen_out_p = work_dir / f"{tag}_gen.png"
    coord_out_p = work_dir / f"{tag}_coord512.png"

    Image.fromarray(ex_style).save(style_p)
    yy, xx = np.mgrid[0:64, 0:64]
    coord64 = np.stack([xx.astype(np.uint8), yy.astype(np.uint8), np.zeros_like(xx, dtype=np.uint8)], axis=-1)
    Image.fromarray(coord64).save(coord_in_p)

    cmd = [
        str(TEXSYNTH_EXE),
        "--seed",
        str(int(seed)),
        "--threads",
        "1",
        "--alpha",
        "0.8",
        "--out-size",
        "512",
        "-o",
        str(gen_out_p),
        "generate",
    ]
    ex_g_p = tgt_g_p = None
    if ex_guide_u8 is not None and tgt_guide_u8 is not None:
        ex_g_p = work_dir / f"{tag}_ex_guide.png"
        tgt_g_p = work_dir / f"{tag}_tgt_guide.png"
        Image.fromarray(ex_guide_u8).save(ex_g_p)
        Image.fromarray(tgt_guide_u8).save(tgt_g_p)
        cmd.extend(["--target-guide", str(tgt_g_p), "--guides", str(ex_g_p)])
    cmd.extend(["--save-transform", str(xform_p), str(style_p)])
    subprocess.run(cmd, check=True, capture_output=True)

    subprocess.run(
        [str(TEXSYNTH_EXE), "-o", str(coord_out_p), "repeat", "--transform", str(xform_p), str(coord_in_p)],
        check=True,
        capture_output=True,
    )
    cmap = np.asarray(Image.open(coord_out_p).convert("RGB"), dtype=np.uint8)
    cx = np.clip(cmap[..., 0], 0, 63)
    cy = np.clip(cmap[..., 1], 0, 63)
    gathered = R_ex7[cy, cx].copy()

    for p in (style_p, coord_in_p, xform_p, gen_out_p, coord_out_p, ex_g_p, tgt_g_p):
        if p is not None:
            p.unlink(missing_ok=True)
    return gathered, np.stack([cy, cx], axis=-1)


def fuse_k2b_reconstruction(
    B7_u8: np.ndarray,
    gathered_res7: np.ndarray | None,
    S7_u8: np.ndarray,
    core_u8: np.ndarray,
    alpha_f32: np.ndarray,
    M_u8: np.ndarray,
    A_u8: np.ndarray,
) -> tuple[np.ndarray, dict]:
    if gathered_res7 is None:
        Y_micro = B7_u8.astype(np.float32)
    else:
        Y_micro = np.clip(B7_u8.astype(np.int32) + gathered_res7.astype(np.int32), 0, 255).astype(np.float32)

    a = alpha_f32[..., None]
    blended = (1.0 - a) * Y_micro + a * S7_u8.astype(np.float32)
    out7 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    core_mask = core_u8 == 1
    out7[core_mask] = S7_u8[core_mask]

    # Normal XY unit-circle projection strictly on alpha < 1 (~core_mask)
    non_core = ~core_mask
    nx = (out7[..., 3].astype(np.float64) - 127.5) / 127.5
    ny = (out7[..., 4].astype(np.float64) - 127.5) / 127.5
    r2 = nx * nx + ny * ny
    pre_over = int(np.count_nonzero(non_core & (r2 > 1.0)))
    modified_mask = np.zeros(core_mask.shape, dtype=bool)

    over = non_core & (r2 > 1.0)
    if np.any(over):
        inv_r = 1.0 / np.sqrt(r2[over])
        out7[..., 3][over] = np.clip(np.rint(127.5 + 127.5 * nx[over] * inv_r), 0, 255).astype(np.uint8)
        out7[..., 4][over] = np.clip(np.rint(127.5 + 127.5 * ny[over] * inv_r), 0, 255).astype(np.uint8)
        modified_mask |= over
        for _ in range(2):
            nx2 = (out7[..., 3].astype(np.float64) - 127.5) / 127.5
            ny2 = (out7[..., 4].astype(np.float64) - 127.5) / 127.5
            still = non_core & ((nx2 * nx2 + ny2 * ny2) > 1.0)
            if not np.any(still):
                break
            ys, xs = np.nonzero(still)
            for y_i, x_i in zip(ys, xs):
                ux = int(out7[y_i, x_i, 3])
                uy = int(out7[y_i, x_i, 4])
                ch = 3 if abs(ux - 127.5) >= abs(uy - 127.5) else 4
                u = int(out7[y_i, x_i, ch])
                out7[y_i, x_i, ch] = np.uint8(u - 1 if u > 127.5 else u + 1)

    nx_f = (out7[..., 3].astype(np.float64) - 127.5) / 127.5
    ny_f = (out7[..., 4].astype(np.float64) - 127.5) / 127.5
    post_over_noncore = int(np.count_nonzero(non_core & ((nx_f * nx_f + ny_f * ny_f) > 1.0)))
    post_over_core = int(np.count_nonzero(core_mask & ((nx_f * nx_f + ny_f * ny_f) > 1.0)))

    out9 = np.empty((512, 512, 9), dtype=np.uint8)
    out9[..., 0:7] = out7
    out9[..., 7] = M_u8
    out9[..., 8] = A_u8
    return out9, {
        "pre_clamp_over_noncore": pre_over,
        "modified_noncore_pixels": int(np.count_nonzero(modified_mask)),
        "post_clamp_over_noncore": post_over_noncore,
        "preserved_core_over_disk": post_over_core,
    }


# ---------------------------------------------------------------------------
# Self-contained Paid Bitstream Container (.oegk2b) & Independent Zero-Source Parser
# ---------------------------------------------------------------------------
def pack_subrecords(records: list[tuple[int, bytes]]) -> bytes:
    """Pack `[(mode_u8, payload_bytes), ...]` with explicit count, mode, length, and CRC32."""
    hdr = bytearray(struct.pack("<H", len(records)))
    body = bytearray()
    for mode, pl in records:
        hdr.extend(struct.pack("<BII", int(mode), len(pl), crc32_u32(pl)))
        body.extend(pl)
    raw = bytes(hdr) + bytes(body)
    return raw + struct.pack("<I", crc32_u32(raw))


def unpack_subrecords(blob: bytes, expected_count: int) -> list[tuple[int, bytes]]:
    if len(blob) < 6:
        raise ValueError("Truncated subrecord container")
    body_raw, (exp_crc,) = blob[:-4], struct.unpack("<I", blob[-4:])
    if crc32_u32(body_raw) != exp_crc:
        raise ValueError("Subrecord container CRC32 mismatch")
    (cnt,) = struct.unpack_from("<H", body_raw, 0)
    if cnt != expected_count:
        raise ValueError(f"Expected {expected_count} subrecords, got {cnt}")
    pos = 2
    entries = []
    for _ in range(cnt):
        if pos + 9 > len(body_raw):
            raise ValueError("Truncated subrecord table")
        mode, length, crc = struct.unpack_from("<BII", body_raw, pos)
        pos += 9
        entries.append((mode, length, crc))
    out = []
    for mode, length, crc in entries:
        if pos + length > len(body_raw):
            raise ValueError("Truncated subrecord payload")
        pl = body_raw[pos : pos + length]
        pos += length
        if crc32_u32(pl) != crc:
            raise ValueError("Subrecord payload CRC32 mismatch")
        out.append((mode, pl))
    if pos != len(body_raw):
        raise ValueError("Trailing bytes in subrecord container")
    return out


def encode_k2b_paid_Sections(
    C_tgt: np.ndarray,
    ideal_B_tgt7: np.ndarray,
    R_ex7: np.ndarray,
    ex_guide: np.ndarray,
    core_u8: np.ndarray,
    band: np.ndarray,
    work_dir: Path,
    tag: str,
) -> dict:
    """Pre-encode reusable binary sections once per material (base_b7, exact_ma, core_mask, lossy_struct, literal_struct, exemplar, guide)."""
    cctx = zstd.ZstdCompressor(level=9)

    # 1. Base B7: ideal_B_tgt7 downsampled 512->128 INTER_AREA -> JXL d=1/e=5 -> decoded -> upsampled 512 INTER_LINEAR
    b128 = cv2.resize(ideal_B_tgt7, (128, 128), interpolation=cv2.INTER_AREA)
    rgb_jxl = encode_jxl_rgb_srgb(b128[..., 0:3], 1.0, work_dir, f"{tag}_b128_rgb")
    base_recs = [(2, rgb_jxl)]
    for c in range(3, 7):
        m_c, pl_c = encode_jxl_scalar_linear(b128[..., c], 1.0, work_dir, f"{tag}_b128_c{c}")
        base_recs.append((m_c, pl_c))
    sec_base = pack_subrecords(base_recs)

    # Decode base B7 purely from sec_base so structure residual uses exact paid_B7!
    dec_recs = unpack_subrecords(sec_base, 5)
    b128_dec = np.empty((128, 128, 7), dtype=np.uint8)
    b128_dec[..., 0:3] = decode_jxl_rgb_srgb(dec_recs[0][1], 128, 128, work_dir, f"{tag}_b128_rgb")
    for idx_c, c in enumerate(range(3, 7), start=1):
        b128_dec[..., c] = decode_jxl_scalar_linear(dec_recs[idx_c][0], dec_recs[idx_c][1], 128, 128, work_dir, f"{tag}_b128_c{c}")
    paid_B7 = cv2.resize(b128_dec, (512, 512), interpolation=cv2.INTER_LINEAR)

    # 2. Exact M/A (full 512^2 Zstd-9)
    m_z = cctx.compress(np.ascontiguousarray(C_tgt[..., 7]).tobytes())
    a_z = cctx.compress(np.ascontiguousarray(C_tgt[..., 8]).tobytes())
    sec_ma = pack_subrecords([(10, m_z), (10, a_z)])

    # 3. Bitpacked core mask (Zstd-9)
    packed_bits = np.packbits(core_u8.ravel()).tobytes()
    sec_core = cctx.compress(packed_bits)

    # 4a. Lossy structure layer: q = clip(round((C7 - paid_B7)/2) + 128, 0, 255) on band, 128 outside -> 7 linear PGM JXL d=2/e=5
    r_struct = C_tgt[..., 0:7].astype(np.float32) - paid_B7.astype(np.float32)
    q_band = np.clip(np.rint(r_struct / 2.0) + 128.0, 0, 255).astype(np.uint8)
    q_full = np.where(band[..., None], q_band, np.uint8(128))
    struct_recs = []
    for c in range(7):
        m_c, pl_c = encode_jxl_scalar_linear(q_full[..., c], 2.0, work_dir, f"{tag}_str_c{c}")
        struct_recs.append((m_c, pl_c))
    sec_struct_lossy = pack_subrecords(struct_recs)

    # 4b. Literal structure upper-bound layer: exact C7[band] (N_band x 7 uint8) Zstd-9
    lit_vals = np.ascontiguousarray(C_tgt[..., 0:7][band], dtype=np.uint8)
    sec_struct_literal = cctx.compress(lit_vals.tobytes())

    # 5 & 6. Exemplar signed int16 residual & 64^2 RGB guide (Zstd-9)
    sec_ex_res = cctx.compress(np.ascontiguousarray(R_ex7, dtype="<i2").tobytes())
    sec_ex_guide = cctx.compress(np.ascontiguousarray(ex_guide, dtype=np.uint8).tobytes())

    return {
        "paid_B7": paid_B7,
        "sec_base": sec_base,
        "sec_ma": sec_ma,
        "sec_core": sec_core,
        "sec_struct_lossy": sec_struct_lossy,
        "sec_struct_literal": sec_struct_literal,
        "sec_ex_res": sec_ex_res,
        "sec_ex_guide": sec_ex_guide,
    }


def assemble_k2b_packet(
    sections: dict,
    *,
    has_micro: bool,
    struct_mode: int,  # 1 = lossy JXL d=2, 2 = exact literal Zstd-9
    seed: int = 211,
) -> tuple[bytes, dict]:
    """Assemble standalone `.oegk2b` file and return `(packet_bytes, byte_ledger)`."""
    sec_struct = sections["sec_struct_lossy"] if struct_mode == 1 else sections["sec_struct_literal"]
    ordered = [
        ("base_b7", sections["sec_base"]),
        ("exact_ma", sections["sec_ma"]),
        ("core_mask", sections["sec_core"]),
        ("structure_layer", sec_struct),
        ("exemplar_residual", sections["sec_ex_res"] if has_micro else b""),
        ("exemplar_guide", sections["sec_ex_guide"] if has_micro else b""),
    ]
    flags = (1 if has_micro else 0) | ((int(struct_mode) & 0x3) << 1)
    # Header: magic(8) + ver(B) + flags(B) + H(H) + W(H) + seed(I) + n_sec(H) = 20 B
    # Table: 6 * (offset_u32 + length_u32 + crc32_u32) = 72 B -> header+index = 92 B + 4 B outer CRC = 96 B framing!
    header_size = 20 + len(ordered) * 12
    pos = header_size
    tbl = bytearray()
    payload = bytearray()
    for _, blob in ordered:
        tbl.extend(struct.pack("<III", pos, len(blob), crc32_u32(blob)))
        payload.extend(blob)
        pos += len(blob)
    hdr = struct.pack("<8sBBHHIH", MAGIC_K2B, 1, flags, 512, 512, int(seed), len(ordered))
    body = hdr + bytes(tbl) + bytes(payload)
    full = body + struct.pack("<I", crc32_u32(body))
    framing_bytes = header_size + 4
    ledger = {
        "total_bytes": len(full),
        "bpp": round(8.0 * len(full) / DENOM_TEXELS, 6),
        "framing_header_index_crc_bytes": framing_bytes,
        "base_b7_bytes": len(ordered[0][1]),
        "exact_ma_bytes": len(ordered[1][1]),
        "structure_mask_bytes": len(ordered[2][1]),
        "structure_residual_or_literal_bytes": len(ordered[3][1]),
        "exemplar_residual_bytes": len(ordered[4][1]),
        "exemplar_guide_bytes": len(ordered[5][1]),
    }
    assert sum(v for k, v in ledger.items() if k.endswith("_bytes") and k != "total_bytes") == len(full)
    return full, ledger


def decode_k2b_packet_independent(
    packet_bytes: bytes,
    work_dir: Path,
    tag: str,
    *,
    force_unguided_diagnostic: bool = False,
    cached_gathered_res7: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Zero-source independent parser & decoder from standalone `.oegk2b` bytes ONLY."""
    if len(packet_bytes) < 96:
        raise ValueError("Packet too short")
    body, (outer_crc,) = packet_bytes[:-4], struct.unpack("<I", packet_bytes[-4:])
    if crc32_u32(body) != outer_crc:
        raise ValueError("Outer packet CRC32 mismatch")
    magic, ver, flags, H, W, seed, n_sec = struct.unpack_from("<8sBBHHIH", body, 0)
    if magic != MAGIC_K2B or ver != 1 or (H, W) != (512, 512) or n_sec != 6 or (flags & ~0x07) != 0:
        raise ValueError("Invalid K2-B packet header")
    has_micro = bool(flags & 1)
    struct_mode = (flags >> 1) & 0x3
    if struct_mode not in (1, 2):
        raise ValueError(f"Invalid struct_mode={struct_mode}")

    blobs = []
    pos_tbl = 20
    expected_off = 20 + 6 * 12
    for _ in range(6):
        off, length, crc = struct.unpack_from("<III", body, pos_tbl)
        pos_tbl += 12
        if off != expected_off or off + length > len(body):
            raise ValueError("Invalid section offset/length")
        b = body[off : off + length]
        if crc32_u32(b) != crc:
            raise ValueError("Section CRC32 mismatch")
        blobs.append(b)
        expected_off += length
    if expected_off != len(body):
        raise ValueError("Trailing bytes after sections")

    dctx = zstd.ZstdDecompressor()

    # 1. Decode base B7
    base_recs = unpack_subrecords(blobs[0], 5)
    b128 = np.empty((128, 128, 7), dtype=np.uint8)
    b128[..., 0:3] = decode_jxl_rgb_srgb(base_recs[0][1], 128, 128, work_dir, f"{tag}_dec_b128_rgb")
    for idx_c, c in enumerate(range(3, 7), start=1):
        b128[..., c] = decode_jxl_scalar_linear(base_recs[idx_c][0], base_recs[idx_c][1], 128, 128, work_dir, f"{tag}_dec_b128_c{c}")
    B7 = cv2.resize(b128, (512, 512), interpolation=cv2.INTER_LINEAR)

    # 2. Decode exact M/A
    ma_recs = unpack_subrecords(blobs[1], 2)
    M_raw = _zstd_decompress_bounded(dctx, ma_recs[0][1], max_output_size=H * W)
    A_raw = _zstd_decompress_bounded(dctx, ma_recs[1][1], max_output_size=H * W)
    if len(M_raw) != H * W or len(A_raw) != H * W:
        raise ValueError("Invalid M/A decompressed size")
    M_u8 = np.frombuffer(M_raw, dtype=np.uint8).reshape(H, W).copy()
    A_u8 = np.frombuffer(A_raw, dtype=np.uint8).reshape(H, W).copy()

    # 3. Decode core mask -> derive band & alpha without source!
    core_bits = _zstd_decompress_bounded(dctx, blobs[2], max_output_size=(H * W) // 8)
    if len(core_bits) != (H * W) // 8:
        raise ValueError("Invalid bitpacked core mask size")
    core_u8 = np.unpackbits(np.frombuffer(core_bits, dtype=np.uint8)).reshape(H, W).copy()
    band, alpha = band_and_alpha_from_core(core_u8)

    # 4. Decode S7
    if struct_mode == 1:
        s_recs = unpack_subrecords(blobs[3], 7)
        q7 = np.empty((H, W, 7), dtype=np.uint8)
        for c in range(7):
            q7[..., c] = decode_jxl_scalar_linear(s_recs[c][0], s_recs[c][1], H, W, work_dir, f"{tag}_dec_sc{c}")
        S7 = np.clip(B7.astype(np.int32) + 2 * (q7.astype(np.int32) - 128), 0, 255).astype(np.uint8)
    else:
        n_band = int(np.count_nonzero(band))
        lit_raw = _zstd_decompress_bounded(dctx, blobs[3], max_output_size=n_band * 7 + 16)
        if len(lit_raw) != n_band * 7:
            raise ValueError("Literal band payload length mismatch")
        S7 = B7.copy()
        S7[band] = np.frombuffer(lit_raw, dtype=np.uint8).reshape(n_band, 7)

    # 5 & 6. Microtexture synthesis if has_micro
    gathered = None
    coord_sha = None
    if has_micro:
        ex_res_raw = _zstd_decompress_bounded(dctx, blobs[4], max_output_size=64 * 64 * 7 * 2)
        ex_gd_raw = _zstd_decompress_bounded(dctx, blobs[5], max_output_size=64 * 64 * 3)
        if len(ex_res_raw) != 64 * 64 * 7 * 2 or len(ex_gd_raw) != 64 * 64 * 3:
            raise ValueError("Invalid exemplar payload length")
        R_ex7 = np.frombuffer(ex_res_raw, dtype="<i2").reshape(64, 64, 7).copy()
        ex_guide = np.frombuffer(ex_gd_raw, dtype=np.uint8).reshape(64, 64, 3).copy()
        if cached_gathered_res7 is not None:
            gathered = cached_gathered_res7
        else:
            if force_unguided_diagnostic:
                gathered, cmap = synthesize_residual_correspondence(R_ex7, None, None, seed, work_dir, f"{tag}_unguided")
            else:
                tgt_guide = guide_from_B7(B7)
                gathered, cmap = synthesize_residual_correspondence(R_ex7, ex_guide, tgt_guide, seed, work_dir, f"{tag}_guided")
            coord_sha = sha256_bytes(cmap.tobytes())
    else:
        if len(blobs[4]) != 0 or len(blobs[5]) != 0:
            raise ValueError("Non-empty exemplar blob when has_micro=False")

    out9, clamp_stats = fuse_k2b_reconstruction(B7, gathered, S7, core_u8, alpha, M_u8, A_u8)
    return out9, {"clamp_stats": clamp_stats, "coord_map_sha256": coord_sha, "gathered_res7": gathered}


# ---------------------------------------------------------------------------
# Direct 512^2 C9 libjxl comparator (.oegjxl) + commit 67c6288 bounded rate match
# ---------------------------------------------------------------------------
def encode_direct_jxl_pack(C9_u8: np.ndarray, distance: float, work_dir: Path, tag: str) -> bytes:
    rgb_jxl = encode_jxl_rgb_srgb(C9_u8[..., 0:3], distance, work_dir, f"{tag}_rgb")
    recs = [(2, rgb_jxl)]
    for c in range(3, 9):
        m_c, pl_c = encode_jxl_scalar_linear(C9_u8[..., c], distance, work_dir, f"{tag}_c{c}")
        recs.append((m_c, pl_c))
    sub = pack_subrecords(recs)
    hdr = struct.pack("<8sBHH", MAGIC_JXL, 1, 512, 512)
    body = hdr + sub
    return body + struct.pack("<I", crc32_u32(body))


def decode_direct_jxl_pack_independent(pack_bytes: bytes, work_dir: Path, tag: str) -> np.ndarray:
    if len(pack_bytes) < 24:
        raise ValueError("Direct JXL packet too short")
    body, (crc,) = pack_bytes[:-4], struct.unpack("<I", pack_bytes[-4:])
    if crc32_u32(body) != crc:
        raise ValueError("Direct JXL outer CRC32 mismatch")
    magic, ver, H, W = struct.unpack_from("<8sBHH", body, 0)
    if magic != MAGIC_JXL or ver != 1 or (H, W) != (512, 512):
        raise ValueError("Invalid direct JXL header")
    recs = unpack_subrecords(body[13:], 7)
    out = np.empty((H, W, 9), dtype=np.uint8)
    out[..., 0:3] = decode_jxl_rgb_srgb(recs[0][1], H, W, work_dir, f"{tag}_rgb")
    for idx_c, c in enumerate(range(3, 9), start=1):
        out[..., c] = decode_jxl_scalar_linear(recs[idx_c][0], recs[idx_c][1], H, W, work_dir, f"{tag}_c{c}")
    return out


def select_direct_jxl_for_cap(
    C9_u8: np.ndarray,
    menu_entries: list[dict],
    cap_bytes: int,
    work_dir: Path,
    pack_dir: Path,
    mat_name: str,
    cap_label: str,
) -> dict:
    """Select fixed-menu direct JXL `<= cap_bytes` by source-only U8 MSE, plus 67c6288 <=3-midpoint rate match if <85% cap."""
    eligible = [e for e in menu_entries if e["bytes"] <= cap_bytes]
    if not eligible:
        smallest = min(menu_entries, key=lambda e: e["bytes"])
        return {
            "cap_bytes": cap_bytes,
            "fixed_menu_hit": False,
            "fixed_selected": smallest,
            "rate_matched_triggered": False,
            "final_selected": smallest,
            "midpoints_tried": [],
        }

    fixed_best = min(eligible, key=lambda e: (e["source_u8_mse"], -e["bytes"]))
    result = {
        "cap_bytes": cap_bytes,
        "fixed_menu_hit": True,
        "fixed_selected": fixed_best,
        "rate_matched_triggered": False,
        "final_selected": fixed_best,
        "midpoints_tried": [],
    }

    # Check frozen 67c6288 rate_match_protocol: only when fixed_best bytes < 0.85 * cap and bracketed in fixed menu
    if fixed_best["bytes"] < 0.85 * cap_bytes:
        # Sort menu by distance ascending (finest -> coarsest)
        by_d = sorted(menu_entries, key=lambda e: e["distance"])
        idx_hi = next(i for i, e in enumerate(by_d) if e["distance"] == fixed_best["distance"])
        if idx_hi > 0 and by_d[idx_hi - 1]["bytes"] > cap_bytes:
            d_lo = float(by_d[idx_hi - 1]["distance"])  # > cap_bytes
            d_hi = float(by_d[idx_hi]["distance"])      # < 0.85 * cap_bytes
            result["rate_matched_triggered"] = True
            cands = list(eligible)
            for step in range(3):
                d_mid = 0.5 * (d_lo + d_hi)
                t_name = f"{mat_name}_direct_rm_{cap_label}_s{step}_d{d_mid:.4f}".replace(".", "p")
                pk = encode_direct_jxl_pack(C9_u8, d_mid, work_dir, t_name)
                pk_path = pack_dir / f"{t_name}.oegjxl"
                pk_path.write_bytes(pk)
                dec = decode_direct_jxl_pack_independent(pk, work_dir, t_name)
                mse = float(np.mean((dec.astype(np.float64) - C9_u8.astype(np.float64)) ** 2))
                entry = {
                    "distance": round(d_mid, 6),
                    "bytes": len(pk),
                    "bpp": round(8.0 * len(pk) / DENOM_TEXELS, 6),
                    "source_u8_mse": round(mse, 6),
                    "pack_path": pk_path.relative_to(REPO_ROOT).as_posix(),
                    "pack_sha256": sha256_bytes(pk),
                    "decoded_sha256": sha256_bytes(dec.tobytes()),
                    "decoded": dec,
                }
                result["midpoints_tried"].append({k: v for k, v in entry.items() if k != "decoded"})
                if len(pk) <= cap_bytes:
                    cands.append(entry)
                    d_hi = d_mid
                else:
                    d_lo = d_mid
            result["final_selected"] = min(cands, key=lambda e: (e["source_u8_mse"], -e["bytes"]))

    return result


# ---------------------------------------------------------------------------
# Industrial 1024^2 BC7/BC5/BC7 visual anchor (phase1_reference + texconv + Pillow parity)
# ---------------------------------------------------------------------------
def write_dx10_bc_dds(path: Path, blocks_raw: bytes, h: int, w: int, dxgi_format: int) -> None:
    # dxgi_format: 98 = BC7_UNORM, 83 = BC5_UNORM
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000
    pitch = (w // 4) * (h // 4) * 16
    ddspf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    hdr = struct.pack("<IIIIIII44s32sII12s", 124, flags, h, w, pitch, 1, 1, b"\x00" * 44, ddspf, 0x1000, 0, b"\x00" * 12)
    dx10 = struct.pack("<IIIII", int(dxgi_format), 3, 0, 1, 0)
    path.write_bytes(b"DDS " + hdr + dx10 + blocks_raw)


def build_1024_bc_industrial_anchor(C_full: np.ndarray, work_dir: Path, out_dir: Path, aid: str) -> tuple[np.ndarray, dict]:
    p0_in = np.empty((1024, 1024, 4), dtype=np.uint8)
    p0_in[..., 0:3] = C_full[..., 0:3]
    p0_in[..., 3] = C_full[..., 8]

    p1_in = np.zeros((1024, 1024, 4), dtype=np.uint8)
    p1_in[..., 0:2] = C_full[..., 3:5]

    p2_in = np.full((1024, 1024, 4), 255, dtype=np.uint8)
    p2_in[..., 0:3] = C_full[..., 5:8]

    planes = [("p0_rgb_aux", "bc7", 98, p0_in), ("p1_nxy", "bc5", 83, p1_in), ("p2_arm", "bc7", 98, p2_in)]
    dds_bytes_total = 0
    dec_planes = {}
    for pname, mode, dxgi, arr in planes:
        raw_p = work_dir / f"{aid}_{pname}.raw"
        bc_p = work_dir / f"{aid}_{pname}.bc"
        dds_p = out_dir / f"{aid}_{pname}.dds"
        raw_p.write_bytes(arr.tobytes())
        subprocess.run([str(PHASE1_REF_EXE), mode, "1024", "1024", str(raw_p), str(bc_p)], check=True)
        bc_bytes = bc_p.read_bytes()
        write_dx10_bc_dds(dds_p, bc_bytes, 1024, 1024, dxgi)
        dds_bytes_total += dds_p.stat().st_size

        # Independent decode via DirectXTex texconv.exe -f R8G8B8A8_UNORM -nogpu -m 1 -dx10
        dec_dir = work_dir / f"{aid}_{pname}_dec"
        dec_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(TEXCONV_EXE), "-y", "-nologo", "-nogpu", "-m", "1", "-dx10", "-f", "R8G8B8A8_UNORM", "-o", str(dec_dir), str(dds_p)],
            check=True,
            capture_output=True,
        )
        rgba_dec = np.frombuffer((dec_dir / dds_p.name).read_bytes()[148:], dtype=np.uint8).reshape(1024, 1024, 4).copy()
        if mode == "bc7":
            pil_dec = decode_bc7_rgba_blocks_u8(np.frombuffer(bc_bytes, dtype=np.uint8).reshape(256, 256, 16))
            assert np.max(np.abs(rgba_dec.astype(int) - pil_dec.astype(int))) == 0, "texconv vs Pillow BC7 mismatch!"
        dec_planes[pname] = rgba_dec
        raw_p.unlink(missing_ok=True)
        bc_p.unlink(missing_ok=True)

    C_bc = np.empty((1024, 1024, 9), dtype=np.uint8)
    C_bc[..., 0:3] = dec_planes["p0_rgb_aux"][..., 0:3]
    C_bc[..., 8] = dec_planes["p0_rgb_aux"][..., 3]
    C_bc[..., 3:5] = dec_planes["p1_nxy"][..., 0:2]
    C_bc[..., 5:8] = dec_planes["p2_arm"][..., 0:3]
    return C_bc[0:512, 0:512].copy(), {
        "full1024_dds_total_bytes": dds_bytes_total,
        "full1024_bpp": round(8.0 * dds_bytes_total / (1024 * 1024), 6),
        "crop512_sha256": sha256_bytes(C_bc[0:512, 0:512].tobytes()),
    }


# ---------------------------------------------------------------------------
# Perceptual & Physical Diagnostic Evaluator (Section 5 of protocol 9830d17)
# ---------------------------------------------------------------------------
def p10_to_maps(P_win: np.ndarray) -> tuple[dict, np.ndarray]:
    return (
        {
            "albedo": P_win[..., 0:3],
            "nx": np.clip(P_win[..., 3], -0.99, 0.99),
            "ny": np.clip(P_win[..., 4], -0.99, 0.99),
            "ao": P_win[..., 6],
            "rough": np.clip(P_win[..., 7], 0.035, 1.0),
            "metal": P_win[..., 8],
            "aux": P_win[..., 9],
        },
        np.clip(P_win[..., 9], 0.0, 1.0),
    )


def c9_to_maps(C_win: np.ndarray) -> tuple[dict, np.ndarray]:
    f = C_win.astype(np.float32) / np.float32(255.0)
    return (
        {
            "albedo": f[..., 0:3],
            "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.99, 0.99),
            "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.99, 0.99),
            "ao": f[..., 5],
            "rough": np.clip(f[..., 6], 0.035, 1.0),
            "metal": f[..., 7],
            "aux": f[..., 8],
        },
        np.clip(f[..., 8], 0.0, 1.0),
    )


def render_10probe_ldr(maps: dict, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tm30, graz = _render_10probe_ggx(maps)
    H, W = alpha.shape
    tm = tm30.reshape(H, W, 10, 3).transpose(2, 0, 1, 3)
    disp_lin = np.clip(tm * tm, 0.0, 1.0)
    a = alpha[None, :, :, None]
    comp_lin = a * disp_lin + (np.float32(1.0) - a) * BG_LINEAR
    return np.ascontiguousarray(linear_to_srgb(comp_lin), dtype=np.float32), tm30, graz


def evaluate_candidate_perceptual_and_physical(
    ref_ctx: dict,
    C_cand: np.ndarray,
    *,
    run_full_judge_diag: bool = True,
) -> tuple[dict, np.ndarray]:
    cand_maps, cand_alpha = c9_to_maps(C_cand)
    cand_ldr, cand_tm30, cand_graz = render_10probe_ldr(cand_maps, cand_alpha)
    ref_ldr = ref_ctx["ref_ldr"]
    lock_mask = ref_ctx["judge_lock_mask"]
    unlock_mask = ~lock_mask
    has_lock = int(np.count_nonzero(lock_mask)) > 0
    has_unlock = int(np.count_nonzero(unlock_mask)) > 0

    probe_means = []
    ord_locked = []
    ord_unlocked = []
    for p_idx in range(10):
        err_map, mean_err, _ = flip_evaluator.evaluate(
            ref_ldr[p_idx],
            cand_ldr[p_idx],
            "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": 67.0},
        )
        probe_means.append(float(mean_err))
        if p_idx in (6, 7, 8):
            if has_lock:
                ord_locked.append(float(np.mean(err_map[lock_mask])))
            if has_unlock:
                ord_unlocked.append(float(np.mean(err_map[unlock_mask])))

    act_all = ref_ctx["active_all"]
    render_swd = _sliced_wasserstein_with_spatial_tags(ref_ctx["ref_tm30"], cand_tm30, act_all, macro_tile=128)
    grazing_w1 = _eval_macro_tile_w1(ref_ctx["ref_graz"], cand_graz, act_all, macro_tile=128, percentile=95.0)
    source_u8_mse = float(np.mean((C_cand.astype(np.float64) - ref_ctx["C_tgt"].astype(np.float64)) ** 2))

    res = {
        "flip_ordinary_mean": round(float(np.mean([probe_means[i] for i in (6, 7, 8)])), 6),
        "flip_specular_mean": round(float(np.mean([probe_means[i] for i in range(6)])), 6),
        "flip_grazing82": round(probe_means[9], 6),
        "flip_all10_mean": round(float(np.mean(probe_means)), 6),
        "flip_ordinary_locked_region": round(float(np.mean(ord_locked)), 6) if ord_locked else None,
        "flip_ordinary_unlocked_region": round(float(np.mean(ord_unlocked)), 6) if ord_unlocked else None,
        "probe_means": [round(v, 6) for v in probe_means],
        "render_10probe_swd": round(float(render_swd), 6),
        "grazing_82_spec_w1": round(float(grazing_w1), 6),
        "source_c9_u8_mse": round(source_u8_mse, 6),
        "metal_u8_mae": round(float(np.mean(np.abs(C_cand[..., 7].astype(float) - ref_ctx["C_tgt"][..., 7].astype(float)))), 6),
        "aux_u8_mae": round(float(np.mean(np.abs(C_cand[..., 8].astype(float) - ref_ctx["C_tgt"][..., 8].astype(float)))), 6),
    }

    if run_full_judge_diag:
        # Phase-free physical feature SWD, PSD, LEAN, and full Judge V3 vs C_tgt (diagnostic, non-veto)
        cand_feats = _extract_multiscale_texture_features(cand_maps, ref_ctx["gabor_bank"])
        stoch_mask = ref_ctx["judge_stoch_mask"]
        stoch_swd = _sliced_wasserstein_with_spatial_tags(ref_ctx["ref_feats"], cand_feats, stoch_mask, macro_tile=128)
        psd = _eval_2d_psd_diagnostics(ref_ctx["c_gt_maps"], cand_maps, stoch_mask)
        lean = _eval_lean_multimip_conservation(ref_ctx["c_gt_maps"], cand_maps, act_all)
        jv3 = evaluate_svbrdf_judge_v3(ref_ctx["c_gt_maps"], cand_maps)
        res["physical_diagnostics"] = {
            "stoch_multiscale_swd": round(float(stoch_swd), 6),
            **psd,
            **lean,
            "judge_v3_all_passed_diagnostic": bool(jv3["all_gates_passed"]),
            "judge_v3_vetoes_diagnostic": jv3["veto_reasons"],
        }

    return res, cand_ldr


def _resign_k2b_sections(
    blobs: list[bytes],
    *,
    magic: bytes = MAGIC_K2B,
    ver: int = 1,
    flags: int = 3,
    H: int = 512,
    W: int = 512,
    seed: int = 211,
) -> bytes:
    header_size = 20 + len(blobs) * 12
    pos = header_size
    tbl = bytearray()
    payload = bytearray()
    for b in blobs:
        tbl.extend(struct.pack("<III", pos, len(b), crc32_u32(b)))
        payload.extend(b)
        pos += len(b)
    hdr = struct.pack("<8sBBHHIH", magic, ver, flags, H, W, seed, len(blobs))
    body = hdr + bytes(tbl) + bytes(payload)
    return body + struct.pack("<I", crc32_u32(body))


def run_malformed_packet_unit_tests(sample_k2b: bytes, sample_jxl: bytes, work_dir: Path) -> dict:
    rejected = 0
    total = 0

    def _expect_reject_k2b(pkt: bytes, label: str) -> None:
        nonlocal total, rejected
        total += 1
        try:
            decode_k2b_packet_independent(pkt, work_dir, f"mal_{label}")
        except ValueError:
            rejected += 1

    # 1. Truncated K2-B packets
    for cut in (10, 95, len(sample_k2b) // 2):
        _expect_reject_k2b(sample_k2b[:cut], f"trunc_{cut}")

    # 2. Outer CRC / raw bit-flips
    for idx in (0, 25, len(sample_k2b) // 2, len(sample_k2b) - 1):
        bad = bytearray(sample_k2b)
        bad[idx] ^= 0xFF
        _expect_reject_k2b(bytes(bad), f"flip_{idx}")

    # Extract valid sections from sample_k2b so we can craft VALID-CRC32 inner-corruption attacks!
    body0 = sample_k2b[:-4]
    valid_blobs = []
    for si in range(6):
        off, length, _ = struct.unpack_from("<III", body0, 20 + si * 12)
        valid_blobs.append(body0[off : off + length])

    # 3. Valid outer+section CRCs, but wrong header dimensions (256x1024) or reserved flags (0x83)
    _expect_reject_k2b(_resign_k2b_sections(valid_blobs, H=256, W=1024), "validcrc_bad_dims")
    _expect_reject_k2b(_resign_k2b_sections(valid_blobs, flags=0x83), "validcrc_bad_flags")

    # 4. Valid outer+section+subrecord CRCs, but wrong JXL dimensions (64x256 == 128x128 == 16,384 pixels!)
    base_recs = unpack_subrecords(valid_blobs[0], 5)
    wrong_dim_jxl = encode_jxl_rgb_srgb(np.zeros((64, 256, 3), dtype=np.uint8), 1.0, work_dir, "mal_64x256")
    bad_base = pack_subrecords([(2, wrong_dim_jxl)] + base_recs[1:])
    _expect_reject_k2b(_resign_k2b_sections([bad_base] + valid_blobs[1:]), "validcrc_wrong_jxl_dims")

    # 5. Valid outer+section+subrecord CRCs, but corrupted inner JXL bytes
    bad_jxl_bytes = bytearray(base_recs[0][1])
    bad_jxl_bytes[len(bad_jxl_bytes) // 2] ^= 0xFF
    bad_base_corrupt = pack_subrecords([(2, bytes(bad_jxl_bytes))] + base_recs[1:])
    _expect_reject_k2b(_resign_k2b_sections([bad_base_corrupt] + valid_blobs[1:]), "validcrc_corrupt_jxl")

    # 6. Valid outer+section CRCs, but corrupted Zstd core-mask frame & has_micro=0 with non-empty exemplar
    bad_zstd = bytearray(valid_blobs[2])
    bad_zstd[min(3, len(bad_zstd) - 1)] ^= 0xFF
    _expect_reject_k2b(_resign_k2b_sections(valid_blobs[:2] + [bytes(bad_zstd)] + valid_blobs[3:]), "validcrc_corrupt_zstd")
    _expect_reject_k2b(_resign_k2b_sections(valid_blobs, flags=0x02), "validcrc_nomicro_nonempty")

    # 7. Direct JXL packet corruption (both bad outer CRC and valid-CRC wrong-dimension 256x1024 JXL)
    for idx in (0, 15, len(sample_jxl) - 1):
        total += 1
        bad = bytearray(sample_jxl)
        bad[idx] ^= 0xFF
        try:
            decode_direct_jxl_pack_independent(bytes(bad), work_dir, f"mal_jxl_{idx}")
        except ValueError:
            rejected += 1

    total += 1
    dj_recs = unpack_subrecords(sample_jxl[13:-4], 7)
    wrong_dj_rgb = encode_jxl_rgb_srgb(np.zeros((256, 1024, 3), dtype=np.uint8), 4.0, work_dir, "mal_256x1024")
    bad_dj_body = struct.pack("<8sBHH", MAGIC_JXL, 1, 512, 512) + pack_subrecords([(2, wrong_dj_rgb)] + dj_recs[1:])
    bad_dj_pkt = bad_dj_body + struct.pack("<I", crc32_u32(bad_dj_body))
    try:
        decode_direct_jxl_pack_independent(bad_dj_pkt, work_dir, "mal_jxl_validcrc_dims")
    except ValueError:
        rejected += 1

    assert rejected == total, f"Malformed packet rejection failed: {rejected}/{total}"
    return {"tested": total, "rejected": rejected, "passed": True}


def save_k2b_contact_sheet(
    out_path: Path,
    aid: str,
    panels: list[tuple[str, np.ndarray]],  # [(label, ldr_10x512x512x3), ...]
) -> None:
    """Save 3-row visual comparison sheet: Row 1 Ordinary (Probe 6), Row 2 Specular (Probe 0), Row 3 2x Zoomed 160^2 detail crop."""
    rows_img = []
    for row_mode in ("ordinary_p6", "specular_p0", "zoom_p6"):
        tiles = []
        for label, ldr in panels:
            if row_mode == "ordinary_p6":
                im = np.clip(np.rint(ldr[6] * 255.0), 0, 255).astype(np.uint8)
            elif row_mode == "specular_p0":
                im = np.clip(np.rint(ldr[0] * 255.0), 0, 255).astype(np.uint8)
            else:
                crop = np.clip(np.rint(ldr[6, 128:256, 128:256] * 255.0), 0, 255).astype(np.uint8)
                im = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
            # Draw clean top banner with label
            banner = np.full((32, 512, 3), 24, dtype=np.uint8)
            cv2.putText(banner, f"{aid} | {row_mode} | {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
            tiles.append(np.concatenate([banner, im], axis=0))
        rows_img.append(np.concatenate(tiles, axis=1))
    full = np.concatenate(rows_img, axis=0)
    Image.fromarray(full).save(out_path)


def main() -> None:
    t0 = time.perf_counter()
    pack_dir = PROBE_DIR / "packets"
    bc_dir = PROBE_DIR / "bc_anchors"
    sheets_dir = REPORT_DIR / "contact_sheets"
    rep_dir = REPORT_DIR / "representation"
    for d in (pack_dir, bc_dir, sheets_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Save frozen preregistered protocol snapshot + rate_match_protocol
    proto_src = REPO_ROOT / "docs/research/20261226-k2b-author-structure-conditioned-microtexture.md"
    proto_copy = REPORT_DIR / "preregistered_protocol.md"
    proto_copy.write_bytes(proto_src.read_bytes())

    rate_match_md = rep_dir / "rate_match_protocol.md"
    rate_match_md.write_text(
        "# K2-B Direct Comparator Bounded Rate Matching Clarification (Frozen Commit 67c6288)\n\n"
        "- Applies ONLY when the fixed-menu (`d in {0,1,2,4,8,16,25}`) direct `libjxl` pack selected under `cap_bytes` "
        "has `actual_bytes < 0.85 * cap_bytes` AND the fixed menu contains an adjacent finer distance `d_lo` with "
        "`bytes(d_lo) > cap_bytes` bracketing `cap_bytes`.\n"
        "- Evaluates at most `3` binary-search midpoints on `d` using ONLY `actual_bytes <= cap_bytes` and source-only `C9` U8 MSE.\n"
        "- Zero access to FLIP, rendered probes, or Judge V3; both original fixed-menu and rate-matched packages are retained.\n",
        encoding="utf-8",
        newline="\n",
    )

    nref_manifest = json.loads((NREF_DIR / "manifest.json").read_text("utf-8"))
    gabor_bank = _build_log_gabor_bank(512, 512, n_scales=4, n_orient=4)
    active_all = np.ones((512, 512), dtype=bool)

    all_results = {}
    double_decode_proof = None
    malformed_proof = None

    with tempfile.TemporaryDirectory(dir=PROBE_DIR, prefix="work_") as tmp_s:
        work_dir = Path(tmp_s)

        for m_idx, aid in enumerate(K2B_MATERIALS):
            mt0 = time.perf_counter()
            print(f"[{m_idx+1}/5] Running K2-B on {aid}...")
            P_full = np.load(REPO_ROOT / nref_manifest["assets"][aid]["P_f32"]["path"])
            C_full = np.load(REPO_ROOT / nref_manifest["assets"][aid]["C_u8"]["path"])

            P_tgt = P_full[0:512, 0:512]
            C_tgt = C_full[0:512, 0:512]
            C_ex = C_full[768:832, 768:832]

            ideal_B_full = compute_ideal_lowfreq_B_full1024(C_full)
            ideal_B_tgt7 = ideal_B_full[0:512, 0:512]
            ideal_B_ex7 = ideal_B_full[768:832, 768:832]

            core_u8 = extract_source_structure_core(C_tgt)
            band, alpha = band_and_alpha_from_core(core_u8)
            R_ex7 = C_ex[..., 0:7].astype(np.int16) - ideal_B_ex7.astype(np.int16)
            ex_guide = guide_from_B7(ideal_B_ex7)

            # Build reference evaluation context (isolated from encoder!)
            ref_maps, ref_alpha = p10_to_maps(P_tgt)
            ref_ldr, ref_tm30, ref_graz = render_10probe_ldr(ref_maps, ref_alpha)
            c_gt_maps, _ = c9_to_maps(C_tgt)
            j_lock_mask, j_lock_stats = extract_phase_lock_mask(c_gt_maps)
            j_stoch_mask = ~j_lock_mask
            if int(np.count_nonzero(j_stoch_mask)) < 64:
                j_stoch_mask = active_all
            ref_feats = _extract_multiscale_texture_features(c_gt_maps, gabor_bank)
            ref_ctx = {
                "P_tgt": P_tgt,
                "C_tgt": C_tgt,
                "c_gt_maps": c_gt_maps,
                "ref_ldr": ref_ldr,
                "ref_tm30": ref_tm30,
                "ref_graz": ref_graz,
                "judge_lock_mask": j_lock_mask,
                "judge_stoch_mask": j_stoch_mask,
                "gabor_bank": gabor_bank,
                "ref_feats": ref_feats,
                "active_all": active_all,
            }

            # Anchors: C_u8, half_res, and 1024^2 industrial BC crop
            c_half = cv2.resize(cv2.resize(C_tgt, (256, 256), interpolation=cv2.INTER_AREA), (512, 512), interpolation=cv2.INTER_LINEAR)
            C_bc512, bc_meta = build_1024_bc_industrial_anchor(C_full, work_dir, bc_dir, aid)
            eval_c_u8, ldr_c_u8 = evaluate_candidate_perceptual_and_physical(ref_ctx, C_tgt, run_full_judge_diag=False)
            eval_half, _ = evaluate_candidate_perceptual_and_physical(ref_ctx, c_half, run_full_judge_diag=False)
            eval_bc, ldr_bc = evaluate_candidate_perceptual_and_physical(ref_ctx, C_bc512, run_full_judge_diag=True)

            # 1. Causal Oracles (oracle_correct, oracle_wrong, oracle_no_micro)
            oracle_tgt_guide = guide_from_B7(ideal_B_tgt7)
            ora_gathered, _ = synthesize_residual_correspondence(R_ex7, ex_guide, oracle_tgt_guide, 211, work_dir, f"{aid}_ora")
            C_ora_correct, cl_ora_c = fuse_k2b_reconstruction(
                ideal_B_tgt7, ora_gathered, C_tgt[..., 0:7], core_u8, alpha, C_tgt[..., 7], C_tgt[..., 8]
            )
            core_shift = np.roll(core_u8, (256, 256), axis=(0, 1))
            alpha_shift = np.roll(alpha, (256, 256), axis=(0, 1))
            C_ora_wrong, cl_ora_w = fuse_k2b_reconstruction(
                ideal_B_tgt7, ora_gathered, C_tgt[..., 0:7], core_shift, alpha_shift, C_tgt[..., 7], C_tgt[..., 8]
            )
            C_ora_nomicro, cl_ora_nm = fuse_k2b_reconstruction(
                ideal_B_tgt7, None, C_tgt[..., 0:7], core_u8, alpha, C_tgt[..., 7], C_tgt[..., 8]
            )

            eval_ora_c, ldr_ora_c = evaluate_candidate_perceptual_and_physical(ref_ctx, C_ora_correct, run_full_judge_diag=True)
            eval_ora_w, ldr_ora_w = evaluate_candidate_perceptual_and_physical(ref_ctx, C_ora_wrong, run_full_judge_diag=True)
            eval_ora_nm, ldr_ora_nm = evaluate_candidate_perceptual_and_physical(ref_ctx, C_ora_nomicro, run_full_judge_diag=False)

            # 2. Paid Packages: paid_main_guided, paid_main_no_micro, paid_literal_guided (+ unguided on first 3)
            secs = encode_k2b_paid_Sections(C_tgt, ideal_B_tgt7, R_ex7, ex_guide, core_u8, band, work_dir, aid)
            pkt_main, led_main = assemble_k2b_packet(secs, has_micro=True, struct_mode=1, seed=211)
            pkt_nomic, led_nomic = assemble_k2b_packet(secs, has_micro=False, struct_mode=1, seed=211)
            pkt_lit, led_lit = assemble_k2b_packet(secs, has_micro=True, struct_mode=2, seed=211)

            p_main_f = pack_dir / f"{aid}_paid_main_guided.oegk2b"
            p_nomic_f = pack_dir / f"{aid}_paid_main_no_micro.oegk2b"
            p_lit_f = pack_dir / f"{aid}_paid_literal_guided.oegk2b"
            p_main_f.write_bytes(pkt_main)
            p_nomic_f.write_bytes(pkt_nomic)
            p_lit_f.write_bytes(pkt_lit)

            # Independent decode from disk!
            C_paid_main, dec_meta_main = decode_k2b_packet_independent(p_main_f.read_bytes(), work_dir, f"{aid}_pmain")
            if m_idx == 0:
                # Required double-decode determinism proof on first paid candidate!
                C_paid_main_2, dec_meta_main_2 = decode_k2b_packet_independent(p_main_f.read_bytes(), work_dir, f"{aid}_pmain_rep")
                assert np.array_equal(C_paid_main, C_paid_main_2)
                assert dec_meta_main["coord_map_sha256"] == dec_meta_main_2["coord_map_sha256"]
                double_decode_proof = {
                    "asset": aid,
                    "packet_sha256": sha256_bytes(pkt_main),
                    "decode1_sha256": sha256_bytes(C_paid_main.tobytes()),
                    "decode2_sha256": sha256_bytes(C_paid_main_2.tobytes()),
                    "coord_map_sha256": dec_meta_main["coord_map_sha256"],
                    "exact_match": True,
                }

            C_paid_nomic, dec_meta_nomic = decode_k2b_packet_independent(p_nomic_f.read_bytes(), work_dir, f"{aid}_pnomic")
            # paid_literal_guided has identical base B7, exemplar, guide, and seed -> protocol explicitly notes same xform!
            C_paid_lit, dec_meta_lit = decode_k2b_packet_independent(
                p_lit_f.read_bytes(),
                work_dir,
                f"{aid}_plit",
                cached_gathered_res7=dec_meta_main["gathered_res7"],
            )

            eval_pmain, ldr_pmain = evaluate_candidate_perceptual_and_physical(ref_ctx, C_paid_main, run_full_judge_diag=True)
            eval_pnomic, ldr_pnomic = evaluate_candidate_perceptual_and_physical(ref_ctx, C_paid_nomic, run_full_judge_diag=False)
            eval_plit, ldr_plit = evaluate_candidate_perceptual_and_physical(ref_ctx, C_paid_lit, run_full_judge_diag=True)

            unguided_res = None
            if m_idx < 3:
                C_paid_ung, dec_meta_ung = decode_k2b_packet_independent(
                    p_main_f.read_bytes(), work_dir, f"{aid}_pung", force_unguided_diagnostic=True
                )
                eval_pung, _ = evaluate_candidate_perceptual_and_physical(ref_ctx, C_paid_ung, run_full_judge_diag=False)
                unguided_res = {
                    "ledger": led_main,
                    "clamp_stats": dec_meta_ung["clamp_stats"],
                    "decoded_sha256": sha256_bytes(C_paid_ung.tobytes()),
                    "metrics": eval_pung,
                }

            # 3. Same-byte Direct libjxl fixed menu + 67c6288 bounded rate match
            menu_entries = []
            for d_val in FIXED_JXL_DISTANCES:
                d_tag = f"{aid}_direct_d{str(d_val).replace('.', 'p')}"
                pk_j = encode_direct_jxl_pack(C_tgt, d_val, work_dir, d_tag)
                pk_jf = pack_dir / f"{d_tag}.oegjxl"
                pk_jf.write_bytes(pk_j)
                dec_j = decode_direct_jxl_pack_independent(pk_j, work_dir, d_tag)
                mse_j = float(np.mean((dec_j.astype(np.float64) - C_tgt.astype(np.float64)) ** 2))
                menu_entries.append({
                    "distance": d_val,
                    "bytes": len(pk_j),
                    "bpp": round(8.0 * len(pk_j) / DENOM_TEXELS, 6),
                    "source_u8_mse": round(mse_j, 6),
                    "pack_path": pk_jf.relative_to(REPO_ROOT).as_posix(),
                    "pack_sha256": sha256_bytes(pk_j),
                    "decoded_sha256": sha256_bytes(dec_j.tobytes()),
                    "decoded": dec_j,
                })

            if m_idx == 0:
                malformed_proof = run_malformed_packet_unit_tests(pkt_main, Path(REPO_ROOT / menu_entries[1]["pack_path"]).read_bytes(), work_dir)

            sel_main = select_direct_jxl_for_cap(C_tgt, menu_entries, led_main["total_bytes"], work_dir, pack_dir, aid, "main")
            sel_lit = select_direct_jxl_for_cap(C_tgt, menu_entries, led_lit["total_bytes"], work_dir, pack_dir, aid, "lit")

            eval_dmain_fixed, _ = evaluate_candidate_perceptual_and_physical(ref_ctx, sel_main["fixed_selected"]["decoded"], run_full_judge_diag=True)
            eval_dmain_final, ldr_dmain = evaluate_candidate_perceptual_and_physical(ref_ctx, sel_main["final_selected"]["decoded"], run_full_judge_diag=True)
            eval_dlit_final, ldr_dlit = evaluate_candidate_perceptual_and_physical(ref_ctx, sel_lit["final_selected"]["decoded"], run_full_judge_diag=True)

            # Save visual contact sheet!
            save_k2b_contact_sheet(
                sheets_dir / f"{aid}_k2b_comparison.png",
                aid,
                [
                    ("Ref P (GT)", ref_ldr),
                    ("ora_correct", ldr_ora_c),
                    ("ora_wrong", ldr_ora_w),
                    (f"paid_main ({led_main['bpp']:.3f}bpp)", ldr_pmain),
                    (f"paid_no_mic ({led_nomic['bpp']:.3f}bpp)", ldr_pnomic),
                    (f"direct_jxl ({sel_main['final_selected']['bpp']:.3f}bpp)", ldr_dmain),
                    ("1024 BC anchor", ldr_bc),
                ],
            )

            def _strip_dec(d: dict) -> dict:
                return {k: v for k, v in d.items() if k != "decoded"}

            src_nxy = (C_tgt[..., 3:5].astype(np.float64) - 127.5) / 127.5
            src_over = int(np.count_nonzero((src_nxy[..., 0] ** 2 + src_nxy[..., 1] ** 2) > 1.0))

            all_results[aid] = {
                "asset": aid,
                "elapsed_seconds": round(time.perf_counter() - mt0, 3),
                "structure_mask_stats": {
                    "core_pixels": int(np.count_nonzero(core_u8)),
                    "core_frac": round(float(np.count_nonzero(core_u8)) / DENOM_TEXELS, 6),
                    "band_pixels": int(np.count_nonzero(band)),
                    "band_frac": round(float(np.count_nonzero(band)) / DENOM_TEXELS, 6),
                    "judge_eval_only_lock_stats": j_lock_stats,
                    "source_c9_over_unit_disk_pixels": src_over,
                },
                "anchors": {
                    "C_u8_projection": eval_c_u8,
                    "half_res_control": eval_half,
                    "industrial_bc_1024_crop": {"bc_meta": bc_meta, "metrics": eval_bc},
                },
                "oracles_unpaid": {
                    "oracle_correct": {"clamp_stats": cl_ora_c, "metrics": eval_ora_c},
                    "oracle_wrong_shifted": {"clamp_stats": cl_ora_w, "metrics": eval_ora_w},
                    "oracle_no_micro": {"clamp_stats": cl_ora_nm, "metrics": eval_ora_nm},
                },
                "paid_candidates": {
                    "paid_main_guided": {
                        "packet_path": p_main_f.relative_to(REPO_ROOT).as_posix(),
                        "packet_sha256": sha256_bytes(pkt_main),
                        "decoded_sha256": sha256_bytes(C_paid_main.tobytes()),
                        "ledger": led_main,
                        "clamp_stats": dec_meta_main["clamp_stats"],
                        "metrics": eval_pmain,
                    },
                    "paid_main_no_micro": {
                        "packet_path": p_nomic_f.relative_to(REPO_ROOT).as_posix(),
                        "packet_sha256": sha256_bytes(pkt_nomic),
                        "decoded_sha256": sha256_bytes(C_paid_nomic.tobytes()),
                        "ledger": led_nomic,
                        "clamp_stats": dec_meta_nomic["clamp_stats"],
                        "metrics": eval_pnomic,
                    },
                    "paid_literal_guided": {
                        "packet_path": p_lit_f.relative_to(REPO_ROOT).as_posix(),
                        "packet_sha256": sha256_bytes(pkt_lit),
                        "decoded_sha256": sha256_bytes(C_paid_lit.tobytes()),
                        "ledger": led_lit,
                        "clamp_stats": dec_meta_lit["clamp_stats"],
                        "metrics": eval_plit,
                    },
                    "paid_main_unguided_diagnostic": unguided_res,
                },
                "same_byte_direct_jxl": {
                    "fixed_menu": [_strip_dec(e) for e in menu_entries],
                    "vs_paid_main_cap": {
                        "cap_bytes": sel_main["cap_bytes"],
                        "fixed_menu_hit": sel_main["fixed_menu_hit"],
                        "rate_matched_triggered": sel_main["rate_matched_triggered"],
                        "midpoints_tried": sel_main["midpoints_tried"],
                        "fixed_selected": _strip_dec(sel_main["fixed_selected"]),
                        "fixed_metrics": eval_dmain_fixed,
                        "final_selected": _strip_dec(sel_main["final_selected"]),
                        "final_metrics": eval_dmain_final,
                    },
                    "vs_paid_literal_cap": {
                        "cap_bytes": sel_lit["cap_bytes"],
                        "fixed_menu_hit": sel_lit["fixed_menu_hit"],
                        "rate_matched_triggered": sel_lit["rate_matched_triggered"],
                        "midpoints_tried": sel_lit["midpoints_tried"],
                        "final_selected": _strip_dec(sel_lit["final_selected"]),
                        "final_metrics": eval_dlit_final,
                    },
                },
            }
            print(
                f"  {aid} done in {all_results[aid]['elapsed_seconds']}s | "
                f"paid_main={led_main['total_bytes']}B ({led_main['bpp']:.3f}bpp) ord_FLIP={eval_pmain['flip_ordinary_mean']:.5f} vs "
                f"direct_jxl={sel_main['final_selected']['bytes']}B ({sel_main['final_selected']['bpp']:.3f}bpp) ord_FLIP={eval_dmain_final['flip_ordinary_mean']:.5f}"
            )

    # Aggregate summary across all 5 materials
    def _mean(vals):
        return round(float(np.mean(vals)), 6)

    agg = {
        "oracle_correct_ordinary_flip_mean": _mean([all_results[a]["oracles_unpaid"]["oracle_correct"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "oracle_wrong_ordinary_flip_mean": _mean([all_results[a]["oracles_unpaid"]["oracle_wrong_shifted"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "oracle_no_micro_ordinary_flip_mean": _mean([all_results[a]["oracles_unpaid"]["oracle_no_micro"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "paid_main_guided_mean_bytes": _mean([all_results[a]["paid_candidates"]["paid_main_guided"]["ledger"]["total_bytes"] for a in K2B_MATERIALS]),
        "paid_main_guided_mean_bpp": _mean([all_results[a]["paid_candidates"]["paid_main_guided"]["ledger"]["bpp"] for a in K2B_MATERIALS]),
        "paid_main_guided_ordinary_flip_mean": _mean([all_results[a]["paid_candidates"]["paid_main_guided"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "paid_main_guided_render_swd_mean": _mean([all_results[a]["paid_candidates"]["paid_main_guided"]["metrics"]["render_10probe_swd"] for a in K2B_MATERIALS]),
        "paid_main_no_micro_mean_bpp": _mean([all_results[a]["paid_candidates"]["paid_main_no_micro"]["ledger"]["bpp"] for a in K2B_MATERIALS]),
        "paid_main_no_micro_ordinary_flip_mean": _mean([all_results[a]["paid_candidates"]["paid_main_no_micro"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "paid_literal_guided_mean_bpp": _mean([all_results[a]["paid_candidates"]["paid_literal_guided"]["ledger"]["bpp"] for a in K2B_MATERIALS]),
        "paid_literal_guided_ordinary_flip_mean": _mean([all_results[a]["paid_candidates"]["paid_literal_guided"]["metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "direct_jxl_matched_main_mean_bpp": _mean([all_results[a]["same_byte_direct_jxl"]["vs_paid_main_cap"]["final_selected"]["bpp"] for a in K2B_MATERIALS]),
        "direct_jxl_matched_main_ordinary_flip_mean": _mean([all_results[a]["same_byte_direct_jxl"]["vs_paid_main_cap"]["final_metrics"]["flip_ordinary_mean"] for a in K2B_MATERIALS]),
        "direct_jxl_matched_main_render_swd_mean": _mean([all_results[a]["same_byte_direct_jxl"]["vs_paid_main_cap"]["final_metrics"]["render_10probe_swd"] for a in K2B_MATERIALS]),
        "five_component_mean_bytes": {
            k: _mean([all_results[a]["paid_candidates"]["paid_main_guided"]["ledger"][k] for a in K2B_MATERIALS])
            for k in (
                "base_b7_bytes",
                "exact_ma_bytes",
                "structure_mask_bytes",
                "structure_residual_or_literal_bytes",
                "exemplar_residual_bytes",
                "exemplar_guide_bytes",
                "framing_header_index_crc_bytes",
            )
        },
    }

    summary = {
        "campaign": "K2-B",
        "preregistered_commits": ["9830d1777e00cf565fb928192f32023cebc41222", "67c62883911aac282926afc342c0afe2f1316949"],
        "protocol_sha256": sha256_file(proto_copy),
        "rate_match_protocol_sha256": sha256_file(rate_match_md),
        "nref1_manifest_sha256": sha256_file(NREF_DIR / "manifest.json"),
        "tools_provenance_sha256": sha256_file(REPO_ROOT / "artifacts/tmp_probes/shared_tools_20261226/tools_provenance.json"),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "double_decode_determinism_proof": double_decode_proof,
        "malformed_packet_rejection_proof": malformed_proof,
        "aggregate_5_materials": agg,
        "materials": all_results,
    }
    dec_path = REPORT_DIR / "final_decision.json"
    dec_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print("K2-B COMPLETE! Summary written to:", dec_path)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
