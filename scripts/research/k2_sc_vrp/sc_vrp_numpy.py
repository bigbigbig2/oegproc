"""Zero-PyTorch pure-NumPy math, rotated integer-periodic PCG3D, and 8x8-skip ANS chunk codec for SC-VRP.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Bundled inside OEG_SC_VRP_BUNDLE_V1/code/sc_vrp_numpy.py as 100% paid runtime code.
Never imports torch or accesses files outside the paid bundle.
"""
from __future__ import annotations

import json
import struct
import zlib
from typing import Any

import numpy as np
import zstandard as zstd

PROTOCOL = "6e9438e05a73a523641bfad9993f38d21d2cfe62"
CHUNK_NATIVE = 256
CHUNK_Y4 = 64
CHUNK_Z8 = 32
CHUNK_Z16 = 16
Z16_CHANNELS = 8
Z8_V3_CHANNELS = 4
Z4_V3_CHANNELS = 2
PYR14_CHANNELS = Z4_V3_CHANNELS + Z8_V3_CHANNELS + Z16_CHANNELS
Y4_CHANNELS = 16
MESO_CHANNELS = 8
FINE_CHANNELS = 8
MASK32 = 0xFFFFFFFF
CHUNK_STREAM_MAGIC = b"SCVP01\x00\x00"
CHUNK_BLOB_MAGIC = 0x5652     # 'RV' little-endian (per-channel sparse bitplanes)
CHUNK_BLOB_V2_MAGIC = 0x5653  # 'SV' little-endian (coupled 2D cell-gated sparse bitplanes)
CHUNK_BLOB_V3_MAGIC = 0x5654  # 'TV' little-endian (v3_pyr14: compact Z16[8] + coupled Z8[4] + coupled Z4[2])
CHUNK_BLOB_V4_MAGIC = 0x5655  # 'UV' little-endian (v5_ycocg_bimodal: self-delimiting Z16-base/Z8/Z4 bitplanes)

# Four coprime rotated Q4 integer lattice matrices (|B0|+|B1| <= 128, det != 0)
# eliminating axis-aligned 4x4 FFT harmonic spikes while preserving exact 2K/4K integer periodicity.
ROTATED_PCG_OCTAVES: tuple[tuple[int, tuple[int, int, int, int]], ...] = (
    (3, (15, 7, -7, 15)),    # ~16 px rotated lattice, det = 274
    (4, (13, -9, 9, 13)),    # ~8 px rotated lattice, det = 250
    (5, (14, 11, -11, 14)),  # ~4 px rotated 38.16 deg lattice, det = 317 (zero 4px axis harmonic!)
    (6, (15, -4, 4, 15)),    # ~2 px rotated lattice, det = 241
)


# ---------------------------------------------------------------------------
# 1. Exact Integer-Periodic Rotated PCG3D (Ported from stable_noise.py 443fc2d)
# ---------------------------------------------------------------------------

def pcg3d_numpy(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Jarzynski & Olano 2020 exact sequential unsigned 32-bit PCG3D hash evaluated in u64."""
    v0 = np.asarray(x, dtype=np.uint64) & MASK32
    v1 = np.asarray(y, dtype=np.uint64) & MASK32
    v2 = np.uint64(int(seed) & MASK32)
    v0 = (v0 * np.uint64(1664525) + np.uint64(1013904223)) & MASK32
    v1 = (v1 * np.uint64(1664525) + np.uint64(1013904223)) & MASK32
    v2 = (v2 * np.uint64(1664525) + np.uint64(1013904223)) & MASK32
    v0 = (v0 + v1 * v2) & MASK32
    v1 = (v1 + v2 * v0) & MASK32
    v2 = (v2 + v0 * v1) & MASK32
    v0 = (v0 ^ (v0 >> np.uint64(16))) & MASK32
    v1 = (v1 ^ (v1 >> np.uint64(16))) & MASK32
    v2 = (v2 ^ (v2 >> np.uint64(16))) & MASK32
    v0 = (v0 + v1 * v2) & MASK32
    v1 = (v1 + v2 * v0) & MASK32
    v2 = (v2 + v0 * v1) & MASK32
    return v0


def evaluate_rotated_pcg_window(
    native_shape_hw: tuple[int, int] | list[int],
    x0: int,
    y0: int,
    width: int,
    height: int,
    seeds_u32: np.ndarray | list[int],
) -> np.ndarray:
    """Evaluate 12-channel rotated periodic PCG3D micro-grain field on [y0, y0+height) x [x0, x0+width).

    Returns float32 array of shape (12, height, width): 4 octaves x [centered_bilinear, 16*dNativeX, 16*dNativeY].
    Depends ONLY on wrapped global integer native coordinates (x % W, y % H), guaranteeing 0-ULP window overlap parity.
    """
    h_full, w_full = int(native_shape_hw[0]), int(native_shape_hw[1])
    if h_full not in (2048, 4096) or w_full not in (2048, 4096):
        raise ValueError(f"Rotated periodic PCG3D requires 2K/4K native axes, got {(h_full, w_full)}")
    seeds = [int(s) & MASK32 for s in seeds_u32]
    if len(seeds) < len(ROTATED_PCG_OCTAVES):
        raise ValueError("Expected at least 4 explicit u32 PCG3D seeds")

    xs = (np.arange(int(x0), int(x0) + int(width), dtype=np.int64) % w_full)[None, :]
    ys = (np.arange(int(y0), int(y0) + int(height), dtype=np.int64) % h_full)[:, None]
    p2x = 2 * xs + 1 - w_full  # (1, width)
    p2y = 2 * ys + 1 - h_full  # (height, 1)

    sx_scale = w_full // 2048
    sy_scale = h_full // 2048
    chans: list[np.ndarray] = []

    for idx, (octave, (b00, b01, b10, b11)) in enumerate(ROTATED_PCG_OCTAVES):
        seed = seeds[idx]
        shift = np.int64(1) << np.int64(octave)
        num0 = (b00 * p2x + b01 * p2y) * shift  # (height, width)
        num1 = (b10 * p2x + b11 * p2y) * shift  # (height, width)

        a = np.int64(b00 * sx_scale) * shift
        h = np.int64(b01 * sy_scale) * shift
        j = np.int64(b10 * sx_scale) * shift
        d = np.int64(b11 * sy_scale) * shift
        det = a * d - h * j
        if det == 0:
            raise ValueError("Singular PCG3D period matrix")

        low0 = (num0 - 2048) // 4096
        low1 = (num1 - 2048) // 4096
        fx = num0 - 2048 - low0 * 4096
        fy = num1 - 2048 - low1 * 4096

        def corner_val(k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
            q0 = (d * k0 - h * k1) // det
            q1 = (a * k1 - j * k0) // det
            r0 = k0 - (a * q0 + h * q1)
            r1 = k1 - (j * q0 + d * q1)
            return (pcg3d_numpy(r0.astype(np.uint32), r1.astype(np.uint32), seed) >> np.uint64(16)).astype(np.int64)

        v00 = corner_val(low0, low1)
        v10 = corner_val(low0 + 1, low1)
        v01 = corner_val(low0, low1 + 1)
        v11 = corner_val(low0 + 1, low1 + 1)

        top = (v00 * (4096 - fx) + v10 * fx + 2048) >> 12
        bot = (v01 * (4096 - fx) + v11 * fx + 2048) >> 12
        bilin = (top * (4096 - fy) + bot * fy + 2048) >> 12

        dn0 = (v10 - v00) * (4096 - fy) + (v11 - v01) * fy
        dn1 = (v01 - v00) * (4096 - fx) + (v11 - v10) * fx
        dg0 = np.sign(dn0) * ((np.abs(dn0) + 2048) // 4096)
        dg1 = np.sign(dn1) * ((np.abs(dn1) + 2048) // 4096)

        nat0 = (dg0 * b00 + dg1 * b10).astype(np.float32) * np.float32(2**-20)  # 16 * 2^-24 = 2^-20
        nat1 = (dg0 * b01 + dg1 * b11).astype(np.float32) * np.float32(2**-20)
        centered = (2 * bilin - 65536).astype(np.float32) * np.float32(2**-16)

        chans.append(centered)
        chans.append(np.clip(nat0, np.float32(-1.0), np.float32(1.0)))
        chans.append(np.clip(nat1, np.float32(-1.0), np.float32(1.0)))

    return np.stack(chans, axis=0)


# ---------------------------------------------------------------------------
# 2. Sparse 8x8-Block-Skip Bitplane + 0/1D/2D Lorenzo + Zstd-19 ANS Chunk Codec
# ---------------------------------------------------------------------------

def _apply_lorenzo_forward(q_chw: np.ndarray, mode: int) -> np.ndarray:
    q = q_chw.astype(np.int32)
    if mode == 0:
        return q
    if mode == 1:
        out = q.copy()
        out[:, :, 1:] = q[:, :, 1:] - q[:, :, :-1]
        return out
    if mode == 2:
        d1 = q.copy()
        d1[:, :, 1:] = q[:, :, 1:] - q[:, :, :-1]
        out = d1.copy()
        out[:, 1:, :] = d1[:, 1:, :] - d1[:, :-1, :]
        return out
    raise ValueError(f"Unsupported Lorenzo predictor mode: {mode}")


def _apply_lorenzo_inverse(dq_chw: np.ndarray, mode: int) -> np.ndarray:
    q = dq_chw.astype(np.int32)
    if mode == 0:
        pass
    elif mode == 1:
        np.cumsum(q, axis=2, out=q)
    elif mode == 2:
        np.cumsum(q, axis=1, out=q)
        np.cumsum(q, axis=2, out=q)
    else:
        raise ValueError(f"Unsupported Lorenzo predictor mode: {mode}")
    if np.any(q < -32768) or np.any(q > 32767):
        raise ValueError("Decoded int16 latent symbol overflow")
    return q.astype(np.int16)


def pack_sparse_i32_planes(q_chw: np.ndarray) -> bytes:
    """Pack (C, H, W) int32 residuals using 8x8 zero-block skip + sign/magnitude bitplanes."""
    if q_chw.ndim != 3:
        raise ValueError("Expected 3D (C, H, W) integer grid")
    c_cnt, h, w = q_chw.shape
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError(f"Plane dimensions {(h, w)} must be divisible by 8")
    bh, bw = h // 8, w // 8
    parts = [struct.pack("<HHH", c_cnt, h, w)]
    for c in range(c_cnt):
        blks = q_chw[c].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        act = np.any(blks != 0, axis=1)
        n_act = int(np.count_nonzero(act))
        if n_act == 0:
            parts.append(struct.pack("<I", 0))
            continue
        act_bytes = np.packbits(act.astype(np.uint8)).tobytes()
        act_q = blks[act]
        nz = act_q != 0
        nz_b = np.packbits(nz.ravel().astype(np.uint8)).tobytes()
        nz_v = act_q[nz]
        n_nz = int(len(nz_v))
        sign_b = np.packbits((nz_v < 0).astype(np.uint8)).tobytes()
        ab = np.abs(nz_v)
        gt1 = ab > 1
        gt1_b = np.packbits(gt1.astype(np.uint8)).tobytes()
        rem = ab[gt1] - 2
        max_rem = int(rem.max()) if len(rem) > 0 else 0
        if max_rem < 255:
            width_code = 0
            rem_b = rem.astype(np.uint8).tobytes()
        elif max_rem < 65535:
            width_code = 1
            rem_b = rem.astype("<u2").tobytes()
        else:
            width_code = 2
            rem_b = rem.astype("<u4").tobytes()
        parts.append(struct.pack("<IIIIIIB", n_act, len(act_bytes), n_nz, len(nz_b), len(sign_b), len(rem_b), width_code))
        parts.extend((act_bytes, nz_b, sign_b, gt1_b, rem_b))
    return b"".join(parts)


def unpack_sparse_i32_planes(buf: bytes, offset: int = 0) -> tuple[np.ndarray, int]:
    """Exact inverse of pack_sparse_i32_planes with strict bounds checking."""
    if offset < 0 or len(buf) - offset < 6:
        raise ValueError("Truncated sparse plane header")
    c_cnt, h, w = struct.unpack_from("<HHH", buf, offset)
    pos = offset + 6
    if c_cnt == 0 or h == 0 or w == 0 or h % 8 != 0 or w % 8 != 0 or c_cnt > 64 or h > 256 or w > 256:
        raise ValueError(f"Invalid sparse plane shape {(c_cnt, h, w)}")
    bh, bw = h // 8, w // 8
    n_blks = bh * bw
    exp_act_bytes = (n_blks + 7) // 8
    out = np.zeros((c_cnt, h, w), dtype=np.int32)
    for c in range(c_cnt):
        if pos + 4 > len(buf):
            raise ValueError("Truncated channel n_act")
        (n_act,) = struct.unpack_from("<I", buf, pos)
        if n_act == 0:
            pos += 4
            continue
        if pos + 25 > len(buf):
            raise ValueError("Truncated channel descriptor")
        n_act, l_act, n_nz, l_nz, l_sg, l_rem, width_code = struct.unpack_from("<IIIIIIB", buf, pos)
        pos += 25
        if n_act > n_blks or l_act != exp_act_bytes or width_code not in (0, 1, 2):
            raise ValueError("Corrupted sparse block metadata")
        exp_nz_bytes = (n_act * 64 + 7) // 8
        exp_sg_bytes = (n_nz + 7) // 8
        if l_nz != exp_nz_bytes or l_sg != exp_sg_bytes or n_nz == 0 or n_nz > n_act * 64:
            raise ValueError("Corrupted sparse nonzero bitplane lengths")
        need = l_act + l_nz + l_sg + l_sg + l_rem
        if pos + need > len(buf):
            raise ValueError("Truncated sparse bitplane payload")

        act = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_act, offset=pos))[:n_blks].astype(bool)
        pos += l_act
        if int(np.count_nonzero(act)) != n_act:
            raise ValueError("Active block bitmask count mismatch")
        nz = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_nz, offset=pos))[:n_act * 64].astype(bool)
        pos += l_nz
        if int(np.count_nonzero(nz)) != n_nz:
            raise ValueError("Nonzero symbol bitmask count mismatch")
        sg = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
        pos += l_sg
        gt1 = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
        pos += l_sg
        n_gt1 = int(np.count_nonzero(gt1))
        elem_b = 1 << width_code
        if l_rem != n_gt1 * elem_b:
            raise ValueError("Remainder byte length mismatch")
        if n_gt1 > 0:
            dt = "<u1" if width_code == 0 else ("<u2" if width_code == 1 else "<u4")
            rem = np.frombuffer(buf, dtype=dt, count=n_gt1, offset=pos).astype(np.int32)
        else:
            rem = np.zeros(0, dtype=np.int32)
        pos += l_rem

        ab = np.ones(n_nz, dtype=np.int32)
        ab[gt1] = rem + 2
        vals = np.where(sg, -ab, ab)
        act_blks = np.zeros(n_act * 64, dtype=np.int32)
        act_blks[nz] = vals
        blks = np.zeros((n_blks, 64), dtype=np.int32)
        blks[act] = act_blks.reshape(n_act, 64)
        out[c] = blks.reshape(bh, bw, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)
    return out, pos


def _pack_compact_z16(z16_q: np.ndarray) -> tuple[int, bytes]:
    """Losslessly pack (8, 16, 16) int16 Z16 using modal base + reversible RGB decorrelation + vectorized Lorenzo + ZigZag."""
    if z16_q.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16):
        raise ValueError(f"Expected (8, 16, 16) Z16 chunk, got {z16_q.shape}")
    base = np.zeros(Z16_CHANNELS, dtype=np.int16)
    base_mask = 0
    for c in range(Z16_CHANNELS):
        plane = z16_q[c]
        if np.any(plane != 0):
            vals, cnts = np.unique(plane, return_counts=True)
            b_val = int(vals[int(np.argmax(cnts))])
            base[c] = b_val
            if b_val != 0:
                base_mask |= (1 << c)

    zd = z16_q.astype(np.int32) - base[:, None, None].astype(np.int32)
    rgb_decorr = 0
    if np.any(zd[0] != 0) and (np.any(zd[1] != 0) or np.any(zd[2] != 0)):
        rgb_decorr = 1
        zd[1] = zd[1] - zd[0]
        zd[2] = zd[2] - zd[0]

    res_mask = 0
    act_chans: list[int] = []
    for c in range(Z16_CHANNELS):
        if np.any(zd[c] != 0):
            res_mask |= (1 << c)
            act_chans.append(c)

    base_bytes = b"".join(struct.pack("<h", int(base[c])) for c in range(Z16_CHANNELS) if (base_mask & (1 << c)))
    if res_mask == 0:
        return (rgb_decorr << 2), struct.pack("<BB", base_mask, 0) + base_bytes

    probe = zstd.ZstdCompressor(level=3)
    best_m = 0
    best_payload = b""
    best_zlen = 1 << 30
    sub_act = zd[act_chans]
    for m_pred in (0, 1, 2):
        pred_res = _apply_lorenzo_forward(sub_act, m_pred).ravel()
        zz = np.where(pred_res >= 0, 2 * pred_res, -2 * pred_res - 1).astype(np.uint32)
        if int(zz.max()) < 254:
            zb = zz.astype(np.uint8).tobytes()
        else:
            buf = bytearray()
            for v in zz.tolist():
                if v < 254:
                    buf.append(v)
                elif v < 65536:
                    buf.append(254)
                    buf.extend(struct.pack("<H", v))
                else:
                    buf.append(255)
                    buf.extend(struct.pack("<I", v))
            zb = bytes(buf)
        cand_b = struct.pack("<BB", base_mask, res_mask) + base_bytes + zb
        zlen = len(probe.compress(cand_b))
        if zlen < best_zlen:
            best_zlen = zlen
            best_m = m_pred
            best_payload = cand_b
    return (best_m & 3) | (rgb_decorr << 2), best_payload


def _unpack_compact_z16(buf: bytes, mode_v2: int, offset: int = 0) -> tuple[np.ndarray, int]:
    """Exact vectorized inverse of _pack_compact_z16 with strict bounds checking."""
    mz = mode_v2 & 3
    rgb_decorr = (mode_v2 >> 2) & 1
    if mz > 2 or (mode_v2 >> 3) != 0:
        raise ValueError("Invalid V2 Z16 mode flags")
    if offset < 0 or len(buf) - offset < 2:
        raise ValueError("Truncated V2 Z16 header")
    base_mask, res_mask = struct.unpack_from("<BB", buf, offset)
    pos = offset + 2

    base = np.zeros(Z16_CHANNELS, dtype=np.int32)
    for c in range(Z16_CHANNELS):
        if base_mask & (1 << c):
            if pos + 2 > len(buf):
                raise ValueError("Truncated V2 Z16 modal base")
            (b_val,) = struct.unpack_from("<h", buf, pos)
            base[c] = int(b_val)
            pos += 2

    zd = np.zeros((Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16), dtype=np.int32)
    act_chans = [c for c in range(Z16_CHANNELS) if (res_mask & (1 << c))]
    if act_chans:
        n_sym = len(act_chans) * CHUNK_Z16 * CHUNK_Z16
        if pos + n_sym > len(buf):
            raise ValueError("Truncated V2 Z16 residual stream")
        raw_slice = np.frombuffer(buf, dtype=np.uint8, count=n_sym, offset=pos)
        if int(raw_slice.max()) < 254:
            zz = raw_slice.astype(np.uint32)
            pos += n_sym
        else:
            zz_list = []
            for _ in range(n_sym):
                if pos >= len(buf):
                    raise ValueError("Truncated V2 Z16 varint symbol")
                tag = buf[pos]
                pos += 1
                if tag < 254:
                    zz_list.append(tag)
                elif tag == 254:
                    if pos + 2 > len(buf):
                        raise ValueError("Truncated V2 Z16 u16 escape")
                    (v16,) = struct.unpack_from("<H", buf, pos)
                    pos += 2
                    zz_list.append(v16)
                else:
                    if pos + 4 > len(buf):
                        raise ValueError("Truncated V2 Z16 u32 escape")
                    (v32,) = struct.unpack_from("<I", buf, pos)
                    pos += 4
                    zz_list.append(v32)
            zz = np.asarray(zz_list, dtype=np.uint32)

        signed_res = np.where((zz & 1) == 0, (zz >> 1).astype(np.int64), -((zz >> 1).astype(np.int64)) - 1).astype(np.int32)
        dq = signed_res.reshape(len(act_chans), CHUNK_Z16, CHUNK_Z16)
        if mz == 1:
            np.cumsum(dq, axis=2, out=dq)
        elif mz == 2:
            np.cumsum(dq, axis=1, out=dq)
            np.cumsum(dq, axis=2, out=dq)
        for idx_c, ch in enumerate(act_chans):
            zd[ch] = dq[idx_c]

    if rgb_decorr:
        zd[1] = zd[1] + zd[0]
        zd[2] = zd[2] + zd[0]
    zq_i32 = zd + base[:, None, None]
    if np.any(zq_i32 < -32768) or np.any(zq_i32 > 32767):
        raise ValueError("Decoded V2 Z16 int16 overflow")
    return zq_i32.astype(np.int16), pos


def _pack_coupled_grid(q_chw: np.ndarray, c_expected: int, hw_expected: int) -> bytes:
    """Pack (C, H, W) int16 grid (1<=C<=16, H==W in {32,64}) using 8x8 superblock-skip + shared 2D cell bitmask."""
    if q_chw.shape != (c_expected, hw_expected, hw_expected) or hw_expected % 8 != 0:
        raise ValueError(f"Expected {(c_expected, hw_expected, hw_expected)} grid, got {q_chw.shape}")
    yc_mask = 0
    act_chans: list[int] = []
    for c in range(c_expected):
        if np.any(q_chw[c] != 0):
            yc_mask |= (1 << c)
            act_chans.append(c)
    if yc_mask == 0:
        return struct.pack("<H", 0)

    gh = hw_expected // 8
    n_sb_tot = gh * gh
    cell_act = np.any(q_chw != 0, axis=0)
    n_act_cells = int(np.count_nonzero(cell_act))
    blks = cell_act.reshape(gh, 8, gh, 8).transpose(0, 2, 1, 3).reshape(n_sb_tot, 64)
    sb_act = np.any(blks, axis=1)
    sb_bytes = np.packbits(sb_act.astype(np.uint8)).tobytes()
    cell_bits = np.packbits(blks[sb_act].ravel().astype(np.uint8)).tobytes()

    v_mat = q_chw[act_chans][:, cell_act].astype(np.int32).ravel()
    if len(act_chans) == 1:
        nz_b = b""
        vnz = v_mat
    else:
        nz = (v_mat != 0)
        nz_b = np.packbits(nz.astype(np.uint8)).tobytes()
        vnz = v_mat[nz]
    n_nz = int(len(vnz))
    sign_b = np.packbits((vnz < 0).astype(np.uint8)).tobytes()
    ab = np.abs(vnz)
    gt1 = (ab > 1)
    gt1_b = np.packbits(gt1.astype(np.uint8)).tobytes()
    rem = ab[gt1] - 2
    max_rem = int(rem.max()) if len(rem) > 0 else 0
    if max_rem < 255:
        width_code = 0
        rem_b = rem.astype(np.uint8).tobytes()
    else:
        width_code = 1
        rem_b = rem.astype("<u2").tobytes()

    hdr = struct.pack("<HHIIIB", yc_mask, n_act_cells, n_nz, len(rem_b), len(nz_b), width_code)
    return b"".join((hdr, sb_bytes, cell_bits, nz_b, sign_b, gt1_b, rem_b))


def _unpack_coupled_grid(buf: bytes, c_expected: int, hw_expected: int, offset: int = 0) -> tuple[np.ndarray, int]:
    """Exact inverse of _pack_coupled_grid with strict structural validation."""
    if offset < 0 or len(buf) - offset < 2:
        raise ValueError("Truncated coupled grid header")
    (yc_mask,) = struct.unpack_from("<H", buf, offset)
    if yc_mask == 0:
        return np.zeros((c_expected, hw_expected, hw_expected), dtype=np.int16), offset + 2
    gh = hw_expected // 8
    n_sb_tot = gh * gh
    sb_len = (n_sb_tot + 7) // 8
    max_cells = hw_expected * hw_expected
    if len(buf) - offset < 17 + sb_len:
        raise ValueError("Truncated coupled grid active descriptor")
    yc_mask, n_act_cells, n_nz, l_rem, l_nz, width_code = struct.unpack_from("<HHIIIB", buf, offset)
    pos = offset + 17
    if width_code not in (0, 1) or n_act_cells == 0 or n_act_cells > max_cells or (yc_mask >> c_expected) != 0:
        raise ValueError("Invalid coupled grid descriptor")
    act_chans = [c for c in range(c_expected) if (yc_mask & (1 << c))]
    c_cnt = len(act_chans)

    sb_act = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=sb_len, offset=pos))[:n_sb_tot].astype(bool)
    pos += sb_len
    n_sb = int(np.count_nonzero(sb_act))
    if n_sb == 0 or pos + n_sb * 8 > len(buf):
        raise ValueError("Truncated coupled grid cell mask")
    act_sub = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=n_sb * 8, offset=pos))[:n_sb * 64].astype(bool)
    pos += n_sb * 8
    if int(np.count_nonzero(act_sub)) != n_act_cells:
        raise ValueError("Coupled grid active cell count mismatch")

    blks = np.zeros((n_sb_tot, 64), dtype=bool)
    blks[sb_act] = act_sub.reshape(n_sb, 64)
    cell_act = blks.reshape(gh, gh, 8, 8).transpose(0, 2, 1, 3).reshape(hw_expected, hw_expected)

    total_slots = c_cnt * n_act_cells
    exp_l_nz = 0 if c_cnt == 1 else (total_slots + 7) // 8
    exp_l_sg = (n_nz + 7) // 8
    if l_nz != exp_l_nz or n_nz == 0 or n_nz > total_slots:
        raise ValueError("Coupled grid nonzero bitplane mismatch")
    if pos + l_nz + 2 * exp_l_sg + l_rem > len(buf):
        raise ValueError("Truncated coupled grid bitplanes")

    if c_cnt == 1:
        if n_nz != total_slots:
            raise ValueError("Single-channel coupled grid n_nz mismatch")
        nz_mask = None
    else:
        nz_mask = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_nz, offset=pos))[:total_slots].astype(bool)
        pos += l_nz
        if int(np.count_nonzero(nz_mask)) != n_nz:
            raise ValueError("Coupled grid nz bitcount mismatch")

    sg = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=exp_l_sg, offset=pos))[:n_nz].astype(bool)
    pos += exp_l_sg
    gt1 = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=exp_l_sg, offset=pos))[:n_nz].astype(bool)
    pos += exp_l_sg
    n_gt1 = int(np.count_nonzero(gt1))
    elem_b = 1 << width_code
    if l_rem != n_gt1 * elem_b:
        raise ValueError("Coupled grid remainder length mismatch")
    if n_gt1 > 0:
        dt = "<u1" if width_code == 0 else "<u2"
        rem = np.frombuffer(buf, dtype=dt, count=n_gt1, offset=pos).astype(np.int32)
    else:
        rem = np.zeros(0, dtype=np.int32)
    pos += l_rem

    ab = np.ones(n_nz, dtype=np.int32)
    ab[gt1] = rem + 2
    if np.any(ab > 32767):
        raise ValueError("Coupled grid int16 magnitude overflow")
    vals = np.where(sg, -ab, ab).astype(np.int16)
    if nz_mask is None:
        v_mat = vals.reshape(1, n_act_cells)
    else:
        v_flat = np.zeros(total_slots, dtype=np.int16)
        v_flat[nz_mask] = vals
        v_mat = v_flat.reshape(c_cnt, n_act_cells)

    out = np.zeros((c_expected, hw_expected, hw_expected), dtype=np.int16)
    for idx_c, ch in enumerate(act_chans):
        plane = out[ch]
        plane[cell_act] = v_mat[idx_c]
    return out, pos


def _pack_coupled_y4(y4_q: np.ndarray) -> bytes:
    return _pack_coupled_grid(y4_q, Y4_CHANNELS, CHUNK_Y4)


def _unpack_coupled_y4(buf: bytes, offset: int = 0) -> tuple[np.ndarray, int]:
    return _unpack_coupled_grid(buf, Y4_CHANNELS, CHUNK_Y4, offset)


def build_raw_v3_pyramid_chunk(z16_q: np.ndarray, z8_q: np.ndarray, z4_q: np.ndarray) -> tuple[int, bytes] | None:
    """Build raw uncompressed V3 (0x5654) pyramid chunk payload (Z16[8,16,16] + Z8[4,32,32] + Z4[2,64,64])."""
    z16_q = np.ascontiguousarray(z16_q, dtype=np.int16)
    z8_q = np.ascontiguousarray(z8_q, dtype=np.int16)
    z4_q = np.ascontiguousarray(z4_q, dtype=np.int16)
    if (
        z16_q.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16)
        or z8_q.shape != (Z8_V3_CHANNELS, CHUNK_Z8, CHUNK_Z8)
        or z4_q.shape != (Z4_V3_CHANNELS, CHUNK_Y4, CHUNK_Y4)
    ):
        raise ValueError(f"Unexpected V3 chunk shapes: {z16_q.shape}, {z8_q.shape}, {z4_q.shape}")
    if not np.any(z16_q) and not np.any(z8_q) and not np.any(z4_q):
        return None
    mode_z16, rz = _pack_compact_z16(z16_q)
    r8 = _pack_coupled_grid(z8_q, Z8_V3_CHANNELS, CHUNK_Z8)
    r4 = _pack_coupled_grid(z4_q, Z4_V3_CHANNELS, CHUNK_Y4)
    return mode_z16, (rz + r8 + r4)


def finalize_v3_pyramid_chunk(cand: tuple[int, bytes] | None, comp: zstd.ZstdCompressor) -> bytes:
    if cand is None:
        payload = struct.pack("<HBB", CHUNK_BLOB_V3_MAGIC, 0xFF, 0)
        crc = zlib.crc32(payload) & MASK32
        return payload + struct.pack("<I", crc)
    mode_byte, raw = cand
    compressed = comp.compress(raw)
    header = struct.pack("<HBBI", CHUNK_BLOB_V3_MAGIC, mode_byte, 0, len(compressed))
    body = header + compressed
    crc = zlib.crc32(body) & MASK32
    return body + struct.pack("<I", crc)


def decode_v3_pyramid_chunk(blob: bytes, zstd_dict: Any | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly decode V3 (0x5654) pyramid chunk into (z16_q, z8_q, z4_q) with CRC32 validation."""
    if len(blob) < 8:
        raise ValueError("Truncated SC-VRP V3 chunk (< 8 bytes)")
    magic, mode_byte, reserved = struct.unpack_from("<HBB", blob, 0)
    if magic != CHUNK_BLOB_V3_MAGIC or reserved != 0:
        raise ValueError("Invalid SC-VRP V3 chunk magic or reserved byte")
    if mode_byte == 0xFF:
        if len(blob) != 8:
            raise ValueError("Invalid V3 all-zero chunk length")
        (expected_crc,) = struct.unpack_from("<I", blob, 4)
        if (zlib.crc32(blob[:4]) & MASK32) != expected_crc:
            raise ValueError("SC-VRP V3 all-zero chunk CRC32 mismatch")
        return (
            np.zeros((Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16), dtype=np.int16),
            np.zeros((Z8_V3_CHANNELS, CHUNK_Z8, CHUNK_Z8), dtype=np.int16),
            np.zeros((Z4_V3_CHANNELS, CHUNK_Y4, CHUNK_Y4), dtype=np.int16),
        )
    if len(blob) < 12:
        raise ValueError("Truncated SC-VRP V3 compressed chunk header")
    (_, _, _, comp_len) = struct.unpack_from("<HBBI", blob, 0)
    if 8 + comp_len + 4 != len(blob):
        raise ValueError("SC-VRP V3 chunk compressed length mismatch")
    (expected_crc,) = struct.unpack_from("<I", blob, 8 + comp_len)
    if (zlib.crc32(blob[:8 + comp_len]) & MASK32) != expected_crc:
        raise ValueError("SC-VRP V3 chunk CRC32 mismatch")
    decomp = zstd.ZstdDecompressor(dict_data=zstd_dict) if zstd_dict is not None else zstd.ZstdDecompressor()
    raw = decomp.decompress(blob[8:8 + comp_len], max_output_size=2 * 1024 * 1024)
    z16_q, pos = _unpack_compact_z16(raw, mode_byte, 0)
    z8_q, pos = _unpack_coupled_grid(raw, Z8_V3_CHANNELS, CHUNK_Z8, pos)
    z4_q, pos = _unpack_coupled_grid(raw, Z4_V3_CHANNELS, CHUNK_Y4, pos)
    if pos != len(raw):
        raise ValueError("Corrupted SC-VRP V3 chunk payload")
    return z16_q, z8_q, z4_q


def _pack_self_delimiting_grid(q_chw: np.ndarray, c_expected: int, hw_expected: int) -> bytes:
    """Pack (C<=8, H, W) int32 grid with zero redundant uint32 length headers (self-delimiting via popcount)."""
    if q_chw.shape != (c_expected, hw_expected, hw_expected) or not (1 <= c_expected <= 8) or hw_expected % 8 != 0:
        raise ValueError(f"Expected {(c_expected, hw_expected, hw_expected)} grid, got {q_chw.shape}")
    yc_mask = 0
    act_chans: list[int] = []
    for c in range(c_expected):
        if np.any(q_chw[c] != 0):
            yc_mask |= (1 << c)
            act_chans.append(c)
    if yc_mask == 0:
        return b"\x00"

    gh = hw_expected // 8
    n_sb_tot = gh * gh
    cell_act = np.any(q_chw != 0, axis=0)
    blks = cell_act.reshape(gh, 8, gh, 8).transpose(0, 2, 1, 3).reshape(n_sb_tot, 64)
    sb_act = np.any(blks, axis=1)
    sb_bytes = np.packbits(sb_act.astype(np.uint8)).tobytes()
    cell_bits = np.packbits(blks[sb_act].ravel().astype(np.uint8)).tobytes()

    v_mat = q_chw[act_chans][:, cell_act].astype(np.int64).ravel()
    if len(act_chans) == 1:
        nz_b = b""
        vnz = v_mat
    else:
        nz = (v_mat != 0)
        nz_b = np.packbits(nz.astype(np.uint8)).tobytes()
        vnz = v_mat[nz]
    sign_b = np.packbits((vnz < 0).astype(np.uint8)).tobytes()
    ab = np.abs(vnz)
    gt1 = (ab > 1)
    gt1_b = np.packbits(gt1.astype(np.uint8)).tobytes()
    if not np.any(gt1):
        return b"".join((bytes([yc_mask]), sb_bytes, cell_bits, nz_b, sign_b, gt1_b))
    rem = ab[gt1] - 2
    max_rem = int(rem.max())
    if max_rem < 256:
        w_b = b"\x00"
        rem_b = rem.astype(np.uint8).tobytes()
    elif max_rem < 65536:
        w_b = b"\x01"
        rem_b = rem.astype("<u2").tobytes()
    else:
        w_b = b"\x02"
        rem_b = rem.astype("<u4").tobytes()
    return b"".join((bytes([yc_mask]), sb_bytes, cell_bits, nz_b, sign_b, gt1_b, w_b, rem_b))


def _unpack_self_delimiting_grid(buf: bytes, c_expected: int, hw_expected: int, offset: int = 0) -> tuple[np.ndarray, int]:
    """Exact bounds-checked inverse of _pack_self_delimiting_grid returning (int32[C,H,W], next_pos)."""
    if offset < 0 or offset >= len(buf):
        raise ValueError("Truncated self-delimiting grid mask")
    yc_mask = buf[offset]
    pos = offset + 1
    if yc_mask == 0:
        return np.zeros((c_expected, hw_expected, hw_expected), dtype=np.int32), pos
    if (yc_mask >> c_expected) != 0:
        raise ValueError("Invalid self-delimiting channel mask")
    act_chans = [c for c in range(c_expected) if (yc_mask & (1 << c))]
    c_cnt = len(act_chans)

    gh = hw_expected // 8
    n_sb_tot = gh * gh
    sb_len = (n_sb_tot + 7) // 8
    if pos + sb_len > len(buf):
        raise ValueError("Truncated self-delimiting superblock mask")
    sb_bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=sb_len, offset=pos))
    if n_sb_tot < len(sb_bits) and np.any(sb_bits[n_sb_tot:] != 0):
        raise ValueError("Nonzero padding bits in self-delimiting superblock mask")
    sb_act = sb_bits[:n_sb_tot].astype(bool)
    pos += sb_len
    n_sb = int(np.count_nonzero(sb_act))
    if n_sb == 0 or pos + n_sb * 8 > len(buf):
        raise ValueError("Invalid or truncated self-delimiting cell mask")
    act_sub = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=n_sb * 8, offset=pos))[:n_sb * 64].astype(bool)
    pos += n_sb * 8
    n_act_cells = int(np.count_nonzero(act_sub))
    if n_act_cells == 0:
        raise ValueError("Zero active cells inside active superblock")

    blks = np.zeros((n_sb_tot, 64), dtype=bool)
    blks[sb_act] = act_sub.reshape(n_sb, 64)
    cell_act = blks.reshape(gh, gh, 8, 8).transpose(0, 2, 1, 3).reshape(hw_expected, hw_expected)

    total_slots = c_cnt * n_act_cells
    if c_cnt == 1:
        nz_mask = None
        n_nz = total_slots
    else:
        l_nz = (total_slots + 7) // 8
        if pos + l_nz > len(buf):
            raise ValueError("Truncated self-delimiting nonzero bitplane")
        nz_mask = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_nz, offset=pos))[:total_slots].astype(bool)
        pos += l_nz
        n_nz = int(np.count_nonzero(nz_mask))
        if n_nz == 0:
            raise ValueError("Empty nonzero mask in multi-channel self-delimiting grid")

    l_sg = (n_nz + 7) // 8
    if pos + 2 * l_sg > len(buf):
        raise ValueError("Truncated self-delimiting sign/gt1 bitplanes")
    sg = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
    pos += l_sg
    gt1 = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
    pos += l_sg
    n_gt1 = int(np.count_nonzero(gt1))
    if n_gt1 == 0:
        rem = np.zeros(0, dtype=np.int64)
    else:
        if pos >= len(buf):
            raise ValueError("Truncated self-delimiting width code")
        width_code = buf[pos]
        pos += 1
        if width_code not in (0, 1, 2):
            raise ValueError("Invalid self-delimiting width code")
        elem_b = 1 << width_code
        if pos + n_gt1 * elem_b > len(buf):
            raise ValueError("Truncated self-delimiting magnitude remainders")
        dt = "<u1" if width_code == 0 else ("<u2" if width_code == 1 else "<u4")
        rem = np.frombuffer(buf, dtype=dt, count=n_gt1, offset=pos).astype(np.int64)
        pos += n_gt1 * elem_b

    ab = np.ones(n_nz, dtype=np.int64)
    ab[gt1] = rem + 2
    if np.any(ab > 131072):
        raise ValueError("Self-delimiting grid residual overflow")
    vals = np.where(sg, -ab, ab).astype(np.int32)
    if nz_mask is None:
        v_mat = vals.reshape(1, n_act_cells)
    else:
        v_flat = np.zeros(total_slots, dtype=np.int32)
        v_flat[nz_mask] = vals
        v_mat = v_flat.reshape(c_cnt, n_act_cells)

    out = np.zeros((c_expected, hw_expected, hw_expected), dtype=np.int32)
    for idx_c, ch in enumerate(act_chans):
        plane = out[ch]
        plane[cell_act] = v_mat[idx_c]
    return out, pos


def build_raw_v4_pyramid_chunk(
    z16_q: np.ndarray,
    z8_q: np.ndarray,
    z4_q: np.ndarray,
    z16_base_i16: np.ndarray,
    alpha_blk_u8: np.ndarray | None = None,
    alpha_p1_u12: np.ndarray | None = None,
) -> tuple[int, bytes] | None:
    """Build raw uncompressed V4 (0x5655) self-delimiting pyramid chunk (+ optional exact 1-bit rANS silhouette)."""
    z16_q = np.ascontiguousarray(z16_q, dtype=np.int16)
    z8_q = np.ascontiguousarray(z8_q, dtype=np.int16)
    z4_q = np.ascontiguousarray(z4_q, dtype=np.int16)
    base = np.asarray(z16_base_i16, dtype=np.int32).reshape(Z16_CHANNELS, 1, 1)
    if (
        z16_q.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16)
        or z8_q.shape != (Z8_V3_CHANNELS, CHUNK_Z8, CHUNK_Z8)
        or z4_q.shape != (Z4_V3_CHANNELS, CHUNK_Y4, CHUNK_Y4)
    ):
        raise ValueError(f"Unexpected V4 chunk shapes: {z16_q.shape}, {z8_q.shape}, {z4_q.shape}")
    zd = z16_q.astype(np.int32) - base
    has_alpha = alpha_blk_u8 is not None
    if has_alpha:
        alpha_blk_u8 = np.ascontiguousarray(alpha_blk_u8, dtype=np.uint8)
        if alpha_blk_u8.shape != (CHUNK_NATIVE, CHUNK_NATIVE) or alpha_p1_u12 is None:
            raise ValueError("Expected (256, 256) uint8 alpha_blk_u8 and 1024-entry alpha_p1_u12")
    if not np.any(zd) and not np.any(z8_q) and not np.any(z4_q) and (not has_alpha or not np.any(alpha_blk_u8)):
        return None
    if not np.any(zd):
        best_m = 0
        rz = b"\x00"
    else:
        probe = zstd.ZstdCompressor(level=3)
        best_m = 0
        rz = b""
        best_len = 1 << 30
        for m_pred in (0, 1, 2):
            cand_rz = _pack_self_delimiting_grid(_apply_lorenzo_forward(zd, m_pred), Z16_CHANNELS, CHUNK_Z16)
            zlen = len(probe.compress(cand_rz))
            if zlen < best_len:
                best_len = zlen
                best_m = m_pred
                rz = cand_rz
    r8 = _pack_self_delimiting_grid(z8_q.astype(np.int32), Z8_V3_CHANNELS, CHUNK_Z8)
    r4 = _pack_self_delimiting_grid(z4_q.astype(np.int32), Z4_V3_CHANNELS, CHUNK_Y4)
    if has_alpha:
        ra = encode_binary_mask_rans16(alpha_blk_u8, alpha_p1_u12)  # type: ignore[arg-type]
        return (best_m | 0x80), (rz + r8 + r4 + ra)
    return best_m, (rz + r8 + r4)


RANS_BYTE_L = 1 << 23
RANS_SCALE_BITS = 12
RANS_SCALE_M = 1 << RANS_SCALE_BITS
JBIG10_OFFSETS: tuple[tuple[int, int], ...] = (
    (-2, -1), (-2, 0), (-2, 1),
    (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
    (0, -2), (0, -1),
)


def _strip16_binary_contexts(blk256: np.ndarray) -> np.ndarray:
    strips = (blk256 != 0).astype(np.int32).reshape(16, 16, 256)
    pad = np.zeros((16, 18, 260), dtype=np.int32)
    pad[:, 2:18, 2:258] = strips
    ctx = np.zeros((16, 16, 256), dtype=np.int32)
    for bi, (dy, dx) in enumerate(JBIG10_OFFSETS):
        ctx |= (pad[:, 2 + dy:18 + dy, 2 + dx:258 + dx] << bi)
    return ctx


def fit_binary_mask_rans16_table(bmask_hw: np.ndarray, active_chunk_grid: np.ndarray | None = None) -> np.ndarray:
    """Fit 1024-entry 12-bit rANS probability table P(bit=1 | 10-bit JBIG causal neighborhood) in [1, 4095]."""
    h, w = bmask_hw.shape
    c0 = np.ones(1024, dtype=np.float64)
    c1 = np.ones(1024, dtype=np.float64)
    gh, gw = h // CHUNK_NATIVE, w // CHUNK_NATIVE
    for cy in range(gh):
        for cx in range(gw):
            if active_chunk_grid is not None and not bool(active_chunk_grid[cy, cx]):
                continue
            blk = (bmask_hw[cy * 256:(cy + 1) * 256, cx * 256:(cx + 1) * 256] != 0).astype(np.uint8)
            if not np.any(blk) or np.all(blk):
                continue
            sbs = blk.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3)
            mixed = np.any(sbs != 0, axis=(2, 3)) & (~np.all(sbs != 0, axis=(2, 3)))
            if np.any(mixed):
                ct = _strip16_binary_contexts(blk).reshape(16, 16, 16, 16).transpose(0, 2, 1, 3)
                np.add.at(c1, ct[mixed].ravel(), sbs[mixed].ravel())
                np.add.at(c0, ct[mixed].ravel(), 1 - sbs[mixed].ravel())
    return np.clip(np.round((c1 / (c0 + c1)) * float(RANS_SCALE_M)), 1, RANS_SCALE_M - 1).astype(np.int32)


def encode_p1_u12_table_b64(p1_u12: np.ndarray) -> str:
    arr = np.clip(np.asarray(p1_u12, dtype=np.int32), 1, RANS_SCALE_M - 1).astype("<u2")
    if arr.shape != (1024,):
        raise ValueError("Expected 1024-entry p1_u12 table")
    comp = zstd.ZstdCompressor(level=19).compress(arr.tobytes())
    return comp.hex()


def decode_p1_u12_table_b64(b64_str: str) -> np.ndarray:
    raw = zstd.ZstdDecompressor().decompress(bytes.fromhex(b64_str), max_output_size=4096)
    if len(raw) != 2048:
        raise ValueError("Invalid decoded alpha_p1_u12 byte length")
    arr = np.frombuffer(raw, dtype="<u2").astype(np.int32)
    if np.any(arr < 1) or np.any(arr >= RANS_SCALE_M):
        raise ValueError("Out-of-range rANS binary probability entry")
    return arr


def encode_binary_mask_rans16(blk256_u8: np.ndarray, p1_u12: np.ndarray) -> bytes:
    """Faithful 16-strip interleaved ryg_rans (rans_byte.h) 10-bit JBIG causal binary silhouette encoder."""
    blk = (np.asarray(blk256_u8) != 0).astype(np.uint8)
    if blk.shape != (CHUNK_NATIVE, CHUNK_NATIVE):
        raise ValueError(f"Expected (256, 256) binary mask, got {blk.shape}")
    if not np.any(blk):
        return b"\x00"
    if np.all(blk):
        return b"\x01"
    sbs = blk.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3)  # (16_strip, 16_col, 16_sy, 16_sx)
    has1 = np.any(sbs != 0, axis=(2, 3))
    all1 = np.all(sbs != 0, axis=(2, 3))
    mixed = has1 & (~all1)
    mixed_b = np.packbits(mixed.ravel().astype(np.uint8)).tobytes()
    fill_b = np.packbits(all1[~mixed].astype(np.uint8)).tobytes()
    act_strips = np.nonzero(np.any(mixed, axis=1))[0]
    ns = len(act_strips)
    if ns == 0:
        body = mixed_b + fill_b
        return b"\x02" + struct.pack("<I", len(body)) + body

    ctxs = _strip16_binary_contexts(blk)[act_strips].reshape(ns, 16, 16, 16)
    bits_s = blk.reshape(16, 16, 256)[act_strips].reshape(ns, 16, 16, 16)
    mix_s = mixed[act_strips]

    r = np.full(ns, RANS_BYTE_L, dtype=np.uint64)
    out_rev = bytearray()
    p0_tbl = (RANS_SCALE_M - p1_u12).astype(np.uint64)
    p1_tbl = p1_u12.astype(np.uint64)

    for sy in range(15, -1, -1):
        for col in range(15, -1, -1):
            lanes = np.nonzero(mix_s[:, col])[0]
            if len(lanes) == 0:
                continue
            b_sub = bits_s[lanes, sy, col]
            c_sub = ctxs[lanes, sy, col]
            rl = r[lanes]
            for sx in range(15, -1, -1):
                b = b_sub[:, sx]
                c = c_sub[:, sx]
                freq = np.where(b == 1, p1_tbl[c], p0_tbl[c])
                start = np.where(b == 1, p0_tbl[c], np.uint64(0))
                x_max = ((RANS_BYTE_L >> RANS_SCALE_BITS) << 8) * freq
                over = np.nonzero(rl >= x_max)[0]
                if len(over) > 0:
                    for idx in over[::-1]:
                        xi = int(rl[idx])
                        xm = int(x_max[idx])
                        while xi >= xm:
                            out_rev.append(xi & 0xFF)
                            xi >>= 8
                        rl[idx] = xi
                rl = ((rl // freq) << np.uint64(RANS_SCALE_BITS)) + (rl % freq) + start
            r[lanes] = rl

    out_rev.reverse()
    body = mixed_b + fill_b + r.astype("<u4").tobytes() + bytes(out_rev)
    return b"\x02" + struct.pack("<I", len(body)) + body


def decode_binary_mask_rans16(buf: bytes, p1_u12: np.ndarray, offset: int = 0) -> tuple[np.ndarray, int]:
    """Exact bounds-checked inverse of encode_binary_mask_rans16 (safe under python -O)."""
    if offset < 0 or offset >= len(buf):
        raise ValueError("Truncated binary mask tag")
    first = buf[offset]
    if first == 0:
        return np.zeros((CHUNK_NATIVE, CHUNK_NATIVE), dtype=np.uint8), offset + 1
    if first == 1:
        return np.ones((CHUNK_NATIVE, CHUNK_NATIVE), dtype=np.uint8), offset + 1
    if first != 2 or offset + 5 > len(buf):
        raise ValueError("Invalid or truncated binary mask frame header")
    (body_len,) = struct.unpack_from("<I", buf, offset + 1)
    pos = offset + 5
    end_pos = pos + body_len
    if body_len < 32 or end_pos > len(buf):
        raise ValueError("Invalid binary mask rANS frame")
    mixed = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=32, offset=pos))[:256].astype(bool).reshape(16, 16)
    pos += 32
    n_unmixed = int(np.count_nonzero(~mixed))
    fill_len = (n_unmixed + 7) // 8
    if pos + fill_len > end_pos:
        raise ValueError("Truncated binary mask fill plane")
    fill_bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=fill_len, offset=pos))[:n_unmixed]
    pos += fill_len
    sbs = np.zeros((16, 16, 16, 16), dtype=np.uint8)
    if n_unmixed > 0:
        sbs[~mixed] = fill_bits[:, None, None]
    act_strips = np.nonzero(np.any(mixed, axis=1))[0]
    ns = len(act_strips)
    if ns == 0:
        if pos != end_pos:
            raise ValueError("Trailing bytes in unmixed binary mask frame")
        return sbs.transpose(0, 2, 1, 3).reshape(CHUNK_NATIVE, CHUNK_NATIVE), end_pos

    if pos + 4 * ns > end_pos:
        raise ValueError("Truncated binary mask rANS state header")
    r = np.frombuffer(buf, dtype="<u4", count=ns, offset=pos).astype(np.uint64).copy()
    pos += 4 * ns
    stream = np.frombuffer(buf, dtype=np.uint8, count=end_pos - pos, offset=pos)
    s_len = len(stream)
    s_pos = 0

    pad = np.zeros((ns, 18, 260), dtype=np.int32)
    pad[:, 2:18, 2:258] = sbs[act_strips].transpose(0, 2, 1, 3).reshape(ns, 16, 256)
    mix_s = mixed[act_strips]
    p0_tbl = (RANS_SCALE_M - p1_u12).astype(np.uint64)
    p1_tbl = p1_u12.astype(np.uint64)
    mask_m = np.uint64(RANS_SCALE_M - 1)
    col_lanes = [np.nonzero(mix_s[:, col])[0] for col in range(16)]

    for sy in range(16):
        ry = sy + 2
        for col in range(16):
            lanes = col_lanes[col]
            if len(lanes) == 0:
                continue
            rl = r[lanes]
            x_base = 2 + col * 16
            for sx in range(16):
                rx = x_base + sx
                ctx = (
                    pad[lanes, ry - 2, rx - 1]
                    | (pad[lanes, ry - 2, rx] << 1)
                    | (pad[lanes, ry - 2, rx + 1] << 2)
                    | (pad[lanes, ry - 1, rx - 2] << 3)
                    | (pad[lanes, ry - 1, rx - 1] << 4)
                    | (pad[lanes, ry - 1, rx] << 5)
                    | (pad[lanes, ry - 1, rx + 1] << 6)
                    | (pad[lanes, ry - 1, rx + 2] << 7)
                    | (pad[lanes, ry, rx - 2] << 8)
                    | (pad[lanes, ry, rx - 1] << 9)
                )
                p0 = p0_tbl[ctx]
                xm = rl & mask_m
                bit = (xm >= p0)
                freq = np.where(bit, p1_tbl[ctx], p0)
                start = np.where(bit, p0, np.uint64(0))
                rl = freq * (rl >> np.uint64(RANS_SCALE_BITS)) + xm - start
                pad[lanes, ry, rx] = bit.astype(np.int32)
                under = np.nonzero(rl < RANS_BYTE_L)[0]
                if len(under) > 0:
                    for idx in under:
                        xi = int(rl[idx])
                        while xi < RANS_BYTE_L:
                            if s_pos >= s_len:
                                raise ValueError("Truncated binary mask rANS byte stream")
                            xi = (xi << 8) | int(stream[s_pos])
                            s_pos += 1
                        rl[idx] = xi
            r[lanes] = rl

    if s_pos != s_len:
        raise ValueError("Unconsumed trailing bytes in binary mask rANS stream")
    out = sbs.transpose(0, 2, 1, 3).reshape(CHUNK_NATIVE, CHUNK_NATIVE)
    out.reshape(16, 16, 256)[act_strips] = pad[:, 2:18, 2:258].astype(np.uint8)
    return out, end_pos


def finalize_v4_pyramid_chunk(cand: tuple[int, bytes] | None, comp: zstd.ZstdCompressor) -> bytes:
    if cand is None:
        payload = struct.pack("<HBB", CHUNK_BLOB_V4_MAGIC, 0xFF, 0)
        crc = zlib.crc32(payload) & MASK32
        return payload + struct.pack("<I", crc)
    mode_byte, raw = cand
    compressed = comp.compress(raw)
    header = struct.pack("<HBBI", CHUNK_BLOB_V4_MAGIC, mode_byte, 0, len(compressed))
    body = header + compressed
    crc = zlib.crc32(body) & MASK32
    return body + struct.pack("<I", crc)


def decode_v4_pyramid_chunk_ex(
    blob: bytes,
    z16_base_i16: np.ndarray,
    zstd_dict: Any | None = None,
    alpha_p1_u12: np.ndarray | None = None,
    *,
    decode_alpha: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Losslessly decode V4 (0x5655) self-delimiting pyramid chunk (+ optional 1-bit rANS alpha mask)."""
    if len(blob) < 8:
        raise ValueError("Truncated SC-VRP V4 chunk (< 8 bytes)")
    magic, mode_byte, reserved = struct.unpack_from("<HBB", blob, 0)
    if magic != CHUNK_BLOB_V4_MAGIC or reserved != 0:
        raise ValueError("Invalid SC-VRP V4 chunk magic or reserved byte")
    base_i16 = np.asarray(z16_base_i16, dtype=np.int16).reshape(Z16_CHANNELS, 1, 1)
    if mode_byte == 0xFF:
        if len(blob) != 8:
            raise ValueError("Invalid V4 base-only chunk length")
        (expected_crc,) = struct.unpack_from("<I", blob, 4)
        if (zlib.crc32(blob[:4]) & MASK32) != expected_crc:
            raise ValueError("SC-VRP V4 base-only chunk CRC32 mismatch")
        alpha_zero = np.zeros((CHUNK_NATIVE, CHUNK_NATIVE), dtype=np.uint8) if alpha_p1_u12 is not None else None
        return (
            np.broadcast_to(base_i16, (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16)).copy(),
            np.zeros((Z8_V3_CHANNELS, CHUNK_Z8, CHUNK_Z8), dtype=np.int16),
            np.zeros((Z4_V3_CHANNELS, CHUNK_Y4, CHUNK_Y4), dtype=np.int16),
            alpha_zero,
        )
    has_alpha = (mode_byte & 0x80) != 0
    pred_mode = mode_byte & 0x7F
    if pred_mode not in (0, 1, 2) or len(blob) < 12:
        raise ValueError("Invalid SC-VRP V4 predictor mode or header")
    (_, _, _, comp_len) = struct.unpack_from("<HBBI", blob, 0)
    if 8 + comp_len + 4 != len(blob):
        raise ValueError("SC-VRP V4 chunk compressed length mismatch")
    (expected_crc,) = struct.unpack_from("<I", blob, 8 + comp_len)
    if (zlib.crc32(blob[:8 + comp_len]) & MASK32) != expected_crc:
        raise ValueError("SC-VRP V4 chunk CRC32 mismatch")
    decomp = zstd.ZstdDecompressor(dict_data=zstd_dict) if zstd_dict is not None else zstd.ZstdDecompressor()
    raw = decomp.decompress(blob[8:8 + comp_len], max_output_size=2 * 1024 * 1024)
    zd_pred, pos = _unpack_self_delimiting_grid(raw, Z16_CHANNELS, CHUNK_Z16, 0)
    z8_i32, pos = _unpack_self_delimiting_grid(raw, Z8_V3_CHANNELS, CHUNK_Z8, pos)
    z4_i32, pos = _unpack_self_delimiting_grid(raw, Z4_V3_CHANNELS, CHUNK_Y4, pos)
    alpha_u8: np.ndarray | None = None
    if has_alpha:
        if alpha_p1_u12 is None:
            raise ValueError("V4 chunk contains 1-bit alpha mask without header alpha_p1_u12 table")
        if decode_alpha:
            alpha_u8, pos = decode_binary_mask_rans16(raw, alpha_p1_u12, pos)
        else:
            # Validate framing without running 16-strip rANS when chunk is only accessed for 8px latent moat
            if pos >= len(raw):
                raise ValueError("Truncated binary mask tag")
            tag0 = raw[pos]
            if tag0 in (0, 1):
                pos += 1
            elif tag0 == 2:
                if pos + 5 > len(raw):
                    raise ValueError("Truncated binary mask frame length")
                (blen,) = struct.unpack_from("<I", raw, pos + 1)
                if blen < 32 or pos + 5 + blen > len(raw):
                    raise ValueError("Invalid binary mask frame length")
                pos += 5 + blen
            else:
                raise ValueError("Invalid binary mask tag byte")
    if pos != len(raw):
        raise ValueError("Corrupted SC-VRP V4 chunk payload")
    if pred_mode == 1:
        np.cumsum(zd_pred, axis=2, out=zd_pred)
    elif pred_mode == 2:
        np.cumsum(zd_pred, axis=1, out=zd_pred)
        np.cumsum(zd_pred, axis=2, out=zd_pred)
    z16_i32 = zd_pred + base_i16.astype(np.int32)
    if (
        np.any(z16_i32 < -32768) or np.any(z16_i32 > 32767)
        or np.any(z8_i32 < -32768) or np.any(z8_i32 > 32767)
        or np.any(z4_i32 < -32768) or np.any(z4_i32 > 32767)
    ):
        raise ValueError("Decoded SC-VRP V4 int16 overflow")
    return z16_i32.astype(np.int16), z8_i32.astype(np.int16), z4_i32.astype(np.int16), alpha_u8


def decode_v4_pyramid_chunk(
    blob: bytes,
    z16_base_i16: np.ndarray,
    zstd_dict: Any | None = None,
    alpha_p1_u12: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly decode V4 (0x5655) self-delimiting pyramid chunk with CRC32 & int16 range validation."""
    z16_q, z8_q, z4_q, _ = decode_v4_pyramid_chunk_ex(blob, z16_base_i16, zstd_dict=zstd_dict, alpha_p1_u12=alpha_p1_u12)
    return z16_q, z8_q, z4_q


def build_raw_chunk_candidates(z16_q: np.ndarray, y4_q: np.ndarray) -> tuple[tuple[int, bytes], tuple[int, bytes]] | None:
    """Build raw uncompressed V1 (per-channel) and V2 (coupled cell-gated) chunk payloads, or None if all-zero."""
    z16_q = np.ascontiguousarray(z16_q, dtype=np.int16)
    y4_q = np.ascontiguousarray(y4_q, dtype=np.int16)
    if z16_q.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16) or y4_q.shape != (Y4_CHANNELS, CHUNK_Y4, CHUNK_Y4):
        raise ValueError(f"Unexpected chunk shapes: {z16_q.shape}, {y4_q.shape}")
    if not np.any(z16_q) and not np.any(y4_q):
        return None

    probe = zstd.ZstdCompressor(level=3)
    y_meso = y4_q[:MESO_CHANNELS]
    y_fine = y4_q[MESO_CHANNELS:]

    def best_raw(grid: np.ndarray, modes: tuple[int, ...]) -> tuple[int, bytes]:
        best_m = 0
        best_b = b""
        best_z = 1 << 30
        for m in modes:
            raw = pack_sparse_i32_planes(_apply_lorenzo_forward(grid, m))
            zlen = len(probe.compress(raw))
            if zlen < best_z:
                best_z = zlen
                best_m = m
                best_b = raw
        return best_m, best_b

    mz, rz = best_raw(z16_q, (0, 1, 2))
    mm, rm = best_raw(y_meso, (0, 1, 2))
    mf, rf = best_raw(y_fine, (0, 1))
    mode_v1 = (mz & 3) | ((mm & 3) << 2) | ((mf & 3) << 4)
    raw_v1 = rz + rm + rf

    mode_v2, rz_v2 = _pack_compact_z16(z16_q)
    raw_v2 = rz_v2 + _pack_coupled_y4(y4_q)
    return (mode_v1, raw_v1), (mode_v2, raw_v2)


def finalize_chunk_from_candidates(
    cands: tuple[tuple[int, bytes], tuple[int, bytes]] | None,
    comp: zstd.ZstdCompressor,
) -> bytes:
    if cands is None:
        payload = struct.pack("<HBB", CHUNK_BLOB_MAGIC, 0xFF, 0)
        crc = zlib.crc32(payload) & MASK32
        return payload + struct.pack("<I", crc)
    (mode_v1, raw_v1), (mode_v2, raw_v2) = cands
    c1 = comp.compress(raw_v1)
    c2 = comp.compress(raw_v2)
    if len(c2) <= len(c1):
        magic, mode_byte, compressed = CHUNK_BLOB_V2_MAGIC, mode_v2, c2
    else:
        magic, mode_byte, compressed = CHUNK_BLOB_MAGIC, mode_v1, c1
    header = struct.pack("<HBBI", magic, mode_byte, 0, len(compressed))
    body = header + compressed
    crc = zlib.crc32(body) & MASK32
    return body + struct.pack("<I", crc)


def encode_latent_chunk(
    z16_q: np.ndarray,
    y4_q: np.ndarray,
    zstd_level: int = 19,
    zstd_dict_bytes: bytes | None = None,
) -> bytes:
    """Losslessly encode one 256x256-native-px chunk choosing min(V1 per-channel, V2 coupled cell-gated)."""
    cands = build_raw_chunk_candidates(z16_q, y4_q)
    if cands is None:
        return finalize_chunk_from_candidates(None, None)  # type: ignore[arg-type]
    if zstd_dict_bytes is not None:
        zdict = zstd.ZstdCompressionDict(zstd_dict_bytes)
        comp = zstd.ZstdCompressor(level=int(zstd_level), dict_data=zdict)
    else:
        comp = zstd.ZstdCompressor(level=int(zstd_level))
    return finalize_chunk_from_candidates(cands, comp)


def decode_latent_chunk(blob: bytes, zstd_dict: Any | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly decode V1 (0x5652) or V2 (0x5653) chunk with strict CRC32 & structural validation."""
    if len(blob) < 8:
        raise ValueError("Truncated SC-VRP latent chunk (< 8 bytes)")
    magic, mode_byte, reserved = struct.unpack_from("<HBB", blob, 0)
    if magic not in (CHUNK_BLOB_MAGIC, CHUNK_BLOB_V2_MAGIC) or reserved != 0:
        raise ValueError("Invalid SC-VRP latent chunk magic or reserved byte")
    if mode_byte == 0xFF:
        if len(blob) != 8:
            raise ValueError("Invalid all-zero chunk length")
        (expected_crc,) = struct.unpack_from("<I", blob, 4)
        if (zlib.crc32(blob[:4]) & MASK32) != expected_crc:
            raise ValueError("SC-VRP all-zero chunk CRC32 mismatch")
        return (
            np.zeros((Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16), dtype=np.int16),
            np.zeros((Y4_CHANNELS, CHUNK_Y4, CHUNK_Y4), dtype=np.int16),
        )

    if len(blob) < 12:
        raise ValueError("Truncated SC-VRP compressed chunk header")
    (_, _, _, comp_len) = struct.unpack_from("<HBBI", blob, 0)
    if 8 + comp_len + 4 != len(blob):
        raise ValueError("SC-VRP chunk compressed length mismatch")
    (expected_crc,) = struct.unpack_from("<I", blob, 8 + comp_len)
    if (zlib.crc32(blob[:8 + comp_len]) & MASK32) != expected_crc:
        raise ValueError("SC-VRP chunk CRC32 mismatch")

    decomp = zstd.ZstdDecompressor(dict_data=zstd_dict) if zstd_dict is not None else zstd.ZstdDecompressor()
    raw = decomp.decompress(blob[8:8 + comp_len], max_output_size=2 * 1024 * 1024)

    if magic == CHUNK_BLOB_V2_MAGIC:
        z16_q, pos = _unpack_compact_z16(raw, mode_byte, 0)
        y4_q, pos = _unpack_coupled_y4(raw, pos)
        if pos != len(raw):
            raise ValueError("Corrupted SC-VRP V2 chunk payload")
        return z16_q, y4_q

    mz = mode_byte & 3
    mm = (mode_byte >> 2) & 3
    mf = (mode_byte >> 4) & 3
    if mz > 2 or mm > 2 or mf > 2 or (mode_byte >> 6) != 0:
        raise ValueError("Invalid predictor mode flags in SC-VRP chunk")

    dz, pos = unpack_sparse_i32_planes(raw, 0)
    dm, pos = unpack_sparse_i32_planes(raw, pos)
    df, pos = unpack_sparse_i32_planes(raw, pos)
    if pos != len(raw):
        raise ValueError("Trailing bytes in decompressed SC-VRP chunk")
    if dz.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16) or dm.shape != (MESO_CHANNELS, CHUNK_Y4, CHUNK_Y4) or df.shape != (FINE_CHANNELS, CHUNK_Y4, CHUNK_Y4):
        raise ValueError("Decoded sub-band shapes differ from SC-VRP specification")

    z16_q = _apply_lorenzo_inverse(dz, mz)
    y_meso = _apply_lorenzo_inverse(dm, mm)
    y_fine = _apply_lorenzo_inverse(df, mf)
    return z16_q, np.concatenate((y_meso, y_fine), axis=0)


# ---------------------------------------------------------------------------
# 3. Material Chunk File Container (.scvrp) & Bounded Window Gather
# ---------------------------------------------------------------------------

def pack_material_stream(header_dict: dict[str, Any], chunk_blobs: list[bytes]) -> bytes:
    """Serialize material header + uint32 chunk offset table + chunk payloads."""
    hdr_json = (json.dumps(header_dict, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    n_chunks = len(chunk_blobs)
    offsets = np.zeros(n_chunks + 1, dtype="<u4")
    pos = 0
    for i, b in enumerate(chunk_blobs):
        offsets[i] = pos
        pos += len(b)
    offsets[n_chunks] = pos
    prefix = CHUNK_STREAM_MAGIC + struct.pack("<II", len(hdr_json), n_chunks) + hdr_json + offsets.tobytes()
    crc = zlib.crc32(prefix) & MASK32
    return prefix + struct.pack("<I", crc) + b"".join(chunk_blobs)


class MaterialChunkReader:
    """Bounded random-access reader for one paid .scvrp material stream (never decodes whole texture)."""

    def __init__(self, path, zstd_dict_bytes: bytes | None = None):
        self.path = path
        self._zdict = zstd.ZstdCompressionDict(zstd_dict_bytes) if zstd_dict_bytes is not None else None
        self._fp = open(path, "rb")
        head = self._fp.read(16)
        if len(head) != 16 or head[:8] != CHUNK_STREAM_MAGIC:
            self._fp.close()
            raise ValueError(f"Invalid .scvrp stream magic: {path}")
        hdr_len, n_chunks = struct.unpack("<II", head[8:16])
        if hdr_len == 0 or hdr_len > 1024 * 1024 or n_chunks == 0 or n_chunks > 16384:
            self._fp.close()
            raise ValueError("Out-of-bounds .scvrp header/chunk directory")
        hdr_bytes = self._fp.read(hdr_len)
        off_bytes = self._fp.read((n_chunks + 1) * 4)
        crc_bytes = self._fp.read(4)
        if len(hdr_bytes) != hdr_len or len(off_bytes) != (n_chunks + 1) * 4 or len(crc_bytes) != 4:
            self._fp.close()
            raise ValueError("Truncated .scvrp directory")
        (expected_crc,) = struct.unpack("<I", crc_bytes)
        actual_crc = zlib.crc32(head + hdr_bytes + off_bytes) & MASK32
        if actual_crc != expected_crc:
            self._fp.close()
            raise ValueError(".scvrp directory CRC32 mismatch")

        self.header = json.loads(hdr_bytes.decode("utf-8"))
        self.offsets = np.frombuffer(off_bytes, dtype="<u4").copy()
        self.payload_base = 16 + hdr_len + (n_chunks + 1) * 4 + 4
        self.directory_bytes = self.payload_base
        h, w, c = self.header["native_shape"]
        self.is_const_all = bool(np.asarray(self.header["const_mask9"], dtype=bool).all())
        if self.is_const_all:
            if h < 4 or w < 4 or h % 4 != 0 or w % 4 != 0 or c != 9 or n_chunks < 1:
                self._fp.close()
                raise ValueError(f"Unsupported constant native_shape in .scvrp: {(h, w, c)}")
            self.grid_h = max(1, h // CHUNK_NATIVE)
            self.grid_w = max(1, w // CHUNK_NATIVE)
        else:
            if h % CHUNK_NATIVE != 0 or w % CHUNK_NATIVE != 0 or c != 9:
                self._fp.close()
                raise ValueError(f"Unsupported native_shape in .scvrp: {(h, w, c)}")
            self.grid_h = h // CHUNK_NATIVE
            self.grid_w = w // CHUNK_NATIVE
            if self.grid_h * self.grid_w != n_chunks:
                self._fp.close()
                raise ValueError("Chunk count mismatch vs native_shape")
        self.step_z = np.asarray(self.header["step_z_fp16"], dtype=np.float16).astype(np.float32)[:, None, None]
        self.arch = str(self.header.get("arch", "v1_coupled24"))
        self.is_pyramid = self.arch in ("v3_pyr14", "v5_ycocg_bimodal")
        self.z16_base_i16 = np.asarray(self.header.get("z16_base_i16", [0] * Z16_CHANNELS), dtype=np.int16)
        self.has_exact_alpha_mask = bool(self.header.get("has_exact_alpha_mask", False))
        self.alpha_p1_u12 = (
            decode_p1_u12_table_b64(self.header["alpha_p1_u12_zstd_b64"])
            if self.has_exact_alpha_mask
            else None
        )
        self.last_alpha_window: np.ndarray | None = None
        if self.is_pyramid:
            self.step_z8 = np.asarray(self.header["step_z8_fp16"], dtype=np.float16).astype(np.float32)[:, None, None]
            self.step_z4 = np.asarray(self.header["step_z4_fp16"], dtype=np.float16).astype(np.float32)[:, None, None]
            self.step_y = self.step_z4
        else:
            self.step_y = np.asarray(self.header["step_y_fp16"], dtype=np.float16).astype(np.float32)[:, None, None]

    def close(self) -> None:
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def read_chunk(self, cy: int, cx: int) -> tuple[np.ndarray, np.ndarray, int]:
        gy = int(cy) % self.grid_h
        gx = int(cx) % self.grid_w
        idx = gy * self.grid_w + gx
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        length = end - start
        if length < 8:
            raise ValueError("Invalid chunk byte span")
        self._fp.seek(self.payload_base + start)
        blob = self._fp.read(length)
        if len(blob) != length:
            raise ValueError("Truncated chunk payload read")
        z16_q, y4_q = decode_latent_chunk(blob, zstd_dict=self._zdict)
        return z16_q, y4_q, length

    def read_v3_chunk_ex(
        self, cy: int, cx: int, *, decode_alpha: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
        gy = int(cy) % self.grid_h
        gx = int(cx) % self.grid_w
        idx = gy * self.grid_w + gx
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        length = end - start
        if length < 8:
            raise ValueError("Invalid V3 chunk byte span")
        self._fp.seek(self.payload_base + start)
        blob = self._fp.read(length)
        if len(blob) != length:
            raise ValueError("Truncated V3 chunk payload read")
        if len(blob) >= 2 and struct.unpack_from("<H", blob, 0)[0] == CHUNK_BLOB_V4_MAGIC:
            z16_q, z8_q, z4_q, alpha_u8 = decode_v4_pyramid_chunk_ex(
                blob, self.z16_base_i16, zstd_dict=self._zdict, alpha_p1_u12=self.alpha_p1_u12,
                decode_alpha=decode_alpha,
            )
        else:
            z16_q, z8_q, z4_q = decode_v3_pyramid_chunk(blob, zstd_dict=self._zdict)
            alpha_u8 = None
        return z16_q, z8_q, z4_q, alpha_u8, length

    def read_v3_chunk(self, cy: int, cx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        z16_q, z8_q, z4_q, _, length = self.read_v3_chunk_ex(cy, cx, decode_alpha=False)
        return z16_q, z8_q, z4_q, length

    def gather_latent_window(self, x0: int, y0: int, w_out: int, h_out: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Gather dequantized /4 latent window covering [x0-8, x0+w_out+8) x [y0-8, y0+h_out+8)."""
        if x0 % 4 != 0 or y0 % 4 != 0 or w_out % 4 != 0 or h_out % 4 != 0:
            raise ValueError("Latent window origin/size must align to 4 native pixels")
        h_full, w_full, _ = self.header["native_shape"]
        h4, w4 = h_out // 4, w_out // 4
        win_h4, win_w4 = h4 + 4, w4 + 4
        out_c = PYR14_CHANNELS if self.is_pyramid else (Y4_CHANNELS + Z16_CHANNELS)
        if self.is_const_all:
            receipt = {
                "chunks_touched": 0,
                "chunk_coords": [],
                "chunk_payload_bytes": 0,
                "directory_bytes": self.directory_bytes,
                "cold_read_total_bytes": self.directory_bytes,
            }
            return np.zeros((out_c, win_h4, win_w4), dtype=np.float32), receipt
        h4_full, w4_full = h_full // 4, w_full // 4

        cy4_start = (y0 // 4) - 2
        cx4_start = (x0 // 4) - 2
        ys4 = (np.arange(cy4_start, cy4_start + win_h4, dtype=np.int64) % h4_full)
        xs4 = (np.arange(cx4_start, cx4_start + win_w4, dtype=np.int64) % w4_full)
        h16_full, w16_full = h_full // 16, w_full // 16

        if self.is_pyramid:
            h8_full, w8_full = h_full // 8, w_full // 8
            n8y = 2 * ys4 - 1
            iy8_0 = (n8y // 4) % h8_full
            iy8_1 = (iy8_0 + 1) % h8_full
            wy8_1 = (n8y % 4).astype(np.float32) * np.float32(0.25)
            wy8_0 = np.float32(1.0) - wy8_1

            n8x = 2 * xs4 - 1
            ix8_0 = (n8x // 4) % w8_full
            ix8_1 = (ix8_0 + 1) % w8_full
            wx8_1 = (n8x % 4).astype(np.float32) * np.float32(0.25)
            wx8_0 = np.float32(1.0) - wx8_1

            n16y = 2 * ys4 - 3
            iy16_0 = (n16y // 8) % h16_full
            iy16_1 = (iy16_0 + 1) % h16_full
            wy16_1 = (n16y % 8).astype(np.float32) * np.float32(0.125)
            wy16_0 = np.float32(1.0) - wy16_1

            n16x = 2 * xs4 - 3
            ix16_0 = (n16x // 8) % w16_full
            ix16_1 = (ix16_0 + 1) % w16_full
            wx16_1 = (n16x % 8).astype(np.float32) * np.float32(0.125)
            wx16_0 = np.float32(1.0) - wx16_1

            chunk_ys = sorted(
                {int(y // CHUNK_Y4) for y in ys4}
                | {int(y // CHUNK_Z8) for y in iy8_0}
                | {int(y // CHUNK_Z8) for y in iy8_1}
                | {int(y // CHUNK_Z16) for y in iy16_0}
                | {int(y // CHUNK_Z16) for y in iy16_1}
            )
            chunk_xs = sorted(
                {int(x // CHUNK_Y4) for x in xs4}
                | {int(x // CHUNK_Z8) for x in ix8_0}
                | {int(x // CHUNK_Z8) for x in ix8_1}
                | {int(x // CHUNK_Z16) for x in ix16_0}
                | {int(x // CHUNK_Z16) for x in ix16_1}
            )
            if self.has_exact_alpha_mask:
                ys_px = (np.arange(int(y0), int(y0) + int(h_out), dtype=np.int64) % h_full)
                xs_px = (np.arange(int(x0), int(x0) + int(w_out), dtype=np.int64) % w_full)
                need_alpha_coords = {
                    (int(cy_a), int(cx_a))
                    for cy_a in {int(y // CHUNK_NATIVE) for y in ys_px}
                    for cx_a in {int(x // CHUNK_NATIVE) for x in xs_px}
                }
            else:
                ys_px = None
                xs_px = None
                need_alpha_coords = set()

            v3_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            alpha_cache: dict[tuple[int, int], np.ndarray] = {}
            payload_b = 0
            for cy in chunk_ys:
                for cx in chunk_xs:
                    want_a = (cy, cx) in need_alpha_coords
                    z16_q, z8_q, z4_q, alpha_u8, nb = self.read_v3_chunk_ex(cy, cx, decode_alpha=want_a)
                    v3_cache[(cy, cx)] = (z16_q, z8_q, z4_q)
                    if want_a:
                        alpha_cache[(cy, cx)] = (
                            alpha_u8 if alpha_u8 is not None else np.zeros((CHUNK_NATIVE, CHUNK_NATIVE), dtype=np.uint8)
                        )
                    payload_b += nb

            if self.has_exact_alpha_mask and ys_px is not None and xs_px is not None:
                alpha_win = np.empty((h_out, w_out), dtype=np.float32)
                for cy_a in sorted({int(y // CHUNK_NATIVE) for y in ys_px}):
                    ym_a = (ys_px // CHUNK_NATIVE) == cy_a
                    yi_a = np.flatnonzero(ym_a)
                    ly_a = ys_px[yi_a] % CHUNK_NATIVE
                    for cx_a in sorted({int(x // CHUNK_NATIVE) for x in xs_px}):
                        xm_a = (xs_px // CHUNK_NATIVE) == cx_a
                        xi_a = np.flatnonzero(xm_a)
                        lx_a = xs_px[xi_a] % CHUNK_NATIVE
                        if (cy_a, cx_a) not in alpha_cache:
                            _, _, _, a_extra, nb_e = self.read_v3_chunk_ex(cy_a, cx_a, decode_alpha=True)
                            alpha_cache[(cy_a, cx_a)] = (
                                a_extra if a_extra is not None else np.zeros((CHUNK_NATIVE, CHUNK_NATIVE), dtype=np.uint8)
                            )
                            payload_b += nb_e
                        blk_a = alpha_cache[(cy_a, cx_a)]
                        alpha_win[yi_a[:, None], xi_a[None, :]] = blk_a[ly_a[:, None], lx_a[None, :]].astype(np.float32)
                self.last_alpha_window = alpha_win
            else:
                self.last_alpha_window = None

            def _fetch_v3(gy: np.ndarray, gx: np.ndarray, c_dim: int, ch_sz: int, slot: int, step_arr: np.ndarray) -> np.ndarray:
                out_g = np.empty((c_dim, len(gy), len(gx)), dtype=np.float32)
                for cy in sorted({int(y // ch_sz) for y in gy}):
                    ym = (gy // ch_sz) == cy
                    yi = np.flatnonzero(ym)
                    ly = gy[yi] % ch_sz
                    for cx in sorted({int(x // ch_sz) for x in gx}):
                        xm = (gx // ch_sz) == cx
                        xi = np.flatnonzero(xm)
                        lx = gx[xi] % ch_sz
                        q_arr = v3_cache[(cy, cx)][slot]
                        out_g[:, yi[:, None], xi[None, :]] = q_arr[:, ly[:, None], lx[None, :]].astype(np.float32) * step_arr
                return out_g

            z4_win = _fetch_v3(ys4, xs4, Z4_V3_CHANNELS, CHUNK_Y4, 2, self.step_z4)
            z8_00 = _fetch_v3(iy8_0, ix8_0, Z8_V3_CHANNELS, CHUNK_Z8, 1, self.step_z8)
            z8_01 = _fetch_v3(iy8_0, ix8_1, Z8_V3_CHANNELS, CHUNK_Z8, 1, self.step_z8)
            z8_10 = _fetch_v3(iy8_1, ix8_0, Z8_V3_CHANNELS, CHUNK_Z8, 1, self.step_z8)
            z8_11 = _fetch_v3(iy8_1, ix8_1, Z8_V3_CHANNELS, CHUNK_Z8, 1, self.step_z8)
            z8_at_4 = (
                (z8_00 * wx8_0[None, None, :] + z8_01 * wx8_1[None, None, :]) * wy8_0[None, :, None]
                + (z8_10 * wx8_0[None, None, :] + z8_11 * wx8_1[None, None, :]) * wy8_1[None, :, None]
            ).astype(np.float32)

            z16_00 = _fetch_v3(iy16_0, ix16_0, Z16_CHANNELS, CHUNK_Z16, 0, self.step_z)
            z16_01 = _fetch_v3(iy16_0, ix16_1, Z16_CHANNELS, CHUNK_Z16, 0, self.step_z)
            z16_10 = _fetch_v3(iy16_1, ix16_0, Z16_CHANNELS, CHUNK_Z16, 0, self.step_z)
            z16_11 = _fetch_v3(iy16_1, ix16_1, Z16_CHANNELS, CHUNK_Z16, 0, self.step_z)
            z16_at_4 = (
                (z16_00 * wx16_0[None, None, :] + z16_01 * wx16_1[None, None, :]) * wy16_0[None, :, None]
                + (z16_10 * wx16_0[None, None, :] + z16_11 * wx16_1[None, None, :]) * wy16_1[None, :, None]
            ).astype(np.float32)

            receipt = {
                "chunks_touched": len(v3_cache),
                "chunk_coords": [[cy, cx] for cy, cx in sorted(v3_cache)],
                "chunk_payload_bytes": payload_b,
                "directory_bytes": self.directory_bytes,
                "cold_read_total_bytes": self.directory_bytes + payload_b,
            }
            return np.concatenate((z4_win, z8_at_4, z16_at_4), axis=0), receipt

        use_bilinear_z16 = (self.header.get("z16_interp", "nearest") == "bilinear")

        if use_bilinear_z16:
            num_y = 2 * ys4 - 3
            iy0 = (num_y // 8) % h16_full
            iy1 = (iy0 + 1) % h16_full
            wy1 = (num_y % 8).astype(np.float32) * np.float32(0.125)
            wy0 = np.float32(1.0) - wy1

            num_x = 2 * xs4 - 3
            ix0 = (num_x // 8) % w16_full
            ix1 = (ix0 + 1) % w16_full
            wx1 = (num_x % 8).astype(np.float32) * np.float32(0.125)
            wx0 = np.float32(1.0) - wx1

            chunk_ys = sorted({int(y // CHUNK_Y4) for y in ys4} | {int(y // CHUNK_Z16) for y in iy0} | {int(y // CHUNK_Z16) for y in iy1})
            chunk_xs = sorted({int(x // CHUNK_Y4) for x in xs4} | {int(x // CHUNK_Z16) for x in ix0} | {int(x // CHUNK_Z16) for x in ix1})
        else:
            chunk_ys = sorted({int(y // CHUNK_Y4) for y in ys4})
            chunk_xs = sorted({int(x // CHUNK_Y4) for x in xs4})

        cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        payload_bytes_read = 0
        for cy in chunk_ys:
            for cx in chunk_xs:
                z_q, y_q, nbytes = self.read_chunk(cy, cx)
                cache[(cy, cx)] = (z_q, y_q)
                payload_bytes_read += nbytes

        y4_win = np.empty((Y4_CHANNELS, win_h4, win_w4), dtype=np.float32)
        z16_at_4 = np.empty((Z16_CHANNELS, win_h4, win_w4), dtype=np.float32)

        for cy in sorted({int(y // CHUNK_Y4) for y in ys4}):
            ymask = (ys4 // CHUNK_Y4) == cy
            y_indices = np.flatnonzero(ymask)
            ly4 = ys4[y_indices] % CHUNK_Y4
            ly16 = ly4 // 4
            for cx in sorted({int(x // CHUNK_Y4) for x in xs4}):
                xmask = (xs4 // CHUNK_Y4) == cx
                x_indices = np.flatnonzero(xmask)
                lx4 = xs4[x_indices] % CHUNK_Y4
                lx16 = lx4 // 4
                z_q, y_q = cache[(cy, cx)]
                sub_y = y_q[:, ly4[:, None], lx4[None, :]].astype(np.float32) * self.step_y
                y4_win[:, y_indices[:, None], x_indices[None, :]] = sub_y
                if not use_bilinear_z16:
                    sub_z = z_q[:, ly16[:, None], lx16[None, :]].astype(np.float32) * self.step_z
                    z16_at_4[:, y_indices[:, None], x_indices[None, :]] = sub_z

        if use_bilinear_z16:
            def _fetch_z16_grid(gy16: np.ndarray, gx16: np.ndarray) -> np.ndarray:
                out_z = np.empty((Z16_CHANNELS, len(gy16), len(gx16)), dtype=np.float32)
                for cy in sorted({int(y // CHUNK_Z16) for y in gy16}):
                    ym = (gy16 // CHUNK_Z16) == cy
                    yi = np.flatnonzero(ym)
                    ly = gy16[yi] % CHUNK_Z16
                    for cx in sorted({int(x // CHUNK_Z16) for x in gx16}):
                        xm = (gx16 // CHUNK_Z16) == cx
                        xi = np.flatnonzero(xm)
                        lx = gx16[xi] % CHUNK_Z16
                        z_q, _ = cache[(cy, cx)]
                        out_z[:, yi[:, None], xi[None, :]] = z_q[:, ly[:, None], lx[None, :]].astype(np.float32) * self.step_z
                return out_z

            z00 = _fetch_z16_grid(iy0, ix0)
            z01 = _fetch_z16_grid(iy0, ix1)
            z10 = _fetch_z16_grid(iy1, ix0)
            z11 = _fetch_z16_grid(iy1, ix1)
            top = z00 * wx0[None, None, :] + z01 * wx1[None, None, :]
            bot = z10 * wx0[None, None, :] + z11 * wx1[None, None, :]
            z16_at_4 = (top * wy0[None, :, None] + bot * wy1[None, :, None]).astype(np.float32)

        receipt = {
            "chunks_touched": len(cache),
            "chunk_coords": [[cy, cx] for cy, cx in sorted(cache)],
            "chunk_payload_bytes": payload_bytes_read,
            "directory_bytes": self.directory_bytes,
            "cold_read_total_bytes": self.directory_bytes + payload_bytes_read,
        }
        return np.concatenate((y4_win, z16_at_4), axis=0), receipt


# ---------------------------------------------------------------------------
# 4. Pure-NumPy FP16->FP32 Shared Decoder (Exact padding=0 288->272 Engine)
# ---------------------------------------------------------------------------

def load_shared_decoder_fp16(spec_json_path, bin_path) -> dict[str, np.ndarray]:
    spec = json.loads(open(spec_json_path, "rb").read().decode("utf-8"))
    raw = open(bin_path, "rb").read()
    expected_total = sum(int(item["nbytes"]) for item in spec["tensors"])
    if len(raw) != expected_total:
        raise ValueError(f"Shared decoder binary size {len(raw)} != spec {expected_total}")
    weights: dict[str, np.ndarray] = {}
    pos = 0
    for item in spec["tensors"]:
        nbytes = int(item["nbytes"])
        shape = tuple(int(d) for d in item["shape"])
        arr = np.frombuffer(raw, dtype="<f2", count=nbytes // 2, offset=pos).reshape(shape).astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite FP16 weight tensor: {item['name']}")
        weights[item["name"]] = np.ascontiguousarray(arr)
        pos += nbytes
    return weights


def _conv1x1_np(x_chw: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    c_out, c_in, _, _ = weight.shape
    w2d = np.ascontiguousarray(weight.reshape(c_out, c_in), dtype=np.float32)
    x_c = np.ascontiguousarray(x_chw, dtype=np.float32)
    out = np.einsum("oi,ihw->ohw", w2d, x_c, dtype=np.float32, optimize=False)
    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)[:, None, None]
    return out.astype(np.float32, copy=False)


def _dwconv3x3_valid_np(x_chw: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    c, h, w = x_chw.shape
    oh, ow = h - 2, w - 2
    acc = np.zeros((c, oh, ow), dtype=np.float32) if bias is None else np.broadcast_to(bias[:, None, None].astype(np.float32), (c, oh, ow)).copy()
    for ky in range(3):
        for kx in range(3):
            acc += x_chw[:, ky:ky + oh, kx:kx + ow] * weight[:, 0, ky, kx][:, None, None]
    return acc


def _pixel_shuffle_np(x_chw: np.ndarray, r: int = 4) -> np.ndarray:
    c_total, h, w = x_chw.shape
    c_out = c_total // (r * r)
    return x_chw.reshape(c_out, r, r, h, w).transpose(0, 3, 1, 4, 2).reshape(c_out, h * r, w * r).copy()


def _hard_gelu_np(x: np.ndarray) -> np.ndarray:
    gate = np.clip(np.float32(0.30) * x + np.float32(0.5), np.float32(0.0), np.float32(1.0))
    return (x * gate).astype(np.float32, copy=False)


def _leaky_hard_sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.clip(x + np.float32(0.5), np.float32(0.0), np.float32(1.0))


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clamped = np.clip(x, np.float32(-40.0), np.float32(40.0))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-x_clamped, dtype=np.float32))
    return (x * sig).astype(np.float32, copy=False)


def _linear_to_srgb_np(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, np.float32(0.0), np.float32(1.0))
    low = np.float32(12.92) * x
    high = np.float32(1.055) * np.power(np.maximum(x, np.float32(0.0031308)), np.float32(1.0 / 2.4)) - np.float32(0.055)
    return np.where(x <= np.float32(0.0031308), low, high).astype(np.float32)


def forward_window_numpy(
    weights: dict[str, np.ndarray],
    feat24_win: np.ndarray,
    pcg12_280: np.ndarray,
    header: dict[str, Any],
) -> np.ndarray:
    """Pure-NumPy padding=0 forward synthesis from (24, h4+4, w4+4) -> (H_out, W_out, 9) signed native F32.

    Spatial contractions:
      feat24_win: (24, h4+4, w4+4) covering [x0-8, x0+W_out+8)
      DCB valid 3x3: (64, h4+2, w4+2) covering [x0-4, x0+W_out+4)
      AdaLN PixelShuffle(4) + pcg12_280: (44, H_out+8, W_out+8) covering [x0-4, x0+W_out+4)
      fine_dw valid 3x3: (32, H_out+6, W_out+6) covering [x0-3, x0+W_out+3)
      1-px central diff on dh: (2, H_out+4, W_out+4) covering [x0-2, x0+W_out+2)
      center crop: (H_out, W_out, 9) covering [x0, x0+W_out) with ZERO boundary padding!
    """
    mask9 = np.asarray(header["const_mask9"], dtype=bool)
    const9 = np.asarray(header["const_values9"], dtype=np.float32)
    h4 = feat24_win.shape[1] - 4
    w4 = feat24_win.shape[2] - 4
    h_out, w_out = h4 * 4, w4 * 4
    if bool(mask9.all()):
        return np.broadcast_to(const9, (h_out, w_out, 9)).copy()

    is_v3 = (feat24_win.shape[0] == PYR14_CHANNELS)
    rc_expected = weights["renderer.input_proj.weight"].shape[0]
    is_v4 = is_v3 and (weights["renderer.condition_proj.weight"].shape[0] == rc_expected)
    if is_v4:
        # Shift-invariant waffle-free pyramid path: smooth dyadic bilinear /4->/1 cond + zero-bias Z4 contour renderer
        z4_center = feat24_win[:Z4_V3_CHANNELS, 1:-1, 1:-1]  # (2, h4+2, w4+2) covering [-4, H_out+4)
        b0 = _conv1x1_np(feat24_win, weights["up0.weight"], weights["up0.bias"])
        d1 = _conv1x1_np(b0, weights["dcb.conv1.weight"], weights["dcb.conv1.bias"])
        d2 = _hard_gelu_np(_dwconv3x3_valid_np(d1, weights["dcb.conv2.weight"], weights["dcb.conv2.bias"]))
        d3 = _conv1x1_np(d2, weights["dcb.conv3.weight"], weights["dcb.conv3.bias"])
        body = b0[:, 1:-1, 1:-1] + d3
        ffn = _conv1x1_np(_hard_gelu_np(_conv1x1_np(body, weights["dcb.conv4.weight"], weights["dcb.conv4.bias"])),
                          weights["dcb.conv5.weight"], weights["dcb.conv5.bias"])
        body = body + ffn  # (body_ch, h4+2, w4+2) covering [-4, H_out+4)

        cond_4 = _conv1x1_np(body, weights["renderer.condition_proj.weight"], weights["renderer.condition_proj.bias"])
        uy_c = np.arange(2, h_out + 6, dtype=np.int64)
        ux_c = np.arange(2, w_out + 6, dtype=np.int64)
        nyc = 2 * uy_c - 3
        cy0, cy1 = nyc // 8, (nyc // 8) + 1
        cwy1 = (nyc % 8).astype(np.float32) * np.float32(0.125)
        cwy0 = np.float32(1.0) - cwy1
        nxc = 2 * ux_c - 3
        cx0, cx1 = nxc // 8, (nxc // 8) + 1
        cwx1 = (nxc % 8).astype(np.float32) * np.float32(0.125)
        cwx0 = np.float32(1.0) - cwx1
        c00 = cond_4[:, cy0[:, None], cx0[None, :]]
        c01 = cond_4[:, cy0[:, None], cx1[None, :]]
        c10 = cond_4[:, cy1[:, None], cx0[None, :]]
        c11 = cond_4[:, cy1[:, None], cx1[None, :]]
        cond = (
            (c00 * cwx0[None, None, :] + c01 * cwx1[None, None, :]) * cwy0[None, :, None]
            + (c10 * cwx0[None, None, :] + c11 * cwx1[None, None, :]) * cwy1[None, :, None]
        ).astype(np.float32)  # (render_ch, H_out+4, W_out+4) covering [-2, H_out+2)

        lat_up_full = _pixel_shuffle_np(_conv1x1_np(z4_center, weights["renderer.latent_upsample.weight"], None), 4)
        x = _conv1x1_np(lat_up_full[:, 2:-2, 2:-2], weights["renderer.input_proj.weight"], None)

        adaln_out = _conv1x1_np(_silu_np(cond), weights["renderer.adaln.weight"], weights["renderer.adaln.bias"])
        rc = x.shape[0]
        shift, scale, gate = adaln_out[:rc], adaln_out[rc:2 * rc], adaln_out[2 * rc:3 * rc]
        res = x * _leaky_hard_sigmoid_np(scale) + shift
        mlp_h = _silu_np(_conv1x1_np(res, weights["renderer.mlp0.weight"], weights["renderer.mlp0.bias"]))
        mlp_out = _conv1x1_np(mlp_h, weights["renderer.mlp2.weight"], weights["renderer.mlp2.bias"])
        x = x + _leaky_hard_sigmoid_np(gate) * mlp_out

        pcg_scales = header.get("pcg_scales_fp16")
        pcg_sub = pcg12_280[:, 2:-2, 2:-2]
        if pcg_scales is not None:
            s12 = np.repeat(np.asarray(pcg_scales, dtype=np.float16).astype(np.float32), 3)[:, None, None]
            pcg_sub = (pcg_sub * s12).astype(np.float32, copy=False)
        pcg_g = _leaky_hard_sigmoid_np(_conv1x1_np(cond, weights["pcg_gate.weight"], weights["pcg_gate.bias"]))
        gated_pcg = pcg_g * pcg_sub

        f_in = _conv1x1_np(np.concatenate((x, gated_pcg), axis=0), weights["fine_in.weight"], weights["fine_in.bias"])
        f_dw = _hard_gelu_np(_dwconv3x3_valid_np(f_in, weights["fine_dw.weight"], weights["fine_dw.bias"]))
        f_feat = f_in[:, 1:-1, 1:-1] + f_dw  # (fine_ch, H_out+2, W_out+2) covering [-1, H_out+1)

        meso8_full = feat24_win[(Z4_V3_CHANNELS + Z8_V3_CHANNELS):]
        uy_m = np.arange(7, h_out + 9, dtype=np.int64)
        ux_m = np.arange(7, w_out + 9, dtype=np.int64)
        nym = 2 * uy_m - 3
        jy0, jy1 = nym // 8, (nym // 8) + 1
        mwy1 = (nym % 8).astype(np.float32) * np.float32(0.125)
        mwy0 = np.float32(1.0) - mwy1
        nxm = 2 * ux_m - 3
        jx0, jx1 = nxm // 8, (nxm // 8) + 1
        mwx1 = (nxm % 8).astype(np.float32) * np.float32(0.125)
        mwx0 = np.float32(1.0) - mwx1
        m00 = meso8_full[:, jy0[:, None], jx0[None, :]]
        m01 = meso8_full[:, jy0[:, None], jx1[None, :]]
        m10 = meso8_full[:, jy1[:, None], jx0[None, :]]
        m11 = meso8_full[:, jy1[:, None], jx1[None, :]]
        meso8_1 = (
            (m00 * mwx0[None, None, :] + m01 * mwx1[None, None, :]) * mwy0[None, :, None]
            + (m10 * mwx0[None, None, :] + m11 * mwx1[None, None, :]) * mwy1[None, :, None]
        ).astype(np.float32)

        raw10 = (_conv1x1_np(f_feat, weights["head.weight"], weights["head.bias"])
                 + _conv1x1_np(meso8_1, weights["direct_skip.weight"], None))  # (10, H_out+2, W_out+2)
        dh = raw10[0]
        gx = np.float32(0.5) * (dh[1:-1, 2:] - dh[1:-1, :-2])
        gy = np.float32(0.5) * (dh[2:, 1:-1] - dh[:-2, 1:-1])
        core = raw10[:, 1:-1, 1:-1]
        sx = np.float32(2.5) * core[1] + np.float32(3.0) * gx
        sy = np.float32(2.5) * core[2] + np.float32(3.0) * gy
        inv_len = np.float32(1.0) / np.sqrt(np.float32(1.0) + sx * sx + sy * sy)
        nx_signed = (-sx * inv_len).astype(np.float32)
        ny_signed = (-sy * inv_len).astype(np.float32)
        raw_scalars = np.clip(np.float32(4.0) * core[3:10], np.float32(-40.0), np.float32(40.0))
        unit_scalars = np.float32(1.0) / (np.float32(1.0) + np.exp(-raw_scalars, dtype=np.float32))
        lo = np.asarray(header["ranges_lo7"], dtype=np.float32)[:, None, None]
        hi = np.asarray(header["ranges_hi7"], dtype=np.float32)[:, None, None]
        phys7 = lo + (hi - lo) * unit_scalars
        srgb3 = _linear_to_srgb_np(phys7[0:3])
        out_chw = np.concatenate((srgb3, nx_signed[None], ny_signed[None], phys7[3:7]), axis=0)
        out_hwc = np.ascontiguousarray(out_chw.transpose(1, 2, 0), dtype=np.float32)
        if bool(mask9.any()):
            out_hwc[..., mask9] = const9[mask9]
        return out_hwc

    if is_v3:
        lat_center = feat24_win[:(Z4_V3_CHANNELS + Z8_V3_CHANNELS), 1:-1, 1:-1]  # (6, h4+2, w4+2)
        z16_center = feat24_win[(Z4_V3_CHANNELS + Z8_V3_CHANNELS):, 1:-1, 1:-1]  # (8, h4+2, w4+2)
        y4_center = lat_center
    else:
        y4_center = feat24_win[:Y4_CHANNELS, 1:-1, 1:-1]  # (16, h4+2, w4+2)
        z16_center = feat24_win[Y4_CHANNELS:, 1:-1, 1:-1]  # (8, h4+2, w4+2)

    # 1. /4 Body: up0 + PULSE DCB (valid 3x3 depthwise, zero norm)
    b0 = _conv1x1_np(feat24_win, weights["up0.weight"], weights["up0.bias"])
    d1 = _conv1x1_np(b0, weights["dcb.conv1.weight"], weights["dcb.conv1.bias"])
    d2 = _hard_gelu_np(_dwconv3x3_valid_np(d1, weights["dcb.conv2.weight"], weights["dcb.conv2.bias"]))
    d3 = _conv1x1_np(d2, weights["dcb.conv3.weight"], weights["dcb.conv3.bias"])
    body = b0[:, 1:-1, 1:-1] + d3
    ffn = _conv1x1_np(_hard_gelu_np(_conv1x1_np(body, weights["dcb.conv4.weight"], weights["dcb.conv4.bias"])),
                      weights["dcb.conv5.weight"], weights["dcb.conv5.bias"])
    body = body + ffn  # (64, h4+2, w4+2)

    # 2. PULSE AdaLNRenderer (PixelShuffle(4) -> [x0-4, x0+W_out+4))
    lat_up = _pixel_shuffle_np(_conv1x1_np(y4_center, weights["renderer.latent_upsample.weight"],
                                           weights["renderer.latent_upsample.bias"]), 4)
    x = _conv1x1_np(lat_up, weights["renderer.input_proj.weight"], None)
    pos_bias = weights["renderer.position_bias"][0]  # (32, 4, 4)
    x = x + np.tile(pos_bias, (1, h4 + 2, w4 + 2))

    cond = _pixel_shuffle_np(_conv1x1_np(body, weights["renderer.condition_proj.weight"],
                                         weights["renderer.condition_proj.bias"]), 4)
    adaln_out = _conv1x1_np(_silu_np(cond), weights["renderer.adaln.weight"], weights["renderer.adaln.bias"])
    rc = x.shape[0]
    shift, scale, gate = adaln_out[:rc], adaln_out[rc:2 * rc], adaln_out[2 * rc:3 * rc]
    res = x * _leaky_hard_sigmoid_np(scale) + shift
    mlp_h = _silu_np(_conv1x1_np(res, weights["renderer.mlp0.weight"], weights["renderer.mlp0.bias"]))
    mlp_out = _conv1x1_np(mlp_h, weights["renderer.mlp2.weight"], weights["renderer.mlp2.bias"])
    x = x + _leaky_hard_sigmoid_np(gate) * mlp_out  # (32, H_out+8, W_out+8)

    # 3. Gated Rotated PCG3D Micro-Grain + Native 1-px Valid 3x3 Coupled Head
    pcg_scales = header.get("pcg_scales_fp16")
    if pcg_scales is not None:
        s12 = np.repeat(np.asarray(pcg_scales, dtype=np.float16).astype(np.float32), 3)[:, None, None]
        pcg12_eff = (pcg12_280 * s12).astype(np.float32, copy=False)
    else:
        pcg12_eff = pcg12_280
    pcg_g = _leaky_hard_sigmoid_np(_conv1x1_np(cond, weights["pcg_gate.weight"], weights["pcg_gate.bias"]))
    gated_pcg = pcg_g * pcg12_eff  # (12, H_out+8, W_out+8)

    f_in = _conv1x1_np(np.concatenate((x, gated_pcg), axis=0), weights["fine_in.weight"], weights["fine_in.bias"])
    f_dw = _hard_gelu_np(_dwconv3x3_valid_np(f_in, weights["fine_dw.weight"], weights["fine_dw.bias"]))
    f_feat = f_in[:, 1:-1, 1:-1] + f_dw  # (32, H_out+6, W_out+6) covering [-3, H_out+3)

    # Meso direct skip anchor (in v3_pyr14: ONLY smooth bilinear Z16 so zero 4x4 polka-dot blobs can form!)
    if is_v3 or header.get("z16_interp", "nearest") == "bilinear":
        if is_v3:
            meso8_full = feat24_win[(Z4_V3_CHANNELS + Z8_V3_CHANNELS):]
        else:
            meso8_full = feat24_win[Y4_CHANNELS:] + feat24_win[:MESO_CHANNELS]
        uy_px = np.arange(5, h_out + 11, dtype=np.int64)  # [-3, H_out+3) relative to -8 -> H_out+6 pixels
        ux_px = np.arange(5, w_out + 11, dtype=np.int64)
        ny_m = 2 * uy_px - 3
        jy0 = ny_m // 8
        jy1 = jy0 + 1
        mwy1 = (ny_m % 8).astype(np.float32) * np.float32(0.125)
        mwy0 = np.float32(1.0) - mwy1

        nx_m = 2 * ux_px - 3
        jx0 = nx_m // 8
        jx1 = jx0 + 1
        mwx1 = (nx_m % 8).astype(np.float32) * np.float32(0.125)
        mwx0 = np.float32(1.0) - mwx1

        m00 = meso8_full[:, jy0[:, None], jx0[None, :]]
        m01 = meso8_full[:, jy0[:, None], jx1[None, :]]
        m10 = meso8_full[:, jy1[:, None], jx0[None, :]]
        m11 = meso8_full[:, jy1[:, None], jx1[None, :]]
        mtop = m00 * mwx0[None, None, :] + m01 * mwx1[None, None, :]
        mbot = m10 * mwx0[None, None, :] + m11 * mwx1[None, None, :]
        meso8_1 = (mtop * mwy0[None, :, None] + mbot * mwy1[None, :, None]).astype(np.float32)
    else:
        meso8_4 = z16_center + y4_center[:MESO_CHANNELS]
        meso8_1 = np.repeat(np.repeat(meso8_4, 4, axis=1), 4, axis=2)[:, 1:-1, 1:-1]  # (8, H_out+6, W_out+6)
    raw10 = (_conv1x1_np(f_feat, weights["head.weight"], weights["head.bias"])
             + _conv1x1_np(meso8_1, weights["direct_skip.weight"], None))  # (10, H_out+6, W_out+6)

    # 4. Exact padding=0 1-px central difference on micro-height potential dh (raw10[0])
    dh = raw10[0]  # (H_out+6, W_out+6) covering [-3, H_out+3)
    grad_dh_x = np.float32(0.5) * (dh[1:-1, 2:] - dh[1:-1, :-2])  # (H_out+4, W_out+4) covering [-2, H_out+2)
    grad_dh_y = np.float32(0.5) * (dh[2:, 1:-1] - dh[:-2, 1:-1])
    gx = grad_dh_x[2:-2, 2:-2]  # (H_out, W_out) covering [0, H_out)
    gy = grad_dh_y[2:-2, 2:-2]

    core = raw10[:, 3:-3, 3:-3]  # (10, H_out, W_out) covering [0, H_out)
    sx = np.float32(2.5) * core[1] + np.float32(3.0) * gx
    sy = np.float32(2.5) * core[2] + np.float32(3.0) * gy
    inv_len = np.float32(1.0) / np.sqrt(np.float32(1.0) + sx * sx + sy * sy)
    nx_signed = (-sx * inv_len).astype(np.float32)
    ny_signed = (-sy * inv_len).astype(np.float32)

    raw_scalars = np.clip(np.float32(4.0) * core[3:10], np.float32(-40.0), np.float32(40.0))
    unit_scalars = np.float32(1.0) / (np.float32(1.0) + np.exp(-raw_scalars, dtype=np.float32))
    lo = np.asarray(header["ranges_lo7"], dtype=np.float32)[:, None, None]
    hi = np.asarray(header["ranges_hi7"], dtype=np.float32)[:, None, None]
    phys7 = lo + (hi - lo) * unit_scalars
    srgb3 = _linear_to_srgb_np(phys7[0:3])

    out_chw = np.concatenate((srgb3, nx_signed[None], ny_signed[None], phys7[3:7]), axis=0)
    out_hwc = np.ascontiguousarray(out_chw.transpose(1, 2, 0), dtype=np.float32)
    if bool(mask9.any()):
        out_hwc[..., mask9] = const9[mask9]
    return out_hwc
