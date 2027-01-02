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
CHUNK_Z16 = 16
Z16_CHANNELS = 8
Y4_CHANNELS = 16
MESO_CHANNELS = 8
FINE_CHANNELS = 8
MASK32 = 0xFFFFFFFF
CHUNK_STREAM_MAGIC = b"SCVP01\x00\x00"
CHUNK_BLOB_MAGIC = 0x5652  # 'RV' little-endian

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


def encode_latent_chunk(z16_q: np.ndarray, y4_q: np.ndarray, zstd_level: int = 19) -> bytes:
    """Losslessly encode one 256x256-native-px chunk (Z16: 6x16x16 int16, Y4: 16x64x64 int16)."""
    z16_q = np.ascontiguousarray(z16_q, dtype=np.int16)
    y4_q = np.ascontiguousarray(y4_q, dtype=np.int16)
    if z16_q.shape != (Z16_CHANNELS, CHUNK_Z16, CHUNK_Z16) or y4_q.shape != (Y4_CHANNELS, CHUNK_Y4, CHUNK_Y4):
        raise ValueError(f"Unexpected chunk shapes: {z16_q.shape}, {y4_q.shape}")
    if not np.any(z16_q) and not np.any(y4_q):
        # Compact 8-byte all-zero chunk record (magic + flags=0xFF + CRC32)
        payload = struct.pack("<HBB", CHUNK_BLOB_MAGIC, 0xFF, 0)
        crc = zlib.crc32(payload) & MASK32
        return payload + struct.pack("<I", crc)

    comp = zstd.ZstdCompressor(level=int(zstd_level))
    y_meso = y4_q[:MESO_CHANNELS]
    y_fine = y4_q[MESO_CHANNELS:]

    # Choose optimal predictor per sub-band (3x3x2 = 18 fast combinations, or independent raw pre-selection)
    def best_raw(grid: np.ndarray, modes: tuple[int, ...]) -> tuple[int, bytes]:
        best_m = 0
        best_b = b""
        best_z = 1 << 30
        for m in modes:
            raw = pack_sparse_i32_planes(_apply_lorenzo_forward(grid, m))
            zlen = len(comp.compress(raw))
            if zlen < best_z:
                best_z = zlen
                best_m = m
                best_b = raw
        return best_m, best_b

    mz, rz = best_raw(z16_q, (0, 1, 2))
    mm, rm = best_raw(y_meso, (0, 1, 2))
    mf, rf = best_raw(y_fine, (0, 1))
    mode_byte = (mz & 3) | ((mm & 3) << 2) | ((mf & 3) << 4)
    compressed = comp.compress(rz + rm + rf)
    header = struct.pack("<HBBI", CHUNK_BLOB_MAGIC, mode_byte, 0, len(compressed))
    body = header + compressed
    crc = zlib.crc32(body) & MASK32
    return body + struct.pack("<I", crc)


def decode_latent_chunk(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly decode one 256x256-native-px chunk with strict CRC32 & structural validation."""
    if len(blob) < 8:
        raise ValueError("Truncated SC-VRP latent chunk (< 8 bytes)")
    magic, mode_byte, reserved = struct.unpack_from("<HBB", blob, 0)
    if magic != CHUNK_BLOB_MAGIC or reserved != 0:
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

    mz = mode_byte & 3
    mm = (mode_byte >> 2) & 3
    mf = (mode_byte >> 4) & 3
    if mz > 2 or mm > 2 or mf > 2 or (mode_byte >> 6) != 0:
        raise ValueError("Invalid predictor mode flags in SC-VRP chunk")

    raw = zstd.ZstdDecompressor().decompress(blob[8:8 + comp_len], max_output_size=2 * 1024 * 1024)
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

    def __init__(self, path):
        self.path = path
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
        if h % CHUNK_NATIVE != 0 or w % CHUNK_NATIVE != 0 or c != 9:
            self._fp.close()
            raise ValueError(f"Unsupported native_shape in .scvrp: {(h, w, c)}")
        self.grid_h = h // CHUNK_NATIVE
        self.grid_w = w // CHUNK_NATIVE
        if self.grid_h * self.grid_w != n_chunks:
            self._fp.close()
            raise ValueError("Chunk count mismatch vs native_shape")
        self.step_z = np.asarray(self.header["step_z_fp16"], dtype=np.float16).astype(np.float32)[:, None, None]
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
        z16_q, y4_q = decode_latent_chunk(blob)
        return z16_q, y4_q, length

    def gather_latent_window(self, x0: int, y0: int, w_out: int, h_out: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Gather (22, h4+4, w4+4) dequantized /4 latent window covering [x0-8, x0+w_out+8) x [y0-8, y0+h_out+8).

        Touches at most 4 chunks for any 272x272 / 288x288 window!
        """
        if x0 % 4 != 0 or y0 % 4 != 0 or w_out % 4 != 0 or h_out % 4 != 0:
            raise ValueError("Latent window origin/size must align to 4 native pixels")
        h_full, w_full, _ = self.header["native_shape"]
        h4_full, w4_full = h_full // 4, w_full // 4
        h4, w4 = h_out // 4, w_out // 4
        win_h4, win_w4 = h4 + 4, w4 + 4

        cy4_start = (y0 // 4) - 2
        cx4_start = (x0 // 4) - 2
        ys4 = (np.arange(cy4_start, cy4_start + win_h4, dtype=np.int64) % h4_full)
        xs4 = (np.arange(cx4_start, cx4_start + win_w4, dtype=np.int64) % w4_full)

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

        for cy in chunk_ys:
            ymask = (ys4 // CHUNK_Y4) == cy
            y_indices = np.flatnonzero(ymask)
            ly4 = ys4[y_indices] % CHUNK_Y4
            ly16 = ly4 // 4
            for cx in chunk_xs:
                xmask = (xs4 // CHUNK_Y4) == cx
                x_indices = np.flatnonzero(xmask)
                lx4 = xs4[x_indices] % CHUNK_Y4
                lx16 = lx4 // 4
                z_q, y_q = cache[(cy, cx)]
                sub_y = y_q[:, ly4[:, None], lx4[None, :]].astype(np.float32) * self.step_y
                sub_z = z_q[:, ly16[:, None], lx16[None, :]].astype(np.float32) * self.step_z
                y4_win[:, y_indices[:, None], x_indices[None, :]] = sub_y
                z16_at_4[:, y_indices[:, None], x_indices[None, :]] = sub_z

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
    pcg_g = _leaky_hard_sigmoid_np(_conv1x1_np(cond, weights["pcg_gate.weight"], weights["pcg_gate.bias"]))
    gated_pcg = pcg_g * pcg12_280  # (12, H_out+8, W_out+8)

    f_in = _conv1x1_np(np.concatenate((x, gated_pcg), axis=0), weights["fine_in.weight"], weights["fine_in.bias"])
    f_dw = _hard_gelu_np(_dwconv3x3_valid_np(f_in, weights["fine_dw.weight"], weights["fine_dw.bias"]))
    f_feat = f_in[:, 1:-1, 1:-1] + f_dw  # (32, H_out+6, W_out+6) covering [-3, H_out+3)

    # Meso direct skip anchor from z16_center + y4_center[:8] repeated 4x4 to [-4, H_out+4), cropped [-3, H_out+3)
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
