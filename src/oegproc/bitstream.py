"""Core Zero-PyTorch geometry, sparse-grid, UV-gutter & entropy bitstream primitives."""

from __future__ import annotations

import math

import struct

from typing import Tuple

import cv2

import numpy as np

from scipy.ndimage import distance_transform_edt

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import connected_components

import zstandard as zstd

CHF_DIFF = 1

CHF_DDNA = 2

CHF_SPEC = 4

CHF_GLOSS_VAR = 8

CHF_SPEC_VAR = 16

CHF_SPEC_COLOR = 32

CHF_ALPHA = 64

CHF_EMI = 128

CHF_DISPL = 256

CHF_AO = 512

CHF_ROUGH_VAR = 1024

CHF_METAL_VAR = 2048

CHF_ORM_NATIVE = 4096

def pack_sparse_int_grid(q_chw: np.ndarray) -> bytes:
    C, H, W = q_chw.shape
    parts = [np.array([C, H, W], dtype=np.uint16).tobytes()]
    for c in range(C):
        plane = q_chw[c]
        bh, bw = H // 8, W // 8
        blks = plane[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        act = np.any(blks != 0, axis=1)
        act_bytes = np.packbits(act.astype(np.uint8)).tobytes()
        parts.append(struct.pack("<I", len(act_bytes)) + act_bytes)
        act_q = blks[act]
        n_act = len(act_q)
        parts.append(struct.pack("<I", n_act))
        if n_act == 0:
            continue
        nz = act_q != 0
        nz_b = np.packbits(nz.ravel().astype(np.uint8)).tobytes()
        nz_v = act_q[nz]
        n_nz = len(nz_v)
        sign_b = np.packbits((nz_v < 0).astype(np.uint8)).tobytes()
        ab = np.abs(nz_v)
        gt1 = ab > 1
        gt1_b = np.packbits(gt1.astype(np.uint8)).tobytes()
        rem = (ab[gt1] - 2).astype(np.uint16)
        is_u16 = 0 if (len(rem) == 0 or rem.max() < 255) else 1
        rem_b = rem.astype(np.uint8).tobytes() if is_u16 == 0 else rem.tobytes()
        parts.append(struct.pack("<IIIIB", n_nz, len(nz_b), len(sign_b), len(gt1_b), is_u16))
        parts.extend([nz_b, sign_b, gt1_b, struct.pack("<I", len(rem_b)), rem_b])
    return b"".join(parts)

def unpack_sparse_int_grid(buf: bytes, offset: int = 0) -> Tuple[np.ndarray, int]:
    C, H, W = np.frombuffer(buf, dtype=np.uint16, count=3, offset=offset)
    C, H, W = int(C), int(H), int(W)
    pos = offset + 6
    out = np.zeros((C, H, W), dtype=np.int16)
    bh, bw = H // 8, W // 8
    n_blks = bh * bw
    for c in range(C):
        (act_len,) = struct.unpack_from("<I", buf, pos); pos += 4
        act = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=act_len, offset=pos))[:n_blks].astype(bool)
        pos += act_len
        (n_act,) = struct.unpack_from("<I", buf, pos); pos += 4
        if n_act == 0:
            continue
        n_nz, l_nz, l_sg, l_gt, is_u16 = struct.unpack_from("<IIIIB", buf, pos); pos += 17
        nz = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_nz, offset=pos))[:n_act * 64].astype(bool)
        pos += l_nz
        sg = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
        pos += l_sg
        gt1 = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_gt, offset=pos))[:n_nz].astype(bool)
        pos += l_gt
        (l_rem,) = struct.unpack_from("<I", buf, pos); pos += 4
        n_gt1 = int(gt1.sum())
        if n_gt1 > 0:
            dt = np.uint16 if is_u16 else np.uint8
            rem = np.frombuffer(buf, dtype=dt, count=n_gt1, offset=pos).astype(np.int16)
        else:
            rem = np.zeros(0, dtype=np.int16)
        pos += l_rem

        ab = np.ones(n_nz, dtype=np.int16)
        ab[gt1] = rem + 2
        vals = np.where(sg, -ab, ab)
        act_blks = np.zeros(n_act * 64, dtype=np.int16)
        act_blks[nz] = vals
        blks = np.zeros((n_blks, 64), dtype=np.int16)
        blks[act] = act_blks.reshape(n_act, 64)
        out[c, :bh * 8, :bw * 8] = blks.reshape(bh, bw, 8, 8).transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    return out, pos

_GEOM553_SENTINEL = 0xFFFFFFFE

_GEOM554_SENTINEL = 0xFFFFFFFD

def pack_f32_byteshuffle(arr_f32: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype="<f4").ravel()
    n = len(arr)
    if n == 0:
        return struct.pack("<I", 0)
    shuf = np.ascontiguousarray(arr.view(np.uint8).reshape(n, 4).T).tobytes()
    return struct.pack("<I", n) + shuf

def unpack_f32_byteshuffle(buf: bytes, offset: int = 0) -> Tuple[np.ndarray, int]:
    (n,) = struct.unpack_from("<I", buf, offset)
    pos = offset + 4
    if n == 0:
        return np.zeros(0, dtype=np.float32), pos
    b4 = np.frombuffer(buf, dtype=np.uint8, count=n * 4, offset=pos).reshape(4, n)
    pos += n * 4
    arr = np.ascontiguousarray(b4.T).view("<f4").ravel().astype(np.float32)
    return arr, pos

def pack_zigzag_stream(arr_i32: np.ndarray, use_c: bool = True) -> bytes:
    arr = np.asarray(arr_i32, dtype=np.int32).ravel()
    zz = ((arr << 1) ^ (arr >> 31)).astype(np.uint32)
    m16 = (zz >= 253) & (zz < 65536)
    m32 = zz >= 65536
    tags = np.where(m32, 254, np.where(m16, 253, zz)).astype(np.uint8)
    b16 = zz[m16].astype(np.uint16).tobytes()
    b32 = zz[m32].astype(np.uint32).tobytes()
    legacy_raw = struct.pack("<III", len(tags), len(b16) // 2, len(b32) // 4) + tags.tobytes() + b16 + b32

    N = len(arr)
    if N < 64:
        return legacy_raw

    nz = arr != 0
    n_nz = int(nz.sum())
    nz_b = np.packbits(nz.astype(np.uint8)).tobytes()
    if n_nz == 0:
        cand_553 = struct.pack("<IIIIII", _GEOM553_SENTINEL, N, 0, 0, 0, 0) + nz_b
    else:
        v_nz = arr[nz]
        sgn_b = np.packbits((v_nz < 0).astype(np.uint8)).tobytes()
        ab = np.abs(v_nz.astype(np.int64)).astype(np.uint32)
        gt1 = ab > 1
        gt1_b = np.packbits(gt1.astype(np.uint8)).tobytes()
        n_gt1 = int(gt1.sum())
        if n_gt1 > 0:
            rem = ab[gt1] - np.uint32(2)
            rm16 = (rem >= 253) & (rem < 65536)
            rm32 = rem >= 65536
            rtags = np.where(rm32, 254, np.where(rm16, 253, rem)).astype(np.uint8).tobytes()
            n_r16 = int(rm16.sum())
            n_r32 = int(rm32.sum())
            rb16 = np.ascontiguousarray(rem[rm16].astype("<u2").view(np.uint8).reshape(n_r16, 2).T).tobytes() if n_r16 > 0 else b""
            rb32 = np.ascontiguousarray(rem[rm32].astype("<u4").view(np.uint8).reshape(n_r32, 4).T).tobytes() if n_r32 > 0 else b""
        else:
            rtags = b""
            n_r16 = 0
            n_r32 = 0
            rb16 = b""
            rb32 = b""
        cand_553 = (
            struct.pack("<IIIIII", _GEOM553_SENTINEL, N, n_nz, n_gt1, n_r16, n_r32)
            + nz_b + sgn_b + gt1_b + rtags + rb16 + rb32
        )

    c_probe = zstd.ZstdCompressor(level=19)
    best_raw = legacy_raw
    best_zlen = len(c_probe.compress(legacy_raw))

    z553 = len(c_probe.compress(cand_553))
    if z553 + 4 < best_zlen:
        best_raw = cand_553
        best_zlen = z553

    from .c_backend import encode_geom554_rans
    rans_b = encode_geom554_rans(arr, use_c=use_c)
    if rans_b is not None:
        cand_554 = struct.pack("<II", _GEOM554_SENTINEL, len(rans_b)) + rans_b
        z554 = len(c_probe.compress(cand_554))
        if z554 + 4 < best_zlen:
            best_raw = cand_554
            best_zlen = z554

    return best_raw

def unpack_zigzag_stream(buf: bytes, offset: int = 0, use_c: bool = True) -> Tuple[np.ndarray, int]:
    (first_u32,) = struct.unpack_from("<I", buf, offset)
    if int(first_u32) == _GEOM554_SENTINEL:
        _, rlen = struct.unpack_from("<II", buf, offset)
        from .c_backend import decode_geom554_rans
        arr, end_pos = decode_geom554_rans(buf, offset + 8, expected_count=-1, use_c=use_c)
        return arr, offset + 8 + int(rlen)

    if int(first_u32) == _GEOM553_SENTINEL:
        _, N, n_nz, n_gt1, n_r16, n_r32 = struct.unpack_from("<IIIIII", buf, offset)
        N, n_nz, n_gt1, n_r16, n_r32 = int(N), int(n_nz), int(n_gt1), int(n_r16), int(n_r32)
        pos = offset + 24
        l_nz = (N + 7) // 8
        nz = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_nz, offset=pos))[:N].astype(bool)
        pos += l_nz
        out = np.zeros(N, dtype=np.int32)
        if n_nz == 0:
            return out, pos
        l_sg = (n_nz + 7) // 8
        sgn = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
        pos += l_sg
        gt1 = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=l_sg, offset=pos))[:n_nz].astype(bool)
        pos += l_sg

        ab = np.ones(n_nz, dtype=np.int64)
        if n_gt1 > 0:
            rtags_u8 = np.frombuffer(buf, dtype=np.uint8, count=n_gt1, offset=pos)
            mask16 = rtags_u8 == 253
            mask32 = rtags_u8 == 254
            rtags = rtags_u8.astype(np.uint32)
            pos += n_gt1
            if n_r16 > 0:
                b16_t = np.frombuffer(buf, dtype=np.uint8, count=n_r16 * 2, offset=pos).reshape(2, n_r16)
                pos += n_r16 * 2
                v16 = np.ascontiguousarray(b16_t.T).view("<u2").ravel().astype(np.uint32)
                rtags[mask16] = v16
            if n_r32 > 0:
                b32_t = np.frombuffer(buf, dtype=np.uint8, count=n_r32 * 4, offset=pos).reshape(4, n_r32)
                pos += n_r32 * 4
                v32 = np.ascontiguousarray(b32_t.T).view("<u4").ravel()
                rtags[mask32] = v32
            ab[gt1] = rtags.astype(np.int64) + 2

        vals = np.where(sgn, -ab, ab).astype(np.int32)
        out[nz] = vals
        return out, pos

    n_tags, n16, n32 = struct.unpack_from("<III", buf, offset)
    pos = offset + 12
    tags = np.frombuffer(buf, dtype=np.uint8, count=n_tags, offset=pos)
    pos += n_tags
    v16 = np.frombuffer(buf, dtype=np.uint16, count=n16, offset=pos)
    pos += n16 * 2
    v32 = np.frombuffer(buf, dtype=np.uint32, count=n32, offset=pos)
    pos += n32 * 4

    zz = tags.astype(np.uint32)
    if n16 > 0:
        zz[tags == 253] = v16.astype(np.uint32)
    if n32 > 0:
        zz[tags == 254] = v32
    out = ((zz >> 1).astype(np.int32)) ^ (-((zz & 1).astype(np.int32)))
    return out, pos

def pack_i16_escape_stream(arr_i32: np.ndarray) -> bytes:
    ba = bytearray()
    for v in arr_i32:
        vi = int(v)
        if -126 <= vi <= 126:
            ba.append(vi & 0xFF)
        else:
            ba.append(0x80)
            ba.extend(vi.to_bytes(2, "little", signed=True))
    return bytes(ba)

def unpack_i16_escape_stream(buf: bytes, n: int) -> np.ndarray:
    out = np.empty(n, dtype=np.int32)
    bp = 0
    for i in range(n):
        b = buf[bp]
        bp += 1
        if b == 0x80:
            out[i] = int.from_bytes(buf[bp:bp + 2], "little", signed=True)
            bp += 2
        else:
            out[i] = b - 256 if b >= 128 else b
    return out

def pack_delta_var(arr: np.ndarray) -> bytes:
    if len(arr) == 0:
        return b""
    d = np.concatenate([[arr[0]], np.diff(arr)])
    return pack_i16_escape_stream(d)

def unpack_delta_var(buf: bytes, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    return np.cumsum(unpack_i16_escape_stream(buf, n))

def repack_zstd19(pkt_fast: bytes) -> bytes:
    raw = zstd.ZstdDecompressor().decompress(pkt_fast)
    return zstd.ZstdCompressor(level=19).compress(raw)

def voronoi_fill_uv_gutter(img: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    if np.all(active_mask) or not np.any(active_mask):
        return img
    _, (iy, ix) = distance_transform_edt(~active_mask, return_indices=True)
    return img[iy, ix]

def oct_encode(n: np.ndarray, Q: int = 31) -> np.ndarray:
    l1 = np.maximum(1e-8, np.abs(n).sum(axis=-1, keepdims=True))
    p = n[..., :2] / l1
    neg = n[..., 2] < 0
    if np.any(neg):
        px, py = p[neg, 0], p[neg, 1]
        p[neg, 0] = (1.0 - np.abs(py)) * np.where(px >= 0, 1.0, -1.0)
        p[neg, 1] = (1.0 - np.abs(px)) * np.where(py >= 0, 1.0, -1.0)
    return np.clip(np.round(p * float(Q)), -Q, Q).astype(np.int16)

def oct_decode(q: np.ndarray, Q: int = 31) -> np.ndarray:
    f = q.astype(np.float32) / float(Q)
    nz = 1.0 - np.abs(f[..., 0]) - np.abs(f[..., 1])
    neg = nz < 0
    fx, fy = f[..., 0].copy(), f[..., 1].copy()
    if np.any(neg):
        fx[neg] = (1.0 - np.abs(f[neg, 1])) * np.where(f[neg, 0] >= 0, 1.0, -1.0)
        fy[neg] = (1.0 - np.abs(f[neg, 0])) * np.where(f[neg, 1] >= 0, 1.0, -1.0)
    v = np.stack([fx, fy, nz], axis=-1)
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))

def extract_connected_islands(V: int, tris: np.ndarray) -> Tuple[int, np.ndarray]:
    if V <= 0 or len(tris) == 0:
        return max(1, V), np.zeros(V, dtype=np.int32)
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    g = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(V, V))
    return connected_components(g, directed=False)

def compute_split_unit_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if len(tris) == 0 or len(pos) == 0:
        out = np.zeros_like(pos, dtype=np.float32)
        out[..., 1] = 1.0
        return out
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    sn = np.zeros_like(pos, dtype=np.float32)
    np.add.at(sn, tris[:, 0], fn_u)
    np.add.at(sn, tris[:, 1], fn_u)
    np.add.at(sn, tris[:, 2], fn_u)
    sn_l = np.linalg.norm(sn, axis=1, keepdims=True)
    return np.where(sn_l > 1e-7, sn / np.maximum(sn_l, 1e-7), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))

def compute_crease_normals_and_curvature(pos: np.ndarray, tris: np.ndarray, crease_deg: float = 48.0):
    V = len(pos)
    if V == 0 or len(tris) == 0:
        z = np.zeros(V, dtype=np.float32)
        n = np.zeros((V, 3), dtype=np.float32); n[..., 1] = 1.0
        return n, z, z

    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)

    p_min, p_max = pos.min(0), pos.max(0)
    grid_q = np.round((pos - p_min) / np.maximum(p_max - p_min, 1e-5) * 8192.0).astype(np.int32)
    _, inv_weld = np.unique(grid_q, axis=0, return_inverse=True)
    Vw = int(inv_weld.max()) + 1
    tris_w = inv_weld[tris]

    w_nrm = np.zeros((Vw, 3), dtype=np.float32)
    np.add.at(w_nrm, tris_w[:, 0], fn_raw)
    np.add.at(w_nrm, tris_w[:, 1], fn_raw)
    np.add.at(w_nrm, tris_w[:, 2], fn_raw)
    w_nrm /= np.maximum(np.linalg.norm(w_nrm, axis=1, keepdims=True), 1e-6)

    uv_nrm = np.zeros((V, 3), dtype=np.float32)
    np.add.at(uv_nrm, tris[:, 0], fn_raw)
    np.add.at(uv_nrm, tris[:, 1], fn_raw)
    np.add.at(uv_nrm, tris[:, 2], fn_raw)
    uv_len = np.linalg.norm(uv_nrm, axis=1, keepdims=True)
    uv_nrm = np.where(uv_len > 1e-7, uv_nrm / np.maximum(uv_len, 1e-7), w_nrm[inv_weld])

    cos_thr = math.cos(math.radians(crease_deg))
    w_at_v = w_nrm[inv_weld]
    dots = (uv_nrm * w_at_v).sum(axis=1, keepdims=True)
    v_nrm = np.where(dots < cos_thr, uv_nrm, w_at_v)

    w_pos = np.zeros((Vw, 3), dtype=np.float32)
    w_cnt = np.zeros(Vw, dtype=np.float32)
    np.add.at(w_pos, inv_weld, pos)
    np.add.at(w_cnt, inv_weld, 1.0)
    w_pos /= np.maximum(w_cnt[:, None], 1.0)

    nb_sum = np.zeros((Vw, 3), dtype=np.float32)
    nb_cnt = np.zeros(Vw, dtype=np.float32)
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        ia, ib = tris_w[:, a], tris_w[:, b]
        np.add.at(nb_sum, ia, w_pos[ib]); np.add.at(nb_cnt, ia, 1.0)
        np.add.at(nb_sum, ib, w_pos[ia]); np.add.at(nb_cnt, ib, 1.0)
    lap = w_pos - nb_sum / np.maximum(nb_cnt[:, None], 1.0)
    edge_len = max(float(np.linalg.norm(v1 - v0, axis=1).mean()), 1e-4)
    sc = np.nan_to_num(((lap * w_nrm).sum(axis=1) / edge_len)[inv_weld], nan=0.0, posinf=1.0, neginf=-1.0)
    return (
        v_nrm.astype(np.float32),
        np.clip(sc * 1.5, 0.0, 1.0).astype(np.float32),
        np.clip(-sc * 1.5, 0.0, 1.0).astype(np.float32),
    )
