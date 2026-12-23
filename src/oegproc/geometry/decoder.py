"""
Zero-PyTorch 3D Geometry & Scene-Graph Decoder (`OP5PAK01` / `GEOM554`: `OP5N`, `OP5M`, `OP5L`, `OP5X`, `OP5D`, `UVIS`, `VGCL`).
Reconstructs all scene nodes, world transforms, materials, cameras, lights, LOD2 root cluster manifests, and 3D meshes
at C99 speed (or bit-exact pure-Python fallback) with zero PyTorch dependency.
100% backward-compatible with legacy `OP5PAK01` (`v1.0..v1.8` `GEOM551..GEOM553`) packets!
"""
from __future__ import annotations

import base64
import json
import math
import struct
import time
from typing import Tuple
import numpy as np

import zstandard as zstd

from .attributes import decode_attributes

from ..bitstream import (
    compute_split_unit_normals,
    oct_decode,
    oct_encode,
    unpack_f32_byteshuffle,
    unpack_zigzag_stream,
)
from ..c_backend import (
    decode_multipara,
    decode_para_masked,
    decode_parallelogram,
    decode_strip84_stream,
    decode_uv_jacobian3d,
)

OP_STRIP84 = 0
OP_CAD_LATHE = 1
OP_CAD_EXTRUDE = 2
OP_DEDUP_FULL = 3
OP_DEDUP_GEOM = 4

GEOM554_META_MAGIC = 0xFFFFFFFB

# Legacy sub-unit flag bits (`GEOM551..553`)
NRM_FLAG_UV16K = 8           # 1 << 3: 1/16384 UV quantization step (vs legacy 1/2048)
NRM_FLAG_DIRECT_Q127 = 16    # 1 << 4: Direct Q=127 int8 octahedral normals (vs legacy Q=31/63 delta)
NRM_FLAG_MOD255_Q127 = 32    # 1 << 5: GEOM552 Bijective Mod-255 Smooth-Predicted Q=127 Octahedral Normal Delta
NRM_FLAG_JACOBIAN3D_UV = 64  # 1 << 6: GEOM552 Geodesic Hinge-Unfolded 3D->UV Local Affine Jacobian Predictor

# GEOM554 sub-unit flag helpers (under `GEOM554_META_MAGIC`)
# bits 3..4 encode uv_shift in {12, 13, 14}; bit 5 = direct_order_twin (for OP5D); bit 6 = jacobian3d_uv; bit 7 = Q63 causal normal
G554_FLAG_NRM_Q31 = 32
G554_FLAG_JACOBIAN3D_UV = 64
G554_FLAG_CAUSAL_Q63_NRM = 128


def quat_smallest3_decode(max_idx_and_det: np.ndarray, q123_i16: np.ndarray) -> np.ndarray:
    """
    Decodes batch of smallest-three 48-bit quaternions (`uint8` header + `int16x3`) into `[N, 3, 3]` orthogonal matrices.
    `max_idx_and_det`: bits 0..1 = `max_idx in 0..3`, bit 2 = `det_neg` (`1` for reflection `-R`).
    """
    N = len(max_idx_and_det)
    if N == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)
    max_idx = (max_idx_and_det & 3).astype(np.int32)
    det_neg = ((max_idx_and_det >> 2) & 1).astype(bool)
    c123 = q123_i16.astype(np.float64) / 32767.0 / math.sqrt(2.0)
    sum_sq = np.clip((c123 * c123).sum(axis=1), 0.0, 1.0)
    c_max = np.sqrt(np.maximum(0.0, 1.0 - sum_sq))

    q = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        mi = int(max_idx[i])
        q[i, mi] = c_max[i]
        k = 0
        for j in range(4):
            if j != mi:
                q[i, j] = c123[i, k]
                k += 1
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # Row-vector convention (`p_out = p_in @ R`)
    # R_col is standard quaternion matrix, transpose for row-vector convention?
    # Wait: encoder encodes `R` directly in row-vector convention (`R_row` orthogonal with det +1),
    # so `R_row^T` is standard rotation or we extract quaternion directly from `R_row` and reconstruct identically!
    R = np.empty((N, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    R[det_neg] *= -1.0
    return R.astype(np.float32)


def quat_smallest3_encode_one(R_f64: np.ndarray) -> Tuple[int, np.ndarray]:
    """
    Encodes a 3x3 orthogonal matrix `R_f64` (`R @ R.T = I`, `det = +-1`) into `(hdr_u8, q123_i16[3])`
    matching `quat_smallest3_decode` identically.
    """
    det = float(np.linalg.det(R_f64))
    det_neg = 1 if det < 0.0 else 0
    M = -R_f64 if det_neg else R_f64
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (M[2, 1] - M[1, 2]) / S
        y = (M[0, 2] - M[2, 0]) / S
        z = (M[1, 0] - M[0, 1]) / S
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        S = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        w = (M[2, 1] - M[1, 2]) / S
        x = 0.25 * S
        y = (M[0, 1] + M[1, 0]) / S
        z = (M[0, 2] + M[2, 0]) / S
    elif M[1, 1] > M[2, 2]:
        S = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        w = (M[0, 2] - M[2, 0]) / S
        x = (M[0, 1] + M[1, 0]) / S
        y = 0.25 * S
        z = (M[1, 2] + M[2, 1]) / S
    else:
        S = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        w = (M[1, 0] - M[0, 1]) / S
        x = (M[0, 2] + M[2, 0]) / S
        y = (M[1, 2] + M[2, 1]) / S
        z = 0.25 * S
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    max_idx = int(np.argmax(np.abs(q)))
    if q[max_idx] < 0.0:
        q = -q
    others = [q[j] for j in range(4) if j != max_idx]
    q123 = np.clip(np.round(np.array(others, dtype=np.float64) * math.sqrt(2.0) * 32767.0), -32767, 32767).astype(np.int16)
    hdr = (max_idx & 3) | (det_neg << 2)
    return hdr, q123


def build_causal_parent_per_vertex(V: int, tris: np.ndarray) -> np.ndarray:
    """Deterministic causal neighbor `pa[v] < v` along `tris` (`-1` if none)."""
    pa = np.full(V, -1, dtype=np.int32)
    if V <= 1 or len(tris) == 0:
        return pa
    for i0, i1, i2 in tris.tolist():
        if i1 < i0 and i1 > pa[i0]:
            pa[i0] = i1
        if i2 < i0 and i2 > pa[i0]:
            pa[i0] = i2
        if i0 < i1 and i0 > pa[i1]:
            pa[i1] = i0
        if i2 < i1 and i2 > pa[i1]:
            pa[i1] = i2
        if i0 < i2 and i0 > pa[i2]:
            pa[i2] = i0
        if i1 < i2 and i1 > pa[i2]:
            pa[i2] = i1
    return pa


def decode_op5n_scene_graph(zst_bytes: bytes) -> dict:
    raw = zstd.ZstdDecompressor().decompress(zst_bytes)
    if raw[:4] != b"OP5N":
        raise ValueError(f"Expected OP5N magic, got {raw[:4]!r}")
    n_nodes, n_meshes, n_m, n_t, n_r, n_s, n_l, n_c, l_json = struct.unpack_from("<IIIIIIIII", raw, 4)
    pos = 4 + 36
    parent_map = np.frombuffer(raw, dtype=np.int16, count=n_nodes, offset=pos).copy(); pos += n_nodes * 2
    flags = np.frombuffer(raw, dtype=np.uint8, count=n_nodes, offset=pos).copy(); pos += n_nodes
    mesh_ids = np.frombuffer(raw, dtype=np.int16, count=n_m, offset=pos).copy(); pos += n_m * 2
    light_ids = np.frombuffer(raw, dtype=np.int16, count=n_l, offset=pos).copy(); pos += n_l * 2
    cam_ids = np.frombuffer(raw, dtype=np.int16, count=n_c, offset=pos).copy(); pos += n_c * 2
    T_arr = np.frombuffer(raw, dtype=np.float32, count=n_t * 3, offset=pos).reshape(n_t, 3); pos += n_t * 12
    R_arr = np.frombuffer(raw, dtype=np.float32, count=n_r * 4, offset=pos).reshape(n_r, 4); pos += n_r * 16
    S_arr = np.frombuffer(raw, dtype=np.float32, count=n_s * 3, offset=pos).reshape(n_s, 3); pos += n_s * 12
    mesh_mat = np.frombuffer(raw, dtype=np.int16, count=n_meshes, offset=pos).copy(); pos += n_meshes * 2
    meta = json.loads(raw[pos:pos + l_json].decode("utf-8"))

    node_names = meta.get("node_names", [])
    mesh_names = meta.get("mesh_names", [])
    node_matrices = meta.get("node_matrices", [])

    nodes_rec = []
    im = it = ir = is_ = il = ic = 0
    local_mats = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], max(1, n_nodes), axis=0)[:n_nodes]

    for i in range(n_nodes):
        fl = int(flags[i])
        nd = {"parent": int(parent_map[i])}
        if i < len(node_names) and node_names[i]:
            nd["name"] = node_names[i]
        t = [0.0, 0.0, 0.0]
        r = [0.0, 0.0, 0.0, 1.0]
        s = [1.0, 1.0, 1.0]
        if fl & 1:
            nd["mesh"] = int(mesh_ids[im]); im += 1
        if fl & 2:
            t = T_arr[it].astype(np.float64).tolist(); it += 1
        if fl & 4:
            r = R_arr[ir].astype(np.float64).tolist(); ir += 1
        if fl & 8:
            s = S_arr[is_].astype(np.float64).tolist(); is_ += 1
        if fl & 16:
            nd["light"] = int(light_ids[il]); il += 1
        if fl & 32:
            nd["camera"] = int(cam_ids[ic]); ic += 1
        nd["translation"] = t
        nd["rotation"] = r
        nd["scale"] = s
        nodes_rec.append(nd)

        if i < len(node_matrices) and node_matrices[i] is not None:
            local_mats[i] = np.asarray(node_matrices[i], dtype=np.float64).reshape(4, 4)
            nd["matrix"] = local_mats[i].tolist()
        else:
            Sm = np.diag([s[0], s[1], s[2], 1.0])
            Rm = np.eye(4, dtype=np.float64)
            x, y, z, w = r
            Rm[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
            Tm = np.eye(4, dtype=np.float64)
            Tm[:3, 3] = t
            local_mats[i] = Tm @ Rm @ Sm

    world_mats = [None] * n_nodes

    def get_w(idx: int) -> np.ndarray:
        if world_mats[idx] is not None:
            return world_mats[idx]
        p = int(parent_map[idx])
        world_mats[idx] = local_mats[idx] if p < 0 else (get_w(p) @ local_mats[idx])
        return world_mats[idx]

    for i in range(n_nodes):
        get_w(i)

    return {
        "nodes": nodes_rec,
        "node_names": node_names,
        "mesh_names": mesh_names,
        "world_mats": np.stack(world_mats, axis=0) if n_nodes > 0 else np.zeros((0, 4, 4), dtype=np.float64),
        "mesh_mat": mesh_mat,
        "source_meshes": meta.get("source_meshes", list(range(n_meshes))),
        "materials": meta["materials"],
        "lights": meta["lights"],
        "cameras": meta["cameras"],
    }


def _unpack_bool_stream(buf: bytes, offset: int) -> Tuple[np.ndarray, int]:
    (nbits,) = struct.unpack_from("<I", buf, offset)
    pos = offset + 4
    if nbits == 0:
        return np.zeros(0, dtype=bool), pos
    nbytes = (nbits + 7) // 8
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=pos))[:nbits].astype(bool)
    return bits, pos + nbytes


def _decode_vgcl_manifest(zst_bytes: bytes) -> dict:
    raw = zstd.ZstdDecompressor().decompress(zst_bytes)
    if raw[:4] != b"VGCL":
        raise ValueError(f"Expected VGCL magic, got {raw[:4]!r}")
    ver, n_meshes, root_pages, detail_pages, root_tris, detail_tris = struct.unpack_from("<IIIIII", raw, 4)
    pos = 28
    lod2_modes = np.frombuffer(raw, dtype=np.uint8, count=n_meshes, offset=pos).copy(); pos += n_meshes
    grid_divs = np.frombuffer(raw, dtype=np.uint8, count=n_meshes, offset=pos).copy(); pos += n_meshes
    cluster_cnts, pos = unpack_zigzag_stream(raw, pos)
    spheres, pos = unpack_f32_byteshuffle(raw, pos)
    spheres = spheres.reshape(n_meshes, 4) if n_meshes > 0 else np.zeros((0, 4), dtype=np.float32)
    return {
        "version": int(ver),
        "n_meshes": int(n_meshes),
        "lod2_root_oegpack_pages": int(root_pages),
        "lod2_root_vram_mib": round(int(root_pages) * 0.25, 3),
        "lod0_detail_oegpack_pages": int(detail_pages),
        "lod2_root_triangles": int(root_tris),
        "lod0_detail_triangles": int(detail_tris),
        "mesh_lod2_mode": lod2_modes,
        "mesh_grid_div": grid_divs,
        "mesh_cluster_counts": cluster_cnts,
        "mesh_world_spheres": spheres,
    }


def _decode_geometry_pak_geom554(cmap: dict, scene: dict, b_meta: bytes, use_c: bool, t0: float) -> dict:
    dctx = zstd.ZstdDecompressor()
    _, n_meshes, n_subs, _ = struct.unpack_from("<IIII", b_meta, 0)
    mp = 16
    mesh_sub_counts_i32, mp = unpack_zigzag_stream(b_meta, mp, use_c=use_c)
    mesh_sub_counts = mesh_sub_counts_i32.astype(np.uint32)
    sub_ops = np.frombuffer(b_meta, dtype=np.uint8, count=n_subs, offset=mp).copy(); mp += n_subs
    sub_nrm_flags = np.frombuffer(b_meta, dtype=np.uint8, count=n_subs, offset=mp).copy(); mp += n_subs

    sub_vs, mp = unpack_zigzag_stream(b_meta, mp, use_c=use_c)
    sub_t, mp = unpack_zigzag_stream(b_meta, mp, use_c=use_c)
    sub_steps, mp = unpack_f32_byteshuffle(b_meta, mp)
    pmins_flat, mp = unpack_f32_byteshuffle(b_meta, mp)
    sub_pmins = pmins_flat.reshape(-1, 3)
    uvmins_flat, mp = unpack_f32_byteshuffle(b_meta, mp)
    sub_uvmins = uvmins_flat.reshape(-1, 2)

    b_topo = dctx.decompress(cmap["TOPO"])
    l_ops, l_tags = struct.unpack_from("<II", b_topo, 0)
    tp = 8
    opcodes_all = np.frombuffer(b_topo, dtype=np.uint8, count=l_ops, offset=tp).copy(); tp += l_ops
    idx_tags_all = np.frombuffer(b_topo, dtype=np.uint8, count=l_tags, offset=tp).copy(); tp += l_tags
    idx_esc_all, tp = unpack_zigzag_stream(b_topo, tp, use_c=use_c)
    seam_bits_all, tp = _unpack_bool_stream(b_topo, tp)
    seam_wref_all, tp = unpack_zigzag_stream(b_topo, tp, use_c=use_c)

    b_pos = dctx.decompress(cmap["POS3"])
    dp_x_all, pp = unpack_zigzag_stream(b_pos, 0, use_c=use_c)
    dp_y_all, pp = unpack_zigzag_stream(b_pos, pp, use_c=use_c)
    dp_z_all, pp = unpack_zigzag_stream(b_pos, pp, use_c=use_c)

    b_cad = dctx.decompress(cmap["CADP"])
    n_lathe, n_extr = struct.unpack_from("<II", b_cad, 0)
    cp = 8
    lf_flat, cp = unpack_f32_byteshuffle(b_cad, cp)
    lathe_frames = lf_flat.reshape(n_lathe, 9)
    lathe_Ks = np.frombuffer(b_cad, dtype=np.uint16, count=n_lathe, offset=cp).copy(); cp += n_lathe * 2
    lathe_dz_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dr_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dring_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dang_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)

    ef_flat, cp = unpack_f32_byteshuffle(b_cad, cp)
    extr_frames = ef_flat.reshape(n_extr, 9)
    extr_KMs = np.frombuffer(b_cad, dtype=np.uint16, count=n_extr * 2, offset=cp).reshape(n_extr, 2); cp += n_extr * 4
    extr_ds_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dpx_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dpy_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dstat_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dprof_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)

    # Compact DEDP (similarity quaternion + identity/translate UV flags)
    b_ded = dctx.decompress(cmap["DEDP"])
    n_ded, n_sim, n_scale, n_aff, n_uv_tr, n_uv_full = struct.unpack_from("<IIIIII", b_ded, 0)
    dp_off = 24
    ded_dprotos, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    ded_protos = np.cumsum(ded_dprotos).astype(np.int32) if n_ded > 0 else np.zeros(0, dtype=np.int32)
    ded_iflags = np.frombuffer(b_ded, dtype=np.uint8, count=n_ded, offset=dp_off).copy(); dp_off += n_ded
    sim_hdrs = np.frombuffer(b_ded, dtype=np.uint8, count=n_sim, offset=dp_off).copy(); dp_off += n_sim
    q0_all, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    q1_all, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    q2_all, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    sim_q123 = np.column_stack([q0_all, q1_all, q2_all]).astype(np.int16) if n_sim > 0 else np.zeros((0, 3), dtype=np.int16)
    sim_R = quat_smallest3_decode(sim_hdrs, sim_q123)
    sim_scales, dp_off = unpack_f32_byteshuffle(b_ded, dp_off)
    aff_As_flat, dp_off = unpack_f32_byteshuffle(b_ded, dp_off)
    aff_As = aff_As_flat.reshape(n_aff, 3, 3)
    (t_qstep,) = struct.unpack_from("<f", b_ded, dp_off); dp_off += 4
    tx_q, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    ty_q, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    tz_q, dp_off = unpack_zigzag_stream(b_ded, dp_off, use_c=use_c)
    if n_ded > 0:
        ded_ts = (np.column_stack([tx_q, ty_q, tz_q]).astype(np.float32) * np.float32(t_qstep))
    else:
        ded_ts = np.zeros((0, 3), dtype=np.float32)
    uv_tr_flat, dp_off = unpack_f32_byteshuffle(b_ded, dp_off)
    uv_trs = uv_tr_flat.reshape(n_uv_tr, 2)
    uv_full_flat, dp_off = unpack_f32_byteshuffle(b_ded, dp_off)
    uv_fulls = uv_full_flat.reshape(n_uv_full, 3, 2)

    # Seam-shared UV2D
    b_uv = dctx.decompress(cmap["UV2D"])
    uv_same_bits_all, up = _unpack_bool_stream(b_uv, 0)
    duv_u_all, up = unpack_zigzag_stream(b_uv, up, use_c=use_c)
    duv_v_all, up = unpack_zigzag_stream(b_uv, up, use_c=use_c)

    # Seam-shared + vectorized int8 Q31/Q63 NRM3
    b_nrm = dctx.decompress(cmap["NRM3"])
    nrm_weld_same_all, np_off = _unpack_bool_stream(b_nrm, 0)
    nrm_geom_ok_all, np_off = _unpack_bool_stream(b_nrm, np_off)
    (n_doct_tot,) = struct.unpack_from("<I", b_nrm, np_off); np_off += 4
    doct_u_all = np.frombuffer(b_nrm, dtype=np.int8, count=n_doct_tot, offset=np_off).copy(); np_off += n_doct_tot
    doct_v_all = np.frombuffer(b_nrm, dtype=np.int8, count=n_doct_tot, offset=np_off).copy()

    decoded_subs = [None] * n_subs
    p_arch = p_op0 = p_uvsub = p_opcodes = 0
    tag_ptr = esc_ptr = 0
    p_seam_b = p_seam_ref = p_dp = 0
    p_lathe = p_lathe_k = p_lathe_v = 0
    p_extr = p_extr_k = p_extr_m = p_extr_v = 0
    p_ded = p_sim = p_scl = p_aff = p_uvtr = p_uvfl = 0
    p_uv_same = p_duv = 0
    p_nrm_wsame = p_nrm_gok = p_doct = 0
    jac3d_sub_cnt = 0

    def _decode_uv_g554(
        Vs_loc: int,
        rec_pos_loc: np.ndarray,
        tris_sched: np.ndarray,
        is_new_w: np.ndarray,
        first_s_of_w: np.ndarray,
        w_of_s: np.ndarray,
        uv_min: np.ndarray,
        uv_shift: int,
        use_jac3d: bool,
    ) -> np.ndarray:
        nonlocal p_uv_same, p_duv
        inv_scale = np.float32(1.0 / float(1 << uv_shift))
        if use_jac3d:
            duv_s = np.column_stack([duv_u_all[p_duv:p_duv + Vs_loc], duv_v_all[p_duv:p_duv + Vs_loc]])
            p_duv += Vs_loc
            uvq = decode_uv_jacobian3d(rec_pos_loc, duv_s, tris_sched, use_c=use_c)
            return uv_min + uvq.astype(np.float32) * inv_scale

        n_dup = int((~is_new_w).sum())
        same_ref = np.full(Vs_loc, -1, dtype=np.int32)
        if n_dup > 0:
            sb = uv_same_bits_all[p_uv_same:p_uv_same + n_dup]
            p_uv_same += n_dup
            dup_idx = np.flatnonzero(~is_new_w)
            same_idx = dup_idx[sb]
            if len(same_idx) > 0:
                same_ref[same_idx] = first_s_of_w[w_of_s[same_idx]]
        n_emit = int((same_ref < 0).sum())
        duv_s = np.column_stack([duv_u_all[p_duv:p_duv + n_emit], duv_v_all[p_duv:p_duv + n_emit]])
        p_duv += n_emit
        uvq = decode_para_masked(duv_s, Vs_loc, tris_sched, same_ref, use_c=use_c)
        return uv_min + uvq.astype(np.float32) * inv_scale

    def _decode_nrm_g554(
        rec_pos_s: np.ndarray,
        tris_final: np.ndarray,
        is_new_w: np.ndarray,
        first_s_of_w: np.ndarray,
        w_of_s: np.ndarray,
        nrm_q: int = 63,
    ) -> np.ndarray:
        nonlocal p_nrm_wsame, p_nrm_gok, p_doct
        Vs_loc = len(rec_pos_s)
        sn = compute_split_unit_normals(rec_pos_s, tris_final)
        n_dup = int((~is_new_w).sum())
        wsame_full = np.zeros(Vs_loc, dtype=bool)
        if n_dup > 0:
            wb = nrm_weld_same_all[p_nrm_wsame:p_nrm_wsame + n_dup]
            p_nrm_wsame += n_dup
            wsame_full[~is_new_w] = wb

        need_eval = ~wsame_full
        n_eval = int(need_eval.sum())
        gok_sub = nrm_geom_ok_all[p_nrm_gok:p_nrm_gok + n_eval]
        p_nrm_gok += n_eval

        custom_mask = np.zeros(Vs_loc, dtype=bool)
        eval_indices = np.flatnonzero(need_eval)
        custom_indices = eval_indices[~gok_sub]
        custom_mask[custom_indices] = True
        n_cust = len(custom_indices)

        out_nrm = sn.copy()
        if n_cust > 0:
            dqu = doct_u_all[p_doct:p_doct + n_cust].astype(np.int16)
            dqv = doct_v_all[p_doct:p_doct + n_cust].astype(np.int16)
            p_doct += n_cust
            Q = int(nrm_q)
            M = 2 * Q + 1
            dq = np.column_stack([dqu, dqv])
            q_sn = oct_encode(sn[custom_indices], Q=Q).astype(np.int16)
            q_rec = (((q_sn + dq + Q) % M) - Q).astype(np.int16)
            out_nrm[custom_indices] = oct_decode(q_rec, Q=Q)

        if n_dup > 0 and np.any(wsame_full):
            ws_idx = np.flatnonzero(wsame_full)
            out_nrm[ws_idx] = out_nrm[first_s_of_w[w_of_s[ws_idx]]]
        return out_nrm

    for sid in range(n_subs):
        op = int(sub_ops[sid])
        nfl = int(sub_nrm_flags[sid])
        nrm_reuse = (nfl >> 1) & 1
        flip_w = (nfl >> 2) & 1
        uv_shift = (10, 11, 12, 14)[(nfl >> 3) & 3]
        nrm_q = (
            15
            if ((nfl & G554_FLAG_NRM_Q31) and not (nfl & G554_FLAG_CAUSAL_Q63_NRM))
            else (31 if (nfl & G554_FLAG_NRM_Q31) else (63 if (nfl & G554_FLAG_CAUSAL_Q63_NRM) else 127))
        )
        use_jac3d = bool(nfl & G554_FLAG_JACOBIAN3D_UV)
        if use_jac3d:
            jac3d_sub_cnt += 1

        if op in (OP_DEDUP_FULL, OP_DEDUP_GEOM):
            proto_id = int(ded_protos[p_ded])
            ifl = int(ded_iflags[p_ded])
            t = ded_ts[p_ded]
            p_ded += 1

            if ifl & 1:
                R = sim_R[p_sim]; p_sim += 1
                if ifl & 2:
                    A = R
                else:
                    s_val = float(sim_scales[p_scl]); p_scl += 1
                    A = (R * np.float32(s_val)).astype(np.float32)
            else:
                A = aff_As[p_aff]; p_aff += 1

            P = decoded_subs[proto_id]
            rec_pos = (P["pos"] @ A + t).astype(np.float32)
            tris_sched = P["tris_sched"]
            tris_final = tris_sched[:, [0, 2, 1]].copy() if flip_w == 1 else tris_sched.copy()

            if op == OP_DEDUP_FULL:
                uv_mode = (ifl >> 2) & 3
                if uv_mode == 0:
                    rec_uv = P["uv"].copy()
                elif uv_mode == 1:
                    tr_uv = uv_trs[p_uvtr]; p_uvtr += 1
                    rec_uv = (P["uv"] + tr_uv).astype(np.float32)
                else:
                    M_uv = uv_fulls[p_uvfl]; p_uvfl += 1
                    rec_uv = (P["uv"] @ M_uv[:2] + M_uv[2]).astype(np.float32)
            else:
                uv_min = sub_uvmins[p_uvsub]; p_uvsub += 1
                rec_uv = _decode_uv_g554(
                    len(rec_pos), rec_pos, tris_sched,
                    P["is_new_w"], P["first_s_of_w"], P["w_of_s"],
                    uv_min, uv_shift, use_jac3d,
                )

            if nrm_reuse == 1:
                det_a = float(np.linalg.det(A.astype(np.float64)))
                invT = np.linalg.inv(A.astype(np.float64)).T.astype(np.float32)
                if bool(flip_w) != (det_a < 0.0):
                    invT = -invT
                rec_nrm = P["nrm"] @ invT
                rec_nrm /= np.maximum(np.linalg.norm(rec_nrm, axis=1, keepdims=True), 1e-7)
            else:
                rec_nrm = _decode_nrm_g554(
                    rec_pos, tris_final, P["is_new_w"], P["first_s_of_w"], P["w_of_s"], nrm_q=nrm_q
                )

            decoded_subs[sid] = {
                "pos": rec_pos,
                "uv": rec_uv.astype(np.float32),
                "nrm": rec_nrm.astype(np.float32),
                "tris": tris_final,
                "tris_sched": tris_sched,
                "is_new_w": P["is_new_w"],
                "first_s_of_w": P["first_s_of_w"],
                "w_of_s": P["w_of_s"],
            }
            continue

        Vs_loc = int(sub_vs[p_arch])
        T_loc = int(sub_t[p_arch])
        step_local = float(sub_steps[p_arch])
        p_arch += 1

        ops_slice = opcodes_all[p_opcodes:p_opcodes + T_loc]
        p_opcodes += T_loc
        tris_o, tag_ptr, esc_ptr = decode_strip84_stream(
            T_loc, ops_slice, idx_tags_all, idx_esc_all, tag_ptr, esc_ptr, use_c=use_c
        )

        is_new_w = seam_bits_all[p_seam_b:p_seam_b + Vs_loc]
        p_seam_b += Vs_loc
        Vw_loc = int(is_new_w.sum())
        n_dup = Vs_loc - Vw_loc
        w_hwm = np.cumsum(is_new_w.astype(np.int32))
        w_of_s = np.empty(Vs_loc, dtype=np.int32)
        first_s_of_w = np.flatnonzero(is_new_w).astype(np.int32)
        w_of_s[is_new_w] = np.arange(Vw_loc, dtype=np.int32)
        if n_dup > 0:
            refs = seam_wref_all[p_seam_ref:p_seam_ref + n_dup]
            p_seam_ref += n_dup
            w_of_s[~is_new_w] = w_hwm[~is_new_w] - 1 - refs

        if op == OP_CAD_LATHE:
            fr = lathe_frames[p_lathe]
            K = int(lathe_Ks[p_lathe])
            p_lathe += 1
            origin, u_ax, u_x = fr[0:3], fr[3:6], fr[6:9]
            u_y = np.cross(u_ax, u_x)

            zq = np.cumsum(lathe_dz_all[p_lathe_k:p_lathe_k + K]).astype(np.int32)
            rq = np.cumsum(lathe_dr_all[p_lathe_k:p_lathe_k + K]).astype(np.int32)
            p_lathe_k += K

            ring_w = np.cumsum(lathe_dring_all[p_lathe_v:p_lathe_v + Vw_loc]).astype(np.int32)
            ang_q = np.cumsum(lathe_dang_all[p_lathe_v:p_lathe_v + Vw_loc]).astype(np.int32) & 8191
            p_lathe_v += Vw_loc

            th = ang_q.astype(np.float32) * np.float32(2.0 * math.pi / 8192.0)
            zf = zq[ring_w].astype(np.float32) * np.float32(step_local)
            rf = rq[ring_w].astype(np.float32) * np.float32(step_local)
            rec_w = (
                origin[None, :]
                + zf[:, None] * u_ax[None, :]
                + (rf * np.cos(th))[:, None] * u_x[None, :]
                + (rf * np.sin(th))[:, None] * u_y[None, :]
            )
        elif op == OP_CAD_EXTRUDE:
            fr = extr_frames[p_extr]
            K, M = int(extr_KMs[p_extr, 0]), int(extr_KMs[p_extr, 1])
            p_extr += 1
            origin, u_ax, u_x = fr[0:3], fr[3:6], fr[6:9]
            u_y = np.cross(u_ax, u_x)

            sq = np.cumsum(extr_ds_all[p_extr_k:p_extr_k + K]).astype(np.int32)
            p_extr_k += K
            pxq = np.cumsum(extr_dpx_all[p_extr_m:p_extr_m + M]).astype(np.int32)
            pyq = np.cumsum(extr_dpy_all[p_extr_m:p_extr_m + M]).astype(np.int32)
            p_extr_m += M

            stat_w = np.cumsum(extr_dstat_all[p_extr_v:p_extr_v + Vw_loc]).astype(np.int32)
            prof_w = np.cumsum(extr_dprof_all[p_extr_v:p_extr_v + Vw_loc]).astype(np.int32)
            p_extr_v += Vw_loc

            rec_w = (
                origin[None, :]
                + (sq[stat_w].astype(np.float32) * np.float32(step_local))[:, None] * u_ax[None, :]
                + (pxq[prof_w].astype(np.float32) * np.float32(step_local))[:, None] * u_x[None, :]
                + (pyq[prof_w].astype(np.float32) * np.float32(step_local))[:, None] * u_y[None, :]
            )
        else:
            p_min = sub_pmins[p_op0]; p_op0 += 1
            tris_w = w_of_s[tris_o]
            dp_w = np.column_stack([
                dp_x_all[p_dp:p_dp + Vw_loc],
                dp_y_all[p_dp:p_dp + Vw_loc],
                dp_z_all[p_dp:p_dp + Vw_loc],
            ])
            p_dp += Vw_loc
            w_pq = decode_parallelogram(dp_w, tris_w, use_c=use_c)
            rec_w = p_min + w_pq.astype(np.float32) * np.float32(step_local)

        rec_pos_s = rec_w[w_of_s].astype(np.float32)
        uv_min = sub_uvmins[p_uvsub]; p_uvsub += 1
        rec_uv_s = _decode_uv_g554(
            Vs_loc, rec_pos_s, tris_o, is_new_w, first_s_of_w, w_of_s, uv_min, uv_shift, use_jac3d
        )
        rec_nrm_s = _decode_nrm_g554(rec_pos_s, tris_o, is_new_w, first_s_of_w, w_of_s, nrm_q=nrm_q)

        decoded_subs[sid] = {
            "pos": rec_pos_s,
            "uv": rec_uv_s,
            "nrm": rec_nrm_s,
            "tris": tris_o,
            "tris_sched": tris_o,
            "is_new_w": is_new_w,
            "first_s_of_w": first_s_of_w,
            "w_of_s": w_of_s,
        }

    meshes_dec = []
    mesh_names = scene.get("mesh_names", [])
    ptr = 0
    for mi in range(n_meshes):
        cnt = int(mesh_sub_counts[mi])
        m_name = mesh_names[mi] if mi < len(mesh_names) and mesh_names[mi] else f"mesh_{mi}"
        if cnt == 1:
            s0 = decoded_subs[ptr]
            meshes_dec.append({
                "name": m_name,
                "pos": s0["pos"],
                "uv": s0["uv"],
                "nrm": s0["nrm"],
                "tris": s0["tris"],
                "mat_id": int(scene["mesh_mat"][mi]),
            })
        else:
            p_list, u_list, n_list, t_list = [], [], [], []
            v_off = 0
            for k in range(cnt):
                sk = decoded_subs[ptr + k]
                p_list.append(sk["pos"])
                u_list.append(sk["uv"])
                n_list.append(sk["nrm"])
                t_list.append(sk["tris"] + v_off)
                v_off += len(sk["pos"])
            meshes_dec.append({
                "name": m_name,
                "pos": np.vstack(p_list) if p_list else np.zeros((0, 3), dtype=np.float32),
                "uv": np.vstack(u_list) if u_list else np.zeros((0, 2), dtype=np.float32),
                "nrm": np.vstack(n_list) if n_list else np.zeros((0, 3), dtype=np.float32),
                "tris": np.vstack(t_list) if t_list else np.zeros((0, 3), dtype=np.int32),
                "mat_id": int(scene["mesh_mat"][mi]),
            })
        ptr += cnt

    if "UVIS" in cmap:
        b_uvis = dctx.decompress(cmap["UVIS"])
        (n_ue,) = struct.unpack_from("<I", b_uvis, 0)
        up_i = 4
        for _ in range(n_ue):
            mi_u, plen = struct.unpack_from("<HH", b_uvis, up_i); up_i += 4
            meshes_dec[mi_u]["uv_isl_perm"] = np.frombuffer(b_uvis, dtype=np.uint8, count=plen, offset=up_i).astype(np.int32)
            up_i += plen

    if "VGCL" in cmap:
        scene["vg_lod_manifest"] = _decode_vgcl_manifest(cmap["VGCL"])

    scene["geom_format"] = "GEOM554"
    for mesh, owner in zip(meshes_dec, scene["source_meshes"], strict=True):
        mesh["source_mesh"] = owner
    decode_attributes(meshes_dec, cmap.get("VAT1"))
    scene["meshes"] = meshes_dec
    scene["total_sub_units"] = int(n_subs)
    scene["sub_op_counts"] = {
        "OP5M_Strip84Para": int((sub_ops == OP_STRIP84).sum()),
        "OP5L_CadLathe": int((sub_ops == OP_CAD_LATHE).sum()),
        "OP5X_CadExtrude": int((sub_ops == OP_CAD_EXTRUDE).sum()),
        "OP5D_FullTwin": int((sub_ops == OP_DEDUP_FULL).sum()),
        "OP5D_GeomTwin": int((sub_ops == OP_DEDUP_GEOM).sum()),
        "GEOM552_Jacobian3DUV": int(jac3d_sub_cnt),
    }
    scene["chunk_sizes"] = {k: len(v) for k, v in cmap.items()}
    chunk_bytes = {k: len(v) + 8 for k, v in cmap.items()}
    core_tags = [tag for tag in chunk_bytes if tag not in {"VAT1", "TEX1"}]
    byte_ledger = {
        "geom554_bytes": sum(chunk_bytes[tag] for tag in core_tags),
        "geom554_payload_bytes": sum(len(cmap[tag]) for tag in core_tags),
        "vat1_bytes": chunk_bytes.get("VAT1", 0),
        "vat1_payload_bytes": len(cmap.get("VAT1", b"")),
        "tex1_bytes": chunk_bytes.get("TEX1", 0),
        "tex1_payload_bytes": len(cmap.get("TEX1", b"")),
        "container_overhead_bytes": 12,
        "total_bytes": 12 + sum(chunk_bytes.values()),
    }
    byte_ledger["closed"] = (
        byte_ledger["geom554_bytes"]
        + byte_ledger["vat1_bytes"]
        + byte_ledger["tex1_bytes"]
        + byte_ledger["container_overhead_bytes"]
        == byte_ledger["total_bytes"]
    )
    scene["chunk_bytes"] = chunk_bytes
    scene["byte_ledger"] = byte_ledger
    scene["decode_sec"] = round(time.time() - t0, 3)
    return scene


def _restore_extension_images(materials, payload):
    images = []
    offset = 0
    while offset < len(payload):
        length, = struct.unpack_from("<I", payload, offset)
        offset += 4
        if not length or offset + length > len(payload):
            raise ValueError("Invalid TEX1 image length")
        images.append(base64.b64encode(payload[offset:offset + length]).decode("ascii"))
        offset += length
    for material in materials:
        for info in material.get("khr_extension_textures", []):
            if "image_payload" in info:
                index = info.pop("image_payload")
                if not 0 <= index < len(images):
                    raise ValueError("Missing TEX1 image")
                info["data_b64"] = images[index]


def decode_geometry_pak(pak_bytes: bytes, use_c: bool = True) -> dict:
    """
    Standalone Stage 5 decoder: takes raw bytes of an `OP5PAK01` geometry/scene-graph chunk
    (`GEOM551..GEOM553` or `GEOM554`) and reconstructs all scene nodes and all 3D meshes.
    Raises `ValueError` on any truncated or corrupted container/substream.
    """
    t0 = time.time()
    raw_pak = bytes(pak_bytes)
    if len(raw_pak) < 12 or raw_pak[:8] != b"OP5PAK01":
        raise ValueError(f"Expected OP5PAK01 magic, got {raw_pak[:8]!r}")
    (n_chunks,) = struct.unpack_from("<I", raw_pak, 8)
    if n_chunks <= 0 or n_chunks > 64:
        raise ValueError(f"Invalid OP5PAK01 chunk count: {n_chunks}")
    pos = 12
    cmap = {}
    for _ in range(n_chunks):
        if pos + 8 > len(raw_pak):
            raise ValueError("Truncated OP5PAK01 chunk header")
        try:
            tag = raw_pak[pos:pos + 4].decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("Non-ASCII OP5PAK01 chunk tag") from exc
        (clen,) = struct.unpack_from("<I", raw_pak, pos + 4)
        pos += 8
        if pos + clen > len(raw_pak):
            raise ValueError(f"Truncated OP5PAK01 chunk {tag!r}: need {clen}B at {pos}, have {len(raw_pak)}B")
        if tag in cmap:
            raise ValueError(f"Duplicate OP5PAK01 chunk {tag!r}")
        cmap[tag] = raw_pak[pos:pos + clen]
        pos += clen

    if pos != len(raw_pak):
        raise ValueError("Trailing bytes after OP5PAK01 chunks")
    if "OP5N" not in cmap or "META" not in cmap:
        raise ValueError("Missing mandatory OP5N or META chunk in OP5PAK01")

    try:
        dctx = zstd.ZstdDecompressor()
        scene = decode_op5n_scene_graph(cmap["OP5N"])
        _restore_extension_images(scene["materials"], cmap.get("TEX1", b""))

        b_meta = dctx.decompress(cmap["META"], max_output_size=64 * 1024 * 1024)
        if len(b_meta) < 4:
            raise ValueError("Truncated META payload")
        (first_u32,) = struct.unpack_from("<I", b_meta, 0)
        if int(first_u32) == GEOM554_META_MAGIC:
            return _decode_geometry_pak_geom554(cmap, scene, b_meta, use_c=use_c, t0=t0)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Malformed OP5PAK01/GEOM554 geometry stream: {exc}") from exc

    n_meshes, n_subs = struct.unpack_from("<II", b_meta, 0)
    mp = 8
    mesh_sub_counts = np.frombuffer(b_meta, dtype=np.uint16, count=n_meshes, offset=mp).copy(); mp += n_meshes * 2
    sub_ops = np.frombuffer(b_meta, dtype=np.uint8, count=n_subs, offset=mp).copy(); mp += n_subs
    sub_nrm_flags = np.frombuffer(b_meta, dtype=np.uint8, count=n_subs, offset=mp).copy(); mp += n_subs

    sub_vs, mp = unpack_zigzag_stream(b_meta, mp, use_c=use_c)
    sub_t, mp = unpack_zigzag_stream(b_meta, mp, use_c=use_c)
    n_arch = len(sub_vs)
    sub_steps = np.frombuffer(b_meta, dtype=np.float32, count=n_arch, offset=mp).copy(); mp += n_arch * 4
    n_op0 = int((sub_ops == OP_STRIP84).sum())
    sub_pmins = np.frombuffer(b_meta, dtype=np.float32, count=n_op0 * 3, offset=mp).reshape(n_op0, 3); mp += n_op0 * 12
    n_uv_subs = int(np.isin(sub_ops, [OP_STRIP84, OP_CAD_LATHE, OP_CAD_EXTRUDE, OP_DEDUP_GEOM]).sum())
    sub_uvmins = np.frombuffer(b_meta, dtype=np.float32, count=n_uv_subs * 2, offset=mp).reshape(n_uv_subs, 2)

    b_topo = dctx.decompress(cmap["TOPO"])
    l_ops, l_tags = struct.unpack_from("<II", b_topo, 0)
    tp = 8
    opcodes_all = np.frombuffer(b_topo, dtype=np.uint8, count=l_ops, offset=tp).copy(); tp += l_ops
    idx_tags_all = np.frombuffer(b_topo, dtype=np.uint8, count=l_tags, offset=tp).copy(); tp += l_tags
    idx_esc_all, tp = unpack_zigzag_stream(b_topo, tp, use_c=use_c)
    (n_seam_bits,) = struct.unpack_from("<I", b_topo, tp); tp += 4
    n_seam_bytes = (n_seam_bits + 7) // 8
    seam_bits_all = np.unpackbits(np.frombuffer(b_topo, dtype=np.uint8, count=n_seam_bytes, offset=tp))[:n_seam_bits].astype(bool)
    tp += n_seam_bytes
    seam_wref_all, tp = unpack_zigzag_stream(b_topo, tp, use_c=use_c)

    b_pos = dctx.decompress(cmap["POS3"])
    dp_x_all, pp = unpack_zigzag_stream(b_pos, 0, use_c=use_c)
    dp_y_all, pp = unpack_zigzag_stream(b_pos, pp, use_c=use_c)
    dp_z_all, pp = unpack_zigzag_stream(b_pos, pp, use_c=use_c)

    b_cad = dctx.decompress(cmap["CADP"])
    n_lathe, n_extr = struct.unpack_from("<II", b_cad, 0)
    cp = 8
    lathe_frames = np.frombuffer(b_cad, dtype=np.float32, count=n_lathe * 9, offset=cp).reshape(n_lathe, 9); cp += n_lathe * 36
    lathe_Ks = np.frombuffer(b_cad, dtype=np.uint16, count=n_lathe, offset=cp).copy(); cp += n_lathe * 2
    lathe_dz_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dr_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dring_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    lathe_dang_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)

    extr_frames = np.frombuffer(b_cad, dtype=np.float32, count=n_extr * 9, offset=cp).reshape(n_extr, 9); cp += n_extr * 36
    extr_KMs = np.frombuffer(b_cad, dtype=np.uint16, count=n_extr * 2, offset=cp).reshape(n_extr, 2); cp += n_extr * 4
    extr_ds_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dpx_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dpy_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dstat_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)
    extr_dprof_all, cp = unpack_zigzag_stream(b_cad, cp, use_c=use_c)

    b_ded = dctx.decompress(cmap["DEDP"])
    n_ded, n_muv = struct.unpack_from("<II", b_ded, 0)
    dp_off = 8
    ded_protos = np.frombuffer(b_ded, dtype=np.uint32, count=n_ded, offset=dp_off).copy(); dp_off += n_ded * 4
    ded_As = np.frombuffer(b_ded, dtype=np.float32, count=n_ded * 9, offset=dp_off).reshape(n_ded, 3, 3); dp_off += n_ded * 36
    ded_ts = np.frombuffer(b_ded, dtype=np.float32, count=n_ded * 3, offset=dp_off).reshape(n_ded, 3); dp_off += n_ded * 12
    ded_Muvs = np.frombuffer(b_ded, dtype=np.float32, count=n_muv * 6, offset=dp_off).reshape(n_muv, 3, 2)

    b_uv = dctx.decompress(cmap["UV2D"])
    duv_u_all, up = unpack_zigzag_stream(b_uv, 0, use_c=use_c)
    duv_v_all, up = unpack_zigzag_stream(b_uv, up, use_c=use_c)

    b_nrm = dctx.decompress(cmap["NRM3"])
    (n_nrm_bits,) = struct.unpack_from("<I", b_nrm, 0); np_off = 4
    n_nrm_bytes = (n_nrm_bits + 7) // 8
    nrm_ok_all = np.unpackbits(np.frombuffer(b_nrm, dtype=np.uint8, count=n_nrm_bytes, offset=np_off))[:n_nrm_bits].astype(bool)
    np_off += n_nrm_bytes
    (n_doct,) = struct.unpack_from("<I", b_nrm, np_off); np_off += 4
    doct_u_all = np.frombuffer(b_nrm, dtype=np.int8, count=n_doct, offset=np_off).copy(); np_off += n_doct
    doct_v_all = np.frombuffer(b_nrm, dtype=np.int8, count=n_doct, offset=np_off).copy()

    decoded_subs = [None] * n_subs
    p_arch = p_op0 = p_uvsub = p_opcodes = 0
    tag_ptr = 0
    esc_ptr = 0
    p_seam_b = p_seam_ref = p_dp = 0
    p_lathe = p_lathe_k = p_lathe_v = 0
    p_extr = p_extr_k = p_extr_m = p_extr_v = 0
    p_ded = p_muv = p_duv = p_nrm_b = p_doct = 0
    jac3d_sub_cnt = 0

    def _decode_uv_stream(
        Vs_loc: int,
        rec_pos_loc: np.ndarray,
        tris_sched: np.ndarray,
        uv_min: np.ndarray,
        use_uv16k: bool,
        use_jac3d: bool,
    ) -> np.ndarray:
        nonlocal p_duv
        duv_s = np.column_stack([duv_u_all[p_duv:p_duv + Vs_loc], duv_v_all[p_duv:p_duv + Vs_loc]])
        p_duv += Vs_loc
        if use_jac3d:
            uvq = decode_uv_jacobian3d(rec_pos_loc, duv_s, tris_sched, use_c=use_c)
        else:
            uvq = decode_parallelogram(duv_s, tris_sched, use_c=use_c)
        inv_scale = np.float32(1.0 / 16384.0) if use_uv16k else np.float32(1.0 / 2048.0)
        return uv_min + uvq.astype(np.float32) * inv_scale

    def _decode_nrm_stream(
        rec_pos_s: np.ndarray,
        tris_final: np.ndarray,
        use_q63: int,
        direct_q127: bool,
        mod255_q127: bool,
    ) -> np.ndarray:
        nonlocal p_nrm_b, p_doct
        Vs_loc = len(rec_pos_s)
        sn = compute_split_unit_normals(rec_pos_s, tris_final)
        ok_n = nrm_ok_all[p_nrm_b:p_nrm_b + Vs_loc]
        p_nrm_b += Vs_loc
        n_bad = int((~ok_n).sum())
        if n_bad > 0:
            dqu = doct_u_all[p_doct:p_doct + n_bad].astype(np.int16)
            dqv = doct_v_all[p_doct:p_doct + n_bad].astype(np.int16)
            p_doct += n_bad
            dq = np.column_stack([dqu, dqv])
            if mod255_q127:
                q_sn = oct_encode(sn[~ok_n], Q=127).astype(np.int16)
                q_rec = (((q_sn + dq + 127) % 255) - 127).astype(np.int16)
                sn[~ok_n] = oct_decode(q_rec, Q=127)
            elif direct_q127:
                sn[~ok_n] = oct_decode(np.clip(dq, -127, 127), Q=127)
            else:
                Q = 63 if use_q63 else 31
                q_pr = oct_encode(sn[~ok_n], Q=Q)
                sn[~ok_n] = oct_decode(np.clip(q_pr + dq, -Q, Q), Q=Q)
        return sn

    for sid in range(n_subs):
        op = int(sub_ops[sid])
        nfl = int(sub_nrm_flags[sid])
        use_q63 = nfl & 1
        nrm_reuse = (nfl >> 1) & 1
        flip_w = (nfl >> 2) & 1
        use_uv16k = bool(nfl & NRM_FLAG_UV16K)
        direct_q127 = bool(nfl & NRM_FLAG_DIRECT_Q127)
        mod255_q127 = bool(nfl & NRM_FLAG_MOD255_Q127)
        use_jac3d = bool(nfl & NRM_FLAG_JACOBIAN3D_UV)
        if use_jac3d:
            jac3d_sub_cnt += 1

        if op in (OP_DEDUP_FULL, OP_DEDUP_GEOM):
            proto_id = int(ded_protos[p_ded])
            A = ded_As[p_ded]
            t = ded_ts[p_ded]
            p_ded += 1

            P = decoded_subs[proto_id]
            rec_pos = (P["pos"] @ A + t).astype(np.float32)
            tris_sched = P["tris_sched"]
            tris_final = tris_sched[:, [0, 2, 1]].copy() if flip_w == 1 else tris_sched.copy()

            if op == OP_DEDUP_FULL:
                M_uv = ded_Muvs[p_muv]; p_muv += 1
                rec_uv = P["uv"] @ M_uv[:2] + M_uv[2]
            else:
                uv_min = sub_uvmins[p_uvsub]; p_uvsub += 1
                rec_uv = _decode_uv_stream(len(rec_pos), rec_pos, tris_sched, uv_min, use_uv16k, use_jac3d)

            if nrm_reuse == 1:
                det_a = float(np.linalg.det(A.astype(np.float64)))
                invT = np.linalg.inv(A.astype(np.float64)).T.astype(np.float32)
                if bool(flip_w) != (det_a < 0.0):
                    invT = -invT
                rec_nrm = P["nrm"] @ invT
                rec_nrm /= np.maximum(np.linalg.norm(rec_nrm, axis=1, keepdims=True), 1e-7)
            else:
                rec_nrm = _decode_nrm_stream(rec_pos, tris_final, use_q63, direct_q127, mod255_q127)

            decoded_subs[sid] = {
                "pos": rec_pos,
                "uv": rec_uv.astype(np.float32),
                "nrm": rec_nrm.astype(np.float32),
                "tris": tris_final,
                "tris_sched": tris_sched,
            }
            continue

        Vs_loc = int(sub_vs[p_arch])
        T_loc = int(sub_t[p_arch])
        step_local = float(sub_steps[p_arch])
        p_arch += 1

        ops_slice = opcodes_all[p_opcodes:p_opcodes + T_loc]
        p_opcodes += T_loc
        tris_o, tag_ptr, esc_ptr = decode_strip84_stream(
            T_loc, ops_slice, idx_tags_all, idx_esc_all, tag_ptr, esc_ptr, use_c=use_c
        )

        is_new_w = seam_bits_all[p_seam_b:p_seam_b + Vs_loc]
        p_seam_b += Vs_loc
        Vw_loc = int(is_new_w.sum())
        n_dup = Vs_loc - Vw_loc
        w_hwm = np.cumsum(is_new_w.astype(np.int32))
        w_of_s = np.empty(Vs_loc, dtype=np.int32)
        w_of_s[is_new_w] = np.arange(Vw_loc, dtype=np.int32)
        if n_dup > 0:
            refs = seam_wref_all[p_seam_ref:p_seam_ref + n_dup]
            p_seam_ref += n_dup
            w_of_s[~is_new_w] = w_hwm[~is_new_w] - 1 - refs

        if op == OP_CAD_LATHE:
            fr = lathe_frames[p_lathe]
            K = int(lathe_Ks[p_lathe])
            p_lathe += 1
            origin, u_ax, u_x = fr[0:3], fr[3:6], fr[6:9]
            u_y = np.cross(u_ax, u_x)

            zq = np.cumsum(lathe_dz_all[p_lathe_k:p_lathe_k + K]).astype(np.int32)
            rq = np.cumsum(lathe_dr_all[p_lathe_k:p_lathe_k + K]).astype(np.int32)
            p_lathe_k += K

            ring_w = np.cumsum(lathe_dring_all[p_lathe_v:p_lathe_v + Vw_loc]).astype(np.int32)
            ang_q = np.cumsum(lathe_dang_all[p_lathe_v:p_lathe_v + Vw_loc]).astype(np.int32) & 8191
            p_lathe_v += Vw_loc

            th = ang_q.astype(np.float32) * np.float32(2.0 * math.pi / 8192.0)
            zf = zq[ring_w].astype(np.float32) * np.float32(step_local)
            rf = rq[ring_w].astype(np.float32) * np.float32(step_local)
            rec_w = (
                origin[None, :]
                + zf[:, None] * u_ax[None, :]
                + (rf * np.cos(th))[:, None] * u_x[None, :]
                + (rf * np.sin(th))[:, None] * u_y[None, :]
            )
        elif op == OP_CAD_EXTRUDE:
            fr = extr_frames[p_extr]
            K, M = int(extr_KMs[p_extr, 0]), int(extr_KMs[p_extr, 1])
            p_extr += 1
            origin, u_ax, u_x = fr[0:3], fr[3:6], fr[6:9]
            u_y = np.cross(u_ax, u_x)

            sq = np.cumsum(extr_ds_all[p_extr_k:p_extr_k + K]).astype(np.int32)
            p_extr_k += K
            pxq = np.cumsum(extr_dpx_all[p_extr_m:p_extr_m + M]).astype(np.int32)
            pyq = np.cumsum(extr_dpy_all[p_extr_m:p_extr_m + M]).astype(np.int32)
            p_extr_m += M

            stat_w = np.cumsum(extr_dstat_all[p_extr_v:p_extr_v + Vw_loc]).astype(np.int32)
            prof_w = np.cumsum(extr_dprof_all[p_extr_v:p_extr_v + Vw_loc]).astype(np.int32)
            p_extr_v += Vw_loc

            rec_w = (
                origin[None, :]
                + (sq[stat_w].astype(np.float32) * np.float32(step_local))[:, None] * u_ax[None, :]
                + (pxq[prof_w].astype(np.float32) * np.float32(step_local))[:, None] * u_x[None, :]
                + (pyq[prof_w].astype(np.float32) * np.float32(step_local))[:, None] * u_y[None, :]
            )
        else:
            p_min = sub_pmins[p_op0]; p_op0 += 1
            tris_w = w_of_s[tris_o]
            dp_w = np.column_stack([
                dp_x_all[p_dp:p_dp + Vw_loc],
                dp_y_all[p_dp:p_dp + Vw_loc],
                dp_z_all[p_dp:p_dp + Vw_loc],
            ])
            p_dp += Vw_loc
            w_pq = decode_parallelogram(dp_w, tris_w, use_c=use_c)
            rec_w = p_min + w_pq.astype(np.float32) * np.float32(step_local)

        rec_pos_s = rec_w[w_of_s].astype(np.float32)
        uv_min = sub_uvmins[p_uvsub]; p_uvsub += 1
        rec_uv_s = _decode_uv_stream(Vs_loc, rec_pos_s, tris_o, uv_min, use_uv16k, use_jac3d)
        rec_nrm_s = _decode_nrm_stream(rec_pos_s, tris_final=tris_o, use_q63=use_q63, direct_q127=direct_q127, mod255_q127=mod255_q127)

        decoded_subs[sid] = {
            "pos": rec_pos_s,
            "uv": rec_uv_s,
            "nrm": rec_nrm_s,
            "tris": tris_o,
            "tris_sched": tris_o,
        }

    meshes_dec = []
    mesh_names = scene.get("mesh_names", [])
    ptr = 0
    for mi in range(n_meshes):
        cnt = int(mesh_sub_counts[mi])
        m_name = mesh_names[mi] if mi < len(mesh_names) and mesh_names[mi] else f"mesh_{mi}"
        if cnt == 1:
            s0 = decoded_subs[ptr]
            meshes_dec.append({
                "name": m_name,
                "pos": s0["pos"],
                "uv": s0["uv"],
                "nrm": s0["nrm"],
                "tris": s0["tris"],
                "mat_id": int(scene["mesh_mat"][mi]),
            })
        else:
            p_list, u_list, n_list, t_list = [], [], [], []
            v_off = 0
            for k in range(cnt):
                sk = decoded_subs[ptr + k]
                p_list.append(sk["pos"])
                u_list.append(sk["uv"])
                n_list.append(sk["nrm"])
                t_list.append(sk["tris"] + v_off)
                v_off += len(sk["pos"])
            meshes_dec.append({
                "name": m_name,
                "pos": np.vstack(p_list) if p_list else np.zeros((0, 3), dtype=np.float32),
                "uv": np.vstack(u_list) if u_list else np.zeros((0, 2), dtype=np.float32),
                "nrm": np.vstack(n_list) if n_list else np.zeros((0, 3), dtype=np.float32),
                "tris": np.vstack(t_list) if t_list else np.zeros((0, 3), dtype=np.int32),
                "mat_id": int(scene["mesh_mat"][mi]),
            })
        ptr += cnt

    if "UVIS" in cmap:
        b_uvis = dctx.decompress(cmap["UVIS"])
        (n_ue,) = struct.unpack_from("<I", b_uvis, 0)
        up_i = 4
        for _ in range(n_ue):
            mi_u, plen = struct.unpack_from("<HH", b_uvis, up_i); up_i += 4
            meshes_dec[mi_u]["uv_isl_perm"] = np.frombuffer(b_uvis, dtype=np.uint8, count=plen, offset=up_i).astype(np.int32)
            up_i += plen

    scene["geom_format"] = "GEOM553_LEGACY"
    scene["meshes"] = meshes_dec
    scene["total_sub_units"] = int(n_subs)
    scene["sub_op_counts"] = {
        "OP5M_Strip84Para": int((sub_ops == OP_STRIP84).sum()),
        "OP5L_CadLathe": int((sub_ops == OP_CAD_LATHE).sum()),
        "OP5X_CadExtrude": int((sub_ops == OP_CAD_EXTRUDE).sum()),
        "OP5D_FullTwin": int((sub_ops == OP_DEDUP_FULL).sum()),
        "OP5D_GeomTwin": int((sub_ops == OP_DEDUP_GEOM).sum()),
        "GEOM552_Jacobian3DUV": int(jac3d_sub_cnt),
    }
    scene["chunk_sizes"] = {k: len(v) for k, v in cmap.items()}
    scene["decode_sec"] = round(time.time() - t0, 3)
    return scene
