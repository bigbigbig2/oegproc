"""
Stage 5 3D Geometry & Scene-Graph Compiler (`OP5PAK01` / `GEOM554`).

Operators & `GEOM554` Upgrades (`1.1` Universal + `1.2` Virtual-Geometry LOD2 Root Separation):
  - `OP5N`: Lossless Hierarchical Scene-Graph (`parent_map`, `flags`, `T/R/S`, names, material/camera/light bindings)
  - `OP5D v2`: Dual-Path Fast Deduplication (O(Vs) direct topology-hash + Circular-Harmonic / Radial-Filtered KDTree)
              with Compact Smallest-Three Quaternion Similarity + Identity-UV `DEDP`
  - `OP5L`: Inverse-CAD Rotational Lathe Surface Fitting (`frame9`, `dz_k`, `dr_k`, `d_ring`, `d_ang`)
  - `OP5X`: Inverse-CAD Linear / Swept Extrusion Fitting (`frame9`, `ds_k`, `dpx_m`, `dpy_m`, `d_stat`, `d_prof`)
  - `OP5M v2`: Morton-3D Micro-Shell Clustering + Strip-84 Topology + Scale-Invariant Sub-mm Multi-Parallelogram `POS3`
              + Seam-Shared / Tiling-Wrapped Adaptive `UV2D` + Seam-Shared Causal `Q=63` `NRM3`
              + Pure-Integer 8-Context Order-1 Exp-Golomb `rANS` (`_GEOM554_SENTINEL`)
  - `UVIS`: Decoded UV-Connected Component Permutation Restoration Table
  - `VGCL`: Virtual-Geometry Spatial Cluster & `LOD2` Root-Page Manifest (`<= 4.5 MiB` frame-0 pinned root budget)
"""
from __future__ import annotations

import base64
import json
import math
import struct
import time
import zlib
from typing import Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import zstandard as zstd

from ..bitstream import (
    compute_split_unit_normals,
    extract_connected_islands,
    oct_decode,
    oct_encode,
    pack_f32_byteshuffle,
    pack_zigzag_stream,
)
from ..c_backend import (
    encode_para_masked,
    encode_parallelogram,
    encode_strip84,
    encode_uv_jacobian3d,
)
from ..gltf_io import UniversalGltfScene, decompose_gltf_node_trs
from .attributes import TEXEL_RADIUS, decode_attributes, encode_attributes, texel_error, uv_shift as choose_uv_shift
from .decoder import (
    G554_FLAG_CAUSAL_Q63_NRM,
    G554_FLAG_JACOBIAN3D_UV,
    G554_FLAG_NRM_Q31,
    GEOM554_META_MAGIC,
    OP_CAD_EXTRUDE,
    OP_CAD_LATHE,
    OP_DEDUP_FULL,
    OP_DEDUP_GEOM,
    OP_STRIP84,
    build_causal_parent_per_vertex,
    decode_geometry_pak,
    quat_smallest3_decode,
    quat_smallest3_encode_one,
)

SIGNS_8 = [
    np.array([sx, sy, sz], dtype=np.float64)
    for sx in (1.0, -1.0)
    for sy in (1.0, -1.0)
    for sz in (1.0, -1.0)
]



def _wrap_tiling_uv_islands(uv_arr: np.ndarray, tris_sched: np.ndarray, do_wrap: bool) -> np.ndarray:
    uv_work = uv_arr.astype(np.float32).copy()
    Vs_loc = len(uv_work)
    T_loc = len(tris_sched)
    if Vs_loc > 0 and T_loc > 0 and do_wrap:
        rows = np.concatenate([tris_sched[:, 0], tris_sched[:, 1], tris_sched[:, 2]])
        cols = np.concatenate([tris_sched[:, 1], tris_sched[:, 2], tris_sched[:, 0]])
        nc_u, lbl_u = connected_components(
            csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(Vs_loc, Vs_loc)),
            directed=False,
        )
        minima = np.full((nc_u, 2), np.inf, dtype=np.float32)
        np.minimum.at(minima, lbl_u, uv_work)
        uv_work -= np.floor(minima[lbl_u])
    return uv_work


def _morton3d_codes(centroids: np.ndarray) -> np.ndarray:
    if len(centroids) <= 1:
        return np.zeros(len(centroids), dtype=np.uint32)
    cmin = centroids.min(axis=0)
    span = np.maximum(centroids.max(axis=0) - cmin, 1e-9)
    q = np.clip(np.floor((centroids - cmin) / span * 1023.0), 0, 1023).astype(np.uint32)

    def _part1by2(n: np.ndarray) -> np.ndarray:
        n = (n ^ (n << 16)) & np.uint32(0x030000FF)
        n = (n ^ (n << 8)) & np.uint32(0x0300F00F)
        n = (n ^ (n << 4)) & np.uint32(0x030C30C3)
        n = (n ^ (n << 2)) & np.uint32(0x09249249)
        return n

    return _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << 1) | (_part1by2(q[:, 2]) << 2)


def encode_op5n_scene_graph(scene: UniversalGltfScene, tiling_stems: Optional[set] = None,
                            texture_payloads: dict[bytes, int] | None = None) -> bytes:
    gltf = scene.gltf
    nodes = gltf["nodes"]
    n_nodes = len(nodes)
    n_meshes = len(gltf["meshes"])
    n_mats = len(gltf.get("materials", []))

    parent_map = np.full(n_nodes, -1, dtype=np.int16)
    for i, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_map[ch] = i

    flags = np.zeros(n_nodes, dtype=np.uint8)
    mesh_ids, light_ids, cam_ids = [], [], []
    T_list, R_list, S_list = [], [], []
    node_names = [nd.get("name", "") for nd in nodes]
    mesh_names = [m.get("name", f"mesh_{mi}") for mi, m in enumerate(gltf["meshes"])]
    node_matrices = [nd.get("_oegproc_matrix") for nd in nodes]

    for i, nd in enumerate(nodes):
        fl = 0
        if "mesh" in nd:
            fl |= 1
            mesh_ids.append(int(nd["mesh"]))
        t, r, s = decompose_gltf_node_trs(nd)
        if abs(t[0]) > 1e-9 or abs(t[1]) > 1e-9 or abs(t[2]) > 1e-9:
            fl |= 2
            T_list.append(t)
        if abs(r[0]) > 1e-7 or abs(r[1]) > 1e-7 or abs(r[2]) > 1e-7 or abs(r[3] - 1.0) > 1e-7:
            fl |= 4
            R_list.append(r)
        if abs(s[0] - 1.0) > 1e-6 or abs(s[1] - 1.0) > 1e-6 or abs(s[2] - 1.0) > 1e-6:
            fl |= 8
            S_list.append(s)
        if "extensions" in nd and "KHR_lights_punctual" in nd["extensions"]:
            fl |= 16
            light_ids.append(int(nd["extensions"]["KHR_lights_punctual"]["light"]))
        if "camera" in nd:
            fl |= 32
            cam_ids.append(int(nd["camera"]))
        flags[i] = fl

    mesh_mat = np.array(
        [int(m["primitives"][0].get("material", -1)) for m in gltf["meshes"]],
        dtype=np.int16,
    )
    mats_desc = [scene.extract_material_descriptor(mi, tiling_stems=tiling_stems) for mi in range(n_mats)]
    if texture_payloads is not None:
        for desc in mats_desc:
            for info in desc.get("khr_extension_textures", []):
                raw = base64.b64decode(info.pop("data_b64"))
                info["image_payload"] = texture_payloads.setdefault(raw, len(texture_payloads))
    lights_raw = gltf.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
    cams_raw = gltf.get("cameras", [])
    meta_payload = {
        "materials": mats_desc,
        "lights": lights_raw,
        "cameras": cams_raw,
        "node_names": node_names,
        "mesh_names": mesh_names,
    }
    original_mesh = {id(p): mi for mi, m in enumerate(scene.raw_gltf.get("meshes", []))
                     for p in m["primitives"]}
    owners = [original_mesh[id(m["primitives"][0])] for m in gltf["meshes"]]
    if owners != list(range(n_meshes)):
        meta_payload["source_meshes"] = owners
    if any(matrix is not None for matrix in node_matrices):
        meta_payload["node_matrices"] = node_matrices
    meta_json = json.dumps(meta_payload, separators=(",", ":")).encode("utf-8")

    hdr = struct.pack(
        "<IIIIIIIII",
        n_nodes,
        n_meshes,
        len(mesh_ids),
        len(T_list),
        len(R_list),
        len(S_list),
        len(light_ids),
        len(cam_ids),
        len(meta_json),
    )
    raw = (
        b"OP5N"
        + hdr
        + parent_map.tobytes()
        + flags.tobytes()
        + np.array(mesh_ids, dtype=np.int16).tobytes()
        + np.array(light_ids, dtype=np.int16).tobytes()
        + np.array(cam_ids, dtype=np.int16).tobytes()
        + (np.array(T_list, dtype=np.float32).reshape(-1, 3).tobytes() if T_list else b"")
        + (np.array(R_list, dtype=np.float32).reshape(-1, 4).tobytes() if R_list else b"")
        + (np.array(S_list, dtype=np.float32).reshape(-1, 3).tobytes() if S_list else b"")
        + mesh_mat.tobytes()
        + meta_json
    )
    return zstd.ZstdCompressor(level=22).compress(raw)


def split_mesh_into_semantic_units(
    pos: np.ndarray,
    uv: np.ndarray,
    nrm: np.ndarray,
    idx: np.ndarray,
    min_dedup_tris: int = 4,
    micro_cluster_max_tris: int = 512,
):
    """
    Splits a mesh into connected 3D shells:
      - Shells with `>= min_dedup_tris` triangles become standalone candidate semantic units
        (`is_macro = len(tris) >= 12`).
      - Micro-shells (`< min_dedup_tris` triangles, e.g., 2-tri cards / rivets) are sorted in
        3D Morton Z-order and grouped into spatially compact clusters (`<= micro_cluster_max_tris`)
        so inter-shell anchor jumps shrink by >10x and local bounding boxes stay compact!
    """
    if len(pos) == 0 or len(idx) == 0:
        return [(pos, uv, nrm, idx, False)]
    pos_f32 = np.ascontiguousarray(pos, dtype=np.float32)
    _, u_first, inv_w = np.unique(pos_f32.view(np.dtype((np.void, 12))).ravel(), return_index=True, return_inverse=True)
    Vw = len(u_first)
    idx_w = inv_w[idx]

    rows = np.concatenate([idx_w[:, 0], idx_w[:, 1], idx_w[:, 2]])
    cols = np.concatenate([idx_w[:, 1], idx_w[:, 2], idx_w[:, 0]])
    n_c, lbl_w = connected_components(
        csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(Vw, Vw)),
        directed=False,
    )
    if n_c == 1:
        return [(pos, uv, nrm, idx, len(idx) >= 12)]

    v_lbl = lbl_w[inv_w]
    t_lbl = lbl_w[idx_w[:, 0]]
    _, comp_first_t = np.unique(t_lbl, return_index=True)
    comp_order = t_lbl[np.sort(comp_first_t)]

    v_order = np.argsort(v_lbl, kind="mergesort")
    v_groups = np.split(v_order, np.flatnonzero(np.diff(v_lbl[v_order])) + 1)
    v_map = {int(v_lbl[g[0]]): g for g in v_groups if len(g) > 0}

    t_order = np.argsort(t_lbl, kind="mergesort")
    t_groups = np.split(t_order, np.flatnonzero(np.diff(t_lbl[t_order])) + 1)
    t_map = {int(t_lbl[g[0]]): g for g in t_groups if len(g) > 0}

    units = []
    micro_shells = []
    remap = np.empty(len(pos), dtype=np.int32)

    for cid in comp_order:
        cid_i = int(cid)
        tg = t_map.get(cid_i)
        vg = v_map.get(cid_i)
        if tg is None or vg is None or len(tg) == 0:
            continue
        tg_s = np.sort(tg)
        vg_s = np.sort(vg)
        if len(tg_s) >= min_dedup_tris:
            remap[vg_s] = np.arange(len(vg_s), dtype=np.int32)
            units.append((pos[vg_s], uv[vg_s], nrm[vg_s], remap[idx[tg_s]], len(tg_s) >= 12))
        else:
            micro_shells.append((vg_s, tg_s, pos[vg_s].mean(axis=0)))

    if len(micro_shells) > 0:
        if len(micro_shells) > 1:
            cents = np.vstack([m[2] for m in micro_shells])
            m_ord = np.argsort(_morton3d_codes(cents), kind="mergesort")
            micro_shells = [micro_shells[i] for i in m_ord]

        cur_v, cur_t = [], []
        cur_nt = 0
        for vg_s, tg_s, _ in micro_shells:
            if cur_nt > 0 and cur_nt + len(tg_s) > micro_cluster_max_tris:
                mv = np.concatenate(cur_v)
                mt = np.concatenate(cur_t)
                remap[mv] = np.arange(len(mv), dtype=np.int32)
                units.append((pos[mv], uv[mv], nrm[mv], remap[idx[mt]], False))
                cur_v, cur_t, cur_nt = [], [], 0
            cur_v.append(vg_s)
            cur_t.append(tg_s)
            cur_nt += len(tg_s)
        if cur_nt > 0:
            mv = np.concatenate(cur_v)
            mt = np.concatenate(cur_t)
            remap[mv] = np.arange(len(mv), dtype=np.int32)
            units.append((pos[mv], uv[mv], nrm[mv], remap[idx[mt]], False))

    return units


def pca_signature(Xw: np.ndarray):
    c = Xw.mean(axis=0)
    Z = Xw - c
    cov = (Z.T @ Z) / max(len(Xw), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-18)
    return c, Z, np.sqrt(eigvals), eigvecs


def canonical_pca_frames_and_radial_sig(Xw: np.ndarray):
    """
    Returns `(c, Z, std, frames, rad_q8)` where `frames` includes Circular-Harmonic phase-aligned
    2D frames whenever two PCA eigenvalues are nearly equal (rotational symmetry!), and `rad_q8`
    is an O(1) permutation- & rotation-invariant radial quantile vector for 1-us candidate filtering.
    """
    c, Z, std, V = pca_signature(Xw)
    scale_n = max(float(np.linalg.norm(std)), 1e-9)
    radii = np.linalg.norm(Z, axis=1) / scale_n
    rad_q8 = np.quantile(radii, [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95, 1.0]).astype(np.float32)

    frames = [V]
    for d1, d2, ax in ((0, 1, 2), (1, 2, 0)):
        if abs(std[d1] - std[d2]) / max(std[d2], 1e-9) < 0.08:
            u1, u2 = V[:, d1], V[:, d2]
            x = Z @ u1
            y = Z @ u2
            r = np.hypot(x, y)
            ang = np.arctan2(y, x)
            rmean = float(r.mean()) + 1e-9
            for m in (1, 2, 3, 4, 6, 8, 12, 16):
                cm = np.mean(r * np.exp(1j * m * ang))
                if abs(cm) > 1e-4 * rmean:
                    th0 = math.atan2(cm.imag, cm.real) / m
                    ca, sa = math.cos(th0), math.sin(th0)
                    V2 = V.copy()
                    V2[:, d1] = ca * u1 + sa * u2
                    V2[:, d2] = -sa * u1 + ca * u2
                    frames.append(V2)
                    break
    return c, Z, std, frames, rad_q8


def _quantize_and_verify_dedup_transform(
    rec_pos_proto: np.ndarray,
    rec_uv_proto: np.ndarray,
    rec_nrm_proto: np.ndarray,
    tris_o_proto: np.ndarray,
    c_pos_al: np.ndarray,
    c_uv_al: np.ndarray,
    c_nrm_al: np.ndarray,
    A_f32: np.ndarray,
    t_f32: np.ndarray,
    flip_w: int,
    sc: float,
    max_allow_mm: float,
    allow_geom_only: bool,
    is_tiling_mat: bool = False,
    proto_quant_tol_mm: float = 0.0,
    t_qstep_local: float = 0.0,
):
    """
    Closed-loop quantization & verification of `OP5D` instance transform `(A, t)` and `M_uv`.
    Tries compact Smallest-Three Quaternion Similarity (`7-11 B`) before falling back to `3x3 float32`.
    """
    A64 = A_f32.astype(np.float64)
    t32 = (np.round(t_f32.astype(np.float64) / t_qstep_local) * t_qstep_local).astype(np.float32) if t_qstep_local > 0.0 else t_f32.astype(np.float32)
    ata = A64 @ A64.T
    s_est = math.sqrt(max(float(np.trace(ata)) / 3.0, 1e-18))

    is_sim = 0
    is_unit_s = 0
    q_hdr = 0
    q_123 = None
    s_f32 = np.float32(s_est)
    A_rec = A_f32

    if s_est > 1e-6 and float(np.abs(ata / (s_est * s_est) - np.eye(3)).max()) < 0.015:
        U, _, Vt = np.linalg.svd(A64 / s_est)
        R_ortho = U @ Vt
        hdr_cand, q123_cand = quat_smallest3_encode_one(R_ortho)
        R_dec = quat_smallest3_decode(np.array([hdr_cand], dtype=np.uint8), q123_cand[None, :])[0]
        if abs(s_est - 1.0) <= 2e-4:
            A_cand = R_dec
            unit_cand = 1
        else:
            A_cand = (R_dec * s_f32).astype(np.float32)
            unit_cand = 0
        err_sim_mm = float(np.linalg.norm(c_pos_al - (rec_pos_proto @ A_cand + t32), axis=1).max()) * sc * 1000.0
        if err_sim_mm <= (max_allow_mm + proto_quant_tol_mm) * 1.05:
            is_sim = 1
            is_unit_s = unit_cand
            q_hdr = hdr_cand
            q_123 = q123_cand
            A_rec = A_cand

    if not is_sim:
        err_aff_mm = float(np.linalg.norm(c_pos_al - (rec_pos_proto @ A_rec + t32), axis=1).max()) * sc * 1000.0
        if err_aff_mm > (max_allow_mm + proto_quant_tol_mm) * 1.05:
            return None

    rec_pos_inst = (rec_pos_proto @ A_rec + t32).astype(np.float32)
    tris_final = tris_o_proto[:, [0, 2, 1]].copy() if flip_w == 1 else tris_o_proto.copy()

    c_uv_al = _wrap_tiling_uv_islands(c_uv_al, tris_o_proto, is_tiling_mat)
    # Check UV identity -> UV translation -> 2D affine -> GeomTwin
    uv_mode = -1
    uv_tr = None
    M_uv_f32 = None
    rec_uv_inst = None

    if float(np.abs(c_uv_al - rec_uv_proto).max()) <= 8e-4:
        uv_mode = 0
        rec_uv_inst = rec_uv_proto.copy()
    else:
        tr_cand = (c_uv_al - rec_uv_proto).mean(axis=0).astype(np.float32)
        if float(np.abs(c_uv_al - (rec_uv_proto + tr_cand)).max()) <= 8e-4:
            uv_mode = 1
            uv_tr = tr_cand
            rec_uv_inst = (rec_uv_proto + tr_cand).astype(np.float32)
        else:
            Vs = len(c_uv_al)
            P_uv1 = np.hstack([rec_uv_proto.astype(np.float64), np.ones((Vs, 1), dtype=np.float64)])
            M_uv64, _, _, _ = np.linalg.lstsq(P_uv1, c_uv_al.astype(np.float64), rcond=None)
            M_cand = M_uv64.astype(np.float32)
            uv_pred = (rec_uv_proto @ M_cand[:2] + M_cand[2]).astype(np.float32)
            if float(np.abs(c_uv_al - uv_pred).max()) <= 8e-4:
                uv_mode = 2
                M_uv_f32 = M_cand
                rec_uv_inst = uv_pred

    if uv_mode < 0 and not allow_geom_only:
        return None

    nrm_reuse = 0
    det_a = float(np.linalg.det(A_rec.astype(np.float64)))
    if abs(det_a) > 1e-8:
        invT = np.linalg.inv(A_rec.astype(np.float64)).T.astype(np.float32)
        if bool(flip_w) != (det_a < 0.0):
            invT = -invT
        cand_n = rec_nrm_proto @ invT
        cand_n /= np.maximum(np.linalg.norm(cand_n, axis=1, keepdims=True), 1e-7)
        deg_p = np.degrees(np.arccos(np.clip((cand_n * c_nrm_al).sum(axis=1), -1.0, 1.0)))
        if float(deg_p.mean()) <= 1.25 and float(np.percentile(deg_p, 98.0)) <= 3.5:
            nrm_reuse = 1

    # Small shells (< 12 tris) only win RDO when normals are ALSO reused!
    if not allow_geom_only and nrm_reuse == 0:
        return None

    if uv_mode >= 0:
        ifl = (is_sim & 1) | ((is_unit_s & 1) << 1) | ((uv_mode & 3) << 2)
        return {
            "op": OP_DEDUP_FULL,
            "ifl": ifl,
            "flip_w": flip_w,
            "nrm_reuse": nrm_reuse,
            "A": A_rec,
            "t": t32,
            "q_hdr": q_hdr,
            "q_123": q_123,
            "s_f32": s_f32,
            "uv_tr": uv_tr,
            "M_uv": M_uv_f32,
            "rec_pos": rec_pos_inst,
            "rec_uv": rec_uv_inst,
            "c_nrm_al": c_nrm_al,
            "tris_final": tris_final,
            "tris_sched": tris_o_proto,
        }

    ifl = (is_sim & 1) | ((is_unit_s & 1) << 1)
    return {
        "op": OP_DEDUP_GEOM,
        "ifl": ifl,
        "flip_w": flip_w,
        "nrm_reuse": nrm_reuse,
        "A": A_rec,
        "t": t32,
        "q_hdr": q_hdr,
        "q_123": q_123,
        "s_f32": s_f32,
        "rec_pos": rec_pos_inst,
        "c_uv_al": c_uv_al.astype(np.float32),
        "c_nrm_al": c_nrm_al,
        "tris_final": tris_final,
        "tris_sched": tris_o_proto,
    }


def try_fit_op5d_direct_fast(
    u_pos: np.ndarray,
    u_uv: np.ndarray,
    u_nrm: np.ndarray,
    sc: float,
    direct_protos: list,
    allow_geom_only: bool,
    is_tiling_mat: bool = False,
    base_tol_mm: float = 0.52,
    t_qstep_local: float = 0.0,
):
    if not direct_protos:
        return None
    obj_diag_mm = max(float(np.linalg.norm(u_pos.max(0) - u_pos.min(0))) * sc * 1000.0, 1e-4)
    max_allow_mm = min(base_tol_mm, (0.012 if base_tol_mm > 1.5 else 0.0055) * obj_diag_mm)

    for p in direct_protos:
        vo = p["v_order"]
        c_pos_o = u_pos[vo]
        M34 = p["pinv_raw_pos"] @ c_pos_o
        A_f32 = M34[:3].astype(np.float32)
        t_f32 = M34[3].astype(np.float32)
        pred_raw = p["raw_pos"] @ A_f32 + t_f32
        err_mm = float(np.linalg.norm(c_pos_o - pred_raw, axis=1).max()) * sc * 1000.0
        if err_mm > max_allow_mm:
            continue
        q_tol_mm = float(p.get("quant_tol_mm", 0.0))
        res = _quantize_and_verify_dedup_transform(
            p["rec_pos"], p["rec_uv"], p["rec_nrm"], p["tris_o"],
            c_pos_o.astype(np.float32), u_uv[vo].astype(np.float32), u_nrm[vo].astype(np.float32),
            A_f32, t_f32, 0, sc, max_allow_mm, allow_geom_only=allow_geom_only,
            is_tiling_mat=is_tiling_mat, proto_quant_tol_mm=q_tol_mm, t_qstep_local=t_qstep_local,
        )
        if res is not None:
            res["proto_id"] = p["sub_id"]
            res["proto_ref"] = p
            res["source_order"] = vo
            return res
    return None


def try_fit_op5d_perm_invariant(
    c_w_pos: np.ndarray,
    c_pos: np.ndarray,
    c_uv: np.ndarray,
    c_nrm: np.ndarray,
    c_idx: np.ndarray,
    c_inv_w: np.ndarray,
    Z_c: np.ndarray,
    std_c: np.ndarray,
    frames_c: list,
    rad_q8_c: np.ndarray,
    sc: float,
    protos_in_bucket: list,
    is_tiling_mat: bool = False,
    base_tol_mm: float = 0.52,
    t_qstep_local: float = 0.0,
):
    Vw = len(c_w_pos)
    Vs = len(c_pos)
    T = len(c_idx)
    if not protos_in_bucket or Vw < 6 or T < 8 or Vw >= (1 << 20):
        return None

    obj_diag_mm = max(float(np.linalg.norm(c_w_pos.max(0) - c_w_pos.min(0))) * sc * 1000.0, 1e-4)
    max_allow_mm = min(base_tol_mm, (0.012 if base_tol_mm > 1.5 else 0.0055) * obj_diag_mm)
    r_c = std_c / max(std_c[2], 1e-12)
    c_idx_w = c_inv_w[c_idx]

    for p in protos_in_bucket:
        if Vs != p["Vs"]:
            continue
        r_p = p["std"] / max(p["std"][2], 1e-12)
        if float(np.abs(r_c - r_p).max()) > 0.08:
            continue
        if float(np.abs(rad_q8_c - p["rad_q8"]).max()) > 0.14:
            continue

        best_err_mm = 1e9
        best_perm = None
        best_A = None
        best_t = None
        for V_c in frames_c:
            Z_c_norm = (Z_c @ V_c) / np.maximum(std_c, 1e-9)
            for sg in SIGNS_8:
                dists, perm = p["tree"].query(Z_c_norm * sg[None, :], k=1)
                if float(dists.max()) > 0.16 or len(np.unique(perm)) != Vw:
                    continue
                P_w_al = p["raw_w_pos"][perm]
                P1 = np.hstack([P_w_al, np.ones((Vw, 1), dtype=np.float64)])
                M34, _, _, _ = np.linalg.lstsq(P1, c_w_pos, rcond=None)
                A_f32 = M34[:3].astype(np.float32)
                t_f32 = M34[3].astype(np.float32)
                pred_w = P_w_al.astype(np.float32) @ A_f32 + t_f32
                err_mm = float(np.linalg.norm(c_w_pos - pred_w, axis=1).max()) * sc * 1000.0
                if err_mm < best_err_mm:
                    best_err_mm = err_mm
                    best_perm = perm
                    best_A = A_f32
                    best_t = t_f32
                    if err_mm <= max_allow_mm * 0.45:
                        break
            if best_err_mm <= max_allow_mm * 0.45:
                break

        if best_err_mm > max_allow_mm or best_perm is None:
            continue

        cw_in_p = best_perm[c_idx_w]
        cw_sorted = np.sort(cw_in_p, axis=1)
        c_keys = (cw_sorted[:, 0].astype(np.uint64) << 40) | (cw_sorted[:, 1].astype(np.uint64) << 20) | cw_sorted[:, 2].astype(np.uint64)
        c_keys_sorted = np.sort(c_keys)
        if not np.array_equal(c_keys_sorted, p["tri_keys_canon"]):
            continue

        c_sort_ord = np.argsort(c_keys)
        p_rank = np.searchsorted(c_keys_sorted, p["tri_keys_raw"])
        c_tri_for_p = c_sort_ord[p_rank]

        p_tw = p["tris_w"]
        c_tw_m = cw_in_p[c_tri_for_p]
        c_ts_m = c_idx[c_tri_for_p]

        m00, m01, m02 = p_tw[:, 0] == c_tw_m[:, 0], p_tw[:, 0] == c_tw_m[:, 1], p_tw[:, 0] == c_tw_m[:, 2]
        if not np.all(m00 | m01 | m02):
            continue
        idx0 = np.where(m00, 0, np.where(m01, 1, 2))

        m10, m11, m12 = p_tw[:, 1] == c_tw_m[:, 0], p_tw[:, 1] == c_tw_m[:, 1], p_tw[:, 1] == c_tw_m[:, 2]
        if not np.all(m10 | m11 | m12):
            continue
        idx1 = np.where(m10, 0, np.where(m11, 1, 2))
        idx2 = 3 - idx0 - idx1
        if np.any((idx0 == idx1) | (idx2 < 0) | (idx2 > 2)):
            continue

        parity = (idx1 - idx0) % 3
        if np.all(parity == 1):
            flip_w = 0
        elif np.all(parity == 2):
            flip_w = 1
        else:
            continue

        rows_t = np.arange(T)
        c_aligned_corners = np.stack([c_ts_m[rows_t, idx0], c_ts_m[rows_t, idx1], c_ts_m[rows_t, idx2]], axis=1)

        c_for_p = np.full(Vs, -1, dtype=np.int32)
        c_for_p[p["tris_o"].ravel()] = c_aligned_corners.ravel()
        if np.any(c_for_p < 0) or len(np.unique(c_for_p)) != Vs:
            continue
        if not np.array_equal(c_for_p[p["tris_o"]], c_aligned_corners):
            continue

        res = _quantize_and_verify_dedup_transform(
            p["rec_pos"], p["rec_uv"], p["rec_nrm"], p["tris_o"],
            c_pos[c_for_p].astype(np.float32), c_uv[c_for_p].astype(np.float32), c_nrm[c_for_p].astype(np.float32),
            best_A, best_t, flip_w, sc, max_allow_mm, allow_geom_only=(T >= 28),
            is_tiling_mat=is_tiling_mat, proto_quant_tol_mm=float(p.get("quant_tol_mm", 0.0)), t_qstep_local=t_qstep_local,
        )
        if res is not None:
            res["proto_id"] = p["sub_id"]
            res["proto_ref"] = p
            res["source_order"] = c_for_p
            return res
    return None




def try_fit_op5d_instance(
    c_w_pos: np.ndarray,
    c_pos: np.ndarray,
    c_uv: np.ndarray,
    c_nrm: np.ndarray,
    c_idx: np.ndarray,
    c_inv_w: np.ndarray,
    sc: float,
    protos_in_bucket: list,
    is_tiling_mat: bool = False,
    base_tol_mm: float = 0.52,
    t_qstep_local: float = 0.0,
):
    _, Z_c, std_c, frames_c, rad_q8_c = canonical_pca_frames_and_radial_sig(c_w_pos)
    return try_fit_op5d_perm_invariant(
        c_w_pos, c_pos, c_uv, c_nrm, c_idx, c_inv_w,
        Z_c, std_c, frames_c, rad_q8_c, sc, protos_in_bucket,
    )


def try_fit_op5l_lathe(w_pos_f64: np.ndarray, step_local: float, sc: float):
    Vw = len(w_pos_f64)
    if Vw < 24 or Vw > 6000:
        return None
    c = w_pos_f64.mean(axis=0)
    Z = w_pos_f64 - c
    eigvals, eigvecs = np.linalg.eigh((Z.T @ Z) / Vw)
    obj_diag_mm = max(float(np.linalg.norm(w_pos_f64.max(0) - w_pos_f64.min(0))) * sc * 1000.0, 1e-4)
    tol_mm = min(0.32, 0.0025 * obj_diag_mm)
    max_allow_mm = min(0.55, 0.004 * obj_diag_mm)
    tol_loc = tol_mm / max(sc * 1000.0, 1e-6)

    for ax_i, o1, o2 in [(2, 0, 1), (0, 1, 2)]:
        e1, e2 = max(eigvals[o1], 1e-18), max(eigvals[o2], 1e-18)
        if abs(e1 - e2) / max(e1, e2) > 0.06:
            continue
        u_ax = eigvecs[:, ax_i].copy()
        u_x = eigvecs[:, o1].copy()
        u_y = np.cross(u_ax, u_x)
        u_y /= max(np.linalg.norm(u_y), 1e-12)
        u_x = np.cross(u_y, u_ax)
        u_x /= max(np.linalg.norm(u_x), 1e-12)

        z_c = Z @ u_ax
        x_c = Z @ u_x
        y_c = Z @ u_y

        z_ord = np.argsort(z_c)
        rings = np.split(z_ord, np.flatnonzero(np.diff(z_c[z_ord]) > tol_loc) + 1)
        K = len(rings)
        if K < 3 or K > min(255, Vw // 5):
            continue
        big = [r for r in rings if len(r) >= 6]
        if len(big) < 2:
            continue

        rg0 = max(big, key=len)
        sol, _, _, _ = np.linalg.lstsq(
            np.column_stack([2.0 * x_c[rg0], 2.0 * y_c[rg0], np.ones(len(rg0))]),
            x_c[rg0] ** 2 + y_c[rg0] ** 2,
            rcond=None,
        )
        cx2, cy2 = float(sol[0]), float(sol[1])

        origin_f32 = (c + cx2 * u_x + cy2 * u_y).astype(np.float32)
        u_ax_f32 = u_ax.astype(np.float32)
        u_ax_f32 /= max(float(np.linalg.norm(u_ax_f32)), 1e-8)
        u_x_f32 = (u_x - u_ax_f32 * float(np.dot(u_x, u_ax_f32))).astype(np.float32)
        u_x_f32 /= max(float(np.linalg.norm(u_x_f32)), 1e-8)
        u_y_f32 = np.cross(u_ax_f32, u_x_f32)

        rel = w_pos_f64 - origin_f32.astype(np.float64)
        zf = rel @ u_ax_f32.astype(np.float64)
        xf = rel @ u_x_f32.astype(np.float64)
        yf = rel @ u_y_f32.astype(np.float64)
        rf = np.hypot(xf, yf)

        zq = np.empty(K, dtype=np.int32)
        rq = np.empty(K, dtype=np.int32)
        ring_of_w = np.empty(Vw, dtype=np.int32)
        for ki, rg in enumerate(rings):
            zq[ki] = int(round(float(zf[rg].mean()) / step_local))
            rq[ki] = int(round(float(rf[rg].mean()) / step_local))
            ring_of_w[rg] = ki

        ang = np.arctan2(yf, xf)
        ang_q = np.round(ang * (8192.0 / (2.0 * math.pi))).astype(np.int32) & 8191

        th_rec = ang_q.astype(np.float32) * np.float32(2.0 * math.pi / 8192.0)
        z_rec = zq[ring_of_w].astype(np.float32) * np.float32(step_local)
        r_rec = rq[ring_of_w].astype(np.float32) * np.float32(step_local)
        rec_w = (
            origin_f32[None, :]
            + z_rec[:, None] * u_ax_f32[None, :]
            + (r_rec * np.cos(th_rec))[:, None] * u_x_f32[None, :]
            + (r_rec * np.sin(th_rec))[:, None] * u_y_f32[None, :]
        )
        max_err_mm = float(np.linalg.norm(w_pos_f64 - rec_w, axis=1).max()) * sc * 1000.0
        if max_err_mm <= max_allow_mm:
            raw_dang = np.diff(ang_q)
            wrapped_dang = ((raw_dang + 4096) & 8191) - 4096
            return {
                "frame9": np.concatenate([origin_f32, u_ax_f32, u_x_f32]).astype(np.float32),
                "K": K,
                "dz_k": np.concatenate([[zq[0]], np.diff(zq)]).astype(np.int32),
                "dr_k": np.concatenate([[rq[0]], np.diff(rq)]).astype(np.int32),
                "d_ring": np.concatenate([[ring_of_w[0]], np.diff(ring_of_w)]).astype(np.int32),
                "d_ang": np.concatenate([[ang_q[0]], wrapped_dang]).astype(np.int32),
                "rec_w_pos": rec_w.astype(np.float32),
            }
    return None


def try_fit_op5x_extrude(w_pos_f64: np.ndarray, step_local: float, sc: float):
    Vw = len(w_pos_f64)
    if Vw < 20 or Vw > 5000:
        return None
    c = w_pos_f64.mean(axis=0)
    Z = w_pos_f64 - c
    _, eigvecs = np.linalg.eigh((Z.T @ Z) / Vw)
    obj_diag_mm = max(float(np.linalg.norm(w_pos_f64.max(0) - w_pos_f64.min(0))) * sc * 1000.0, 1e-4)
    tol_mm = min(0.32, 0.0025 * obj_diag_mm)
    max_allow_mm = min(0.55, 0.004 * obj_diag_mm)
    tol_loc = tol_mm / max(sc * 1000.0, 1e-6)

    for ax_i, o1, o2 in [(2, 0, 1), (0, 1, 2), (1, 0, 2)]:
        u_ax = eigvecs[:, ax_i].copy()
        u_x = eigvecs[:, o1].copy()
        u_y = np.cross(u_ax, u_x)
        u_y /= max(np.linalg.norm(u_y), 1e-12)
        u_x = np.cross(u_y, u_ax)
        u_x /= max(np.linalg.norm(u_x), 1e-12)

        origin_f32 = c.astype(np.float32)
        u_ax_f32 = u_ax.astype(np.float32); u_ax_f32 /= max(float(np.linalg.norm(u_ax_f32)), 1e-8)
        u_x_f32 = (u_x - u_ax_f32 * float(np.dot(u_x, u_ax_f32))).astype(np.float32)
        u_x_f32 /= max(float(np.linalg.norm(u_x_f32)), 1e-8)
        u_y_f32 = np.cross(u_ax_f32, u_x_f32)

        rel = w_pos_f64 - origin_f32.astype(np.float64)
        sf = rel @ u_ax_f32.astype(np.float64)
        xf = rel @ u_x_f32.astype(np.float64)
        yf = rel @ u_y_f32.astype(np.float64)

        q_xy = np.ascontiguousarray(np.round(np.column_stack([xf, yf]) / max(tol_loc, 1e-9)).astype(np.int64))
        _, p_first, inv_p_raw = np.unique(q_xy.view(np.dtype((np.void, 16))).ravel(), return_index=True, return_inverse=True)
        M = len(p_first)
        if M > Vw // 2:
            continue

        q_s = np.round(sf / max(tol_loc, 1e-9)).astype(np.int64)
        _, s_first, inv_s_raw = np.unique(q_s, return_index=True, return_inverse=True)
        K = len(s_first)
        if (2 * M + K) > int(Vw * 0.85):
            continue

        p_chron = np.argsort(p_first)
        p_remap = np.empty(M, dtype=np.int32); p_remap[p_chron] = np.arange(M, dtype=np.int32)
        prof_of_w = p_remap[inv_p_raw]

        s_chron = np.argsort(s_first)
        s_remap = np.empty(K, dtype=np.int32); s_remap[s_chron] = np.arange(K, dtype=np.int32)
        stat_of_w = s_remap[inv_s_raw]

        cnt_p = np.bincount(prof_of_w, minlength=M)
        px_mean = np.bincount(prof_of_w, weights=xf, minlength=M) / cnt_p
        py_mean = np.bincount(prof_of_w, weights=yf, minlength=M) / cnt_p
        cnt_s = np.bincount(stat_of_w, minlength=K)
        s_mean = np.bincount(stat_of_w, weights=sf, minlength=K) / cnt_s

        pxq = np.round(px_mean / step_local).astype(np.int32)
        pyq = np.round(py_mean / step_local).astype(np.int32)
        sq = np.round(s_mean / step_local).astype(np.int32)

        rec_w = (
            origin_f32[None, :]
            + (sq[stat_of_w].astype(np.float32) * np.float32(step_local))[:, None] * u_ax_f32[None, :]
            + (pxq[prof_of_w].astype(np.float32) * np.float32(step_local))[:, None] * u_x_f32[None, :]
            + (pyq[prof_of_w].astype(np.float32) * np.float32(step_local))[:, None] * u_y_f32[None, :]
        )
        max_err_mm = float(np.linalg.norm(w_pos_f64 - rec_w, axis=1).max()) * sc * 1000.0
        if max_err_mm <= max_allow_mm:
            return {
                "frame9": np.concatenate([origin_f32, u_ax_f32, u_x_f32]).astype(np.float32),
                "K": K,
                "M": M,
                "ds_k": np.concatenate([[sq[0]], np.diff(sq)]).astype(np.int32),
                "dpx_m": np.concatenate([[pxq[0]], np.diff(pxq)]).astype(np.int32),
                "dpy_m": np.concatenate([[pyq[0]], np.diff(pyq)]).astype(np.int32),
                "d_stat": np.concatenate([[stat_of_w[0]], np.diff(stat_of_w)]).astype(np.int32),
                "d_prof": np.concatenate([[prof_of_w[0]], np.diff(prof_of_w)]).astype(np.int32),
                "rec_w_pos": rec_w.astype(np.float32),
            }
    return None


def _build_vgcl_lod2_root_manifest(
    scene: UniversalGltfScene,
    mesh_scale: np.ndarray,
    use_c: bool = True,
) -> Tuple[bytes, dict]:
    """
    `1.2` Virtual-Geometry Spatial Cluster & `LOD2` Root-Page Manifest (`VGCL`):
    Assigns deterministic `LOD2` coarse root-page policy per mesh so downstream `OegPackV7`
    streaming pools (`EEngine` `auto` 128 MiB limit) pin `<= 18` `256 KiB` root pages (`<= 4.50 MiB` VRAM!)
    on Frame 0 instead of pinning `49.75 MiB` of full `LOD0`, while background Worker streams `LOD0` clusters.
    """
    n_meshes = len(scene.gltf["meshes"])
    lod2_modes = np.zeros(n_meshes, dtype=np.uint8)
    grid_divs = np.zeros(n_meshes, dtype=np.uint8)
    cluster_cnts = np.zeros(n_meshes, dtype=np.int32)
    spheres = np.zeros((n_meshes, 4), dtype=np.float32)

    mesh_world_diags = np.zeros(n_meshes, dtype=np.float64)
    mesh_tris = np.zeros(n_meshes, dtype=np.int32)
    for mi in range(n_meshes):
        pos, _, _, idx = scene.read_primitive_arrays(mi)
        mesh_tris[mi] = len(idx)
        cluster_cnts[mi] = max(1, (len(idx) + 127) // 128) if len(idx) > 0 else 0
        if len(pos) > 0:
            pmin = pos.min(axis=0)
            pmax = pos.max(axis=0)
            cent = 0.5 * (pmin + pmax)
            rad = 0.5 * float(np.linalg.norm(pmax - pmin))
            spheres[mi, :3] = cent.astype(np.float32)
            spheres[mi, 3] = np.float32(rad * float(mesh_scale[mi]))
            mesh_world_diags[mi] = 2.0 * rad * float(mesh_scale[mi])

    scene_max_diag = float(mesh_world_diags.max()) if n_meshes > 0 else 1.0
    cull_thresh = 0.0035 * scene_max_diag if n_meshes > 32 else 0.0

    # Budget target: <= 145,000 LOD2 root unique tris (~1,150 root meshlets -> ~16-17 OegPackV7 256KiB pages <= 4.25 MiB!)
    TARGET_ROOT_TRIS = 140000
    cand_root_tris = 0
    for mi in range(n_meshes):
        T = int(mesh_tris[mi])
        if T == 0 or (mesh_world_diags[mi] < cull_thresh and T < 2048):
            lod2_modes[mi] = 0  # Small detail prop: streamed on demand, 0 frame-0 root tris
            grid_divs[mi] = 0
        elif T <= 96:
            lod2_modes[mi] = 1  # Already coarse low-poly proxy
            grid_divs[mi] = 0
            cand_root_tris += T
        else:
            lod2_modes[mi] = 2  # C99 O(T) integer spatial-grid root collapse
            # Target ~10%-14% root proxy density
            target_t = max(32, int(T * 0.11))
            gdiv = int(np.clip(round(math.sqrt(target_t * 0.65)), 6, 48))
            grid_divs[mi] = gdiv
            cand_root_tris += min(T, gdiv * gdiv * 2)

    if cand_root_tris > TARGET_ROOT_TRIS:
        scale_f = math.sqrt(TARGET_ROOT_TRIS / float(cand_root_tris))
        cand_root_tris = 0
        for mi in range(n_meshes):
            if lod2_modes[mi] == 1:
                cand_root_tris += int(mesh_tris[mi])
            elif lod2_modes[mi] == 2:
                gdiv = max(4, int(round(grid_divs[mi] * scale_f)))
                grid_divs[mi] = gdiv
                cand_root_tris += min(int(mesh_tris[mi]), gdiv * gdiv * 2)

    detail_tris = int(mesh_tris.sum())
    # Each 256 KiB OegPackV7 page holds ~185 meshlets (~9,200-11,000 tris)
    root_pages = max(1, int(math.ceil(cand_root_tris / 9200.0)))
    detail_pages = max(1, int(math.ceil(detail_tris / 8900.0)))

    raw = (
        b"VGCL"
        + struct.pack("<IIIIII", 1, n_meshes, root_pages, detail_pages, cand_root_tris, detail_tris)
        + lod2_modes.tobytes()
        + grid_divs.tobytes()
        + pack_zigzag_stream(cluster_cnts, use_c=use_c)
        + pack_f32_byteshuffle(spheres.ravel())
    )
    z_vgcl = zstd.ZstdCompressor(level=22).compress(raw)
    info = {
        "lod2_root_oegpack_pages": root_pages,
        "lod2_root_vram_mib": round(root_pages * 0.25, 3),
        "lod0_detail_oegpack_pages": detail_pages,
        "lod2_root_triangles": cand_root_tris,
        "lod0_detail_triangles": detail_tris,
    }
    return z_vgcl, info


def compile_geometry_pak(
    scene: UniversalGltfScene,
    tiling_stems: Optional[set] = None,
    use_c: bool = True,
    tangent_policy: str = "mikk_canonical",
) -> Tuple[bytes, dict, dict]:
    """
    Compiles all 3D meshes and scene-graph nodes of `scene` into an `OP5PAK01` (`GEOM554`) binary blob.
    Returns `(pak_bytes, compile_info, decoded_scene_dict)`.
    """
    if tangent_policy not in {"mikk_canonical", "authored_vat1"}:
        raise ValueError(f"Unknown tangent policy: {tangent_policy}")
    preserve_authored_tangent = tangent_policy == "authored_vat1"
    t0 = time.time()
    gltf = scene.gltf
    texture_payloads = {}
    op5n_zst = encode_op5n_scene_graph(scene, tiling_stems, texture_payloads)

    n_meshes = len(gltf["meshes"])
    n_mats = len(gltf.get("materials", []))
    mats_desc = [scene.extract_material_descriptor(mi, tiling_stems, include_ext_payloads=False) for mi in range(n_mats)]
    mesh_is_tiling = np.zeros(max(1, n_meshes), dtype=bool)
    for mi, mesh in enumerate(gltf["meshes"]):
        mat_i = mesh["primitives"][0].get("material", -1)
        if mat_i >= 0:
            mesh_is_tiling[mi] = mats_desc[mat_i]["is_tiling"]

    mesh_scale = np.ones(max(1, n_meshes), dtype=np.float64)
    mesh_inst_cnt = np.zeros(max(1, n_meshes), dtype=np.int32)
    for ni, nd in enumerate(gltf["nodes"]):
        if "mesh" in nd:
            W = scene.world_mat(ni)
            s = max(np.linalg.norm(W[:3, 0]), np.linalg.norm(W[:3, 1]), np.linalg.norm(W[:3, 2]), 1e-4)
            mi = int(nd["mesh"])
            mesh_scale[mi] = s if mesh_inst_cnt[mi] == 0 else max(mesh_scale[mi], s)
            mesh_inst_cnt[mi] += 1

    # Compute scale-invariant physical world unit (protects miniature models like ToyCar 0.06m while eliminating micron noise on real scenes!)
    world_spans = []
    total_scene_verts = 0
    for mi in range(n_meshes):
        p_m, _, _, _ = scene.read_primitive_arrays(mi)
        total_scene_verts += len(p_m)
        if len(p_m) > 0:
            world_spans.append(float((p_m.max(0) - p_m.min(0)).max()) * float(mesh_scale[mi]))
    p90_world_span = float(np.percentile(world_spans, 90.0)) if world_spans else 1.0
    scene_meter = 1.0 if p90_world_span >= 0.20 else max(p90_world_span / 0.20, 1e-4)

    mesh_sub_counts = np.zeros(n_meshes, dtype=np.int32)
    sub_ops, sub_vs_list, sub_t_list, sub_step_list = [], [], [], []
    sub_pmin_list, sub_uvmin_list, sub_nrm_q_flags = [], [], []
    all_opcodes, all_idx_tags, all_idx_esc, all_seam_bits, all_seam_wref = [], [], [], [], []
    all_dp_x, all_dp_y, all_dp_z = [], [], []
    lathe_frames, lathe_K_list, lathe_dz, lathe_dr, lathe_dring, lathe_dang = [], [], [], [], [], []
    extr_frames, extr_KM_list, extr_ds, extr_dpx, extr_dpy, extr_dstat, extr_dprof = [], [], [], [], [], [], []

    ded_proto_ids, ded_iflags_list, ded_ts_list = [], [], []
    sim_hdrs_list, sim_q0_list, sim_q1_list, sim_q2_list, sim_scales_list = [], [], [], [], []
    aff_As_list, uv_trs_list, uv_fulls_list = [], [], []

    all_uv_same_bits, all_duv_u, all_duv_v = [], [], []
    all_nrm_wsame_bits, all_nrm_gok_bits, all_doct_u, all_doct_v = [], [], [], []

    direct_protos = {}
    perm_protos = {}
    op_stats = {
        OP_STRIP84: {"subs": 0, "tris": 0, "verts": 0},
        OP_CAD_LATHE: {"subs": 0, "tris": 0, "verts": 0},
        OP_CAD_EXTRUDE: {"subs": 0, "tris": 0, "verts": 0},
        OP_DEDUP_FULL: {"subs": 0, "tris": 0, "verts": 0},
        OP_DEDUP_GEOM: {"subs": 0, "tris": 0, "verts": 0},
    }
    sub_global_id = 0
    jac3d_wins = 0

    def _encode_uv_g554(
        rec_pos_loc: np.ndarray,
        uv_arr: np.ndarray,
        tris_sched: np.ndarray,
        is_new_w: np.ndarray,
        first_s_of_w: np.ndarray,
        w_of_s: np.ndarray,
        is_tiling_mat: bool,
    ):
        nonlocal jac3d_wins
        Vs_loc = len(uv_arr)
        T_loc = len(tris_sched)
        uv_work = _wrap_tiling_uv_islands(uv_arr, tris_sched, is_tiling_mat)

        uv_min = uv_work.min(axis=0).astype(np.float32) if Vs_loc > 0 else np.zeros(2, dtype=np.float32)
        uv_shift = mesh_uv_shift
        q_scale = float(1 << uv_shift)
        inv_scale = np.float32(1.0 / q_scale)
        quantized = np.round((uv_work - uv_min) * q_scale)
        if not np.isfinite(quantized).all() or np.any(quantized >= 2**31):
            raise ValueError("UV range exceeds GEOM554 signed coordinate representation")
        uvq = quantized.astype(np.int32)

        n_dup = int((~is_new_w).sum())
        same_ref = np.full(Vs_loc, -1, dtype=np.int32)
        if n_dup > 0:
            dup_idx = np.flatnonzero(~is_new_w)
            v_refs = first_s_of_w[w_of_s[dup_idx]]
            sb = (uvq[dup_idx, 0] == uvq[v_refs, 0]) & (uvq[dup_idx, 1] == uvq[v_refs, 1])
            same_idx = dup_idx[sb]
            if len(same_idx) > 0:
                same_ref[same_idx] = first_s_of_w[w_of_s[same_idx]]
        else:
            sb = np.zeros(0, dtype=bool)

        duv_m = encode_para_masked(uvq, tris_sched, same_ref, use_c=use_c)
        cost_m = float(np.sum(np.log2(1.0 + np.abs(duv_m)))) + n_dup * 1.0

        uv_flag = ({10: 0, 11: 1, 12: 2, 14: 3}[uv_shift]) << 3
        if total_scene_verts < 500_000 and Vs_loc >= 16 and T_loc >= 8:
            duv_j = encode_uv_jacobian3d(rec_pos_loc, uvq, tris_sched, use_c=use_c)
            cost_j = float(np.sum(np.log2(1.0 + np.abs(duv_j))))
            if cost_j < cost_m * 0.992:
                jac3d_wins += 1
                rec_uv = uv_min + uvq.astype(np.float32) * inv_scale
                return uv_min, np.zeros(0, dtype=bool), duv_j[:, 0], duv_j[:, 1], rec_uv, uv_flag | G554_FLAG_JACOBIAN3D_UV

        rec_uv = uv_min + uvq.astype(np.float32) * inv_scale
        return uv_min, sb, duv_m[:, 0], duv_m[:, 1], rec_uv, uv_flag

    def _encode_nrm_g554(
        rec_pos_s: np.ndarray,
        tris_final: np.ndarray,
        gt_nrm_s: np.ndarray,
        is_new_w: np.ndarray,
        first_s_of_w: np.ndarray,
        w_of_s: np.ndarray,
        nrm_q: int = 63,
    ):
        Vs_loc = len(rec_pos_s)
        sn = compute_split_unit_normals(rec_pos_s, tris_final)
        n_dup = int((~is_new_w).sum())
        Q = int(nrm_q)
        M = 2 * Q + 1

        deg_geom_all = np.degrees(np.arccos(np.clip((sn * gt_nrm_s).sum(axis=1), -1.0, 1.0)))
        nrm_tol_deg = 0.55 if total_scene_verts < 500_000 else (3.40 if Q == 15 else (2.35 if Q == 31 else 1.50))

        rec_first_nrm = sn[first_s_of_w].copy()
        bad_first = deg_geom_all[first_s_of_w] > nrm_tol_deg
        if np.any(bad_first):
            fi_bad = first_s_of_w[bad_first]
            q_gt_f = oct_encode(gt_nrm_s[fi_bad], Q=Q).astype(np.int16)
            rec_first_nrm[bad_first] = oct_decode(q_gt_f, Q=Q)

        wsame_full = np.zeros(Vs_loc, dtype=bool)
        if n_dup > 0:
            dup_idx = np.flatnonzero(~is_new_w)
            w_idx_dup = w_of_s[dup_idx]
            deg_weld = np.degrees(np.arccos(np.clip((gt_nrm_s[dup_idx] * rec_first_nrm[w_idx_dup]).sum(axis=1), -1.0, 1.0)))
            wb = deg_weld <= nrm_tol_deg
            wsame_full[dup_idx] = wb
        else:
            wb = np.zeros(0, dtype=bool)

        need_eval = ~wsame_full
        eval_indices = np.flatnonzero(need_eval)
        gok_sub = deg_geom_all[eval_indices] <= nrm_tol_deg
        custom_indices = eval_indices[~gok_sub]
        custom_mask = np.zeros(Vs_loc, dtype=bool)
        custom_mask[custom_indices] = True

        out_nrm = sn.copy()
        n_cust = len(custom_indices)
        if n_cust > 0:
            q_gt = oct_encode(gt_nrm_s[custom_indices], Q=Q).astype(np.int32)
            q_sn = oct_encode(sn[custom_indices], Q=Q).astype(np.int32)
            dq_sub = ((q_gt - q_sn + Q) % M) - Q
            out_nrm[custom_indices] = oct_decode(q_gt.astype(np.int16), Q=Q)

            ddqu = dq_sub[:, 0].astype(np.int8)
            ddqv = dq_sub[:, 1].astype(np.int8)
        else:
            ddqu = np.zeros(0, dtype=np.int8)
            ddqv = np.zeros(0, dtype=np.int8)

        if n_dup > 0 and np.any(wsame_full):
            ws_idx = np.flatnonzero(wsame_full)
            out_nrm[ws_idx] = out_nrm[first_s_of_w[w_of_s[ws_idx]]]
        return wb, gok_sub, ddqu, ddqv, out_nrm

    max_scene_sc = float(mesh_scale.max()) if n_meshes > 0 else 1.0
    t_qstep_local = float(np.float32((0.20e-3 * scene_meter) / max(max_scene_sc, 1e-4))) if total_scene_verts >= 500_000 else float(np.float32(1e-6))
    base_dedup_tol_mm = 1.35 if total_scene_verts >= 500_000 else 0.52

    source_orders = [[] for _ in range(n_meshes)]
    mesh_shifts = []
    for mi in range(n_meshes):
        prim = scene.read_primitive(mi)
        bindings = scene.material(prim.material).bindings.values() if prim.material >= 0 else ()
        pos_f32, gt_nrm, uv, idx = scene.read_primitive_arrays(mi)
        pos = pos_f32.astype(np.float64)
        sc = float(mesh_scale[mi])
        is_til = bool(mesh_is_tiling[mi])
        baseline_shift = 14 if total_scene_verts < 500_000 else (10 if is_til else 11)
        mesh_uv_shift = choose_uv_shift(bindings, prim.primary, baseline_shift)
        mesh_shifts.append(mesh_uv_shift)
        nrm_q_m = 127 if total_scene_verts < 500_000 else 31
        nrm_fl_bits = 0 if nrm_q_m == 127 else G554_FLAG_CAUSAL_Q63_NRM | G554_FLAG_NRM_Q31

        min_dt = 14
        mesh_tol_mm = base_dedup_tol_mm
        # Carry integer source IDs through every split and deferred cluster.
        # Applying the strip or OP5D permutation once also aligns auxiliary UVs.
        vertex_ids = np.arange(len(pos), dtype=np.intp)[:, None]
        raw_units = split_mesh_into_semantic_units(pos, vertex_ids, gt_nrm, idx, min_dedup_tris=min_dt, micro_cluster_max_tris=2048)

        # Queue allows deferring unmatched <96-tri shells to end of mesh so they coalesce in Morton order (after registering 1 prototype per shape!)
        seen_small_proto_in_mesh = {}
        deferred_unmatched = []
        unit_queue = [(u[0], u[1], u[2], u[3], u[4], False) for u in raw_units]
        emitted_in_mesh = 0
        qi = 0

        while qi < len(unit_queue) or deferred_unmatched:
            if qi >= len(unit_queue):
                if len(deferred_unmatched) > 1:
                    m_ord = np.argsort(_morton3d_codes(np.vstack([x[4] for x in deferred_unmatched])), kind="mergesort")
                    deferred_unmatched = [deferred_unmatched[i] for i in m_ord]
                cp_l, cu_l, cn_l, ct_l = [], [], [], []
                v_acc = t_acc = 0
                for (sp_p, sp_u, sp_n, sp_t, _) in deferred_unmatched:
                    if t_acc > 0 and t_acc + len(sp_t) > 2048:
                        unit_queue.append((np.vstack(cp_l), np.vstack(cu_l), np.vstack(cn_l), np.vstack(ct_l), False, True))
                        cp_l, cu_l, cn_l, ct_l = [], [], [], []
                        v_acc = t_acc = 0
                    cp_l.append(sp_p); cu_l.append(sp_u); cn_l.append(sp_n); ct_l.append(sp_t + v_acc)
                    v_acc += len(sp_p); t_acc += len(sp_t)
                if t_acc > 0:
                    unit_queue.append((np.vstack(cp_l), np.vstack(cu_l), np.vstack(cn_l), np.vstack(ct_l), False, True))
                deferred_unmatched = []

            u_pos, u_ids, u_nrm, u_idx, is_macro, is_coalesced = unit_queue[qi]
            u_uv = uv[u_ids[:, 0]]
            qi += 1
            Vs_u, T_u = len(u_pos), len(u_idx)
            u_pos_f32 = np.ascontiguousarray(u_pos, dtype=np.float32)
            _, wf_raw, inv_w_raw = np.unique(u_pos_f32.view(np.dtype((np.void, 12))).ravel(), return_index=True, return_inverse=True)
            Vw_u = len(wf_raw)

            dedup_hit = None
            idx_crc = zlib.crc32(np.ascontiguousarray(u_idx, dtype=np.int32).tobytes()) if (not is_coalesced and T_u >= min_dt) else 0
            dkey = (Vs_u, T_u, idx_crc)

            if not is_coalesced and T_u >= min_dt and dkey in direct_protos:
                dedup_hit = try_fit_op5d_direct_fast(
                    u_pos, u_uv, u_nrm, sc, direct_protos[dkey],
                    allow_geom_only=(T_u >= 28), is_tiling_mat=is_til,
                    base_tol_mm=mesh_tol_mm, t_qstep_local=t_qstep_local,
                )

            Z_c = std_c = frames_c = rad_q8_c = None
            r0 = r1 = 0
            if dedup_hit is None and not is_coalesced and T_u >= 16 and 6 <= Vw_u < (1 << 20):
                Xw_raw = u_pos[wf_raw]
                _, Z_c, std_c, frames_c, rad_q8_c = canonical_pca_frames_and_radial_sig(Xw_raw)
                r0 = int(round(std_c[0] / max(std_c[2], 1e-12) * 20.0))
                r1 = int(round(std_c[1] / max(std_c[2], 1e-12) * 20.0))
                cands = []
                for dr0 in (-1, 0, 1):
                    for dr1 in (-1, 0, 1):
                        cands.extend(perm_protos.get((Vw_u, T_u, r0 + dr0, r1 + dr1), ()))
                if cands:
                    dedup_hit = try_fit_op5d_perm_invariant(
                        Xw_raw, u_pos_f32, u_uv, u_nrm, u_idx, inv_w_raw,
                        Z_c, std_c, frames_c, rad_q8_c, sc, cands,
                        is_tiling_mat=is_til, base_tol_mm=mesh_tol_mm, t_qstep_local=t_qstep_local,
                    )

            if dedup_hit is not None and dedup_hit["op"] == OP_DEDUP_FULL:
                src = u_uv[dedup_hit["source_order"]]
                ref = _wrap_tiling_uv_islands(src, dedup_hit["tris_sched"], is_til)
                if any(texel_error(b, ref, dedup_hit["rec_uv"]) > TEXEL_RADIUS
                       for b in bindings if b.uv_set == prim.primary):
                    dedup_hit = None

            # If small shell (<96 tris) missed OP5D, keep up to 3 exemplars per (Vw,T,r0,r1) as prototypes and defer the rest to Morton coalescing!
            if dedup_hit is None and not is_coalesced and T_u < 96 and total_scene_verts >= 500_000:
                skey = (Vw_u, T_u, r0, r1)
                c_seen = seen_small_proto_in_mesh.get(skey, 0)
                if c_seen >= 3:
                    deferred_unmatched.append((u_pos, u_ids, u_nrm, u_idx, u_pos.mean(axis=0)))
                    continue
                seen_small_proto_in_mesh[skey] = c_seen + 1

            emitted_in_mesh += 1

            if dedup_hit is not None:
                source_orders[mi].append(u_ids[dedup_hit["source_order"], 0])
                op = dedup_hit["op"]
                sub_ops.append(op)
                op_stats[op]["subs"] += 1
                op_stats[op]["tris"] += T_u
                op_stats[op]["verts"] += Vs_u

                ded_proto_ids.append(dedup_hit["proto_id"])
                ifl = int(dedup_hit["ifl"])
                ded_iflags_list.append(ifl)
                ded_ts_list.append(dedup_hit["t"])

                if ifl & 1:
                    sim_hdrs_list.append(dedup_hit["q_hdr"])
                    q123 = dedup_hit["q_123"]
                    sim_q0_list.append(int(q123[0]))
                    sim_q1_list.append(int(q123[1]))
                    sim_q2_list.append(int(q123[2]))
                    if not (ifl & 2):
                        sim_scales_list.append(dedup_hit["s_f32"])
                else:
                    aff_As_list.append(dedup_hit["A"])

                nrm_reuse = dedup_hit["nrm_reuse"]
                flip_w = dedup_hit["flip_w"]
                fl_byte = ((nrm_reuse & 1) << 1) | ((flip_w & 1) << 2)
                P_ref = dedup_hit["proto_ref"]

                if op == OP_DEDUP_FULL:
                    uv_mode = (ifl >> 2) & 3
                    if uv_mode == 1:
                        uv_trs_list.append(dedup_hit["uv_tr"])
                    elif uv_mode == 2:
                        uv_fulls_list.append(dedup_hit["M_uv"])
                else:
                    uv_min, sb, du_u, du_v, _, uv_fl = _encode_uv_g554(
                        dedup_hit["rec_pos"], dedup_hit["c_uv_al"], dedup_hit["tris_sched"],
                        P_ref["is_new_w"], P_ref["first_s_of_w"], P_ref["w_of_s"], is_til,
                    )
                    sub_uvmin_list.append(uv_min)
                    if not (uv_fl & G554_FLAG_JACOBIAN3D_UV) and len(sb) > 0:
                        all_uv_same_bits.append(sb)
                    all_duv_u.append(du_u)
                    all_duv_v.append(du_v)
                    fl_byte |= uv_fl

                if nrm_reuse == 0:
                    wb, gok, dqu, dqv, _ = _encode_nrm_g554(
                        dedup_hit["rec_pos"], dedup_hit["tris_final"], dedup_hit["c_nrm_al"],
                        P_ref["is_new_w"], P_ref["first_s_of_w"], P_ref["w_of_s"], nrm_q=nrm_q_m,
                    )
                    if len(wb) > 0:
                        all_nrm_wsame_bits.append(wb)
                    all_nrm_gok_bits.append(gok)
                    if len(dqu) > 0:
                        all_doct_u.append(dqu)
                        all_doct_v.append(dqv)
                    fl_byte |= nrm_fl_bits

                sub_nrm_q_flags.append(fl_byte)
                sub_global_id += 1
                continue

            v_order, tris_o, opcodes, idx_tags, idx_esc = encode_strip84(Vs_u, u_idx, use_c=use_c)
            all_opcodes.append(opcodes)
            all_idx_tags.append(idx_tags)
            all_idx_esc.append(idx_esc)

            source_orders[mi].append(u_ids[v_order, 0])
            pos_o = u_pos[v_order]
            uv_o = u_uv[v_order]
            nrm_o = u_nrm[v_order]

            p_min = pos_o.min(axis=0).astype(np.float32) if Vs_u > 0 else np.zeros(3, dtype=np.float32)
            p_max = pos_o.max(axis=0).astype(np.float32) if Vs_u > 0 else np.zeros(3, dtype=np.float32)
            local_span = float(max((p_max - p_min).max(), 1e-7))
            world_span = local_span * sc

            if total_scene_verts < 500_000:
                step_from_span = local_span / 16383.0
                max_step_world = 0.45e-3 * scene_meter
                step_local = float(np.float32(max(min(step_from_span, max_step_world / max(sc, 1e-6)), local_span / 65535.0, 1e-8)))
            else:
                if is_til:
                    min_world_step = 0.85e-3 * scene_meter
                    max_world_step = 2.40e-3 * scene_meter
                    target_world_step = min(max(world_span / 2047.0, min_world_step), max_world_step)
                else:
                    min_world_step = 0.58e-3 * scene_meter
                    max_world_step = 1.65e-3 * scene_meter
                    target_world_step = min(max(world_span / 3071.0, min_world_step), max_world_step)
                step_local = float(np.float32(max(
                    min(target_world_step / max(sc, 1e-6), local_span / 1024.0),
                    local_span / 65535.0,
                    1e-8,
                )))

            pos_o_f32 = np.ascontiguousarray(pos_o, dtype=np.float32)
            _, w_first_raw, inv_w_s = np.unique(pos_o_f32.view(np.dtype((np.void, 12))).ravel(), return_index=True, return_inverse=True)
            w_chron = np.argsort(w_first_raw)
            w_remap = np.empty(len(w_first_raw), dtype=np.int32)
            w_remap[w_chron] = np.arange(len(w_first_raw), dtype=np.int32)
            w_of_s = w_remap[inv_w_s]
            w_first_s = w_first_raw[w_chron].astype(np.int32)
            Vw_s = len(w_first_s)

            is_new_w = np.zeros(Vs_u, dtype=bool)
            is_new_w[w_first_s] = True
            all_seam_bits.append(is_new_w)
            w_hwm = np.cumsum(is_new_w.astype(np.int32))
            all_seam_wref.append((w_hwm[~is_new_w] - 1 - w_of_s[~is_new_w]).astype(np.int32))

            w_pos_chron = pos_o[w_first_s]
            tris_w = np.ascontiguousarray(w_of_s[tris_o], dtype=np.int32)

            chosen_op = OP_STRIP84
            cad_res = None
            if is_macro:
                cad_res = try_fit_op5l_lathe(w_pos_chron, step_local, sc)
                if cad_res is not None:
                    chosen_op = OP_CAD_LATHE
                else:
                    cad_res = try_fit_op5x_extrude(w_pos_chron, step_local, sc)
                    if cad_res is not None:
                        chosen_op = OP_CAD_EXTRUDE

            sub_ops.append(chosen_op)
            sub_vs_list.append(Vs_u)
            sub_t_list.append(T_u)
            sub_step_list.append(step_local)
            op_stats[chosen_op]["subs"] += 1
            op_stats[chosen_op]["tris"] += T_u
            op_stats[chosen_op]["verts"] += Vs_u

            if chosen_op == OP_CAD_LATHE:
                lathe_frames.append(cad_res["frame9"])
                lathe_K_list.append(cad_res["K"])
                lathe_dz.append(cad_res["dz_k"])
                lathe_dr.append(cad_res["dr_k"])
                lathe_dring.append(cad_res["d_ring"])
                lathe_dang.append(cad_res["d_ang"])
                rec_w_pos = cad_res["rec_w_pos"]
            elif chosen_op == OP_CAD_EXTRUDE:
                extr_frames.append(cad_res["frame9"])
                extr_KM_list.append((cad_res["K"], cad_res["M"]))
                extr_ds.append(cad_res["ds_k"])
                extr_dpx.append(cad_res["dpx_m"])
                extr_dpy.append(cad_res["dpy_m"])
                extr_dstat.append(cad_res["d_stat"])
                extr_dprof.append(cad_res["d_prof"])
                rec_w_pos = cad_res["rec_w_pos"]
            else:
                sub_pmin_list.append(p_min)
                w_pq = np.round((w_pos_chron - p_min) / step_local).astype(np.int32)
                dp_w = encode_parallelogram(w_pq, tris_w, use_c=use_c)
                all_dp_x.append(dp_w[:, 0])
                all_dp_y.append(dp_w[:, 1])
                all_dp_z.append(dp_w[:, 2])
                rec_w_pos = p_min + w_pq.astype(np.float32) * np.float32(step_local)

            rec_pos_s = rec_w_pos[w_of_s].astype(np.float32)

            uv_min, sb, du_u, du_v, rec_uv_s, uv_fl = _encode_uv_g554(
                rec_pos_s, uv_o, tris_o, is_new_w, w_first_s, w_of_s, is_til
            )
            sub_uvmin_list.append(uv_min)
            if not (uv_fl & G554_FLAG_JACOBIAN3D_UV) and len(sb) > 0:
                all_uv_same_bits.append(sb)
            all_duv_u.append(du_u)
            all_duv_v.append(du_v)

            wb, gok, dqu, dqv, rec_nrm_s = _encode_nrm_g554(
                rec_pos_s, tris_o, nrm_o, is_new_w, w_first_s, w_of_s, nrm_q=nrm_q_m
            )
            if len(wb) > 0:
                all_nrm_wsame_bits.append(wb)
            all_nrm_gok_bits.append(gok)
            if len(dqu) > 0:
                all_doct_u.append(dqu)
                all_doct_v.append(dqv)
            sub_nrm_q_flags.append(uv_fl | nrm_fl_bits)

            proto_record = {
                "sub_id": sub_global_id,
                "Vs": Vs_u,
                "Vw": Vw_s,
                "v_order": v_order,
                "raw_pos": pos_o.astype(np.float32),
                "raw_w_pos": w_pos_chron.astype(np.float64),
                "quant_tol_mm": float(step_local * sc * 1000.0 * 0.95),
                "rec_pos": rec_pos_s,
                "rec_uv": rec_uv_s,
                "rec_nrm": rec_nrm_s,
                "tris_o": tris_o,
                "tris_w": tris_w,
                "is_new_w": is_new_w,
                "first_s_of_w": w_first_s,
                "w_of_s": w_of_s,
            }

            if is_macro and T_u >= 12 and Vs_u >= 8:
                dlst = direct_protos.setdefault(dkey, [])
                if len(dlst) < 32:
                    P1_s = np.hstack([pos_o.astype(np.float64), np.ones((Vs_u, 1), dtype=np.float64)])
                    p_dir = dict(proto_record)
                    p_dir["pinv_raw_pos"] = np.linalg.pinv(P1_s)
                    dlst.append(p_dir)

            if is_macro and T_u >= 12 and Vw_s == Vw_u and 8 <= Vw_s < (1 << 20):
                _, p_Z, p_std, p_frames, p_rad = canonical_pca_frames_and_radial_sig(w_pos_chron.astype(np.float64))
                pr0 = int(round(p_std[0] / max(p_std[2], 1e-12) * 20.0))
                pr1 = int(round(p_std[1] / max(p_std[2], 1e-12) * 20.0))
                plst = perm_protos.setdefault((Vw_s, T_u, pr0, pr1), [])
                if len(plst) < 48:
                    tw_s = np.sort(tris_w, axis=1)
                    valid_tri = np.all((tw_s[:, 0] != tw_s[:, 1]) & (tw_s[:, 1] != tw_s[:, 2]))
                    t_keys = (tw_s[:, 0].astype(np.uint64) << 40) | (tw_s[:, 1].astype(np.uint64) << 20) | tw_s[:, 2].astype(np.uint64)
                    t_keys_canon = np.sort(t_keys)
                    unique_keys = valid_tri and (len(t_keys_canon) <= 1 or np.all(np.diff(t_keys_canon) > 0))
                    if unique_keys:
                        V_canon = p_frames[-1]
                        p_Z_norm = (p_Z @ V_canon) / np.maximum(p_std, 1e-9)
                        p_perm = dict(proto_record)
                        p_perm.update({
                            "std": p_std,
                            "rad_q8": p_rad,
                            "tree": cKDTree(p_Z_norm),
                            "rec_w_pos": rec_w_pos.astype(np.float64),
                            "tri_keys_raw": t_keys,
                            "tri_keys_canon": t_keys_canon,
                        })
                        plst.append(p_perm)

            sub_global_id += 1
        mesh_sub_counts[mi] = emitted_in_mesh

    c22 = zstd.ZstdCompressor(level=22)

    def _cat_i32(lst):
        return np.concatenate(lst).astype(np.int32) if len(lst) > 0 else np.zeros(0, dtype=np.int32)

    def _cat_u8(lst):
        return np.concatenate(lst).astype(np.uint8) if len(lst) > 0 else np.zeros(0, dtype=np.uint8)

    def _cat_bool_pack(lst):
        if len(lst) == 0:
            return struct.pack("<I", 0)
        b = np.concatenate(lst).astype(np.uint8)
        return struct.pack("<I", len(b)) + np.packbits(b).tobytes()

    s_meta_raw = (
        struct.pack("<IIII", GEOM554_META_MAGIC, n_meshes, sub_global_id, 1)
        + pack_zigzag_stream(mesh_sub_counts, use_c=use_c)
        + np.array(sub_ops, dtype=np.uint8).tobytes()
        + np.array(sub_nrm_q_flags, dtype=np.uint8).tobytes()
        + pack_zigzag_stream(np.array(sub_vs_list, dtype=np.int32), use_c=use_c)
        + pack_zigzag_stream(np.array(sub_t_list, dtype=np.int32), use_c=use_c)
        + pack_f32_byteshuffle(np.array(sub_step_list, dtype=np.float32))
        + pack_f32_byteshuffle(np.vstack(sub_pmin_list).astype(np.float32) if sub_pmin_list else np.zeros(0, dtype=np.float32))
        + pack_f32_byteshuffle(np.vstack(sub_uvmin_list).astype(np.float32) if sub_uvmin_list else np.zeros(0, dtype=np.float32))
    )
    z_meta = c22.compress(s_meta_raw)

    opcodes_cat = _cat_u8(all_opcodes)
    tags_cat = _cat_u8(all_idx_tags)
    s_topo_raw = (
        struct.pack("<II", len(opcodes_cat), len(tags_cat))
        + opcodes_cat.tobytes()
        + tags_cat.tobytes()
        + pack_zigzag_stream(_cat_i32(all_idx_esc), use_c=use_c)
        + _cat_bool_pack(all_seam_bits)
        + pack_zigzag_stream(_cat_i32(all_seam_wref), use_c=use_c)
    )
    z_topo = c22.compress(s_topo_raw)

    s_pos_raw = (
        pack_zigzag_stream(_cat_i32(all_dp_x), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(all_dp_y), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(all_dp_z), use_c=use_c)
    )
    z_pos = c22.compress(s_pos_raw)

    s_cad_raw = (
        struct.pack("<II", len(lathe_K_list), len(extr_KM_list))
        + pack_f32_byteshuffle(np.vstack(lathe_frames).astype(np.float32) if lathe_frames else np.zeros(0, dtype=np.float32))
        + np.array(lathe_K_list, dtype=np.uint16).tobytes()
        + pack_zigzag_stream(_cat_i32(lathe_dz), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(lathe_dr), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(lathe_dring), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(lathe_dang), use_c=use_c)
        + pack_f32_byteshuffle(np.vstack(extr_frames).astype(np.float32) if extr_frames else np.zeros(0, dtype=np.float32))
        + (np.array(extr_KM_list, dtype=np.uint16).tobytes() if extr_KM_list else b"")
        + pack_zigzag_stream(_cat_i32(extr_ds), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(extr_dpx), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(extr_dpy), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(extr_dstat), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(extr_dprof), use_c=use_c)
    )
    z_cad = c22.compress(s_cad_raw)

    n_ded = len(ded_proto_ids)
    if n_ded > 0:
        p_arr = np.array(ded_proto_ids, dtype=np.int32)
        dp_arr = np.concatenate([[p_arr[0]], np.diff(p_arr)]).astype(np.int32)
    else:
        dp_arr = np.zeros(0, dtype=np.int32)

    s_dedup_raw = (
        struct.pack(
            "<IIIIII",
            n_ded,
            len(sim_hdrs_list),
            len(sim_scales_list),
            len(aff_As_list),
            len(uv_trs_list),
            len(uv_fulls_list),
        )
        + pack_zigzag_stream(dp_arr, use_c=use_c)
        + np.array(ded_iflags_list, dtype=np.uint8).tobytes()
        + np.array(sim_hdrs_list, dtype=np.uint8).tobytes()
        + pack_zigzag_stream(np.array(sim_q0_list, dtype=np.int32), use_c=use_c)
        + pack_zigzag_stream(np.array(sim_q1_list, dtype=np.int32), use_c=use_c)
        + pack_zigzag_stream(np.array(sim_q2_list, dtype=np.int32), use_c=use_c)
        + pack_f32_byteshuffle(np.array(sim_scales_list, dtype=np.float32))
        + pack_f32_byteshuffle(np.stack(aff_As_list, axis=0).astype(np.float32) if aff_As_list else np.zeros(0, dtype=np.float32))
        + struct.pack("<f", t_qstep_local)
        + pack_zigzag_stream(np.round((np.vstack(ded_ts_list)[:, 0] if ded_ts_list else np.zeros(0)) / t_qstep_local).astype(np.int32), use_c=use_c)
        + pack_zigzag_stream(np.round((np.vstack(ded_ts_list)[:, 1] if ded_ts_list else np.zeros(0)) / t_qstep_local).astype(np.int32), use_c=use_c)
        + pack_zigzag_stream(np.round((np.vstack(ded_ts_list)[:, 2] if ded_ts_list else np.zeros(0)) / t_qstep_local).astype(np.int32), use_c=use_c)
        + pack_f32_byteshuffle(np.vstack(uv_trs_list).astype(np.float32) if uv_trs_list else np.zeros(0, dtype=np.float32))
        + pack_f32_byteshuffle(np.stack(uv_fulls_list, axis=0).astype(np.float32) if uv_fulls_list else np.zeros(0, dtype=np.float32))
    )
    z_dedup = c22.compress(s_dedup_raw)

    s_uv_raw = (
        _cat_bool_pack(all_uv_same_bits)
        + pack_zigzag_stream(_cat_i32(all_duv_u), use_c=use_c)
        + pack_zigzag_stream(_cat_i32(all_duv_v), use_c=use_c)
    )
    z_uv = c22.compress(s_uv_raw)

    doct_u_cat = np.concatenate(all_doct_u).astype(np.int8) if all_doct_u else np.zeros(0, dtype=np.int8)
    doct_v_cat = np.concatenate(all_doct_v).astype(np.int8) if all_doct_v else np.zeros(0, dtype=np.int8)
    s_nrm_raw = (
        _cat_bool_pack(all_nrm_wsame_bits)
        + _cat_bool_pack(all_nrm_gok_bits)
        + struct.pack("<I", len(doct_u_cat))
        + doct_u_cat.tobytes()
        + doct_v_cat.tobytes()
    )
    z_nrm = c22.compress(s_nrm_raw)

    z_vgcl, vgcl_info = _build_vgcl_lod2_root_manifest(scene, mesh_scale, use_c=use_c)

    base_chunks = [
        (b"OP5N", op5n_zst),
        (b"META", z_meta),
        (b"TOPO", z_topo),
        (b"POS3", z_pos),
        (b"CADP", z_cad),
        (b"DEDP", z_dedup),
        (b"UV2D", z_uv),
        (b"NRM3", z_nrm),
        (b"VGCL", z_vgcl),
    ]
    texture_bytes = 0
    if texture_payloads:
        aux = b"".join(struct.pack("<I", len(img)) + img for img in texture_payloads)
        base_chunks.append((b"TEX1", aux))
        texture_bytes = len(aux) + 8  # chunk tag and length belong to the texture ledger
    tmp_pak = bytearray(b"OP5PAK01" + struct.pack("<I", len(base_chunks)))
    for tag4, payload in base_chunks:
        tmp_pak.extend(tag4 + struct.pack("<I", len(payload)) + payload)
    tmp_dec = decode_geometry_pak(bytes(tmp_pak), use_c=use_c)

    attribute_data = bytearray()
    uv_metrics = []
    for mi, mesh in enumerate(tmp_dec["meshes"]):
        prim = scene.read_primitive(mi)
        if len(prim.uv_sets) > 32:
            raise ValueError("VAT1 supports up to 32 UV sets")
        order = np.concatenate(source_orders[mi]) if source_orders[mi] else np.empty(0, np.intp)
        if len(order) != len(mesh["pos"]):
            raise ValueError("GEOM554 vertex order mismatch")
        source_orders[mi] = order
        reference = prim.uv[order]
        if mesh_is_tiling[mi]:
            reference = _wrap_tiling_uv_islands(reference, mesh["tris"], True)
        bindings = scene.material(prim.material).bindings if prim.material >= 0 else {}
        errors = {key: texel_error(b, reference, mesh["uv"]) for key, b in bindings.items()
                  if b.uv_set == prim.primary}
        exact = max(errors.values(), default=0.) > TEXEL_RADIUS
        attribute_data.extend(
            encode_attributes(
                mi,
                prim,
                order,
                exact_primary=exact,
                preserve_authored_tangent=preserve_authored_tangent,
            )
        )
        uv_metrics.append(dict(mesh=mi, shift=mesh_shifts[mi], exact_primary=exact,
                               primary_before_escape=errors))
    if attribute_data:
        base_chunks.append((b"VAT1", c22.compress(attribute_data)))
        decode_attributes(tmp_dec["meshes"], base_chunks[-1][1])

    for mi, mesh in enumerate(tmp_dec["meshes"]):
        prim = scene.read_primitive(mi)
        slots = {}
        if prim.material >= 0:
            for name, b in scene.material(prim.material).bindings.items():
                ref = prim.uv_sets[b.uv_set][source_orders[mi]]
                if mesh_is_tiling[mi] and b.uv_set == prim.primary and not uv_metrics[mi]["exact_primary"]:
                    ref = _wrap_tiling_uv_islands(ref, mesh["tris"], True)
                slots[name] = texel_error(b, ref, mesh["uv_sets"][b.uv_set])
        uv_metrics[mi]["max_texel_error_by_slot"] = slots
    uvis_entries = []
    for mi_u, dm_u in enumerate(tmp_dec["meshes"]):
        mat_id_u = int(dm_u["mat_id"])
        if mat_id_u < 0 or tmp_dec["materials"][mat_id_u]["is_tiling"] or len(dm_u["pos"]) > 65000:
            continue
        gt_p_u, _, gt_uv_u, gt_tr_u = scene.read_primitive_arrays(mi_u)
        nc_g, vc_g = extract_connected_islands(len(gt_p_u), gt_tr_u)
        nc_d, vc_d = extract_connected_islands(len(dm_u["pos"]), dm_u["tris"])
        if 1 < nc_d <= 256 and nc_g == nc_d:
            span_u = max(float((gt_p_u.max(0) - gt_p_u.min(0)).max()), 1e-6)
            cg = np.array([
                np.concatenate([gt_p_u[vc_g == c].mean(0) / span_u, np.mod(gt_uv_u[vc_g == c], 1.0).mean(0)])
                for c in range(nc_g)
            ])
            cd = np.array([
                np.concatenate([dm_u["pos"][vc_d == c].mean(0) / span_u, np.mod(dm_u["uv"][vc_d == c], 1.0).mean(0)])
                for c in range(nc_d)
            ])
            _, perm_u = cKDTree(cg).query(cd, k=1)
            perm_u8 = perm_u.astype(np.uint8)
            if not np.array_equal(perm_u8, np.arange(nc_d, dtype=np.uint8)):
                uvis_entries.append((mi_u, perm_u8))
                tmp_dec["meshes"][mi_u]["uv_isl_perm"] = perm_u8.astype(np.int32)

    uvis_raw = bytearray(struct.pack("<I", len(uvis_entries)))
    for mi_u, perm_u8 in uvis_entries:
        uvis_raw.extend(struct.pack("<HH", mi_u, len(perm_u8)) + perm_u8.tobytes())
    z_uvis = c22.compress(bytes(uvis_raw))

    chunks = base_chunks + [(b"UVIS", z_uvis)]
    pak = bytearray(b"OP5PAK01" + struct.pack("<I", len(chunks)))
    stream_breakdown = {}
    chunk_bytes = {}
    for tag4, payload in chunks:
        pak.extend(tag4 + struct.pack("<I", len(payload)) + payload)
        stream_breakdown[tag4.decode("ascii")] = len(payload)
        chunk_bytes[tag4.decode("ascii")] = len(payload) + 8

    core_tags = [tag for tag in chunk_bytes if tag not in {"VAT1", "TEX1"}]
    geom554_bytes = sum(chunk_bytes[tag] for tag in core_tags)
    vat1_bytes = chunk_bytes.get("VAT1", 0)
    tex1_bytes = chunk_bytes.get("TEX1", 0)
    container_header_bytes = 12
    byte_ledger = {
        "geom554_bytes": geom554_bytes,
        "geom554_payload_bytes": sum(stream_breakdown[tag] for tag in core_tags),
        "vat1_bytes": vat1_bytes,
        "vat1_payload_bytes": stream_breakdown.get("VAT1", 0),
        "tex1_bytes": tex1_bytes,
        "tex1_payload_bytes": stream_breakdown.get("TEX1", 0),
        "container_overhead_bytes": container_header_bytes,
        "total_bytes": len(pak),
    }
    byte_ledger["closed"] = (
        byte_ledger["geom554_bytes"]
        + byte_ledger["vat1_bytes"]
        + byte_ledger["tex1_bytes"]
        + byte_ledger["container_overhead_bytes"]
        == byte_ledger["total_bytes"]
    )

    compile_info = {
        "geom_format": "GEOM554",
        "tangent_policy": tangent_policy,
        "compile_sec": round(time.time() - t0, 2),
        "total_sub_units": sub_global_id,
        "op_stats": {
            "OP5M_Strip84Para": op_stats[OP_STRIP84],
            "OP5L_CadLathe": op_stats[OP_CAD_LATHE],
            "OP5X_CadExtrude": op_stats[OP_CAD_EXTRUDE],
            "OP5D_FullTwin": op_stats[OP_DEDUP_FULL],
            "OP5D_GeomTwin": op_stats[OP_DEDUP_GEOM],
            "GEOM552_Jacobian3DUV_subs": int(jac3d_wins),
        },
        "vg_lod_manifest": vgcl_info,
        "stream_bytes": stream_breakdown,
        "chunk_bytes": chunk_bytes,
        "byte_ledger": byte_ledger,
        "repaired_tangent_faces": sum(scene.read_primitive(mi).repaired_faces for mi in range(n_meshes)),
        "uv_precision": uv_metrics,
        "geom_pak_bytes": len(pak) - texture_bytes,
        "extension_texture_bytes": texture_bytes,
        "vertex_attribute_bytes": vat1_bytes,
        "container_bytes": len(pak),
    }
    return bytes(pak), compile_info, tmp_dec
