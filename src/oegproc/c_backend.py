"""ANSI C99 FFI loader & bit-exact pure-Python fallbacks for GEOM554, rANS & BCn kernels."""

from __future__ import annotations

import ctypes

import math

import os

import platform

import shutil

import subprocess

import tempfile

from pathlib import Path

from typing import Optional, Tuple

import numpy as np

P_I32 = ctypes.POINTER(ctypes.c_int32)

P_I16 = ctypes.POINTER(ctypes.c_int16)

P_U16 = ctypes.POINTER(ctypes.c_uint16)

P_U64 = ctypes.POINTER(ctypes.c_uint64)

P_U8 = ctypes.POINTER(ctypes.c_uint8)

P_F32 = ctypes.POINTER(ctypes.c_float)

_CACHED_LIB: Optional[ctypes.CDLL] = None

_TRIED_LOAD = False

def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.oegproc_encode_strip84.argtypes = [
        ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32, P_U8, P_U8, P_I32, P_I32, P_I32
    ]
    lib.oegproc_decode_strip84.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        P_U8, P_U8, P_I32, P_I32, P_I32, P_I32
    ]
    lib.oegproc_decode_strip84.restype = ctypes.c_int32
    lib.oegproc_build_para_schedule.argtypes = [
        ctypes.c_int32, ctypes.c_int32, P_I32, P_U8, P_I32, P_I32, P_I32
    ]
    lib.oegproc_encode_para_nd.argtypes = [
        ctypes.c_int32, ctypes.c_int32, P_I32, P_U8, P_I32, P_I32, P_I32, P_I32
    ]
    lib.oegproc_decode_para_nd.argtypes = [
        ctypes.c_int32, ctypes.c_int32, P_I32, P_U8, P_I32, P_I32, P_I32, P_I32
    ]
    lib.oegproc_geom554_rans_encode_i32.argtypes = [P_I32, ctypes.c_int32, P_U8, ctypes.c_int32]
    lib.oegproc_geom554_rans_encode_i32.restype = ctypes.c_int32
    lib.oegproc_geom554_rans_decode_i32.argtypes = [P_U8, ctypes.c_int32, ctypes.c_int32, P_I32]
    lib.oegproc_geom554_rans_decode_i32.restype = ctypes.c_int32

    lib.oegproc_encode_multipara_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32]
    lib.oegproc_decode_multipara_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32]

    lib.oegproc_encode_multipara_masked_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32, P_I32]
    lib.oegproc_encode_multipara_masked_nd.restype = ctypes.c_int32
    lib.oegproc_decode_multipara_masked_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32, P_I32]
    lib.oegproc_decode_multipara_masked_nd.restype = ctypes.c_int32

    lib.oegproc_encode_para_masked_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32, P_I32]
    lib.oegproc_encode_para_masked_nd.restype = ctypes.c_int32
    lib.oegproc_decode_para_masked_nd.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_I32, P_I32]
    lib.oegproc_decode_para_masked_nd.restype = ctypes.c_int32

    lib.oegproc_encode_uv_jacobian3d.argtypes = [
        ctypes.c_int32, P_F32, P_I32, P_U8, P_I32, P_I32, P_I32, P_I32
    ]
    lib.oegproc_decode_uv_jacobian3d.argtypes = [
        ctypes.c_int32, P_F32, P_I32, P_U8, P_I32, P_I32, P_I32, P_I32
    ]
    lib.oegproc_rasterize_visbuf.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        P_F32, P_F32, P_F32, P_F32, P_I32,
        P_U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint8,
        ctypes.c_int32, ctypes.c_int32,
        P_F32, P_I32, P_I32, P_F32, P_F32,
    ]
    lib.oegproc_rans_arm_encode.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        P_I16, ctypes.c_int32, P_I16, P_I16, P_U8, ctypes.c_int32,
    ]
    lib.oegproc_rans_arm_encode.restype = ctypes.c_int32
    lib.oegproc_rans_arm_decode.argtypes = [
        P_U8, ctypes.c_int32, ctypes.c_int32, P_I16,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I16,
    ]
    lib.oegproc_rans_arm_decode.restype = ctypes.c_int32
    lib.oegproc_rans_arm_decode_batch.argtypes = [ctypes.c_int32, P_U8, P_I32, P_I16]
    lib.oegproc_rans_arm_decode_batch.restype = ctypes.c_int32

    lib.oegproc_unpack_sparse_int_grid_i16.argtypes = [
        P_U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I16,
    ]
    lib.oegproc_unpack_sparse_int_grid_i16.restype = ctypes.c_int32
    lib.oegproc_unpack_coo_delta_i16.argtypes = [
        P_U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I16,
    ]
    lib.oegproc_unpack_coo_delta_i16.restype = ctypes.c_int32
    lib.oegproc_bilerp_2d_f32.argtypes = [
        P_F32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_F32
    ]

    lib.oegproc_encode_bc7_mode6_rgba.argtypes = [P_F32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_U8]
    lib.oegproc_decode_bc7_mode6_rgba.argtypes = [P_U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_F32]
    lib.oegproc_encode_bc5_rg.argtypes = [P_F32, ctypes.c_int32, ctypes.c_int32, P_U8]
    lib.oegproc_decode_bc5_rg.argtypes = [P_U8, ctypes.c_int32, ctypes.c_int32, P_F32]
    lib.oegproc_encode_bc1_orm.argtypes = [P_F32, ctypes.c_int32, ctypes.c_int32, P_U8]
    lib.oegproc_decode_bc1_rgb.argtypes = [P_U8, ctypes.c_int32, ctypes.c_int32, P_F32]
    return lib

def get_c_kernel(use_c: bool = True) -> Optional[ctypes.CDLL]:
    if not use_c:
        return None
    global _CACHED_LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _CACHED_LIB
    _TRIED_LOAD = True

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    sys_name = platform.system()
    ext = "dll" if sys_name == "Windows" else ("dylib" if sys_name == "Darwin" else "so")

    candidates = [
        pkg_dir / f"liboegproc_kernel.{ext}",
        pkg_dir / f"oegproc_kernel.{ext}",
        repo_root / "build" / f"liboegproc_kernel.{ext}",
        repo_root / "build" / f"oegproc_kernel.{ext}",
    ]
    for cand in candidates:
        if cand.exists():
            try:
                _CACHED_LIB = _bind_signatures(ctypes.CDLL(str(cand)))
                return _CACHED_LIB
            except OSError:
                pass

    c_src = repo_root / "csrc" / "oegproc_kernel.c"
    c_hdr_dir = repo_root / "csrc"
    if c_src.exists() and sys_name != "Windows":
        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if cc:
            target = pkg_dir / f"liboegproc_kernel.{ext}"
            if not os.access(pkg_dir, os.W_OK):
                target = Path(tempfile.gettempdir()) / f"liboegproc_kernel_{os.getuid()}.{ext}"
            shared_flag = "-dynamiclib" if sys_name == "Darwin" else "-shared"
            cmd = [cc, "-O3", "-march=native", "-pthread", "-fPIC", shared_flag, f"-I{c_hdr_dir}", str(c_src), "-lm", "-o", str(target)]
            try:
                subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                _CACHED_LIB = _bind_signatures(ctypes.CDLL(str(target)))
                return _CACHED_LIB
            except Exception:
                pass

    return None

def encode_strip84(
    Vs: int, tris: np.ndarray, use_c: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(tris)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None:
        idx_c = np.ascontiguousarray(tris, dtype=np.int32)
        v_order = np.empty(max(1, Vs), dtype=np.int32)
        tris_o = np.empty((T, 3), dtype=np.int32)
        opcodes = np.empty(max(1, T), dtype=np.uint8)
        idx_tags = np.empty(T * 3 + 4, dtype=np.uint8)
        idx_esc = np.empty(T * 3 + 4, dtype=np.int32)
        n_tags = ctypes.c_int32(0)
        n_esc = ctypes.c_int32(0)
        lib.oegproc_encode_strip84(
            Vs, T, idx_c.ctypes.data_as(P_I32),
            v_order.ctypes.data_as(P_I32), tris_o.ctypes.data_as(P_I32),
            opcodes.ctypes.data_as(P_U8), idx_tags.ctypes.data_as(P_U8), idx_esc.ctypes.data_as(P_I32),
            ctypes.byref(n_tags), ctypes.byref(n_esc),
        )
        return v_order[:Vs], tris_o, opcodes[:T], idx_tags[:n_tags.value].copy(), idx_esc[:n_esc.value].copy()

    # Pure-Python Strip-84 DFS fallback matching `oegproc_encode_strip84`
    if T <= 0:
        return (
            np.arange(Vs, dtype=np.int32),
            np.empty((0, 3), dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
        )
    he_buckets = {}
    for t in range(T - 1, -1, -1):
        v0, v1, v2 = int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2])
        for e, (u, w) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
            if u != w:
                he_buckets.setdefault((u, w), []).append((t, e))

    vis_t = np.zeros(T, dtype=bool)
    old2new = np.full(Vs, -1, dtype=np.int32)
    v_order = np.empty(Vs, dtype=np.int32)
    tris_o = np.empty((T, 3), dtype=np.int32)
    emitted_old = np.empty((T, 3), dtype=np.int32)
    opcodes = np.zeros(T, dtype=np.uint8)
    tags_l, esc_l = [], []
    hwm = 0
    out_t = 0

    def emit_v(ov: int) -> int:
        nonlocal hwm
        nv = int(old2new[ov])
        if nv < 0:
            nv = hwm
            hwm += 1
            old2new[ov] = nv
            v_order[nv] = ov
            tags_l.append(0)
        else:
            d = hwm - nv
            if d < 254:
                tags_l.append(d)
            else:
                tags_l.append(254)
                esc_l.append(d)
        return nv

    for seed in range(T):
        if vis_t[seed]:
            continue
        vis_t[seed] = True
        a0, a1, a2 = int(tris[seed, 0]), int(tris[seed, 1]), int(tris[seed, 2])
        n0, n1, n2 = emit_v(a0), emit_v(a1), emit_v(a2)
        opcodes[out_t] = 0
        tris_o[out_t] = (n0, n1, n2)
        emitted_old[out_t] = (a0, a1, a2)
        stack = [out_t]
        out_t += 1

        while stack:
            pt = stack[-1]
            pv = emitted_old[pt]
            pnv = tris_o[pt]
            found = False
            for e in (1, 2, 0):
                u, w = int(pv[e]), int(pv[(e + 1) % 3])
                cands = he_buckets.get((w, u), ())
                nt = -1
                ne = -1
                for ct, ce in cands:
                    if not vis_t[ct]:
                        nt, ne = ct, ce
                        break
                if nt >= 0:
                    vis_t[nt] = True
                    tip_old = int(tris[nt, (ne + 2) % 3])
                    look = out_t - 1 - pt
                    if 0 <= look < 84:
                        tip_new = emit_v(tip_old)
                        opcodes[out_t] = 1 + look * 3 + e
                        tris_o[out_t] = (pnv[(e + 1) % 3], pnv[e], tip_new)
                    else:
                        m0, m1, m2 = emit_v(w), emit_v(u), emit_v(tip_old)
                        opcodes[out_t] = 0
                        tris_o[out_t] = (m0, m1, m2)
                    emitted_old[out_t] = (w, u, tip_old)
                    stack.append(out_t)
                    out_t += 1
                    found = True
                    break
            if not found:
                stack.pop()

    for v in range(Vs):
        if old2new[v] < 0:
            v_order[hwm] = v
            hwm += 1
    return v_order, tris_o, opcodes, np.array(tags_l, dtype=np.uint8), np.array(esc_l, dtype=np.int32)

def decode_strip84_stream(
    T: int,
    opcodes_slice: np.ndarray,
    idx_tags_all: np.ndarray,
    idx_esc_all: np.ndarray,
    tp: int,
    ep: int,
    use_c: bool = True,
    max_vs: int = 0,
) -> Tuple[np.ndarray, int, int]:
    if T < 0 or tp < 0 or ep < 0:
        raise ValueError(f"Invalid Strip-84 decode args: T={T}, tp={tp}, ep={ep}")
    out_tris = np.empty((T, 3), dtype=np.int32)
    if T == 0:
        return out_tris, tp, ep
    if len(opcodes_slice) < T:
        raise ValueError(f"Truncated Strip-84 opcodes: {len(opcodes_slice)} < {T}")
    tags_c = np.ascontiguousarray(idx_tags_all, dtype=np.uint8)
    esc_c = np.ascontiguousarray(idx_esc_all, dtype=np.int32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None:
        ops_c = np.ascontiguousarray(opcodes_slice[:T], dtype=np.uint8)
        c_tp = ctypes.c_int32(tp)
        c_ep = ctypes.c_int32(ep)
        rc = int(lib.oegproc_decode_strip84(
            int(T),
            int(len(tags_c)),
            int(len(esc_c)),
            int(max_vs),
            ops_c.ctypes.data_as(P_U8),
            tags_c.ctypes.data_as(P_U8) if len(tags_c) > 0 else ctypes.cast(0, P_U8),
            esc_c.ctypes.data_as(P_I32) if len(esc_c) > 0 else ctypes.cast(0, P_I32),
            ctypes.byref(c_tp),
            ctypes.byref(c_ep),
            out_tris.ctypes.data_as(P_I32),
        ))
        if rc != 0:
            raise ValueError(f"Malformed Strip-84 topology stream (code {rc})")
        return out_tris, int(c_tp.value), int(c_ep.value)

    hwm = 0
    n_tags = len(tags_c)
    n_esc = len(esc_c)
    for t in range(T):
        op = int(opcodes_slice[t])
        if op == 0:
            for c in range(3):
                if tp >= n_tags:
                    raise ValueError("Truncated Strip-84 idx_tags")
                tag = int(tags_c[tp]); tp += 1
                if tag == 0:
                    v_val = hwm; hwm += 1
                elif tag < 254:
                    v_val = hwm - tag
                else:
                    if ep >= n_esc:
                        raise ValueError("Truncated Strip-84 idx_esc")
                    esc_d = int(esc_c[ep]); ep += 1
                    if esc_d <= 0 or esc_d > hwm:
                        raise ValueError("Invalid Strip-84 escape delta")
                    v_val = hwm - esc_d
                if v_val < 0 or v_val >= hwm or (max_vs > 0 and v_val >= max_vs):
                    raise ValueError("Out-of-bounds Strip-84 vertex reference")
                out_tris[t, c] = v_val
        else:
            look = (op - 1) // 3
            e = (op - 1) % 3
            pt = t - 1 - look
            if pt < 0 or pt >= t:
                raise ValueError("Out-of-bounds Strip-84 triangle lookback")
            if tp >= n_tags:
                raise ValueError("Truncated Strip-84 idx_tags")
            tag = int(tags_c[tp]); tp += 1
            if tag == 0:
                tip = hwm; hwm += 1
            elif tag < 254:
                tip = hwm - tag
            else:
                if ep >= n_esc:
                    raise ValueError("Truncated Strip-84 idx_esc")
                esc_d = int(esc_c[ep]); ep += 1
                if esc_d <= 0 or esc_d > hwm:
                    raise ValueError("Invalid Strip-84 escape delta")
                tip = hwm - esc_d
            if tip < 0 or tip >= hwm or (max_vs > 0 and tip >= max_vs):
                raise ValueError("Out-of-bounds Strip-84 tip vertex")
            out_tris[t, 0] = out_tris[pt, (e + 1) % 3]
            out_tris[t, 1] = out_tris[pt, e]
            out_tris[t, 2] = tip
    return out_tris, tp, ep

def encode_parallelogram(q: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    V, D = q.shape
    T = len(tris)
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None:
        q_c = np.ascontiguousarray(q, dtype=np.int32)
        tr_c = np.ascontiguousarray(tris, dtype=np.int32)
        mode = np.empty(V, dtype=np.uint8)
        pa = np.empty(V, dtype=np.int32)
        pb = np.empty(V, dtype=np.int32)
        pc = np.empty(V, dtype=np.int32)
        lib.oegproc_build_para_schedule(
            V, T, tr_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
        )
        dq = np.empty((V, D), dtype=np.int32)
        lib.oegproc_encode_para_nd(
            V, D, q_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
            dq.ctypes.data_as(P_I32),
        )
        return dq

    mode, pa, pb, pc = _py_build_schedule(V, tris)
    dq = np.empty((V, D), dtype=np.int32)
    dq[0] = q[0]
    for v in range(1, V):
        m = mode[v]
        if m == 3:
            pred = q[pa[v]] + q[pb[v]] - q[pc[v]]
        elif m == 2:
            pred = (q[pa[v]] + q[pb[v]]) >> 1
        else:
            pred = q[pa[v]]
        dq[v] = q[v] - pred
    return dq

def decode_parallelogram(dq: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    V, D = dq.shape
    T = len(tris)
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None:
        dq_c = np.ascontiguousarray(dq, dtype=np.int32)
        tr_c = np.ascontiguousarray(tris, dtype=np.int32)
        mode = np.empty(V, dtype=np.uint8)
        pa = np.empty(V, dtype=np.int32)
        pb = np.empty(V, dtype=np.int32)
        pc = np.empty(V, dtype=np.int32)
        lib.oegproc_build_para_schedule(
            V, T, tr_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
        )
        out_q = np.empty((V, D), dtype=np.int32)
        lib.oegproc_decode_para_nd(
            V, D, dq_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
            out_q.ctypes.data_as(P_I32),
        )
        return out_q

    mode, pa, pb, pc = _py_build_schedule(V, tris)
    out_q = np.empty((V, D), dtype=np.int32)
    out_q[0] = dq[0]
    for v in range(1, V):
        m = mode[v]
        if m == 3:
            pred = out_q[pa[v]] + out_q[pb[v]] - out_q[pc[v]]
        elif m == 2:
            pred = (out_q[pa[v]] + out_q[pb[v]]) >> 1
        else:
            pred = out_q[pa[v]]
        out_q[v] = dq[v] + pred
    return out_q

def _py_build_schedule(V: int, tris: np.ndarray):
    mode = np.ones(V, dtype=np.uint8)
    pa = np.maximum(0, np.arange(V, dtype=np.int32) - 1)
    pb = np.zeros(V, dtype=np.int32)
    pc = np.zeros(V, dtype=np.int32)
    assigned = np.zeros(V, dtype=bool)
    if V > 0:
        assigned[0] = True
    he_map = {}
    for t in range(len(tris)):
        i0, i1, i2 = int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2])
        vs = (i0, i1, i2)
        for c in range(3):
            v = vs[c]
            if 0 <= v < V and not assigned[v]:
                a, b = vs[(c + 1) % 3], vs[(c + 2) % 3]
                if a < v and b < v and a != b:
                    opp = he_map.get((b, a), -1)
                    if 0 <= opp < v:
                        mode[v], pa[v], pb[v], pc[v] = 3, a, b, opp
                    else:
                        mode[v], pa[v], pb[v] = 2, a, b
                elif a < v:
                    mode[v], pa[v] = 1, a
                elif b < v:
                    mode[v], pa[v] = 1, b
                assigned[v] = True
        for u, w, o in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
            if u != w and (u, w) not in he_map:
                he_map[(u, w)] = o
    return mode, pa, pb, pc

def _py_compute_jacobian3d_weights_q14(pos_f32: np.ndarray, ia: int, ib: int, ic: int, iv: int) -> Tuple[bool, int, int]:
    Pax, Pay, Paz = float(pos_f32[ia, 0]), float(pos_f32[ia, 1]), float(pos_f32[ia, 2])
    Pbx, Pby, Pbz = float(pos_f32[ib, 0]), float(pos_f32[ib, 1]), float(pos_f32[ib, 2])
    Pcx, Pcy, Pcz = float(pos_f32[ic, 0]), float(pos_f32[ic, 1]), float(pos_f32[ic, 2])
    Pvx, Pvy, Pvz = float(pos_f32[iv, 0]), float(pos_f32[iv, 1]), float(pos_f32[iv, 2])

    eabx, eaby, eabz = Pbx - Pax, Pby - Pay, Pbz - Paz
    eacx, eacy, eacz = Pcx - Pax, Pcy - Pay, Pcz - Paz
    eavx, eavy, eavz = Pvx - Pax, Pvy - Pay, Pvz - Paz

    L2 = eabx * eabx + eaby * eaby + eabz * eabz
    if L2 <= 1.0e-12:
        return False, 16384, -16384

    alpha0 = (eacx * eabx + eacy * eaby + eacz * eabz) / L2
    p0x = eacx - alpha0 * eabx
    p0y = eacy - alpha0 * eaby
    p0z = eacz - alpha0 * eabz
    p0_n2 = p0x * p0x + p0y * p0y + p0z * p0z
    if p0_n2 <= 1.0e-14:
        return False, 16384, -16384

    p0_n = math.sqrt(p0_n2)
    beta0 = p0_n / math.sqrt(L2)
    if beta0 <= 0.04:
        return False, 16384, -16384

    alpha1 = (eavx * eabx + eavy * eaby + eavz * eabz) / L2
    if abs(alpha1) > 4.0:
        return False, 16384, -16384

    p1x = eavx - alpha1 * eabx
    p1y = eavy - alpha1 * eaby
    p1z = eavz - alpha1 * eabz
    p1_n = math.sqrt(p1x * p1x + p1y * p1y + p1z * p1z)

    dot01 = p1x * p0x + p1y * p0y + p1z * p0z
    ratio = p1_n / p0_n
    if ratio > 4.0:
        return False, 16384, -16384

    r_perp = ratio if dot01 > (0.35 * p1_n * p0_n) else (-ratio)
    w_ab = alpha1 - r_perp * alpha0
    w_ac = r_perp
    return True, int(math.floor(w_ab * 16384.0 + 0.5)), int(math.floor(w_ac * 16384.0 + 0.5))

def encode_uv_jacobian3d(pos_f32: np.ndarray, uvq: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    """GEOM552 Geodesic Hinge-Unfolded 3D->UV Local Affine Jacobian Encoder (C99 + 100% bit-exact Python fallback)."""
    V = len(uvq)
    T = len(tris)
    if V == 0:
        return np.zeros((0, 2), dtype=np.int32)
    pos_c = np.ascontiguousarray(pos_f32, dtype=np.float32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_uv_jacobian3d"):
        uv_c = np.ascontiguousarray(uvq, dtype=np.int32)
        tr_c = np.ascontiguousarray(tris, dtype=np.int32)
        mode = np.empty(V, dtype=np.uint8)
        pa = np.empty(V, dtype=np.int32)
        pb = np.empty(V, dtype=np.int32)
        pc = np.empty(V, dtype=np.int32)
        lib.oegproc_build_para_schedule(
            V, T, tr_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
        )
        duv = np.empty((V, 2), dtype=np.int32)
        lib.oegproc_encode_uv_jacobian3d(
            V, pos_c.ctypes.data_as(P_F32), uv_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
            duv.ctypes.data_as(P_I32),
        )
        return duv

    mode, pa, pb, pc = _py_build_schedule(V, tris)
    duv = np.empty((V, 2), dtype=np.int32)
    duv[0, 0], duv[0, 1] = int(uvq[0, 0]), int(uvq[0, 1])
    for v in range(1, V):
        m = int(mode[v])
        if m == 1:
            a = int(pa[v])
            pr0, pr1 = int(uvq[a, 0]), int(uvq[a, 1])
        elif m == 2:
            a, b = int(pa[v]), int(pb[v])
            pr0 = (int(uvq[a, 0]) + int(uvq[b, 0])) >> 1
            pr1 = (int(uvq[a, 1]) + int(uvq[b, 1])) >> 1
        else:
            a, b, c = int(pa[v]), int(pb[v]), int(pc[v])
            ua0, ua1 = int(uvq[a, 0]), int(uvq[a, 1])
            ub0, ub1 = int(uvq[b, 0]), int(uvq[b, 1])
            uc0, uc1 = int(uvq[c, 0]), int(uvq[c, 1])
            du_ab0, du_ab1 = ub0 - ua0, ub1 - ua1
            du_ac0, du_ac1 = uc0 - ua0, uc1 - ua1
            if max(abs(du_ab0), abs(du_ab1), abs(du_ac0), abs(du_ac1)) < 6000:
                ok_j, wab_q14, wac_q14 = _py_compute_jacobian3d_weights_q14(pos_c, a, b, c, v)
            else:
                ok_j = False
            if ok_j:
                pr0 = ua0 + ((wab_q14 * du_ab0 + wac_q14 * du_ac0 + 8192) >> 14)
                pr1 = ua1 + ((wab_q14 * du_ab1 + wac_q14 * du_ac1 + 8192) >> 14)
            else:
                pr0 = ua0 + ub0 - uc0
                pr1 = ua1 + ub1 - uc1
        duv[v, 0] = int(uvq[v, 0]) - pr0
        duv[v, 1] = int(uvq[v, 1]) - pr1
    return duv

def decode_uv_jacobian3d(pos_f32: np.ndarray, duv: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    """GEOM552 Geodesic Hinge-Unfolded 3D->UV Local Affine Jacobian Decoder (C99 + 100% bit-exact Python fallback)."""
    V = len(duv)
    T = len(tris)
    if V == 0:
        return np.zeros((0, 2), dtype=np.int32)
    pos_c = np.ascontiguousarray(pos_f32, dtype=np.float32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_uv_jacobian3d"):
        duv_c = np.ascontiguousarray(duv, dtype=np.int32)
        tr_c = np.ascontiguousarray(tris, dtype=np.int32)
        mode = np.empty(V, dtype=np.uint8)
        pa = np.empty(V, dtype=np.int32)
        pb = np.empty(V, dtype=np.int32)
        pc = np.empty(V, dtype=np.int32)
        lib.oegproc_build_para_schedule(
            V, T, tr_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
        )
        out_q = np.empty((V, 2), dtype=np.int32)
        lib.oegproc_decode_uv_jacobian3d(
            V, pos_c.ctypes.data_as(P_F32), duv_c.ctypes.data_as(P_I32),
            mode.ctypes.data_as(P_U8), pa.ctypes.data_as(P_I32),
            pb.ctypes.data_as(P_I32), pc.ctypes.data_as(P_I32),
            out_q.ctypes.data_as(P_I32),
        )
        return out_q

    mode, pa, pb, pc = _py_build_schedule(V, tris)
    out_q = np.empty((V, 2), dtype=np.int32)
    out_q[0, 0], out_q[0, 1] = int(duv[0, 0]), int(duv[0, 1])
    for v in range(1, V):
        m = int(mode[v])
        if m == 1:
            a = int(pa[v])
            pr0, pr1 = int(out_q[a, 0]), int(out_q[a, 1])
        elif m == 2:
            a, b = int(pa[v]), int(pb[v])
            pr0 = (int(out_q[a, 0]) + int(out_q[b, 0])) >> 1
            pr1 = (int(out_q[a, 1]) + int(out_q[b, 1])) >> 1
        else:
            a, b, c = int(pa[v]), int(pb[v]), int(pc[v])
            ua0, ua1 = int(out_q[a, 0]), int(out_q[a, 1])
            ub0, ub1 = int(out_q[b, 0]), int(out_q[b, 1])
            uc0, uc1 = int(out_q[c, 0]), int(out_q[c, 1])
            du_ab0, du_ab1 = ub0 - ua0, ub1 - ua1
            du_ac0, du_ac1 = uc0 - ua0, uc1 - ua1
            if max(abs(du_ab0), abs(du_ab1), abs(du_ac0), abs(du_ac1)) < 6000:
                ok_j, wab_q14, wac_q14 = _py_compute_jacobian3d_weights_q14(pos_c, a, b, c, v)
            else:
                ok_j = False
            if ok_j:
                pr0 = ua0 + ((wab_q14 * du_ab0 + wac_q14 * du_ac0 + 8192) >> 14)
                pr1 = ua1 + ((wab_q14 * du_ab1 + wac_q14 * du_ac1 + 8192) >> 14)
            else:
                pr0 = ua0 + ub0 - uc0
                pr1 = ua1 + ub1 - uc1
        out_q[v, 0] = int(duv[v, 0]) + pr0
        out_q[v, 1] = int(duv[v, 1]) + pr1
    return out_q

def rasterize_part_visbuf(
    part_id: int,
    sx: np.ndarray,
    sy: np.ndarray,
    cz: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    alpha_u8: Optional[np.ndarray],
    alpha_cutoff_u8: int,
    zbuf: np.ndarray,
    p_buf: np.ndarray,
    t_buf: np.ndarray,
    b1_buf: np.ndarray,
    b2_buf: np.ndarray,
    use_c: bool = True,
) -> None:
    Hr, Wr = zbuf.shape
    V, T = len(sx), len(tris)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None:
        sx_c = np.ascontiguousarray(sx, dtype=np.float32)
        sy_c = np.ascontiguousarray(sy, dtype=np.float32)
        cz_c = np.ascontiguousarray(cz, dtype=np.float32)
        uv_c = np.ascontiguousarray(uv, dtype=np.float32)
        tr_c = np.ascontiguousarray(tris, dtype=np.int32)
        if alpha_u8 is not None:
            al_c = np.ascontiguousarray(alpha_u8, dtype=np.uint8)
            al_ptr = al_c.ctypes.data_as(P_U8)
            Ha, Wa = al_c.shape
        else:
            al_ptr = ctypes.cast(0, P_U8)
            Ha = Wa = 0
        lib.oegproc_rasterize_visbuf(
            part_id, V, T,
            sx_c.ctypes.data_as(P_F32), sy_c.ctypes.data_as(P_F32), cz_c.ctypes.data_as(P_F32),
            uv_c.ctypes.data_as(P_F32), tr_c.ctypes.data_as(P_I32),
            al_ptr, Ha, Wa, int(alpha_cutoff_u8),
            Hr, Wr,
            zbuf.ctypes.data_as(P_F32), p_buf.ctypes.data_as(P_I32),
            t_buf.ctypes.data_as(P_I32), b1_buf.ctypes.data_as(P_F32), b2_buf.ctypes.data_as(P_F32),
        )
        return

    # Pure-Python fallback rasterizer with exact alpha-cutout parity
    if T == 0:
        return
    valid = np.nonzero((cz[tris[:, 0]] > 0.12) & (cz[tris[:, 1]] > 0.12) & (cz[tris[:, 2]] > 0.12))[0]
    for ti in valid:
        i0, i1, i2 = tris[ti]
        x0, y0, d0 = float(sx[i0]), float(sy[i0]), float(cz[i0])
        x1, y1, d1 = float(sx[i1]), float(sy[i1]), float(cz[i1])
        x2, y2, d2 = float(sx[i2]), float(sy[i2]), float(cz[i2])
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-4:
            continue
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(Wr - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(Hr - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        inv_a = 1.0 / area
        px = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :] + 0.5
        py = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None] + 0.5
        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not np.any(inside):
            continue
        iw0, iw1, iw2 = w0 / d0, w1 / d1, w2 / d2
        z = 1.0 / np.maximum(iw0 + iw1 + iw2, 1e-7)
        zs = zbuf[min_y:max_y + 1, min_x:max_x + 1]
        hit = inside & (z < zs)
        if not np.any(hit):
            continue
        b1 = iw1 * z
        b2 = iw2 * z
        if alpha_u8 is not None:
            Ha, Wa = alpha_u8.shape
            b0 = 1.0 - b1 - b2
            uu = np.mod(b0 * float(uv[i0, 0]) + b1 * float(uv[i1, 0]) + b2 * float(uv[i2, 0]), 1.0)
            vv = np.mod(b0 * float(uv[i0, 1]) + b1 * float(uv[i1, 1]) + b2 * float(uv[i2, 1]), 1.0)
            tx = np.clip((uu * (Wa - 1) + 0.5).astype(np.int32), 0, Wa - 1)
            ty = np.clip((vv * (Ha - 1) + 0.5).astype(np.int32), 0, Ha - 1)
            hit = hit & (alpha_u8[ty, tx] >= alpha_cutoff_u8)
            if not np.any(hit):
                continue
        zs[hit] = z[hit]
        p_buf[min_y:max_y + 1, min_x:max_x + 1][hit] = part_id
        t_buf[min_y:max_y + 1, min_x:max_x + 1][hit] = int(ti)
        b1_buf[min_y:max_y + 1, min_x:max_x + 1][hit] = b1[hit]
        b2_buf[min_y:max_y + 1, min_x:max_x + 1][hit] = b2[hit]

_RANS_MAGIC = 0xA3

_RANS_L = 1 << 23

_RANS_NSYM = 63

_RANS_ESC = 62

_PY_RANS_TABLES = None

def _get_py_rans_tables():
    global _PY_RANS_TABLES
    if _PY_RANS_TABLES is not None:
        return _PY_RANS_TABLES
    decay_num = (36, 85, 165, 270, 395, 530, 670, 805, 930, 1040, 1140, 1230, 1310, 1380, 1445, 1505)
    cdf_freq = []
    cdf_start = []
    sym_lut = []
    for ctx in range(16):
        raw = [0] * _RANS_NSYM
        w = 1000000
        r_num = decay_num[ctx]
        raw[0] = w
        for k in range(1, 32):
            w = (w * r_num) >> 11
            if w < 1:
                w = 1
            raw[2 * k - 1] = w
            if 2 * k < _RANS_ESC:
                raw[2 * k] = w
        raw[_RANS_ESC] = 1 if ctx < 6 else (w + 2)
        tot = sum(raw)
        freq = [max(1, (r * 4096) // tot) for r in raw]
        sum_f = sum(freq)
        if sum_f < 4096:
            freq[0] += 4096 - sum_f
        elif sum_f > 4096:
            excess = sum_f - 4096
            for s in range(_RANS_NSYM):
                if excess <= 0:
                    break
                avail = freq[s] - 1 if freq[s] > 1 else 0
                d = avail if avail < excess else excess
                freq[s] -= d
                excess -= d
        start = [0] * _RANS_NSYM
        lut = [0] * 4096
        acc = 0
        for s in range(_RANS_NSYM):
            start[s] = acc
            f = freq[s]
            for j in range(f):
                lut[acc + j] = s
            acc += f
        cdf_freq.append(freq)
        cdf_start.append(start)
        sym_lut.append(lut)
    _PY_RANS_TABLES = (cdf_freq, cdf_start, sym_lut)
    return _PY_RANS_TABLES

def _py_norm_freq8_4096(cnt):
    tot = sum(cnt)
    if tot == 0:
        return [4089, 1, 1, 1, 1, 1, 1, 1]
    best_i = 0
    best_c = 0
    freq = [1] * 8
    for i in range(8):
        if cnt[i] >= best_c:
            best_c = cnt[i]
            best_i = i
        f = (cnt[i] * 4096) // tot
        freq[i] = f if f >= 1 else 1
    sum_f = sum(freq)
    if sum_f < 4096:
        freq[best_i] += 4096 - sum_f
    elif sum_f > 4096:
        excess = sum_f - 4096
        for step in range(8):
            if excess <= 0:
                break
            idx = (best_i + step) & 7
            avail = freq[idx] - 1 if freq[idx] > 1 else 0
            d = avail if avail < excess else excess
            freq[idx] -= d
            excess -= d
    return freq

def upsample_int_grid_nearest(prev_q_chw: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """100% pure-integer `O(1)` gather upsampler `(y * H_prev) // H` for Cool-chic `IFCE` inter-level context."""
    _, hp, wp = prev_q_chw.shape
    yi = (np.arange(target_h, dtype=np.int64) * hp) // target_h
    xi = (np.arange(target_w, dtype=np.int64) * wp) // target_w
    return np.ascontiguousarray(prev_q_chw[:, yi, :][:, :, xi], dtype=np.int16)

def fit_causal_arm_weights_q8(
    q_chw: np.ndarray,
    coarse_chw: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Solves a closed-form 6x6 Ridge regression (`Q8` fixed-point `256 = 1.0`) over active `8x8` blocks
    to find optimal integer causal autoregressive weights `[w_L, w_U, w_UL, w_UR, w_C0, w_CF]`.
    """
    C, H, W = q_chw.shape
    q = q_chw.astype(np.float32)
    # Vectorized neighbor shifts
    qL = np.zeros_like(q); qL[:, :, 1:] = q[:, :, :-1]
    qU = np.zeros_like(q); qU[:, 1:, :] = q[:, :-1, :]
    qUL = np.zeros_like(q); qUL[:, 1:, 1:] = q[:, :-1, :-1]
    qUR = np.zeros_like(q); qUR[:, 1:, :-1] = q[:, :-1, 1:]; qUR[:, 1:, -1] = q[:, :-1, -1]
    qC0 = np.zeros_like(q)
    if C > 1:
        qC0[1:] = q[:-1]
    if coarse_chw is not None and coarse_chw.size > 0:
        cp = coarse_chw.shape[0]
        c_idx = np.minimum(np.arange(C), cp - 1)
        qCF = coarse_chw[c_idx].astype(np.float32)
    else:
        qCF = np.zeros_like(q)

    # Mask to active 8x8 blocks only
    BH, BW = (H + 7) // 8, (W + 7) // 8
    act_mask = np.zeros((C, H, W), dtype=bool)
    for c in range(C):
        for by in range(BH):
            y0, y1 = by * 8, min(H, by * 8 + 8)
            for bx in range(BW):
                x0, x1 = bx * 8, min(W, bx * 8 + 8)
                if np.any(q_chw[c, y0:y1, x0:x1] != 0):
                    act_mask[c, y0:y1, x0:x1] = True

    n_act = int(act_mask.sum())
    if n_act < 32:
        return np.zeros(6, dtype=np.int16)

    X = np.stack([qL[act_mask], qU[act_mask], qUL[act_mask], qUR[act_mask], qC0[act_mask], qCF[act_mask]], axis=-1)
    y = q[act_mask]
    if len(y) > 32768:
        step = len(y) // 32768
        X = X[::step]
        y = y[::step]

    XtX = (X.T @ X).astype(np.float64) + np.eye(6, dtype=np.float64) * max(4.0, float(len(y)) * 1e-3)
    Xty = (X.T @ y).astype(np.float64)
    try:
        w = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        return np.zeros(6, dtype=np.int16)
    if coarse_chw is None or coarse_chw.size == 0:
        w[5] = 0.0
    if C <= 1:
        w[4] = 0.0
    w_q8 = np.clip(np.round(w * 256.0), -384, 384).astype(np.int16)
    return w_q8

def encode_rans_arm(
    q_chw: np.ndarray,
    weights_q8: np.ndarray,
    coarse_chw: Optional[np.ndarray] = None,
    use_c: bool = True,
) -> bytes:
    """Encodes `int16 [C, H, W]` via Discardable 8x8 Hyperlatent + 6-tap Integer ARM + 32-bit rANS."""
    import struct

    q_c = np.ascontiguousarray(q_chw, dtype=np.int16)
    C, H, W = q_c.shape
    w_c = np.ascontiguousarray(weights_q8, dtype=np.int16)
    assert w_c.shape == (6,)

    has_coarse = coarse_chw is not None and coarse_chw.size > 0
    if has_coarse:
        cf_c = np.ascontiguousarray(coarse_chw, dtype=np.int16)
        assert cf_c.shape[1:] == (H, W)
        c_coarse = int(cf_c.shape[0])
    else:
        cf_c = None
        c_coarse = 0

    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_rans_arm_encode"):
        out_cap = max(1024, C * H * W * 5 + 1024)
        out_buf = np.empty(out_cap, dtype=np.uint8)
        cf_ptr = cf_c.ctypes.data_as(P_I16) if cf_c is not None else ctypes.cast(0, P_I16)
        n_written = int(lib.oegproc_rans_arm_encode(
            C, H, W,
            q_c.ctypes.data_as(P_I16),
            c_coarse, cf_ptr,
            w_c.ctypes.data_as(P_I16),
            out_buf.ctypes.data_as(P_U8),
            out_cap,
        ))
        if n_written <= 0:
            raise RuntimeError(f"oegproc_rans_arm_encode failed with code {n_written}")
        return out_buf[:n_written].tobytes()

    # 100% Bit-Exact Pure-Python Fallback
    cdf_freq, cdf_start, _ = _get_py_rans_tables()
    BH, BW = (H + 7) >> 3, (W + 7) >> 3
    n_blk = C * BH * BW
    h_blk = [0] * n_blk
    res_buf = np.zeros((C, H, W), dtype=np.int16)
    w0, w1, w2, w3, w4, w5 = [int(v) for v in w_c]

    all_w_zero = (w0 == 0 and w1 == 0 and w2 == 0 and w3 == 0 and w4 == 0 and w5 == 0)
    for c in range(C):
        if all_w_zero:
            res_buf[c] = q_c[c]
        else:
            qc = q_c[c].tolist()
            qp_c = q_c[c - 1].tolist() if c > 0 else None
            qcf = cf_c[min(c, c_coarse - 1)].tolist() if has_coarse else None
            rc = [[0] * W for _ in range(H)]
            for y in range(H):
                q_row = qc[y]
                q_up = qc[y - 1] if y > 0 else None
                qp_row = qp_c[y] if qp_c is not None else None
                qcf_row = qcf[y] if qcf is not None else None
                r_row = rc[y]
                for x in range(W):
                    qL = q_row[x - 1] if x > 0 else 0
                    qU = q_up[x] if q_up is not None else 0
                    qUL = q_up[x - 1] if (q_up is not None and x > 0) else 0
                    qUR = (q_up[x + 1] if (x + 1 < W) else q_up[x]) if q_up is not None else 0
                    qC0 = qp_row[x] if qp_row is not None else 0
                    qCF = qcf_row[x] if qcf_row is not None else 0
                    acc = w0 * qL + w1 * qU + w2 * qUL + w3 * qUR + w4 * qC0 + w5 * qCF
                    pred = (acc + 128) >> 8
                    if pred < -255:
                        pred = -255
                    elif pred > 255:
                        pred = 255
                    r_row[x] = q_row[x] - pred
            res_buf[c] = np.asarray(rc, dtype=np.int16)

        b_off_c = c * BH
        for by in range(BH):
            y0, y1 = by << 3, min(H, (by << 3) + 8)
            for bx in range(BW):
                b_idx = (b_off_c + by) * BW + bx
                x0, x1 = bx << 3, min(W, (bx << 3) + 8)
                sub = np.abs(res_buf[c, y0:y1, x0:x1].astype(np.int32))
                s_abs = int(sub.sum())
                if s_abs == 0:
                    h_blk[b_idx] = 0
                    continue
                cnt = (y1 - y0) * (x1 - x0)
                m_q8 = (s_abs << 8) // max(cnt, 1)
                if m_q8 < 20:
                    hv = 1
                elif m_q8 < 56:
                    hv = 2
                elif m_q8 < 136:
                    hv = 3
                elif m_q8 < 300:
                    hv = 4
                elif m_q8 < 680:
                    hv = 5
                elif m_q8 < 1500:
                    hv = 6
                else:
                    hv = 7
                h_blk[b_idx] = hv

    cnt_h = [0] * 8
    ctx_list = []
    sym_list = []
    for i in range(n_blk):
        prev_h = h_blk[i - 1] if i > 0 else 0
        dh = (h_blk[i] - prev_h) & 7
        cnt_h[dh] += 1
        ctx_list.append(16)
        sym_list.append(dh)

    freq_h = _py_norm_freq8_4096(cnt_h)
    start_h = [0] * 8
    acc_h = 0
    for i in range(8):
        start_h[i] = acc_h
        acc_h += freq_h[i]

    esc_list = []
    for c in range(C):
        rc = res_buf[c].tolist()
        b_off_c = c * BH
        for y in range(H):
            by = y >> 3
            r_row = rc[y]
            r_up = rc[y - 1] if y > 0 else None
            for x in range(W):
                h = h_blk[(b_off_c + by) * BW + (x >> 3)]
                if h == 0:
                    continue
                rL = abs(r_row[x - 1]) if x > 0 else 0
                rU = abs(r_up[x]) if r_up is not None else 0
                act_nb = rL + rU
                nb_off = 0 if act_nb == 0 else (1 if act_nb <= 2 else (2 if act_nb <= 6 else 3))
                ctx = (h - 1) * 2 + nb_off
                if ctx > 15:
                    ctx = 15
                r = r_row[x]
                zz = (2 * r) if r >= 0 else (-2 * r - 1)
                ctx_list.append(ctx)
                if zz < _RANS_ESC:
                    sym_list.append(zz)
                else:
                    sym_list.append(_RANS_ESC)
                    esc_list.append(min(65535, zz))

    out_rev = bytearray()
    state = _RANS_L
    for i in range(len(sym_list) - 1, -1, -1):
        ctx = ctx_list[i]
        s = sym_list[i]
        if ctx == 16:
            freq = freq_h[s]
            start = start_h[s]
        else:
            freq = cdf_freq[ctx][s]
            start = cdf_start[ctx][s]
        x_max = ((_RANS_L >> 12) << 8) * freq
        while state >= x_max:
            out_rev.append(state & 0xFF)
            state >>= 8
        state = ((state // freq) << 12) + (state % freq) + start

    out_rev.reverse()
    rans_stream = struct.pack("<I", state) + bytes(out_rev)
    hdr = (
        struct.pack("<BBHHB", _RANS_MAGIC, C, H, W, 1 if has_coarse else 0)
        + w_c.astype("<i2").tobytes()
        + np.asarray(freq_h, dtype="<u2").tobytes()
        + struct.pack("<II", len(rans_stream), len(esc_list))
    )
    esc_bytes = np.asarray(esc_list, dtype="<u2").tobytes() if esc_list else b""
    return hdr + rans_stream + esc_bytes

def decode_rans_arm(
    buf: Union[bytes, bytearray, memoryview],
    offset: int,
    C: int,
    H: int,
    W: int,
    coarse_chw: Optional[np.ndarray] = None,
    use_c: bool = True,
) -> Tuple[np.ndarray, int]:
    """Zero-PyTorch decoder for `RANS_ARM_BLOB` (`C99` fast path + 100% identical pure-Python fallback)."""
    import struct

    if offset < 0 or C <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"Invalid RANS_ARM arguments: offset={offset}, shape=({C},{H},{W})")
    mv = memoryview(buf)[offset:]
    if len(mv) < 47 or mv[0] != _RANS_MAGIC:
        raise ValueError(f"Invalid RANS_ARM magic at offset {offset}: {mv[0] if len(mv) else None}")

    rans_bytes, n_esc = struct.unpack_from("<II", mv, 35)
    blob_len = 43 + int(rans_bytes) + int(n_esc) * 2
    if int(rans_bytes) < 4 or blob_len > len(mv):
        raise ValueError("Truncated RANS_ARM stream")

    has_coarse = coarse_chw is not None and coarse_chw.size > 0
    if has_coarse:
        cf_c = np.ascontiguousarray(coarse_chw, dtype=np.int16)
        if cf_c.ndim != 3 or cf_c.shape[1:] != (H, W):
            raise ValueError(f"Invalid RANS_ARM coarse shape: {cf_c.shape} vs (*, {H}, {W})")
        c_coarse = int(cf_c.shape[0])
    else:
        cf_c = None
        c_coarse = 0

    out_q = np.zeros((C, H, W), dtype=np.int16)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_rans_arm_decode"):
        raw_arr = np.frombuffer(mv[:blob_len], dtype=np.uint8)
        cf_ptr = cf_c.ctypes.data_as(P_I16) if cf_c is not None else ctypes.cast(0, P_I16)
        rc = int(lib.oegproc_rans_arm_decode(
            raw_arr.ctypes.data_as(P_U8),
            blob_len,
            c_coarse,
            cf_ptr,
            C, H, W,
            out_q.ctypes.data_as(P_I16),
        ))
        if rc <= 0:
            raise ValueError(f"oegproc_rans_arm_decode failed with code {rc}")
        return out_q, offset + rc

    # 100% Bit-Exact Pure-Python Fallback Decoder
    cdf_freq, cdf_start, sym_lut = _get_py_rans_tables()
    _, c_hdr, h_hdr, w_hdr, flags = struct.unpack_from("<BBHHB", mv, 0)
    if (c_hdr, h_hdr, w_hdr) != (C, H, W):
        raise ValueError(f"RANS_ARM shape mismatch: {(c_hdr, h_hdr, w_hdr)} vs {(C, H, W)}")
    w0, w1, w2, w3, w4, w5 = [int(v) for v in struct.unpack_from("<6h", mv, 7)]
    freq_h = list(struct.unpack_from("<8H", mv, 19))
    start_h = [0] * 8
    lut_h = [0] * 4096
    acc_h = 0
    for k in range(8):
        f = freq_h[k]
        if f == 0 or acc_h + f > 4096:
            raise ValueError("Corrupted RANS_ARM block-entropy frequency table")
        start_h[k] = acc_h
        for j in range(f):
            lut_h[acc_h + j] = k
        acc_h += f
    if acc_h != 4096:
        raise ValueError("RANS_ARM block-entropy frequencies do not sum to 4096")

    ptr = 43
    ptr_end = 43 + int(rans_bytes)
    esc_off = ptr_end
    esc_idx = 0

    (state,) = struct.unpack_from("<I", mv, ptr)
    ptr += 4

    BH, BW = (H + 7) >> 3, (W + 7) >> 3
    n_blk = C * BH * BW
    h_blk = [0] * n_blk
    prev_h = 0
    for i in range(n_blk):
        slot = state & 0xFFF
        dh = lut_h[slot]
        state = freq_h[dh] * (state >> 12) + slot - start_h[dh]
        while state < _RANS_L and ptr < ptr_end:
            state = ((state << 8) | mv[ptr]) & 0xFFFFFFFF
            ptr += 1
        prev_h = (prev_h + dh) & 7
        h_blk[i] = prev_h

    use_cf = ((flags & 1) != 0) and has_coarse
    for c in range(C):
        qc = [[0] * W for _ in range(H)]
        rc = [[0] * W for _ in range(H)]
        qp_c = out_q[c - 1].tolist() if c > 0 else None
        qcf = cf_c[min(c, c_coarse - 1)].tolist() if use_cf else None
        b_off_c = c * BH
        for y in range(H):
            by = y >> 3
            q_row = qc[y]
            q_up = qc[y - 1] if y > 0 else None
            r_row = rc[y]
            r_up = rc[y - 1] if y > 0 else None
            qp_row = qp_c[y] if qp_c is not None else None
            qcf_row = qcf[y] if qcf is not None else None
            all_w_zero = (w0 == 0 and w1 == 0 and w2 == 0 and w3 == 0 and w4 == 0 and w5 == 0)
            for x in range(W):
                h = h_blk[(b_off_c + by) * BW + (x >> 3)]
                r = 0
                if h != 0:
                    rL = abs(r_row[x - 1]) if x > 0 else 0
                    rU = abs(r_up[x]) if r_up is not None else 0
                    act_nb = rL + rU
                    nb_off = 0 if act_nb == 0 else (1 if act_nb <= 2 else (2 if act_nb <= 6 else 3))
                    ctx = (h - 1) * 2 + nb_off
                    if ctx > 15:
                        ctx = 15

                    slot = state & 0xFFF
                    s = sym_lut[ctx][slot]
                    state = cdf_freq[ctx][s] * (state >> 12) + slot - cdf_start[ctx][s]
                    while state < _RANS_L and ptr < ptr_end:
                        state = ((state << 8) | mv[ptr]) & 0xFFFFFFFF
                        ptr += 1

                    if s < _RANS_ESC:
                        zz = s
                    else:
                        if esc_idx >= int(n_esc):
                            raise ValueError("RANS_ARM escape buffer underflow")
                        (zz,) = struct.unpack_from("<H", mv, esc_off + esc_idx * 2)
                        esc_idx += 1
                    r = (zz >> 1) if ((zz & 1) == 0) else -((zz + 1) >> 1)
                    r_row[x] = r
                elif all_w_zero:
                    continue

                if all_w_zero:
                    q_row[x] = r
                else:
                    qL = q_row[x - 1] if x > 0 else 0
                    qU = q_up[x] if q_up is not None else 0
                    qUL = q_up[x - 1] if (q_up is not None and x > 0) else 0
                    qUR = (q_up[x + 1] if (x + 1 < W) else q_up[x]) if q_up is not None else 0
                    qC0 = qp_row[x] if qp_row is not None else 0
                    qCF = qcf_row[x] if qcf_row is not None else 0
                    acc = w0 * qL + w1 * qU + w2 * qUL + w3 * qUR + w4 * qC0 + w5 * qCF
                    pred = (acc + 128) >> 8
                    if pred < -255:
                        pred = -255
                    elif pred > 255:
                        pred = 255
                    q_row[x] = pred + r
        out_q[c] = np.asarray(qc, dtype=np.int16)

    del h_blk
    return out_q, offset + blob_len

def select_best_arm_rans_stream(
    q_chw: np.ndarray,
    coarse_chw: Optional[np.ndarray] = None,
    use_c: bool = True,
) -> bytes:
    """
    Compares zero-predictor, 2D Lorenzo, and Ridge-fitted 6-tap Q8 ARM+IFCE under exact rANS encoding,
    returning the shortest bit-exact `RANS_ARM_BLOB`.
    """
    cand_weights = [
        np.zeros(6, dtype=np.int16),
        np.array([256, 256, -256, 0, 0, 0], dtype=np.int16),
        fit_causal_arm_weights_q8(q_chw, coarse_chw=coarse_chw),
    ]
    best_blob = None
    for w in cand_weights:
        blob = encode_rans_arm(q_chw, w, coarse_chw=coarse_chw, use_c=use_c)
        if best_blob is None or len(blob) < len(best_blob):
            best_blob = blob
    return best_blob

def unpack_sparse_int_grid_fast(
    buf: bytes,
    offset: int = 0,
    pred_mode: int = 0,
    use_c: bool = True,
) -> Tuple[np.ndarray, int]:
    """Bit-exact C99 fast path (`oegproc_unpack_sparse_int_grid_i16`) + Python fallback for sparse 8x8 bitplanes."""
    if offset < 0 or len(buf) - offset < 6:
        raise ValueError("Truncated sparse_int_grid header")
    mv = memoryview(buf)[offset:]
    C, H, W = np.frombuffer(mv, dtype="<u2", count=3, offset=0)
    C, H, W = int(C), int(H), int(W)
    if C <= 0 or H <= 0 or W <= 0 or (H % 8 != 0) or (W % 8 != 0):
        raise ValueError(f"Invalid sparse_int_grid shape: ({C}, {H}, {W})")
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_unpack_sparse_int_grid_i16"):
        out = np.empty((C, H, W), dtype=np.int16)
        raw_arr = np.frombuffer(mv, dtype=np.uint8)
        consumed = int(lib.oegproc_unpack_sparse_int_grid_i16(
            raw_arr.ctypes.data_as(P_U8),
            len(mv),
            C, H, W,
            int(pred_mode),
            out.ctypes.data_as(P_I16),
        ))
        if consumed <= 0:
            raise ValueError(f"oegproc_unpack_sparse_int_grid_i16 failed with code {consumed}")
        return out, offset + consumed

    from .bitstream import unpack_sparse_int_grid
    try:
        dq, end_p = unpack_sparse_int_grid(buf, offset)
    except Exception as exc:
        raise ValueError(f"Malformed sparse_int_grid stream: {exc}") from exc
    if pred_mode == 1:
        q = dq.astype(np.int32)
        np.cumsum(q, axis=2, out=q)
        return q.astype(np.int16), end_p
    if pred_mode == 2:
        q = dq.astype(np.int32)
        np.cumsum(q, axis=1, out=q)
        np.cumsum(q, axis=2, out=q)
        return q.astype(np.int16), end_p
    return dq, end_p

def unpack_coo_delta_fast(
    raw_coo: bytes,
    C: int,
    H: int,
    W: int,
    use_c: bool = True,
) -> np.ndarray:
    """Bit-exact C99 fast path (`oegproc_unpack_coo_delta_i16`) + Python fallback for `ARM_GRID_SPARSE_COO_ZSTD`."""
    if len(raw_coo) < 4 or C <= 0 or H <= 0 or W <= 0:
        raise ValueError("Invalid COO delta arguments or truncated header")
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_unpack_coo_delta_i16"):
        out = np.empty((C, H, W), dtype=np.int16)
        arr = np.frombuffer(raw_coo, dtype=np.uint8)
        rc = int(lib.oegproc_unpack_coo_delta_i16(
            arr.ctypes.data_as(P_U8), len(raw_coo), int(C), int(H), int(W), out.ctypes.data_as(P_I16)
        ))
        if rc != 0:
            raise ValueError(f"oegproc_unpack_coo_delta_i16 failed with code {rc}")
        return out

    import struct
    (n_pts,) = struct.unpack_from("<I", raw_coo, 0)
    n_pts = int(n_pts)
    if 4 + n_pts * (4 + C) > len(raw_coo):
        raise ValueError("Truncated COO delta payload")
    out = np.zeros((C, H * W), dtype=np.int16)
    if n_pts > 0:
        b4 = np.frombuffer(raw_coo, dtype=np.uint8, count=4 * n_pts, offset=4).reshape(4, n_pts)
        d_u32 = np.ascontiguousarray(b4.T).view("<u4").ravel()
        lin_idx = np.cumsum(d_u32, dtype=np.uint64)
        valid = lin_idx < np.uint64(H * W)
        vals = np.frombuffer(raw_coo, dtype=np.int8, count=C * n_pts, offset=4 + 4 * n_pts).reshape(C, n_pts)
        out[:, lin_idx[valid].astype(np.intp)] = vals[:, valid].astype(np.int16)
    return out.reshape(C, H, W)

_BC7_W4_NP = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], dtype=np.int32)

def encode_bc7_mode6(img_hwc: np.ndarray, use_c: bool = True) -> np.ndarray:
    """Encodes `float32 [H, W, 3 or 4]` in `[0, 1]` to hardware `BC7 Mode 6` (`[(H+3)//4, (W+3)//4, 16] uint8`)."""
    arr = np.ascontiguousarray(img_hwc, dtype=np.float32)
    H, W, ch = arr.shape
    assert ch in (3, 4)
    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    out = np.empty((by_cnt, bx_cnt, 16), dtype=np.uint8)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_bc7_mode6_rgba"):
        lib.oegproc_encode_bc7_mode6_rgba(arr.ctypes.data_as(P_F32), W, H, ch, out.ctypes.data_as(P_U8))
        return out

    # Vectorized pure-NumPy BC7 Mode 6 fallback
    pad = np.zeros((by_cnt * 4, bx_cnt * 4, 4), dtype=np.float32)
    pad[..., 3] = 1.0
    pad[:H, :W, :ch] = np.clip(arr, 0.0, 1.0)
    if H < by_cnt * 4:
        pad[H:, :, :] = pad[H - 1:H, :, :]
    if W < bx_cnt * 4:
        pad[:, W:, :] = pad[:, W - 1:W, :]
    blks = pad.reshape(by_cnt, 4, bx_cnt, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    e0f = blks.min(axis=1)
    e1f = blks.max(axis=1)
    q0 = np.clip(np.round((e0f * 255.0 - 1.0) * 0.5), 0, 127).astype(np.uint64)
    q1 = np.clip(np.round((e1f * 255.0 - 1.0) * 0.5), 0, 127).astype(np.uint64)
    e0_8 = ((q0 << 1) | 1).astype(np.float32)
    e1_8 = ((q1 << 1) | 1).astype(np.float32)
    dv = e1_8 - e0_8
    dl2 = np.maximum((dv * dv).sum(axis=-1, keepdims=True), 1e-4)
    t = np.clip(((blks * 255.0 - e0_8[:, None, :]) * dv[:, None, :]).sum(axis=-1) / dl2, 0.0, 1.0)
    idx = np.clip(np.round(t * 15.0), 0, 15).astype(np.uint64)
    swap = (idx[:, 0] & 8) != 0
    if np.any(swap):
        q0[swap], q1[swap] = q1[swap].copy(), q0[swap].copy()
        idx[swap] = 15 - idx[swap]
    lo = (
        np.uint64(0x40)
        | (q0[:, 0] << np.uint64(7)) | (q1[:, 0] << np.uint64(14))
        | (q0[:, 1] << np.uint64(21)) | (q1[:, 1] << np.uint64(28))
        | (q0[:, 2] << np.uint64(35)) | (q1[:, 2] << np.uint64(42))
        | (q0[:, 3] << np.uint64(49)) | (q1[:, 3] << np.uint64(56))
        | (np.uint64(1) << np.uint64(63))
    )
    hi = np.uint64(1) | ((idx[:, 0] & np.uint64(7)) << np.uint64(1))
    for i in range(1, 16):
        hi = hi | ((idx[:, i] & np.uint64(15)) << np.uint64(4 * i))
    u64_pair = np.stack([lo, hi], axis=-1).astype("<u8")
    return np.frombuffer(u64_pair.tobytes(), dtype=np.uint8).reshape(by_cnt, bx_cnt, 16).copy()

def decode_bc7_mode6(bc7_u8: np.ndarray, W: int, H: int, channels: int = 3, use_c: bool = True) -> np.ndarray:
    """Decodes hardware `BC7 Mode 6` bytes back to `float32 [H, W, 3 or 4]`."""
    if W <= 0 or H <= 0 or channels not in (3, 4):
        raise ValueError(f"Invalid BC7 decode shape: W={W}, H={H}, channels={channels}")
    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    need_bytes = by_cnt * bx_cnt * 16
    raw = np.ascontiguousarray(bc7_u8, dtype=np.uint8)
    if raw.size < need_bytes:
        raise ValueError(f"Truncated BC7 buffer: have {raw.size}B, need {need_bytes}B")
    out = np.empty((H, W, channels), dtype=np.float32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_bc7_mode6_rgba"):
        lib.oegproc_decode_bc7_mode6_rgba(raw.ctypes.data_as(P_U8), int(W), int(H), int(channels), out.ctypes.data_as(P_F32))
        return out

    u64 = np.frombuffer(raw.ravel()[:need_bytes].tobytes(), dtype="<u8").reshape(-1, 2)
    lo, hi = u64[:, 0], u64[:, 1]
    p0 = ((lo >> np.uint64(63)) & np.uint64(1)).astype(np.int32)
    p1 = (hi & np.uint64(1)).astype(np.int32)
    e0 = np.stack([(((lo >> np.uint64(7 + 14 * c)) & np.uint64(0x7F)).astype(np.int32) << 1) | p0 for c in range(4)], axis=-1)
    e1 = np.stack([(((lo >> np.uint64(14 + 14 * c)) & np.uint64(0x7F)).astype(np.int32) << 1) | p1 for c in range(4)], axis=-1)
    idx_list = [((hi >> np.uint64(1)) & np.uint64(7)).astype(np.int32)]
    for i in range(1, 16):
        idx_list.append(((hi >> np.uint64(4 * i)) & np.uint64(15)).astype(np.int32))
    idx = np.stack(idx_list, axis=-1)
    w = _BC7_W4_NP[idx][..., None]
    px = (((64 - w) * e0[:, None, :] + w * e1[:, None, :] + 32) >> 6).astype(np.float32) / np.float32(255.0)
    full = px.reshape(by_cnt, bx_cnt, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(by_cnt * 4, bx_cnt * 4, 4)
    return full[:H, :W, :channels].copy()

def encode_bc5_rg(rg_hwc: np.ndarray, use_c: bool = True) -> np.ndarray:
    """Encodes `float32 [H, W, 2]` Normal XY in `[0, 1]` to hardware `BC5 UNORM` (`[(H+3)//4, (W+3)//4, 16] uint8`)."""
    arr = np.ascontiguousarray(rg_hwc, dtype=np.float32)
    H, W, _ = arr.shape
    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    out = np.empty((by_cnt, bx_cnt, 16), dtype=np.uint8)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_bc5_rg"):
        lib.oegproc_encode_bc5_rg(arr.ctypes.data_as(P_F32), W, H, out.ctypes.data_as(P_U8))
        return out

    pad = np.zeros((by_cnt * 4, bx_cnt * 4, 2), dtype=np.float32)
    pad[:H, :W] = np.clip(arr, 0.0, 1.0)
    if H < by_cnt * 4:
        pad[H:] = pad[H - 1:H]
    if W < bx_cnt * 4:
        pad[:, W:] = pad[:, W - 1:W]
    blks = pad.reshape(by_cnt, 4, bx_cnt, 4, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 2)
    lin_to_bc4 = np.array([0, 2, 3, 4, 5, 6, 7, 1], dtype=np.uint64)
    out_flat = np.zeros((blks.shape[0], 16), dtype=np.uint8)
    for ch in range(2):
        v = blks[:, :, ch]
        e0 = np.clip(np.round(v.max(axis=1) * 255.0), 0, 255).astype(np.uint8)
        e1 = np.clip(np.round(v.min(axis=1) * 255.0), 0, 255).astype(np.uint8)
        span = np.maximum((e0.astype(np.float32) - e1.astype(np.float32)) / 255.0, 1e-6)
        lk = np.clip(np.round(np.clip((e0.astype(np.float32)[:, None] / 255.0 - v) / span[:, None], 0.0, 1.0) * 7.0), 0, 7).astype(np.int32)
        wk = np.where((e0 == e1)[:, None], np.uint64(0), lin_to_bc4[lk])
        bits = np.zeros(blks.shape[0], dtype=np.uint64)
        for i in range(16):
            bits |= wk[:, i] << np.uint64(3 * i)
        base = ch * 8
        out_flat[:, base + 0] = e0
        out_flat[:, base + 1] = e1
        for b in range(6):
            out_flat[:, base + 2 + b] = ((bits >> np.uint64(8 * b)) & np.uint64(0xFF)).astype(np.uint8)
    return out_flat.reshape(by_cnt, bx_cnt, 16)

def decode_bc5_rg(bc5_u8: np.ndarray, W: int, H: int, use_c: bool = True) -> np.ndarray:
    """Decodes hardware `BC5 UNORM` bytes back to `float32 [H, W, 2]`."""
    if W <= 0 or H <= 0:
        raise ValueError(f"Invalid BC5 decode shape: W={W}, H={H}")
    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    need_bytes = by_cnt * bx_cnt * 16
    raw = np.ascontiguousarray(bc5_u8, dtype=np.uint8)
    if raw.size < need_bytes:
        raise ValueError(f"Truncated BC5 buffer: have {raw.size}B, need {need_bytes}B")
    out = np.empty((H, W, 2), dtype=np.float32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_bc5_rg"):
        lib.oegproc_decode_bc5_rg(raw.ctypes.data_as(P_U8), int(W), int(H), out.ctypes.data_as(P_F32))
        return out

    blks = raw.ravel()[:need_bytes].reshape(-1, 16)
    rec = np.empty((blks.shape[0], 16, 2), dtype=np.float32)
    for ch in range(2):
        sub = blks[:, ch * 8:(ch + 1) * 8]
        e0 = sub[:, 0].astype(np.int32)
        e1 = sub[:, 1].astype(np.int32)
        pal = np.zeros((blks.shape[0], 8), dtype=np.float32)
        pal[:, 0] = e0 / 255.0
        pal[:, 1] = e1 / 255.0
        gt = e0 > e1
        for k in range(1, 7):
            pal[gt, k + 1] = (((7 - k) * e0[gt] + k * e1[gt]) // 7) / 255.0
        le = ~gt
        for k in range(1, 5):
            pal[le, k + 1] = (((5 - k) * e0[le] + k * e1[le]) // 5) / 255.0
        pal[le, 6] = 0.0
        pal[le, 7] = 1.0
        bits = np.zeros(blks.shape[0], dtype=np.uint64)
        for b in range(6):
            bits |= sub[:, 2 + b].astype(np.uint64) << np.uint64(8 * b)
        rows = np.arange(blks.shape[0])
        for i in range(16):
            code = ((bits >> np.uint64(3 * i)) & np.uint64(7)).astype(np.int32)
            rec[:, i, ch] = pal[rows, code]
    return rec.reshape(by_cnt, bx_cnt, 4, 4, 2).transpose(0, 2, 1, 3, 4).reshape(by_cnt * 4, bx_cnt * 4, 2)[:H, :W].copy()

def encode_bc1_orm(orm_hwc: np.ndarray, use_c: bool = True) -> np.ndarray:
    """Encodes `float32 [H, W, 3]` `[ao, rough, metal]` to hardware `BC1` (`[(H+3)//4, (W+3)//4, 8] uint8`) with 0 dielectric leak."""
    arr = np.ascontiguousarray(orm_hwc, dtype=np.float32)
    H, W, _ = arr.shape
    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    out = np.empty((by_cnt, bx_cnt, 8), dtype=np.uint8)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_bc1_orm"):
        lib.oegproc_encode_bc1_orm(arr.ctypes.data_as(P_F32), W, H, out.ctypes.data_as(P_U8))
        return out

    pad = np.zeros((by_cnt * 4, bx_cnt * 4, 3), dtype=np.float32)
    pad[:H, :W] = np.clip(arr, 0.0, 1.0)
    if H < by_cnt * 4:
        pad[H:] = pad[H - 1:H]
    if W < bx_cnt * 4:
        pad[:, W:] = pad[:, W - 1:W]
    blks = pad.reshape(by_cnt, 4, bx_cnt, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    e0 = blks.min(axis=1)
    e1 = blks.max(axis=1)
    e0[:, 2] = np.where(e0[:, 2] <= 0.008, 0.0, e0[:, 2])
    e1[:, 2] = np.where(e1[:, 2] <= 0.008, 0.0, e1[:, 2])
    c0 = (
        (np.clip(np.round(e1[:, 0] * 31.0), 0, 31).astype(np.uint16) << 11)
        | (np.clip(np.round(e1[:, 1] * 63.0), 0, 63).astype(np.uint16) << 5)
        | np.clip(np.round(e1[:, 2] * 31.0), 0, 31).astype(np.uint16)
    )
    c1 = (
        (np.clip(np.round(e0[:, 0] * 31.0), 0, 31).astype(np.uint16) << 11)
        | (np.clip(np.round(e0[:, 1] * 63.0), 0, 63).astype(np.uint16) << 5)
        | np.clip(np.round(e0[:, 2] * 31.0), 0, 31).astype(np.uint16)
    )
    sw = c0 < c1
    c0[sw], c1[sw] = c1[sw], c0[sw]
    r0 = (((c0 >> 11) & 31) << 3) | (((c0 >> 11) & 31) >> 2)
    g0 = (((c0 >> 5) & 63) << 2) | (((c0 >> 5) & 63) >> 4)
    b0 = ((c0 & 31) << 3) | ((c0 & 31) >> 2)
    r1 = (((c1 >> 11) & 31) << 3) | (((c1 >> 11) & 31) >> 2)
    g1 = (((c1 >> 5) & 63) << 2) | (((c1 >> 5) & 63) >> 4)
    b1 = ((c1 & 31) << 3) | ((c1 & 31) >> 2)
    p0 = np.stack([r0, g0, b0], axis=-1).astype(np.int32)
    p1 = np.stack([r1, g1, b1], axis=-1).astype(np.int32)
    pal = np.stack([p0, p1, (2 * p0 + p1) // 3, (p0 + 2 * p1) // 3], axis=1).astype(np.float32) / 255.0
    diff = blks[:, :, None, :] - pal[:, None, :, :]
    err = diff[..., 0] ** 2 + 1.5 * (diff[..., 1] ** 2) + 2.0 * (diff[..., 2] ** 2)
    best_k = np.where((c0 == c1)[:, None], 0, np.argmin(err, axis=2)).astype(np.uint32)
    idx32 = np.zeros(blks.shape[0], dtype=np.uint32)
    for i in range(16):
        idx32 |= best_k[:, i] << np.uint32(2 * i)
    out_flat = np.empty((blks.shape[0], 8), dtype=np.uint8)
    out_flat[:, 0:2] = np.frombuffer(c0.astype("<u2").tobytes(), dtype=np.uint8).reshape(-1, 2)
    out_flat[:, 2:4] = np.frombuffer(c1.astype("<u2").tobytes(), dtype=np.uint8).reshape(-1, 2)
    out_flat[:, 4:8] = np.frombuffer(idx32.astype("<u4").tobytes(), dtype=np.uint8).reshape(-1, 4)
    return out_flat.reshape(by_cnt, bx_cnt, 8)

def decode_bc1_rgb(bc1_u8: np.ndarray, W: int, H: int, use_c: bool = True) -> np.ndarray:
    """Decodes hardware `BC1` bytes back to `float32 [H, W, 3]`."""
    raw = np.ascontiguousarray(bc1_u8, dtype=np.uint8)
    out = np.empty((H, W, 3), dtype=np.float32)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_bc1_rgb"):
        lib.oegproc_decode_bc1_rgb(raw.ctypes.data_as(P_U8), int(W), int(H), out.ctypes.data_as(P_F32))
        return out

    by_cnt, bx_cnt = (H + 3) // 4, (W + 3) // 4
    blks = raw.reshape(-1, 8)
    c0 = np.frombuffer(np.ascontiguousarray(blks[:, 0:2]).tobytes(), dtype="<u2")
    c1 = np.frombuffer(np.ascontiguousarray(blks[:, 2:4]).tobytes(), dtype="<u2")
    idx32 = np.frombuffer(np.ascontiguousarray(blks[:, 4:8]).tobytes(), dtype="<u4")
    r0 = ((((c0 >> 11) & 31) << 3) | (((c0 >> 11) & 31) >> 2)).astype(np.int32)
    g0 = ((((c0 >> 5) & 63) << 2) | (((c0 >> 5) & 63) >> 4)).astype(np.int32)
    b0 = (((c0 & 31) << 3) | ((c0 & 31) >> 2)).astype(np.int32)
    r1 = ((((c1 >> 11) & 31) << 3) | (((c1 >> 11) & 31) >> 2)).astype(np.int32)
    g1 = ((((c1 >> 5) & 63) << 2) | (((c1 >> 5) & 63) >> 4)).astype(np.int32)
    b1 = (((c1 & 31) << 3) | ((c1 & 31) >> 2)).astype(np.int32)
    p0 = np.stack([r0, g0, b0], axis=-1)
    p1 = np.stack([r1, g1, b1], axis=-1)
    gt = (c0 > c1)[:, None]
    p2 = np.where(gt, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(gt, (p0 + 2 * p1) // 3, 0)
    pal = np.stack([p0, p1, p2, p3], axis=1).astype(np.float32) / 255.0
    rec = np.empty((blks.shape[0], 16, 3), dtype=np.float32)
    rows = np.arange(blks.shape[0])
    for i in range(16):
        code = ((idx32 >> np.uint32(2 * i)) & np.uint32(3)).astype(np.int32)
        rec[:, i] = pal[rows, code]
    return rec.reshape(by_cnt, bx_cnt, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(by_cnt * 4, bx_cnt * 4, 3)[:H, :W].copy()

def decode_rans_arm_batch(
    buf: bytes,
    jobs: list,
    use_c: bool = True,
) -> list:
    """
    Decodes `N` independent `RANS_ARM` streams `(pos, r_len, C, H, W)` concurrently across C99 `pthread` workers!
    """
    if not jobs:
        return []
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_rans_arm_decode_batch") and len(jobs) > 1:
        meta = np.empty((len(jobs), 6), dtype=np.int32)
        tot_i16 = 0
        for idx, (pos, r_len, c_g, h_g, w_g) in enumerate(jobs):
            meta[idx] = (int(pos), int(r_len), int(c_g), int(h_g), int(w_g), tot_i16)
            tot_i16 += int(c_g) * int(h_g) * int(w_g)
        out_all = np.empty(tot_i16, dtype=np.int16)
        raw_arr = np.frombuffer(buf, dtype=np.uint8)
        rc = int(lib.oegproc_rans_arm_decode_batch(
            len(jobs),
            raw_arr.ctypes.data_as(P_U8),
            meta.ctypes.data_as(P_I32),
            out_all.ctypes.data_as(P_I16),
        ))
        if rc == 0:
            res = []
            for idx, (_, _, c_g, h_g, w_g) in enumerate(jobs):
                o0 = int(meta[idx, 5])
                sz = int(c_g) * int(h_g) * int(w_g)
                res.append(out_all[o0:o0 + sz].reshape(int(c_g), int(h_g), int(w_g)))
            return res
    return [decode_rans_arm(buf, p, c, h, w, use_c=use_c)[0] for (p, _, c, h, w) in jobs]

def bilerp_2d_fast(src_hw: np.ndarray, dst_H: int, dst_W: int, wrap_tiling: bool = False, use_c: bool = True) -> np.ndarray:
    """Multi-threaded C99 `pthread` 2D float32 bilinear upsampler matching pixel-center `cv2.INTER_LINEAR`."""
    if dst_H <= 0 or dst_W <= 0:
        raise ValueError(f"Invalid bilerp_2d_fast target shape: ({dst_H}, {dst_W})")
    s_c = np.ascontiguousarray(src_hw, dtype=np.float32)
    sH, sW = s_c.shape
    if (sH, sW) == (dst_H, dst_W):
        return s_c
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_bilerp_2d_f32"):
        out = np.empty((dst_H, dst_W), dtype=np.float32)
        lib.oegproc_bilerp_2d_f32(
            s_c.ctypes.data_as(P_F32), int(sH), int(sW), int(dst_H), int(dst_W), 1 if wrap_tiling else 0, out.ctypes.data_as(P_F32)
        )
        return out

    def _coord_lut(full_dim: int, grid_dim: int):
        scale = np.float32(float(grid_dim) / float(full_dim))
        c = np.arange(full_dim, dtype=np.float32)
        s = (c + np.float32(0.5)) * scale - np.float32(0.5)
        if wrap_tiling:
            sf = np.floor(s)
            w = (s - sf).astype(np.float32)
            i0 = np.mod(sf.astype(np.int32), grid_dim)
            i1 = np.where(i0 + 1 < grid_dim, i0 + 1, 0)
        else:
            s_cl = np.clip(s, np.float32(0.0), np.float32(grid_dim - 1))
            i0 = np.floor(s_cl).astype(np.int32)
            i1 = np.minimum(i0 + 1, grid_dim - 1)
            w = (s_cl - i0.astype(np.float32)).astype(np.float32)
        return i0, i1, w

    iy0, iy1, wy = _coord_lut(dst_H, sH)
    ix0, ix1, wx = _coord_lut(dst_W, sW)
    wy0 = (np.float32(1.0) - wy)[:, None]
    wy1 = wy[:, None]
    wx0 = (np.float32(1.0) - wx)[None, :]
    wx1 = wx[None, :]
    top = s_c[iy0[:, None], ix0[None, :]] * wx0 + s_c[iy0[:, None], ix1[None, :]] * wx1
    bot = s_c[iy1[:, None], ix0[None, :]] * wx0 + s_c[iy1[:, None], ix1[None, :]] * wx1
    return (top * wy0 + bot * wy1).astype(np.float32)

def _py_g554_tokenize(v: int):
    if v == 0:
        return 0, 0, 0
    sgn = 1 if v < 0 else 0
    ab = -v if v < 0 else v
    if ab <= 3:
        return ab, sgn, 1
    k = ab.bit_length() - 1
    if k > 29:
        k = 29
    rem = ab - (1 << k)
    return 2 + k, (rem << 1) | sgn, k + 1

def _py_g554_normalize_counts(counts):
    freq = [0] * 32
    s_tot = sum(counts)
    act = [s for s, c in enumerate(counts) if c > 0]
    if not act:
        freq[0] = 4096
        return freq
    if len(act) == 1:
        freq[act[0]] = 4096
        return freq
    max_s = max(act, key=lambda s: counts[s])
    assigned = 0
    for s in act:
        f = (counts[s] * 4096 + (s_tot >> 1)) // s_tot
        if f < 1:
            f = 1
        if f > 4096 - len(act) + 1:
            f = 4096 - len(act) + 1
        freq[s] = f
        assigned += f
    diff = 4096 - assigned
    while diff != 0:
        if diff > 0:
            freq[max_s] += diff
            diff = 0
        else:
            best = -1
            best_f = 1
            for s in range(32):
                if freq[s] > best_f:
                    best_f = freq[s]
                    best = s
            if best < 0:
                break
            take = min(-diff, freq[best] - 1)
            freq[best] -= take
            diff += take
    return freq

def encode_geom554_rans(arr_i32: np.ndarray, use_c: bool = True) -> Optional[bytes]:
    import struct
    arr = np.ascontiguousarray(arr_i32, dtype=np.int32).ravel()
    N = int(len(arr))
    if N > 0 and (int(arr.max()) > 1073741823 or int(arr.min()) < -1073741823):
        return None
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_geom554_rans_encode_i32"):
        cap = N * 5 + 4096
        out = np.empty(cap, dtype=np.uint8)
        rc = int(lib.oegproc_geom554_rans_encode_i32(
            arr.ctypes.data_as(P_I32) if N > 0 else ctypes.cast(0, P_I32),
            N,
            out.ctypes.data_as(P_U8),
            cap,
        ))
        if rc > 0:
            return out[:rc].tobytes()
        return None

    if N == 0:
        return struct.pack("<IIII", 0x34353547, 0, 0, 0)
    toks = [0] * N
    ctxs = [0] * N
    counts = [[0] * 32 for _ in range(8)]
    ebuf = bytearray()
    bit_acc = 0
    bit_cnt = 0
    p1 = p2 = 0
    for i, vi in enumerate(arr.tolist()):
        tok, eb, nb = _py_g554_tokenize(int(vi))
        ctx = min(7, (p1 * 2 + p2 + 1) // 3)
        toks[i] = tok
        ctxs[i] = ctx
        counts[ctx][tok] += 1
        p2 = p1
        p1 = tok
        if nb > 0:
            bit_acc |= eb << bit_cnt
            bit_cnt += nb
            while bit_cnt >= 8:
                ebuf.append(bit_acc & 0xFF)
                bit_acc >>= 8
                bit_cnt -= 8
    if bit_cnt > 0:
        ebuf.append(bit_acc & 0xFF)

    freq = [[0] * 32 for _ in range(8)]
    cdf = [[0] * 32 for _ in range(8)]
    act_mask = 0
    for c in range(8):
        if sum(counts[c]) > 0:
            act_mask |= 1 << c
            freq[c] = _py_g554_normalize_counts(counts[c])
            acc = 0
            for s in range(32):
                cdf[c][s] = acc
                acc += freq[c][s]

    tbl = bytearray([act_mask])
    for c in range(8):
        if not (act_mask & (1 << c)):
            continue
        smask = 0
        last_s = -1
        for s in range(32):
            if freq[c][s] > 0:
                smask |= 1 << s
                last_s = s
        tbl.extend(struct.pack("<I", smask))
        for s in range(last_s):
            fv = freq[c][s]
            if fv > 0:
                if fv < 128:
                    tbl.append(fv)
                else:
                    tbl.append(0x80 | (fv & 0x7F))
                    tbl.append(fv >> 7)

    RANS_L = 1 << 23
    st = [RANS_L, RANS_L, RANS_L, RANS_L]
    r_rev = bytearray()
    for i in range(N - 1, -1, -1):
        lane = i & 3
        c = ctxs[i]
        s = toks[i]
        f = freq[c][s]
        clo = cdf[c][s]
        x = st[lane]
        xmax = ((RANS_L >> 12) << 8) * f
        while x >= xmax:
            r_rev.append(x & 0xFF)
            x >>= 8
        st[lane] = ((x // f) << 12) + (x % f) + clo
    r_rev.reverse()
    rbuf = struct.pack("<IIII", st[0], st[1], st[2], st[3]) + bytes(r_rev)
    hdr = struct.pack("<IIII", 0x34353547, N, len(rbuf), len(ebuf))
    return hdr + bytes(tbl) + rbuf + bytes(ebuf)

def decode_geom554_rans(buf: bytes, offset: int = 0, expected_count: int = -1, use_c: bool = True) -> Tuple[np.ndarray, int]:
    import struct
    if offset < 0 or len(buf) - offset < 16:
        raise ValueError(f"Truncated GEOM554 rANS header at offset {offset}")
    magic, count, rlen, elen = struct.unpack_from("<IIII", buf, offset)
    if magic != 0x34353547:
        raise ValueError(f"Invalid GEOM554 rANS magic: {magic:#x}")
    if count > 67108864:
        raise ValueError(f"GEOM554 rANS count exceeds limit: {count}")
    if expected_count >= 0 and count != expected_count:
        raise ValueError(f"Count mismatch: {count} != {expected_count}")
    if count == 0:
        return np.zeros(0, dtype=np.int32), offset + 16

    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_geom554_rans_decode_i32"):
        sub = np.frombuffer(buf, dtype=np.uint8, offset=offset)
        out = np.empty(count, dtype=np.int32)
        rc = int(lib.oegproc_geom554_rans_decode_i32(
            sub.ctypes.data_as(P_U8),
            len(sub),
            count,
            out.ctypes.data_as(P_I32),
        ))
        if rc > 0:
            return out, offset + rc
        raise ValueError(f"oegproc_geom554_rans_decode_i32 failed with code {rc}")

    pos = offset + 16
    if pos >= len(buf):
        raise ValueError("Truncated GEOM554 rANS active_ctx_mask")
    act_mask = buf[pos]
    if act_mask == 0:
        raise ValueError("Empty GEOM554 rANS active_ctx_mask")
    pos += 1
    freq = [[0] * 32 for _ in range(8)]
    cdf = [[0] * 32 for _ in range(8)]
    sym_lut = [bytearray(4096) for _ in range(8)]
    for c in range(8):
        if not (act_mask & (1 << c)):
            continue
        if pos + 4 > len(buf):
            raise ValueError("Truncated GEOM554 rANS smask")
        (smask,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        last_s = -1
        for s in range(32):
            if smask & (1 << s):
                last_s = s
        if last_s < 0:
            raise ValueError("Empty GEOM554 rANS symbol mask")
        sum_f = 0
        for s in range(last_s):
            if smask & (1 << s):
                if pos >= len(buf):
                    raise ValueError("Truncated GEOM554 rANS frequency varint")
                b0 = buf[pos]
                pos += 1
                fv = b0 & 0x7F
                if b0 & 0x80:
                    if pos >= len(buf):
                        raise ValueError("Truncated GEOM554 rANS frequency varint high byte")
                    fv |= buf[pos] << 7
                    pos += 1
                freq[c][s] = fv
                sum_f += fv
        if sum_f >= 4096:
            raise ValueError("Corrupted GEOM554 rANS frequency table (>= 4096)")
        freq[c][last_s] = 4096 - sum_f
        acc = 0
        for s in range(32):
            f = freq[c][s]
            cdf[c][s] = acc
            if f > 0:
                sym_lut[c][acc:acc + f] = bytes([s]) * f
                acc += f

    r_start = pos
    r_end = r_start + rlen
    e_ptr = r_end
    e_end = e_ptr + elen
    if rlen < 16 or e_end > len(buf):
        raise ValueError("Truncated GEOM554 rANS payload/escape stream")
    st = list(struct.unpack_from("<IIII", buf, r_start))
    r_ptr = r_start + 16
    RANS_L = 1 << 23
    bit_acc = 0
    bit_cnt = 0
    p1 = p2 = 0
    out = np.empty(count, dtype=np.int32)
    for i in range(count):
        lane = i & 3
        c = min(7, (p1 * 2 + p2 + 1) // 3)
        if not (act_mask & (1 << c)):
            raise ValueError("Corrupted GEOM554 rANS context transition into inactive context")
        x = st[lane]
        slot = x & 4095
        tok = sym_lut[c][slot]
        f = freq[c][tok]
        if f == 0:
            raise ValueError("Corrupted GEOM554 rANS zero-frequency symbol")
        clo = cdf[c][tok]
        x = f * (x >> 12) + slot - clo
        while x < RANS_L and r_ptr < r_end:
            x = (x << 8) | buf[r_ptr]
            r_ptr += 1
        st[lane] = x
        p2 = p1
        p1 = tok
        if tok == 0:
            out[i] = 0
        elif tok <= 3:
            while bit_cnt < 1 and e_ptr < e_end:
                bit_acc |= buf[e_ptr] << bit_cnt
                e_ptr += 1
                bit_cnt += 8
            if bit_cnt < 1:
                raise ValueError("Truncated GEOM554 rANS sign bit stream")
            sgn = bit_acc & 1
            bit_acc >>= 1
            bit_cnt -= 1
            out[i] = -tok if sgn else tok
        else:
            k = tok - 2
            nb = k + 1
            while bit_cnt < nb and e_ptr < e_end:
                bit_acc |= buf[e_ptr] << bit_cnt
                e_ptr += 1
                bit_cnt += 8
            if bit_cnt < nb:
                raise ValueError("Truncated GEOM554 rANS Exp-Golomb escape bit stream")
            eb = bit_acc & ((1 << nb) - 1)
            bit_acc >>= nb
            bit_cnt -= nb
            sgn = eb & 1
            ab = (1 << k) + (eb >> 1)
            out[i] = -ab if sgn else ab
    return out, e_end

def _py_build_multipara_fans(V: int, tris: np.ndarray):
    fans = [[] for _ in range(V)]
    fb_pa = [max(0, v - 1) for v in range(V)]
    if V <= 1 or len(tris) == 0:
        return fans, fb_pa
    he_opp = {}
    for i0, i1, i2 in tris.tolist():
        for eu, ew, eo in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
            if eu == ew or eu < 0 or ew < 0:
                continue
            k = (eu, ew)
            if k not in he_opp or eo < he_opp[k]:
                he_opp[k] = eo
    has_edge = [False] * V
    for i0, i1, i2 in tris.tolist():
        vs = (i0, i1, i2)
        for c in range(3):
            v = vs[c]
            if v <= 0 or v >= V:
                continue
            a = vs[(c + 1) % 3]
            b = vs[(c + 2) % 3]
            if 0 <= a < v and (not has_edge[v] or a > fb_pa[v]):
                fb_pa[v] = a
                has_edge[v] = True
            if 0 <= b < v and (not has_edge[v] or b > fb_pa[v]):
                fb_pa[v] = b
                has_edge[v] = True
            if 0 <= a < v and 0 <= b < v and a != b and len(fans[v]) < 4:
                opp = he_opp.get((b, a), -1)
                if not (0 <= opp < v and opp != a and opp != b):
                    opp = -1
                fans[v].append((a, b, opp))
    return fans, fb_pa

def _py_eval_multipara_v(D: int, q_known: np.ndarray, fans_v: list, fb_pa: int):
    if not fans_v:
        return [int(q_known[fb_pa, d]) for d in range(D)]
    acc = [0] * D
    wsum = 0
    for a, b, c in fans_v:
        if c >= 0:
            dab2 = 0
            dac2 = 0
            for d in range(D):
                qa = int(q_known[a, d])
                qb = int(q_known[b, d])
                qc = int(q_known[c, d])
                eab = qa - qb
                eac = qa - qc
                ebc = qb - qc
                dab2 += eab * eab
                dac2 += eac * eac + ebc * ebc
            if dac2 <= 14 * (dab2 + 4):
                for d in range(D):
                    acc[d] += 2 * (int(q_known[a, d]) + int(q_known[b, d]) - int(q_known[c, d]))
                wsum += 2
                continue
        for d in range(D):
            acc[d] += (int(q_known[a, d]) + int(q_known[b, d])) >> 1
        wsum += 1
    out = [0] * D
    half = wsum >> 1
    for d in range(D):
        num = acc[d]
        out[d] = (num + half) // wsum if num >= 0 else -((-num + half) // wsum)
    return out

def encode_multipara(q: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    q_c = np.ascontiguousarray(q, dtype=np.int32)
    if q_c.ndim == 1:
        q_c = q_c[:, None]
    V, D = q_c.shape
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_multipara_nd"):
        out = np.empty((V, D), dtype=np.int32)
        lib.oegproc_encode_multipara_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            q_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        )
        return out
    fans, fb_pa = _py_build_multipara_fans(V, t_c)
    out = np.empty((V, D), dtype=np.int32)
    out[0] = q_c[0]
    for v in range(1, V):
        pr = _py_eval_multipara_v(D, q_c, fans[v], fb_pa[v])
        for d in range(D):
            out[v, d] = int(q_c[v, d]) - pr[d]
    return out

def decode_multipara(dq: np.ndarray, tris: np.ndarray, use_c: bool = True) -> np.ndarray:
    dq_c = np.ascontiguousarray(dq, dtype=np.int32)
    if dq_c.ndim == 1:
        dq_c = dq_c[:, None]
    V, D = dq_c.shape
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_multipara_nd"):
        out = np.empty((V, D), dtype=np.int32)
        lib.oegproc_decode_multipara_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            dq_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        )
        return out
    fans, fb_pa = _py_build_multipara_fans(V, t_c)
    out = np.empty((V, D), dtype=np.int32)
    out[0] = dq_c[0]
    for v in range(1, V):
        pr = _py_eval_multipara_v(D, out, fans[v], fb_pa[v])
        for d in range(D):
            out[v, d] = int(dq_c[v, d]) + pr[d]
    return out

def encode_multipara_masked(q: np.ndarray, tris: np.ndarray, same_ref: np.ndarray, use_c: bool = True) -> np.ndarray:
    q_c = np.ascontiguousarray(q, dtype=np.int32)
    if q_c.ndim == 1:
        q_c = q_c[:, None]
    V, D = q_c.shape
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    sr_c = np.ascontiguousarray(same_ref, dtype=np.int32).ravel()
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_multipara_masked_nd"):
        out = np.empty((V, D), dtype=np.int32)
        n_emit = int(lib.oegproc_encode_multipara_masked_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            sr_c.ctypes.data_as(P_I32),
            q_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        ))
        return out[:n_emit].copy()
    fans, fb_pa = _py_build_multipara_fans(V, t_c)
    rows = [q_c[0].copy()]
    for v in range(1, V):
        rf = int(sr_c[v])
        if 0 <= rf < v:
            continue
        pr = _py_eval_multipara_v(D, q_c, fans[v], fb_pa[v])
        rows.append(np.array([int(q_c[v, d]) - pr[d] for d in range(D)], dtype=np.int32))
    return np.vstack(rows)

def decode_multipara_masked(dq: np.ndarray, V: int, tris: np.ndarray, same_ref: np.ndarray, use_c: bool = True) -> np.ndarray:
    dq_c = np.ascontiguousarray(dq, dtype=np.int32)
    if dq_c.ndim == 1:
        dq_c = dq_c[:, None]
    D = dq_c.shape[1]
    if V < 0:
        raise ValueError(f"Invalid vertex count V={V}")
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    sr_c = np.ascontiguousarray(same_ref, dtype=np.int32).ravel()
    if len(sr_c) < V:
        raise ValueError(f"Truncated same_ref mask: {len(sr_c)} < {V}")
    v_idx = np.arange(V, dtype=np.int32)
    is_masked = (v_idx > 0) & (sr_c[:V] >= 0) & (sr_c[:V] < v_idx)
    need_rows = int(V - int(is_masked.sum()))
    if len(dq_c) < need_rows:
        raise ValueError(f"Truncated multipara_masked dq: {len(dq_c)} < {need_rows}")
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_multipara_masked_nd"):
        out = np.empty((V, D), dtype=np.int32)
        lib.oegproc_decode_multipara_masked_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            sr_c.ctypes.data_as(P_I32),
            dq_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        )
        return out
    fans, fb_pa = _py_build_multipara_fans(V, t_c)
    out = np.empty((V, D), dtype=np.int32)
    out[0] = dq_c[0]
    p = 1
    for v in range(1, V):
        rf = int(sr_c[v])
        if 0 <= rf < v:
            out[v] = out[rf]
            continue
        pr = _py_eval_multipara_v(D, out, fans[v], fb_pa[v])
        for d in range(D):
            out[v, d] = int(dq_c[p, d]) + pr[d]
        p += 1
    return out

def encode_para_masked(q: np.ndarray, tris: np.ndarray, same_ref: np.ndarray, use_c: bool = True) -> np.ndarray:
    q_c = np.ascontiguousarray(q, dtype=np.int32)
    if q_c.ndim == 1:
        q_c = q_c[:, None]
    V, D = q_c.shape
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    sr_c = np.ascontiguousarray(same_ref, dtype=np.int32).ravel()
    if len(sr_c) < V:
        raise ValueError(f"Truncated same_ref mask: {len(sr_c)} < {V}")
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_encode_para_masked_nd"):
        out = np.empty((V, D), dtype=np.int32)
        n_emit = int(lib.oegproc_encode_para_masked_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            sr_c.ctypes.data_as(P_I32),
            q_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        ))
        return out[:n_emit].copy()
    mode, pa, pb, pc = _py_build_schedule(V, t_c)
    rows = [q_c[0].copy()]
    for v in range(1, V):
        rf = int(sr_c[v])
        if 0 <= rf < v:
            continue
        m = int(mode[v])
        a, b, c = int(pa[v]), int(pb[v]), int(pc[v])
        if m == 3:
            pr = q_c[a] + q_c[b] - q_c[c]
        elif m == 2:
            pr = (q_c[a] + q_c[b]) >> 1
        else:
            pr = q_c[a]
        rows.append((q_c[v] - pr).astype(np.int32))
    return np.vstack(rows)

def decode_para_masked(dq: np.ndarray, V: int, tris: np.ndarray, same_ref: np.ndarray, use_c: bool = True) -> np.ndarray:
    dq_c = np.ascontiguousarray(dq, dtype=np.int32)
    if dq_c.ndim == 1:
        dq_c = dq_c[:, None]
    D = dq_c.shape[1]
    if V < 0:
        raise ValueError(f"Invalid vertex count V={V}")
    if V == 0:
        return np.zeros((0, D), dtype=np.int32)
    t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    sr_c = np.ascontiguousarray(same_ref, dtype=np.int32).ravel()
    if len(sr_c) < V:
        raise ValueError(f"Truncated same_ref mask: {len(sr_c)} < {V}")
    v_idx = np.arange(V, dtype=np.int32)
    is_masked = (v_idx > 0) & (sr_c[:V] >= 0) & (sr_c[:V] < v_idx)
    need_rows = int(V - int(is_masked.sum()))
    if len(dq_c) < need_rows:
        raise ValueError(f"Truncated para_masked dq: {len(dq_c)} < {need_rows}")
    T = len(t_c)
    lib = get_c_kernel(use_c=use_c)
    if lib is not None and hasattr(lib, "oegproc_decode_para_masked_nd"):
        out = np.empty((V, D), dtype=np.int32)
        lib.oegproc_decode_para_masked_nd(
            V, T, D,
            t_c.ctypes.data_as(P_I32) if T > 0 else ctypes.cast(0, P_I32),
            sr_c.ctypes.data_as(P_I32),
            dq_c.ctypes.data_as(P_I32),
            out.ctypes.data_as(P_I32),
        )
        return out
    mode, pa, pb, pc = _py_build_schedule(V, t_c)
    out = np.empty((V, D), dtype=np.int32)
    out[0] = dq_c[0]
    p = 1
    for v in range(1, V):
        rf = int(sr_c[v])
        if 0 <= rf < v:
            out[v] = out[rf]
            continue
        m = int(mode[v])
        a, b, c = int(pa[v]), int(pb[v]), int(pc[v])
        if m == 3:
            pr = out[a] + out[b] - out[c]
        elif m == 2:
            pr = (out[a] + out[b]) >> 1
        else:
            pr = out[a]
        out[v] = dq_c[p] + pr
        p += 1
    return out
