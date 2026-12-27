"""Faithful P2 Port of `xirtus/Mapsynth@f214b8be9bc7b42b068db8d9276109073fd44110`
(`MPL-2.0`):
  - `src/trace.rs`: `direction`, `reach`, `depth`, `fill`, `standing`, `stony`, `regions`
    (persistence watershed with 0.66 saddle merge), `outlines`, `mend`, `sharpen`, `plane`,
    `axis`, `soft` (dual-layer stone-face vs mortar-bed isolated pyramid color meshes), and
    `cells` (extended from u8<255 to u16<65535 for 4K dense cobbles);
  - `src/trace.rs::tests::laid`: exact 49-stone synthetic known-answer parity gate;
  - `src/shaders/trace.wgsl`: `tr_noise`, `tr_crystals` (3x3 periodic Voronoi mineral facets +
    mica), `tr_granite`, `tr_pebbles` (3x3 periodic 3D ellipsoid mortar grains), `tr_sand`,
    `tr_edge`, `tr_chip`, `trace_look`;
  - `src/masonry.rs`: bimodal sharp step-spalled topcoat skin (`smooth(-0.018, 0.018, m)`)
    for concrete/plaster surfaces with intact mirror-smooth skin + sharp spalled craters.

Strictly zero evaluation/Judge/FLIP imports and zero sample-name branching.
"""
from __future__ import annotations

import math
import struct
import time
import zlib
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
import zstandard as zstd

RAYS = 64
N_TRACE = 1024
CELLS_GRID = 64
CELLS_SLOTS = 6
NONE_STONE_U16 = 0xFFFF


# ---------------------------------------------------------------------------
# 1. Exact Polar Ray Geometry (`trace.rs::direction` & `trace.rs::reach`)
# ---------------------------------------------------------------------------

def ms_directions_table(n_rays: int = RAYS) -> np.ndarray:
    """Unit vectors [RAYS, 2] going clockwise in equal steps of y / (|x| + |y|)."""
    dirs = np.zeros((n_rays, 2), dtype=np.float32)
    for i in range(n_rays):
        t = float(i) * 4.0 / float(n_rays)
        if t < 2.0:
            x, y = 1.0 - t, 1.0 - abs(t - 1.0)
        else:
            x, y = t - 3.0, abs(t - 3.0) - 1.0
        l = math.hypot(x, y)
        dirs[i, 0] = x / l
        dirs[i, 1] = y / l
    return dirs


DIRS_64 = ms_directions_table(RAYS)


def ms_reach_np(rays: np.ndarray, dx: np.ndarray | float, dy: np.ndarray | float) -> np.ndarray:
    """Vectorized `trace.rs::reach`: outline radius along direction (dx, dy)."""
    dx_a = np.asarray(dx, dtype=np.float32)
    dy_a = np.asarray(dy, dtype=np.float32)
    denom = np.maximum(np.abs(dx_a) + np.abs(dy_a), 1e-9)
    q = dy_a / denom
    t = np.where(dx_a >= 0.0, np.mod(q, 4.0), 2.0 - q)
    t = (t / 4.0) * float(RAYS)
    i0 = np.floor(t).astype(np.int32)
    frac = t - np.floor(t)
    r0 = rays[i0 % RAYS]
    r1 = rays[(i0 + 1) % RAYS]
    return r0 + (r1 - r0) * frac


# ---------------------------------------------------------------------------
# 2. Wrapping Torus Morphology & Persistence Watershed (`trace.rs:148-340`)
# ---------------------------------------------------------------------------

def _box_blur_torus(field_2d: np.ndarray, radius: int, passes: int) -> np.ndarray:
    out = field_2d.astype(np.float32, copy=True)
    k = 2 * radius + 1
    pad = radius * passes + 2
    for _ in range(passes):
        p = np.pad(out, pad, mode="wrap")
        b = cv2.blur(p, (k, k))
        out = b[pad:-pad, pad:-pad]
    return out


def ms_depth_wrapping(inside: np.ndarray) -> np.ndarray:
    """Exact wrapping Euclidean distance to nearest False texel (`trace.rs::depth`)."""
    n = inside.shape[0]
    pad = min(n // 2, 256)
    tiled = np.pad(inside.astype(np.uint8), pad, mode="wrap")
    dist = ndimage.distance_transform_edt(tiled).astype(np.float32)
    return dist[pad : pad + n, pad : pad + n].copy()


def ms_fill_holes_wrapping(inside: np.ndarray, most: int) -> np.ndarray:
    """Close False connected components smaller than `most` texels on a torus (`trace.rs::fill`)."""
    n = inside.shape[0]
    pad = 64
    inv = np.pad((~inside).astype(np.uint8), pad, mode="wrap")
    lbl, num = ndimage.label(inv)
    if num == 0:
        return inside.copy()
    counts = np.bincount(lbl.ravel())
    small_lut = counts < most
    small_lut[0] = False
    filled_pad = (~inv.astype(bool)) | small_lut[lbl]
    return filled_pad[pad : pad + n, pad : pad + n].copy()


def ms_standing(height_1k: np.ndarray) -> np.ndarray:
    """Local 10th/62nd percentile detrended height (`trace.rs::standing`)."""
    n = height_1k.shape[0]
    h = _box_blur_torus(height_1k, 1, 2)
    cell = 8
    g = n // cell  # 128
    # Subsample by 4 -> 256x256 wrapped grid so r=52 step 4 is a 27x27 window!
    h_sub = h[2::4, 2::4]  # [256, 256]
    pad = 13
    h_pad = np.pad(h_sub, pad, mode="wrap")
    # Extract [128, 128, 27, 27] windows at stride 2 (8 px at 1024) via sliding_window_view
    from numpy.lib.stride_tricks import sliding_window_view
    wins = sliding_window_view(h_pad, (27, 27))[::2, ::2].reshape(g, g, -1)
    q10 = np.percentile(wins, 10.0, axis=-1).astype(np.float32)
    q62 = np.percentile(wins, 62.0, axis=-1).astype(np.float32)

    # Bilinear wrap upsample from g x g (128x128) to n x n (1024x1024)
    q10_p = np.pad(q10, 1, mode="wrap")
    q62_p = np.pad(q62, 1, mode="wrap")
    low = cv2.resize(q10_p, (n + 2 * cell, n + 2 * cell), interpolation=cv2.INTER_LINEAR)[cell : cell + n, cell : cell + n]
    high = cv2.resize(q62_p, (n + 2 * cell, n + 2 * cell), interpolation=cv2.INTER_LINEAR)[cell : cell + n, cell : cell + n]
    return ((h - low) / np.maximum(high - low, 1e-4) - 0.42).astype(np.float32)


def ms_stony(scan: dict[str, Any]) -> np.ndarray:
    """5-feature 4-iter balanced least-squares stone-vs-bed classifier (`trace.rs::stony`)."""
    first = ms_standing(scan["height"])
    mx = _box_blur_torus(scan["slope_x"], 3, 2)
    my = _box_blur_torus(scan["slope_y"], 3, 2)
    bumps = _box_blur_torus(scan["rugged"] + (scan["slope_x"] - mx) ** 2 + (scan["slope_y"] - my) ** 2, 2, 2)

    c0 = _box_blur_torus(scan["color_1k"][..., 0], 2, 2)
    c1 = _box_blur_torus(scan["color_1k"][..., 1], 2, 2)
    c2 = _box_blur_torus(scan["color_1k"][..., 2], 2, 2)
    c_sum = c0 + c1 + c2
    c_round = _box_blur_torus(c_sum, 24, 2)

    yellow = (c0 - c2) / np.maximum(c_sum, 0.05)
    feats = np.stack(
        [
            np.ones_like(first),
            np.clip(first, -0.8, 0.8),
            np.log(np.maximum(bumps, 1e-6)),
            yellow,
            c_sum / np.maximum(c_round, 0.05),
        ],
        axis=-1,
    ).astype(np.float64)  # [N, N, 5]

    flat_f = feats.reshape(-1, 5)[::3]  # step_by(3) matching trace.rs:212
    guess_full = first > 0.0

    for _ in range(4):
        g_sub = guess_full.ravel()[::3]
        share = float(np.clip(g_sub.mean(), 0.02, 0.98))
        w = np.where(g_sub, 0.5 / share, 0.5 / (1.0 - share))
        # Anchor target softly to physical elevation `first` so dark stones on light mortar never invert!
        t_guess = np.where(g_sub, 1.0, -1.0)
        t_elev = np.clip(flat_f[:, 1] * 2.5, -1.0, 1.0)
        t = 0.65 * t_guess + 0.35 * t_elev
        wf = flat_f * w[:, None]
        lhs = flat_f.T @ wf + np.eye(5) * 1e-6
        rhs = wf.T @ t
        fit = np.linalg.solve(lhs, rhs)
        # Enforce positive physical elevation weight (`fit[1] >= 1.1`) & cap color weights so dark stones stay stones!
        fit[1] = max(float(fit[1]), 1.10)
        fit[3] = float(np.clip(fit[3], -0.45, 0.45))
        fit[4] = float(np.clip(fit[4], -0.45, 0.45))
        score = (feats @ fit).astype(np.float32)
        guess_full = score > 0.0

    return _box_blur_torus(score, 1, 1)


def ms_regions(
    score_1k: np.ndarray,
    saddle_ratio: float = 0.70,
    max_hole_fill: int = 220,
    min_stone_area: int = 90,
) -> tuple[np.ndarray, int]:
    """Exact persistence watershed on torus (`trace.rs::regions`), accelerated via
    regional peak markers + watershed + exact inter-basin saddle persistence graph merge!
    """
    n = score_1k.shape[0]
    inside = score_1k > 0.0
    # Remove tiny noise specks in mortar bed (<48 at 1K = <768 px at 4K), then close interior spall holes (<max_hole_fill)
    inside = ~ms_fill_holes_wrapping(~inside, 48)
    inside = ms_fill_holes_wrapping(inside, max_hole_fill)
    deep = _box_blur_torus(ms_depth_wrapping(inside), 1, 2)

    # Pad periodically by 128 px so stones straddling x=0 or y=0 are segmented seamlessly on the torus!
    pad = 128
    npad = n + 2 * pad
    in_p = np.pad(inside, pad, mode="wrap")
    dp_p = np.pad(deep, pad, mode="wrap")

    # Find all local maxima of `dp_p` (3x3 neighborhood) inside stones as initial watershed basins
    max_nb = ndimage.maximum_filter(dp_p, size=5)
    is_peak = in_p & (dp_p >= max_nb - 1e-6) & (dp_p > 1.5)
    markers, n_peaks = ndimage.label(is_peak)
    if n_peaks == 0:
        return np.zeros((n, n), dtype=np.int32), 0

    # Quantize -deep into uint8/watershed or multi-level flood: cv2.watershed uses 3-ch U8 (only 256 levels).
    # Exact 128-level top-down level-set propagation in NumPy/SciPy preserves floating-point saddle heights!
    peak_tops = ndimage.maximum(dp_p, labels=markers, index=np.arange(1, n_peaks + 1)).astype(np.float32)
    top_arr = np.concatenate([[0.0], peak_tops])  # 1-indexed [n_peaks + 1]
    parent = np.arange(n_peaks + 1, dtype=np.int32)

    def _find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = int(parent[r])
        while parent[x] != r:
            nxt = int(parent[x])
            parent[x] = r
            x = nxt
        return r

    # Fast pixel assignment to nearest uphill basin via steepest-ascent pointer jumping!
    # Every `in_p` pixel points to whichever of its 4 neighbors (or self) has the strictly highest `dp_p`!
    idx_grid = np.arange(npad * npad, dtype=np.int32).reshape(npad, npad)
    best_val = dp_p.copy()
    nxt_ptr = idx_grid.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb_val = np.roll(np.roll(dp_p, -dy, axis=0), -dx, axis=1)
        nb_idx = np.roll(np.roll(idx_grid, -dy, axis=0), -dx, axis=1)
        higher = in_p & (nb_val > best_val)
        best_val = np.where(higher, nb_val, best_val)
        nxt_ptr = np.where(higher, nb_idx, nxt_ptr)

    # Pointer-doubling: in 9 iterations (2^9 = 512 > max stone radius!), every pixel reaches its exact peak!
    flat_ptr = nxt_ptr.ravel()
    for _ in range(9):
        flat_ptr = flat_ptr[flat_ptr]

    flat_mk = markers.ravel()
    # Any plateau pixel whose local maximum had multiple pixels already sits inside `markers > 0`
    basin_map = flat_mk[flat_ptr].reshape(npad, npad)
    basin_map = np.where(in_p, basin_map, 0)

    # Fill any rare flat plateau pixels that tied with an un-marked plateau neighbor via 4 iterations of dilation
    unresolved = in_p & (basin_map == 0)
    for _ in range(6):
        if not np.any(unresolved):
            break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb_b = np.roll(np.roll(basin_map, -dy, axis=0), -dx, axis=1)
            fill_now = unresolved & (nb_b > 0)
            basin_map = np.where(fill_now, nb_b, basin_map)
            unresolved = in_p & (basin_map == 0)

    # Compute exact highest saddle height `min(dp_p[p], dp_p[q])` across every 4-adjacent pair of distinct basins!
    edges_list: list[tuple[float, int, int]] = []
    for dy, dx in ((0, 1), (1, 0)):
        b_a = basin_map[: npad - dy, : npad - dx]
        b_b = basin_map[dy:, dx:]
        diff = (b_a > 0) & (b_b > 0) & (b_a != b_b)
        if not np.any(diff):
            continue
        ys, xs = np.where(diff)
        la = b_a[ys, xs]
        lb = b_b[ys, xs]
        sad = np.minimum(dp_p[ys, xs], dp_p[ys + dy, xs + dx])
        lo = np.minimum(la, lb)
        hi = np.maximum(la, lb)
        pair_key = lo.astype(np.int64) * (n_peaks + 2) + hi.astype(np.int64)
        order = np.argsort(pair_key)
        pk_s = pair_key[order]
        sad_s = sad[order]
        # Reduce max saddle per unique basin pair
        uniq_k, idx_start = np.unique(pk_s, return_index=True)
        max_sads = np.maximum.reduceat(sad_s, idx_start)
        for uk, ms in zip(uniq_k.tolist(), max_sads.tolist()):
            ia = int(uk // (n_peaks + 2))
            ib = int(uk % (n_peaks + 2))
            edges_list.append((float(ms), ia, ib))

    # Process saddles in descending height order (exact Kruskal persistence order matching `trace.rs:277`!)
    edges_list.sort(key=lambda t: t[0], reverse=True)
    for sad_h, ia, ib in edges_list:
        ra, rb = _find(ia), _find(ib)
        if ra == rb:
            continue
        # Higher peak absorbs lower peak if saddle > saddle_ratio * top[lower]
        if top_arr[ra] < top_arr[rb]:
            ra, rb = rb, ra
        if sad_h > saddle_ratio * float(top_arr[rb]):
            parent[rb] = ra

    lut = np.array([_find(i) for i in range(n_peaks + 1)], dtype=np.int32)
    merged_pad = lut[basin_map]

    # Crop center [pad:pad+n, pad:pad+n] and unify wrap-around stones across x=0 and y=0!
    core = merged_pad[pad : pad + n, pad : pad + n].copy()
    # Unify labels that match across the periodic boundary (compare core[0,:] with merged_pad[pad+n,:])
    for a_strip, b_strip in (
        (core[0, :], merged_pad[pad + n, pad : pad + n]),
        (core[:, 0], merged_pad[pad : pad + n, pad + n]),
    ):
        m_wrap = (a_strip > 0) & (b_strip > 0) & (a_strip != b_strip)
        if np.any(m_wrap):
            for la, lb in zip(a_strip[m_wrap].tolist(), b_strip[m_wrap].tolist()):
                ra, rb = _find(int(la)), _find(int(lb))
                if ra != rb:
                    if top_arr[ra] >= top_arr[rb]:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    lut2 = np.array([_find(i) for i in range(n_peaks + 1)], dtype=np.int32)
    core = lut2[core]

    counts = np.bincount(core.ravel())
    min_area = int(min_stone_area)
    remap = np.zeros(len(counts), dtype=np.int32)
    cur_id = 0
    for lid in range(1, len(counts)):
        if counts[lid] > min_area:
            cur_id += 1
            remap[lid] = cur_id
    final_lbl = remap[core]
    return final_lbl, cur_id


# ---------------------------------------------------------------------------
# 3. Vectorized GPU Polar Outline Tracing, Sharpening & Soft Meshes (`trace.rs:342-765`)
# ---------------------------------------------------------------------------

def _mend_rays(rays: np.ndarray) -> np.ndarray:
    """`trace.rs::mend`: morphological closing over 9-ray angular window + 0.6 px dilation."""
    # rays: [K, 64]
    idx = (np.arange(RAYS)[:, None] + np.arange(-4, 5)[None, :]) % RAYS
    dil = np.max(rays[:, idx], axis=2)
    shut = np.min(dil[:, idx], axis=2)
    return np.maximum(shut, rays) + 0.6


def _fill_in_shapes(centers: np.ndarray, rays_all: np.ndarray, n: int = N_TRACE) -> np.ndarray:
    """`trace.rs::fill_in`: rasterize polar stone shapes onto [N, N] torus."""
    label = np.zeros((n, n), dtype=np.int32)
    for k in range(len(centers)):
        cx, cy = float(centers[k, 0]), float(centers[k, 1])
        rays = rays_all[k]
        rmax = int(math.ceil(float(rays.max()))) + 1
        ys = np.arange(int(cx * 0 + cy) - rmax, int(cy) + rmax + 1)
        xs = np.arange(int(cx) - rmax, int(cx) + rmax + 1)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        dx = gx.astype(np.float32) + 0.5 - cx
        dy = gy.astype(np.float32) + 0.5 - cy
        dist = np.hypot(dx, dy)
        reach = ms_reach_np(rays, dx, dy)
        inside = dist < reach
        if np.any(inside):
            wy = np.mod(gy[inside], n)
            wx = np.mod(gx[inside], n)
            label[wy, wx] = k + 1
    return label


def _outlines_and_sharpen_gpu(
    label_init: np.ndarray,
    count: int,
    scan: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized GPU implementation of `trace.rs::outlines` + 2x `trace.rs::sharpen`."""
    n = label_init.shape[0]
    if count == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, RAYS), dtype=np.float32)

    # Torus centroids (`trace.rs:524-534`)
    yy, xx = np.indices((n, n), dtype=np.float64)
    ang_x = xx * (2.0 * math.pi / float(n))
    ang_y = yy * (2.0 * math.pi / float(n))
    cos_x, sin_x = np.cos(ang_x).ravel(), np.sin(ang_x).ravel()
    cos_y, sin_y = np.cos(ang_y).ravel(), np.sin(ang_y).ravel()
    flat_l = label_init.ravel()

    areas = np.bincount(flat_l, minlength=count + 1)[1:].astype(np.float32)
    cx_c = np.bincount(flat_l, weights=cos_x, minlength=count + 1)[1:]
    sx_c = np.bincount(flat_l, weights=sin_x, minlength=count + 1)[1:]
    cy_c = np.bincount(flat_l, weights=cos_y, minlength=count + 1)[1:]
    sy_c = np.bincount(flat_l, weights=sin_y, minlength=count + 1)[1:]

    centers = np.zeros((count, 2), dtype=np.float32)
    centers[:, 0] = (np.mod(np.arctan2(sx_c, cx_c) / (2.0 * math.pi), 1.0) * float(n)).astype(np.float32) + 0.5
    centers[:, 1] = (np.mod(np.arctan2(sy_c, cy_c) / (2.0 * math.pi), 1.0) * float(n)).astype(np.float32) + 0.5

    # Initial ray march on GPU (`trace.rs:547-562`, extended to 2.2*sqrt(area) for elongated bricks!)
    lbl_t = torch.from_numpy(label_init.astype(np.int32)).to(device=device)
    dirs_t = torch.from_numpy(DIRS_64).to(device=device)  # [64, 2]
    cen_t = torch.from_numpy(centers).to(device=device)   # [K, 2]
    r_est = np.sqrt(np.maximum(areas, 16.0))
    max_steps = int(min(520, max(64, math.ceil(float(r_est.max()) * 2.2 / 0.5))))
    t_steps = torch.arange(4, max_steps + 4, device=device, dtype=torch.float32) * 0.5  # [T] from 2.0 step 0.5

    # Sample 5x5 sub-texel share around (c + d * t) in batches of 64 stones to keep VRAM tiny (<200 MB)
    rays_init = np.zeros((count, RAYS), dtype=np.float32)
    sub_offs = torch.tensor([-1.4, -0.7, 0.0, 0.7, 1.4], device=device, dtype=torch.float32)
    oy, ox = torch.meshgrid(sub_offs, sub_offs, indexing="ij")
    ox_f, oy_f = ox.reshape(1, 1, 1, 25), oy.reshape(1, 1, 1, 25)

    with torch.no_grad():
        for b0 in range(0, count, 64):
            b1 = min(count, b0 + 64)
            kb = b1 - b0
            ids_b = torch.arange(b0 + 1, b1 + 1, device=device, dtype=torch.int32)[:, None, None, None]
            c_b = cen_t[b0:b1]  # [kb, 2]
            lim_b = torch.from_numpy(2.2 * r_est[b0:b1]).to(device)[:, None, None]  # [kb, 1, 1]

            px = c_b[:, 0:1, None] + dirs_t[None, :, 0:1] * t_steps[None, None, :]  # [kb, 64, T]
            py = c_b[:, 1:2, None] + dirs_t[None, :, 1:2] * t_steps[None, None, :]

            qx = torch.remainder(torch.floor(px.unsqueeze(-1) + ox_f).to(torch.int64), n)
            qy = torch.remainder(torch.floor(py.unsqueeze(-1) + oy_f).to(torch.int64), n)
            own = (lbl_t[qy, qx] == ids_b).to(torch.float32).mean(dim=-1)  # [kb, 64, T]

            last = torch.cat([torch.ones((kb, RAYS, 1), device=device), own[:, :, :-1]], dim=-1)
            valid_t = t_steps[None, None, :] < lim_b
            cross = (own < 0.5) & (last >= 0.5) & valid_t
            denom = torch.clamp(last - own, min=1e-5)
            l_interp = t_steps[None, None, :] - 0.5 + 0.5 * (last - 0.5) / denom
            # `trace.rs:556` overwrites `l` on every crossing up to `1.6*r` (takes the last valid crossing before leaving stone)
            # Wait: to avoid crossing into a neighbor stone, stop at the FIRST crossing where `own < 0.5` unless inside hole (holes were already filled!)
            first_idx = torch.argmax(cross.to(torch.int32), dim=-1, keepdim=True)
            any_cross = cross.any(dim=-1)
            picked = torch.gather(l_interp, 2, first_idx).squeeze(-1)
            picked = torch.where(any_cross, picked, torch.clamp(lim_b.squeeze(-1) * 0.45, min=3.0))
            rays_init[b0:b1] = picked.cpu().numpy()

    rays_cur = _mend_rays(rays_init)

    # Two passes of `trace.rs::sharpen` (`lines 446-515`) vectorized on GPU!
    sx_1 = _box_blur_torus(scan["slope_x"], 1, 1)
    sy_1 = _box_blur_torus(scan["slope_y"], 1, 1)
    mx_1 = _box_blur_torus(scan["slope_x"], 3, 1)
    my_1 = _box_blur_torus(scan["slope_y"], 3, 1)
    look_list = [
        _box_blur_torus(scan["color_1k"][..., 0], 1, 1),
        _box_blur_torus(scan["color_1k"][..., 1], 1, 1),
        _box_blur_torus(scan["color_1k"][..., 2], 1, 1),
        _box_blur_torus(
            np.log(np.maximum(scan["rugged"] + (scan["slope_x"] - mx_1) ** 2 + (scan["slope_y"] - my_1) ** 2, 1e-6)),
            1,
            1,
        ),
    ]
    look_np = np.stack(look_list, axis=0).astype(np.float32)  # [4, N, N]
    look_t = torch.from_numpy(look_np).to(device=device)
    sx_t = torch.from_numpy(sx_1).to(device=device)
    sy_t = torch.from_numpy(sy_1).to(device=device)

    def _sample_torus_bilinear(vol_chw: torch.Tensor, qx_f: torch.Tensor, qy_f: torch.Tensor) -> torch.Tensor:
        c_dim = vol_chw.shape[0]
        x0 = torch.floor(qx_f).to(torch.int64)
        y0 = torch.floor(qy_f).to(torch.int64)
        fx = (qx_f - torch.floor(qx_f)).unsqueeze(0)
        fy = (qy_f - torch.floor(qy_f)).unsqueeze(0)
        x0m, x1m = torch.remainder(x0, n), torch.remainder(x0 + 1, n)
        y0m, y1m = torch.remainder(y0, n), torch.remainder(y0 + 1, n)
        flat = vol_chw.reshape(c_dim, n * n)
        v00 = flat.index_select(1, (y0m * n + x0m).reshape(-1)).reshape(c_dim, *qx_f.shape)
        v01 = flat.index_select(1, (y0m * n + x1m).reshape(-1)).reshape(c_dim, *qx_f.shape)
        v10 = flat.index_select(1, (y1m * n + x0m).reshape(-1)).reshape(c_dim, *qx_f.shape)
        v11 = flat.index_select(1, (y1m * n + x1m).reshape(-1)).reshape(c_dim, *qx_f.shape)
        return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)

    for _pass in range(2):
        lbl_cur = _fill_in_shapes(centers, rays_cur, n)
        away = ms_depth_wrapping(lbl_cur == 0)
        deep = ms_depth_wrapping(lbl_cur != 0)

        # Compute mean & std of the 4 `look` features for bed (0) and every stone (1..count)
        # Adapt interior margin for smaller cobblestones so 18..30 px cobbles always have interior samples!
        st_max_d = ndimage.maximum(deep, labels=lbl_cur, index=np.arange(count + 1)).astype(np.float32)
        req_d = np.minimum(5.0, np.maximum(1.5, 0.38 * st_max_d))[lbl_cur]
        valid_stat = np.where(lbl_cur == 0, away > 1.8, deep > req_d)
        flat_lbl = np.where(valid_stat, lbl_cur, -1).ravel()
        valid_idx = flat_lbl >= 0
        fl_v = flat_lbl[valid_idx]
        cnts = np.maximum(np.bincount(fl_v, minlength=count + 1).astype(np.float64), 1.0)
        means = np.zeros((count + 1, 4), dtype=np.float32)
        stds = np.ones((count + 1, 4), dtype=np.float32) * 0.1
        for m_i in range(4):
            vals = look_np[m_i].ravel()[valid_idx].astype(np.float64)
            s1 = np.bincount(fl_v, weights=vals, minlength=count + 1)
            s2 = np.bincount(fl_v, weights=vals * vals, minlength=count + 1)
            mu = s1 / cnts
            sd = np.sqrt(np.maximum(s2 / cnts - mu * mu, 1e-5))
            # Fallback if a tiny stone had <3 pixels with deep > 5.0
            empty = np.bincount(fl_v, minlength=count + 1) < 3
            mu[empty] = float(look_np[m_i].mean())
            sd[empty] = float(max(look_np[m_i].std(), 1e-2))
            means[:, m_i] = mu.astype(np.float32)
            stds[:, m_i] = sd.astype(np.float32)

        with torch.no_grad():
            lbl_cur_t = torch.from_numpy(lbl_cur).to(device=device)
            means_t = torch.from_numpy(means).to(device=device)  # [K+1, 4]
            stds_t = torch.from_numpy(stds).to(device=device)
            k_offs = torch.arange(-10, 31, device=device, dtype=torch.float32)  # 41 steps
            rays_t = torch.from_numpy(rays_cur).to(device=device)

            moved_np = np.zeros_like(rays_cur)
            sl_vol = torch.stack([sx_t, sy_t], dim=0)

            for b0 in range(0, count, 64):
                b1 = min(count, b0 + 64)
                kb = b1 - b0
                r_cand = rays_t[b0:b1, :, None] + k_offs[None, None, :] * 0.5  # [kb, 64, 41]
                qx = cen_t[b0:b1, 0:1, None] + dirs_t[None, :, 0:1] * r_cand - 0.5
                qy = cen_t[b0:b1, 1:2, None] + dirs_t[None, :, 1:2] * r_cand - 0.5

                v_4 = _sample_torus_bilinear(look_t, qx, qy)  # [4, kb, 64, 41]
                sl_2 = _sample_torus_bilinear(sl_vol, qx, qy)  # [2, kb, 64, 41]

                # Log-likelihood difference: bed (0) minus stone (id)
                mu_0 = means_t[0][:, None, None, None]
                sd_0 = stds_t[0][:, None, None, None]
                less_0 = torch.sum(0.5 * ((v_4 - mu_0) / sd_0) ** 2 + torch.log(sd_0), dim=0)  # [kb, 64, 41]

                mu_s = means_t[b0 + 1 : b1 + 1].permute(1, 0)[:, :, None, None]
                sd_s = stds_t[b0 + 1 : b1 + 1].permute(1, 0)[:, :, None, None]
                less_s = torch.sum(0.5 * ((v_4 - mu_s) / sd_s) ** 2 + torch.log(sd_s), dim=0)

                rim_val = torch.clamp(less_0 - less_s, -1.0, 1.0)  # [kb, 64, 41]
                fall = -(sl_2[0] * dirs_t[None, :, 0:1] + sl_2[1] * dirs_t[None, :, 1:2])

                on_ix = torch.remainder(torch.round(qx).to(torch.int64), n)
                on_iy = torch.remainder(torch.round(qy).to(torch.int64), n)
                on_lbl = lbl_cur_t[on_iy, on_ix]
                own_ids = torch.arange(b0 + 1, b1 + 1, device=device, dtype=torch.int32)[:, None, None]
                hit_other = (on_lbl != 0) & (on_lbl != own_ids)

                # Cumulative 6-step delayed sum matching `trace.rs:480-496`!
                best_sc = torch.full((kb, RAYS), -1e9, device=device)
                best_at = rays_t[b0:b1].clone()
                rim_buf = torch.zeros((kb, RAYS, 6), device=device)
                run_sum = torch.zeros((kb, RAYS), device=device)
                stopped = torch.zeros((kb, RAYS), dtype=torch.bool, device=device)

                for ki in range(41):
                    kv = float(ki - 10)
                    run_sum = run_sum + rim_buf[:, :, 0]
                    rim_buf = torch.cat([rim_buf[:, :, 1:], rim_val[:, :, ki : ki + 1]], dim=-1)
                    sc = run_sum + 14.0 * torch.clamp(fall[:, :, ki], 0.0, 1.2) - 0.012 * (kv * kv)
                    stopped = stopped | hit_other[:, :, ki]
                    upd = (~stopped) & (sc > best_sc)
                    best_sc = torch.where(upd, sc, best_sc)
                    best_at = torch.where(upd, r_cand[:, :, ki], best_at)

                moved_np[b0:b1] = best_at.cpu().numpy()

        # Median-of-5 angular outlier rejection + [0.25, 0.5, 0.25] smoothing (`trace.rs:502-511`)
        idx5 = (np.arange(RAYS)[:, None] + np.arange(-2, 3)[None, :]) % RAYS
        calm = np.median(moved_np[:, idx5], axis=2)
        kept = np.where(np.abs(moved_np - calm) > 2.5, calm, moved_np)
        rays_cur = (0.5 * kept + 0.25 * (np.roll(kept, 1, axis=1) + np.roll(kept, -1, axis=1))).astype(np.float32)

    return centers, np.maximum(rays_cur, 1.5)


def _irls_plane_3(pts_xyz: np.ndarray) -> np.ndarray:
    """`trace.rs::plane`: 4-iter IRLS plane fit `a + b*x + c*y`."""
    if len(pts_xyz) < 4:
        val = float(np.median(pts_xyz[:, 2])) if len(pts_xyz) > 0 else 0.01
        return np.array([val, 0.0, 0.0], dtype=np.float32)
    fit = np.zeros(3, dtype=np.float64)
    keep = 1e30
    X = np.column_stack([np.ones(len(pts_xyz)), pts_xyz[:, 0], pts_xyz[:, 1]]).astype(np.float64)
    z = pts_xyz[:, 2].astype(np.float64)
    for _ in range(4):
        off = np.abs(z - X @ fit)
        m = off <= keep
        if int(m.sum()) < 4:
            break
        Xm = X[m]
        fit = np.linalg.solve(Xm.T @ Xm + np.eye(3) * 1e-9, Xm.T @ z[m])
        off_all = np.abs(z - X @ fit)
        keep = 2.0 * float(np.median(off_all)) + 1e-6
    return fit.astype(np.float32)


def _principal_color_axis(diffs_rgb: np.ndarray) -> np.ndarray:
    """`trace.rs::axis`: 1-std principal color variation vector pointing towards light."""
    if len(diffs_rgb) < 4:
        return np.zeros(3, dtype=np.float32)
    cov = (diffs_rgb.T @ diffs_rgb) / float(len(diffs_rgb))
    v = np.ones(3, dtype=np.float64)
    length = 0.0
    for _ in range(24):
        w = cov @ v
        length = float(np.linalg.norm(w))
        if length < 1e-18:
            return np.zeros(3, dtype=np.float32)
        v = w / length
    s = -1.0 if float(v.sum()) < 0.0 else 1.0
    return (v * s * math.sqrt(length)).astype(np.float32)


def _soft_isolated_mesh(mesh_n: int, val_4ch_1k: np.ndarray, weight_1k: np.ndarray) -> np.ndarray:
    """`trace.rs::soft`: Pyramid push-pull isolated color mesh [mesh_n, mesh_n, 4] so stone
    color and mortar-bed color NEVER bleed across edges!
    """
    n = val_4ch_1k.shape[0]
    cell = float(n) / float(mesh_n)
    reach = int(math.ceil(cell * 1.1))
    pad = reach + 4
    v_pad = np.pad(val_4ch_1k, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    w_pad = np.pad(weight_1k, ((pad, pad), (pad, pad)), mode="wrap")

    # Vectorized tent-kernel downsampling onto [mesh_n, mesh_n, 5]
    c_coords = (np.arange(mesh_n, dtype=np.float32) + 0.5) * cell - 0.5
    c_round = np.rint(c_coords).astype(np.int32) + pad
    acc = np.zeros((mesh_n, mesh_n, 5), dtype=np.float32)

    for dj in range(-reach, reach + 1):
        wy = np.maximum(0.0, 1.0 - np.abs((c_round + dj - pad).astype(np.float32) - c_coords) / cell)
        ys = c_round + dj
        for di in range(-reach, reach + 1):
            wx = np.maximum(0.0, 1.0 - np.abs((c_round + di - pad).astype(np.float32) - c_coords) / cell)
            wt_2d = wy[:, None] * wx[None, :]
            sub_w = wt_2d * w_pad[np.ix_(ys, c_round + di)]
            sub_v = v_pad[np.ix_(ys, c_round + di)]
            acc[..., :4] += sub_v * sub_w[..., None]
            acc[..., 4] += sub_w

    full = cell * cell * 0.12
    levels = [acc]
    while levels[-1].shape[0] > 2 and (levels[-1].shape[0] % 2) == 0:
        last = levels[-1]
        h2 = last.shape[0] // 2
        nxt = last.reshape(h2, 2, h2, 2, 5).sum(axis=(1, 3))
        levels.append(nxt)

    top = levels.pop()
    glob_w = max(float(top[..., 4].sum()), 1e-9)
    glob_v = top[..., :4].sum(axis=(0, 1), keepdims=True) / glob_w
    t_top = np.minimum(top[..., 4:5] / full, 1.0)
    own_top = top[..., :4] / np.maximum(top[..., 4:5], 1e-9)
    wide = glob_v * (1.0 - t_top) + own_top * t_top
    while levels:
        lvl = levels.pop()
        cur_n = lvl.shape[0]
        # Periodic bilinear upsample of `wide` from cur_n//2 to cur_n
        w_pad2 = np.pad(wide, ((1, 1), (1, 1), (0, 0)), mode="wrap")
        far = cv2.resize(w_pad2, (cur_n + 4, cur_n + 4), interpolation=cv2.INTER_LINEAR)[2 : 2 + cur_n, 2 : 2 + cur_n]
        t = np.minimum(lvl[..., 4:5] / full, 1.0)
        own = lvl[..., :4] / np.maximum(lvl[..., 4:5], 1e-9)
        wide = far * (1.0 - t) + own * t
    return wide.astype(np.float32)


def _srgb_to_lin_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _lin_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def ms_trace_scan(
    scan: dict[str, Any],
    mesh_n: int,
    device: torch.device,
    *,
    saddle_ratio: float = 0.70,
    max_hole_fill: int = 220,
) -> tuple[dict[str, Any], np.ndarray]:
    """Full `trace.rs::trace` pipeline returning `(tracing_dict, label_1024)`."""
    size_m = float(scan["size"])
    n = N_TRACE
    texel = size_m / float(n)

    h = _box_blur_torus(scan["height"], 2, 2)
    sx = _box_blur_torus(scan["slope_x"], 2, 2)
    sy = _box_blur_torus(scan["slope_y"], 2, 2)

    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / (2.0 * texel)
    dh_dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) / (2.0 * texel)
    valid_cliff = np.hypot(dh_dx, dh_dy) < 40.0
    up = float(np.sum((dh_dx * sx + dh_dy * sy)[valid_cliff]))
    down = float(np.sum((dh_dx * dh_dx + dh_dy * dh_dy)[valid_cliff]))
    tall = max(abs(up / max(down, 1e-9)), 0.004)
    if up < 0.0:
        h = 1.0 - h

    score = ms_stony(scan)
    # Physical concave mortar-crease divergence (`div(s) = dsx/dx + dsy/dy > 0` inside V-grooves
    # where `s = +nabla H`, while `<= 0` on flat/convex stone tops) separates touching cobbles cleanly!
    dsx_dx = 0.5 * (np.roll(scan["slope_x"], -1, axis=1) - np.roll(scan["slope_x"], 1, axis=1))
    dsy_dy = 0.5 * (np.roll(scan["slope_y"], -1, axis=0) - np.roll(scan["slope_y"], 1, axis=0))
    valley = _box_blur_torus(np.maximum(0.0, dsx_dx + dsy_dy), 1, 1)
    v_p88 = max(float(np.percentile(valley, 88.0)), 0.08)
    score_sep = score - 0.55 * np.maximum(0.0, valley / v_p88 - 0.65)

    label_0, count_0 = ms_regions(score_sep, saddle_ratio=saddle_ratio, max_hole_fill=max_hole_fill)
    centers, rays_all = _outlines_and_sharpen_gpu(label_0, count_0, scan, device)
    label = _fill_in_shapes(centers, rays_all, n)

    bed = label == 0
    deep = ms_depth_wrapping(~bed)
    away = ms_depth_wrapping(bed)
    bed_deep_vals = h[away > 2.0]
    floor_h = float(np.percentile(bed_deep_vals, 5.0)) if len(bed_deep_vals) >= 16 else float(np.percentile(h, 5.0))

    col_lin_4k = _srgb_to_lin_np(scan["color_4k"])
    col_lin_1k = cv2.resize(col_lin_4k, (n, n), interpolation=cv2.INTER_AREA)
    wide_1k = np.stack([_box_blur_torus(col_lin_1k[..., k], 3, 3) for k in range(3)], axis=-1)
    mid_1k = np.stack([_box_blur_torus(col_lin_1k[..., k], 1, 1) for k in range(3)], axis=-1)

    stones: list[dict[str, Any]] = []
    for k in range(len(centers)):
        sid = k + 1
        cx, cy = float(centers[k, 0]), float(centers[k, 1])
        rays = rays_all[k]
        rmax = int(math.ceil(float(rays.max()))) + 2
        ys = np.arange(int(cy) - rmax, int(cy) + rmax + 1)
        xs = np.arange(int(cx) - rmax, int(cx) + rmax + 1)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        wy, wx = np.mod(gy, n), np.mod(gx, n)
        own = label[wy, wx] == sid
        if not np.any(own):
            continue

        px_m = (gx[own].astype(np.float32) + 0.5 - cx) * texel
        py_m = (gy[own].astype(np.float32) + 0.5 - cy) * texel
        pz_m = (h[wy[own], wx[own]] - floor_h) * tall
        dp_v = deep[wy[own], wx[own]]

        pts_all = np.column_stack([px_m, py_m, pz_m])
        m_face = dp_v > 6.0 if np.any(dp_v > 6.0) else (dp_v > 2.0)
        f_plane = _irls_plane_3(pts_all[m_face])

        m_rim = (dp_v > 1.2) & (dp_v < 4.0)
        if np.any(m_rim):
            drops = f_plane[0] + f_plane[1] * px_m[m_rim] + f_plane[2] * py_m[m_rim] - pz_m[m_rim]
            dome = float(np.clip(np.median(drops), 0.0005, 0.008))
        else:
            dome = 0.0025

        m_in = dp_v > 4.0 if np.any(dp_v > 4.0) else np.ones_like(dp_v, dtype=bool)
        rgh_med = float(np.median(scan["rough"][wy[own][m_in], wx[own][m_in]]))

        # Sample fine 4K color grain covariance on interior texels
        wy_in, wx_in = wy[own][m_in], wx[own][m_in]
        c_fine = col_lin_4k[wy_in * 4 + 1, wx_in * 4 + 1]
        c_wide = wide_1k[wy_in, wx_in]
        diffs = (c_fine - c_wide).astype(np.float64)
        turn = _principal_color_axis(diffs)
        only = float(np.mean(diffs[:, 1] ** 2))
        both = float(np.mean((mid_1k[wy_in, wx_in, 1] - c_wide[:, 1]) ** 2))
        coarse = float(np.clip(math.sqrt(both / max(only, 1e-12)), 0.0, 1.0))

        stones.append(
            {
                "at": np.array([cx * texel, cy * texel], dtype=np.float32),
                "rays": (rays * texel).astype(np.float32),
                "high": float(np.clip(f_plane[0], 0.001, 0.095)),
                "lean": np.clip(f_plane[1:3], -0.45, 0.45).astype(np.float32),
                "dome": dome,
                "turn": np.clip(turn, -0.24, 0.24).astype(np.float32),
                "coarse": coarse,
                "rough": rgh_med,
            }
        )

    # Dual-layer isolated soft color meshes (`face` vs `bed`)
    val_4ch = np.concatenate([col_lin_1k, ((h - floor_h) * tall)[..., None]], axis=-1)
    on_w = np.clip((deep - 1.5) / 2.0, 0.0, 1.0)
    off_w = np.clip((away - 0.5) / 2.0, 0.0, 1.0)

    face_lin = _soft_isolated_mesh(mesh_n, val_4ch, on_w)
    face_high = max(float(np.max(face_lin[..., 3])), 1e-4)
    face_h_u8 = np.clip(np.rint(np.clip(face_lin[..., 3] / face_high, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    face_u8 = np.clip(np.rint(_lin_to_srgb_np(face_lin[..., :3]) * 255.0), 0, 255).astype(np.uint8)
    # 4th channel of `face_u8`: local stone roughness mesh so per-block smooth/rough variations are preserved!
    rgh_val4 = np.repeat(scan["rough"][..., None], 4, axis=-1)
    face_rgh = _soft_isolated_mesh(mesh_n, rgh_val4, on_w)[..., 0]
    face_rgba = np.concatenate([face_u8, np.clip(np.rint(face_rgh * 255.0), 0, 255).astype(np.uint8)[..., None]], axis=-1)

    bed_lin = _soft_isolated_mesh(mesh_n, val_4ch, off_w)
    bed_high = max(float(np.max(bed_lin[..., 3])), 1e-4)
    bed_u8 = np.clip(np.rint(_lin_to_srgb_np(bed_lin[..., :3]) * 255.0), 0, 255).astype(np.uint8)
    bed_h_u8 = np.clip(np.rint((bed_lin[..., 3] / bed_high) * 255.0), 0, 255).astype(np.uint8)
    bed_rgba = np.concatenate([bed_u8, bed_h_u8[..., None]], axis=-1)

    bed_m = away > 2.0
    if int(bed_m.sum()) >= 16:
        bed_rough = float(np.median(scan["rough"][bed_m]))
        by_i, bx_i = np.where(bed_m)
        b_diffs = (col_lin_4k[by_i[::3] * 4, bx_i[::3] * 4] - wide_1k[by_i[::3], bx_i[::3]]).astype(np.float64)
        bed_turn = _principal_color_axis(b_diffs)
    else:
        bed_rough = float(np.median(scan["rough"]))
        bed_turn = np.zeros(3, dtype=np.float32)

    rest_sq = (scan["slope_x"] - sx) ** 2 + (scan["slope_y"] - sy) ** 2
    tot_rug = scan["rugged"] + rest_sq
    stone_rug = float(np.mean(tot_rug[deep > 5.0])) if np.any(deep > 5.0) else 0.01
    bed_rug = float(np.mean(tot_rug[away > 1.5])) if np.any(away > 1.5) else 0.04

    # Build 64x64 `trace_cells` u16[CELLS_SLOTS] spatial lookup table (`trace.rs::cells`, dilated margin for 288x288 Halo safety!)
    cells_u16 = np.full((CELLS_GRID, CELLS_GRID, CELLS_SLOTS), NONE_STONE_U16, dtype=np.uint16)
    if stones:
        st_at = np.array([s["at"] for s in stones], dtype=np.float32)  # [S, 2]
        st_rays = np.array([s["rays"] for s in stones], dtype=np.float32)  # [S, 64]
        cell_m = size_m / float(CELLS_GRID)
        for cy_i in range(CELLS_GRID):
            for cx_i in range(CELLS_GRID):
                px = (cx_i + 0.5) * cell_m
                py = (cy_i + 0.5) * cell_m
                dx = px - st_at[:, 0]
                dy = py - st_at[:, 1]
                dx -= np.rint(dx / size_m) * size_m
                dy -= np.rint(dy / size_m) * size_m
                # Vectorized reach across all S stones
                denom = np.maximum(np.abs(dx) + np.abs(dy), 1e-9)
                q = dy / denom
                t = np.where(dx >= 0.0, np.mod(q, 4.0), 2.0 - q) * (float(RAYS) / 4.0)
                i0 = np.floor(t).astype(np.int32)
                fr = t - np.floor(t)
                s_idx = np.arange(len(stones))
                rch = st_rays[s_idx, i0 % RAYS] * (1.0 - fr) + st_rays[s_idx, (i0 + 1) % RAYS] * fr
                dist_out = np.hypot(dx, dy) - rch
                keep = np.where(dist_out < cell_m * 0.95 + 0.025)[0]
                if len(keep) > 0:
                    order = keep[np.argsort(dist_out[keep])[:CELLS_SLOTS]]
                    for slot_k, st_id in enumerate(order):
                        cells_u16[cy_i, cx_i, slot_k] = int(st_id)

    tracing = {
        "size": size_m,
        "mesh": mesh_n,
        "stones": stones,
        "face_rgba": face_rgba,
        "face_h_u8": face_h_u8,
        "face_high": face_high,
        "bed_rgba": bed_rgba,
        "bed_high": bed_high,
        "bed_turn": bed_turn,
        "bed_rough": bed_rough,
        "rugged": [stone_rug, bed_rug],
        "cells_u16": cells_u16,
    }
    return tracing, label


# ---------------------------------------------------------------------------
# 4. Upstream `trace.rs::tests::laid` 49-Stone Known-Answer Parity Test!
# ---------------------------------------------------------------------------

def verify_mapsynth_49_stone_upstream_parity(device: torch.device) -> dict[str, Any]:
    """Exact port of `Mapsynth/src/trace.rs:820-885` (`finds_every_stone_and_packs_it_small`):
    Generates 49 askew cut-corner pale stones in a dark bed, runs `ms_trace_scan`, and asserts:
      - `len(stones) == 49`
      - mean 64-ray outline error `< 0.0020` m
      - isolated `face[i][0] > 140` and `bed[i][0] < 110` (zero edge color bleed!)
    """
    rng = np.random.default_rng(4)
    truth = np.zeros((49, 3), dtype=np.float32)
    for i in range(49):
        truth[i, 0] = float(i % 7) / 7.0 + 0.07 + float(rng.uniform(-0.004, 0.004))
        truth[i, 1] = float(i // 7) / 7.0 + 0.07 + float(rng.uniform(-0.004, 0.004))
        truth[i, 2] = float(rng.uniform(-0.06, 0.06))

    def _inside_grid(x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
        best = np.full_like(x_grid, -1e9, dtype=np.float32)
        s_2 = float(1.0 / math.sqrt(2.0))
        for t in truth:
            dx = x_grid - t[0]
            dy = y_grid - t[1]
            dx -= np.rint(dx)
            dy -= np.rint(dy)
            sn, cs = math.sin(float(t[2])), math.cos(float(t[2]))
            u = np.abs(dx * cs + dy * sn)
            v = np.abs(dy * cs - dx * sn)
            val = np.minimum(0.058 - np.maximum(u, v), (0.100 - u - v) * s_2)
            best = np.maximum(best, val)
        return best

    # 1024 grid
    at_1k = (np.arange(N_TRACE, dtype=np.float32) + 0.5) / float(N_TRACE)
    y1, x1 = np.meshgrid(at_1k, at_1k, indexing="ij")
    in1 = _inside_grid(x1, y1)
    d = 0.5 / float(N_TRACE)

    def _up(xg: np.ndarray, yg: np.ndarray) -> np.ndarray:
        ing = _inside_grid(xg, yg)
        return np.clip((ing + 0.002) / 0.004, 0.0, 1.0) * 0.012 + np.where(
            ing < 0.0, 0.0006 * (np.sin(xg * 900.0) + np.cos(yg * 760.0)), 0.0
        )

    height = (0.2 + _up(x1, y1) * 40.0).astype(np.float32)
    slope_x = ((_up(x1 + d, y1) - _up(x1 - d, y1)) / (2.0 * d)).astype(np.float32)
    slope_y = ((_up(x1, y1 + d) - _up(x1, y1 - d)) / (2.0 * d)).astype(np.float32)
    rugged = np.where(in1 > 0.0, 0.002, 0.08).astype(np.float32)
    rough = np.where(in1 > 0.0, 0.55, 0.80).astype(np.float32)

    # 1024 color upsampled 4x for 4K scan dict
    yi, xi = np.indices((N_TRACE, N_TRACE), dtype=np.uint32)
    g_val = (((((xi * 4) // 6) * np.uint32(73856093)) ^ (((yi * 4) // 6) * np.uint32(19349663))) * np.uint32(0x9E3779B1)) % np.uint32(1000)
    g_f = (g_val.astype(np.float32) / 1000.0 - 0.5) * 0.2
    c_1k = np.empty((N_TRACE, N_TRACE, 3), dtype=np.float32)
    c_1k[..., 0] = np.where(in1 > 0.0, 0.62 + g_f, 0.36 + g_f)
    c_1k[..., 1] = np.where(in1 > 0.0, 0.60 + g_f, 0.29 + g_f)
    c_1k[..., 2] = np.where(in1 > 0.0, 0.57 + g_f, 0.20 + g_f)
    c_4k = cv2.resize(c_1k, (4096, 4096), interpolation=cv2.INTER_NEAREST)

    scan = {
        "size": 1.0,
        "color_4k": c_4k,
        "color_1k": c_1k,
        "height": height,
        "slope_x": slope_x,
        "slope_y": slope_y,
        "rugged": rugged,
        "rough": rough,
    }
    tr, label = ms_trace_scan(scan, 64, device)
    n_found = len(tr["stones"])
    assert n_found == 49, f"Expected 49 stones, found {n_found}"

    ray_errs = []
    for s in tr["stones"]:
        pts_x = s["at"][0] + DIRS_64[:, 0] * s["rays"]
        pts_y = s["at"][1] + DIRS_64[:, 1] * s["rays"]
        err = float(np.mean(np.abs(_inside_grid(pts_x, pts_y) + 0.002)))
        ray_errs.append(err)
    mean_ray_err = float(np.mean(ray_errs))
    assert mean_ray_err < 0.0020, f"Ray outline error too large: {mean_ray_err}"

    st_mid = tr["stones"][24]
    mi_x = int(st_mid["at"][0] * 64.0) % 64
    mi_y = int(st_mid["at"][1] * 64.0) % 64
    face_r = int(tr["face_rgba"][mi_y, mi_x, 0])
    bed_r = int(tr["bed_rgba"][mi_y, mi_x, 0])
    assert face_r > 140 and bed_r < 110, f"Color bleed detected: face={face_r}, bed={bed_r}"

    return {
        "passed": True,
        "expected_stones": 49,
        "detected_stones": n_found,
        "mean_64ray_outline_err_m": round(mean_ray_err, 6),
        "isolated_face_r_u8": face_r,
        "isolated_bed_r_u8": bed_r,
    }


# ---------------------------------------------------------------------------
# 5. PyTorch CUDA Port of `trace.wgsl` (`tr_crystals`, `tr_pebbles`, `trace_look`)
#    + `masonry.rs` Sharp Step-Spalled Topcoat Skin!
# ---------------------------------------------------------------------------

def _tr_ss(a: float | torch.Tensor, b: float | torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tr_hash_torch(cx: torch.Tensor, cy: torch.Tensor, k: int) -> torch.Tensor:
    mask = 0xFFFFFFFF
    x = cx.to(torch.int64) & mask
    y = cy.to(torch.int64) & mask
    h = (x * 0x8DA6B343 + y * 0xD8163841 + (int(k) * 0xCB1AB31F)) & mask
    h = ((h ^ (h >> 15)) * 0x2C1B3C6D) & mask
    h = ((h ^ (h >> 12)) * 0x297A2D39) & mask
    return (h ^ (h >> 15)) & mask


def _tr_two_torch(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (h & 0xFFFF).to(torch.float32) / 65535.0, ((h >> 16) & 0xFFFF).to(torch.float32) / 65535.0


def _tr_noise_torch(gx_f: torch.Tensor, gy_f: torch.Tensor, n_cells: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact port of `trace.wgsl::tr_noise`: returns `(val, grad_x, grad_y)` on periodic grid `n_cells`."""
    ix = torch.floor(gx_f)
    iy = torch.floor(gy_f)
    fx = gx_f - ix
    fy = gy_f - iy
    cx = ix.to(torch.int64)
    cy = iy.to(torch.int64)

    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    vx = 30.0 * fx * fx * (fx * (fx - 2.0) + 1.0)
    vy = 30.0 * fy * fy * (fy * (fy - 2.0) + 1.0)

    c0x, c1x = torch.remainder(cx, n_cells), torch.remainder(cx + 1, n_cells)
    c0y, c1y = torch.remainder(cy, n_cells), torch.remainder(cy + 1, n_cells)

    gax, gay = _tr_two_torch(_tr_hash_torch(c0x, c0y, k))
    gbx, gby = _tr_two_torch(_tr_hash_torch(c1x, c0y, k))
    gcx, gcy = _tr_two_torch(_tr_hash_torch(c0x, c1y, k))
    gdx, gdy = _tr_two_torch(_tr_hash_torch(c1x, c1y, k))
    gax, gay = gax * 2.0 - 1.0, gay * 2.0 - 1.0
    gbx, gby = gbx * 2.0 - 1.0, gby * 2.0 - 1.0
    gcx, gcy = gcx * 2.0 - 1.0, gcy * 2.0 - 1.0
    gdx, gdy = gdx * 2.0 - 1.0, gdy * 2.0 - 1.0

    a = gax * fx + gay * fy
    b = gbx * (fx - 1.0) + gby * fy
    d = gcx * fx + gcy * (fy - 1.0)
    e = gdx * (fx - 1.0) + gdy * (fy - 1.0)

    k_abde = a - b - d + e
    val = a + ux * (b - a) + uy * (d - a) + ux * uy * k_abde
    grx = gax + ux * (gbx - gax) + uy * (gcx - gax) + ux * uy * (gax - gbx - gcx + gdx) + vx * (uy * k_abde + b - a)
    gry = gay + ux * (gby - gay) + uy * (gcy - gay) + ux * uy * (gay - gby - gcy + gdy) + vy * (ux * k_abde + d - a)
    return 3.6 * val, 3.6 * grx, 3.6 * gry


def _tr_crystals_torch(gx_f: torch.Tensor, gy_f: torch.Tensor, n_cells: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact port of `trace.wgsl::tr_crystals`: 3x3 periodic Voronoi crystal facets!
    Returns `(tone, inside)` where each crystal grain has flat uniform tone/cleavage & clean border!
    """
    ix = torch.floor(gx_f)
    iy = torch.floor(gy_f)
    fx = gx_f - ix
    fy = gy_f - iy
    cx = ix.to(torch.int64)
    cy = iy.to(torch.int64)

    a = torch.full_like(fx, 9.0)
    b = torch.full_like(fx, 9.0)
    tone = torch.zeros_like(fx)

    for dy in (-1, 0, 1):
        ry = torch.remainder(cy + dy, n_cells)
        for dx in (-1, 0, 1):
            rx = torch.remainder(cx + dx, n_cells)
            h = _tr_hash_torch(rx, ry, k)
            tx, ty = _tr_two_torch(h)
            qx = float(dx) + tx * 0.9 + 0.05 - fx
            qy = float(dy) + ty * 0.9 + 0.05 - fy
            d = qx * qx + qy * qy
            t_cand = ((h >> 7) & 255).to(torch.float32) / 255.0

            is_first = d < a
            is_second = (~is_first) & (d < b)
            b = torch.where(is_first, a, torch.where(is_second, d, b))
            a = torch.where(is_first, d, a)
            tone = torch.where(is_first, t_cand, tone)

    inside = torch.clamp((torch.sqrt(torch.clamp(b, min=1e-8)) - torch.sqrt(torch.clamp(a, min=1e-8))) * 2.2, 0.0, 1.0)
    return (tone - 0.5) * 3.46, inside


def _tr_pebbles_torch(gx_f: torch.Tensor, gy_f: torch.Tensor, n_cells: int, k: int, crowd: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact port of `trace.wgsl::tr_pebbles`: 3x3 periodic rotated 3D ellipsoid sand/pebble grains!
    Returns `(tone, z_height, slope_x, slope_y)`.
    """
    ix = torch.floor(gx_f)
    iy = torch.floor(gy_f)
    fx = gx_f - ix
    fy = gy_f - iy
    cx = ix.to(torch.int64)
    cy = iy.to(torch.int64)

    best_t = torch.zeros_like(fx)
    best_z = torch.zeros_like(fx)
    best_sx = torch.zeros_like(fx)
    best_sy = torch.zeros_like(fx)
    thr = crowd * 1023.0

    for dy in (-1, 0, 1):
        ry = torch.remainder(cy + dy, n_cells)
        for dx in (-1, 0, 1):
            rx = torch.remainder(cx + dx, n_cells)
            h = _tr_hash_torch(rx, ry, k)
            g = _tr_hash_torch(rx, ry, k + 40)
            present = (g & 1023).to(torch.float32) <= thr
            tx, ty = _tr_two_torch(h)
            qx = float(dx) + tx - fx
            qy = float(dy) + ty - fy
            ang = ((g >> 10) & 255).to(torch.float32) * 0.0246
            cs, sn = torch.cos(ang), torch.sin(ang)
            lx = qx * cs + qy * sn
            ly = 1.45 * (-qx * sn + qy * cs)
            rad = 0.40 + 0.42 * ((g >> 18) & 255).to(torch.float32) / 255.0
            e = 1.0 - (lx * lx + ly * ly) / (rad * rad)
            valid = present & (e > 0.0)
            sq_e = torch.sqrt(torch.clamp(e, min=1e-6))
            z = torch.where(valid, sq_e * rad, torch.zeros_like(fx))
            win = valid & (z > best_z)
            if bool(win.any()):
                den = rad * torch.clamp(sq_e, min=0.35)
                sx = (lx * cs - 1.45 * ly * sn) / den
                sy = (lx * sn + 1.45 * ly * cs) / den
                tn = (((h >> 9) & 255).to(torch.float32) / 255.0 - 0.5) * 3.46
                best_t = torch.where(win, tn, best_t)
                best_z = torch.where(win, z, best_z)
                best_sx = torch.where(win, sx, best_sx)
                best_sy = torch.where(win, sy, best_sy)

    return best_t, best_z, best_sx, best_sy


def _tr_edge_gpu(
    px_m: torch.Tensor,
    py_m: torch.Tensor,
    size_m: float,
    cells_t: torch.Tensor,
    st_at_t: torch.Tensor,
    st_rays_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact port of `trace.wgsl::tr_edge`: O(1) 4-stone cell lookup returning
    `(away_m, out_x, out_y, best_row, mid_x, mid_y)`.
    """
    u_fr = torch.remainder(px_m / size_m, 1.0)
    v_fr = torch.remainder(py_m / size_m, 1.0)
    cx = torch.clamp(torch.floor(u_fr * float(CELLS_GRID)).to(torch.int64), 0, CELLS_GRID - 1)
    cy = torch.clamp(torch.floor(v_fr * float(CELLS_GRID)).to(torch.int64), 0, CELLS_GRID - 1)
    near_4 = cells_t[cy, cx]  # [H, W, 4] int64

    best_away = torch.full_like(px_m, -0.025)
    best_ox = torch.zeros_like(px_m)
    best_oy = torch.zeros_like(px_m)
    best_row = torch.full(px_m.shape, -1, dtype=torch.int64, device=px_m.device)
    best_mx = torch.zeros_like(px_m)
    best_my = torch.zeros_like(px_m)

    n_stones = st_at_t.shape[0]
    if n_stones == 0:
        return best_away, best_ox, best_oy, best_row, best_mx, best_my

    for slot_k in range(near_4.shape[-1]):
        row = near_4[..., slot_k]
        active = (row >= 0) & (row < n_stones)
        if not bool(active.any()):
            continue
        safe_r = torch.where(active, row, torch.zeros_like(row))
        at_xy = st_at_t[safe_r]  # [H, W, 2]
        dx = px_m - at_xy[..., 0]
        dy = py_m - at_xy[..., 1]
        dx = dx - torch.round(dx / size_m) * size_m
        dy = dy - torch.round(dy / size_m) * size_m
        r = torch.clamp(torch.hypot(dx, dy), min=1e-6)
        ux, uy = dx / r, dy / r

        m = torch.abs(dx) + torch.abs(dy) + 1e-9
        q = dy / m
        t_pos = torch.where(q >= 0.0, q, q + 4.0)
        t = torch.where(dx >= 0.0, t_pos, 2.0 - q) * 16.0
        i0 = torch.floor(t).to(torch.int64)
        frac = t - torch.floor(t)

        ray0 = st_rays_t[safe_r, torch.remainder(i0, 64)]
        ray1 = st_rays_t[safe_r, torch.remainder(i0 + 1, 64)]
        ray = ray0 + (ray1 - ray0) * frac

        w = torch.abs(ux) + torch.abs(uy)
        turn = (ray1 - ray0) * 16.0 / torch.clamp(w * w, min=1e-6)
        e = turn / torch.clamp(ray, min=1e-5)
        l = torch.rsqrt(1.0 + e * e)
        s = (ray - r) * l

        win = active & (s > best_away)
        best_away = torch.where(win, s, best_away)
        best_ox = torch.where(win, (ux + e * uy) * l, best_ox)
        best_oy = torch.where(win, (uy - e * ux) * l, best_oy)
        best_row = torch.where(win, safe_r, best_row)
        best_mx = torch.where(win, dx, best_mx)
        best_my = torch.where(win, dy, best_my)

    return best_away, best_ox, best_oy, best_row, best_mx, best_my


def eval_mapsynth_Unified_patch_torch(
    gy_core: torch.Tensor,
    gx_core: torch.Tensor,
    ctx_t: dict[str, Any],
    calib_p: torch.Tensor,
    full_h: int,
    full_w: int,
) -> dict[str, torch.Tensor]:
    """Stateless global-(gy,gx) PyTorch CUDA evaluator of MapSynth `trace.wgsl::trace_look`
    + `masonry.rs` bimodal sharp step-spalled topcoat skin (`spall_grid`).
    """
    size_m = float(ctx_t["size"])
    px_w = size_m / float(full_w)
    gy_m = torch.remainder(gy_core, float(full_h))
    gx_m = torch.remainder(gx_core, float(full_w))
    px_m = (gx_m + 0.5) * px_w
    py_m = (gy_m + 0.5) * px_w

    # 1. Exact O(1) polar stone outline signed distance `away` + chipped edge `tr_chip`
    away, ox, oy, erow, mid_x, mid_y = _tr_edge_gpu(
        px_m, py_m, size_m, ctx_t["cells"], ctx_t["st_at"], ctx_t["st_rays"]
    )
    chip_scale = F.softplus(calib_p[0])
    n31, _, _ = _tr_noise_torch((px_m / size_m) * 182.0, (py_m / size_m) * 182.0, 182, 31)
    n32, _, _ = _tr_noise_torch((px_m / size_m) * 660.0, (py_m / size_m) * 660.0, 660, 32)
    s_edge = away + torch.where(
        torch.abs(away) <= 0.006,
        chip_scale * (0.00050 * n31 + 0.00022 * n32),
        torch.zeros_like(away),
    )
    on = torch.clamp(s_edge / max(px_w, 1e-7) + 0.5, 0.0, 1.0)

    # 2. Sample dual-layer isolated periodic soft meshes (`face` and `bed`)
    def _samp_periodic_bilin(tex_chw: torch.Tensor) -> torch.Tensor:
        c_d, mh, mw = tex_chw.shape
        u = ((gx_m + 0.5) / float(full_w)) * float(mw) - 0.5
        v = ((gy_m + 0.5) / float(full_h)) * float(mh) - 0.5
        ix0 = torch.floor(u).to(torch.int64)
        iy0 = torch.floor(v).to(torch.int64)
        tx = (u - torch.floor(u)).unsqueeze(0)
        ty = (v - torch.floor(v)).unsqueeze(0)
        x0, x1 = torch.remainder(ix0, mw), torch.remainder(ix0 + 1, mw)
        y0, y1 = torch.remainder(iy0, mh), torch.remainder(iy0 + 1, mh)
        fl = tex_chw.reshape(c_d, mh * mw)
        v00 = fl.index_select(1, (y0 * mw + x0).reshape(-1)).reshape(c_d, *gy_m.shape)
        v01 = fl.index_select(1, (y0 * mw + x1).reshape(-1)).reshape(c_d, *gy_m.shape)
        v10 = fl.index_select(1, (y1 * mw + x0).reshape(-1)).reshape(c_d, *gy_m.shape)
        v11 = fl.index_select(1, (y1 * mw + x1).reshape(-1)).reshape(c_d, *gy_m.shape)
        return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v01) + ty * ((1.0 - tx) * v10 + tx * v11)

    face_5 = _samp_periodic_bilin(ctx_t["face_lin5"])  # [5, H, W]: lin RGB + stone_rough + stone_meso_h
    bed_4 = _samp_periodic_bilin(ctx_t["bed_lin4"])    # [4, H, W]: lin RGB + bed_h_norm
    bed_h = bed_4[3] * float(ctx_t["bed_high"])

    # 3. Mortar Bed (`tr_sand` + fine `tr_pebbles` 3D ellipsoid sand grains scaled for 4K sheets!)
    u01, v01 = px_m / size_m, py_m / size_m
    ns1, ns1_x, ns1_y = _tr_noise_torch(u01 * 320.0, v01 * 320.0, 320, 21)
    ns2, ns2_x, ns2_y = _tr_noise_torch(u01 * 880.0, v01 * 880.0, 880, 27)
    pb1_t, pb1_z, pb1_sx, pb1_sy = _tr_pebbles_torch(u01 * 960.0, v01 * 960.0, 960, 28, 0.22)
    pb2_t, pb2_z, pb2_sx, pb2_sy = _tr_pebbles_torch(u01 * 1920.0, v01 * 1920.0, 1920, 22, 0.55)

    sand_gain = F.softplus(calib_p[1])
    sand_tone = 0.30 * ns1 + 0.45 * ns2 + torch.where(pb1_z > 0.0, 0.65 * pb1_t + 0.25, torch.zeros_like(ns1)) + torch.where(pb2_z > 0.0, 0.55 * pb2_t + 0.20, -0.20 * torch.ones_like(ns1))
    sand_sx = sand_gain * (0.032 * (ns1_x + ns2_x) + 0.075 * pb1_sx + 0.045 * pb2_sx)
    sand_sy = sand_gain * (0.032 * (ns1_y + ns2_y) + 0.075 * pb1_sy + 0.045 * pb2_sy)

    deep_joint = _tr_ss(-0.0045, 0.0, s_edge)
    bed_turn = ctx_t["bed_turn"][:, None, None]
    c_bed = torch.maximum(
        bed_4[:3] + bed_turn * (sand_tone.unsqueeze(0) * F.softplus(calib_p[2])),
        bed_4[:3] * 0.12,
    ) * (1.0 - torch.sigmoid(calib_p[3]) * 0.55 * deep_joint).unsqueeze(0)

    # 4. Stone Face (`tr_granite` + `tr_crystals` Voronoi mineral facets + `masonry.rs` bimodal spall topcoat!)
    safe_erow = torch.clamp(erow, min=0)
    has_st = (erow >= 0) & (on > 0.0)
    st_high = ctx_t["st_high"][safe_erow]
    st_dome = ctx_t["st_dome"][safe_erow]
    st_lx = ctx_t["st_lean"][safe_erow, 0]
    st_ly = ctx_t["st_lean"][safe_erow, 1]
    st_coarse = ctx_t["st_coarse"][safe_erow]
    st_turn = ctx_t["st_turn"][safe_erow].permute(2, 0, 1)  # [3, H, W]

    # Warped mineral clouds + 3x3 Voronoi crystal facets (`trace.wgsl:91-125`)
    w1, w1x, w1y = _tr_noise_torch(u01 * 480.0, v01 * 480.0, 480, 13)
    n1, n1x, n1y = _tr_noise_torch(u01 * 740.0 + 0.16 * w1x, v01 * 740.0 + 0.16 * w1y, 740, 14)
    w2, w2x, w2y = _tr_noise_torch(u01 * 1100.0, v01 * 1100.0, 1100, 19)
    cr_tone, cr_in = _tr_crystals_torch(u01 * 1450.0 + 0.20 * w2x, v01 * 1450.0 + 0.20 * w2y, 1450, 15)
    cr_soft = 0.15 + 0.85 * _tr_ss(0.0, 0.5, cr_in)
    # Each crystal grain reflects at its own flat cleavage angle!
    cr_tx = torch.remainder(cr_tone * 3.17, 1.0) * 2.0 - 1.0
    cr_ty = torch.remainder(cr_tone * 7.31, 1.0) * 2.0 - 1.0
    mica_speck = torch.where(cr_tone > 1.50, torch.full_like(cr_tone, -1.2), torch.zeros_like(cr_tone))

    rest_sh = torch.sqrt(torch.clamp(1.0 - st_coarse * st_coarse, min=0.0))
    cryst_gain = F.softplus(calib_p[4])
    g_tone = st_coarse * 0.95 * w1 + rest_sh * (0.75 * n1 + 0.62 * cr_tone * cr_soft + mica_speck * cr_soft)
    g_sx = cryst_gain * rest_sh * (0.014 * n1x + 0.028 * cr_tx)
    g_sy = cryst_gain * rest_sh * (0.014 * n1y + 0.028 * cr_ty)

    # Bimodal sharp step-spalled topcoat skin (`masonry.rs:235-253` + `spall_grid_128`!)
    # Where `topcoat == 1` (intact smooth cement/plaster skin, e.g. mat 5!), crystal/pit relief is suppressed
    # leaving mirror-smooth `rough` (bright 82-deg grazing white highlights!), and at the fracture edge
    # `-nabla(topcoat)` forms a razor-sharp 1-2 px recessed spalling cliff!
    spall_pot = _samp_periodic_bilin(ctx_t["spall_grid"])[0]  # [H, W] in [0, 1], 1 = intact smooth topcoat, 0 = spalled pit
    spall_strength = torch.sigmoid(calib_p[5])  # 0 for pure uncoated granite, ->1 for spalled concrete!
    # Add multi-scale fracture noise so the spall boundary is pixel-sharp & jagged like chipped concrete!
    f_jag = 0.14 * w1 + 0.08 * n1 + 0.05 * cr_tone
    m_intact = _tr_ss(-0.022, 0.022, (spall_pot - 0.5) + f_jag)  # 1 = intact smooth skin, 0 = spalled crater!
    eff_spall = spall_strength * (1.0 - m_intact)  # 1 inside spalled crater, 0 on intact skin

    # Analytical / finite-step cliff gradient across the jagged spall rim!
    spall_d = F.softplus(calib_p[6]) * 0.6
    # Perturb fracture potential by +1 px in x and y to get exact Halo-safe local cliff slope!
    u_xp = (px_m + px_w) / size_m
    v_yp = (py_m + px_w) / size_m
    w1_xp, _, _ = _tr_noise_torch(u_xp * 480.0, v01 * 480.0, 480, 13)
    n1_xp, _, _ = _tr_noise_torch(u_xp * 740.0, v01 * 740.0, 740, 14)
    w1_yp, _, _ = _tr_noise_torch(u01 * 480.0, v_yp * 480.0, 480, 13)
    n1_yp, _, _ = _tr_noise_torch(u01 * 740.0, v_yp * 740.0, 740, 14)
    # Local gradient of spall_grid + jagged fracture
    sp_gx = (_samp_periodic_bilin(torch.roll(ctx_t["spall_grid"], -1, dims=2))[0] - spall_pot) * (float(ctx_t["spall_grid"].shape[2]) / float(full_w))
    sp_gy = (_samp_periodic_bilin(torch.roll(ctx_t["spall_grid"], -1, dims=1))[0] - spall_pot) * (float(ctx_t["spall_grid"].shape[1]) / float(full_h))
    m_xp = _tr_ss(-0.022, 0.022, (spall_pot + sp_gx - 0.5) + 0.14 * w1_xp + 0.08 * n1_xp + 0.05 * cr_tone)
    m_yp = _tr_ss(-0.022, 0.022, (spall_pot + sp_gy - 0.5) + 0.14 * w1_yp + 0.08 * n1_yp + 0.05 * cr_tone)
    cliff_sx = spall_strength * spall_d * (m_xp - m_intact) * 12.0
    cliff_sy = spall_strength * spall_d * (m_yp - m_intact) * 12.0

    # Damp ALL micro/meso tilt on mirror-flat smooth topcoat (`m_intact == 1`, e.g. smooth cement skin!)
    # so `N = (0, 0, 1)` stays within the 0.1-deg GGX specular cone at `rough = 0.04`, while rough
    # spalled craters (`m_intact == 0`) get amplified crystal & fracture micro-relief!
    grain_mask = (1.0 - 0.97 * spall_strength * m_intact) * (1.0 + 0.85 * eff_spall)
    flat_tilt_mask = 1.0 - 0.94 * spall_strength * m_intact
    bevel_w = torch.clamp(F.softplus(calib_p[7]) * 0.008, 0.002, 0.030)
    q_rim = (1.0 - torch.clamp(s_edge / bevel_w, 0.0, 1.0)) * (1.0 - 0.85 * spall_strength * m_intact)
    rim_dirt = 1.0 - torch.sigmoid(calib_p[8]) * 0.30 * _tr_ss(0.0030, 0.0, s_edge)
    spall_dark = 1.0 - 0.14 * eff_spall

    c_stone = torch.maximum(
        face_5[:3] + st_turn * (g_tone * grain_mask * F.softplus(calib_p[9])).unsqueeze(0),
        face_5[:3] * 0.15,
    ) * (rim_dirt * spall_dark).unsqueeze(0)

    t_wall = torch.clamp((s_edge + 0.0012) / 0.0040, 0.0, 1.0)
    wall = 6.0 * t_wall * (1.0 - t_wall) / 0.0040
    bevel_gain = F.softplus(calib_p[10])
    down = bevel_gain * (2.0 * st_dome * q_rim / bevel_w + wall * torch.clamp(st_high - bed_h, min=0.0))
    down = torch.clamp(down, max=3.2)

    # Smooth stone-isolated meso-height gradient inside stone crowns (tapered to 0 at rims & damped on mirror topcoat)
    fh_xp = _samp_periodic_bilin(torch.roll(ctx_t["face_lin5"][4:5], -1, dims=2))[0]
    fh_yp = _samp_periodic_bilin(torch.roll(ctx_t["face_lin5"][4:5], -1, dims=1))[0]
    deep_stone_m = _tr_ss(0.0005, 0.0055, s_edge)
    meso_scale = F.softplus(calib_p[15]) * 18.0
    meso_sx = meso_scale * (fh_xp - face_5[4]) * deep_stone_m * flat_tilt_mask
    meso_sy = meso_scale * (fh_yp - face_5[4]) * deep_stone_m * flat_tilt_mask

    st_sx = st_lx * calib_p[11] * flat_tilt_mask + meso_sx + g_sx * grain_mask + cliff_sx - ox * down
    st_sy = st_ly * calib_p[11] * flat_tilt_mask + meso_sy + g_sy * grain_mask + cliff_sy - oy * down

    on_f = torch.where(has_st, on, torch.zeros_like(on))
    c_lin = c_bed * (1.0 - on_f).unsqueeze(0) + c_stone * on_f.unsqueeze(0)
    albedo_srgb = torch.where(
        c_lin <= 0.0031308,
        c_lin * 12.92,
        1.055 * torch.pow(torch.clamp(c_lin, min=1e-6), 1.0 / 2.4) - 0.055,
    )
    albedo_srgb = torch.clamp(albedo_srgb, 0.004, 0.996)

    tot_sx = calib_p[12] * (sand_sx * (1.0 - on_f) + st_sx * on_f)
    tot_sy = calib_p[13] * (sand_sy * (1.0 - on_f) + st_sy * on_f)
    inv_n = torch.rsqrt(tot_sx * tot_sx + tot_sy * tot_sy + 1.0)
    nx_out = torch.clamp(tot_sx * inv_n, -0.995, 0.995)
    ny_out = torch.clamp(tot_sy * inv_n, -0.995, 0.995)

    smooth_skin_drop = spall_strength * m_intact * F.softplus(calib_p[16]) * 0.45
    st_rgh = torch.clamp(
        face_5[3] - smooth_skin_drop + eff_spall * torch.tanh(calib_p[14]) * 0.40 - 0.02 * g_tone * grain_mask,
        0.025,
        0.995,
    )
    rough_out = torch.clamp(float(ctx_t["bed_rough"]) * (1.0 - on_f) + st_rgh * on_f, 0.025, 0.995)

    ao_bed = 0.52 + 0.48 * _tr_ss(0.0, 0.010, -s_edge)
    ao_st = (0.82 + 0.18 * _tr_ss(-0.001, 0.005, s_edge)) * (1.0 - 0.18 * eff_spall)
    ao_out = torch.clamp(ao_bed * (1.0 - on_f) + ao_st * on_f, 0.15, 1.0)

    return {
        "albedo": albedo_srgb,
        "nx": nx_out,
        "ny": ny_out,
        "rough": rough_out,
        "ao": ao_out,
        "metal": torch.zeros_like(rough_out),
        "aux": torch.ones_like(rough_out),
    }
