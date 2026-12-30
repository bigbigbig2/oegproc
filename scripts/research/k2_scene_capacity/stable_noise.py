"""Explicit integer-periodic PCG3D field, protocol 443fc2d.

Queries are u32[N,4]: x/y i32 bit patterns, seed, configuration index.
Configurations are i32[M,8]: W,H,octave,reserved,B00,B01,B10,B11.
Results are u32[N,8]: nearest, bilinear, signed dgrid X/Y bit patterns,
dNative X/Y float32 bits, and centered nearest/bilinear float32 bits.
The fixed forward is discrete. Torch differentiation is a declared relaxed
bilinear/quantization proxy, never the derivative of that discrete program.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MAX_POINTS = 262144
MAX_CONFIGS = 1024
MASK32 = 0xffffffff
UPSTREAM = Path(__file__).resolve().parent / "upstream/pcg3d"


def verify_upstream():
    manifest = json.loads((UPSTREAM / "manifest.json").read_bytes())
    if manifest["revision"] != "1fb719e274fcb81a4bcbb10ba01d4f0021d1aaef":
        raise ValueError("PCG3D author revision changed")
    for record in manifest["files"]:
        if hashlib.sha256((UPSTREAM / record["file"]).read_bytes()).hexdigest() != record["lf_sha256"]:
            raise ValueError("PCG3D author archive changed")
    return manifest


def validate(queries, configurations):
    q, c = np.asarray(queries), np.asarray(configurations)
    if q.dtype != np.uint32 or q.ndim != 2 or q.shape[1] != 4 or not 1 <= len(q) <= MAX_POINTS:
        raise ValueError("Expected bounded u32[N,4] queries")
    if c.dtype != np.int32 or c.ndim != 2 or c.shape[1] != 8 or not 1 <= len(c) <= MAX_CONFIGS:
        raise ValueError("Expected bounded i32[M,8] configurations")
    if np.any(q[:, 3] >= len(c)):
        raise ValueError("Configuration index outside supplied table")
    if not np.isin(c[:, :2], [2048, 4096]).all():
        raise ValueError("Noise API supports 2K/4K axes; no implicit 64-pixel fallback")
    if np.any(c[:, 2] < 0) or np.any(c[:, 2] > 7) or np.any(c[:, 3] != 0):
        raise ValueError("Invalid octave or reserved field")
    b = c[:, 4:].astype(np.int64).reshape(-1, 2, 2)
    if np.any(np.abs(b) > 128) or np.any(np.abs(b).sum(axis=2) > 128):
        raise ValueError("Quantized matrix exceeds its signed Q4 domain")
    if np.any(b[:, 0, 0] * b[:, 1, 1] - b[:, 0, 1] * b[:, 1, 0] == 0):
        raise ValueError("Singular quantized matrix")
    return np.ascontiguousarray(q), np.ascontiguousarray(c)


def pack_queries(xy, seeds, configuration_indices=0):
    xy = np.asarray(xy)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.issubdtype(xy.dtype, np.integer):
        raise ValueError("Native coordinates must be signed integers")
    if np.any(xy < -(2**31)) or np.any(xy > 2**31 - 1):
        raise ValueError("Native coordinates exceed i32")
    seeds = np.broadcast_to(np.asarray(seeds), (len(xy),))
    if not np.issubdtype(seeds.dtype, np.integer) or np.any(seeds < 0) or np.any(seeds > MASK32):
        raise ValueError("Seeds must be explicit u32 values")
    indices = np.broadcast_to(np.asarray(configuration_indices), (len(xy),))
    if not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices > MASK32):
        raise ValueError("Configuration indices must be u32")
    return np.column_stack([xy.astype(np.int32).view(np.uint32), seeds, indices]).astype(np.uint32)


def pcg3d_numpy(x, y, seed):
    """Author's exact sequential unsigned operations, evaluated using u64."""
    v = [np.asarray(value, dtype=np.uint64) & MASK32 for value in (x, y, seed)]
    v = [(value * 1664525 + 1013904223) & MASK32 for value in v]
    v[0] = (v[0] + v[1] * v[2]) & MASK32
    v[1] = (v[1] + v[2] * v[0]) & MASK32
    v[2] = (v[2] + v[0] * v[1]) & MASK32
    v = [(value ^ (value >> 16)) & MASK32 for value in v]
    v[0] = (v[0] + v[1] * v[2]) & MASK32
    v[1] = (v[1] + v[2] * v[0]) & MASK32
    v[2] = (v[2] + v[0] * v[1]) & MASK32
    return v[0]


def evaluate_numpy(queries, configurations, *, details=False):
    """Independent vector integer reference; no floating inverse or hash."""
    q, configurations = validate(queries, configurations)
    c = configurations[q[:, 3]].astype(np.int64)
    xy = np.ascontiguousarray(q[:, :2]).view(np.int32).astype(np.int64)
    wrapped = xy % c[:, :2]
    p2 = 2 * wrapped + 1 - c[:, :2]
    b = c[:, 4:].reshape(-1, 2, 2)
    scale = np.left_shift(np.int64(1), c[:, 2])
    numerator = np.sum(b * p2[:, None, :], axis=2) * scale[:, None]
    period = b * (c[:, :2] // 2048)[:, None, :] * scale[:, None, None]
    a, h, j, d = [period[:, row, column] for row, column in ((0, 0), (0, 1), (1, 0), (1, 1))]
    determinant = a * d - h * j

    def corner(k):
        n0 = d * k[:, 0] - h * k[:, 1]
        n1 = a * k[:, 1] - j * k[:, 0]
        quotient = np.stack([n0 // determinant, n1 // determinant], axis=1)
        remainder = k - np.sum(period * quotient[:, None, :], axis=2)
        return (pcg3d_numpy(remainder[:, 0].astype(np.uint32), remainder[:, 1].astype(np.uint32), q[:, 2]) >> 16).astype(np.int64)

    nearest = corner(numerator // 4096)
    low = (numerator - 2048) // 4096
    fraction = numerator - 2048 - low * 4096
    fx, fy = fraction[:, 0], fraction[:, 1]
    values = [corner(low + np.asarray(offset)) for offset in ((0, 0), (1, 0), (0, 1), (1, 1))]
    v00, v10, v01, v11 = values
    top = (v00 * (4096 - fx) + v10 * fx + 2048) >> 12
    bottom = (v01 * (4096 - fx) + v11 * fx + 2048) >> 12
    bilinear = (top * (4096 - fy) + bottom * fy + 2048) >> 12
    derivative_numerator = np.stack([(v10 - v00) * (4096 - fy) + (v11 - v01) * fy,
                                    (v01 - v00) * (4096 - fx) + (v11 - v10) * fx], axis=1)
    derivative = np.sign(derivative_numerator) * ((np.abs(derivative_numerator) + 2048) // 4096)
    native_numerator = np.sum(derivative[:, :, None] * b, axis=1)
    if np.any(np.abs(native_numerator) >= 2**24):
        raise ArithmeticError("Normalized derivative numerator exceeds exact F32 domain")
    native = native_numerator.astype(np.float32) * np.float32(2**-24)
    centered = (2 * np.stack([nearest, bilinear], axis=1) - 65536).astype(np.float32) * np.float32(2**-16)
    words = np.empty((len(q), 8), dtype=np.uint32)
    words[:, :2] = np.stack([nearest, bilinear], axis=1).astype(np.uint32)
    words[:, 2:4] = derivative.astype(np.int32).view(np.uint32)
    words[:, 4:6] = native.view(np.uint32)
    words[:, 6:8] = centered.view(np.uint32)
    if details:
        return words, {"corners": np.stack(values, axis=1), "fraction": fraction,
                       "wrapped": wrapped, "B": b, "N": numerator,
                       "derivative_numerator": derivative_numerator,
                       "native_numerator": native_numerator, "period_determinant": determinant}
    return words


def _torch_fixed(coordinates, seeds, width, height, octave, matrix_integer):
    import torch
    x = torch.remainder(coordinates[:, 0].to(torch.int64), width)
    y = torch.remainder(coordinates[:, 1].to(torch.int64), height)
    p2 = torch.stack([2*x + 1-width, 2*y + 1-height], dim=1)
    b = torch.tensor(matrix_integer, dtype=torch.int64, device=coordinates.device)
    n = torch.stack([p2[:,0]*b[0,0]+p2[:,1]*b[0,1],
                     p2[:,0]*b[1,0]+p2[:,1]*b[1,1]],dim=1)*(1 << octave)
    period = [[matrix_integer[i][j] * ([width, height][j] // 2048) * (1 << octave) for j in range(2)] for i in range(2)]
    a, h, j, d = period[0][0], period[0][1], period[1][0], period[1][1]
    determinant = a*d-h*j

    def multiply32(left, right):
        # Exact low-word multiplication without overflowing signed i64.
        return ((left & 65535) * right + ((((left >> 16) * right) & 65535) << 16)) & MASK32

    def corner(k):
        q0 = torch.div(d*k[:, 0]-h*k[:, 1], determinant, rounding_mode="floor")
        q1 = torch.div(a*k[:, 1]-j*k[:, 0], determinant, rounding_mode="floor")
        r0, r1 = k[:, 0]-a*q0-h*q1, k[:, 1]-j*q0-d*q1
        v = [r0 & MASK32, r1 & MASK32, seeds.to(torch.int64)]
        v = [(value * 1664525 + 1013904223) & MASK32 for value in v]
        for phase in range(2):
            v[0] = (v[0] + multiply32(v[1], v[2])) & MASK32
            v[1] = (v[1] + multiply32(v[2], v[0])) & MASK32
            v[2] = (v[2] + multiply32(v[0], v[1])) & MASK32
            if phase == 0:
                v = [value ^ (value >> 16) for value in v]
        return v[0] >> 16

    nearest = corner(torch.div(n, 4096, rounding_mode="floor"))
    low = torch.div(n-2048, 4096, rounding_mode="floor")
    fraction = n-2048-low*4096
    fx, fy = fraction[:, 0], fraction[:, 1]
    v = [corner(low + torch.tensor(offset, dtype=torch.int64, device=coordinates.device))
         for offset in ((0, 0), (1, 0), (0, 1), (1, 1))]
    top = (v[0]*(4096-fx)+v[1]*fx+2048) >> 12
    bottom = (v[2]*(4096-fx)+v[3]*fx+2048) >> 12
    linear = (top*(4096-fy)+bottom*fy+2048) >> 12
    dn = torch.stack([(v[1]-v[0])*(4096-fy)+(v[3]-v[2])*fy,
                      (v[2]-v[0])*(4096-fx)+(v[3]-v[1])*fx], dim=1)
    dg = torch.sign(dn)*torch.div(torch.abs(dn)+2048,4096,rounding_mode="floor")
    native_numerator=torch.stack([dg[:,0]*b[0,0]+dg[:,1]*b[1,0],
                                  dg[:,0]*b[0,1]+dg[:,1]*b[1,1]],dim=1)
    native = native_numerator.to(torch.float32)*float(2**-24)
    centered = (2*torch.stack([nearest,linear],dim=1)-65536).to(torch.float32)*float(2**-16)
    return torch.cat([centered,native],dim=1), torch.stack(v,dim=1), low, torch.stack([x,y],dim=1)


def sample_torch(coordinates, seeds, width, height, octave, matrix):
    """Exact F32 features plus an explicit relaxed bilinear/Q4 STE path.

    matrix is shadow A, quantized as floor(16*A+.5). Forward coordinates must
    be integral i32. Output is centered nearest/bilinear, then dNative X/Y.
    Backward holds discrete corner hashes fixed and ignores all changes in
    the period quotient, quantizers and wrap membership. It is a proxy.
    """
    import torch
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not 1 <= len(coordinates) <= MAX_POINTS:
        raise ValueError("Coordinates must be bounded [N,2]")
    if matrix.shape != (2,2) or matrix.device != coordinates.device or seeds.device != coordinates.device:
        raise ValueError("Matrix, seed and coordinate devices/shapes mismatch")
    if not bool(torch.isfinite(coordinates).all()) or not bool(torch.isfinite(matrix).all()):
        raise ValueError("Nonfinite bridge input")
    wide_coordinates=coordinates.to(torch.float64)
    if not bool((coordinates == torch.floor(coordinates)).all()) or not bool(((wide_coordinates >= -(2**31)) & (wide_coordinates <= 2**31-1)).all()):
        raise ValueError("Forward coordinates must be integral i32")
    if seeds.shape != (len(coordinates),) or seeds.dtype not in (torch.int32,torch.int64) or not bool(((seeds >= 0) & (seeds <= MASK32)).all()):
        raise ValueError("Seeds must be explicit u32 values stored in an integer tensor")
    rounded = torch.floor(matrix.detach().cpu().to(torch.float64)*16+.5).numpy()
    if np.any(np.abs(rounded)>128):
        raise ValueError("Quantized matrix exceeds signed Q4 domain")
    integer=rounded.astype(np.int64)
    config = np.asarray([[width,height,octave,0,*integer.ravel()]],dtype=np.int32)
    validate(np.zeros((1,4),np.uint32),config)
    fixed,corners,low,wrapped = _torch_fixed(coordinates.detach(),seeds,width,height,octave,integer.tolist())
    dtype = matrix.dtype
    b = torch.tensor(integer,dtype=dtype,device=matrix.device)+16*(matrix-matrix.detach())
    xy = wrapped.to(dtype)+(coordinates-coordinates.detach()).to(dtype)
    p2 = 2*xy+torch.tensor([1-width,1-height],dtype=dtype,device=matrix.device)
    fraction = (p2 @ b.T)*float((1<<octave)/4096)-.5-low.to(dtype)
    fx,fy = fraction[:,0],fraction[:,1]
    a,h,j,d = [corners[:,i].to(dtype) for i in range(4)]
    value = (a*(1-fx)+h*fx)*(1-fy)+(j*(1-fx)+d*fx)*fy
    gx,gy = (h-a)*(1-fy)+(d-j)*fy,(j-a)*(1-fx)+(d-h)*fx
    native = torch.stack([gx,gy],dim=1) @ b * float(2**-24)
    proxy = torch.cat([torch.stack([value*0,value*float(2**-15)-1],dim=1),native],dim=1)
    return (fixed.to(dtype)+(proxy-proxy.detach())).to(torch.float32)
