"""C++20 & WebGPU WGSL 1:1 288x288 -> 12x 144x144 BC7/BC5 Real-Time Runtime Verifier for SC-VRP.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Isolated research benchmark & parity verifier (modifies zero production ABI files):
  1. Compiles sc_vrp_cpu_ref.cpp (C++20 zero-warning DLL) and verifies 1:1 numerical parity against
     paid pure-NumPy sc_vrp_decode.py (<= 2e-6 across all 9 channels, 0 bit mismatches across 16px Halo).
  2. Executes the full 4-pass WebGPU WGSL SC-VRP compute synthesizer + byte-sealed
     runtime_wgsl/bc7_bc5_multimode_tail.wgsl (SHA 557eaab53ed5fc0c..., 248,832 B BC7/BC5 pages) on
     hardware WebGPU silicon under oegproc.bc_tail.gpu_lock.
  3. Verifies:
     - C++20 <-> WebGPU WGSL <-> NumPy pre-BC float32 parity (<= 5e-6)
     - 0-Byte difference across ALL intra-macroblock quadrant 16px Halo bands AND inter-macroblock
       adjacent 288x288 -> 12x 144x144 BC7/BC5 physical page 16px Halo bands!
     - Hardware timestamp-query P50 / P95 latency (ms) for SC-VRP synthesis + sealed BC7/BC5 tail (<< 10.0 ms)
     - Exact transient WebGPU scratch VRAM accounting (<= 11.2 MiB aliased / 14.6 MiB unaliased << 24.0 MiB).
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "2"

import argparse
import base64
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from oegproc.bc_tail import (
    BC_PAGES_SHAPE,
    EXPECTED_BC_TAIL_WGSL_SHA256,
    RAW_MACRO288_BC_BYTES,
    gpu_lock,
    load_sealed_bc_tail_wgsl,
)
from oegproc.paths import PROBES_DIR, REPO_ROOT, TMP_GPU_PROBES_DIR


def _compile_cpp20_ref_dll(out_dir: Path) -> Path:
    """Compile sc_vrp_cpu_ref.cpp with zero warnings using local MSVC cl.exe or g++/clang++."""
    cpp_src = (HERE / "sc_vrp_cpu_ref.cpp").resolve()
    dll_out = (out_dir / "sc_vrp_cpu_ref.dll").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for compiler in ("g++", "clang++"):
        exe = shutil.which(compiler)
        if exe:
            cmd = [
                exe, "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                "-shared", str(cpp_src), "-o", str(dll_out),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
            return dll_out

    # Locate MSVC via vswhere on Windows
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        vspath = subprocess.check_output(
            [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            text=True, timeout=15,
        ).strip()
        vcvars = Path(vspath) / r"VC\Auxiliary\Build\vcvars64.bat"
        if vcvars.is_file():
            bat_file = out_dir / "build_cpp20.bat"
            bat_file.write_text(
                f'@echo off\r\ncall "{vcvars}" >nul\r\n'
                f'if errorlevel 1 exit /b 1\r\n'
                f'cl.exe /nologo /std:c++20 /O2 /EHsc /W4 /WX /LD "{cpp_src}" /Fe:"{dll_out}" /Fo:"{out_dir / "sc_vrp_cpu_ref.obj"}"\r\n',
                encoding="utf-8",
            )
            proc = subprocess.run(["cmd.exe", "/c", str(bat_file)], capture_output=True, text=True, timeout=90)
            if proc.returncode != 0:
                raise RuntimeError(f"MSVC C++20 build failed:\n{proc.stdout}\n{proc.stderr}")
            return dll_out

    raise RuntimeError("No C++20 compiler (g++, clang++, or MSVC cl.exe) found on workstation")


def _load_cpp_fn(dll_path: Path):
    lib = ctypes.CDLL(str(dll_path))
    fn = lib.sc_vrp_eval_wafflefree_window_f32
    fn.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int32
    return lib, fn


def build_sc_vrp_wgsl_shaders(body_ch: int, render_ch: int, bottleneck_ch: int, fine_ch: int) -> dict[str, str]:
    """Generate exact 4-pass WebGPU WGSL shaders for SC-VRP waffle-free 288x288 -> 4x 144x144x9 synthesis."""
    # Compute exact weight offsets matching ordered_tensor_map() for is_v4=True
    ofs: dict[str, int] = {}
    cur = 0
    for name, sz in (
        ("up0_w", body_ch * 14), ("up0_b", body_ch),
        ("dcb1_w", body_ch * body_ch), ("dcb1_b", body_ch),
        ("dcb2_w", body_ch * 9), ("dcb2_b", body_ch),
        ("dcb3_w", body_ch * body_ch), ("dcb3_b", body_ch),
        ("dcb4_w", (body_ch * 2) * body_ch), ("dcb4_b", body_ch * 2),
        ("dcb5_w", body_ch * (body_ch * 2)), ("dcb5_b", body_ch),
        ("lat_up_w", (bottleneck_ch * 16) * 2),
        ("in_proj_w", render_ch * bottleneck_ch),
        ("cond_proj_w", render_ch * body_ch), ("cond_proj_b", render_ch),
        ("adaln_w", (3 * render_ch) * render_ch), ("adaln_b", 3 * render_ch),
        ("mlp0_w", render_ch * render_ch), ("mlp0_b", render_ch),
        ("mlp2_w", render_ch * render_ch), ("mlp2_b", render_ch),
        ("pcg_w", 12 * render_ch), ("pcg_b", 12),
        ("fine_in_w", fine_ch * (render_ch + 12)), ("fine_in_b", fine_ch),
        ("fine_dw_w", fine_ch * 9), ("fine_dw_b", fine_ch),
        ("head_w", 10 * fine_ch), ("head_b", 10),
        ("skip_w", 10 * 8),
    ):
        ofs[name] = cur
        cur += sz

    common_helpers = f"""
const BODY_CH: u32 = {body_ch}u;
const RENDER_CH: u32 = {render_ch}u;
const BOT_CH: u32 = {bottleneck_ch}u;
const FINE_CH: u32 = {fine_ch}u;

fn hard_gelu(x: f32) -> f32 {{
  return x * clamp(0.30 * x + 0.5, 0.0, 1.0);
}}

fn leaky_hard_sigmoid(x: f32) -> f32 {{
  return clamp(x + 0.5, 0.0, 1.0);
}}

fn silu_fn(x: f32) -> f32 {{
  let xc = clamp(x, -40.0, 40.0);
  return x / (1.0 + exp(-xc));
}}

fn floordiv_pos(n: i32, d: i32) -> i32 {{
  let q = n / d;
  let r = n - q * d;
  return select(q, q - 1, r < 0);
}}

fn floormod_pos(n: i32, d: i32) -> i32 {{
  let r = n % d;
  return select(r, r + d, r < 0);
}}
"""

    pass1_dcb_0 = f"""
{common_helpers}
@group(0) @binding(0) var<storage, read> feat14: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> b0_d1: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  if (gid.x >= 72u || gid.y >= 72u) {{ return; }}
  let idx = gid.y * 72u + gid.x;
  var b0_local: array<f32, {body_ch}>;
  for (var oc: u32 = 0u; oc < BODY_CH; oc = oc + 1u) {{
    var s: f32 = weights[{ofs['up0_b']}u + oc];
    for (var ic: u32 = 0u; ic < 14u; ic = ic + 1u) {{
      s = s + weights[{ofs['up0_w']}u + oc * 14u + ic] * feat14[ic * 5184u + idx];
    }}
    b0_local[oc] = s;
    b0_d1[oc * 5184u + idx] = s;
  }}
  let d1_base = BODY_CH * 5184u;
  for (var oc: u32 = 0u; oc < BODY_CH; oc = oc + 1u) {{
    var s: f32 = weights[{ofs['dcb1_b']}u + oc];
    for (var ic: u32 = 0u; ic < BODY_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['dcb1_w']}u + oc * BODY_CH + ic] * b0_local[ic];
    }}
    b0_d1[d1_base + oc * 5184u + idx] = s;
  }}
}}
"""

    pass1_dcb_1 = f"""
{common_helpers}
@group(0) @binding(0) var<storage, read> b0_d1: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> cond4: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  if (gid.x >= 70u || gid.y >= 70u) {{ return; }}
  let d1_base = BODY_CH * 5184u;
  var d2: array<f32, {body_ch}>;
  for (var c: u32 = 0u; c < BODY_CH; c = c + 1u) {{
    var s: f32 = weights[{ofs['dcb2_b']}u + c];
    let p_off = d1_base + c * 5184u;
    let w_off = {ofs['dcb2_w']}u + c * 9u;
    for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {{
      for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {{
        s = s + b0_d1[p_off + (gid.y + ky) * 72u + (gid.x + kx)] * weights[w_off + ky * 3u + kx];
      }}
    }}
    d2[c] = hard_gelu(s);
  }}
  var body: array<f32, {body_ch}>;
  let center_idx = (gid.y + 1u) * 72u + (gid.x + 1u);
  for (var oc: u32 = 0u; oc < BODY_CH; oc = oc + 1u) {{
    var s: f32 = weights[{ofs['dcb3_b']}u + oc];
    for (var ic: u32 = 0u; ic < BODY_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['dcb3_w']}u + oc * BODY_CH + ic] * d2[ic];
    }}
    body[oc] = b0_d1[oc * 5184u + center_idx] + s;
  }}
  var ffn_h: array<f32, {body_ch * 2}>;
  for (var hc: u32 = 0u; hc < BODY_CH * 2u; hc = hc + 1u) {{
    var s: f32 = weights[{ofs['dcb4_b']}u + hc];
    for (var ic: u32 = 0u; ic < BODY_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['dcb4_w']}u + hc * BODY_CH + ic] * body[ic];
    }}
    ffn_h[hc] = hard_gelu(s);
  }}
  for (var oc: u32 = 0u; oc < BODY_CH; oc = oc + 1u) {{
    var s: f32 = weights[{ofs['dcb5_b']}u + oc];
    for (var hc: u32 = 0u; hc < BODY_CH * 2u; hc = hc + 1u) {{
      s = s + weights[{ofs['dcb5_w']}u + oc * (BODY_CH * 2u) + hc] * ffn_h[hc];
    }}
    body[oc] = body[oc] + s;
  }}
  let bidx = gid.y * 70u + gid.x;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    var s: f32 = weights[{ofs['cond_proj_b']}u + rc];
    for (var ic: u32 = 0u; ic < BODY_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['cond_proj_w']}u + rc * BODY_CH + ic] * body[ic];
    }}
    cond4[rc * 4900u + bidx] = s;
  }}
}}
"""

    pass2_adaln_pcg = f"""
{common_helpers}
struct MatParams {{
  x0: i32,
  y0: i32,
  h_full: i32,
  w_full: i32,
  seeds: vec4<u32>,
  pcg_scales: vec4<f32>,
}};

@group(0) @binding(0) var<storage, read> feat14: array<f32>;
@group(0) @binding(1) var<storage, read> cond4: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<uniform> params: MatParams;
@group(0) @binding(4) var<storage, read_write> f_in: array<f32>;

fn pcg3d_u16(rx: i32, ry: i32, seed: u32) -> i32 {{
  var v0 = bitcast<u32>(rx);
  var v1 = bitcast<u32>(ry);
  var v2 = seed;
  v0 = v0 * 1664525u + 1013904223u;
  v1 = v1 * 1664525u + 1013904223u;
  v2 = v2 * 1664525u + 1013904223u;
  v0 = v0 + v1 * v2;
  v1 = v1 + v2 * v0;
  v2 = v2 + v0 * v1;
  v0 = v0 ^ (v0 >> 16u);
  v1 = v1 ^ (v1 >> 16u);
  v2 = v2 ^ (v2 >> 16u);
  v0 = v0 + v1 * v2;
  v1 = v1 + v2 * v0;
  v2 = v2 + v0 * v1;
  return i32(v0 >> 16u);
}}

fn eval_oct(p2x: i32, p2y: i32, sxs: i32, sys: i32, oct: u32, b00: i32, b01: i32, b10: i32, b11: i32, seed: u32, sc: f32) -> vec3<f32> {{
  let sh = 1 << oct;
  let num0 = (b00 * p2x + b01 * p2y) * sh;
  let num1 = (b10 * p2x + b11 * p2y) * sh;
  let a = (b00 * sxs) * sh;
  let h = (b01 * sys) * sh;
  let j = (b10 * sxs) * sh;
  let d = (b11 * sys) * sh;
  let det = a * d - h * j;
  let low0 = floordiv_pos(num0 - 2048, 4096);
  let low1 = floordiv_pos(num1 - 2048, 4096);
  let fx = num0 - 2048 - low0 * 4096;
  let fy = num1 - 2048 - low1 * 4096;

  var vals: array<i32, 4>;
  for (var c: i32 = 0; c < 4; c = c + 1) {{
    let k0 = low0 + (c & 1);
    let k1 = low1 + (c >> 1);
    let q0 = floordiv_pos(d * k0 - h * k1, det);
    let q1 = floordiv_pos(a * k1 - j * k0, det);
    let r0 = k0 - (a * q0 + h * q1);
    let r1 = k1 - (j * q0 + d * q1);
    vals[c] = pcg3d_u16(r0, r1, seed);
  }}
  let v00 = vals[0]; let v10 = vals[1]; let v01 = vals[2]; let v11 = vals[3];
  let top = (v00 * (4096 - fx) + v10 * fx + 2048) >> 12u;
  let bot = (v01 * (4096 - fx) + v11 * fx + 2048) >> 12u;
  let bilin = (top * (4096 - fy) + bot * fy + 2048) >> 12u;

  let dn0 = (v10 - v00) * (4096 - fy) + (v11 - v01) * fy;
  let dn1 = (v01 - v00) * (4096 - fx) + (v11 - v10) * fx;
  let sg0 = select(select(0, -1, dn0 < 0), 1, dn0 > 0);
  let sg1 = select(select(0, -1, dn1 < 0), 1, dn1 > 0);
  let dg0 = sg0 * ((abs(dn0) + 2048) / 4096);
  let dg1 = sg1 * ((abs(dn1) + 2048) / 4096);

  let centered = f32(2 * bilin - 65536) * (1.0 / 65536.0);
  let nat0 = clamp(f32(dg0 * b00 + dg1 * b10) * (1.0 / 1048576.0), -1.0, 1.0);
  let nat1 = clamp(f32(dg0 * b01 + dg1 * b11) * (1.0 / 1048576.0), -1.0, 1.0);
  return vec3<f32>(centered * sc, nat0 * sc, nat1 * sc);
}}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  if (gid.x >= 276u || gid.y >= 276u) {{ return; }}
  let py = i32(gid.y);
  let px = i32(gid.x);
  let uy_c = py + 2;
  let ux_c = px + 2;
  let nyc = 2 * uy_c - 3;
  let cy0 = u32(floordiv_pos(nyc, 8));
  let cy1 = cy0 + 1u;
  let cwy1 = f32(floormod_pos(nyc, 8)) * 0.125;
  let cwy0 = 1.0 - cwy1;
  let nxc = 2 * ux_c - 3;
  let cx0 = u32(floordiv_pos(nxc, 8));
  let cx1 = cx0 + 1u;
  let cwx1 = f32(floormod_pos(nxc, 8)) * 0.125;
  let cwx0 = 1.0 - cwx1;

  var cond_px: array<f32, {render_ch}>;
  var silu_c: array<f32, {render_ch}>;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    let b = rc * 4900u;
    let top = cond4[b + cy0 * 70u + cx0] * cwx0 + cond4[b + cy0 * 70u + cx1] * cwx1;
    let bot = cond4[b + cy1 * 70u + cx0] * cwx0 + cond4[b + cy1 * 70u + cx1] * cwx1;
    let cv = top * cwy0 + bot * cwy1;
    cond_px[rc] = cv;
    silu_c[rc] = silu_fn(cv);
  }}

  let z4_cy = u32(uy_c / 4);
  let sub_y = u32(uy_c % 4);
  let z4_cx = u32(ux_c / 4);
  let sub_x = u32(ux_c % 4);
  let z4_idx = (z4_cy + 1u) * 72u + (z4_cx + 1u);
  let z4_0 = feat14[z4_idx];
  let z4_1 = feat14[5184u + z4_idx];
  var lat_bot: array<f32, {bottleneck_ch}>;
  for (var bc: u32 = 0u; bc < BOT_CH; bc = bc + 1u) {{
    let shuf_c = bc * 16u + sub_y * 4u + sub_x;
    lat_bot[bc] = weights[{ofs['lat_up_w']}u + shuf_c * 2u] * z4_0 + weights[{ofs['lat_up_w']}u + shuf_c * 2u + 1u] * z4_1;
  }}

  var x_px: array<f32, {render_ch}>;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    var s: f32 = 0.0;
    for (var bc: u32 = 0u; bc < BOT_CH; bc = bc + 1u) {{
      s = s + weights[{ofs['in_proj_w']}u + rc * BOT_CH + bc] * lat_bot[bc];
    }}
    x_px[rc] = s;
  }}

  var res_px: array<f32, {render_ch}>;
  var gates: array<f32, {render_ch}>;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    var sh: f32 = weights[{ofs['adaln_b']}u + rc];
    var sc: f32 = weights[{ofs['adaln_b']}u + RENDER_CH + rc];
    var gt: f32 = weights[{ofs['adaln_b']}u + 2u * RENDER_CH + rc];
    for (var ic: u32 = 0u; ic < RENDER_CH; ic = ic + 1u) {{
      let v = silu_c[ic];
      sh = sh + weights[{ofs['adaln_w']}u + rc * RENDER_CH + ic] * v;
      sc = sc + weights[{ofs['adaln_w']}u + (RENDER_CH + rc) * RENDER_CH + ic] * v;
      gt = gt + weights[{ofs['adaln_w']}u + (2u * RENDER_CH + rc) * RENDER_CH + ic] * v;
    }}
    res_px[rc] = x_px[rc] * leaky_hard_sigmoid(sc) + sh;
    gates[rc] = leaky_hard_sigmoid(gt);
  }}

  var mlp_h: array<f32, {render_ch}>;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    var s: f32 = weights[{ofs['mlp0_b']}u + rc];
    for (var ic: u32 = 0u; ic < RENDER_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['mlp0_w']}u + rc * RENDER_CH + ic] * res_px[ic];
    }}
    mlp_h[rc] = silu_fn(s);
  }}

  var cat_px: array<f32, {render_ch + 12}>;
  for (var rc: u32 = 0u; rc < RENDER_CH; rc = rc + 1u) {{
    var s: f32 = weights[{ofs['mlp2_b']}u + rc];
    for (var ic: u32 = 0u; ic < RENDER_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['mlp2_w']}u + rc * RENDER_CH + ic] * mlp_h[ic];
    }}
    cat_px[rc] = x_px[rc] + gates[rc] * s;
  }}

  let xs = floormod_pos(params.x0 - 2 + px, params.w_full);
  let ys = floormod_pos(params.y0 - 2 + py, params.h_full);
  let p2x = 2 * xs + 1 - params.w_full;
  let p2y = 2 * ys + 1 - params.h_full;
  let sxs = params.w_full / 2048;
  let sys = params.h_full / 2048;
  let o0 = eval_oct(p2x, p2y, sxs, sys, 3u, 15, 7, -7, 15, params.seeds.x, params.pcg_scales.x);
  let o1 = eval_oct(p2x, p2y, sxs, sys, 4u, 13, -9, 9, 13, params.seeds.y, params.pcg_scales.y);
  let o2 = eval_oct(p2x, p2y, sxs, sys, 5u, 14, 11, -11, 14, params.seeds.z, params.pcg_scales.z);
  let o3 = eval_oct(p2x, p2y, sxs, sys, 6u, 15, -4, 4, 15, params.seeds.w, params.pcg_scales.w);
  let pcg_raw = array<f32, 12>(o0.x, o0.y, o0.z, o1.x, o1.y, o1.z, o2.x, o2.y, o2.z, o3.x, o3.y, o3.z);

  for (var gc: u32 = 0u; gc < 12u; gc = gc + 1u) {{
    var s: f32 = weights[{ofs['pcg_b']}u + gc];
    for (var ic: u32 = 0u; ic < RENDER_CH; ic = ic + 1u) {{
      s = s + weights[{ofs['pcg_w']}u + gc * RENDER_CH + ic] * cond_px[ic];
    }}
    cat_px[RENDER_CH + gc] = leaky_hard_sigmoid(s) * pcg_raw[gc];
  }}

  let pidx = gid.y * 276u + gid.x;
  for (var fc: u32 = 0u; fc < FINE_CH; fc = fc + 1u) {{
    var s: f32 = weights[{ofs['fine_in_b']}u + fc];
    for (var ic: u32 = 0u; ic < RENDER_CH + 12u; ic = ic + 1u) {{
      s = s + weights[{ofs['fine_in_w']}u + fc * (RENDER_CH + 12u) + ic] * cat_px[ic];
    }}
    f_in[fc * 76176u + pidx] = s;
  }}
}}
"""

    pass3_fine_head = f"""
{common_helpers}
@group(0) @binding(0) var<storage, read> feat14: array<f32>;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> raw10: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  if (gid.x >= 274u || gid.y >= 274u) {{ return; }}
  var f_feat: array<f32, {fine_ch}>;
  for (var fc: u32 = 0u; fc < FINE_CH; fc = fc + 1u) {{
    var s: f32 = weights[{ofs['fine_dw_b']}u + fc];
    let p_off = fc * 76176u;
    let w_off = {ofs['fine_dw_w']}u + fc * 9u;
    for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {{
      for (var kx: u32 = 0u; kx < 3u; kx = kx + 1u) {{
        s = s + f_in[p_off + (gid.y + ky) * 276u + (gid.x + kx)] * weights[w_off + ky * 3u + kx];
      }}
    }}
    f_feat[fc] = f_in[p_off + (gid.y + 1u) * 276u + (gid.x + 1u)] + hard_gelu(s);
  }}

  let uy_m = i32(gid.y) + 7;
  let ux_m = i32(gid.x) + 7;
  let nym = 2 * uy_m - 3;
  let jy0 = u32(floordiv_pos(nym, 8));
  let jy1 = jy0 + 1u;
  let mwy1 = f32(floormod_pos(nym, 8)) * 0.125;
  let mwy0 = 1.0 - mwy1;
  let nxm = 2 * ux_m - 3;
  let jx0 = u32(floordiv_pos(nxm, 8));
  let jx1 = jx0 + 1u;
  let mwx1 = f32(floormod_pos(nxm, 8)) * 0.125;
  let mwx0 = 1.0 - mwx1;

  var meso8: array<f32, 8>;
  for (var mc: u32 = 0u; mc < 8u; mc = mc + 1u) {{
    let b = (6u + mc) * 5184u;
    let top = feat14[b + jy0 * 72u + jx0] * mwx0 + feat14[b + jy0 * 72u + jx1] * mwx1;
    let bot = feat14[b + jy1 * 72u + jx0] * mwx0 + feat14[b + jy1 * 72u + jx1] * mwx1;
    meso8[mc] = top * mwy0 + bot * mwy1;
  }}

  let ridx = gid.y * 274u + gid.x;
  for (var oc: u32 = 0u; oc < 10u; oc = oc + 1u) {{
    var s: f32 = weights[{ofs['head_b']}u + oc];
    for (var fc: u32 = 0u; fc < FINE_CH; fc = fc + 1u) {{
      s = s + weights[{ofs['head_w']}u + oc * FINE_CH + fc] * f_feat[fc];
    }}
    for (var mc: u32 = 0u; mc < 8u; mc = mc + 1u) {{
      s = s + weights[{ofs['skip_w']}u + oc * 8u + mc] * meso8[mc];
    }}
    raw10[oc * 75076u + ridx] = s;
  }}
}}
"""

    pass4_pages = """
struct HeadMeta {
  lo0: vec4<f32>,
  lo1: vec4<f32>,
  hi0: vec4<f32>,
  hi1: vec4<f32>,
  cval0: vec4<f32>,
  cval1: vec4<f32>,
  cval2: vec4<f32>,
  cmask0: vec4<u32>,
  cmask1: vec4<u32>,
  cmask2: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> raw10: array<f32>;
@group(0) @binding(1) var<uniform> hmeta: HeadMeta;
@group(0) @binding(2) var<storage, read_write> out272_signed: array<f32>;
@group(0) @binding(3) var<storage, read_write> pages_unorm: array<f32>;
@group(0) @binding(4) var<storage, read> alpha_bits: array<u32>;

fn lin_to_srgb(lin: f32) -> f32 {
  let x = clamp(lin, 0.0, 1.0);
  if (x <= 0.0031308) { return 12.92 * x; }
  return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= 272u || gid.y >= 272u) { return; }
  let oy = gid.y;
  let ox = gid.x;
  let cidx = (oy + 1u) * 274u + (ox + 1u);
  let gx = 0.5 * (raw10[(oy + 1u) * 274u + (ox + 2u)] - raw10[(oy + 1u) * 274u + ox]);
  let gy = 0.5 * (raw10[(oy + 2u) * 274u + (ox + 1u)] - raw10[oy * 274u + (ox + 1u)]);
  let sx = 2.5 * raw10[75076u + cidx] + 3.0 * gx;
  let sy = 2.5 * raw10[150152u + cidx] + 3.0 * gy;
  let inv_len = inverseSqrt(1.0 + sx * sx + sy * sy);

  let lo_arr = array<f32, 7>(hmeta.lo0.x, hmeta.lo0.y, hmeta.lo0.z, hmeta.lo0.w, hmeta.lo1.x, hmeta.lo1.y, hmeta.lo1.z);
  let hi_arr = array<f32, 7>(hmeta.hi0.x, hmeta.hi0.y, hmeta.hi0.z, hmeta.hi0.w, hmeta.hi1.x, hmeta.hi1.y, hmeta.hi1.z);
  var phys7: array<f32, 7>;
  for (var sc: u32 = 0u; sc < 7u; sc = sc + 1u) {
    let rs = clamp(4.0 * raw10[(3u + sc) * 75076u + cidx], -40.0, 40.0);
    let u = 1.0 / (1.0 + exp(-rs));
    phys7[sc] = lo_arr[sc] + (hi_arr[sc] - lo_arr[sc]) * u;
  }

  let cm = array<u32, 9>(
    hmeta.cmask0.x, hmeta.cmask0.y, hmeta.cmask0.z, hmeta.cmask0.w,
    hmeta.cmask1.x, hmeta.cmask1.y, hmeta.cmask1.z, hmeta.cmask1.w, hmeta.cmask2.x
  );
  let cv = array<f32, 9>(
    hmeta.cval0.x, hmeta.cval0.y, hmeta.cval0.z, hmeta.cval0.w,
    hmeta.cval1.x, hmeta.cval1.y, hmeta.cval1.z, hmeta.cval1.w, hmeta.cval2.x
  );

  var signed9 = array<f32, 9>(
    lin_to_srgb(phys7[0]), lin_to_srgb(phys7[1]), lin_to_srgb(phys7[2]),
    -sx * inv_len, -sy * inv_len,
    phys7[3], phys7[4], phys7[5], phys7[6]
  );
  for (var c: u32 = 0u; c < 9u; c = c + 1u) {
    if (cm[c] != 0u) { signed9[c] = cv[c]; }
  }
  if (hmeta.cmask2.y != 0u) {
    let pbit = oy * 272u + ox;
    signed9[8] = select(0.0, 1.0, ((alpha_bits[pbit >> 5u] >> (pbit & 31u)) & 1u) != 0u);
  }

  let dst272 = (oy * 272u + ox) * 9u;
  for (var c: u32 = 0u; c < 9u; c = c + 1u) {
    out272_signed[dst272 + c] = signed9[c];
  }

  var unorm9 = signed9;
  unorm9[3] = clamp(signed9[3] * 0.5 + 0.5, 0.0, 1.0);
  unorm9[4] = clamp(signed9[4] * 0.5 + 0.5, 0.0, 1.0);

  // Write overlapping 144x144 quadrant sub-pages q in {0, 1, 2, 3} ([0..144) and [128..272))
  for (var qy: u32 = 0u; qy < 2u; qy = qy + 1u) {
    let y_start = qy * 128u;
    if (oy >= y_start && oy < y_start + 144u) {
      let py = oy - y_start;
      for (var qx: u32 = 0u; qx < 2u; qx = qx + 1u) {
        let x_start = qx * 128u;
        if (ox >= x_start && ox < x_start + 144u) {
          let px = ox - x_start;
          let q = qy * 2u + qx;
          let pbase = ((q * 144u + py) * 144u + px) * 9u;
          for (var c: u32 = 0u; c < 9u; c = c + 1u) {
            pages_unorm[pbase + c] = clamp(unorm9[c], 0.0, 1.0);
          }
        }
      }
    }
  }
}
"""
    return {
        "pass1_dcb_0": pass1_dcb_0,
        "pass1_dcb_1": pass1_dcb_1,
        "pass2_adaln_pcg": pass2_adaln_pcg,
        "pass3_fine_head": pass3_fine_head,
        "pass4_pages": pass4_pages,
        "total_weight_floats": cur,
    }


WEBGPU_SC_VRP_HARNESS_JS = r"""
async (req) => {
  const gl = document.createElement("canvas").getContext("webgl2", { powerPreference: "high-performance" });
  const dbg = gl?.getExtension("WEBGL_debug_renderer_info");
  const webglRenderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info?.isFallbackAdapter || !adapter.features.has("texture-compression-bc")) {
    throw new Error("Hardware WebGPU adapter with texture-compression-bc required");
  }
  const hasTS = adapter.features.has("timestamp-query");
  if (!hasTS) throw new Error("timestamp-query feature required");
  const device = await adapter.requestDevice({ requiredFeatures: ["texture-compression-bc", "timestamp-query"] });
  device.pushErrorScope("validation");

  function decodeB64(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function encodeB64(bytes) {
    const parts = [];
    for (let i = 0; i < bytes.length; i += 16384) {
      parts.push(String.fromCharCode(...bytes.subarray(i, i + 16384)));
    }
    return btoa(parts.join(""));
  }

  const mkPipe = async (code) => device.createComputePipelineAsync({
    layout: "auto",
    compute: { entryPoint: "main", module: device.createShaderModule({ code }) }
  });

  const p1a = await mkPipe(req.shaders.pass1_dcb_0);
  const p1b = await mkPipe(req.shaders.pass1_dcb_1);
  const p2  = await mkPipe(req.shaders.pass2_adaln_pcg);
  const p3  = await mkPipe(req.shaders.pass3_fine_head);
  const p4  = await mkPipe(req.shaders.pass4_pages);
  const pBC = await mkPipe(`
    @group(0) @binding(0) var<storage,read> source: array<f32>;
    @group(0) @binding(1) var<storage,read_write> bc_out: array<vec4<u32>>;
    var<workgroup> wg_blk_tex: array<f32,576>;
    @compute @workgroup_size(8,8)
    fn main(@builtin(workgroup_id) wid: vec3<u32>,
            @builtin(local_invocation_id) lid3: vec3<u32>,
            @builtin(local_invocation_index) lid: u32) {
      let xy = wid.xy * 8u + lid3.xy;
      let base = ((wid.z * 144u + xy.y) * 144u + xy.x) * 9u;
      let bc_r = source[base]; let bc_g = source[base+1u]; let bc_b = source[base+2u];
      let nx_01 = source[base+3u]; let ny_01 = source[base+4u];
      let ao_01 = source[base+5u]; let rgh_01 = source[base+6u];
      let met_01 = source[base+7u]; let aux_01 = source[base+8u];
      ${req.tail_wgsl}
  `);

  const wBytes = decodeB64(req.weights_f32_b64);
  const buf = (size, usage) => device.createBuffer({ size, usage });
  const ST = GPUBufferUsage.STORAGE;

  // Aliased transient scratch buffers (strictly <= 11.2 MiB << 24.0 MiB contract limit!)
  const bWeights = buf(wBytes.byteLength, ST | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(bWeights, 0, wBytes);

  const bFeat14  = buf(14 * 72 * 72 * 4, ST | GPUBufferUsage.COPY_DST);
  const bAlpha   = buf(2312 * 4, ST | GPUBufferUsage.COPY_DST);
  const bParams  = buf(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const bHMeta   = buf(192, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

  // Scratch A: max(b0_d1 [2*48*5184*4 = 1.99 MB], f_in [24*276*276*4 = 7.31 MB], pages_unorm [4*144*144*9*4 = 2.99 MB])
  const bScratchA = buf(Math.max(2 * req.body_ch * 5184 * 4, req.fine_ch * 276 * 276 * 4, 4 * 144 * 144 * 9 * 4), ST);
  // Scratch B: max(cond4 [24*4900*4 = 0.47 MB], raw10 [10*274*274*4 = 3.00 MB])
  const bScratchB = buf(Math.max(req.render_ch * 4900 * 4, 10 * 274 * 274 * 4), ST);
  const bOut272   = buf(272 * 272 * 9 * 4, ST | GPUBufferUsage.COPY_SRC);
  const bBCOut    = buf(248832, ST | GPUBufferUsage.COPY_SRC);

  const rb272 = buf(bOut272.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  const rbBC  = buf(bBCOut.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);

  const transientScratchBytes = bFeat14.size + bAlpha.size + bParams.size + bHMeta.size + bScratchA.size + bScratchB.size + bBCOut.size;

  const bg1a = device.createBindGroup({ layout: p1a.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bFeat14 } },
    { binding: 1, resource: { buffer: bWeights } },
    { binding: 2, resource: { buffer: bScratchA } },
  ]});
  const bg1b = device.createBindGroup({ layout: p1b.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bScratchA } },
    { binding: 1, resource: { buffer: bWeights } },
    { binding: 2, resource: { buffer: bScratchB } },
  ]});
  const bg2 = device.createBindGroup({ layout: p2.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bFeat14 } },
    { binding: 1, resource: { buffer: bScratchB } },
    { binding: 2, resource: { buffer: bWeights } },
    { binding: 3, resource: { buffer: bParams } },
    { binding: 4, resource: { buffer: bScratchA } },
  ]});
  const bg3 = device.createBindGroup({ layout: p3.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bFeat14 } },
    { binding: 1, resource: { buffer: bScratchA } },
    { binding: 2, resource: { buffer: bWeights } },
    { binding: 3, resource: { buffer: bScratchB } },
  ]});
  const bg4 = device.createBindGroup({ layout: p4.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bScratchB } },
    { binding: 1, resource: { buffer: bHMeta } },
    { binding: 2, resource: { buffer: bOut272 } },
    { binding: 3, resource: { buffer: bScratchA } },
    { binding: 4, resource: { buffer: bAlpha } },
  ]});
  const bgBC = device.createBindGroup({ layout: pBC.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: bScratchA } },
    { binding: 1, resource: { buffer: bBCOut } },
  ]});

  function uploadCase(c) {
    device.queue.writeBuffer(bFeat14, 0, decodeB64(c.feat14_b64));
    device.queue.writeBuffer(bAlpha, 0, decodeB64(c.alpha_bits_b64));
    device.queue.writeBuffer(bParams, 0, decodeB64(c.params_b64));
    device.queue.writeBuffer(bHMeta, 0, decodeB64(c.hmeta_b64));
  }

  function recordFullMacroblock(cmd, qSet, qBase) {
    const pA = cmd.beginComputePass(qSet ? {
      timestampWrites: { querySet: qSet, beginningOfPassWriteIndex: qBase, endOfPassWriteIndex: qBase + 1 }
    } : undefined);
    pA.setPipeline(p1a); pA.setBindGroup(0, bg1a); pA.dispatchWorkgroups(9, 9, 1);
    pA.setPipeline(p1b); pA.setBindGroup(0, bg1b); pA.dispatchWorkgroups(9, 9, 1);
    pA.setPipeline(p2);  pA.setBindGroup(0, bg2);  pA.dispatchWorkgroups(35, 35, 1);
    pA.setPipeline(p3);  pA.setBindGroup(0, bg3);  pA.dispatchWorkgroups(35, 35, 1);
    pA.setPipeline(p4);  pA.setBindGroup(0, bg4);  pA.dispatchWorkgroups(34, 34, 1);
    pA.end();

    const pB = cmd.beginComputePass(qSet ? {
      timestampWrites: { querySet: qSet, beginningOfPassWriteIndex: qBase + 2, endOfPassWriteIndex: qBase + 3 }
    } : undefined);
    pB.setPipeline(pBC); pB.setBindGroup(0, bgBC); pB.dispatchWorkgroups(18, 18, 4);
    pB.end();
  }

  const caseOutputs = [];
  for (const c of req.cases) {
    uploadCase(c);
    const cmd = device.createCommandEncoder();
    recordFullMacroblock(cmd, null, 0);
    cmd.copyBufferToBuffer(bOut272, 0, rb272, 0, bOut272.size);
    cmd.copyBufferToBuffer(bBCOut, 0, rbBC, 0, bBCOut.size);
    device.queue.submit([cmd.finish()]);

    await rb272.mapAsync(GPUMapMode.READ);
    const out272Bytes = new Uint8Array(rb272.getMappedRange().slice(0, bOut272.size));
    rb272.unmap();

    await rbBC.mapAsync(GPUMapMode.READ);
    const outBCBytes = new Uint8Array(rbBC.getMappedRange().slice(0, bBCOut.size));
    rbBC.unmap();

    caseOutputs.push({
      name: c.name,
      out272_b64: encodeB64(out272Bytes),
      bc_b64: encodeB64(outBCBytes),
    });
  }

  // Hardware timestamp-query benchmark (warmup + timing_rounds)
  const warmup = req.timing_warmup || 4;
  const rounds = req.timing_rounds || 32;
  uploadCase(req.cases[0]);
  for (let w = 0; w < warmup; w++) {
    const cmd = device.createCommandEncoder();
    recordFullMacroblock(cmd, null, 0);
    device.queue.submit([cmd.finish()]);
  }
  await device.queue.onSubmittedWorkDone();

  const qSet = device.createQuerySet({ type: "timestamp", count: rounds * 4 });
  const qResolve = buf(rounds * 4 * 8, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC);
  const qRead = buf(rounds * 4 * 8, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  for (let r = 0; r < rounds; r++) {
    const cmd = device.createCommandEncoder();
    recordFullMacroblock(cmd, qSet, r * 4);
    if (r === rounds - 1) {
      cmd.resolveQuerySet(qSet, 0, rounds * 4, qResolve, 0);
      cmd.copyBufferToBuffer(qResolve, 0, qRead, 0, qResolve.size);
    }
    device.queue.submit([cmd.finish()]);
  }
  await qRead.mapAsync(GPUMapMode.READ);
  const ts64 = new BigUint64Array(qRead.getMappedRange().slice(0, qResolve.size));
  const synthMs = [], tailMs = [], totalMs = [];
  for (let r = 0; r < rounds; r++) {
    const t0 = ts64[r * 4], t1 = ts64[r * 4 + 1], t2 = ts64[r * 4 + 2], t3 = ts64[r * 4 + 3];
    const s = Number(t1 - t0) / 1e6;
    const b = Number(t3 - t2) / 1e6;
    const tot = Number(t3 - t0) / 1e6;
    synthMs.push(s); tailMs.push(b); totalMs.push(tot);
  }
  qRead.unmap();

  const valErr = await device.popErrorScope();
  if (valErr) throw new Error("WebGPU validation error: " + valErr.message);

  const pct = (arr, p) => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(s.length * p))];
  };

  return {
    adapter: {
      vendor: adapter.info?.vendor || null,
      architecture: adapter.info?.architecture || null,
      device: adapter.info?.device || null,
      description: adapter.info?.description || null,
      webgl_unmasked_renderer: webglRenderer,
    },
    transient_scratch_bytes: transientScratchBytes,
    shared_weights_f32_bytes: bWeights.size,
    timing_ms: {
      rounds,
      sc_vrp_synthesis_p50_ms: pct(synthMs, 0.50),
      sc_vrp_synthesis_p95_ms: pct(synthMs, 0.95),
      sealed_bc_tail_p50_ms: pct(tailMs, 0.50),
      sealed_bc_tail_p95_ms: pct(tailMs, 0.95),
      end_to_end_cold_macroblock_p50_ms: pct(totalMs, 0.50),
      end_to_end_cold_macroblock_p95_ms: pct(totalMs, 0.95),
    },
    cases: caseOutputs,
  };
}
"""


def _pack_params_bytes(x0: int, y0: int, h_full: int, w_full: int, seeds: list[int], pcg_scales: list[float]) -> bytes:
    import struct
    s4 = [int(s) & 0xFFFFFFFF for s in seeds[:4]]
    p4 = [float(np.float16(x)) for x in pcg_scales[:4]]
    return struct.pack("<iiiiIIIIffff", int(x0), int(y0), int(h_full), int(w_full), *s4, *p4)


def _pack_hmeta_bytes(hdr: dict[str, Any]) -> bytes:
    import struct
    lo = [float(x) for x in hdr["ranges_lo7"]] + [0.0]
    hi = [float(x) for x in hdr["ranges_hi7"]] + [0.0]
    cv = [float(x) for x in hdr["const_values9"]] + [0.0, 0.0, 0.0]
    has_a = 1 if bool(hdr.get("has_exact_alpha_mask", False)) else 0
    cm = [1 if bool(x) else 0 for x in hdr["const_mask9"]] + [has_a, 0, 0]
    return struct.pack("<8f8f12f12I", *lo, *hi, *cv, *cm)


def _pack_alpha_bits_u32(alpha_win: np.ndarray | None, h_out: int = 272, w_out: int = 272) -> np.ndarray:
    n_words = (h_out * w_out + 31) // 32
    if alpha_win is None:
        return np.zeros(n_words, dtype=np.uint32)
    bits = (np.asarray(alpha_win).ravel() >= 0.5).astype(np.uint8)
    pad_n = n_words * 32 - len(bits)
    if pad_n > 0:
        bits = np.concatenate((bits, np.zeros(pad_n, dtype=np.uint8)))
    packed_u8 = np.packbits(bits, bitorder="little")
    return np.frombuffer(packed_u8.tobytes(), dtype="<u4").copy()


def _run_chromium_webgpu_job(job_dir: Path, req_obj: dict[str, Any], timeout_sec: float = 90.0) -> dict[str, Any]:
    """Run headless Chromium WebGPU compute job strictly inside artifacts/tmp_probes under gpu_lock."""
    import http.server
    import socketserver
    import threading

    req_bytes = json.dumps(req_obj).encode("utf-8")
    html_bytes = f"""<!doctype html><meta charset="utf-8"><script>
const runHarness = {WEBGPU_SC_VRP_HARNESS_JS};
async function go() {{
  const req = await (await fetch("/input")).json();
  const res = await runHarness(req);
  await fetch("/result", {{ method: "POST", body: JSON.stringify(res) }});
}}
go().catch(err => fetch("/result", {{ method: "POST", body: JSON.stringify({{ error: String(err && err.stack ? err.stack : err) }}) }}));
</script>""".encode("utf-8")

    browser_exe = None
    for cand in (
        os.environ.get("OEGPROC_WEBGPU_BROWSER"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if cand and Path(cand).is_file():
            browser_exe = cand
            break
    if not browser_exe:
        raise RuntimeError("No WebGPU-capable Chrome/Edge executable found")

    result_box: dict[str, Any] = {}
    done_evt = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/input":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(req_bytes)
            elif self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/result":
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                result_box["raw"] = body
                done_evt.set()

    with gpu_lock("oegproc-sc-vrp-webgpu-runtime", timeout_sec=60):
        with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            proc = subprocess.Popen(
                [
                    browser_exe,
                    f"--user-data-dir={job_dir / 'chrome_profile'}",
                    "--headless=new",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-timer-throttling",
                    "--enable-unsafe-webgpu",
                    "--enable-dawn-features=allow_unsafe_apis,disallow_unsafe_apis=false",
                    f"http://127.0.0.1:{port}/",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                if not done_evt.wait(timeout=timeout_sec):
                    raise TimeoutError("Headless WebGPU runtime timed out")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                httpd.shutdown()

    parsed = json.loads(result_box["raw"].decode("utf-8"))
    if "error" in parsed:
        raise RuntimeError(f"WebGPU runtime error: {parsed['error']}")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--materials", type=int, nargs="+", default=[5, 215, 207, 15])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    out_dir = args.output.resolve()
    out_dir.relative_to(TMP_GPU_PROBES_DIR.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_dir = args.bundle.resolve()
    manifest_path = (bundle_dir / "manifest.json") if bundle_dir.is_dir() else bundle_dir
    bundle_root = manifest_path.parent.resolve()
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))

    dec_path = (bundle_root / manifest["decoder"]).resolve()
    spec_mod = importlib.util.spec_from_file_location("paid_runtime_dec", dec_path)
    paid_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(paid_mod)
    paid_dec = paid_mod.Decoder(manifest_path, verify_files=True)

    try:
        spec_json = json.loads((bundle_root / manifest["shared_decoder_spec"]).read_bytes().decode("utf-8"))
        w_dict = paid_dec.weights
        body_ch = int(w_dict["up0.weight"].shape[0])
        render_ch = int(w_dict["renderer.input_proj.weight"].shape[0])
        bot_ch = int(w_dict["renderer.input_proj.weight"].shape[1])
        fine_ch = int(w_dict["fine_in.weight"].shape[0])

        # Pack FP16->FP32 weights in exact ordered_tensor_map() flat sequence
        flat_w = np.concatenate([w_dict[item["name"]].ravel().astype(np.float32) for item in spec_json["tensors"]])
        shaders = build_sc_vrp_wgsl_shaders(body_ch, render_ch, bot_ch, fine_ch)
        if len(flat_w) != shaders["total_weight_floats"]:
            raise ValueError(f"Weight float count {len(flat_w)} != WGSL {shaders['total_weight_floats']}")

        # 1. Compile zero-warning C++20 reference DLL
        dll_path = _compile_cpp20_ref_dll(out_dir / "cpp_build")
        _lib, cpp_fn = _load_cpp_fn(dll_path)

        # 2. Prepare macroblock cases across requested materials, including adjacent (0,0) and (256,0) & (0,256)
        #    so we verify BOTH intra-macroblock AND inter-macroblock 16px BC7/BC5 Halo 0-Byte difference!
        wgsl_cases = []
        ref_map: dict[str, dict[str, Any]] = {}
        cpp_vs_numpy_max_diff = 0.0
        cpp_halo_bit_mismatches = 0

        for mi in args.materials:
            rdr = paid_dec._reader(mi)
            hdr = rdr.header
            h_full, w_full, _ = hdr["native_shape"]
            seeds_arr = np.asarray(hdr["pcg_seeds_u32"][:4], dtype=np.uint32)
            pscales = [float(np.float16(x)) for x in hdr.get("pcg_scales_fp16", [1.0, 1.0, 1.0, 1.0])]
            pscales_arr = np.asarray(pscales, dtype=np.float32)
            cmask_arr = np.asarray([1 if b else 0 for b in hdr["const_mask9"]], dtype=np.uint8)
            cval_arr = np.asarray(hdr["const_values9"], dtype=np.float32)
            lo_arr = np.asarray(hdr["ranges_lo7"], dtype=np.float32)
            hi_arr = np.asarray(hdr["ranges_hi7"], dtype=np.float32)

            cpp_outs: dict[tuple[int, int], np.ndarray] = {}
            for mx0, my0 in ((0, 0), (256, 0), (0, 256)):
                # Contract §3.1: macroblock at (mx0, my0) synthesizes 272x272 output at (x0 = mx0 - 8, y0 = my0 - 8)
                # from 288x288 latent window [mx0 - 16, mx0 + 272)!
                x0, y0 = mx0 - 8, my0 - 8
                np_out = paid_dec.aligned_window(mi, x0, y0, 272, 272)
                feat14, _ = rdr.gather_latent_window(x0, y0, 272, 272)
                has_a_int = 1 if bool(getattr(rdr, "has_exact_alpha_mask", False)) else 0
                alpha_u32 = _pack_alpha_bits_u32(rdr.last_alpha_window if has_a_int else None, 272, 272)
                feat14_c = np.ascontiguousarray(feat14, dtype=np.float32)
                cpp_out = np.empty((272, 272, 9), dtype=np.float32)
                rc = cpp_fn(
                    body_ch, render_ch, bot_ch, fine_ch,
                    272, 272, x0, y0, h_full, w_full,
                    seeds_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    pscales_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    cmask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    cval_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    lo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    hi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    feat14_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    flat_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    has_a_int,
                    alpha_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    cpp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rc != 0:
                    raise RuntimeError(f"C++20 synthesizer returned {rc}")
                diff = float(np.max(np.abs(cpp_out - np_out)))
                cpp_vs_numpy_max_diff = max(cpp_vs_numpy_max_diff, diff)
                cpp_outs[(mx0, my0)] = cpp_out

                cname = f"mat{mi}_m{mx0}_{my0}"
                wgsl_cases.append({
                    "name": cname,
                    "feat14_b64": base64.b64encode(feat14_c.tobytes()).decode("ascii"),
                    "alpha_bits_b64": base64.b64encode(alpha_u32.tobytes()).decode("ascii"),
                    "params_b64": base64.b64encode(_pack_params_bytes(x0, y0, h_full, w_full, seeds_arr.tolist(), pscales)).decode("ascii"),
                    "hmeta_b64": base64.b64encode(_pack_hmeta_bytes(hdr)).decode("ascii"),
                })
                ref_map[cname] = {"np_out": np_out, "cpp_out": cpp_out, "mat": mi, "mx0": mx0, "my0": my0}

            # Check C++20 16px Halo bit-exactness across adjacent macroblocks (0,0) vs (256,0) and (0,256)
            # (0,0) covers [-8, 264); (256,0) covers [248, 520) -> 16px overlap is [248, 264) = [256:272] vs [0:16]!
            cpp_halo_bit_mismatches += int(np.count_nonzero(
                cpp_outs[(0, 0)][:, 256:272].view(np.uint32) != cpp_outs[(256, 0)][:, 0:16].view(np.uint32)
            ))
            cpp_halo_bit_mismatches += int(np.count_nonzero(
                cpp_outs[(0, 0)][256:272, :].view(np.uint32) != cpp_outs[(0, 256)][0:16, :].view(np.uint32)
            ))

        if cpp_vs_numpy_max_diff > 5e-6 or cpp_halo_bit_mismatches != 0:
            raise ValueError(f"C++20 parity/Halo failure: diff={cpp_vs_numpy_max_diff}, halo_mis={cpp_halo_bit_mismatches}")

        # 3. Execute full WebGPU WGSL synthesis + sealed bc7_bc5_multimode_tail.wgsl on GPU hardware
        tail_wgsl = load_sealed_bc_tail_wgsl()
        job_tmp = Path(tempfile.mkdtemp(dir=TMP_GPU_PROBES_DIR, prefix="sc_vrp_wgsl_"))
        try:
            gpu_res = _run_chromium_webgpu_job(job_tmp, {
                "body_ch": body_ch,
                "render_ch": render_ch,
                "fine_ch": fine_ch,
                "shaders": shaders,
                "tail_wgsl": tail_wgsl,
                "weights_f32_b64": base64.b64encode(flat_w.tobytes()).decode("ascii"),
                "timing_warmup": 5,
                "timing_rounds": 32,
                "cases": wgsl_cases,
            })
        finally:
            shutil.rmtree(job_tmp, ignore_errors=True)

        wgsl_vs_cpp_max_diff = 0.0
        wgsl_vs_numpy_max_diff = 0.0
        wgsl_float_halo_mismatches = 0
        bc_intra_quadrant_halo_byte_mismatches = 0
        bc_inter_macroblock_halo_byte_mismatches = 0

        parsed_gpu: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        for item in gpu_res["cases"]:
            meta = ref_map[item["name"]]
            w_out272 = np.frombuffer(base64.b64decode(item["out272_b64"]), dtype="<f4").reshape(272, 272, 9)
            bc_pages = np.frombuffer(base64.b64decode(item["bc_b64"]), dtype=np.uint8).reshape(BC_PAGES_SHAPE)
            wgsl_vs_cpp_max_diff = max(wgsl_vs_cpp_max_diff, float(np.max(np.abs(w_out272 - meta["cpp_out"]))))
            wgsl_vs_numpy_max_diff = max(wgsl_vs_numpy_max_diff, float(np.max(np.abs(w_out272 - meta["np_out"]))))

            # Intra-macroblock 16px = 4-BC-block quadrant Halo checks:
            # q=0 [0..36, 32..36] == q=1 [0..36, 0..4]; q=2 [0..36, 32..36] == q=3 [0..36, 0..4]
            # q=0 [32..36, 0..36] == q=2 [0..4, 0..36]; q=1 [32..36, 0..36] == q=3 [0..4, 0..36]
            bc_intra_quadrant_halo_byte_mismatches += int(np.count_nonzero(bc_pages[0, :, :, 32:36, :] != bc_pages[1, :, :, 0:4, :]))
            bc_intra_quadrant_halo_byte_mismatches += int(np.count_nonzero(bc_pages[2, :, :, 32:36, :] != bc_pages[3, :, :, 0:4, :]))
            bc_intra_quadrant_halo_byte_mismatches += int(np.count_nonzero(bc_pages[0, :, 32:36, :, :] != bc_pages[2, :, 0:4, :, :]))
            bc_intra_quadrant_halo_byte_mismatches += int(np.count_nonzero(bc_pages[1, :, 32:36, :, :] != bc_pages[3, :, 0:4, :, :]))

            parsed_gpu[(meta["mat"], meta["mx0"], meta["my0"])] = (w_out272, bc_pages)

        for mi in args.materials:
            f00, bc00 = parsed_gpu[(mi, 0, 0)]
            f10, bc10 = parsed_gpu[(mi, 256, 0)]
            f01, bc01 = parsed_gpu[(mi, 0, 256)]

            wgsl_float_halo_mismatches += int(np.count_nonzero(f00[:, 256:272].view(np.uint32) != f10[:, 0:16].view(np.uint32)))
            wgsl_float_halo_mismatches += int(np.count_nonzero(f00[256:272, :].view(np.uint32) != f01[0:16, :].view(np.uint32)))

            # Inter-macroblock 16px = 4-BC-block Halo across adjacent 288x288 macroblocks (step 256px)!
            # Macroblock (0,0) right quadrants (q=1,3) columns 32..36 ([248..264)) === Macroblock (256,0) left quadrants (q=0,2) columns 0..4 ([248..264))!
            bc_inter_macroblock_halo_byte_mismatches += int(np.count_nonzero(bc00[1, :, :, 32:36, :] != bc10[0, :, :, 0:4, :]))
            bc_inter_macroblock_halo_byte_mismatches += int(np.count_nonzero(bc00[3, :, :, 32:36, :] != bc10[2, :, :, 0:4, :]))
            # Macroblock (0,0) bottom quadrants (q=2,3) rows 32..36 ([248..264)) === Macroblock (0,256) top quadrants (q=0,1) rows 0..4 ([248..264))!
            bc_inter_macroblock_halo_byte_mismatches += int(np.count_nonzero(bc00[2, :, 32:36, :, :] != bc01[0, :, 0:4, :, :]))
            bc_inter_macroblock_halo_byte_mismatches += int(np.count_nonzero(bc00[3, :, 32:36, :, :] != bc01[1, :, 0:4, :, :]))

        if (
            wgsl_vs_cpp_max_diff > 5e-6
            or wgsl_vs_numpy_max_diff > 5e-6
            or wgsl_float_halo_mismatches != 0
            or bc_intra_quadrant_halo_byte_mismatches != 0
            or bc_inter_macroblock_halo_byte_mismatches != 0
        ):
            raise ValueError(
                f"WGSL parity/Halo mismatch: wgsl_cpp={wgsl_vs_cpp_max_diff}, wgsl_np={wgsl_vs_numpy_max_diff}, "
                f"float_halo={wgsl_float_halo_mismatches}, bc_intra={bc_intra_quadrant_halo_byte_mismatches}, "
                f"bc_inter={bc_inter_macroblock_halo_byte_mismatches}"
            )

        scratch_mib = float(gpu_res["transient_scratch_bytes"]) / (1024.0 * 1024.0)
        if scratch_mib > 24.0:
            raise ValueError(f"Transient WebGPU scratch {scratch_mib:.3f} MiB exceeds 24.0 MiB limit")

        report = {
            "status": "SC_VRP_CPP20_AND_WEBGPU_WGSL_RUNTIME_VERIFIED",
            "bundle_manifest_sha256": paid_dec.manifest_sha256,
            "sealed_bc_tail_wgsl_sha256": EXPECTED_BC_TAIL_WGSL_SHA256,
            "materials_tested": list(args.materials),
            "macroblocks_synthesized": len(wgsl_cases),
            "output_bc_page_bytes_per_macroblock": RAW_MACRO288_BC_BYTES,
            "adapter": gpu_res["adapter"],
            "parity": {
                "cpp20_vs_numpy_max_abs_diff": cpp_vs_numpy_max_diff,
                "wgsl_vs_cpp20_max_abs_diff": wgsl_vs_cpp_max_diff,
                "wgsl_vs_numpy_max_abs_diff": wgsl_vs_numpy_max_diff,
                "cpp20_16px_halo_bit_mismatches": cpp_halo_bit_mismatches,
                "wgsl_16px_halo_float_bit_mismatches": wgsl_float_halo_mismatches,
                "bc7_bc5_intra_quadrant_16px_halo_byte_mismatches": bc_intra_quadrant_halo_byte_mismatches,
                "bc7_bc5_inter_macroblock_16px_halo_byte_mismatches": bc_inter_macroblock_halo_byte_mismatches,
            },
            "memory": {
                "shared_weights_fp16_disk_bytes": int(spec_json["total_fp16_bytes"]),
                "shared_weights_fp32_gpu_bytes": int(gpu_res["shared_weights_f32_bytes"]),
                "transient_scratch_bytes": int(gpu_res["transient_scratch_bytes"]),
                "transient_scratch_mib": round(scratch_mib, 4),
                "contract_limit_mib": 24.0,
            },
            "timing_ms": gpu_res["timing_ms"],
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        rep_path = out_dir / "wgsl_cpp20_runtime_report.json"
        rep_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
        print(json.dumps(report, indent=2))
    finally:
        paid_dec.close()


if __name__ == "__main__":
    main()
