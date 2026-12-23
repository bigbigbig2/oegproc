"""Step 2A Five-Pillar Industrial Verification Suite: C99 Kernel Parity, Bounds Safety & 500-Round Fuzzing.

Covers:
  1. Bit-exact C99 (`use_c=True`) vs pure-Python (`use_c=False`) parity across ALL exported operators:
     - `Strip-84` half-edge DFS topology (`encode_strip84` / `decode_strip84_stream`), including >254 escape jumps & T=0
     - `Parallelogram`, `Multi-Parallelogram`, `Para-Masked`, and `MultiPara-Masked` predictors
     - `3D->UV Jacobian` unfolded predictor (`encode_uv_jacobian3d` / `decode_uv_jacobian3d`), including collinear/zero-area 3D faces
     - `GEOM554` 8-context Order-1 Exp-Golomb 4-way interleaved rANS (empty, constant-zero, heavy-tailed Laplace outliers)
     - `6-tap Causal ARM rANS` (with & without coarse conditioning), `unpack_sparse_int_grid_fast` (modes 0/1/2), `unpack_coo_delta_fast`
     - `BC5` & `BC7 Mode 6` decoders (`<= 1 float32 ULP` parity, non-multiple-of-4 dimensions `7x5`, constant degenerate blocks)
  2. 550+ Round Subprocess Crash-Isolation Fuzzing & Fault-Injection (Zero PyTorch, stripped Windows PATH):
     - Random truncation, bit-flips, zeroed `active_ctx_mask`, huge header counts (`0x7FFFFFFF`), corrupt Strip-84 lookbacks,
       truncated BC7/BC5 buffers, and corrupted `OP5PAK01 / GEOM554` containers (`WetFloorSign_01`, `old_drill_press`)
     - Guarantees ZERO `0xC0000005` C99 segfaults and clean `ValueError` error handling.
  3. 1,000-Iteration Native C99 RSS Memory-Leak Gate (< 2.0 MiB steady-state delta).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import sys
import unittest

import numpy as np

from oegproc import paths
from oegproc.bitstream import pack_sparse_int_grid
from oegproc.c_backend import (
    bilerp_2d_fast,
    decode_bc5_rg,
    decode_bc7_mode6,
    decode_geom554_rans,
    decode_multipara,
    decode_multipara_masked,
    decode_para_masked,
    decode_parallelogram,
    decode_rans_arm,
    decode_strip84_stream,
    decode_uv_jacobian3d,
    encode_bc5_rg,
    encode_bc7_mode6,
    encode_geom554_rans,
    encode_multipara,
    encode_multipara_masked,
    encode_para_masked,
    encode_parallelogram,
    encode_rans_arm,
    encode_strip84,
    encode_uv_jacobian3d,
    fit_causal_arm_weights_q8,
    get_c_kernel,
    unpack_coo_delta_fast,
    unpack_sparse_int_grid_fast,
)


def _get_process_rss_bytes() -> int:
    if os.name != "nt":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    hproc = k32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise RuntimeError("GetProcessMemoryInfo failed")
    return int(pmc.WorkingSetSize)


class Step2C99SafetyAndFuzzTests(unittest.TestCase):
    def test_01_all_c99_operators_bit_exact_parity_and_degenerate_edges(self) -> None:
        lib = get_c_kernel(use_c=True)
        self.assertIsNotNone(lib, "Standalone C99 oegproc_kernel.dll failed to load!")
        rng = np.random.default_rng(20261223)

        # 1. Strip-84 topology on 20x20 grid (400 verts > 254 triggers escape delta path!) + disconnected triangle + empty T=0
        tris_list = []
        for r in range(19):
            for c in range(19):
                v0 = r * 20 + c
                tris_list.append([v0, v0 + 1, v0 + 20])
                tris_list.append([v0 + 1, v0 + 21, v0 + 20])
        tris_list.append([0, 399, 19])  # Long-jump triangle forcing idx_esc > 254
        tris_grid = np.asarray(tris_list, dtype=np.int32)
        Vs = 400

        vo_c, tr_c, op_c, tg_c, es_c = encode_strip84(Vs, tris_grid, use_c=True)
        vo_p, tr_p, op_p, tg_p, es_p = encode_strip84(Vs, tris_grid, use_c=False)
        np.testing.assert_array_equal(vo_c, vo_p)
        np.testing.assert_array_equal(tr_c, tr_p)
        np.testing.assert_array_equal(op_c, op_p)
        np.testing.assert_array_equal(tg_c, tg_p)
        np.testing.assert_array_equal(es_c, es_p)
        self.assertGreater(len(es_c), 0, "Expected escape deltas (>254) to be exercised!")

        dec_tr_c, tp_c, ep_c = decode_strip84_stream(len(tr_c), op_c, tg_c, es_c, 0, 0, use_c=True, max_vs=Vs)
        dec_tr_p, tp_p, ep_p = decode_strip84_stream(len(tr_c), op_c, tg_c, es_c, 0, 0, use_c=False, max_vs=Vs)
        self.assertEqual((tp_c, ep_c), (len(tg_c), len(es_c)))
        self.assertEqual((tp_p, ep_p), (len(tg_c), len(es_c)))
        np.testing.assert_array_equal(dec_tr_c, tr_c)
        np.testing.assert_array_equal(dec_tr_p, tr_c)

        # Empty T=0 edge case
        empty_tr, _, _ = decode_strip84_stream(0, np.empty(0, np.uint8), np.empty(0, np.uint8), np.empty(0, np.int32), 0, 0, use_c=True)
        self.assertEqual(empty_tr.shape, (0, 3))

        # 2. Parallelogram, Multi-Parallelogram, Para-Masked & MultiPara-Masked parity
        q_pos = rng.integers(-4096, 4096, size=(Vs, 3), dtype=np.int32)
        dq_para_c = encode_parallelogram(q_pos, tr_c, use_c=True)
        dq_para_p = encode_parallelogram(q_pos, tr_c, use_c=False)
        np.testing.assert_array_equal(dq_para_c, dq_para_p)
        np.testing.assert_array_equal(decode_parallelogram(dq_para_c, tr_c, use_c=True), q_pos)
        np.testing.assert_array_equal(decode_parallelogram(dq_para_c, tr_c, use_c=False), q_pos)

        dq_mp_c = encode_multipara(q_pos, tr_c, use_c=True)
        dq_mp_p = encode_multipara(q_pos, tr_c, use_c=False)
        np.testing.assert_array_equal(dq_mp_c, dq_mp_p)
        np.testing.assert_array_equal(decode_multipara(dq_mp_c, tr_c, use_c=True), q_pos)
        np.testing.assert_array_equal(decode_multipara(dq_mp_c, tr_c, use_c=False), q_pos)

        same_ref = np.full(Vs, -1, dtype=np.int32)
        for v in range(10, Vs, 7):
            same_ref[v] = v - 5
            q_pos[v] = q_pos[v - 5]

        dq_pm_c = encode_para_masked(q_pos, tr_c, same_ref, use_c=True)
        dq_pm_p = encode_para_masked(q_pos, tr_c, same_ref, use_c=False)
        np.testing.assert_array_equal(dq_pm_c, dq_pm_p)
        np.testing.assert_array_equal(decode_para_masked(dq_pm_c, Vs, tr_c, same_ref, use_c=True), q_pos)
        np.testing.assert_array_equal(decode_para_masked(dq_pm_c, Vs, tr_c, same_ref, use_c=False), q_pos)

        dq_mpm_c = encode_multipara_masked(q_pos, tr_c, same_ref, use_c=True)
        dq_mpm_p = encode_multipara_masked(q_pos, tr_c, same_ref, use_c=False)
        np.testing.assert_array_equal(dq_mpm_c, dq_mpm_p)
        np.testing.assert_array_equal(decode_multipara_masked(dq_mpm_c, Vs, tr_c, same_ref, use_c=True), q_pos)
        np.testing.assert_array_equal(decode_multipara_masked(dq_mpm_c, Vs, tr_c, same_ref, use_c=False), q_pos)

        # 3. 3D->UV Jacobian predictor (including degenerate collinear/zero-area 3D vertices)
        pos_f32 = rng.standard_normal((Vs, 3)).astype(np.float32)
        pos_f32[20:30] = pos_f32[20]  # Force zero-area degenerate 3D triangles!
        uvq = rng.integers(0, 16384, size=(Vs, 2), dtype=np.int32)
        duv_c = encode_uv_jacobian3d(pos_f32, uvq, tr_c, use_c=True)
        duv_p = encode_uv_jacobian3d(pos_f32, uvq, tr_c, use_c=False)
        np.testing.assert_array_equal(duv_c, duv_p)
        np.testing.assert_array_equal(decode_uv_jacobian3d(pos_f32, duv_c, tr_c, use_c=True), uvq)
        np.testing.assert_array_equal(decode_uv_jacobian3d(pos_f32, duv_c, tr_c, use_c=False), uvq)

        # 4. GEOM554 rANS: empty, all-zero constant, and extreme heavy-tailed outliers
        for arr in (
            np.zeros(0, dtype=np.int32),
            np.zeros(1024, dtype=np.int32),
            np.concatenate([rng.laplace(0, 3, 2048).astype(np.int32), np.array([99999, -99999, 0, 1, -1], dtype=np.int32)]),
        ):
            b_c = encode_geom554_rans(arr, use_c=True)
            b_p = encode_geom554_rans(arr, use_c=False)
            self.assertEqual(b_c, b_p)
            d_c, oc = decode_geom554_rans(b_c, 0, len(arr), use_c=True)
            d_p, op = decode_geom554_rans(b_c, 0, len(arr), use_c=False)
            self.assertEqual(oc, len(b_c))
            self.assertEqual(op, len(b_c))
            np.testing.assert_array_equal(d_c, arr)
            np.testing.assert_array_equal(d_p, arr)

        # 5. Causal ARM rANS (with coarse_chw), sparse 8x8 bitplanes (modes 0/1/2), COO delta, and bilerp
        q_chw = rng.integers(-40, 41, size=(4, 16, 16), dtype=np.int16)
        coarse = rng.integers(-10, 11, size=(4, 16, 16), dtype=np.int16)
        w_q8 = fit_causal_arm_weights_q8(q_chw, coarse_chw=coarse)
        arm_c = encode_rans_arm(q_chw, coarse_chw=coarse, weights_q8=w_q8, use_c=True)
        arm_p = encode_rans_arm(q_chw, coarse_chw=coarse, weights_q8=w_q8, use_c=False)
        self.assertEqual(arm_c, arm_p)
        dc_arm, _ = decode_rans_arm(arm_c, 0, 4, 16, 16, coarse_chw=coarse, use_c=True)
        dp_arm, _ = decode_rans_arm(arm_c, 0, 4, 16, 16, coarse_chw=coarse, use_c=False)
        np.testing.assert_array_equal(dc_arm, q_chw)
        np.testing.assert_array_equal(dp_arm, q_chw)

        sp_grid = np.zeros((3, 16, 16), dtype=np.int16)
        sp_grid[0, 1, 2] = -7
        sp_grid[2, 9, 13] = 315
        sp_blob = pack_sparse_int_grid(sp_grid)
        for pmode in (0, 1, 2):
            ug_c, off_sc = unpack_sparse_int_grid_fast(sp_blob, 0, pred_mode=pmode, use_c=True)
            ug_p, off_sp = unpack_sparse_int_grid_fast(sp_blob, 0, pred_mode=pmode, use_c=False)
            self.assertEqual(off_sc, off_sp)
            np.testing.assert_array_equal(ug_c, ug_p)

        import struct
        coo_raw = struct.pack("<I", 2) + np.array([3, 12], dtype="<u4").view(np.uint8).reshape(2, 4).T.tobytes() + np.array([[-5, 9], [2, -11]], dtype=np.int8).tobytes()
        np.testing.assert_array_equal(
            unpack_coo_delta_fast(coo_raw, 2, 4, 4, use_c=True),
            unpack_coo_delta_fast(coo_raw, 2, 4, 4, use_c=False),
        )

        src2d = rng.random((8, 8), dtype=np.float32)
        np.testing.assert_allclose(
            bilerp_2d_fast(src2d, 19, 17, wrap_tiling=True, use_c=True),
            bilerp_2d_fast(src2d, 19, 17, wrap_tiling=True, use_c=False),
            atol=1e-6,
        )

        # 6. BC5 & BC7 Mode 6 non-multiple-of-4 (`7x5`) and constant degenerate block parity
        for H, W in ((7, 5), (8, 8)):
            rg_const = np.full((H, W, 2), 0.5, dtype=np.float32)
            b5 = encode_bc5_rg(rg_const, use_c=True)
            np.testing.assert_allclose(decode_bc5_rg(b5, W, H, use_c=True), decode_bc5_rg(b5, W, H, use_c=False), atol=1e-7)

            rgba_test = rng.random((H, W, 4), dtype=np.float32)
            rgba_test[:4, :4] = 0.25  # Constant degenerate 4x4 block
            b7 = encode_bc7_mode6(rgba_test, use_c=True)
            np.testing.assert_allclose(
                decode_bc7_mode6(b7, W, H, channels=4, use_c=True),
                decode_bc7_mode6(b7, W, H, channels=4, use_c=False),
                atol=1e-7,
            )

    def test_02_subprocess_500_round_adversarial_fuzzing_zero_segfault(self) -> None:
        """Execute 550+ malformed/truncated/bit-flipped C99 calls in an isolated subprocess; assert 0 crashes."""
        fuzz_script = r"""
import json, struct, sys
import numpy as np

sys.modules["torch"] = None
from oegproc import paths
from oegproc.bitstream import pack_sparse_int_grid
from oegproc.c_backend import (
    decode_bc5_rg,
    decode_bc7_mode6,
    decode_geom554_rans,
    decode_multipara_masked,
    decode_para_masked,
    decode_rans_arm,
    decode_strip84_stream,
    encode_geom554_rans,
    encode_rans_arm,
    fit_causal_arm_weights_q8,
    get_c_kernel,
    unpack_coo_delta_fast,
    unpack_sparse_int_grid_fast,
)
from oegproc.geometry import decode_geometry_pak

assert get_c_kernel(use_c=True) is not None
rng = np.random.default_rng(0x5A17F022)
rounds = 0
caught_cleanly = 0

def run_expect_safe(fn, *args, **kwargs):
    global rounds, caught_cleanly
    rounds += 1
    try:
        fn(*args, **kwargs)
    except ValueError:
        caught_cleanly += 1

# A.Targeted lethal C99 edge cases (uninitialized LUTs, negative lookbacks, huge counts, truncated blocks)
# 1. GEOM554 rANS: active_ctx_mask = 0, huge count = 0x7FFFFFFF, truncated escape bits
valid_g554 = bytearray(encode_geom554_rans(rng.integers(-500, 500, size=128, dtype=np.int32), use_c=True))
bad_ctx0 = bytearray(valid_g554); bad_ctx0[16] = 0x00
run_expect_safe(decode_geom554_rans, bytes(bad_ctx0), 0, -1, True)
bad_huge = bytearray(valid_g554); struct.pack_into("<I", bad_huge, 4, 0x7FFFFFFF)
run_expect_safe(decode_geom554_rans, bytes(bad_huge), 0, -1, True)

# Every prefix truncation of valid_g554 (0..len-1)
for cut in range(len(valid_g554)):
    run_expect_safe(decode_geom554_rans, bytes(valid_g554[:cut]), 0, 128, True)

# 120 random byte mutations in GEOM554 rANS
for _ in range(120):
    mut = bytearray(valid_g554)
    for _ in range(int(rng.integers(1, 6))):
        idx = int(rng.integers(0, len(mut)))
        mut[idx] ^= int(rng.integers(1, 256))
    run_expect_safe(decode_geom554_rans, bytes(mut), 0, 128, True)

# 2. Strip-84 adversarial opcodes & truncated tags/escapes
for _ in range(80):
    T_f = int(rng.integers(1, 32))
    ops_f = rng.integers(0, 256, size=T_f, dtype=np.uint8)
    tags_f = rng.integers(0, 256, size=int(rng.integers(0, T_f * 2)), dtype=np.uint8)
    esc_f = rng.integers(-100, 500, size=int(rng.integers(0, 8)), dtype=np.int32)
    run_expect_safe(decode_strip84_stream, T_f, ops_f, tags_f, esc_f, 0, 0, True, 64)

# 3. Causal ARM rANS truncations & bit-flips
q_arm = rng.integers(-20, 21, size=(2, 16, 16), dtype=np.int16)
valid_arm = bytearray(encode_rans_arm(q_arm, weights_q8=fit_causal_arm_weights_q8(q_arm), use_c=True))
for cut in range(0, len(valid_arm), 3):
    run_expect_safe(decode_rans_arm, bytes(valid_arm[:cut]), 0, 2, 16, 16, None, True)
for _ in range(100):
    mut = bytearray(valid_arm)
    for _ in range(int(rng.integers(1, 5))):
        mut[int(rng.integers(0, len(mut)))] ^= int(rng.integers(1, 256))
    run_expect_safe(decode_rans_arm, bytes(mut), 0, 2, 16, 16, None, True)

# 4. Sparse 8x8 bitplanes, COO delta, Masked Parallelogram, and BC7/BC5 short buffers
sp = np.zeros((2, 16, 16), dtype=np.int16); sp[0, 3, 3] = 19
valid_sp = bytearray(pack_sparse_int_grid(sp))
for cut in range(len(valid_sp)):
    run_expect_safe(unpack_sparse_int_grid_fast, bytes(valid_sp[:cut]), 0, 0, True)
for _ in range(60):
    mut = bytearray(valid_sp)
    mut[int(rng.integers(0, len(mut)))] ^= int(rng.integers(1, 256))
    run_expect_safe(unpack_sparse_int_grid_fast, bytes(mut), 0, 2, True)

run_expect_safe(unpack_coo_delta_fast, b"\xff\xff\x0f\x00" + b"\x00" * 12, 2, 16, 16, True)
run_expect_safe(decode_bc7_mode6, np.zeros(15, dtype=np.uint8), 8, 8, 4, True)
run_expect_safe(decode_bc5_rg, np.zeros(31, dtype=np.uint8), 8, 4, True)
run_expect_safe(decode_bc7_mode6, np.zeros(16, dtype=np.uint8), 0, 4, 4, True)
run_expect_safe(decode_multipara_masked, np.zeros((2, 3), dtype=np.int32), 10, np.zeros((0, 3), np.int32), np.full(10, -1, np.int32), True)
run_expect_safe(decode_para_masked, np.zeros((2, 3), dtype=np.int32), 10, np.zeros((0, 3), np.int32), np.full(10, -1, np.int32), True)

# 5. End-to-end OP5PAK01 / GEOM554 geometry container fuzzing on frozen industrial pak
with np.load(paths.V4_FIXTURES_DIR / "WetFloorSign_01_0.npz", allow_pickle=False) as z:
    wfs_pak = bytearray(z["geometry"].tobytes())
for cut in np.linspace(0, len(wfs_pak) - 1, 45, dtype=int):
    run_expect_safe(decode_geometry_pak, bytes(wfs_pak[:int(cut)]), True)
for _ in range(90):
    mut = bytearray(wfs_pak)
    for _ in range(int(rng.integers(1, 8))):
        mut[int(rng.integers(0, len(mut)))] ^= int(rng.integers(1, 256))
    run_expect_safe(decode_geometry_pak, bytes(mut), True)

print(json.dumps({"status": "FUZZ_ZERO_CRASH_OK", "total_rounds": rounds, "caught_value_errors": caught_cleanly}))
"""
        env = os.environ.copy()
        sys_root = env.get("SystemRoot", r"C:\Windows")
        env["PATH"] = f"{sys_root}\\System32;{sys_root}"
        env["PYTHONPATH"] = str(paths.SRC_ROOT)
        proc = subprocess.run(
            [str(paths.VENV_PYTHON), "-c", fuzz_script],
            cwd=str(paths.REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"C99 Fuzz subprocess crashed (code={proc.returncode:#x})!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(res["status"], "FUZZ_ZERO_CRASH_OK")
        self.assertGreaterEqual(res["total_rounds"], 550)
        self.assertGreater(res["caught_value_errors"], 400)

    def test_03_c99_1000_iteration_rss_zero_memory_leak(self) -> None:
        rng = np.random.default_rng(77)
        tris = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]], dtype=np.int32)
        q_pos = rng.integers(-500, 500, size=(6, 3), dtype=np.int32)
        arr_r = rng.laplace(0, 4, 512).astype(np.int32)
        q_arm = rng.integers(-15, 16, size=(3, 16, 16), dtype=np.int16)
        w_q8 = fit_causal_arm_weights_q8(q_arm)
        rgba = rng.random((16, 16, 4), dtype=np.float32)

        def one_cycle() -> None:
            _, tr_n, ops, tgs, esc = encode_strip84(6, tris, use_c=True)
            decode_strip84_stream(len(tr_n), ops, tgs, esc, 0, 0, use_c=True, max_vs=6)
            dq = encode_multipara(q_pos, tr_n, use_c=True)
            decode_multipara(dq, tr_n, use_c=True)
            b_g = encode_geom554_rans(arr_r, use_c=True)
            decode_geom554_rans(b_g, 0, len(arr_r), use_c=True)
            b_a = encode_rans_arm(q_arm, weights_q8=w_q8, use_c=True)
            decode_rans_arm(b_a, 0, 3, 16, 16, use_c=True)
            b7 = encode_bc7_mode6(rgba, use_c=True)
            decode_bc7_mode6(b7, 16, 16, 4, use_c=True)

        for _ in range(50):
            one_cycle()
        rss_before = _get_process_rss_bytes()
        for _ in range(1000):
            one_cycle()
        rss_after = _get_process_rss_bytes()
        delta_mb = (rss_after - rss_before) / (1024.0 * 1024.0)
        self.assertLess(
            delta_mb,
            2.0,
            f"Native C99 RSS grew by {delta_mb:.3f} MiB over 1,000 iterations (potential malloc leak)!",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
