"""Hardware WebGPU parity and real industrial asset stress tests for Gate 1A S0."""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.material import eval_support_s0


def _pack_s0_stream(rings: list[tuple[tuple[int, int], list[tuple[int, int, int, int]]]]) -> bytes:
    """Pack Q6 (1/64 px) chained quadratic rings into the canonical S0 binary layout."""
    ring_headers = bytearray()
    seg_records = bytearray()
    seg_offset = 0
    for (sx, sy), segs in rings:
        assert len(segs) >= 2
        assert (segs[-1][2], segs[-1][3]) == (sx, sy)
        ring_headers.extend(struct.pack("<hhBBBB", sx, sy, seg_offset, len(segs), 0, 0))
        for cx, cy, ex, ey in segs:
            seg_records.extend(struct.pack("<hhhh", cx, cy, ex, ey))
        seg_offset += len(segs)
    header = struct.pack("<BBBB", len(rings), seg_offset, 0, 0)
    blob = header + bytes(ring_headers) + bytes(seg_records)
    assert len(blob) <= 320
    return blob


def _run_webgpu_support_probe(stream: bytes, xy: list[tuple[float, float]]) -> dict:
    padded = stream + b"\x00" * ((4 - len(stream) % 4) % 4)
    words = list(struct.unpack(f"<{len(padded) // 4}I", padded)) if padded else []
    payload = {
        "shader": (paths.RUNTIME_WGSL_DIR / "material_support.wgsl").read_text("utf-8"),
        "words": words,
        "stream_bytes": len(stream),
        "xy": xy,
    }
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1a-s0-") as job:
        job_dir = Path(job)
        (job_dir / "inputs.json").write_text(json.dumps(payload), encoding="utf-8")
        with gpu_lock(holder="gate1a-material-support"):
            subprocess.run(
                ["node", str(paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"), job, "--material-support"],
                cwd=paths.REPO_ROOT,
                timeout=95,
                check=True,
            )
        return json.loads((job_dir / "output.json").read_text("utf-8"))


def test_support_s0_webgpu_parity_and_malicious_bounds():
    q6 = lambda v: int(round(v * 64.0))
    # Ring 0: Outer rounded/curved plate spanning negative Halo (-8..180) including a 200 px curve bent by 1/64 px!
    r0_start = (q6(-6.0), q6(12.0))
    r0_segs = [
        (q6(94.0), q6(12.0 + 1.0 / 64.0), q6(194.0), q6(12.0)),  # Near-collinear 200 px segment bent by 1/64 px
        (q6(208.0), q6(60.0), q6(188.0), q6(140.0)),
        (q6(90.0), q6(164.0), q6(-4.0), q6(136.0)),
        (q6(-14.0), q6(72.0), r0_start[0], r0_start[1]),
    ]
    # Ring 1: Inner hole inside Ring 0 (even-odd hole parity)
    r1_start = (q6(60.0), q6(60.0))
    r1_segs = [
        (q6(95.0), q6(42.0), q6(124.0), q6(76.0)),
        (q6(102.0), q6(116.0), q6(64.0), q6(104.0)),
        (q6(44.0), q6(84.0), r1_start[0], r1_start[1]),
    ]
    # Ring 2: Disjoint secondary metallic stencil badge
    r2_start = (q6(216.0), q6(196.0))
    r2_segs = [
        (q6(246.0), q6(190.0), q6(258.0), q6(224.0)),
        (q6(228.0), q6(248.0), r2_start[0], r2_start[1]),
    ]
    stream = _pack_s0_stream([(r0_start, r0_segs), (r1_start, r1_segs), (r2_start, r2_segs)])

    xy = [
        (float(x), float(y))
        for y in (-15.5, -4.0, 11.75, 12.0, 12.25, 60.0, 76.0, 82.5, 136.0, 196.0, 218.25, 268.0)
        for x in (-15.5, -6.0, -5.5, 10.0, 60.0, 85.0, 94.0, 124.0, 190.5, 216.0, 236.5, 269.5)
    ]
    expected = np.array([eval_support_s0(stream, x, y) for x, y in xy], dtype=np.float32)
    report = _run_webgpu_support_probe(stream, xy)
    actual = np.array(report["result"], dtype=np.float32).reshape(expected.shape)
    max_err = float(np.max(np.abs(actual - expected)))
    print(f"S0 WebGPU ({report['vendor']} {report['adapter']}): {len(xy)} probes, max abs error {max_err:.9g}")
    assert max_err <= 1e-5

    # Empty stream parity
    empty_report = _run_webgpu_support_probe(b"", [(-12.0, -12.0), (128.0, 128.0)])
    assert np.allclose(np.array(empty_report["result"]).reshape(2, 3), [[-8.0, 0.0, 0.0], [-8.0, 0.0, 0.0]])

    # Malicious / malformed rejection on client C ABI
    with pytest.raises(ValueError, match="status -2"):
        eval_support_s0(stream[:-4], 32.0, 32.0)
    broken = bytearray(stream)
    broken[-2] ^= 1
    with pytest.raises(ValueError, match="status -2"):
        eval_support_s0(bytes(broken), 32.0, 32.0)


def test_support_s0_real_benchmark_macroblocks_resilience():
    opencv_dir = Path("D:/Devtool/source/build")
    opencv_bin = opencv_dir / "bin"
    if not opencv_dir.is_dir():
        pytest.skip("Offline OpenCV 4.6.0 SDK not present on this machine")

    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix="gate1a-offline-") as build_tmp:
        build_path = Path(build_tmp)
        env = os.environ.copy()
        env["PATH"] = f"{opencv_bin};D:/Devtool/mingw64/bin;D:/Devtool/cmake/bin;" + env.get("PATH", "")
        subprocess.run(
            [
                "cmake",
                "-S",
                str(paths.REPO_ROOT),
                "-B",
                str(build_path),
                "-G",
                "MinGW Makefiles",
                "-DOEGPROC_BUILD_OFFLINE_MATERIAL=ON",
                f"-DOpenCV_DIR={opencv_dir.as_posix()}",
                "-DBUILD_TESTING=OFF",
            ],
            cwd=paths.REPO_ROOT,
            env=env,
            timeout=60,
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(build_path), "--target", "oegproc_material_offline", "--parallel", "4"],
            cwd=paths.REPO_ROOT,
            env=env,
            timeout=90,
            check=True,
        )

        dll_path = build_path / "oegproc_material_offline.dll"
        dll_guards = []
        if hasattr(os, "add_dll_directory"):
            for extra_dir in (opencv_bin, Path("D:/Devtool/mingw64/bin")):
                if extra_dir.is_dir():
                    dll_guards.append(os.add_dll_directory(str(extra_dir)))
        try:
            offline = ct.CDLL(str(dll_path))
            offline.oegproc_fit_support_s0.argtypes = [
                ct.POINTER(ct.c_float),
                ct.c_int32,
                ct.c_int32,
                ct.c_float,
                ct.c_float,
                ct.c_float,
                ct.POINTER(ct.c_uint8),
                ct.c_int32,
            ]
            offline.oegproc_fit_support_s0.restype = ct.c_int32

            fixtures = [
                ("WetFloorSign_01_0.npz", 7, 2.0 / 255.0),
                ("old_drill_press_0.npz", 7, 0.25),
                ("retro_multimeter_0.npz", 7, 2.0 / 255.0),
                ("vintage_radio_transceiver_0.npz", 7, 0.15),
            ]
            non_empty_streams: list[bytes] = []
            for filename, ch, iso in fixtures:
                raw = np.load(paths.V4_FIXTURES_DIR / filename)["raw"]
                for by in (0, 256):
                    for bx in (0, 256):
                        crop = np.ascontiguousarray(raw[by : by + 256, bx : bx + 256, ch], dtype=np.float32) / 255.0
                        out_buf = (ct.c_uint8 * 320)()
                        nbytes = offline.oegproc_fit_support_s0(
                            crop.ctypes.data_as(ct.POINTER(ct.c_float)),
                            256,
                            256,
                            float(iso),
                            1.5,
                            4.0,
                            out_buf,
                            320,
                        )
                        assert 0 <= nbytes <= 320, f"{filename}@({by},{bx}) failed with {nbytes}"
                        stream = bytes(out_buf[:nbytes])
                        # Client zero-OpenCV DLL must accept and evaluate every fitted real-asset stream!
                        d_center = eval_support_s0(stream, 128.0, 128.0)
                        assert all(np.isfinite(d_center)) and -8.0 <= d_center[0] <= 8.0
                        if nbytes > 0:
                            non_empty_streams.append(stream)

            assert len(non_empty_streams) >= 12
            # Hardware WebGPU parity on a real noisy macroblock stream (WetFloorSign_01_0 block 0)
            real_stream = non_empty_streams[0]
            grid_xy = [(float(x), float(y)) for y in range(16, 256, 32) for x in range(16, 256, 32)]
            cpu_vals = np.array([eval_support_s0(real_stream, x, y) for x, y in grid_xy], dtype=np.float32)
            gpu_rep = _run_webgpu_support_probe(real_stream, grid_xy)
            gpu_vals = np.array(gpu_rep["result"], dtype=np.float32).reshape(cpu_vals.shape)
            real_err = float(np.max(np.abs(gpu_vals - cpu_vals)))
            print(
                f"Real asset S0 fit: {len(non_empty_streams)}/16 non-empty macroblocks <= 320 B; "
                f"WetFloorSign WebGPU max diff {real_err:.9g}"
            )
            assert real_err <= 1e-5
        finally:
            # Release CDLL handle on Windows before temporary directory cleanup.
            if "offline" in locals():
                ct.windll.kernel32.FreeLibrary(ct.c_void_p(offline._handle))
            for guard in dll_guards:
                guard.close()
