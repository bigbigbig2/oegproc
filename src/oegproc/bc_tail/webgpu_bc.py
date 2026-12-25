"""WebGPU BC7 (Mode 4/5/6 + LSQ) & BC5 Hardware Tail Wrapper (`oegproc.bc_tail.webgpu_bc`).

Provides:
  1. Byte-sealed `runtime_wgsl/bc7_bc5_multimode_tail.wgsl` loader (14,620 chars,
     SHA-256 `557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae`).
  2. Cross-process hardware GPU mutex (`gpu_lock` on `~/.eengine/gpu-lock.json`)
     with atomic exclusive file creation and automatic dead-PID stale lock recovery.
  3. 0-ULP bit-exact software BC7 (Mode 0..7 + all 4 channel rotations) and NVIDIA
     Turing 16-bit hardware BC5 (`bc5-rg-unorm`, 257-weight / 65535) decoders.
  4. Real WebGPU hardware batch encoder, texture-unit readback & `timestamp-query`
     profiler (`run_webgpu_bc_tail_batch`) staging strictly under `artifacts/tmp_probes/`.
"""
from __future__ import annotations

import base64
import ctypes
import datetime as dt
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from oegproc import paths

EXPECTED_BC_TAIL_WGSL_CHARS = 14_620
EXPECTED_BC_TAIL_WGSL_SHA256 = "557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae"
RAW_MACRO288_BC_BYTES = 248_832
BC_PAGES_SHAPE = (4, 3, 36, 36, 16)

# Exact 16-bit fixed-point hardware weights on NVIDIA Turing (`65535 = 255 * 257`)
_TURING_BC5_W0_8 = np.array([257, 0, 221, 185, 144, 113, 72, 36], dtype=np.uint32)
_TURING_BC5_W1_8 = np.array([0, 257, 36, 72, 113, 144, 185, 221], dtype=np.uint32)
_TURING_BC5_W0_6 = np.array([257, 0, 209, 161, 96, 48, 0, 0], dtype=np.uint32)
_TURING_BC5_W1_6 = np.array([0, 257, 48, 96, 161, 209, 0, 0], dtype=np.uint32)


def load_sealed_bc_tail_wgsl(wgsl_path: Optional[Path] = None) -> str:
    """Load `bc7_bc5_multimode_tail.wgsl` and enforce its 14,620-char SHA-256 seal."""
    p = paths.RUNTIME_WGSL_DIR / "bc7_bc5_multimode_tail.wgsl" if wgsl_path is None else Path(wgsl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing sealed WebGPU BC tail shader: {p}")
    raw = p.read_bytes()
    if b"\r\n" in raw or raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"Sealed WGSL {p} must be pure UTF-8 LF without BOM")
    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    if len(text) != EXPECTED_BC_TAIL_WGSL_CHARS or sha != EXPECTED_BC_TAIL_WGSL_SHA256:
        raise ValueError(
            f"WGSL seal mismatch on {p}: chars={len(text)} (expected {EXPECTED_BC_TAIL_WGSL_CHARS}), "
            f"sha256={sha} (expected {EXPECTED_BC_TAIL_WGSL_SHA256})"
        )
    return text


def _is_pid_alive(pid: int) -> bool:
    """Check whether OS process `pid` is currently alive without sending destructive signals."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
        if not handle:
            # ERROR_ACCESS_DENIED (5) means process exists under higher privilege
            err = ctypes.get_last_error() or kernel32.GetLastError()
            return int(err) == 5
        try:
            exit_code = ctypes.c_uint32(0)
            ok = kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code))
            return bool(ok) and int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:  # pragma: no cover
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


# A fitting thread may invoke the sealed WebGPU probe while holding the same
# mutex. Only that thread and its verified on-disk ownership may nest it.
_GPU_LOCK_LOCAL = threading.local()


@contextmanager
def gpu_lock(
    holder: str = "oegproc-v4-webgpu-bc",
    *,
    lock_path: Optional[Path] = None,
    timeout_sec: float = 120.0,
    poll_interval_sec: float = 0.04,
) -> Iterator[Path]:
    """Acquire cross-process exclusive GPU mutex (`~/.eengine/gpu-lock.json`)."""
    target = paths.GPU_LOCK_PATH if lock_path is None else Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    key = str(target.resolve())
    owned = getattr(_GPU_LOCK_LOCAL, "owned", None)
    if owned is None:
        owned = {}
        _GPU_LOCK_LOCAL.owned = owned
    if key in owned:
        current = json.loads(target.read_text("utf-8"))
        if current.get("nonce") != owned[key] or int(current.get("pid", -1)) != my_pid:
            raise RuntimeError("GPU mutex ownership changed during nested call")
        yield target
        return
    nonce = f"{my_pid}-{time.time_ns()}-{random.randint(0, 999999)}"
    payload = json.dumps(
        {
            "holder": holder,
            "pid": my_pid,
            "nonce": nonce,
            "startedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        ensure_ascii=False,
    )
    payload_bytes = (payload + "\n").encode("utf-8")

    deadline = time.monotonic() + float(timeout_sec)
    acquired = False
    while not acquired:
        try:
            fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, payload_bytes)
                os.fsync(fd)
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            # Inspect existing lock for dead-PID stale orphan recovery
            try:
                stat = target.stat()
                age = time.time() - stat.st_mtime
                if age >= 0.20:
                    existing_raw = target.read_text("utf-8")
                    existing = json.loads(existing_raw)
                    owner_pid = int(existing.get("pid", -1))
                    if owner_pid > 0 and owner_pid != my_pid and not _is_pid_alive(owner_pid):
                        try:
                            target.unlink()
                            continue
                        except OSError:
                            pass
            except (OSError, ValueError, json.JSONDecodeError):
                pass

            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting {timeout_sec:.1f}s for GPU mutex {target}")
            time.sleep(poll_interval_sec * (0.75 + 0.5 * random.random()))

    owned[key] = nonce
    try:
        yield target
    finally:
        owned.pop(key, None)
        try:
            if target.is_file():
                cur = json.loads(target.read_text("utf-8"))
                if cur.get("nonce") == nonce and int(cur.get("pid", -1)) == my_pid:
                    target.unlink()
        except OSError:
            pass


def decode_bc7_rgba_blocks_u8(blocks_u8: np.ndarray) -> np.ndarray:
    """Decode `(H_blk, W_blk, 16)` BC7 blocks into `(H_blk*4, W_blk*4, 4)` `uint8` (all modes 0..7)."""
    arr = np.ascontiguousarray(blocks_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 16:
        raise ValueError(f"Expected BC7 blocks of shape (H_blk, W_blk, 16), got {arr.shape}")
    hb, wb, _ = arr.shape
    im = Image.frombytes("RGBA", (wb * 4, hb * 4), arr.tobytes(), "bcn", (7, "BC7"))
    return np.asarray(im, dtype=np.uint8)


def decode_bc7_rgba_blocks(blocks_u8: np.ndarray) -> np.ndarray:
    """Decode `(H_blk, W_blk, 16)` BC7 blocks into `float32` `[0, 1]` matching WebGPU `bc7-rgba-unorm`."""
    return decode_bc7_rgba_blocks_u8(blocks_u8).astype(np.float32) / np.float32(255.0)


def decode_bc5_rg_blocks(
    blocks_u8: np.ndarray,
    *,
    hardware_profile: str = "nvidia_turing",
) -> np.ndarray:
    """Decode `(H_blk, W_blk, 16)` BC5 UNORM blocks into `(H_blk*4, W_blk*4, 2)` `float32` `[0, 1]`.

    `hardware_profile`:
      - `"nvidia_turing"`: exact 16-bit `257`-weight / `65535.0` fixed-point formula used by
        NVIDIA Turing (`GTX 1650 Ti`) silicon (`0 ULP` match against GPU `textureLoad`).
      - `"khronos_rational"`: exact floating-point rational `(6-k)/7` & `(4-k)/5` interpolation.
    """
    arr = np.ascontiguousarray(blocks_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 16:
        raise ValueError(f"Expected BC5 blocks of shape (H_blk, W_blk, 16), got {arr.shape}")
    rows, cols, _ = arr.shape
    words = arr.view("<u8").reshape(-1, 1, 2)  # (N_blocks, 1, 2)
    shifts = np.arange(16, 64, 3, dtype=np.uint64)[None, :, None]  # (1, 16, 1)
    index = ((words >> shifts) & np.uint64(7)).astype(np.int32)  # (N_blocks, 16, 2)
    e0 = (words & np.uint64(255)).astype(np.uint32)
    e1 = ((words >> np.uint64(8)) & np.uint64(255)).astype(np.uint32)
    mode8 = e0 > e1

    if hardware_profile == "nvidia_turing":
        u16_8 = _TURING_BC5_W0_8[index] * e0 + _TURING_BC5_W1_8[index] * e1
        u16_6 = _TURING_BC5_W0_6[index] * e0 + _TURING_BC5_W1_6[index] * e1
        u16_6 = np.where(index == 7, np.uint32(65535), u16_6)
        u16 = np.where(mode8, u16_8, u16_6)
        vals = u16.astype(np.float32) / np.float32(65535.0)
    elif hardware_profile == "khronos_rational":
        hi = e0.astype(np.float64)
        lo = e1.astype(np.float64)
        div = np.where(mode8, 7.0, 5.0)
        v = hi + (lo - hi) * (index.astype(np.float64) - 1.0) / div
        v = np.where(index == 0, hi, np.where(index == 1, lo, v))
        v = np.where((~mode8) & (index >= 6), (index - 6).astype(np.float64) * 255.0, v)
        vals = (v / 255.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown hardware_profile={hardware_profile!r}")

    grid = vals.reshape(rows, cols, 4, 4, 2).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(grid.reshape(rows * 4, cols * 4, 2), dtype=np.float32)


def decode_macro288_bc_pages_software(
    bc_pages: Union[bytes, bytearray, memoryview, np.ndarray],
    *,
    hardware_profile: str = "nvidia_turing",
) -> np.ndarray:
    """Decode `248,832 B` (`(4, 3, 36, 36, 16)`) BC7/BC5 pages into `(4, 144, 144, 9)` `float32`."""
    if isinstance(bc_pages, (bytes, bytearray, memoryview)):
        if len(bc_pages) != RAW_MACRO288_BC_BYTES:
            raise ValueError(f"Expected {RAW_MACRO288_BC_BYTES} BC bytes, got {len(bc_pages)}")
        blocks = np.frombuffer(bc_pages, dtype=np.uint8).reshape(BC_PAGES_SHAPE)
    else:
        arr = np.asarray(bc_pages, dtype=np.uint8)
        if arr.nbytes != RAW_MACRO288_BC_BYTES:
            raise ValueError(f"Expected {RAW_MACRO288_BC_BYTES} BC bytes, got {arr.nbytes}")
        blocks = arr.reshape(BC_PAGES_SHAPE)

    out = np.empty((4, 144, 144, 9), dtype=np.float32)
    for q in range(4):
        c_rgba = decode_bc7_rgba_blocks(blocks[q, 0])
        n_rg = decode_bc5_rg_blocks(blocks[q, 1], hardware_profile=hardware_profile)
        m_rgba = decode_bc7_rgba_blocks(blocks[q, 2])
        out[q, ..., 0:3] = c_rgba[..., 0:3]
        out[q, ..., 3:5] = n_rg
        out[q, ..., 5:8] = m_rgba[..., 0:3]
        out[q, ..., 8] = c_rgba[..., 3]
    return out


def inspect_bc7_mode_and_rotation_histogram(plane_blocks: np.ndarray) -> Dict[str, Any]:
    """Extract exact BC7 mode (`0..7`), channel rotation (`0..3`), and Mode-4 `idxMode` counts."""
    arr = np.asarray(plane_blocks, dtype=np.uint8)
    if arr.shape[-1] != 16:
        raise ValueError(f"Expected trailing dimension 16 on BC7 blocks, got {arr.shape}")
    b0 = arr[..., 0].ravel().astype(np.int32)
    lsb = b0 & (-b0)
    mode_counts: Dict[str, int] = {}
    for m in range(8):
        cnt = int(np.count_nonzero(lsb == (1 << m)))
        if cnt > 0 or m in (4, 5, 6):
            mode_counts[str(m)] = cnt
    reserved_cnt = int(np.count_nonzero(lsb == 0))
    if reserved_cnt > 0:
        mode_counts["reserved"] = reserved_cnt

    m4_mask = lsb == 16
    m5_mask = lsb == 32
    m4_rot = {str(r): int(np.count_nonzero(m4_mask & (((b0 >> 5) & 3) == r))) for r in range(4)}
    m4_idx_mode = {str(im): int(np.count_nonzero(m4_mask & (((b0 >> 7) & 1) == im))) for im in range(2)}
    m5_rot = {str(r): int(np.count_nonzero(m5_mask & (((b0 >> 6) & 3) == r))) for r in range(4)}

    return {
        "total_blocks": int(b0.size),
        "modes": mode_counts,
        "mode4_rotations": m4_rot,
        "mode4_idx_modes": m4_idx_mode,
        "mode5_rotations": m5_rot,
    }


def slice_macro288_to_quadrant_pages(macro_288: np.ndarray) -> np.ndarray:
    """Slice `(288, 288, 9)` macroblock buffer into `(4, 144, 144, 9)` physical quadrant pages."""
    arr = np.asarray(macro_288)
    if arr.shape != (288, 288, 9):
        raise ValueError(f"Expected (288, 288, 9) macroblock, got {arr.shape}")
    return np.ascontiguousarray(
        np.stack(
            [
                arr[8:152, 8:152],
                arr[8:152, 136:280],
                arr[136:280, 8:152],
                arr[136:280, 136:280],
            ],
            axis=0,
        )
    )


def stitch_quadrant_pages_to_256(pages_4x144: np.ndarray) -> np.ndarray:
    """Strip 8px outer Halo from `(4, 144, 144, C)` quadrant pages into `(256, 256, C)` core."""
    arr = np.asarray(pages_4x144)
    if arr.ndim != 4 or arr.shape[:3] != (4, 144, 144):
        raise ValueError(f"Expected (4, 144, 144, C) quadrant pages, got {arr.shape}")
    core = arr[:, 8:136, 8:136, :]
    top = np.concatenate([core[0], core[1]], axis=1)
    bot = np.concatenate([core[2], core[3]], axis=1)
    return np.ascontiguousarray(np.concatenate([top, bot], axis=0))


def pack_bc7_mode4_or_5_block(
    *,
    mode: int,
    rotation: int,
    ep_rgb0: Tuple[int, int, int],
    ep_rgb1: Tuple[int, int, int],
    ep_a0: int,
    ep_a1: int,
    color_indices16: Sequence[int],
    alpha_indices16: Sequence[int],
    idx_mode: int = 0,
) -> np.ndarray:
    """Deterministically pack a standard 128-bit Khronos BC7 Mode 4 or Mode 5 block (`(16,)` uint8).

    Enables exhaustive silicon testing of all 4 channel rotations (`rot in {0, 1, 2, 3}`)
    and both Mode-4 index modes (`idx_mode in {0, 1}`).
    """
    if mode not in (4, 5):
        raise ValueError(f"mode must be 4 or 5, got {mode}")
    if rotation not in (0, 1, 2, 3):
        raise ValueError(f"rotation must be in 0..3, got {rotation}")
    if len(color_indices16) != 16 or len(alpha_indices16) != 16:
        raise ValueError("BC7 block requires 16 color indices and 16 alpha indices")

    c_idx = [int(v) for v in color_indices16]
    a_idx = [int(v) for v in alpha_indices16]

    if mode == 4:
        if idx_mode not in (0, 1):
            raise ValueError(f"idx_mode must be 0 or 1, got {idx_mode}")
        c_bits = 2 if idx_mode == 0 else 3
        a_bits = 3 if idx_mode == 0 else 2
        if c_idx[0] >= (1 << (c_bits - 1)) or a_idx[0] >= (1 << (a_bits - 1)):
            raise ValueError("Anchor index 0 MSB must be 0 in BC7 Mode 4")
        bits = 0x10 | (rotation << 5) | (idx_mode << 7)
        pos = 8
        # Mode 4 endpoints: R0, R1, G0, G1, B0, B1 (5 bits each = 30 bits), A0, A1 (6 bits each = 12 bits)
        for ch in range(3):
            bits |= (int(ep_rgb0[ch]) & 0x1F) << pos
            pos += 5
            bits |= (int(ep_rgb1[ch]) & 0x1F) << pos
            pos += 5
        bits |= (int(ep_a0) & 0x3F) << pos
        pos += 6
        bits |= (int(ep_a1) & 0x3F) << pos
        pos += 6  # pos == 50
        # Mode 4 stream order: 2-bit index stream FIRST (31 bits), 3-bit index stream SECOND (47 bits)
        first_stream = c_idx if idx_mode == 0 else a_idx
        second_stream = a_idx if idx_mode == 0 else c_idx
        bits |= (first_stream[0] & 0x1) << pos
        pos += 1
        for i in range(1, 16):
            bits |= (first_stream[i] & 0x3) << pos
            pos += 2  # pos == 81
        bits |= (second_stream[0] & 0x3) << pos
        pos += 2
        for i in range(1, 16):
            bits |= (second_stream[i] & 0x7) << pos
            pos += 3  # pos == 128
        assert pos == 128
    else:
        # Mode 5: 6-bit prefix (0x20) + 2-bit rotation, 7-bit RGB endpoints (42b), 8-bit A endpoints (16b), 2-bit color + 2-bit alpha (31b + 31b)
        if c_idx[0] >= 2 or a_idx[0] >= 2:
            raise ValueError("Anchor index 0 MSB must be 0 in BC7 Mode 5")
        bits = 0x20 | (rotation << 6)
        pos = 8
        for ch in range(3):
            bits |= (int(ep_rgb0[ch]) & 0x7F) << pos
            pos += 7
            bits |= (int(ep_rgb1[ch]) & 0x7F) << pos
            pos += 7
        bits |= (int(ep_a0) & 0xFF) << pos
        pos += 8
        bits |= (int(ep_a1) & 0xFF) << pos
        pos += 8  # pos == 66
        for stream in (c_idx, a_idx):
            bits |= (stream[0] & 0x1) << pos
            pos += 1
            for i in range(1, 16):
                bits |= (stream[i] & 0x3) << pos
                pos += 2
        assert pos == 128

    return np.frombuffer(bits.to_bytes(16, "little"), dtype=np.uint8).copy()


def pack_bc7_mode6_block(
    *,
    ep_rgba0_7b: Tuple[int, int, int, int],
    ep_rgba1_7b: Tuple[int, int, int, int],
    p0: int,
    p1: int,
    indices16: Sequence[int],
) -> np.ndarray:
    """Deterministically pack a standard 128-bit Khronos BC7 Mode 6 block (`(16,)` uint8)."""
    idx = [int(v) for v in indices16]
    if len(idx) != 16 or idx[0] >= 8:
        raise ValueError("Mode 6 requires 16 4-bit indices with anchor index[0] < 8")
    bits = 0x40
    pos = 7
    for ch in range(4):
        bits |= (int(ep_rgba0_7b[ch]) & 0x7F) << pos
        pos += 7
        bits |= (int(ep_rgba1_7b[ch]) & 0x7F) << pos
        pos += 7
    bits |= (int(p0) & 0x1) << pos
    pos += 1
    bits |= (int(p1) & 0x1) << pos
    pos += 1  # pos == 65
    bits |= (idx[0] & 0x7) << pos
    pos += 3
    for i in range(1, 16):
        bits |= (idx[i] & 0xF) << pos
        pos += 4
    assert pos == 128
    return np.frombuffer(bits.to_bytes(16, "little"), dtype=np.uint8).copy()


def pack_bc5_block(
    *,
    rx_e0: int,
    rx_e1: int,
    rx_indices16: Sequence[int],
    gy_e0: int,
    gy_e1: int,
    gy_indices16: Sequence[int],
) -> np.ndarray:
    """Deterministically pack a standard 128-bit BC5 UNORM normal block (`(16,)` uint8)."""
    if len(rx_indices16) != 16 or len(gy_indices16) != 16:
        raise ValueError("BC5 requires 16 3-bit indices per channel")

    def _chan64(e0: int, e1: int, idxs: Sequence[int]) -> bytes:
        w = (int(e0) & 0xFF) | ((int(e1) & 0xFF) << 8)
        for i, c in enumerate(idxs):
            w |= (int(c) & 0x7) << (16 + 3 * i)
        return w.to_bytes(8, "little")

    return np.frombuffer(
        _chan64(rx_e0, rx_e1, rx_indices16) + _chan64(gy_e0, gy_e1, gy_indices16),
        dtype=np.uint8,
    ).copy()


def run_webgpu_bc_tail_batch(
    cases: Sequence[Dict[str, Any]],
    *,
    measure_timing: bool = True,
    timing_rounds: int = 24,
    timing_warmup: int = 3,
    timeout_sec: float = 110.0,
) -> Dict[str, Any]:
    """Execute `bc7_bc5_multimode_tail.wgsl` + GPU hardware `textureLoad` on real WebGPU silicon.

    Each item in `cases` is a dict containing:
      - `name`: string identifier
      - `pages_u8` (`(4, 144, 144, 9)` `uint8`) OR `pages_f32` (`(4, 144, 144, 9)` `float32` `[0,1]`)
        (optional when `skip_tail_encode=True`)
      - `reference_bc_blocks`: optional list of `248,832`-byte BC7/BC5 buffers (`bytes` or `ndarray`)
        also uploaded to GPU `bc7-rgba-unorm`/`bc5-rg-unorm` textures for hardware `textureLoad` readback
      - `skip_tail_encode`: bool (default `False`)

    Returns dict with `adapter`, `tail_sha256`, `timing`, and decoded `items`.
    """
    tail_wgsl = load_sealed_bc_tail_wgsl()
    runner_mjs = paths.PROBES_DIR / "run_webgpu_bc_probe.mjs"
    harness_js = paths.PROBES_DIR / "bc_roundtrip_harness.js"
    if not runner_mjs.is_file() or not harness_js.is_file():
        raise FileNotFoundError(f"Missing WebGPU probe scripts under {paths.PROBES_DIR}")

    paths.ensure_artifacts_dirs()
    serialized_inputs: List[Dict[str, Any]] = []
    for item in cases:
        entry: Dict[str, Any] = {"name": str(item.get("name", "case"))}
        skip_enc = bool(item.get("skip_tail_encode", False))
        entry["skip_tail_encode"] = skip_enc
        if not skip_enc:
            if "pages_f32" in item and item["pages_f32"] is not None:
                pf = np.ascontiguousarray(item["pages_f32"], dtype="<f4")
                if pf.shape != (4, 144, 144, 9):
                    raise ValueError(f"Expected pages_f32 shape (4, 144, 144, 9), got {pf.shape}")
                entry["raw_f32"] = base64.b64encode(pf.tobytes()).decode("ascii")
            elif "pages_u8" in item and item["pages_u8"] is not None:
                pu = np.ascontiguousarray(item["pages_u8"], dtype=np.uint8)
                if pu.shape != (4, 144, 144, 9):
                    raise ValueError(f"Expected pages_u8 shape (4, 144, 144, 9), got {pu.shape}")
                entry["raw"] = base64.b64encode(pu.tobytes()).decode("ascii")
            else:
                raise ValueError(f"Case {entry['name']!r} requires `pages_u8` or `pages_f32`")

        refs_b64: List[str] = []
        for ref_blk in item.get("reference_bc_blocks", []) or []:
            rb = bytes(ref_blk) if isinstance(ref_blk, (bytes, bytearray, memoryview)) else np.ascontiguousarray(ref_blk, dtype=np.uint8).tobytes()
            if len(rb) != RAW_MACRO288_BC_BYTES:
                raise ValueError(f"Reference BC payload must be {RAW_MACRO288_BC_BYTES} B, got {len(rb)}")
            refs_b64.append(base64.b64encode(rb).decode("ascii"))
        entry["references"] = refs_b64
        serialized_inputs.append(entry)

    job_dir = Path(tempfile.mkdtemp(dir=paths.TMP_GPU_PROBES_DIR, prefix="webgpu_bc_"))
    try:
        req_json = {
            "tail": tail_wgsl,
            "measure_timing": bool(measure_timing),
            "timing_rounds": int(timing_rounds),
            "timing_warmup": int(timing_warmup),
            "inputs": serialized_inputs,
        }
        (job_dir / "inputs.json").write_bytes(json.dumps(req_json).encode("utf-8"))
        with gpu_lock():
            subprocess.run(
                ["node", str(runner_mjs), str(job_dir)],
                cwd=str(paths.REPO_ROOT),
                timeout=timeout_sec,
                check=True,
                capture_output=True,
                text=True,
            )
        raw_out = json.loads((job_dir / "output.json").read_text("utf-8"))
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)

    parsed_items: List[Dict[str, Any]] = []
    for res in raw_out["results"]:
        blk_arr = (
            np.frombuffer(base64.b64decode(res["blocks"]), dtype=np.uint8).reshape(BC_PAGES_SHAPE).copy()
            if res.get("blocks")
            else None
        )
        dec_list = [
            np.frombuffer(base64.b64decode(b64), dtype="<f4").reshape(4, 144, 144, 9).copy()
            for b64 in res.get("decoded", [])
        ]
        parsed_items.append(
            {
                "name": res.get("name"),
                "blocks": blk_arr,
                "hw_decoded": dec_list[0] if dec_list else None,
                "all_hw_decoded": dec_list,
            }
        )

    return {
        "adapter": raw_out["adapter"],
        "tail_sha256": EXPECTED_BC_TAIL_WGSL_SHA256,
        "runner_sha256": hashlib.sha256(runner_mjs.read_bytes()).hexdigest(),
        "harness_sha256": hashlib.sha256(harness_js.read_bytes()).hexdigest(),
        "timing": raw_out["timing"],
        "items": parsed_items,
    }
