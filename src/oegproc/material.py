"""Zero-PyTorch Python entry points for Gate 1 native material operators."""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import struct
from functools import lru_cache

import numpy as np

from oegproc.asset import asset_library_path

_RANS_STATE_BYTES = 4 * 4
_RANS_MAX_BYTES = 2048
_RANS_MAX_SYMBOLS = 8 * (_RANS_MAX_BYTES - _RANS_STATE_BYTES) + 32
_BAND_BYTES = 32
_BAND_LIMIT = 4
_SUPPORT_S0_MAX_BYTES = 320
_MICRO_PRIOR_V2_BYTES = 429248
_MICRO_PRIOR_V2_LATENT_BYTES = 64
_PHASOR16_BYTES = 16
_PHASOR16_LIMIT = 16
_SLOPE_MOMENT16_BYTES = 16
_SLOPE_MOMENT16_LIMIT = 8
_CANONICAL_EDGES_S3_BYTES = 128


class Phasor16(ct.Structure):
    _fields_ = [
        ("geometry_packed", ct.c_uint64),
        ("amplitude", ct.c_int8 * 6),
        ("group", ct.c_uint8),
        ("flags", ct.c_uint8),
    ]


class MacroblockBParamF32(ct.Structure):
    _fields_ = [
        ("origin_x", ct.c_int32),
        ("origin_y", ct.c_int32),
        ("seed", ct.c_uint32),
        ("rough_bin", ct.c_int32),
        ("is_dielectric", ct.c_int32),
        ("enable_s3_halo", ct.c_int32),
        ("material_base", ct.c_float * 9),
        ("header_dc", ct.c_float * 9),
        ("header_bilinear", (ct.c_float * 4) * 8),
        ("s0_meta", ct.c_float * 16),
        ("band_seed", ct.c_uint32 * 4),
        ("band_log_cell", ct.c_int32 * 4),
        ("band_kx_turns", ct.c_float * 4),
        ("band_ky_turns", ct.c_float * 4),
        ("band_phase_turns", ct.c_float * 4),
        ("band_warp_turns", ct.c_float * 4),
        ("band_gain", (ct.c_float * 9) * 4),
        ("phasor_oct_shift", ct.c_int32 * 16),
        ("phasor_chroma_code", ct.c_int32 * 16),
        ("phasor_quad_normal", ct.c_int32 * 16),
        ("phasor_cx_pos", ct.c_float * 16),
        ("phasor_cy_pos", ct.c_float * 16),
        ("phasor_dir_turns", ct.c_float * 16),
        ("phasor_freq0", ct.c_float * 16),
        ("phasor_phase_turns", ct.c_float * 16),
        ("phasor_radius", ct.c_float * 16),
        ("phasor_beta_perp", ct.c_float * 16),
        ("phasor_amp", (ct.c_float * 6) * 16),
        ("s2_latent", ct.c_float * 64),
        ("cond_mode", ct.c_int32 * 16),
        ("cond_seed", ct.c_int32 * 16),
        ("cond_freq", ct.c_float * 16),
        ("cond_angle_turns", ct.c_float * 16),
        ("cond_aspect", ct.c_float * 16),
        ("cond_bias", ct.c_float * 16),
        ("cond_gain", ct.c_float * 16),
        ("cond_ridge_mix", ct.c_float * 16),
        ("cond_s0_gate", ct.c_float * 16),
        ("cond_proj", (ct.c_float * 8) * 16),
        ("s2_cross_mix", (ct.c_float * 9) * 8),
        ("mom_cx_q8", ct.c_int32 * 8),
        ("mom_cy_q8", ct.c_int32 * 8),
        ("mom_region_spec", ct.c_int32 * 8),
        ("mom_weight_q8", ct.c_int32 * 8),
        ("mom_ex", ct.c_float * 8),
        ("mom_ey", ct.c_float * 8),
        ("mom_exx", ct.c_float * 8),
        ("mom_exy", ct.c_float * 8),
        ("mom_eyy", ct.c_float * 8),
        ("mom_k_rough", ct.c_float * 8),
        ("edge_seed", ct.c_uint32 * 4),
        ("edge_log_cell", ct.c_int32 * 4),
        ("edge_kx_turns", ct.c_float * 4),
        ("edge_ky_turns", ct.c_float * 4),
        ("edge_phase_turns", ct.c_float * 4),
        ("edge_warp_turns", ct.c_float * 4),
        ("edge_amp", (ct.c_float * 6) * 4),
        ("corner_seed", ct.c_uint32 * 4),
        ("corner_dir_idx", ct.c_int32 * 4),
        ("corner_freq_idx", ct.c_int32 * 4),
        ("corner_phase_turns", ct.c_float * 4),
        ("corner_warp_turns", ct.c_float * 4),
        ("corner_amp", (ct.c_float * 3) * 4),
        ("enable_s3_shared_micro", ct.c_int32),
        ("shared_micro_channel_mask", ct.c_uint32),
        ("shared_micro_latent", ct.c_int8 * 64),
    ]


@lru_cache(maxsize=1)
def _material_library() -> ct.CDLL:
    path = asset_library_path()
    if not path.is_file():
        raise RuntimeError(f"Build and install {path.name} with CMake as described in README.md")
    library = ct.CDLL(str(path))

    byte_ptr = ct.POINTER(ct.c_uint8)
    int8_ptr = ct.POINTER(ct.c_int8)
    float_ptr = ct.POINTER(ct.c_float)

    library.oegproc_eval_support_s0.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_eval_support_s0.restype = ct.c_int32

    library.oegproc_eval_support_s0_grid.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_int32,
        ct.c_int32,
        float_ptr,
    ]
    library.oegproc_eval_support_s0_grid.restype = ct.c_int32

    library.oegproc_material_noise2d.argtypes = [
        ct.c_int32,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_material_noise2d.restype = ct.c_int32

    library.oegproc_material_noise2d_grid.argtypes = [
        ct.c_int32,
        ct.c_int32,
        ct.c_float,
        float_ptr,
        ct.c_int32,
        float_ptr,
    ]
    library.oegproc_material_noise2d_grid.restype = ct.c_int32

    library.oegproc_eval_phasor16.argtypes = [
        ct.POINTER(Phasor16),
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_eval_phasor16.restype = ct.c_int32

    library.oegproc_eval_bands32.argtypes = [byte_ptr, *([ct.c_int32] * 6), float_ptr]
    library.oegproc_eval_bands32.restype = ct.c_int32

    library.oegproc_sample_micro_prior.argtypes = [
        byte_ptr, ct.c_int32, ct.c_int32, ct.c_float, float_ptr, float_ptr
    ]
    library.oegproc_sample_micro_prior.restype = ct.c_int32

    library.oegproc_validate_micro_prior_v2.argtypes = [byte_ptr, ct.c_int32]
    library.oegproc_validate_micro_prior_v2.restype = ct.c_int32

    library.oegproc_eval_micro_prior_v2.argtypes = [
        byte_ptr,
        ct.c_int32,
        int8_ptr,
        ct.c_uint32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        float_ptr,
    ]
    library.oegproc_eval_micro_prior_v2.restype = ct.c_int32

    library.oegproc_eval_micro_prior_v2_grid.argtypes = [
        byte_ptr,
        ct.c_int32,
        int8_ptr,
        ct.c_uint32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        float_ptr,
    ]
    library.oegproc_eval_micro_prior_v2_grid.restype = ct.c_int32

    library.oegproc_rans4_encode_u2.argtypes = [byte_ptr, ct.c_int32, byte_ptr, ct.c_int32]
    library.oegproc_rans4_encode_u2.restype = ct.c_int32
    library.oegproc_rans4_decode_u2.argtypes = [byte_ptr, ct.c_int32, ct.c_int32, byte_ptr]
    library.oegproc_rans4_decode_u2.restype = ct.c_int32

    library.oegproc_eval_upstream_gabor_impulse.argtypes = [
        ct.c_float,
        ct.c_float,
        float_ptr,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_eval_upstream_gabor_impulse.restype = ct.c_int32

    library.oegproc_eval_phasor16_kernel_grad.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_eval_phasor16_kernel_grad.restype = ct.c_int32

    library.oegproc_eval_phasors16.argtypes = [
        byte_ptr,
        *([ct.c_int32] * 8),
        float_ptr,
    ]
    library.oegproc_eval_phasors16.restype = ct.c_int32

    library.oegproc_eval_slope_moments16.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        float_ptr,
        float_ptr,
    ]
    library.oegproc_eval_slope_moments16.restype = ct.c_int32

    library.oegproc_canonical_edge_key.argtypes = [ct.c_int32, ct.c_int32, ct.c_int32]
    library.oegproc_canonical_edge_key.restype = ct.c_uint32

    library.oegproc_canonical_corner_key.argtypes = [ct.c_int32, ct.c_int32]
    library.oegproc_canonical_corner_key.restype = ct.c_uint32

    library.oegproc_validate_canonical_edges_s3.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
    ]
    library.oegproc_validate_canonical_edges_s3.restype = ct.c_int32

    library.oegproc_eval_canonical_halo_s3.argtypes = [
        byte_ptr,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        float_ptr,
        float_ptr,
    ]
    library.oegproc_eval_canonical_halo_s3.restype = ct.c_int32

    library.oegproc_eval_macroblock_b_f32_grid.argtypes = [
        ct.POINTER(MacroblockBParamF32),
        byte_ptr,
        ct.c_int32,
        byte_ptr,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        float_ptr,
    ]
    library.oegproc_eval_macroblock_b_f32_grid.restype = ct.c_int32
    return library


def eval_support_s0(stream: bytes, x: float, y: float) -> tuple[float, float, float]:
    """Evaluate zero-OpenCV client S0 chained quadratic curve signed distance and gradient."""
    raw = bytes(stream)
    if len(raw) > _SUPPORT_S0_MAX_BYTES:
        raise ValueError(f"S0 support stream exceeds {_SUPPORT_S0_MAX_BYTES} bytes")
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("coordinates must be finite")
    source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
    output = (ct.c_float * 3)()
    status = _material_library().oegproc_eval_support_s0(
        source, len(raw), float(x), float(y), output
    )
    if status:
        raise ValueError(f"S0 support evaluation failed with status {status}")
    return (float(output[0]), float(output[1]), float(output[2]))


def eval_support_s0_grid(
    stream: bytes,
    x0: float,
    y0: float,
    width: int,
    height: int,
    *,
    step_x: float = 1.0,
    step_y: float = 1.0,
) -> np.ndarray:
    """Evaluate zero-OpenCV client S0 signed distance and unit gradient on a (height, width, 3) float32 grid."""
    raw = bytes(stream)
    if len(raw) > _SUPPORT_S0_MAX_BYTES:
        raise ValueError(f"S0 support stream exceeds {_SUPPORT_S0_MAX_BYTES} bytes")
    if width <= 0 or height <= 0 or width > 1024 or height > 1024:
        raise ValueError("grid dimensions must lie in 1..1024")
    source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
    out = np.empty((int(height), int(width), 3), dtype=np.float32)
    status = _material_library().oegproc_eval_support_s0_grid(
        source,
        len(raw),
        float(x0),
        float(y0),
        float(step_x),
        float(step_y),
        int(width),
        int(height),
        out.ctypes.data_as(ct.POINTER(ct.c_float)),
    )
    if status:
        raise ValueError(f"S0 support grid evaluation failed with status {status}")
    return out


def material_noise2d(mode: int, seed: int, frequency: float, x: float, y: float) -> float:
    """Evaluate the fixed OpenSimplex2S or Cellular client basis."""
    if mode not in (0, 1) or not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("mode must be 0 or 1 and frequency must be finite and positive")
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("coordinates must be finite")
    out = ct.c_float()
    status = _material_library().oegproc_material_noise2d(
        int(mode), int(seed), float(frequency), float(x), float(y), ct.byref(out)
    )
    if status:
        raise ValueError(f"material noise failed with status {status}")
    return float(out.value)


def material_noise2d_grid(
    mode: int,
    seed: int,
    frequency: float,
    xy_pairs: np.ndarray,
) -> np.ndarray:
    """Evaluate FastNoiseLite OpenSimplex2S (0) or Cellular EuclideanSq (1) over (..., 2) float32 coordinates."""
    if mode not in (0, 1) or not math.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("mode must be 0 or 1 and frequency must be finite and positive")
    xy = np.ascontiguousarray(xy_pairs, dtype=np.float32)
    if xy.ndim < 1 or xy.shape[-1] != 2:
        raise ValueError("xy_pairs must have trailing dimension 2")
    lead_shape = xy.shape[:-1]
    count = int(xy.size // 2)
    out = np.empty((count,), dtype=np.float32)
    status = _material_library().oegproc_material_noise2d_grid(
        int(mode),
        int(seed),
        float(frequency),
        xy.ctypes.data_as(ct.POINTER(ct.c_float)),
        count,
        out.ctypes.data_as(ct.POINTER(ct.c_float)),
    )
    if status:
        raise ValueError(f"material noise grid failed with status {status}")
    return out.reshape(lead_shape)


def eval_phasor16(record: Phasor16, x: float, y: float) -> float:
    """Evaluate one fixed-support 16-byte phasor record."""
    if not isinstance(record, Phasor16):
        raise TypeError("record must be a Phasor16 instance")
    out = ct.c_float()
    status = _material_library().oegproc_eval_phasor16(
        ct.byref(record), float(x), float(y), ct.byref(out)
    )
    if status:
        raise ValueError(f"phasor evaluation failed with status {status}")
    return float(out.value)


def rans4_encode_u2(symbols: bytes) -> bytes:
    """Encode a byte string containing only symbols 0..3 with four rANS lanes."""
    raw = bytes(symbols)
    if not raw or len(raw) > _RANS_MAX_SYMBOLS or len(raw) % 4 or any(symbol > 3 for symbol in raw):
        raise ValueError(f"symbol count must be a multiple of four in 4..{_RANS_MAX_SYMBOLS}, with symbols in 0..3")
    source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw)
    output = (ct.c_uint8 * min(len(raw) + _RANS_STATE_BYTES, _RANS_MAX_BYTES))()
    size = _material_library().oegproc_rans4_encode_u2(source, len(raw), output, len(output))
    if size < 0:
        raise ValueError(f"rANS encode failed with status {size}")
    return bytes(output[:size])


def rans4_decode_u2(payload: bytes, count: int) -> bytes:
    """Decode a fixed four-lane rANS stream and require the exact output count."""
    raw = bytes(payload)
    if not _RANS_STATE_BYTES <= len(raw) <= _RANS_MAX_BYTES or not 0 < count <= _RANS_MAX_SYMBOLS or count % 4:
        raise ValueError("rANS payload length or symbol count is outside the local stream bounds")
    source = (ct.c_uint8 * len(raw)).from_buffer_copy(raw)
    output = (ct.c_uint8 * count)()
    status = _material_library().oegproc_rans4_decode_u2(source, len(raw), int(count), output)
    if status < 0:
        raise ValueError(f"rANS decode failed with status {status}")
    return bytes(output)


def eval_bands32(
    records: bytes, origin: tuple[int, int], local: tuple[int, int]
) -> tuple[float, ...]:
    """Return nine signed contributions from up to four little-endian band records."""
    packed = bytes(records)
    count, remainder = divmod(len(packed), _BAND_BYTES)
    if remainder or count > _BAND_LIMIT:
        raise ValueError("expected up to four complete 32-byte band records")
    coordinates = (*origin, *local)
    if len(origin) != 2 or len(local) != 2 or any(
        not isinstance(value, int) or not -(1 << 31) <= value < (1 << 31) for value in coordinates
    ):
        raise ValueError("origin and local coordinates must be two signed 32-bit integers each")
    source = (ct.c_uint8 * len(packed)).from_buffer_copy(packed)
    output = (ct.c_float * 9)()
    status = _material_library().oegproc_eval_bands32(
        source, len(packed), count, *coordinates, output
    )
    if status:
        raise ValueError(f"band evaluation failed with status {status}")
    return tuple(output)


class MicroPrior:
    """Verified shared MatSynth v1 (1,432 B) microstructure coefficient prior baseline."""

    def __init__(self, bundle: bytes):
        payload = bytes(bundle)
        if (len(payload) != 1432 or struct.unpack_from("<8sIII", payload) != (b"OEGPRIOR", 0x00040000, 1432, 1) or
                hashlib.sha256(payload[64:]).digest() != payload[32:64]):
            raise ValueError("invalid micro prior bundle or payload SHA-256")
        self._bundle = (ct.c_uint8 * len(payload)).from_buffer_copy(payload)

    def sample(
        self, bin_index: int, uniform_draw: float, standard_normal: tuple[float, ...]
    ) -> tuple[float, ...]:
        if not isinstance(bin_index, int) or not 0 <= bin_index < 6 or len(standard_normal) != 7:
            raise ValueError("expected a bin index in 0..5 and seven standard normal draws")
        source = (ct.c_float * 7)(*standard_normal)
        output = (ct.c_float * 7)()
        status = _material_library().oegproc_sample_micro_prior(
            self._bundle, len(self._bundle), bin_index, uniform_draw, source, output
        )
        if status:
            raise ValueError(f"micro prior sampling failed with status {status}")
        return tuple(output)


class MicroPriorV2:
    """Verified shared MatSynth v2 (429,248 B) directional multi-scale S2 prior coupled to 64 B latent."""

    def __init__(self, bundle: bytes):
        payload = bytes(bundle)
        if (
            len(payload) != _MICRO_PRIOR_V2_BYTES
            or struct.unpack_from("<8sIIIIII", payload) != (b"OEGPRIOR", 0x00040000, _MICRO_PRIOR_V2_BYTES, 2, 32, 3, 21)
            or hashlib.sha256(payload[64:]).digest() != payload[32:64]
        ):
            raise ValueError("invalid micro prior v2 bundle or payload SHA-256")
        self._raw = payload
        self._bundle = (ct.c_uint8 * len(payload)).from_buffer_copy(payload)
        status = _material_library().oegproc_validate_micro_prior_v2(self._bundle, len(payload))
        if status:
            raise ValueError(f"micro prior v2 native structural validation failed with status {status}")

    @property
    def payload_bytes(self) -> bytes:
        return self._raw[64:]

    @property
    def bundle_bytes(self) -> bytes:
        """Read-only verified bundle, including its header."""
        return self._raw

    def hard_sampling_tables_f32(self, latent: np.ndarray, rough_bin: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact native CDF and 32x3 GSM hard thresholds for offline STE."""
        z = np.ascontiguousarray(latent,dtype=np.float32)
        if z.shape != (64,) or rough_bin not in (0,1):
            raise ValueError("expected a 64-value latent and valid roughness bin")
        cdf = np.empty((32,),dtype=np.float32)
        w0 = np.empty((32,3),dtype=np.float32)
        f = _material_library().oegproc_micro_prior_v2_hard_tables_f32
        fp = ct.POINTER(ct.c_float)
        f.argtypes = [ct.POINTER(ct.c_uint8),ct.c_int32,fp,ct.c_int32,fp,fp]
        f.restype = ct.c_int32
        status = f(self._bundle,len(self._bundle),z.ctypes.data_as(fp),int(rough_bin),
                   cdf.ctypes.data_as(fp),w0.ctypes.data_as(fp))
        if status:
            raise ValueError(f"native prior hard-table evaluation failed with status {status}")
        return cdf,w0

    def eval(
        self,
        latent_i8: bytes | tuple[int, ...] | list[int],
        seed: int,
        rough_bin: int,
        origin: tuple[int, int],
        local: tuple[int, int],
    ) -> tuple[float, ...]:
        if isinstance(latent_i8, (bytes, bytearray, memoryview)):
            raw_lat = bytes(latent_i8)
            if len(raw_lat) != _MICRO_PRIOR_V2_LATENT_BYTES:
                raise ValueError("latent_i8 bytes must have length 64")
            lat_vals = struct.unpack("<64b", raw_lat)
        else:
            if len(latent_i8) != _MICRO_PRIOR_V2_LATENT_BYTES or any(not -128 <= int(v) <= 127 for v in latent_i8):
                raise ValueError("latent_i8 sequence must contain 64 signed 8-bit integers")
            lat_vals = tuple(int(v) for v in latent_i8)

        if rough_bin not in (0, 1) or not 0 <= int(seed) <= 0xFFFFFFFF:
            raise ValueError("rough_bin must be 0 or 1 and seed must be uint32")
        if len(origin) != 2 or len(local) != 2:
            raise ValueError("origin and local must be 2-tuples of signed integers")

        lat_buf = (ct.c_int8 * _MICRO_PRIOR_V2_LATENT_BYTES)(*lat_vals)
        output = (ct.c_float * 9)()
        status = _material_library().oegproc_eval_micro_prior_v2(
            self._bundle,
            len(self._bundle),
            lat_buf,
            int(seed),
            int(rough_bin),
            int(origin[0]),
            int(origin[1]),
            int(local[0]),
            int(local[1]),
            output,
        )
        if status:
            raise ValueError(f"micro prior v2 evaluation failed with status {status}")
        return tuple(float(v) for v in output)

    def eval_grid(
        self,
        latent_i8: bytes | tuple[int, ...] | list[int],
        seed: int,
        rough_bin: int,
        origin: tuple[int, int],
        *,
        local0: tuple[int, int] = (-16, -16),
        width: int = 288,
        height: int = 288,
    ) -> np.ndarray:
        """Evaluate MicroPriorV2 over a (height, width, 9) float32 macroblock sheet."""
        if isinstance(latent_i8, (bytes, bytearray, memoryview)):
            raw_lat = bytes(latent_i8)
            if len(raw_lat) != _MICRO_PRIOR_V2_LATENT_BYTES:
                raise ValueError("latent_i8 bytes must have length 64")
            lat_vals = struct.unpack("<64b", raw_lat)
        else:
            if len(latent_i8) != _MICRO_PRIOR_V2_LATENT_BYTES or any(not -128 <= int(v) <= 127 for v in latent_i8):
                raise ValueError("latent_i8 sequence must contain 64 signed 8-bit integers")
            lat_vals = tuple(int(v) for v in latent_i8)

        if rough_bin not in (0, 1) or not 0 <= int(seed) <= 0xFFFFFFFF:
            raise ValueError("rough_bin must be 0 or 1 and seed must be uint32")
        lat_buf = (ct.c_int8 * _MICRO_PRIOR_V2_LATENT_BYTES)(*lat_vals)
        out = np.empty((int(height), int(width), 9), dtype=np.float32)
        status = _material_library().oegproc_eval_micro_prior_v2_grid(
            self._bundle,
            len(self._bundle),
            lat_buf,
            int(seed),
            int(rough_bin),
            int(origin[0]),
            int(origin[1]),
            int(local0[0]),
            int(local0[1]),
            int(width),
            int(height),
            out.ctypes.data_as(ct.POINTER(ct.c_float)),
        )
        if status:
            raise ValueError(f"micro prior v2 grid evaluation failed with status {status}")
        return out


def eval_upstream_gabor_impulse(
    a_bandwidth: float,
    filter_sigma: float,
    jacob_col_major: tuple[float, float, float, float] | None,
    base_freq: float,
    mfreq: float,
    orientation_rad: float,
    phase_turns: float,
    delta_x: float,
    delta_y: float,
) -> float:
    """Evaluate upstream MIT webgl-gabor-noise single-impulse kernel (with optional 2x2 Jacobian prefiltering)."""
    j_buf = None
    if jacob_col_major is not None:
        if len(jacob_col_major) != 4:
            raise ValueError("jacob_col_major must have 4 floats in column-major order")
        j_buf = (ct.c_float * 4)(*(float(v) for v in jacob_col_major))
    out = ct.c_float()
    status = _material_library().oegproc_eval_upstream_gabor_impulse(
        float(a_bandwidth),
        float(filter_sigma),
        j_buf,
        float(base_freq),
        float(mfreq),
        float(orientation_rad),
        float(phase_turns),
        float(delta_x),
        float(delta_y),
        ct.byref(out),
    )
    if status:
        raise ValueError(f"upstream gabor impulse evaluation failed with status {status}")
    return float(out.value)


def pack_phasor16_record(
    cx_rel: float,
    cy_rel: float,
    direction_rad: float,
    base_freq: float,
    phase_rad: float,
    radius_px: float,
    amplitudes: tuple[int, int, int, int, int, int],
    *,
    oct_shift: int = 0,
    aniso_code: int = 0,
    chroma_code: int = 0,
    quadrature_normal: bool = False,
) -> bytes:
    """Pack one 16-byte S1 local Gabor/phasor record in little-endian layout."""
    if len(amplitudes) != 6 or any(not -127 <= int(a) <= 127 for a in amplitudes):
        raise ValueError("amplitudes must be 6 signed integers in [-127, 127]")
    if not (0 <= oct_shift <= 3 and 0 <= aniso_code <= 7 and 0 <= chroma_code <= 7):
        raise ValueError("oct_shift (0..3), aniso_code (0..7) or chroma_code (0..7) out of range")
    u12_cx = max(0, min(4095, round(((float(cx_rel) + 16.0) / 320.0) * 4095.0)))
    u12_cy = max(0, min(4095, round(((float(cy_rel) + 16.0) / 320.0) * 4095.0)))
    two_pi = 2.0 * math.pi
    u10_dir = max(0, min(1023, round(((float(direction_rad) % two_pi) / two_pi) * 1023.0)))
    u10_freq = max(0, min(1023, round(((float(base_freq) - 0.25) / 7.75) * 1023.0)))
    u10_phase = max(0, min(1023, round(((float(phase_rad) % two_pi) / two_pi) * 1023.0)))
    u10_rad = max(0, min(1023, round(((float(radius_px) - 1.0) / 7.0) * 1023.0)))
    geom = (
        u12_cx
        | (u12_cy << 12)
        | (u10_dir << 24)
        | (u10_freq << 34)
        | (u10_phase << 44)
        | (u10_rad << 54)
    )
    group = (oct_shift & 3) | ((aniso_code & 7) << 2) | ((chroma_code & 7) << 5)
    flags = 1 if quadrature_normal else 0
    return struct.pack("<Q6bBB", geom, *(int(a) for a in amplitudes), group, flags)


def eval_phasor16_kernel_grad(
    record16: bytes,
    anchor: tuple[int, int],
    global_xy: tuple[int, int],
    subpixel: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float, float]:
    """Return (value, dvalue/dx, dvalue/dy) for one 16-byte S1 local Gabor/phasor record."""
    raw = bytes(record16)
    if len(raw) != _PHASOR16_BYTES:
        raise ValueError("expected a single 16-byte phasor record")
    src = (ct.c_uint8 * _PHASOR16_BYTES).from_buffer_copy(raw)
    out = (ct.c_float * 3)()
    status = _material_library().oegproc_eval_phasor16_kernel_grad(
        src,
        int(anchor[0]),
        int(anchor[1]),
        int(global_xy[0]),
        int(global_xy[1]),
        float(subpixel[0]),
        float(subpixel[1]),
        out,
    )
    if status:
        raise ValueError(f"phasor16 kernel grad failed with status {status}")
    return (float(out[0]), float(out[1]), float(out[2]))


def eval_phasors16(
    records: bytes,
    anchor: tuple[int, int],
    origin: tuple[int, int],
    local: tuple[int, int],
) -> tuple[float, ...]:
    """Evaluate up to 16 local 16-byte S1 Gabor/phasor records across 9 material channels."""
    raw = bytes(records)
    count, rem = divmod(len(raw), _PHASOR16_BYTES)
    if rem or count > _PHASOR16_LIMIT:
        raise ValueError("expected 0..16 complete 16-byte phasor records")
    src = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
    out = (ct.c_float * 9)()
    status = _material_library().oegproc_eval_phasors16(
        src,
        len(raw),
        count,
        int(anchor[0]),
        int(anchor[1]),
        int(origin[0]),
        int(origin[1]),
        int(local[0]),
        int(local[1]),
        out,
    )
    if status:
        raise ValueError(f"phasors16 evaluation failed with status {status}")
    return tuple(float(v) for v in out)


def pack_slope_moment16_record(
    ex: float,
    ey: float,
    exx: float,
    exy: float,
    eyy: float,
    *,
    cx_q8: int = 128,
    cy_q8: int = 128,
    region_spec: int = 0,
    rough_coupling_q8: int = 255,
    weight_q8: int = 255,
    flags: int = 0,
) -> bytes:
    """Pack one 16-byte S3 raw slope-moment record (E[sx], E[sy], E[sx^2], E[sx sy], E[sy^2])."""
    ex_i = max(-32767, min(32767, round(float(ex) * 4096.0)))
    ey_i = max(-32767, min(32767, round(float(ey) * 4096.0)))
    exx_u = max(0, min(65535, round(float(exx) * 1024.0)))
    exy_i = max(-32767, min(32767, round(float(exy) * 1024.0)))
    eyy_u = max(0, min(65535, round(float(eyy) * 1024.0)))
    return struct.pack(
        "<hhHhHBBBBBB",
        ex_i,
        ey_i,
        exx_u,
        exy_i,
        eyy_u,
        int(cx_q8) & 0xFF,
        int(cy_q8) & 0xFF,
        int(region_spec) & 0xFF,
        int(rough_coupling_q8) & 0xFF,
        int(weight_q8) & 0xFF,
        int(flags) & 0xFF,
    )


def eval_slope_moments16(
    records: bytes,
    local_xy: tuple[float, float],
    s0_sdf: float,
    base_roughness: float,
    frame_2x2: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
) -> tuple[float, float, float, float, float]:
    """Evaluate S3 raw slope moments -> (mean_sx, mean_sy, cov_xx, cov_xy, cov_yy) in target O(2) frame."""
    raw = bytes(records)
    count, rem = divmod(len(raw), _SLOPE_MOMENT16_BYTES)
    if rem or count > _SLOPE_MOMENT16_LIMIT:
        raise ValueError("expected 0..8 complete 16-byte slope-moment records")
    if len(frame_2x2) != 4:
        raise ValueError("frame_2x2 must contain 4 floats (q00, q01, q10, q11)")
    src = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
    q_buf = (ct.c_float * 4)(*(float(v) for v in frame_2x2))
    out = (ct.c_float * 5)()
    status = _material_library().oegproc_eval_slope_moments16(
        src,
        len(raw),
        count,
        float(local_xy[0]),
        float(local_xy[1]),
        float(s0_sdf),
        float(base_roughness),
        q_buf,
        out,
    )
    if status:
        raise ValueError(f"slope moments evaluation failed with status {status}")
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]), float(out[4]))


def canonical_edge_key(orient: int, edge_x: int, edge_y: int) -> int:
    """Return deterministic uint32 S3 canonical edge key."""
    return int(_material_library().oegproc_canonical_edge_key(int(orient), int(edge_x), int(edge_y)))


def canonical_corner_key(corner_x: int, corner_y: int) -> int:
    """Return deterministic uint32 S3 canonical corner key."""
    return int(_material_library().oegproc_canonical_corner_key(int(corner_x), int(corner_y)))


def _pack_nibble_pair(low_s4: int, high_s4: int) -> int:
    if not (-7 <= int(low_s4) <= 7 and -7 <= int(high_s4) <= 7):
        raise ValueError("4-bit signed nibble fields must lie in [-7, 7]")
    lo = int(low_s4) & 0xF
    hi = int(high_s4) & 0xF
    return lo | (hi << 4)


def pack_canonical_corner8(
    corner_x: int,
    corner_y: int,
    *,
    dir_idx: int = 0,
    freq_idx: int = 0,
    phase_idx: int = 0,
    warp_idx: int = 0,
    luma_i8: int = 0,
    pbr_s4: int = 0,
    metal_s4: int = 0,
) -> bytes:
    """Pack one 8-byte canonical corner endpoint record anchored at global (corner_x, corner_y)."""
    if not -127 <= int(luma_i8) <= 127:
        raise ValueError("luma_i8 must lie in [-127, 127]")
    key = canonical_corner_key(corner_x, corner_y)
    b4 = (int(dir_idx) & 0xF) | ((int(freq_idx) & 0xF) << 4)
    b5 = (int(phase_idx) & 0xF) | ((int(warp_idx) & 0xF) << 4)
    b7 = _pack_nibble_pair(pbr_s4, metal_s4)
    return struct.pack("<IBBbB", key, b4, b5, int(luma_i8), b7)


def pack_canonical_edge32(
    orient: int,
    edge_x: int,
    edge_y: int,
    corner0_8b: bytes,
    corner1_8b: bytes,
    *,
    kx_i16: int = 0,
    ky_i16: int = 0,
    phase_u16: int = 0,
    log_cell: int = 5,
    warp_u8: int = 0,
    luma_i8: int = 0,
    normal_i8: int = 0,
    ao_s4: int = 0,
    rough_s4: int = 0,
    metal_s4: int = 0,
    aux_s4: int = 0,
) -> bytes:
    """Pack one 32-byte canonical edge record (16 B edge interior + 2 x 8 B endpoint corners)."""
    c0, c1 = bytes(corner0_8b), bytes(corner1_8b)
    if len(c0) != 8 or len(c1) != 8:
        raise ValueError("corner0_8b and corner1_8b must each be 8 bytes")
    if abs(int(kx_i16)) > 16384 or abs(int(ky_i16)) > 16384 or not 4 <= int(log_cell) <= 8:
        raise ValueError("wavevector or log_cell outside Nyquist-safe bounds")
    if not (-127 <= int(luma_i8) <= 127 and -127 <= int(normal_i8) <= 127):
        raise ValueError("luma_i8 and normal_i8 must lie in [-127, 127]")
    key = canonical_edge_key(orient, edge_x, edge_y)
    head16 = struct.pack(
        "<IhhHBBbbBB",
        key,
        int(kx_i16),
        int(ky_i16),
        int(phase_u16) & 0xFFFF,
        int(log_cell),
        int(warp_u8) & 0xFF,
        int(luma_i8),
        int(normal_i8),
        _pack_nibble_pair(ao_s4, rough_s4),
        _pack_nibble_pair(metal_s4, aux_s4),
    )
    return head16 + c0 + c1


def validate_canonical_edges_s3(edges128: bytes, origin: tuple[int, int]) -> None:
    """Validate 4x32 B (West, East, North, South) S3 canonical edge block."""
    raw = bytes(edges128)
    if len(raw) != _CANONICAL_EDGES_S3_BYTES:
        raise ValueError("expected 128-byte S3 canonical edge block")
    src = (ct.c_uint8 * _CANONICAL_EDGES_S3_BYTES).from_buffer_copy(raw)
    status = _material_library().oegproc_validate_canonical_edges_s3(
        src, len(raw), int(origin[0]), int(origin[1])
    )
    if status:
        raise ValueError(f"S3 canonical edge validation failed with status {status}")


def eval_canonical_halo_s3(
    edges128: bytes,
    origin: tuple[int, int],
    local: tuple[int, int],
    interior_channels: tuple[float, ...] | list[float],
) -> tuple[float, ...]:
    """Evaluate 9-channel S3 32 px shared Halo & outside-Halo C1 transition collar."""
    raw = bytes(edges128)
    if len(raw) != _CANONICAL_EDGES_S3_BYTES:
        raise ValueError("expected 128-byte S3 canonical edge block")
    if len(interior_channels) != 9:
        raise ValueError("interior_channels must have 9 floats")
    src = (ct.c_uint8 * _CANONICAL_EDGES_S3_BYTES).from_buffer_copy(raw)
    in_buf = (ct.c_float * 9)(*(float(v) for v in interior_channels))
    out_buf = (ct.c_float * 9)()
    status = _material_library().oegproc_eval_canonical_halo_s3(
        src,
        len(raw),
        int(origin[0]),
        int(origin[1]),
        int(local[0]),
        int(local[1]),
        in_buf,
        out_buf,
    )
    if status:
        raise ValueError(f"S3 canonical halo evaluation failed with status {status}")
    return tuple(float(v) for v in out_buf)


def eval_macroblock_b_shared_s3_f32_grid(
    param: MacroblockBParamF32, prior_detail: np.ndarray, *, local0: tuple[int,int] = (-16,-16)
) -> np.ndarray:
    """Offline bridge to the identical native shared S3 kernel used in Group B.

    Input detail must be generated by the frozen native prior (not source
    pixels). The production full macroblock API computes prior detail itself.
    """
    if not isinstance(param, MacroblockBParamF32):
        raise TypeError("param must be MacroblockBParamF32")
    detail = np.ascontiguousarray(prior_detail, dtype=np.float32)
    if detail.ndim != 3 or detail.shape[-1] != 9 or not (1 <= detail.shape[0] <= 288 and 1 <= detail.shape[1] <= 288):
        raise ValueError("expected a native prior grid HxWx9 within 288x288")
    out = np.empty_like(detail)
    library = _material_library()
    version = library.oegproc_macroblock_b_units_version
    version.argtypes = []
    version.restype = ct.c_uint32
    if version() != 5:
        raise RuntimeError("Rebuild/install Group B ABI v5")
    evaluate = library.oegproc_eval_macroblock_b_shared_s3_f32_grid
    float_ptr = ct.POINTER(ct.c_float)
    evaluate.argtypes = [ct.POINTER(MacroblockBParamF32), float_ptr,
                         ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32, float_ptr]
    evaluate.restype = ct.c_int32
    status = evaluate(ct.byref(param), detail.ctypes.data_as(float_ptr), int(local0[0]), int(local0[1]),
                      int(detail.shape[1]), int(detail.shape[0]), out.ctypes.data_as(float_ptr))
    if status:
        raise ValueError(f"Native shared S3 exact-forward evaluation failed with status {status}")
    return out


def eval_macroblock_b_f32_grid(
    param: MacroblockBParamF32,
    s0_stream: bytes,
    prior_v2: MicroPriorV2,
    *,
    local0: tuple[int, int] = (-16, -16),
    width: int = 288,
    height: int = 288,
) -> np.ndarray:
    """Evaluate zero-PyTorch C++20 golden reference Group B macroblock synthesizer on (height, width, 9)."""
    if not isinstance(param, MacroblockBParamF32):
        raise TypeError("param must be a MacroblockBParamF32 instance")
    raw_s0 = bytes(s0_stream)
    if len(raw_s0) > _SUPPORT_S0_MAX_BYTES:
        raise ValueError(f"S0 stream exceeds {_SUPPORT_S0_MAX_BYTES} bytes")
    s0_buf = (ct.c_uint8 * len(raw_s0)).from_buffer_copy(raw_s0) if raw_s0 else None
    out = np.empty((int(height), int(width), 9), dtype=np.float32)
    library = _material_library()
    # A stale DLL from the original Group B experiment must not silently
    # produce results with code-space micro-prior composition.
    try:
        units_version = library.oegproc_macroblock_b_units_version
    except AttributeError as exc:
        raise RuntimeError("Rebuild/install oegproc_asset: Group B physical units/layout ABI v5 required") from exc
    units_version.argtypes = []
    units_version.restype = ct.c_uint32
    if units_version() != 5:
        raise RuntimeError("Incompatible Group B physical units ABI")
    status = library.oegproc_eval_macroblock_b_f32_grid(
        ct.byref(param),
        s0_buf,
        len(raw_s0),
        prior_v2._bundle,
        len(prior_v2._bundle),
        int(local0[0]),
        int(local0[1]),
        int(width),
        int(height),
        out.ctypes.data_as(ct.POINTER(ct.c_float)),
    )
    if status:
        raise ValueError(f"C++20 golden Group B macroblock evaluation failed with status {status}")
    return out


__all__ = [
    "MacroblockBParamF32",
    "MicroPrior",
    "MicroPriorV2",
    "Phasor16",
    "canonical_corner_key",
    "canonical_edge_key",
    "eval_bands32",
    "eval_canonical_halo_s3",
    "eval_macroblock_b_f32_grid",
    "eval_phasor16",
    "eval_phasor16_kernel_grad",
    "eval_phasors16",
    "eval_slope_moments16",
    "eval_support_s0",
    "eval_support_s0_grid",
    "eval_upstream_gabor_impulse",
    "material_noise2d",
    "material_noise2d_grid",
    "pack_canonical_corner8",
    "pack_canonical_edge32",
    "pack_phasor16_record",
    "pack_slope_moment16_record",
    "rans4_decode_u2",
    "rans4_encode_u2",
    "validate_canonical_edges_s3",
]
