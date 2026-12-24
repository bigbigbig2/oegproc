"""Zero-PyTorch Python entry points for Gate 1 native material operators."""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import struct
from functools import lru_cache

from oegproc.asset import asset_library_path

_RANS_STATE_BYTES = 4 * 4
_RANS_MAX_BYTES = 2048
_RANS_MAX_SYMBOLS = 8 * (_RANS_MAX_BYTES - _RANS_STATE_BYTES) + 32
_BAND_BYTES = 32
_BAND_LIMIT = 4
_SUPPORT_S0_MAX_BYTES = 320
_MICRO_PRIOR_V2_BYTES = 429248
_MICRO_PRIOR_V2_LATENT_BYTES = 64


class Phasor16(ct.Structure):
    _fields_ = [
        ("geometry_packed", ct.c_uint64),
        ("amplitude", ct.c_int8 * 6),
        ("group", ct.c_uint8),
        ("flags", ct.c_uint8),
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

    library.oegproc_material_noise2d.argtypes = [
        ct.c_int32,
        ct.c_int32,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        float_ptr,
    ]
    library.oegproc_material_noise2d.restype = ct.c_int32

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

    library.oegproc_rans4_encode_u2.argtypes = [byte_ptr, ct.c_int32, byte_ptr, ct.c_int32]
    library.oegproc_rans4_encode_u2.restype = ct.c_int32
    library.oegproc_rans4_decode_u2.argtypes = [byte_ptr, ct.c_int32, ct.c_int32, byte_ptr]
    library.oegproc_rans4_decode_u2.restype = ct.c_int32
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


__all__ = [
    "MicroPrior",
    "MicroPriorV2",
    "Phasor16",
    "eval_bands32",
    "eval_phasor16",
    "eval_support_s0",
    "material_noise2d",
    "rans4_decode_u2",
    "rans4_encode_u2",
]
