"""Research-only OEGHTK01: real hierarchical token packet and bounded macro page IO.

No model or source image is involved in this module. Coarse 1024-way tokens are
10 bits each; optional fine 256-way residual tokens are 8 bits each. A fine
mask bit is paid even if no fine token is present. All bytes are counted.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import struct
import zlib

import numpy as np
import zstandard as zstd


MAGIC = b"OEGHTK01"
VERSION = 1
MACRO = 256
COARSE_STEP = 32
FINE_STEP = 16
PAGE_INPUT = 384
PAGE_OUTPUT = 288
PAGE_START = -64
PAGE_CROP = 48
MAX_DIM = 32768
COARSE_BYTES = 80
MASK_BYTES = 32
MAX_RAW = COARSE_BYTES + MASK_BYTES + 256
# Header: magic, version, flags, width, height, material base[9], constant9,
# model SHA256[32], number of macro records. Following directory and CRC.
HEADER = struct.Struct("<8sHHII9sH32sI")
ENTRY = struct.Struct("<QI")  # absolute record offset and actual stored length
CRC = struct.Struct("<I")
MODE_RAW = 0
MODE_ZSTD = 1
QP_RATES = (0,64,192)
MAX_RECORD = 1 + MAX_RAW + CRC.size
Z = zstd.ZstdCompressor(level=12)
ZD = zstd.ZstdDecompressor()


def _crc(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _model_digest(value: str | bytes) -> bytes:
    if isinstance(value, str):
        try:
            value = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("model SHA must be SHA-256 hex") from exc
    if not isinstance(value, bytes) or len(value) != 32:
        raise ValueError("model SHA must be exactly 32 bytes")
    return value


def _validate_hw(w: int, h: int) -> None:
    if not (MACRO <= w <= MAX_DIM and MACRO <= h <= MAX_DIM
            and w % MACRO == 0 and h % MACRO == 0):
        raise ValueError("dimensions must be nonzero multiples of 256, <=32768")


def _unsigned(value, shape, maximum: int, name: str) -> np.ndarray:
    v = np.asarray(value)
    if v.shape != shape or not np.issubdtype(v.dtype, np.integer):
        raise ValueError(f"{name}: expected integer array of shape {shape}")
    if np.any(v < 0) or np.any(v > maximum):
        raise ValueError(f"{name}: code outside 0..{maximum}")
    return v


def _bool(value, shape, name: str) -> np.ndarray:
    v = np.asarray(value)
    if v.shape != shape or v.dtype != np.bool_:
        raise ValueError(f"{name}: expected bool array of shape {shape}")
    return v


def _pack_coarse(a: np.ndarray) -> bytes:
    # Row-major, big-endian bits within each 10-bit source token and byte.
    shifts = np.arange(9, -1, -1, dtype=np.uint16)
    bits = ((a.astype(np.uint16).reshape(-1, 1) >> shifts) & 1)
    out = np.packbits(bits, axis=None, bitorder="big").tobytes()
    assert len(out) == COARSE_BYTES
    return out


def _unpack_coarse(b: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(b, np.uint8), bitorder="big")
    weights = (np.uint16(1) << np.arange(9, -1, -1, dtype=np.uint16))
    return (bits.reshape(64, 10).astype(np.uint16) @ weights).reshape(8, 8)


def _make_record(c: np.ndarray, f: np.ndarray, m: np.ndarray) -> tuple[bytes, int, int]:
    raw = (_pack_coarse(c)
           + np.packbits(m, axis=None, bitorder="big").tobytes()
           + f[m].astype(np.uint8).tobytes())
    expected = COARSE_BYTES + MASK_BYTES + int(m.sum())
    assert len(raw) == expected
    compressed = Z.compress(raw)
    mode, payload = ((MODE_ZSTD, compressed) if len(compressed) < len(raw)
                     else (MODE_RAW, raw))
    body = bytes((mode,)) + payload
    return body + CRC.pack(_crc(body)), mode, expected


def _decode_record(b: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (1 + CRC.size <= len(b) <= MAX_RECORD):
        raise ValueError("record length outside format bounds")
    body, crc = b[:-CRC.size], b[-CRC.size:]
    if _crc(body) != CRC.unpack(crc)[0]:
        raise ValueError("record CRC mismatch")
    mode, payload = body[0], body[1:]
    if mode == MODE_RAW:
        raw = payload
    elif mode == MODE_ZSTD:
        # Require the frame's exact bounded content size so malformed packets
        # cannot trigger unbounded allocation or silently carry a second frame.
        try:
            size = zstd.frame_content_size(payload)
            if not (COARSE_BYTES + MASK_BYTES <= size <= MAX_RAW):
                raise ValueError("Zstd frame content size outside record bounds")
            raw = ZD.decompress(payload, max_output_size=MAX_RAW,
                                allow_extra_data=False)
        except zstd.ZstdError as exc:
            raise ValueError("invalid Zstd record") from exc
    else:
        raise ValueError("unknown record storage mode")
    if not (COARSE_BYTES + MASK_BYTES <= len(raw) <= MAX_RAW):
        raise ValueError("decoded record length outside bounds")
    coarse = _unpack_coarse(raw[:COARSE_BYTES])
    p = COARSE_BYTES + MASK_BYTES
    mask = np.unpackbits(np.frombuffer(raw[COARSE_BYTES:p], np.uint8),
                         bitorder="big").reshape(16, 16).astype(bool)
    if len(raw) != p + int(mask.sum()):
        raise ValueError("fine token count disagrees with paid mask")
    fine = np.zeros((16, 16), np.uint8)
    fine[mask] = np.frombuffer(raw[p:], np.uint8)
    return coarse, fine, mask


def write_packet(path, coarse, fine, mask, base, constant, model_sha, qp_index=None) -> dict:
    """Serialize actual complete material-token carrier, not nominal code count.

    coarse: integer [H/32,W/32], 0..1023
    fine: integer [H/16,W/16], 0..255; inactive fine values are not stored
    mask: bool [H/16,W/16]; base: integer 9 codes; constant: bool[9]
    model_sha: hex SHA-256 string or 32 digest bytes
    """
    path = Path(path)
    c = np.asarray(coarse)
    if c.ndim != 2:
        raise ValueError("coarse must be a two-dimensional token array")
    h, w = c.shape[0] * COARSE_STEP, c.shape[1] * COARSE_STEP
    _validate_hw(w, h)
    c = _unsigned(c, (h // COARSE_STEP, w // COARSE_STEP), 1023, "coarse")
    f = _unsigned(fine, (h // FINE_STEP, w // FINE_STEP), 255, "fine")
    m = _bool(mask, f.shape, "mask")
    base = _unsigned(base, (9,), 255, "base").astype(np.uint8)
    constant = _bool(constant, (9,), "constant")
    digest = _model_digest(model_sha)
    cbits = sum(int(v) << i for i, v in enumerate(constant))
    nx, ny = w // MACRO, h // MACRO
    count = nx * ny
    # Flags 0 retains historic format-only stress record; actual learned materials require paid QP flag.
    if qp_index is not None and (not isinstance(qp_index,(int,np.integer)) or qp_index not in (0,1,2)):
        raise ValueError('invalid paid decoder QP')
    flags=0 if qp_index is None else (1|(int(qp_index)<<1))
    if qp_index is not None and any(int(m[y*16:y*16+16,x*16:x*16+16].sum())!=QP_RATES[qp_index] for y in range(ny) for x in range(nx)):
        raise ValueError('fine count disagrees with paid material QP')
    head = HEADER.pack(MAGIC, VERSION, flags, w, h, base.tobytes(), cbits, digest, count)
    first = HEADER.size + count * ENTRY.size + CRC.size
    directory = bytearray()
    payload_b = raw_b = active_count = mode_raw = mode_zstd = 0
    # Process one bounded macro at a time. The directory is filled as records
    # are actually written, then finalized at offset zero.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(b"\0" * first)
        for y in range(ny):
            for x in range(nx):
                cm = c[y*8:y*8+8, x*8:x*8+8]
                fm = f[y*16:y*16+16, x*16:x*16+16]
                mm = m[y*16:y*16+16, x*16:x*16+16]
                b, mode, nr = _make_record(cm, fm, mm)
                directory.extend(ENTRY.pack(file.tell(), len(b)))
                file.write(b)
                payload_b += len(b)
                raw_b += nr
                active_count += int(mm.sum())
                mode_raw += mode == MODE_RAW
                mode_zstd += mode == MODE_ZSTD
        hp = head + directory
        file.seek(0)
        file.write(hp + CRC.pack(_crc(hp)))
    size = path.stat().st_size
    if size != first + payload_b:
        raise RuntimeError("packet byte ledger does not match file size")
    with path.open("rb") as stream:
        packet_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "format": MAGIC.decode("ascii"), "version": VERSION,
        "path": str(path), "packet_sha256": packet_sha, "model_sha256": digest.hex(),
        "native_hw": [h, w], "paid_decoder_qp": qp_index, "actual_bytes": size, "actual_bpp": 8 * size / (h * w),
        "header_bytes": HEADER.size, "directory_bytes": count * ENTRY.size,
        "header_crc_bytes": CRC.size, "actual_record_bytes": payload_b,
        "record_mode_and_crc_bytes": count * (1 + CRC.size),
        "pre_storage_raw_coarse_bytes": count * COARSE_BYTES,
        "pre_storage_raw_fine_mask_bytes": count * MASK_BYTES,
        "pre_storage_raw_active_fine_bytes": active_count,
        "pre_storage_raw_payload_bytes": raw_b,
        "macro_count": count, "raw_records": mode_raw, "zstd_records": mode_zstd,
        "active_fine_count": active_count, "fine_ratio": float(m.mean()),
        "max_record_bytes": MAX_RECORD,
    }


class Packet:
    """Independent decoder-side parser. Header/index only on initialization.

    A page reads at most nine distinct macro records, by real seek/read.
    The caller decides model decoding. No source map, model, full token
    texture, or unrelated packet payload is loaded by this reader.
    """

    def __init__(self, path, expected_model_sha=None):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        with self.path.open("rb") as f:
            hp = f.read(HEADER.size)
            if len(hp) != HEADER.size:
                raise ValueError("truncated packet header")
            magic, version, flags, w, h, base, cbits, digest, count = HEADER.unpack(hp)
            if magic!=MAGIC or version!=VERSION or flags not in (0,1,3,5):
                raise ValueError("unsupported packet format/version/flags")
            _validate_hw(w, h)
            if cbits & ~0x1FF or count != (w // MACRO) * (h // MACRO):
                raise ValueError("invalid material metadata or macro count")
            idx = f.read(count * ENTRY.size)
            crc = f.read(CRC.size)
            if (len(idx) != count * ENTRY.size or len(crc) != CRC.size
                    or _crc(hp + idx) != CRC.unpack(crc)[0]):
                raise ValueError("truncated or corrupt header/directory")
        self.qp_index=None if flags==0 else flags>>1
        self.width, self.height = w, h
        self.macro_cols, self.macro_rows = w // MACRO, h // MACRO
        self.macro_count = count
        self.model_sha = digest.hex()
        self.model_sha256 = self.model_sha
        if expected_model_sha is not None and digest != _model_digest(expected_model_sha):
            raise ValueError("packet model SHA does not match expected decoder")
        self.base = np.frombuffer(base, np.uint8).copy()
        self.constant = np.asarray([(cbits >> i) & 1 for i in range(9)], dtype=bool)
        self.entries = tuple(ENTRY.iter_unpack(idx))
        self.header_bytes = HEADER.size
        self.directory_bytes = len(idx)
        self.index_read_bytes = HEADER.size + len(idx) + CRC.size
        cursor = self.index_read_bytes
        for offset, length in self.entries:
            if (offset != cursor or not (1 + CRC.size <= length <= MAX_RECORD)
                    or offset + length > self.size):
                raise ValueError("non-contiguous or out-of-bounds macro record")
            cursor += length
        if cursor != self.size:
            raise ValueError("packet contains trailing byte(s)")
        self.last_page_stats = None

    def _entry(self, mx: int, my: int):
        if not (0 <= mx < self.macro_cols and 0 <= my < self.macro_rows):
            raise ValueError("macro outside stored packet")
        return self.entries[my*self.macro_cols + mx]

    def _read(self, stream, mx: int, my: int):
        offset, length = self._entry(mx, my)
        stream.seek(offset)
        b = stream.read(length)
        if len(b) != length:
            raise ValueError("truncated macro record")
        decoded=_decode_record(b)
        if self.qp_index is not None and int(decoded[2].sum())!=QP_RATES[self.qp_index]:
            raise ValueError('record fine count disagrees with paid decoder QP')
        return decoded,length

    def read_record(self, mx: int, my: int):
        """Return independent (coarse[8,8],fine[16,16],mask[16,16]) by macro index."""
        with self.path.open("rb") as stream:
            return self._read(stream, mx, my)[0]

    def page_tokens(self, origin_x: int, origin_y: int):
        """Fetch the 384-pixel wrapped context for a 256-aligned macro origin.

        Returns coarse[12,12], fine[24,24], mask[24,24].
        Coarse/fine coordinates start at origin-64. Render 384 output pixels
        from the model and crop [48:336,48:336] for the 288-pixel page.
        Actual source bytes are measured in last_page_stats (payload plus
        separately reported one-time header/index). No inter-macro decoding
        dependency, no full packet read.
        """
        if (not isinstance(origin_x, (int, np.integer))
                or not isinstance(origin_y, (int, np.integer))
                or origin_x % MACRO or origin_y % MACRO):
            raise ValueError("page origin must be a pair of integer multiples of 256")
        sx, sy = int(origin_x) + PAGE_START, int(origin_y) + PAGE_START
        ex, ey = sx+PAGE_INPUT, sy+PAGE_INPUT
        c = np.empty((12, 12), np.uint16)
        f = np.empty((24, 24), np.uint8)
        m = np.empty((24, 24), bool)
        cache = {}
        count_bytes = 0
        ranges = []
        with self.path.open("rb") as stream:
            for my in range(sy // MACRO, (ey-1) // MACRO + 1):
                for mx in range(sx // MACRO, (ex-1) // MACRO + 1):
                    key = (mx % self.macro_cols, my % self.macro_rows)
                    if key not in cache:
                        cache[key], n = self._read(stream, *key)
                        count_bytes += n
                        off, length = self._entry(*key)
                        ranges.append({"macro_xy": list(key), "offset": off, "length": length})
                    cm, fm, mm = cache[key]
                    bx, by = mx*MACRO, my*MACRO
                    left, top = max(sx,bx), max(sy,by)
                    right, bottom = min(ex,bx+MACRO), min(ey,by+MACRO)
                    for dst, src, stride in ((c,cm,COARSE_STEP),(f,fm,FINE_STEP),(m,mm,FINE_STEP)):
                        assert all(v % stride == 0 for v in (left,top,right,bottom))
                        dst[(top-sy)//stride:(bottom-sy)//stride,
                            (left-sx)//stride:(right-sx)//stride] = src[
                                (top-by)//stride:(bottom-by)//stride,
                                (left-bx)//stride:(right-bx)//stride]
        assert len(cache) <= 9
        self.last_page_stats = {
            "origin_xy": [int(origin_x), int(origin_y)],
            "input_rect_xyxy": [sx, sy, ex, ey],
            "model_input_pixels": PAGE_INPUT, "crop_xyxy": [48,48,336,336],
            "distinct_macro_records": len(cache), "actual_record_read_bytes": count_bytes,
            "one_time_header_index_read_bytes": self.index_read_bytes,
            "actual_cold_page_read_bytes": self.index_read_bytes + count_bytes,
            "total_packet_bytes": self.size, "read_ranges": ranges,
        }
        return c, f, m
