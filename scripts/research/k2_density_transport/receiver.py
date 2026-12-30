"""DT1 research packet receiver. Generic Python reference, charged verbatim."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1')
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zlib

import cv2
import numpy as np
import zstandard as zstd
from PIL import Image
from scipy.stats import rv_histogram

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
SIZE = 4096
PAGE = 256
PITCH = 16
GRID = PAGE // PITCH
HEADER = struct.Struct('<8s7I')
MAGIC = b'OEGDTR01'
CENTERS = np.arange(PAGE) + 0.5
EDGES = np.arange(GRID + 1) * PITCH
KNOTS = EDGES[:-1] + PITCH / 2


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(blob):
    magic, mid, mode, *lengths = HEADER.unpack_from(blob)
    require(magic == MAGIC and mode in (0, 1), 'bad tag')
    require(len(blob) == HEADER.size + sum(lengths) + 4, 'lengths')
    require(zlib.crc32(blob[:-4]) == struct.unpack_from('<I', blob, len(blob)-4)[0], 'CRC')
    parts = []
    offset = HEADER.size
    for length in lengths:
        parts.append(blob[offset:offset+length])
        offset += length
    code, coarse, mass, x, y = parts
    require(code == Path(__file__).read_bytes(), 'decoder SHA mismatch')
    require(bool(mode) == bool(mass), 'missing or unexpected mass')
    return mid, coarse, mass, (x, y)


def anchor(data):
    raw = zstd.ZstdDecompressor().decompress(data, max_output_size=8192)
    require(len(raw) == 8192, 'anchor size')
    base = np.frombuffer(raw, 'i1').reshape(64, 64, 2).astype('f4') / 127
    return cv2.resize(base, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def masses(data):
    n = (SIZE // PITCH) ** 2
    raw = zstd.ZstdDecompressor().decompress(data, max_output_size=n//2)
    require(len(raw) == n//2, 'map size')
    packed = np.frombuffer(raw, 'u1')
    q = np.stack([packed & 15, packed >> 4], axis=-1)
    return q.reshape(SIZE//PITCH, SIZE//PITCH).astype('f8') + 1


def cdf(weights):
    return PAGE * rv_histogram((weights, EDGES), density=False).cdf(EDGES)


def coordinates(mass, inverse):
    # Monotone linear blend in source y. X CDF knot vectors stay monotone.
    v = cdf(mass.sum(axis=1))
    x_knots = np.array([cdf(row) for row in mass])
    y = np.interp(CENTERS, v, EDGES) if inverse else np.interp(CENTERS, EDGES, v)
    y_source = y if inverse else CENTERS
    row = np.interp(y_source, KNOTS, np.arange(GRID))
    lo = row.astype('i4')
    hi = np.minimum(lo+1, GRID-1)
    f = (row-lo)[:, None]
    mixed = (1-f)*x_knots[lo] + f*x_knots[hi]
    x = np.empty((PAGE, PAGE), 'f4')
    for i, knots in enumerate(mixed):
        x[i] = np.interp(CENTERS, knots, EDGES) if inverse else np.interp(CENTERS, EDGES, knots)
    return x - 0.5, np.broadcast_to((y-0.5).astype('f4')[:, None], x.shape).copy()


def transport(field, data, inverse=False):
    if not data:
        return field
    weights = masses(data)
    out = np.empty_like(field)
    for j in range(0, SIZE, PAGE):
        for i in range(0, SIZE, PAGE):
            cell = weights[j//PITCH:j//PITCH+GRID, i//PITCH:i//PITCH+GRID]
            x, y = coordinates(cell, inverse)
            at = np.s_[j:j+PAGE, i:i+PAGE]
            out[at] = cv2.remap(field[at], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def decode(blob):
    mid, coarse, mass, streams = unpack(blob)
    planes = []
    for data in streams:
        with Image.open(io.BytesIO(data), formats=['JPEG2000']) as image:
            require(image.size == (SIZE, SIZE) and image.mode == 'I;16', 'wrong native plane')
            planes.append(np.asarray(image, dtype='f4') - 32768)
    xy = transport(np.stack(planes, axis=-1), mass) / 8191 + anchor(coarse)
    xy /= np.maximum(np.sqrt(np.sum(xy*xy, axis=-1, keepdims=True)), 1)
    require(np.isfinite(xy).all(), 'nonfinite')
    return mid, xy


if __name__ == '__main__':
    packet = Path(sys.argv[1]).read_bytes()
    material, recovered = decode(packet)
    print(json.dumps(dict(material=material, packet=digest(packet),
                          xy=digest(recovered), shape=recovered.shape)))
