"""Byte-exact physical microfacet correction with bounded 16x16 state."""
import numpy as np
import zlib
import struct

HEADER = struct.Struct('<4sBB32s32s')
ENTRY = struct.Struct('<H32s')


def table(data, mid, parent, prior):
    if len(data) < HEADER.size + 4 or zlib.crc32(data[:-4]) != int.from_bytes(data[-4:], 'little'):
        raise ValueError('carrier integrity')
    tag, mode, count, model, kernel = HEADER.unpack_from(data)
    if tag != b'AC01' or prior != model.hex() or count != 2 or mode not in (0, 1, 2):
        raise ValueError('carrier layout')
    if len(data) != HEADER.size + 2*ENTRY.size + (8, 1032, 2048)[mode] + 4:
        raise ValueError('carrier payload length')
    offset = HEADER.size
    pairs = [ENTRY.unpack_from(data, offset+i*ENTRY.size) for i in range(2)]
    if pairs[0][0] >= pairs[1][0] or (mid, bytes.fromhex(parent)) not in pairs:
        raise ValueError('carrier target')
    idx = int(pairs[1][0] == mid)
    values = np.frombuffer(data, '<i2', offset=offset+2*ENTRY.size, count=(len(data)-offset-2*ENTRY.size-4)//2)
    if mode == 2:
        values = values.reshape(2, 16, 16, 2)[idx].astype(np.int32)
    else:
        avg = values[:4].reshape(2, 2)[idx].astype(np.int32)
        values = np.broadcast_to(avg, (16, 16, 2))
        if mode == 1:
            values = values + np.frombuffer(data, '<i2', count=512, offset=offset+2*ENTRY.size+8).reshape(16,16,2)
    return values.astype(np.float32)/16384


def normal_uv(base, lut, y=0, x=0):
    h, w = base.shape[:2]
    require_tile = base.dtype == np.uint8 and base.shape[2:] == (9,) and lut.shape == (16, 16, 2)
    if not require_tile:
        raise ValueError('native layout')
    xy = base[..., 3:5].astype(np.float32)/127.5-1.
    xy += lut[(np.arange(h)+y)[:, None] % 16, (np.arange(w)+x) % 16]
    xy /= np.maximum(1, np.linalg.norm(xy, axis=-1, keepdims=True))
    return xy
