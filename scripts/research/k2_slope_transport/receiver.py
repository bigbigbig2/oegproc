"""Slope transfer from an already decoded, charged page. Tables and routing arrive in the stream."""
import struct
import zlib
import cv2
import numpy as np

cv2.setNumThreads(1)
HEADER = struct.Struct('<4sHBB32s')
NODE = struct.Struct('<bfBB')
CRC = struct.Struct('<I')


def fields(tile):
    # Integer sums make page queries independent of floating point reduction order.
    a = tile[..., [3, 4, 0, 1, 2, 6]].astype(np.int32)
    sums = cv2.boxFilter(a, cv2.CV_32S, (9, 9), normalize=False)
    diff = (a * 81 - sums).astype(np.float32)
    xy = np.abs(diff[..., :2]).sum(-1)
    rgb = np.abs(diff[..., 2:5]).sum(-1)
    features = np.concatenate([a.astype(np.float32), diff, xy[..., None], rgb[..., None]], axis=-1)
    return features, sums[..., :2], diff[..., :2]


def parse(raw, material, binding):
    if len(raw) < HEADER.size + CRC.size or zlib.crc32(raw[:-4]) != CRC.unpack(raw[-4:])[0]:
        raise ValueError('damaged transport packet')
    magic, mid, count, knots, digest = HEADER.unpack_from(raw)
    if magic != b'CST1' or mid != material or binding != digest.hex() or (count, knots) not in ((15, 33), (1, 0)):
        raise ValueError('transport binding or layout')
    offset = HEADER.size + count * NODE.size
    if len(raw) != offset + 2112 + CRC.size:
        raise ValueError('table payload')
    nodes = list(NODE.iter_unpack(raw[HEADER.size:offset]))
    leaves = []
    for i, (axis, threshold, left, right) in enumerate(nodes):
        if axis == -1:
            leaves.append(i)
        elif not (0 <= axis < 14 and i < left < count and i < right < count and np.isfinite(threshold)):
            raise ValueError('non-forward node')
    if len(leaves) != (count + 1) // 2:
        raise ValueError('leaf count')
    pairs = np.frombuffer(raw, '<f2', 1056, offset).reshape(len(leaves), 2, 2, -1).astype(np.float32)
    if not np.isfinite(pairs).all() or (np.diff(pairs, axis=-1) < 0).any():
        raise ValueError('non-monotone data')
    return nodes, dict(zip(leaves, pairs, strict=True))


def route(features, nodes):
    ids = np.zeros(features.shape[:-1], np.uint8)
    for i, (axis, split, left, right) in enumerate(nodes):
        if axis >= 0:
            mask = ids == i
            ids[mask] = np.where(features[..., axis][mask] <= split, left, right)
    return ids


def restore(tile, program):
    features, low, high = fields(tile)
    nodes, tables = program
    labels = route(features, nodes)
    xy = low.astype(np.float32) / (81 * 127.5) - 1
    for leaf, axes in tables.items():
        mask = labels == leaf
        for i, (x, y) in enumerate(axes):
            # A repeated paid abscissa is assigned its rightmost quantile.
            keep = np.r_[np.diff(x) > 0, True]
            xy[..., i][mask] += np.interp(high[..., i][mask] / (81 * 127.5), x[keep], y[keep])
    xy /= np.maximum(1, np.linalg.norm(xy, axis=-1, keepdims=True))
    return xy
