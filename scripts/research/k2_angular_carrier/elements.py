"""Nine sampled moments from two non-neural element grids. No historical prior."""
import sys
from pathlib import Path
import struct
import hashlib
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/research/k2_hierarchical_tokens')]
from oegproc.paths import TMP_GPU_PROBES_DIR as TMP
sys.path.insert(0, str(TMP / 'k2_scene_specialized_compiler_20261229'))
from actual_independent_entropy_supertile import GroupPacket, HEADER, CRC, ENTRY, old

cv2.setNumThreads(1)
NCOARSE = 1024 * 16
N = NCOARSE + 256 * 4
INFO = struct.Struct('<8s9f')


def check(ok, msg):
    if not ok or not __debug__:
        raise ValueError(msg)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    raw = path.read_bytes()
    check(len(raw) == INFO.size + N*9 and raw[:8] == b'AC2EM001', 'element program')
    scale = np.array(INFO.unpack_from(raw)[1:], np.float32)
    check(np.isfinite(scale).all() and (scale > 0).all(), 'moment scale')
    field = np.frombuffer(raw, np.int8, offset=INFO.size).reshape(N,9) * scale
    return np.vstack((field, np.zeros((1,9), np.float32)))


def lattice(c, f, mask):
    def address(a, step):
        h,w = a.shape
        base = a.astype(np.int32) * step**2
        ids = base[...,None] + np.arange(step*step, dtype=np.int32)
        return ids.reshape(h,w,step,step).transpose(0,2,1,3).reshape(h*step,w*step)
    ci = address(c, 4)
    fi = NCOARSE + address(f, 2)
    fi[~mask.repeat(2, 0).repeat(2, 1)] = N
    return ci, fi


def synthesize(packet, table, x, y):
    coarse, fine, active = packet.page_tokens(x, y)
    ci, fi = lattice(coarse, fine, active)
    out = np.empty((288,288,9), np.uint8)
    for k in range(9):
        if packet.constant[k]:
            out[...,k] = packet.base[k]
        else:
            samples = table[ci,k] + table[fi,k]
            full = cv2.resize(samples, (384,384), interpolation=cv2.INTER_LINEAR)
            out[...,k] = np.rint(np.clip(full[48:336,48:336]*255 + float(packet.base[k]), 0, 255))
    xy = out[...,3:5].astype(np.float32) / 127.5 - 1
    xy /= np.maximum(1., np.linalg.norm(xy, axis=-1, keepdims=True))
    out[...,3:5] = np.rint((xy+1)*127.5)
    out[...,packet.constant] = packet.base[packet.constant]
    return out


def native(packet, table):
    peak = 0
    for y in range(0, packet.height, 256):
        stripe = np.empty((256,packet.width,9), np.uint8)
        for x in range(0, packet.width, 256):
            page = synthesize(packet, table, x, y)
            stripe[:,x:x+256] = page[16:272,16:272]
            cost = packet.index_read_bytes + sum(n for off,n in packet.granges.values())
            peak = max(peak,cost)
        yield y, stripe, peak
