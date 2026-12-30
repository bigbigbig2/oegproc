"""DT1 fixed full native normal transport capacity experiment, CPU-only."""
from pathlib import Path
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import zlib

import receiver as rx
import cv2
import numpy as np
import PIL
from PIL import Image, features
import scipy
import zstandard as zstd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / 'artifacts/tmp_probes'
SOURCE = WORK / 'k2_heterogeneous_scene_compiler_20261230/full147_native_export/source'
OLD = WORK / 'k2_scene_author_seam_network_20261230'
OUT = WORK / 'k2_density_transport_20261230'
FIXED = {
    5: ('353f0cd9fbf877f51d0360739a3cfec27ee453fd603ae2154989295567e22045',
        '424f9cf33521f3322a7bdc7b0fbc16791b6d98d30c329d72de45bc436c800f43',
        'fb79255fe4948bf2aba5c00d25625a7a786dcdd84d75dc78ee6610bfdfa27b00'),
    202: ('c9285613649024b326e1286f0cfc970f347327976aa7409190c2c17d83255b7f',
          'ddf1f27aedc91335c56febf34007c6659c93bcd221b45fb37575df4cc020e25a',
          '1710b644d93ce2f90350be279a0b0073768d14e237fe7eabacf734e8216b6152')}
BUDGET = 140000
CODE = (HERE / 'receiver.py').read_bytes()


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_receipt(name, data):
    p = OUT / name
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    os.replace(temp, p)


def read_control(mid):
    blob = (OLD / f'mat{mid}/direct_variable.oegsp').read_bytes()
    rx.require(rx.digest(blob) == FIXED[mid][1], 'historical identity')
    head = struct.Struct('<8s7I')
    tag, material, side, size, geom, profile, x, y = head.unpack_from(blob)
    rx.require((tag, material, side, geom, profile) == (b'OEGSPHY1', mid, rx.SIZE, 0, 0), 'arm')
    rx.require(head.size+size+x+y+4 == len(blob), 'stream length')
    rx.require(zlib.crc32(blob[:-4]) == struct.unpack('<I', blob[-4:])[0], 'invalid control')
    anchor = blob[head.size:head.size+size]
    ref = OLD / f'mat{mid}/direct_cold_normal.npy'
    ledger = json.loads((OLD / f'mat{mid}/actual_variable_normal_capacity.json').read_bytes())['direct']
    rx.require(ledger['SHA'] == rx.digest(blob) and file_sha(ref) == ledger['output_SHA'], 'reference')
    return anchor, np.load(ref, mmap_mode='r'), ledger


def source_band(mid):
    # Old paid source-side geometry used only to measure coverage. Never enters receiver.
    blob = (OLD / f'mat{mid}/actual_geometry.oegseam').read_bytes()
    rx.require(rx.digest(blob) == FIXED[mid][2], 'band SHA')
    tag, side, count, size, _ = struct.unpack_from('<8sIIII', blob)
    rx.require(tag == b'OEGSEAM1' and side == rx.SIZE, 'geometry header')
    coords = zstd.ZstdDecompressor().decompress(blob[24:24+size])
    center = np.zeros((side, side), 'u1')
    offset = 0
    for _ in range(count):
        n = struct.unpack_from('<H', coords, offset)[0]
        path = np.frombuffer(coords, '<i2', count=2*n, offset=offset+2).reshape(n, 2)
        cv2.polylines(center, [path.astype('i4')], False, 1, 1, cv2.LINE_8, 2)
        offset += 2 + 4*n
    rx.require(len(coords) == offset, 'geometry data')
    return cv2.distanceTransform(1-center, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 16


def high(x):
    return x - cv2.GaussianBlur(x, (0, 0), 2)


def energy(x):
    return np.sum(x*x, axis=-1)


def mapping(residual):
    power = energy(high(residual))
    rms = np.sqrt(cv2.resize(power, (256, 256), interpolation=cv2.INTER_AREA))
    blocks = rms.reshape(16, 16, 16, 16)
    avg = blocks.mean(axis=(1, 3), keepdims=True)
    normalized = np.divide(blocks, avg, out=np.ones_like(blocks), where=avg > 0)
    q = np.rint(4 * normalized).clip(1, 16).astype('u1').reshape(256, 256) - 1
    packed = q[:, ::2] | (q[:, 1::2] << 4)
    data = zstd.ZstdCompressor(level=12).compress(packed.tobytes())
    rx.require(np.array_equal(q+1, rx.masses(data)), 'mass values')
    return data


def support(data, band):
    w = rx.masses(data)
    area = 0.
    for j in range(0, rx.SIZE, rx.PAGE):
        for i in range(0, rx.SIZE, rx.PAGE):
            cell = w[j//16:j//16+16, i//16:i//16+16]
            x, y = rx.coordinates(cell, inverse=False)
            # Center differentiation is exact within each cell. Off-axis shear
            # leaves this triangular determinant unchanged.
            dx = (x[:, 15::16]-x[:, ::16])/15
            dy = (y[15::16, 0]-y[::16, 0])/15
            jac = dy.repeat(16)[:, None]*dx.repeat(16, axis=1)
            rx.require(jac.min() > 0 and abs(jac.mean()-1) < 1e-5, 'fold or mass loss')
            area += jac[band[j:j+256, i:i+256]].sum(dtype='f8')
    return float(area / band.size)


def j2k(field, cap):
    values = np.rint(field * 8191 + 32768).astype('u2')
    attempts = []
    target = cap
    for _ in range(4):
        sink = io.BytesIO()
        Image.fromarray(values).save(sink, format='JPEG2000', no_jp2=True,
            irreversible=False, quality_mode='rates', quality_layers=[values.nbytes / target],
            num_resolutions=6)
        data = sink.getvalue()
        attempts.append([target, len(data)])
        if len(data) <= cap:
            return data, attempts
        target -= len(data)-cap+32
    raise ValueError(attempts)


def build(mid, base, mass, residual):
    warped = rx.transport(residual, mass, inverse=True)
    cap = (BUDGET-rx.HEADER.size-4-len(CODE)-len(base)-len(mass))//2
    streams, log = zip(*(j2k(warped[..., k], cap) for k in (0, 1)))
    parts = [CODE, base, mass, *streams]
    header = rx.HEADER.pack(rx.MAGIC, mid, int(bool(mass)), *map(len, parts))
    packet = header+b''.join(parts)
    packet += struct.pack('<I', zlib.crc32(packet))
    rx.require(len(packet) <= BUDGET, 'over cap')
    return packet, dict(total_B=len(packet), mass_B=len(mass), code_B=len(CODE),
                        anchor_B=len(base), header_crc_B=len(header)+4,
                        xy_B=list(map(len, streams)), attempts=log)


def metrics(truth, xy, band):
    e = xy-truth
    err = energy(e)
    hp = energy(high(e))
    return dict(mse=float(err.mean(dtype='f8')), high=float(hp.mean(dtype='f8')),
                seam=float(err[band].mean(dtype='f8')), outside=float(err[~band].mean(dtype='f8')),
                high_seam=float(hp[band].mean(dtype='f8')), high_outside=float(hp[~band].mean(dtype='f8')))


def run(mid):
    source = SOURCE / f'mat_{mid:03d}.npy'
    rx.require(file_sha(source) == FIXED[mid][0], 'source identity')
    native = np.load(source, mmap_mode='r')
    rx.require(native.shape == (4096,4096,9) and native.dtype == np.float32, 'canonical shape')
    truth = np.ascontiguousarray(native[:, :, 3:5])
    rx.require(np.isfinite(truth).all(), 'finite source')
    base, control, paid = read_control(mid)
    band = source_band(mid)
    residual = truth-rx.anchor(base)
    mass = mapping(residual)
    result = dict(material=mid, frozen_inputs=FIXED[mid], source_xy_sha=rx.digest(truth),
                  band_fraction=float(band.mean()), transported_fraction=support(mass, band),
                  previous=dict(cost=paid['B'], metrics=metrics(truth, control, band)))
    print('SOURCE', mid, result, flush=True)
    for name, density in [('direct', b''), ('transport', mass)]:
        packet, rec = build(mid, base, density, residual)
        path = OUT / f'{mid}_{name}.dt'
        with path.open('xb') as f:
            f.write(packet)
        decoded_mid, decoded = rx.decode(path.read_bytes())
        cold = subprocess.run([sys.executable, '-B', '-I', '-O', str(HERE/'receiver.py'), str(path)],
                              timeout=100, check=True, text=True, capture_output=True, cwd=OUT)
        replay = json.loads(cold.stdout)
        expected = dict(material=mid, packet=rx.digest(packet), xy=rx.digest(decoded),
                        shape=[4096,4096,2])
        rx.require(replay == expected and decoded_mid == mid, 'cold identity')
        rec.update(cold=replay, diagnostics=metrics(truth, decoded, band))
        result[name] = rec
        write_receipt(f'{mid}_{name}.json', result)
        print(mid, name, rec, flush=True)
        del decoded
    return result


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    versions = (np.__version__, scipy.__version__, cv2.__version__, features.version('jpg_2000'))
    rx.require(versions == ('2.5.5', '1.18.1', '5.1.0', '2.5.4'), str(versions))
    protocol = 'docs/research/20261230-k2-density-transport.md'
    fixed = subprocess.check_output(['git', 'show', '8243bcb:'+protocol], cwd=ROOT)
    dependencies = [Path(rx.__file__), Path(__file__), Path(cv2.__file__).parent/'cv2.pyd',
                    Path(PIL.__file__).parent/'_imaging.cp312-win_amd64.pyd',
                    Path(scipy.__file__).parent/'stats/_continuous_distns.py']
    config = dict(versions=versions, zstd=zstd.__version__, pillow=PIL.__version__,
                  protocol='8243bcb', fixed_sha=rx.digest(fixed),
                  source_sha={p.name:file_sha(p) for p in dependencies},
                  cpu_threads=cv2.getNumThreads(), visual='NOT_REVIEWED')
    write_receipt('frozen.json', config)
    rows = [run(mid) for mid in FIXED]
    write_receipt('final.json', dict(config=config, rows=rows, elapsed=time.monotonic()-started))


if __name__ == '__main__':
    main()
