"""Source-free NumPy reference decoder for OEGCAP01 capacity research packets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import ARTIFACTS_ROOT

MAGIC = b'OEGCAP01'
MAX_HEADER = 32 * 1024 * 1024
TILE = 64


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Decoder:
    def __init__(self, path, expected_sha256=None):
        self.path = Path(path).resolve()
        if expected_sha256 and sha(self.path) != expected_sha256:
            raise ValueError('Frozen packet SHA mismatch')
        self.stream = self.path.open('rb')
        prefix = self.stream.read(12)
        if len(prefix) != 12 or prefix[:8] != MAGIC:
            self.stream.close()
            raise ValueError('Invalid packet prefix')
        header_length, = struct.unpack('<I', prefix[8:])
        if not 0 < header_length <= MAX_HEADER:
            self.stream.close()
            raise ValueError('Header outside declared bound')
        encoded = self.stream.read(header_length)
        if len(encoded) != header_length:
            self.stream.close()
            raise ValueError('Truncated directory')
        self.header = json.loads(encoded)
        if self.header.get('schema') != 'OEG_SCENE_CAPACITY_PACKET_V1':
            raise ValueError('Unsupported packet schema')
        if self.header.get('shared_model_instances') != 1:
            raise ValueError('Expected one common model')
        if self.header.get('latent_tile_side') != TILE:
            raise ValueError('Unsupported latent tile size')
        if self.header.get('precision') not in {'f32', 'q8'}:
            raise ValueError('Unsupported latent precision')
        self.dtype = np.dtype('<f4' if self.header['precision'] == 'f32' else 'u1')
        self.payload_start = 12 + header_length
        size = self.path.stat().st_size - self.payload_start
        previous_end = 0
        for entry in self.header['entries'].values():
            offset, length, raw = entry['offset'], entry['length'], entry['raw_length']
            if not all(type(v) is int for v in (offset, length, raw)):
                raise ValueError('Non-integer entry size')
            if offset != previous_end or length <= 0 or not 0 < raw <= 262144:
                raise ValueError('Invalid or overlapping entry')
            previous_end = offset + length
            if previous_end > size or length > raw + 65536:
                raise ValueError('Entry outside packet bounds')
        if previous_end != size:
            raise ValueError('Trailing or unaccounted bytes')
        self.decompressor = zstd.ZstdDecompressor(max_window_size=1024)
        self.materials = {int(x['material']): x for x in self.header['materials']}
        if len(self.materials) != len(self.header['materials']) or not 1 <= len(self.materials) <= 254:
            raise ValueError('Invalid material directory')
        self.weights = {}
        self.shared_compressed_bytes = 0
        expected = {}
        for i in range(3):
            expected[f'hidden_layers.{i}.weight'] = [64, 15 if i == 0 else 64]
            expected[f'hidden_layers.{i}.bias'] = [64]
        expected.update({'out_layer.weight': [9, 64], 'out_layer.bias': [9]})
        if set(expected) != set(self.header['weights']):
            raise ValueError('Unsupported common-network topology')
        for name, shape in expected.items():
            descriptor = self.header['weights'][name]
            if descriptor['shape'] != shape:
                raise ValueError('Common-network shape mismatch')
            key = descriptor['entry']
            raw = self.read_entry(key)
            if len(raw) != math.prod(shape) * 4:
                raise ValueError('Weight byte length mismatch')
            value = np.frombuffer(raw, '<f4').reshape(shape)
            if not np.isfinite(value).all():
                raise ValueError('Non-finite common weights')
            self.weights[name] = value
            self.shared_compressed_bytes += self.header['entries'][key]['length']
        self.last_read = {}

    def close(self):
        self.stream.close()

    def read_entry(self, key):
        entry = self.header['entries'][key]
        self.stream.seek(self.payload_start + entry['offset'])
        encoded = self.stream.read(entry['length'])
        if len(encoded) != entry['length']:
            raise ValueError('Truncated compressed tile')
        raw = self.decompressor.decompress(encoded, max_output_size=entry['raw_length'])
        if len(raw) != entry['raw_length'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError('Tile integrity mismatch')
        return raw

    def sample(self, descriptor, uv, cache):
        height, width, channels = descriptor['shape']
        if channels not in (4, 8) or not 1 <= height <= 4096 or not 1 <= width <= 4096:
            raise ValueError('Invalid latent dimensions')
        position = np.remainder(uv, np.float32(1)) * np.array([width, height], 'f4') - np.float32(.5)
        lower = np.floor(position).astype('i8')
        fraction = position - lower.astype('f4')
        columns = math.ceil(width / TILE)
        if len(descriptor['tiles']) != math.ceil(height / TILE) * columns:
            raise ValueError('Invalid latent directory length')

        def lookup(dx, dy):
            x = (lower[:, 0] + dx) % width
            y = (lower[:, 1] + dy) % height
            tile_ids = (y // TILE) * columns + x // TILE
            result = np.empty((len(uv), channels), 'f4')
            for tile_id in np.unique(tile_ids):
                key = descriptor['tiles'][int(tile_id)]
                if key not in cache:
                    tile_y, tile_x = divmod(int(tile_id), columns)
                    shape = (min(TILE, height - tile_y * TILE),
                             min(TILE, width - tile_x * TILE), channels)
                    raw = self.read_entry(key)
                    if len(raw) != math.prod(shape) * self.dtype.itemsize:
                        raise ValueError('Latent tile byte count mismatch')
                    values = np.frombuffer(raw, self.dtype).reshape(shape).astype('f4')
                    if self.dtype.itemsize == 1:
                        values /= np.float32(255)
                    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                        raise ValueError('Invalid latent values')
                    cache[key] = values
                selected = tile_ids == tile_id
                result[selected] = cache[key][y[selected] % TILE, x[selected] % TILE]
            return result

        a, b = lookup(0, 0), lookup(1, 0)
        c, d = lookup(0, 1), lookup(1, 1)
        fx, fy = fraction[:, :1], fraction[:, 1:]
        top = a * (1 - fx) + b * fx
        bottom = c * (1 - fx) + d * fx
        return top * (1 - fy) + bottom * fy

    def points(self, material, xy):
        item = self.materials[int(material)]
        height, width, channels = item['native_shape']
        if channels != 9 or not 1 <= height <= 8192 or not 1 <= width <= 8192:
            raise ValueError('Invalid native shape')
        xy = np.asarray(xy, dtype='f4')
        if xy.ndim != 2 or xy.shape[1] != 2 or not 0 < len(xy) <= 1048576:
            raise ValueError('Point request outside bounded reference API')
        if not np.isfinite(xy).all():
            raise ValueError('Non-finite coordinates')
        uv = (xy + np.float32(.5)) / np.array([width, height], 'f4')
        cache = {}
        fine = self.sample(item['layers']['fine'], uv, cache)
        coarse = self.sample(item['layers']['coarse'], uv, cache)
        features = np.concatenate([2 * fine - 1, 2 * coarse - 1,
                                   np.zeros((len(xy), 3), 'f4')], axis=1)
        output = np.empty((len(xy), 9), 'f4')
        for start in range(0, len(xy), 2048):
            h = features[start:start + 2048]
            for i in range(3):
                # Fixed per-row reduction gives identical results for Halo overlap
                # regardless of the surrounding page or request batch dimensions.
                h = np.einsum('ni,oi->no', h, self.weights[f'hidden_layers.{i}.weight'],
                              optimize=False) + self.weights[f'hidden_layers.{i}.bias']
                np.maximum(h, np.float32(0), out=h)
            h = np.einsum('ni,oi->no', h, self.weights['out_layer.weight'],
                          optimize=False) + self.weights['out_layer.bias']
            h = np.float32(1) / (np.float32(1) + np.exp(-np.clip(h, -80, 80)))
            normal = 2 * h[:, 3:5] - 1
            length = np.sqrt(np.sum(normal * normal, axis=1, keepdims=True))
            h[:, 3:5] = normal / np.maximum(np.float32(1), length)
            output[start:start + len(h)] = h
        local_bytes = sum(self.header['entries'][key]['length'] for key in cache)
        self.last_read = {
            'local_tiles': len(cache), 'local_compressed_bytes': local_bytes,
            'local_decoded_bytes': sum(value.nbytes for value in cache.values()),
            'cold_directory_bytes': self.payload_start,
            'cold_shared_model_bytes': self.shared_compressed_bytes,
            'cold_total_bytes': self.payload_start + self.shared_compressed_bytes + local_bytes,
        }
        return output

    def page(self, material, x, y, side=288):
        if not 1 <= side <= 512:
            raise ValueError('Page dimension outside reference bound')
        yy, xx = np.mgrid[y:y + side, x:x + side]
        return self.points(material, np.stack([xx.ravel(), yy.ravel()], axis=1)).reshape(side, side, 9)


def export_native(packet, output, expected_sha256=None, materials=None, resume=False):
    output = Path(output).resolve()
    relative = output.relative_to(ARTIFACTS_ROOT.resolve())
    if relative.parts[0] not in {'tmp_probes', 'gate_reports', 'scene_paks'}:
        raise ValueError('Output directory outside allowed research artifacts')
    output.mkdir(parents=True, exist_ok=True)
    decoder = Decoder(packet, expected_sha256)
    if decoder.header['entries']['paid_code/decode.py']['sha256'] != sha(__file__):
        decoder.close()
        raise ValueError('Running decoder differs from the paid packet source')
    receipt = {
        'schema': 'OEG_CAPACITY_NATIVE_M0_V1',
        'scope': 'native M0 research; full product Mips/BC/GPU unverified',
        'packet': {'path': str(decoder.path), 'sha256': sha(decoder.path),
                   'bytes': decoder.path.stat().st_size},
        'decoder': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'materials': [], 'shared_costs': [], 'visual_status': 'NOT_REVIEWED',
        'source_access': False, 'torch_imported': 'torch' in sys.modules,
    }
    selected = sorted(decoder.materials) if materials is None else materials
    previous_rows = {}
    previous_receipt = output / 'native_receipt.json'
    if resume and previous_receipt.exists():
        previous = json.loads(previous_receipt.read_text('utf-8'))
        if previous['packet'] != receipt['packet'] or previous['decoder'] != receipt['decoder']:
            decoder.close()
            raise ValueError('Resume packet or decoder identity differs')
        previous_rows = {row['material']: row for row in previous['materials']}
    begun = time.monotonic()
    try:
        for material in selected:
            shape = decoder.materials[material]['native_shape']
            path = output / f'mat_{material:03d}.npy'
            if material in previous_rows:
                previous_row = previous_rows[material]
                if str(path) != previous_row['path'] or sha(path) != previous_row['sha256']:
                    raise ValueError('Previously decoded native output changed')
                receipt['materials'].append(previous_row)
                continue
            if path.exists():
                raise FileExistsError(path)
            if shutil.disk_usage(output).free - math.prod(shape) * 4 < 40 * 1024**3:
                raise RuntimeError('Native export would breach 40 GiB free floor')
            partial = path.with_name(path.name + '.partial')
            result = np.lib.format.open_memmap(partial, mode='w+', dtype='<f4', shape=tuple(shape))
            worst_cold, worst_decoded = 0, 0
            for y in range(0, shape[0], 256):
                for x in range(0, shape[1], 256):
                    page = decoder.page(material, x, y, side=256)
                    hh, ww = min(256, shape[0] - y), min(256, shape[1] - x)
                    result[y:y+hh, x:x+ww] = page[:hh, :ww]
                    worst_cold = max(worst_cold, decoder.last_read['cold_total_bytes'])
                    worst_decoded = max(worst_decoded, decoder.last_read['local_decoded_bytes'])
            result.flush()
            del result
            partial.replace(path)
            row = {'material': material, 'path': str(path), 'sha256': sha(path),
                   'native_shape': shape, 'bytes': path.stat().st_size,
                   'max_native256_cold_bytes': worst_cold,
                   'max_native256_decoded_latent_bytes': worst_decoded}
            receipt['materials'].append(row)
            receipt['elapsed_seconds'] = time.monotonic() - begun
            temporary = output / 'native_receipt.json.partial'
            temporary.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
            temporary.replace(output / 'native_receipt.json')
            print(json.dumps(row), flush=True)
    finally:
        decoder.close()
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--materials', nargs='+', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    export_native(args.packet, args.output, args.expected_sha256, args.materials, args.resume)
