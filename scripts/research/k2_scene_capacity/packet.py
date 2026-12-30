"""Serialize the paid capacity reference with independently compressed latent tiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import ARTIFACTS_ROOT

MAGIC = b'OEGCAP01'
TILE = 64
MAX_HEADER = 32 * 1024 * 1024


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def allowed_output(path):
    path = Path(path).resolve()
    relative = path.relative_to(ARTIFACTS_ROOT.resolve())
    if relative.parts[0] not in {'tmp_probes', 'scene_paks', 'gate_reports'}:
        raise ValueError('Output must be an allowed research artifact')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def pack(checkpoint_path, output_path, precision='q8'):
    # Torch is used by the offline writer only. The decoder imports no torch.
    import torch
    checkpoint_path = Path(checkpoint_path).resolve()
    output_path = allowed_output(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'oegproc-scene-capacity-training-v1':
        raise ValueError('Unrecognized training checkpoint')
    header = {
        'schema': 'OEG_SCENE_CAPACITY_PACKET_V1',
        'scope': 'Paid native M0 capacity reference; product Mips/BC/GPU unverified',
        'precision': precision, 'latent_tile_side': TILE,
        'identity': checkpoint['identity'],
        'checkpoint_sha256': sha(checkpoint_path),
        'shared_model_instances': 1,
        'feature_order': ['fine8', 'coarse4', 'zero_condition3'],
        'feature_transform': '2*x-1',
        'normal_projection': 'signed_xy_divide_max_1_length',
        'weights': {}, 'materials': [], 'entries': {},
    }
    compressor = zstd.ZstdCompressor(level=6, threads=0)
    payload_path = output_path.with_name(output_path.name + '.payload.partial')
    payload = payload_path.open('xb')

    def store(name, raw):
        compressed = compressor.compress(raw)
        header['entries'][name] = {
            'offset': payload.tell(), 'length': len(compressed),
            'raw_length': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
        }
        payload.write(compressed)

    try:
        expected_names = {f'hidden_layers.{i}.{part}' for i in range(3)
                          for part in ('weight', 'bias')} | {'out_layer.weight', 'out_layer.bias'}
        if set(checkpoint['shared_state_dict']) != expected_names:
            raise ValueError('Unexpected common-network tensors')
        for name, value in checkpoint['shared_state_dict'].items():
            array = value.detach().cpu().numpy().astype('<f4')
            if not np.isfinite(array).all():
                raise ValueError('Non-finite model weights')
            key = 'weights/' + name
            store(key, array.tobytes())
            header['weights'][name] = {'entry': key, 'shape': list(array.shape)}
        owner_layers = {}
        for item in checkpoint['materials']:
            material = int(item['material'])
            owner = int(item.get('latent_owner', material))
            native_shape = list(item['native_shape'])
            if owner not in owner_layers:
                if 'latent_shard' in item:
                    shard_info = item['latent_shard']
                    shard_path = Path(shard_info['path'])
                    if not shard_path.is_absolute():
                        shard_path = checkpoint_path.parent / shard_path
                    if sha(shard_path) != shard_info['sha256']:
                        raise ValueError('Latent shard identity mismatch')
                    shard = torch.load(shard_path, map_location='cpu', weights_only=True)
                    logits = shard.get('latent_logits', shard)
                else:
                    logits = item['latent_logits']
                layers = {}
                for layer, channels, stride in [('fine', 8, 2), ('coarse', 4, 8)]:
                    value = logits[layer]
                    expected = (1, channels, math.ceil(native_shape[0] / stride),
                                math.ceil(native_shape[1] / stride))
                    if tuple(value.shape) != expected or not torch.isfinite(value).all():
                        raise ValueError(f'Invalid latent shape or value {material}/{layer}')
                    array = value.sigmoid()[0].permute(1, 2, 0).contiguous().numpy()
                    if precision == 'q8':
                        array = np.floor(array * np.float32(255) + np.float32(.5)).astype('u1')
                    elif precision == 'f32':
                        array = array.astype('<f4')
                    else:
                        raise ValueError('precision must be f32 or q8')
                    height, width, _ = array.shape
                    tile_names = []
                    for y in range(0, height, TILE):
                        for x in range(0, width, TILE):
                            name = f'latent/{owner}/{layer}/{y//TILE}/{x//TILE}'
                            store(name, array[y:y+TILE, x:x+TILE].tobytes())
                            tile_names.append(name)
                    layers[layer] = {
                        'shape': [height, width, channels], 'stride': stride,
                        'tiles': tile_names,
                    }
                    del array
                owner_layers[owner] = layers
                del value, logits
                if 'shard' in locals():
                    del shard
            header['materials'].append({
                'material': material, 'latent_owner': owner,
                'native_shape': native_shape, 'layers': owner_layers[owner],
                'source_sha256': item['source_sha256'], 'steps': item['steps'],
                'source_semantics': item.get('source_semantics', {}),
            })
        # These source bytes are paid data, never dynamically executed.
        for path in [Path(__file__).with_name('decode.py'),
                     Path(__file__).parent / 'upstream' / 'LICENSE']:
            store('paid_code/' + path.name, path.read_bytes())
        payload.flush()
        os.fsync(payload.fileno())
        payload.close()
        encoded_header = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        if len(encoded_header) > MAX_HEADER:
            raise ValueError('Directory exceeds declared 32 MiB bound')
        partial = output_path.with_name(output_path.name + '.partial')
        with partial.open('xb') as result, payload_path.open('rb') as stream:
            result.write(MAGIC + struct.pack('<I', len(encoded_header)))
            result.write(encoded_header)
            while block := stream.read(4 * 1024 * 1024):
                result.write(block)
            result.flush()
            os.fsync(result.fileno())
        partial.replace(output_path)
        payload_path.unlink()
        logical = sum(x['native_shape'][0] * x['native_shape'][1] for x in header['materials'])
        receipt = {
            'schema': 'OEG_CAPACITY_PACKET_RECEIPT_V1',
            'packet': {'path': str(output_path), 'sha256': sha(output_path),
                       'bytes': output_path.stat().st_size},
            'precision': precision, 'logical_texels': logical,
            'actual_cohort_bpp': output_path.stat().st_size * 8 / logical,
            'directory_bytes': 12 + len(encoded_header),
            'stored_payload_bytes': sum(x['length'] for x in header['entries'].values()),
            'raw_payload_bytes': sum(x['raw_length'] for x in header['entries'].values()),
            'full_product_mips_included': False, 'visual_status': 'NOT_REVIEWED',
            'shared_model_instances': 1, 'materials': len(header['materials']),
            'source_encoder_checkpoint_sha256': header['checkpoint_sha256'],
        }
        output_path.with_suffix(output_path.suffix + '.json').write_text(
            json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        return receipt
    finally:
        payload.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--precision', choices=['f32', 'q8'], default='q8')
    args = parser.parse_args()
    print(json.dumps(pack(args.checkpoint, args.output, args.precision), indent=2))
