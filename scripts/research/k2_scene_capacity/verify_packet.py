"""Independent packet/original-model numerical qualification and Halo checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from decode import Decoder, sha
from model import build_shared_decoder, decode_points


def verify(checkpoint_path, packet_path, output):
    torch.set_num_threads(2)
    checkpoint_path, packet_path = Path(checkpoint_path), Path(packet_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    decoder = Decoder(packet_path)
    if decoder.header['checkpoint_sha256'] != sha(checkpoint_path):
        raise ValueError('Packet came from a different frozen checkpoint')
    shared = build_shared_decoder().eval()
    shared.load_state_dict(checkpoint['shared_state_dict'], strict=True)
    quantized = decoder.header['precision'] == 'q8'
    generator = np.random.default_rng(20261230)
    rows = []
    begun = time.monotonic()
    try:
        for item in checkpoint['materials']:
            material = item['material']
            if 'latent_shard' in item:
                shard_info = item['latent_shard']
                shard_path = Path(shard_info['path'])
                if not shard_path.is_absolute():
                    shard_path = checkpoint_path.parent / shard_path
                if sha(shard_path) != shard_info['sha256']:
                    raise ValueError('Checkpoint shard changed')
                shard = torch.load(shard_path, map_location='cpu', weights_only=True)
                latents = shard['latent_logits']
            else:
                latents = item['latent_logits']
            height, width, _ = item['native_shape']
            xy = np.column_stack([generator.integers(-width, width * 2, 1024),
                                  generator.integers(-height, height * 2, 1024)]).astype('f4')
            xy[:5] = [[0, 0], [-16, -16], [width-1, height-1],
                      [width, height], [width+.25, -.75]]
            uv = torch.from_numpy((xy + np.float32(.5)) / np.array([width, height], 'f4'))
            with torch.no_grad():
                expected = decode_points(shared, latents, uv, quantized=quantized).numpy()
            actual = decoder.points(material, xy)
            error = float(np.max(np.abs(actual - expected)))
            if error > 8e-6:
                raise ValueError(f'Original-model/independent-decoder mismatch mat{material}: {error}')
            first = decoder.page(material, -16, -16)
            first_read = dict(decoder.last_read)
            adjacent = decoder.page(material, 240, -16)
            overlap = first[:, 256:288] == adjacent[:, :32]
            if not overlap.all():
                raise ValueError(f'Own reconstructed Halo overlap differs mat{material}')
            rows.append({
                'material': material, 'native_shape': item['native_shape'],
                'samples': len(xy), 'maximum_absolute_error': error,
                'halo_compared_float_values': int(overlap.size), 'halo_different_values': 0,
                'first288_read': first_read,
            })
            print(json.dumps(rows[-1]), flush=True)
            del latents
            if 'shard' in locals():
                del shard
        receipt = {
            'schema': 'OEG_CAPACITY_PACKET_PARITY_V1', 'status': 'PASS',
            'scope': 'Packet-only NumPy vs original MLP/local sampler and own native M0 Halo. No source-quality, BC/Mip/WGSL or GPU claim.',
            'checkpoint_sha256': sha(checkpoint_path), 'packet_sha256': sha(packet_path),
            'independent_decoder_sha256': sha(Path(__file__).with_name('decode.py')),
            'quantized': quantized, 'rows': rows, 'elapsed_seconds': time.monotonic() - begun,
        }
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        return receipt
    finally:
        decoder.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--packet', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, args.packet, args.output)
