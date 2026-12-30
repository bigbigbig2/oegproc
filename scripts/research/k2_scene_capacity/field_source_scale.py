"""Full-owner physical10 source units from verified native cache entries."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
import numpy as np
import torch
from g_dataset import reference, rss_bytes, writer_lock
from g_train import NativeReaders
from g_physics import srgb_to_linear, canonical_normal
from joint_train import json_write

PROTOCOL = '0008a89e95accc652e17f385f4cc22085a04a0c8'
NATIVE_SHA = '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689'
FORMAT = 'OEG_FIELD_SOURCE_SCALE_V1'
FIELDS = ['linear_R', 'linear_G', 'linear_B', 'Nx', 'Ny', 'Nz',
          'AO', 'roughness', 'metallic', 'Aux']


def physical10_cpu(values):
    """Use the same F32 physical conversions as the source loss."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 9 or not np.isfinite(array).all():
        raise ValueError('Expected finite native HWC9 UNORM source')
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()[None])
    with torch.no_grad():
        value = torch.cat([srgb_to_linear(tensor[:, :3]), canonical_normal(tensor), tensor[:, 5:]], dim=1)
    result = value[0].permute(1, 2, 0).contiguous().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite physical10 conversion')
    return result


def merge(count, mean, m2, values):
    """Combine centered F64 block moments without subtracting raw squares."""
    block = values.reshape(-1, 10).astype(np.float64)
    added = len(block)
    block_mean = block.mean(axis=0, dtype=np.float64)
    centered = block - block_mean
    block_m2 = np.sum(centered * centered, axis=0, dtype=np.float64)
    if count == 0:
        return added, block_mean, block_m2
    total = count + added
    delta = block_mean - mean
    return total, mean + delta * (added / total), m2 + block_m2 + delta * delta * (count * added / total)


def guard(output):
    resident = rss_bytes()
    free = shutil.disk_usage(output).free
    used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if resident > 2 * 2**30 or free < 40 * 2**30 or used > 16 * 2**20:
        raise RuntimeError(f'Scale resource boundary RSS={resident} free={free} output={used}')
    return {'RSS_B': resident, 'disk_free_B': free, 'output_B': used}


def identity(path, source):
    blob = subprocess.check_output(['git', 'show', PROTOCOL + ':docs/research/20261230-k2-scene-capacity.md'], cwd=ROOT, timeout=15)
    return {'native_manifest': reference(path), 'native_identity': source['identity'],
            'protocol': {'commit': PROTOCOL, 'sha256': hashlib.sha256(blob).hexdigest()},
            'code': {name: reference(HERE / name) for name in
                     ('field_source_scale.py', 'g_physics.py', 'g_dataset.py', 'g_train.py', 'joint_train.py')},
            'fields': FIELDS, 'conversion': 'CPU F32 srgb_to_linear/canonical_normal, F64 centered block moment merge',
            'scope': 'Per unique owner full native valid extent; aliases counted once',
            'std_floor': 1e-4, 'constant_scale': 1., 'variance_ddof': 0,
            'scale10_semantics': 'denominator max(std_F64,1e-4); strict constant axes1'}


def owner_statistics(row, materials, native, output, deadline):
    started = time.monotonic()
    reader = native.get(row['owner'])
    height, width, channels = row['native_shape']
    if channels != 9 or reader.header['native_shape'] != row['native_shape']:
        raise ValueError('Native owner shape differs from verified manifest')
    count = 0
    mean = np.zeros(10, np.float64)
    m2 = np.zeros(10, np.float64)
    minimum = np.full(10, np.inf)
    maximum = np.full(10, -np.inf)
    blocks = []
    peak = rss_bytes()
    for ty in range(math.ceil(height / 128)):
        for tx in range(math.ceil(width / 128)):
            if time.monotonic() >= deadline:
                raise TimeoutError('Owner incomplete at300s boundary; completed owners retained')
            tile = reader.tile(tx, ty)
            valid_h, valid_w = tile['valid_extent']
            expected = [min(128, height - ty * 128), min(128, width - tx * 128)]
            if [valid_h, valid_w] != expected:
                raise ValueError('Native valid extent differs from full image shape')
            values = physical10_cpu(tile['values'][:valid_h, :valid_w])
            count, mean, m2 = merge(count, mean, m2, values)
            minimum = np.minimum(minimum, values.min(axis=(0, 1)).astype(np.float64))
            maximum = np.maximum(maximum, values.max(axis=(0, 1)).astype(np.float64))
            blocks.append({'entry': tile['entry'], 'sha256': tile['sha256'], 'valid_extent': [valid_h, valid_w]})
            if len(blocks) % 64 == 0:
                peak = max(peak, guard(output)['RSS_B'])
    if count != height * width:
        raise ValueError('Full-owner sample count mismatch')
    constant = minimum == maximum
    if np.any(m2 < 0) or not np.isfinite(m2).all():
        raise ValueError('Invalid centered F64 moments')
    std = np.sqrt(m2 / count)
    std[constant] = 0
    scale = np.where(constant, 1., np.maximum(std, 1e-4))
    block_path = output / ('owner_' + str(row['owner']) + '_blocks.json')
    json_write(block_path, {'owner': row['owner'], 'verified_blocks': blocks})
    result = {'owner': row['owner'], 'source_sha': row['source_sha'], 'native_shape': row['native_shape'],
              'materials': [item['material'] for item in materials if item['owner'] == row['owner']],
              'cache': row, 'count': count, 'mean10': mean.tolist(), 'M2_10': m2.tolist(),
              'std10': std.tolist(), 'scale10': scale.tolist(), 'min10': minimum.tolist(),
              'max10': maximum.tolist(), 'constant10': constant.tolist(), 'block_count': len(blocks),
              'verified_blocks': reference(block_path), 'seconds': time.monotonic() - started,
              'peak_sampled_RSS_B': max(peak, rss_bytes()), 'cache_mount_integrity_scan_B': reader.integrity_scan_B}
    return result


def convert_statistics(args):
    """Correct units using preserved verified raw moments, without source reread."""
    output = Path(args.output).resolve()
    original = Path(args.from_statistics).resolve()
    if output == original.parent or (output / 'manifest.json').exists():
        raise ValueError('Statistics conversion requires a fresh separate output')
    output.mkdir(parents=True, exist_ok=True)
    source_path = Path(args.native_manifest).resolve()
    source = json.loads(source_path.read_bytes())
    if reference(source_path)['sha256'] != NATIVE_SHA:
        raise ValueError('Statistics conversion native identity differs')
    prior = json.loads(original.read_bytes())
    if prior['format'] != FORMAT or not prior['complete_cohort'] or len(prior['owners']) != 58:
        raise ValueError('Conversion requires full58 verified owner statistics')
    if prior['identity']['native_manifest'] != reference(source_path):
        raise ValueError('Prior statistics source manifest mismatch')
    current = {'format': FORMAT, 'identity': identity(source_path, source), 'owners': {}, 'complete_cohort': True,
               'total_unique_native_texels': prior['total_unique_native_texels'],
               'statistics_provenance': {'original_manifest': reference(original),
                   'original_status': 'UNITS_INVERSION_IMPLEMENTATION_FAILURE',
                   'conversion_source': reference(Path(__file__)),
                   'conversion_function_sha256': hashlib.sha256(inspect.getsource(convert_statistics).encode()).hexdigest(),
                   'operation': 'Reuse verified count/mean/M2/min/max/std; replace inverse units with std denominator only'}}
    for owner, result in prior['owners'].items():
        if reference(result['verified_blocks']['path']) != result['verified_blocks']:
            raise ValueError('Prior block verification receipt changed')
        std = np.sqrt(np.asarray(result['M2_10']) / result['count'])
        constant = np.asarray(result['min10']) == np.asarray(result['max10'])
        std[constant] = 0
        if not np.array_equal(std, np.asarray(result['std10'])):
            raise ValueError('Prior standard deviation does not follow raw moments')
        fixed = dict(result)
        fixed['scale10'] = np.where(constant, 1., np.maximum(std, 1e-4)).tolist()
        current['owners'][owner] = fixed
    json_write(output / 'manifest.json', current)
    json_write(output / 'v1_failure_receipt.json', current['statistics_provenance'])
    print(json.dumps({'conversion': reference(output / 'manifest.json'), 'resource': guard(output)}))


def run(args):
    torch.set_num_threads(2)
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        raise ValueError('Scale output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    path = Path(args.native_manifest).resolve()
    if reference(path)['sha256'] != NATIVE_SHA:
        raise ValueError('Native source manifest differs from frozen identity')
    source = json.loads(path.read_bytes())
    rows = {row['owner']: row for row in source['cache_owners']}
    if len(rows) != 58 or len(source['materials']) != 60:
        raise ValueError('Expected58 owners/60 source bindings')
    wanted = sorted(rows) if args.all else sorted({int(value) for value in args.owners.split(',')})
    if not set(wanted).issubset(rows):
        raise ValueError('Unknown scale owner')
    current_identity = identity(path, source)
    manifest_path = output / 'manifest.json'
    state = {'format': FORMAT, 'identity': current_identity, 'owners': {}, 'complete_cohort': False}
    if manifest_path.exists():
        state = json.loads(manifest_path.read_bytes())
        if state['identity'] != current_identity or state['format'] != FORMAT:
            raise ValueError('Scale resume identity differs')
        for result in state['owners'].values():
            if reference(result['verified_blocks']['path']) != result['verified_blocks']:
                raise ValueError('Committed block verification receipt changed')
    native = NativeReaders(list(rows.values()), capacity=1)
    started = time.monotonic()
    deadline = started + args.segment_seconds
    completed_this_segment = []
    timeout_owner = None
    try:
        for owner in wanted:
            if str(owner) in state['owners']:
                continue
            guard(output)
            if time.monotonic() >= deadline:
                break
            try:
                result = owner_statistics(rows[owner], source['materials'], native, output, deadline)
            except TimeoutError:
                timeout_owner = owner
                break
            state['owners'][str(owner)] = result
            state['complete_cohort'] = len(state['owners']) == 58
            state['total_unique_native_texels'] = sum(item['count'] for item in state['owners'].values())
            json_write(manifest_path, state)
            completed_this_segment.append(owner)
            print(json.dumps({'owner': owner, 'count': result['count'], 'seconds': result['seconds'],
                              'complete_owners': len(state['owners'])}), flush=True)
    finally:
        native.close()
    report = {'completed_this_segment': completed_this_segment, 'completed_owners': len(state['owners']),
              'requested_complete': all(str(owner) in state['owners'] for owner in wanted),
              'complete_cohort': state['complete_cohort'], 'timeout_owner_not_committed': timeout_owner,
              'seconds': time.monotonic() - started, 'resource': guard(output),
              'manifest': reference(manifest_path) if manifest_path.exists() else None}
    json_write(output / ('segment_' + str(time.time_ns()) + '.json'), report)
    print(json.dumps(report), flush=True)


def main():
    base = TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-manifest', default=str(base / 'g_data_full_v1/manifest.json'))
    parser.add_argument('--output', default=str(base / 'field_source_scale_v2'))
    parser.add_argument('--from-statistics', help='Explicit separate-directory correction from complete verified raw moments')
    parser.add_argument('--owners', default='10,215')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--segment-seconds', type=float, default=300.)
    args = parser.parse_args()
    if not 0 < args.segment_seconds <= 300:
        parser.error('Scale segment must be at most300s')
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Scale output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        if args.from_statistics:
            convert_statistics(args)
        else:
            run(args)


if __name__ == '__main__':
    main()
