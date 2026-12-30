"""Bounded CPU qualification of padded BLAS for a frozen paid G bundle.

This prototype never replaces the bundle-bound decoder or edits a bundle.
All matmuls have 2048 rows. The first K is padded 243 to 256, the final
output is padded 9 to 16, and hidden dimensions remain 128.
"""
from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

STARTED = time.monotonic()
DEADLINE_SECONDS = 140
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
import numpy as np
import g_decode

HERE = Path(__file__).resolve().parent
PREFIXES = ['mlp.first_conv.layer'] + [f'mlp.res_blocks.{i}.layer' for i in range(4)] + ['mlp.last_conv.layer']
EXPECTED_CHECKPOINT = '45ff9877b9574f1bd724c1a9a51a2fe4a309d782f4abceb35858887705d64a32'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def check_deadline():
    if time.monotonic() - STARTED > DEADLINE_SECONDS:
        raise TimeoutError('Bounded qualification reached its internal deadline')


def difference(first, second):
    delta = np.abs(first.astype(np.float64) - second.astype(np.float64))
    return {'max_abs': float(delta.max(initial=0)), 'unequal_values': int(np.count_nonzero(first != second)),
            'unequal_bits': int(np.count_nonzero(first.view(np.uint32) != second.view(np.uint32)))}


class PaddedBLAS:
    def __init__(self, weights):
        self.layers = []
        for index, prefix in enumerate(PREFIXES):
            weight = weights[prefix + '.weight'].reshape(weights[prefix + '.weight'].shape[0], -1)
            inputs = 256 if index == 0 else 128
            outputs = 16 if index == 5 else 128
            matrix = np.zeros((inputs, outputs), np.float32)
            matrix[:weight.shape[1], :weight.shape[0]] = weight.T
            bias = np.zeros(outputs, np.float32)
            bias[:weight.shape[0]] = weights[prefix + '.bias']
            self.layers.append((matrix, bias))

    def __call__(self, features):
        return self.at_rows(features, np.arange(len(features)))

    def at_rows(self, features, rows):
        count = len(features)
        if features.dtype != np.float32 or features.shape != (count, 243) or not 1 <= count <= 2048:
            raise ValueError('Expected 1..2048 F32 feature243 rows')
        value = np.zeros((2048, 256), np.float32)
        rows = np.asarray(rows, dtype=np.int64)
        if rows.shape != (count,) or np.any(rows < 0) or np.any(rows >= 2048):
            raise ValueError('Invalid canonical BLAS rows')
        value[rows, :243] = features
        for index, (weight, bias) in enumerate(self.layers):
            value = np.matmul(value, weight)
            value += bias
            if index < 5:
                np.maximum(value, np.float32(0), out=value)
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite padded BLAS output')
        return value[rows, :9].copy()


def canonical_groups(xy, native_shape):
    height, width, _ = native_shape
    wrapped = xy % [width, height]
    ids = (wrapped[:, 1] // 32) * (width // 64) + wrapped[:, 0] // 64
    for tile in np.unique(ids):
        indices = np.flatnonzero(ids == tile)
        rows = (wrapped[indices, 1] % 32) * 64 + wrapped[indices, 0] % 64
        yield indices, rows


def canonical_head(head, features, xy, native_shape):
    result = np.empty((len(features), 9), np.float32)
    for indices, rows in canonical_groups(xy, native_shape):
        check_deadline()
        result[indices] = head.at_rows(features[indices], rows)
    return result


def feature_query(decoder, material, xy):
    item = decoder.materials[material]
    start = time.monotonic()
    condition = decoder.coarse.query(material, xy)
    coarse_seconds = time.monotonic() - start
    start = time.monotonic()
    features = decoder.features(item['owner'], item['native_shape'], xy, condition['context81'], condition['cell_phase'])
    return condition, features, coarse_seconds, time.monotonic() - start


def native(value):
    result = g_decode.project_unorm(value)
    result[:, 3:5] = result[:, 3:5] * np.float32(2) - np.float32(1)
    return result


def point_tests(decoder, head):
    rng = np.random.default_rng(20261230)
    rows, pooled_features = [], []
    comparisons = []
    for material, item in sorted(decoder.materials.items()):
        check_deadline()
        height, width, _ = item['native_shape']
        xy = np.array([[0, 0], [-1, -1], [width, height], [width - 1, height - 1],
                       [-width - 17, 2 * height + 3], [width // 2, height // 2], [4, 7], [255, 256]], np.int64)
        if decoder.coarse.owners[item['owner']]['route'] == 'CONST9':
            actual = decoder.points(material, xy)
            condition = decoder.coarse.query(material, xy)
            rows.append({'material': material, 'constant_bypass_exact': bool(np.array_equal(actual, native(condition['base9'])))})
            continue
        condition, features, _, _ = feature_query(decoder, material, xy)
        old = decoder._head(features)
        new = head(features)
        original_entry = decoder.points(material, xy)
        old_final = native(condition['base9'] + old)
        if not np.array_equal(original_entry, old_final):
            raise ValueError('Prototype glue differs from the running v1 entry')
        rows.append({'material': material, 'head_vs_numpy': difference(new, old),
                     'native_vs_numpy': difference(native(condition['base9'] + new), original_entry)})
        pooled_features.append(features)
        comparisons.append((material, features, condition['base9'], new, old))
    pooled = np.concatenate(pooled_features, axis=0)
    reference = head(pooled)
    pooled_base = np.concatenate([row[2] for row in comparisons], axis=0)
    reference_native = native(pooled_base + reference)
    layouts = []
    for count in (512, 1024, 2048):
        for permutation in range(2):
            slots = rng.choice(count, len(pooled), replace=False)
            features = rng.normal(0, .2, (count, 243)).astype(np.float32)
            features[slots] = pooled
            actual = head(features)[slots]
            layouts.append({'input_rows': count, 'permutation': permutation, **difference(actual, reference),
                            'native_difference': difference(native(pooled_base + actual), reference_native)})
            check_deadline()
    for count in (1, 3, 8, 17, 127, 2047):
        indices = rng.choice(len(pooled), min(count, len(pooled)), replace=False)
        features = np.zeros((count, 243), np.float32)
        features[:len(indices)] = pooled[indices]
        actual = head(features)[:len(indices)]
        layouts.append({'input_rows': count, 'permutation': 'prefix',
                        **difference(actual, reference[indices]),
                        'native_difference': difference(native(pooled_base[indices] + actual), reference_native[indices])})
    return rows, layouts, comparisons


def page(decoder, head, torch_model, material, origin, timings, canonical=False,
         width=288, height=288, paired=True):
    import torch
    yy, xx = np.mgrid[origin[1]:origin[1] + height, origin[0]:origin[0] + width]
    xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    old_page = np.empty((len(xy), 9), np.float32)
    new_page = np.empty_like(old_page)
    torch_page = np.empty_like(old_page)
    raw_entries = {}
    original_entry = decoder.coarse.entry

    def cached_entry(key):
        if key not in raw_entries:
            raw_entries[key] = original_entry(key)
        return raw_entries[key]

    decoder.coarse.entry = cached_entry
    try:
        tick = time.monotonic()
        if canonical:
            batches = list(canonical_groups(xy, decoder.materials[material]['native_shape']))
        else:
            batches = [(np.arange(start, min(start + 2048, len(xy))), None) for start in range(0, len(xy), 2048)]
        timings['scheduling_seconds'] = timings.get('scheduling_seconds', 0.) + time.monotonic() - tick
        for indices, slots in batches:
            check_deadline()
            positions = xy[indices]
            condition, features, coarse_s, noise_s = feature_query(decoder, material, positions)
            timings['coarse_seconds'] += coarse_s
            timings['noise_feature_seconds'] += noise_s
            tick = time.monotonic()
            old = decoder._head(features) if paired else None
            timings['numpy_head_seconds'] += time.monotonic() - tick
            tick = time.monotonic()
            new = head.at_rows(features, slots) if canonical else head(features)
            timings['blas_head_seconds'] += time.monotonic() - tick
            tick = time.monotonic()
            reference = None
            if torch_model is not None:
                with torch.no_grad():
                    reference = torch_model.forward_head(torch.from_numpy(features)).numpy()
            timings['torch_head_seconds'] += time.monotonic() - tick
            tick = time.monotonic()
            if old is not None:
                old_page[indices] = native(condition['base9'] + old)
            new_page[indices] = native(condition['base9'] + new)
            if reference is not None:
                torch_page[indices] = native(condition['base9'] + reference)
            timings['three_projections_seconds'] += time.monotonic() - tick
            timings['head_calls'] = timings.get('head_calls', 0) + 1
            timings['requested_points'] = timings.get('requested_points', 0) + len(positions)
            timings['padded_rows'] = timings.get('padded_rows', 0) + 2048
    finally:
        decoder.coarse.entry = original_entry
    return [value.reshape(height, width, 9) for value in (old_page, new_page, torch_page)]


@contextmanager
def paid_data_only(bundle, attempts):
    root = Path(bundle).resolve()
    original_builtin, original_io = builtins.open, io.open

    def guarded(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and not Path(file).resolve().is_relative_to(root):
            attempts.append(str(file))
            raise RuntimeError('Prototype attempted an external runtime data read')
        return original_io(file, *args, **kwargs)

    builtins.open = io.open = guarded
    try:
        yield
    finally:
        builtins.open, io.open = original_builtin, original_io


def new_timings():
    return {key: 0. for key in ('coarse_seconds', 'noise_feature_seconds', 'numpy_head_seconds',
            'blas_head_seconds', 'torch_head_seconds', 'three_projections_seconds')}


def run_canonical(args, output):
    import torch
    import g_model
    torch.set_num_threads(2)
    runtime = io.StringIO()
    with redirect_stdout(runtime):
        np.show_config()
        np.show_runtime()
    decoder = g_decode.Decoder(args.bundle)
    if decoder.manifest['provenance']['checkpoint_sha256'] != EXPECTED_CHECKPOINT:
        raise ValueError('Canonical qualification requires actual frozen8192 weights')
    model = g_model.DirectG().cpu()
    model.load_state_dict({key: torch.from_numpy(value.copy()) for key, value in decoder.weights.items()}, strict=True)
    head = PaddedBLAS(decoder.weights)
    report = {'status': 'RUNNING', 'source_sha256': sha(__file__), 'numpy_build_runtime': runtime.getvalue(),
        'torch_version': torch.__version__, 'bundle_manifest_sha256': sha(Path(args.bundle) / 'manifest.json'),
        'mechanism': 'Wrapped64x32 canonical tile, row=(y%32)*64+x%64; only requested features; zero padding',
        'scope': 'Source-free CPU data prototype only. No paid decoder adoption, fitting, GPU or private views.',
        'torch_comparison_scope': 'Actual original Torch raw head, then common NumPy native projection to isolate head arithmetic.'}
    attempts = []
    rows = []
    write(output / 'progress.json', report)
    try:
        for material, item in sorted(decoder.materials.items()):
            check_deadline()
            height, width, _ = item['native_shape']
            xy = np.array([[0, 0], [-1, -1], [width, height], [width - 1, height - 1],
                [-width - 17, 2 * height + 3], [width // 2, height // 2], [4, 7], [255, 256]], np.int64)
            with paid_data_only(args.bundle, attempts):
                if decoder.coarse.owners[item['owner']]['route'] == 'CONST9':
                    rows.append({'material': material, 'constant_bypass': True})
                    continue
                condition, features, _, _ = feature_query(decoder, material, xy)
                expected = canonical_head(head, features, xy, item['native_shape'])
                permutation = np.arange(len(xy))[::-1]
                permuted = canonical_head(head, features[permutation], xy[permutation], item['native_shape'])[permutation]
                one = canonical_head(head, features[:1], xy[:1], item['native_shape'])
                three = canonical_head(head, features[:3], xy[:3], item['native_shape'])
                wrapped = canonical_head(head, features[:3], xy[:3] % [width, height], item['native_shape'])
                old = decoder._head(features)
            with torch.no_grad():
                reference = model.forward_head(torch.from_numpy(features)).numpy()
            row = {'material': material, 'permutation': difference(permuted, expected),
                'shape1': difference(one, expected[:1]), 'shape3': difference(three, expected[:3]),
                'negative_wrap': difference(wrapped, expected[:3]),
                'native_vs_numpy': difference(native(condition['base9'] + expected), native(condition['base9'] + old)),
                'head_vs_torch': difference(expected, reference)}
            rows.append(row)
            if any(row[key]['unequal_bits'] for key in ('permutation', 'shape1', 'shape3', 'negative_wrap')):
                report.update({'status': 'CANONICAL_POINT_SELF_PARITY_FAILED_STOPPED', 'all_material_points': rows})
                return report
        report['all_material_points'] = rows
        write(output / 'progress.json', report)
        timings = new_timings()
        pages = []
        for material in (5, 215):
            with paid_data_only(args.bundle, attempts):
                first = page(decoder, head, model, material, (-16, -16), timings, canonical=True)
                second = page(decoder, head, model, material, (240, -16), timings, canonical=True)
            halo = difference(first[1][:, -32:].copy(), second[1][:, :32].copy())
            pages.append({'material': material, 'blas_halo': halo,
                'numpy_halo': difference(first[0][:, -32:].copy(), second[0][:, :32].copy()),
                'first_vs_numpy': difference(first[1], first[0]),
                'second_vs_numpy': difference(second[1], second[0]),
                'first_vs_torch_head_common_projection': difference(first[1], first[2]),
                'second_vs_torch_head_common_projection': difference(second[1], second[2])})
            report.update({'pages': pages, 'timings': timings, 'blocked_external_reads': attempts})
            write(output / 'progress.json', report)
            if halo['unequal_bits']:
                report['status'] = 'CANONICAL_HALO_FAILED_STOPPED'
                return report
        width = decoder.materials[5]['native_shape'][1]
        yy, xx = np.mgrid[0:16, 0:width]
        xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
        strip_timings = new_timings()
        with paid_data_only(args.bundle, attempts):
            tick = time.monotonic()
            baseline = decoder.points(5, xy)
            v1_seconds = time.monotonic() - tick
            tick = time.monotonic()
            candidate = page(decoder, head, None, 5, (0, 0), strip_timings, canonical=True,
                             width=width, height=16, paired=False)[1].reshape(-1, 9)
            canonical_seconds = time.monotonic() - tick
        common = timings['coarse_seconds'] + timings['noise_feature_seconds'] + timings['three_projections_seconds'] / 3
        report.update({'status': 'CANONICAL_SELF_EXACT_TIMING_RECORDED', 'blocked_external_reads': attempts,
            'head_speedup_on_page_schedule': timings['numpy_head_seconds'] / timings['blas_head_seconds'],
            'projected_page_pipeline_speedup': (common + timings['numpy_head_seconds']) / (common + timings['blas_head_seconds']),
            'native16row': {'width': width, 'height': 16, 'v1_actual_seconds': v1_seconds,
                'canonical_actual_seconds': canonical_seconds, 'actual_speedup': v1_seconds / canonical_seconds,
                'native_vs_v1': difference(candidate, baseline), 'timings': strip_timings,
                'arithmetic_padding_ratio': strip_timings['padded_rows'] / len(xy)}})
        return report
    finally:
        decoder.close()


def run(args, output):
    report = {'status': 'RUNNING', 'scope': 'CPU prototype only. Frozen v1 decoder and all paid bundles remain authoritative.',
              'source_sha256': sha(__file__), 'numpy_version': np.__version__,
              'bundle_manifest_sha256': sha(Path(args.bundle) / 'manifest.json')}
    runtime = io.StringIO()
    with redirect_stdout(runtime):
        np.show_config()
        np.show_runtime()
    report['numpy_build_runtime'] = runtime.getvalue()
    write(output / 'progress.json', report)
    decoder = g_decode.Decoder(args.bundle)
    try:
        if decoder.manifest['provenance']['checkpoint_sha256'] != EXPECTED_CHECKPOINT:
            raise ValueError('Qualification requires the frozen real8192 common model')
        head = PaddedBLAS(decoder.weights)
        rows, layouts, comparisons = point_tests(decoder, head)
        report.update({'all_material_points': rows, 'self_layouts': layouts,
                       'self_layout_exact': all(row['unequal_bits'] == 0 for row in layouts),
                       'fixed_matmul_shapes': [[2048, 256, 128]] + [[2048, 128, 128]] * 4 + [[2048, 128, 16]]})
        write(output / 'progress.json', report)
        import torch
        import g_model
        torch.set_num_threads(2)
        model = g_model.DirectG().cpu()
        model.load_state_dict({key: torch.from_numpy(value.copy()) for key, value in decoder.weights.items()}, strict=True)
        report['torch_version'] = torch.__version__
        for material, features, base, new, old in comparisons:
            with torch.no_grad():
                expected = model.forward_head(torch.from_numpy(features)).numpy()
            next(row for row in rows if row['material'] == material).update({
                'head_vs_torch': difference(new, expected), 'numpy_head_vs_torch': difference(old, expected),
                'native_vs_torch': difference(native(base + new), native(base + expected))})
        timings = {key: 0. for key in ('coarse_seconds', 'noise_feature_seconds', 'numpy_head_seconds',
                   'blas_head_seconds', 'torch_head_seconds', 'three_projections_seconds')}
        pages = []
        for material in (5, 215):
            first = page(decoder, head, model, material, (-16, -16), timings)
            second = page(decoder, head, model, material, (240, -16), timings)
            halo = difference(first[1][:, -32:].copy(), second[1][:, :32].copy())
            pages.append({'material': material, 'origins': [[-16, -16], [240, -16]],
                'blas_halo': halo, 'numpy_halo': difference(first[0][:, -32:].copy(), second[0][:, :32].copy()),
                'first_native_vs_numpy': difference(first[1], first[0]),
                'second_native_vs_numpy': difference(second[1], second[0]),
                'first_native_vs_torch': difference(first[1], first[2]),
                'second_native_vs_torch': difference(second[1], second[2]),
                'first_blas_sha256': hashlib.sha256(first[1].tobytes()).hexdigest(),
                'second_blas_sha256': hashlib.sha256(second[1].tobytes()).hexdigest()})
            report.update({'pages': pages, 'timings': timings})
            common = timings['coarse_seconds'] + timings['noise_feature_seconds'] + timings['three_projections_seconds'] / 3
            report.update({'head_speedup': timings['numpy_head_seconds'] / timings['blas_head_seconds'],
                'projected_pipeline_speedup': (common + timings['numpy_head_seconds']) / (common + timings['blas_head_seconds']),
                'projected_v1_pipeline_seconds': common + timings['numpy_head_seconds'],
                'projected_blas_pipeline_seconds': common + timings['blas_head_seconds']})
            write(output / 'progress.json', report)
            if halo['unequal_bits']:
                report['status'] = 'SELF_HALO_PARITY_FAILED_STOPPED'
                return report
        common = timings['coarse_seconds'] + timings['noise_feature_seconds'] + timings['three_projections_seconds'] / 3
        report.update({'status': 'SELF_PARITY_QUALIFIED_TIMING_RECORDED',
            'head_speedup': timings['numpy_head_seconds'] / timings['blas_head_seconds'],
            'projected_pipeline_speedup': (common + timings['numpy_head_seconds']) / (common + timings['blas_head_seconds']),
            'projected_v1_pipeline_seconds': common + timings['numpy_head_seconds'],
            'projected_blas_pipeline_seconds': common + timings['blas_head_seconds'],
            'timing_scope': 'Four complete288 pages. Common coarse/noise evaluated once for paired heads, projection cost averaged over three references. Torch import/startup excluded from head timings.'})
        return report
    finally:
        decoder.close()


def main():
    global DEADLINE_SECONDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', default=str(TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230/g_paid_step8192_v1'))
    parser.add_argument('--canonical', action='store_true')
    args = parser.parse_args()
    if args.canonical:
        DEADLINE_SECONDS = 170
    output = TMP_GPU_PROBES_DIR / ('k2_scene_capacity_20261230/g_blas_qualification_' + str(time.time_ns()))
    output.mkdir(parents=True)
    try:
        report = run_canonical(args, output) if args.canonical else run(args, output)
    except BaseException as error:
        report = {'status': 'QUALIFICATION_ERROR_OR_BOUNDED_TIMEOUT', 'error': repr(error),
                  'source_sha256': sha(__file__), 'progress_receipt': str(output / 'progress.json')}
        write(output / 'report.json', report)
        raise
    report['seconds_including_imports'] = time.monotonic() - STARTED
    report['artifacts_bytes_before_report'] = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    write(output / 'report.json', report)
    print(json.dumps({'report': str(output / 'report.json'), 'status': report['status'],
                      'seconds': report['seconds_including_imports'],
                      'head_speedup': report.get('head_speedup', report.get('head_speedup_on_page_schedule')),
                      'projected_pipeline_speedup': report.get('projected_pipeline_speedup', report.get('projected_page_pipeline_speedup')),
                      'native16row_actual_speedup': report.get('native16row', {}).get('actual_speedup')}, indent=2))


if __name__ == '__main__':
    main()
