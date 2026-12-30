"""One frozen original-NetG CuDNN versus ATen/CUBLAS control, protocol339076d."""
from __future__ import annotations

import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from g_dataset import reference, rss_bytes
from joint_train import json_write
import spatial_original_qualification as original

PROTOCOL = '339076d4ffb4fe7bc2922106fb9744639e8d27dc'
BASE = original.BASE if hasattr(original, 'BASE') else original.TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
GIB = 2**30


def flags():
    return {'cudnn_enabled': torch.backends.cudnn.enabled,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'global_fp32_precision': torch.backends.fp32_precision,
            'cudnn_fp32_precision': torch.backends.cudnn.fp32_precision,
            'conv_fp32_precision': torch.backends.cudnn.conv.fp32_precision,
            'matmul_fp32_precision': torch.backends.cuda.matmul.fp32_precision,
            'default_dtype': str(torch.get_default_dtype()),
            'torch_num_threads': torch.get_num_threads()}


def resource(output):
    result = {'RSS_B': rss_bytes(), 'free_disk_B': shutil.disk_usage(output).free,
              'incremental_output_B': sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
              'gpu_peak_allocated_B': torch.cuda.max_memory_allocated(),
              'gpu_peak_reserved_B': torch.cuda.max_memory_reserved()}
    if result['RSS_B'] > 3*GIB or result['free_disk_B'] < 40*GIB or result['incremental_output_B'] > 2*2**20:
        raise RuntimeError('Control CPU/disk boundary ' + str(result))
    if max(result['gpu_peak_allocated_B'], result['gpu_peak_reserved_B']) > 2*GIB:
        raise RuntimeError('Control GPU2GiB boundary')
    return result


def main():
    started = time.monotonic()
    output = BASE / 'spatial_backend_control_v1'
    output.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_HOME'] = str(output / 'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH'] = str(output / 'kernel_cache')
    torch.set_num_threads(2)
    # Use only the new precision API. Toggle enabled alone so context-manager
    # defaults cannot overwrite precision with a legacy allow_tf32 flag.
    torch.backends.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    evidence = BASE / 'spatial_original_qualification_v1'
    prior = json.loads((evidence / 'cuda_ieee_report.json').read_bytes())
    frozen = next(row for row in prior['models'] if row['channels'] == 9)
    if reference(frozen['initial_state']['path']) != frozen['initial_state']:
        raise ValueError('Original frozen nc9 state changed')
    constructor, unused_initializer = original.original_definitions(output)
    model = constructor(80, 4, 30, nc=9)
    model.load_state_dict(torch.load(frozen['initial_state']['path'], map_location='cpu', weights_only=True))
    model.eval()
    fingerprint = original.fingerprint(model)
    if fingerprint != frozen['fingerprint_before']:
        raise ValueError('Original weights/BN fingerprint mismatch')
    style = np.asarray(prior['style20'], np.float32)
    seeds = np.asarray(prior['seeds10'], np.uint32)
    request = [35, -21, 144, 288]
    bounds = frozen['full_reference']['latent_bounds']
    full_cpu = original.execute_canvas(model, bounds, (4096, 2048), style, seeds, torch.device('cpu'))
    x, y, width, height = request
    ox, oy = x-16*bounds[0], y-16*bounds[2]
    truth = full_cpu[:, :, oy:oy+height, ox:ox+width].clone()
    del full_cpu
    old_cpu = json.loads((evidence / 'cpu_worst_shape_diagnosis.json').read_bytes())
    expected_sha = next(row for row in old_cpu['records'] if row['channels'] == 9)['CPU_comparison']['reference_sha256']
    if hashlib.sha256(truth.numpy().tobytes()).hexdigest() != expected_sha:
        raise ValueError('Reconstructed existing CPU full-canvas truth changed')
    np.save(output / 'CPU_existing_truth.npy', truth.numpy(), allow_pickle=False)
    lo, hi = original.latent_bounds(x, width)
    top, bottom = original.latent_bounds(y, height)
    input_cpu = original.global_latent((lo, hi, top, bottom), (4096, 2048), style, seeds)
    protocol_blob = subprocess.check_output(['git', 'show', PROTOCOL + ':docs/research/20261230-k2-scene-capacity.md'], cwd=original.ROOT, timeout=10)
    report = {'protocol': {'commit': PROTOCOL, 'sha256': hashlib.sha256(protocol_blob).hexdigest()},
              'code': reference(__file__), 'original_qualification_code': reference(original.__file__),
              'source_manifest': reference(original.UPSTREAM / 'manifest.json'),
              'frozen_weights': frozen['initial_state'], 'fingerprint_before': fingerprint,
              'request': request, 'native_shape': [4096, 2048], 'latent_bounds': [lo, hi, top, bottom],
              'input_shape': list(input_cpu.shape), 'input_sha256': hashlib.sha256(input_cpu.numpy().tobytes()).hexdigest(),
              'CPU_existing_truth': reference(output / 'CPU_existing_truth.npy'),
              'CPU_truth_sha_matches_existing': True, 'CPU_preparation_seconds': time.monotonic()-started,
              'torch': torch.__version__, 'modes': [],
              'scope': 'One fixed F32 original bounded NetG input. No fallback full CUDA canvas, optimizer, source pixels, private inputs or other kernels.'}
    with original.gpu_lock('oegproc-spatial-single-backend-control', timeout_sec=5):
        free, total = torch.cuda.mem_get_info()
        if free < 2*GIB:
            raise MemoryError('Control requires2GiB free')
        torch.cuda.set_per_process_memory_fraction(min(2*GIB/total, 1.))
        model = model.cuda()
        tensor = input_cpu.cuda()
        old_enabled = torch.backends.cudnn.enabled
        try:
            for enabled in (True, False):
                if time.monotonic()-started > 52:
                    raise TimeoutError('Control52s inner boundary')
                torch.backends.cudnn.enabled = enabled
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.monotonic()
                try:
                    with torch.inference_mode():
                        canvas = model(tensor)
                        px, py = x-16*lo, y-16*top
                        value = canvas[:, :, py:py+height, px:px+width].clone()
                    torch.cuda.synchronize()
                    result = {'cudnn_enabled': enabled, 'flags': flags(), 'seconds': time.monotonic()-tick,
                              'output_dtype': str(value.dtype), 'comparison_to_existing_CPU_full': original.comparison(value, truth),
                              'resource': resource(output)}
                    del value, canvas
                except torch.cuda.OutOfMemoryError as error:
                    result = {'cudnn_enabled': enabled, 'flags': flags(), 'error': repr(error),
                              'scope': 'Fixed query fallback exceeded original resource; no smaller network or larger budget attempted'}
                    report['modes'].append(result)
                    json_write(output / 'control.json', report)
                    break
                report['modes'].append(result)
                json_write(output / 'control.json', report)
        finally:
            torch.backends.cudnn.enabled = old_enabled
        report['fingerprint_after'] = original.fingerprint(model)
        if report['fingerprint_after'] != fingerprint:
            raise ValueError('Backend control mutated weights/BN')
        report['resource'] = resource(output)
    report['seconds'] = time.monotonic()-started
    report['status'] = 'FROZEN_SINGLE_BACKEND_CONTROL_COMPLETE'
    json_write(output / 'control.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
