"""Synthetic qualification of the shared, archived-module direct G."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from contextlib import nullcontext

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
import numpy as np
import torch
from g_model import DirectG, build_original, features_numpy, noise_features_numpy, source_identity


def qualify(device):
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    started = time.monotonic()
    model = DirectG().to(device)
    original = build_original().to(device)
    original.load_state_dict(model.mlp.state_dict())
    features = torch.randn(2, 243, 8, 8, device=device, requires_grad=True)
    base = torch.full((2, 9, 8, 8), .5, device=device)
    activations = {}
    handles = []
    blocks = [('first', model.mlp.first_conv), *[(str(i), b) for i, b in enumerate(model.mlp.res_blocks)], ('last', model.mlp.last_conv)]
    for name, block in blocks:
        def hook(module, inputs, output, key=name):
            activations[key] = {'shape': list(output.shape), 'finite': bool(torch.isfinite(output).all())}
        handles.append(block.register_forward_hook(hook))
    raw = model.forward_head(features)
    same = torch.equal(raw, original(features))
    output = model(features, base)
    head_gradients = []
    for head in range(9):
        gradients = torch.autograd.grad(output[:, head].mean(), tuple(model.parameters()) + (features,), retain_graph=True)
        head_gradients.append({'head': head, 'all_finite': all(bool(torch.isfinite(g).all()) for g in gradients),
            'first_weight_norm': float(gradients[0].norm()), 'input_norm': float(gradients[-1].norm())})
    point = features.detach().permute(0, 2, 3, 1).reshape(-1, 243)
    point_raw = model.forward_head(point)
    tile_point_max = float((point_raw - raw.detach().permute(0, 2, 3, 1).reshape(-1, 9)).abs().max())
    zero = torch.zeros(2, 243, device=device)
    normal_test = model(zero, torch.tensor([[.5,.5,.5,.5,.5,.5,.5,.5,.5], [.5,.5,.5,1,1,.5,.5,.5,.5]], device=device))
    finite_zero_grad = torch.autograd.grad(normal_test.sum(), tuple(model.parameters()))
    inputs = {'style': np.arange(64, dtype=np.float32), 'matrices': np.tile(np.eye(2, dtype=np.int16)[None] * 16, (8,1,1)),
              'seeds': np.arange(24, dtype=np.uint32).reshape(8,3)}
    yy, xx = np.mgrid[-3:13, -5:11]
    xy = np.stack([xx.ravel(), yy.ravel()], axis=1)
    noise = noise_features_numpy(inputs, [2048,4096,9], xy)
    periodic = noise_features_numpy(inputs, [2048,4096,9], xy + [4096,-2048])
    context = np.arange(len(xy)*81, dtype=np.float32).reshape(-1,81)
    phase = np.zeros((len(xy),2), np.float32)
    merged = features_numpy(inputs['style'], noise, context, phase)
    order = (np.array_equal(merged[:,:64], np.broadcast_to(inputs['style'],(len(xy),64))) and
             np.array_equal(merged[:,64:112],noise[:,:,:,:2].reshape(-1,48)) and
             np.array_equal(merged[:,112:160],noise[:,:,:,2:].reshape(-1,48)) and
             np.array_equal(merged[:,160:241],context) and np.array_equal(merged[:,241:],phase))
    for handle in handles:
        handle.remove()
    report = {'protocol_commit': 'ef17843', 'scope': 'Synthetic model/operator only. No source fitting, optical quality, rate or client performance certificate.',
        'device': str(device), 'torch_version': torch.__version__, 'upstream': source_identity(),
        'parameter_count': sum(p.numel() for p in model.parameters()), 'state_shapes': {k:list(v.shape) for k,v in model.state_dict().items()},
        'original_module_forward_exact': same, 'called_blocks': activations, 'nine_head_gradients': head_gradients,
        'point_tile_max_error':tile_point_max, 'zero_normal_gradient_finite': all(bool(torch.isfinite(g).all()) for g in finite_zero_grad),
        'noise_periodic_exact': bool(np.array_equal(noise,periodic)), 'feature_order_exact': bool(order),
        'source_adaptations': ['private imports', 'Conv2d dilation bool True to numerically identical integer 1 for current Torch'],
        'seconds':time.monotonic()-started}
    report['pass'] = (report['parameter_count']==98441 and same and len(activations)==6 and order and
        report['noise_periodic_exact'] and report['zero_normal_gradient_finite'] and tile_point_max<1e-6 and
        all(g['all_finite'] and g['first_weight_norm']>0 and g['input_norm']>0 for g in head_gradients))
    if device == 'cuda':
        torch.cuda.synchronize()
        report['gpu_peak_allocated_B'] = torch.cuda.max_memory_allocated()
        report['gpu_peak_reserved_B'] = torch.cuda.max_memory_reserved()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true')
    args=parser.parse_args()
    out=TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230/g_model_qualification'
    out.mkdir(parents=True,exist_ok=True)
    os.environ['TORCH_HOME']=str(out/'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH']=str(out/'kernel_cache')
    if args.cuda:
        from oegproc.bc_tail import gpu_lock
        lock=gpu_lock('oegproc-direct-g-model-synthetic',timeout_sec=5)
    else:
        lock=nullcontext()
    with lock:
        report=qualify('cuda' if args.cuda else 'cpu')
    report['source_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ('g_model.py','g_model_qualification.py','stable_noise.py')}
    path=out/('gpu_report.json' if args.cuda else 'cpu_report.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(report,indent=2))
    if not report['pass']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
