"""Faithful original PSGAN NetG eval with globally indexed bounded inputs."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
import numpy as np
import torch
from torch import nn
from g_dataset import reference, rss_bytes
from joint_train import json_write
from stable_noise import pcg3d_numpy, verify_upstream

PROTOCOL = '8c36b9b070f466d473b31b82762a59ce12fcc201'
UPSTREAM = HERE / 'upstream/famos'
GIB = 2**30


def original_definitions(output):
    manifest = json.loads((UPSTREAM / 'manifest.json').read_bytes())
    for item in manifest['files']:
        if reference(UPSTREAM / item['file'])['sha256'] != item['lf_sha256']:
            raise ValueError('Archived original source changed')
    source = (UPSTREAM / 'network.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    selected = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in ('NetG', 'weights_init'):
            selected[node.name] = ast.get_source_segment(source, node)
    if set(selected) != {'NetG', 'weights_init'}:
        raise ValueError('Original selected definitions missing')
    namespace = {'torch': torch, 'nn': nn, 'norma': nn.BatchNorm2d,
                 'opt': types.SimpleNamespace(nBlocks=0)}
    for name in ('weights_init', 'NetG'):
        exec(compile(selected[name], str(UPSTREAM / 'network.py'), 'exec'), namespace)
    json_write(output / 'selected_definitions.json', {
        'original_manifest': reference(UPSTREAM / 'manifest.json'),
        'definitions': {name: {'source': text, 'sha256': hashlib.sha256(text.encode()).hexdigest()}
                        for name, text in selected.items()},
        'context': 'Original torch/nn/norma, opt.nBlocks=0; unrelated imports and command-line side effects not executed',
        'selected_math_edited': False})
    return namespace['NetG'], namespace['weights_init']


def latent_bounds(origin, count):
    if count < 1:
        raise ValueError('Empty output request')
    lo, hi = int(origin), int(origin) + int(count) - 1
    for unused in range(4):
        lo, hi = (lo - 2) // 2, (hi + 2) // 2
    return lo, hi


def global_latent(bounds, native_shape, style, seeds):
    left, right, top, bottom = bounds
    height, width = native_shape
    if height not in (2048, 4096) or width not in (2048, 4096):
        raise ValueError('Qualified periodic domain requires2K/4K axes')
    yy, xx = np.mgrid[top:bottom + 1, left:right + 1]
    xx, yy = xx % (width // 16), yy % (height // 16)
    noise = np.stack([(pcg3d_numpy(xx, yy, int(seed)) >> 16).astype(np.float32) * np.float32(2**-15) - np.float32(1)
                      for seed in seeds])
    values = np.concatenate([np.broadcast_to(style[:, None, None], (20, *xx.shape)), noise], axis=0)
    return torch.from_numpy(values.copy()[None])


def execute_canvas(model, bounds, shape, style, seeds, device):
    tensor = global_latent(bounds, shape, style, seeds).to(device)
    with torch.inference_mode():
        return model(tensor)


def query(model, request, shape, style, seeds, device):
    x, y, width, height = request
    left, right = latent_bounds(x, width)
    top, bottom = latent_bounds(y, height)
    canvas = execute_canvas(model, (left, right, top, bottom), shape, style, seeds, device)
    ox, oy = x - left * 16, y - top * 16
    value = canvas[:, :, oy:oy + height, ox:ox + width].clone()
    if value.shape[2:] != (height, width):
        raise ValueError('Computed latent context fails requested extent')
    return value, {'latent_bounds': [left, right, top, bottom],
                   'latent_shape': [bottom-top+1, right-left+1],
                   'input_F32_B': (bottom-top+1)*(right-left+1)*30*4,
                   'raw_canvas_shape': list(canvas.shape), 'native_origin_in_canvas': [ox, oy]}


def comparison(candidate, reference_value):
    a = candidate.detach().cpu().numpy()
    b = reference_value.detach().cpu().numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise FloatingPointError('Original eval produced nonfinite output')
    difference = np.abs(a.astype(np.float64)-b.astype(np.float64))
    index = np.unravel_index(int(difference.argmax()), difference.shape)
    return {'max_abs': float(difference[index]),
            'F32_bit_mismatches': int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
            'elements': int(a.size), 'worst_NCHW': list(map(int, index)),
            'candidate_at_worst': float(a[index]), 'reference_at_worst': float(b[index]),
            'candidate_sha256': hashlib.sha256(a.tobytes()).hexdigest(),
            'reference_sha256': hashlib.sha256(b.tobytes()).hexdigest()}


def fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def guard(output, device):
    resource = {'RSS_B': rss_bytes(), 'free_disk_B': shutil.disk_usage(output).free,
                'output_B': sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}
    if resource['RSS_B'] > 3*GIB or resource['free_disk_B'] < 40*GIB or resource['output_B'] > 32*2**20:
        raise RuntimeError('Spatial qualification CPU/disk boundary ' + str(resource))
    if device.type == 'cuda':
        resource.update(gpu_peak_allocated_B=torch.cuda.max_memory_allocated(),
                        gpu_peak_reserved_B=torch.cuda.max_memory_reserved())
        if max(resource['gpu_peak_allocated_B'], resource['gpu_peak_reserved_B']) > 2*GIB:
            raise RuntimeError('Spatial original GPU2GiB boundary')
    return resource


def support_table():
    rows = []
    for phase in range(16):
        lo, hi = latent_bounds(phase, 288)
        rows.append({'phase': phase, 'lo': lo, 'hi': hi, 'latent_count': hi-lo+1})
        if latent_bounds(phase-2048, 288) != (lo-128, hi-128):
            raise ValueError('Global latent period changes the support bounds')
    if max(row['latent_count'] for row in rows) != 23:
        raise ValueError('Unexpected all-phase spatial support bound')
    return rows


def qualification(output, device, report_tag=None):
    started = time.monotonic()
    constructor, initializer = original_definitions(output)
    verify_upstream()
    rng = np.random.default_rng(20261230)
    style = rng.uniform(-1, 1, 20).astype(np.float32)
    seeds = rng.integers(0, 2**32, 10, dtype=np.uint32)
    shape = (4096, 2048)
    requests = [[-17, -13, 48, 32], [3, 11, 32, 48]]
    if device.type == 'cuda':
        requests += [[-48+px, -32+py, 32, 48] for px in range(16) for py in range(16)]
        requests += [[-32+p, -32+(7*p)%16, 288, 288] for p in range(16)]
        requests += [[-35,-19,288,288], [221,-19,288,288], [-17,-9,288,160], [35,-21,144,288]]
    report = {'protocol': PROTOCOL, 'code': reference(__file__),
              'upstream_manifest': reference(UPSTREAM / 'manifest.json'),
              'style20': style.tolist(), 'seeds10': seeds.tolist(),
              'noise': 'Original qualified pcg3d_numpy high16 times2^-15 minus1, at global native16 latent coordinates moduloW/16,H/16',
              'PCG_source': reference(HERE/'stable_noise.py'), 'support_all16_phases': support_table(),
              'host': {'torch': torch.__version__, 'numpy': np.__version__, 'CPU_threads': torch.get_num_threads(),
                       'cudnn_benchmark': False, 'cudnn_deterministic': True,
                       'global_fp32_precision': torch.backends.fp32_precision,
                       'cudnn_fp32_precision': torch.backends.cudnn.fp32_precision,
                       'conv_fp32_precision': torch.backends.cudnn.conv.fp32_precision,
                       'matmul_fp32_precision': torch.backends.cuda.matmul.fp32_precision},
              'device': str(device), 'models': [],
              'training_source_audit': {'entry': 'PSGAN.py', 'default_batch_size':8, 'image_size':160,
                  'G': 'NetG(80,4,30); nc defaults3, constructor nc9 qualified separately',
                  'D': 'Discriminator(ndf80,nDepD4,ncIn3,bSigm=True); real/fake patch outputs',
                  'criterion': 'Default nn.BCELoss; opt.LS selects MSELoss, opt.WGAN selects mean-based WGAN criterion',
                  'initialization': 'Original weights_init: Conv weight N(0,.02), bias left at constructor value; BN weight N(1,.02), bias0',
                  'optimizer_not_executed': 'Original Adam lr.0002 betas(.5,.999), separate D/G',
                  'BN': 'Training batch/spatial statistics; source inference explicitly netG.eval() and then train(). This qualification stays eval/frozen.'},
              'scope': 'Unfitted original selected eval arithmetic and bounded query only. No PBR quality, compression, client ABI,24MiB or10ms certificate.'}
    for channels in (3,9):
        torch.manual_seed(20261230)
        model = constructor(80,4,30,nc=channels)
        model.apply(initializer)
        model.eval()
        state_path = output / ('initial_nc'+str(channels)+'.pt')
        if not state_path.exists():
            torch.save(model.state_dict(), state_path)
        else:
            preserved = torch.load(state_path, map_location='cpu', weights_only=True)
            for key,value in model.state_dict().items():
                if not torch.equal(value,preserved[key]):
                    raise ValueError('Original initialization changed on replay')
        model = model.to(device)
        before = fingerprint(model)
        min_x = min(r[0] for r in requests)
        min_y = min(r[1] for r in requests)
        max_x = max(r[0]+r[2]-1 for r in requests)
        max_y = max(r[1]+r[3]-1 for r in requests)
        left,right = latent_bounds(min_x,max_x-min_x+1)
        top,bottom = latent_bounds(min_y,max_y-min_y+1)
        bounds = (left-2,right+2,top-2,bottom+2)
        canvas = execute_canvas(model,bounds,shape,style,seeds,device)
        rows=[]
        for request in requests:
            if time.monotonic()-started > 165:
                raise TimeoutError('Spatial qualification165s inner boundary')
            actual,receipt = query(model,request,shape,style,seeds,device)
            x,y,width,height = request
            ox,oy=x-16*bounds[0],y-16*bounds[2]
            expected=canvas[:,:,oy:oy+height,ox:ox+width]
            rows.append({'request':request,'query':receipt,'comparison':comparison(actual,expected)})
        first = requests[0]
        actual,_=query(model,first,shape,style,seeds,device)
        shifted=[first[0]+shape[1],first[1]-shape[0],first[2],first[3]]
        periodic,_=query(model,shifted,shape,style,seeds,device)
        rectangle_shape=(2048,4096)
        rectangle,_=query(model,first,rectangle_shape,style,seeds,device)
        rectangle_periodic,_=query(model,[first[0]-4096,first[1]+2048,first[2],first[3]],rectangle_shape,style,seeds,device)
        # Re-evaluate first after all other calls to detect mutable BN/RNG/context.
        replay,_=query(model,first,shape,style,seeds,device)
        result={'channels':channels,'parameter_count':sum(p.numel() for p in model.parameters()),
                'initial_state':reference(state_path),'fingerprint_before':before,
                'full_reference':{'latent_bounds':list(bounds),'canvas_shape':list(canvas.shape),
                                  'scope':'Larger finite original canvas covering all requests plus guard; not whole2K/4K material'},
                'queries':rows,'periodicity':comparison(actual,periodic),
                'rectangular_periodicity':comparison(rectangle,rectangle_periodic),
                'request_replay':comparison(actual,replay)}
        if device.type=='cuda':
            a,_=query(model,[-35,-19,288,288],shape,style,seeds,device)
            b,_=query(model,[221,-19,288,288],shape,style,seeds,device)
            result['Halo32']=comparison(a[:,:,:,256:],b[:,:,:,:32])
        result['fingerprint_after']=fingerprint(model)
        if result['fingerprint_after']!=before:
            raise ValueError('Original eval mutated common weights/BN buffers')
        result['resource']=guard(output,device)
        report['models'].append(result)
        report['seconds']=time.monotonic()-started
        json_write(output/((report_tag or device.type)+'_report.json'),report)
        print(json.dumps({'channels':channels,'device':device.type,'queries':len(rows),
              'max_crop_abs':max(row['comparison']['max_abs'] for row in rows),
              'crop_bit_mismatches':sum(row['comparison']['F32_bit_mismatches'] for row in rows),
              'Halo32':result.get('Halo32'),'resource':result['resource']}),flush=True)
        del canvas,model
    report['status']='ORIGINAL_NC3_NC9_EVAL_BEHAVIOR_RECORDED'
    report['seconds']=time.monotonic()-started
    report['resource']=guard(output,device)
    json_write(output/((report_tag or device.type)+'_report.json'),report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('cpu','gpu'),required=True)
    parser.add_argument('--ieee',action='store_true',help='Use current Torch explicit IEEE convolution precision API')
    parser.add_argument('--output',default=str(TMP_GPU_PROBES_DIR/'k2_scene_capacity_20261230/spatial_original_qualification_v1'))
    args=parser.parse_args()
    output=Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Output outside authorized tmp_probes')
    output.mkdir(parents=True,exist_ok=True)
    os.environ['TORCH_HOME']=str(output/'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH']=str(output/'kernel_cache')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    if args.ieee:
        torch.backends.fp32_precision='ieee'
        torch.backends.cuda.matmul.fp32_precision='ieee'
        torch.backends.cudnn.fp32_precision='ieee'
        torch.backends.cudnn.conv.fp32_precision='ieee'
    else:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if args.stage=='gpu':
        if not (output/'cpu_report.json').exists():
            raise ValueError('CPU original qualification must precedeGPU')
        with gpu_lock('oegproc-original-psgan-qualification',timeout_sec=5):
            free,total=torch.cuda.mem_get_info()
            if free<2*GIB: raise MemoryError('GPU free<2GiB')
            torch.cuda.set_per_process_memory_fraction(min(2*GIB/total,1.))
            qualification(output,torch.device('cuda'),'cuda_ieee' if args.ieee else None)
    else:
        qualification(output,torch.device('cpu'))


if __name__=='__main__': main()
