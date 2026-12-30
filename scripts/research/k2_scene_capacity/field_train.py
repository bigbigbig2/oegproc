"""Recoverable source-only training of one shared native-coordinate field."""
from __future__ import annotations

import argparse
import hashlib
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
from oegproc.bc_tail import gpu_lock
import numpy as np
import torch
from g_dataset import reference, rss_bytes, writer_lock
from g_train import NativeReaders, reconcile_draw_log
from g_model import NoiseTileCache
from joint_train import (checkpoint, constants, draw_owner, geometry_statistics,
                         initialize_inputs, json_write, state_fingerprint)

FORMAT = 'oegproc-shared-leaf-field-training-v1'
PROTOCOL = '0008a89e95accc652e17f385f4cc22085a04a0c8'
MODEL_COMMIT = 'f2ec35768de47872b5d062f1c3e0c5db4f207272'
NATIVE_SHA = '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689'
TOTAL_UPDATES = 8192
GIB = 2**30


def code_identity():
    names = ('field_train.py', 'field_source_scale.py', 'field_model.py', 'field_numpy.py',
             'field_loss.py', 'field_scalar.py', 'field_scalar_reference.py', 'field_scalar_torch.py',
             'g_physics.py', 'g_model.py', 'stable_noise.py', 'joint_model.py',
             'joint_conditions.py', 'joint_constants.py', 'g_dataset.py', 'g_train.py', 'joint_train.py')
    return {name: reference(HERE / name) for name in names}


def guard(output):
    resource = {'RSS_B': rss_bytes(), 'disk_free_B': shutil.disk_usage(output).free,
                'output_B': sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),
                'gpu_peak_allocated_B': torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_B': torch.cuda.max_memory_reserved()}
    if resource['RSS_B'] > 3 * GIB or resource['disk_free_B'] < 40 * GIB or resource['output_B'] > 2 * GIB:
        raise RuntimeError('Field CPU/disk resource boundary ' + str(resource))
    if max(resource['gpu_peak_allocated_B'], resource['gpu_peak_reserved_B']) > 5 * GIB:
        raise RuntimeError('Field GPU5GiB resource boundary')
    return resource


def noise_inputs(raw):
    """Pack native noise in its qualified feature order and preserve raw anchors."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (128 * 128, 8, 3, 4):
        raise ValueError('Expected full native128 qualified noise')
    grid = raw.reshape(128, 128, 8, 3, 4)
    anchors = grid[::4, ::4].reshape(1024, 8, 3, 4)
    ordered = np.concatenate([raw[..., :2].reshape(16384, 48),
                              raw[..., 2:].reshape(16384, 48)], axis=1)
    leaves = ordered.reshape(32, 4, 32, 4, 96).transpose(0, 2, 1, 3, 4).reshape(1024, 16, 96)
    return anchors, leaves


def boundary_statistics(value):
    from field_loss import physical10
    fields = physical10(value.detach())
    dx = fields[:, :, :, 1:] - fields[:, :, :, :-1]
    dy = fields[:, :, 1:, :] - fields[:, :, :-1, :]
    bx = torch.arange(127, device=value.device) % 4 == 3
    by = torch.arange(127, device=value.device) % 4 == 3
    boundary = torch.cat([dx[:, :, :, bx].flatten(2), dy[:, :, by, :].flatten(2)], dim=2)
    interior = torch.cat([dx[:, :, :, ~bx].flatten(2), dy[:, :, ~by, :].flatten(2)], dim=2)
    return {'boundary_RMS_physical10': boundary.square().mean((0, 2)).sqrt().cpu().tolist(),
            'interior_RMS_physical10': interior.square().mean((0, 2)).sqrt().cpu().tolist()}


def scalar_statistics(diag):
    scalar = diag['scalar']
    return {'mass_error_max': float(scalar['mass_error'].detach().abs().max()),
            'stable_residual_max': float(scalar['stable_residual'].detach().abs().max()),
            'interior_groups_channels': int(scalar['interior'].sum()),
            'alpha_interior_groups': int(diag['scalar_interior'][:, 6].sum()),
            'stalled_groups_channels': int(scalar['stalled'].sum()),
            'budget_exhausted_groups_channels': int(scalar['budget_exhausted'].sum()),
            'minimum_tail': float(scalar['minimum_tail'].detach().min())}


def run(args):
    from joint_conditions import Reader
    from field_model import FieldG, features_numpy, groups_to_nchw
    from field_loss import FieldSourceLoss
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        raise ValueError('Field output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_HOME'] = str(output / 'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH'] = str(output / 'kernel_cache')
    native_path = Path(args.native_manifest).resolve()
    if reference(native_path)['sha256'] != NATIVE_SHA:
        raise ValueError('Field native manifest differs')
    native_manifest = json.loads(native_path.read_bytes())
    conditions_path = Path(args.conditions).resolve()
    condition_manifest = json.loads(conditions_path.read_bytes())
    if not condition_manifest.get('complete_cohort'):
        raise ValueError('Full paid root58 conditions required')
    constant_path = Path(args.constants).resolve()
    scale_path = Path(args.source_scale).resolve()
    scale = json.loads(scale_path.read_bytes())
    if scale.get('format') != 'OEG_FIELD_SOURCE_SCALE_V1' or not scale.get('complete_cohort'):
        raise ValueError('Full corrected source scale required')
    if scale['identity']['native_manifest'] != reference(native_path):
        raise ValueError('Source scale/native manifest identity differs')
    if scale['identity'].get('scale10_semantics') != 'denominator max(std_F64,1e-4); strict constant axes1':
        raise ValueError('Source scale has incorrect units')
    dataset_identity = {'conditions_manifest': reference(conditions_path),
        'native_manifest': reference(native_path), 'native_identity': native_manifest['identity'],
        'constants_packet': reference(constant_path),
        'constants_cohort_manifest': reference(constant_path.with_name('cohort.json')),
        'source_scale': reference(scale_path), 'source_scale_identity': scale['identity']}
    blob = subprocess.check_output(['git', 'show', PROTOCOL + ':docs/research/20261230-k2-scene-capacity.md'], cwd=ROOT, timeout=15)
    protocol = {'commit': PROTOCOL, 'sha256': hashlib.sha256(blob).hexdigest()}
    codes = code_identity()
    frozen_names = ('field_model.py', 'field_numpy.py', 'field_loss.py', 'field_source_scale.py',
                    'field_scalar.py', 'field_scalar_torch.py')
    for name in frozen_names:
        original = subprocess.check_output(['git', 'show', MODEL_COMMIT + ':scripts/research/k2_scene_capacity/' + name], cwd=ROOT, timeout=15)
        if hashlib.sha256(original).hexdigest() != codes[name]['sha256']:
            raise ValueError('Frozen field source changed ' + name)
    if codes['field_source_scale.py'] != scale['identity']['code']['field_source_scale.py']:
        raise ValueError('Source scale producer differs from frozen scale identity')
    reader = Reader(conditions_path, verify_files=False)
    wanted = {row['material']: row for row in native_manifest['materials']}
    if reader.materials != wanted:
        raise ValueError('Paid field bindings differ from native source')
    constant = constants(constant_path)
    all_owners = sorted({row['owner'] for row in wanted.values()})
    owners = [owner for owner in all_owners if not bool(constant[owner]['mask'].all())]
    if len(owners) != 57 or len(all_owners) != 58 or set(map(int, scale['owners'])) != set(all_owners):
        raise ValueError('Expected58 source owners and57 optimization owners')
    consumers = {owner: [row for row in wanted.values() if row['owner'] == owner] for owner in owners}
    free_gpu, total_gpu = torch.cuda.mem_get_info()
    if free_gpu < 5 * GIB:
        raise RuntimeError('Insufficient free GPU memory for field stage')
    torch.cuda.set_per_process_memory_fraction(min(5 * GIB / total_gpu, 1.))
    model = FieldG().cuda()
    if sum(value.numel() for value in model.parameters()) != 283529:
        raise ValueError('Unexpected shared body/head capacity')
    inputs = initialize_inputs(owners)
    rng = np.random.default_rng(20261230)
    sampler = {'permutation': [], 'cursor': 0, 'cycle': -1}
    owner_updates = {owner: 0 for owner in owners}
    step = 0
    last_sample = None
    restored = None
    latest, previous, initial = (output / name for name in ('latest.pt', 'previous.pt', 'initial.pt'))
    resume = latest if latest.exists() else previous if previous.exists() else initial
    if args.resource_only and resume.exists():
        raise ValueError('Resource point requires isolated fresh output')
    if not args.resource_only and resume.exists():
        restored = torch.load(resume, map_location='cpu', weights_only=False)
        for key, expected in [('format', FORMAT), ('protocol', protocol), ('code_identity', codes),
                              ('dataset_identity', dataset_identity)]:
            if restored[key] != expected:
                raise ValueError('Field resume identity mismatch ' + key)
        model.load_state_dict(restored['model_state'], strict=True)
        inputs = restored['owner_inputs']
        step = int(restored['step'])
        sampler, owner_updates = restored['sampler'], restored['owner_updates']
        last_sample = restored['last_sample']
        rng.bit_generator.state = restored['rng']['sampling']
    if set(inputs) != set(owners) or set(owner_updates) != set(owners) or sum(owner_updates.values()) != step:
        raise ValueError('Field owner optimizer state differs')
    for item in inputs.values():
        item['style'] = torch.nn.Parameter(item['style'].cuda())
        item['matrices'] = item['matrices'].cpu()
        item['seeds'] = item['seeds'].cpu()
    optimizer = torch.optim.Adam(list(model.parameters()) + [inputs[owner]['style'] for owner in owners],
                                 lr=1e-4, weight_decay=1e-4)
    if restored is not None:
        optimizer.load_state_dict(restored['optimizer'])
    loss_fn = FieldSourceLoss(scale_path).cuda()
    loss_identity = loss_fn.source_identity()
    if restored is not None:
        if restored['loss_identity'] != loss_identity:
            raise ValueError('Field source objective changed')
        torch.set_rng_state(restored['rng']['torch_cpu'])
        torch.cuda.set_rng_state_all(restored['rng']['torch_cuda'])
    blocks = [('body.first_conv', model.body.first_conv)]
    blocks += [('body.res_blocks.' + str(i), block) for i, block in enumerate(model.body.res_blocks)]
    blocks += [('head.first_conv', model.head.first_conv)]
    support = {name: torch.zeros((57, block.layer.out_channels), dtype=torch.bool, device='cuda') for name, block in blocks}
    if restored is not None:
        for name in support:
            support[name].copy_(restored['activation_support'][name].cuda())
    active_owner = [None]
    positions = {owner: index for index, owner in enumerate(owners)}
    hooks = []
    for name, block in blocks:
        def observe(module, arguments, value, key=name):
            if active_owner[0] is not None:
                support[key][active_owner[0]] |= (value.detach() > 0).any(dim=(0, 2, 3))
        hooks.append(block.register_forward_hook(observe))
    if not args.resource_only:
        resource = json.loads(Path(args.resource_receipt).read_bytes())
        if not resource['finite_and_constant_exact'] or resource['optimizer_steps_executed'] != 0:
            raise ValueError('Field resource point did not pass')
        for key, expected in [('dataset_identity', dataset_identity), ('code_identity', codes), ('loss_identity', loss_identity)]:
            if resource[key] != expected:
                raise ValueError('Resource qualification differs ' + key)
        reconcile_draw_log(output, step)
    native = NativeReaders(native_manifest['cache_owners'])
    noise_cache = NoiseTileCache(capacity_bytes=32 * 1024**2)
    fingerprint = state_fingerprint(model, inputs) if args.resource_only else None
    resource_owners = [int(value) for value in args.resource_owners.split(',')] if args.resource_only else []
    if args.resource_only and (len(resource_owners) != 2 or not set(resource_owners).issubset(owners)):
        raise ValueError('Resource point requires exactly2 nonconstant owners')
    samples_path = output / ('resource_samples.jsonl' if args.resource_only else 'samples.jsonl')
    resource_samples = []
    started = time.monotonic()
    peak_rss = 0
    sample = None

    def state():
        return {'format': FORMAT, 'model_state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
            'owner_inputs': {owner: {key: value.detach().cpu() for key, value in item.items()} for owner, item in inputs.items()},
            'step': step, 'protocol': protocol, 'code_identity': codes, 'dataset_identity': dataset_identity,
            'loss_identity': loss_identity, 'optimizer': optimizer.state_dict(),
            'rng': {'sampling': rng.bit_generator.state, 'torch_cpu': torch.get_rng_state(),
                    'torch_cuda': torch.cuda.get_rng_state_all()},
            'sampler': sampler, 'owner_updates': owner_updates, 'last_sample': last_sample,
            'activation_owner_order': owners,
            'activation_support': {name: value.cpu() for name, value in support.items()},
            'config': {'updates':8192, 'seed':20261230, 'tile':128, 'checkpoint_every':64,
                'optimizer':'torch.optim.Adam', 'lr':1e-4, 'weight_decay':1e-4,
                'float32_matmul_precision':'highest', 'cuda_matmul_allow_tf32':False, 'cudnn_allow_tf32':False,
                'torch_num_threads':2, 'sampling':'Uniform shuffled57owner cycles; one restored RNG includes patch draws'}}

    try:
        if not args.resource_only and not initial.exists():
            if step != 0:
                raise ValueError('Missing initial field checkpoint')
            checkpoint(output, 'initial.pt', state())
        with samples_path.open('a', encoding='utf-8', newline='\n') as log:
            while (len(resource_samples) < 2 if args.resource_only else step < TOTAL_UPDATES):
                if time.monotonic() - started >= args.segment_seconds:
                    if args.resource_only:
                        raise TimeoutError('Field resource point timed out')
                    break
                peak_rss = max(peak_rss, guard(output)['RSS_B'])
                index = len(resource_samples) if args.resource_only else step
                owner = resource_owners[index] if args.resource_only else draw_owner(sampler, owners, rng)
                choices = consumers[owner]
                row = choices[int(rng.integers(len(choices)))]
                height, width, _ = row['native_shape']
                tx, ty = int(rng.integers(math.ceil(width / 128))), int(rng.integers(math.ceil(height / 128)))
                sample = {'step':step, 'owner':owner, 'material':row['material'], 'tile':[tx,ty],
                    'source_sha':row['source_sha'], 'group':row['source_semantics']['group'],
                    'cycle':sampler['cycle'], 'cycle_cursor':sampler['cursor']}
                tick = time.monotonic()
                yy, xx = np.mgrid[ty*32:(ty+1)*32, tx*32:(tx+1)*32]
                xy = np.stack([xx.ravel()*4, yy.ravel()*4], axis=1)
                condition = reader.query(row['material'], xy)
                root_tensor = torch.from_numpy(condition['root10']).cuda()
                noise_data = {name:inputs[owner][name].numpy() for name in ('matrices','seeds')}
                raw_noise = noise_cache.get(noise_data, row['native_shape'], tx*128, ty*128)
                anchor_noise, leaves = noise_inputs(raw_noise)
                fixed = features_numpy(np.zeros(64,np.float32), anchor_noise, condition['context90'])
                fixed_tensor = torch.from_numpy(fixed[:,64:].copy()).cuda()
                style = inputs[owner]['style'][None].expand(1024,64)
                features = torch.cat([style,fixed_tensor],dim=1)
                leaf_tensor = torch.from_numpy(leaves.copy()).cuda()
                source = native.get(owner).tile(tx,ty)['values']
                target = torch.from_numpy(source.transpose(2,0,1).copy()[None]).cuda()
                mask = constant[owner]['mask'].cuda()
                exact = constant[owner]['native'].cuda()
                optimizer.zero_grad(set_to_none=True)
                active_owner[0] = positions[owner]
                values, diag = model(features, root_tensor, leaf_tensor, mask, exact)
                diag['body64'].retain_grad()
                diag['raw_leaf9'].retain_grad()
                candidate = groups_to_nchw(values,128,128)
                expected = exact.clone()
                expected[3:5] = (expected[3:5]+1)*.5
                if not torch.equal(values[:,:,mask],expected[mask][None,None].expand(1024,16,-1)):
                    raise ValueError('Field changed exact native constant')
                sample['patch_rng_before'] = rng.bit_generator.state
                loss, terms = loss_fn(candidate,target,row['source_semantics'],owner,rng,diag,mask)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite field source loss')
                loss.backward()
                parameters = list(model.named_parameters()) + [('style',inputs[owner]['style'])]
                if any(value.grad is not None and not bool(torch.isfinite(value.grad).all()) for _,value in parameters):
                    raise FloatingPointError('Nonfinite field shared/style gradient')
                raw_grad, body_grad = diag['raw_leaf9'].grad, diag['body64'].grad
                if raw_grad is None or body_grad is None or not bool(torch.isfinite(raw_grad).all() & torch.isfinite(body_grad).all()):
                    raise FloatingPointError('Invalid field raw/body retained gradient')
                sample.update({'loss':float(loss.detach()),'terms':{key:float(value.detach()) for key,value in terms.items()},
                    'gradients':{name:float(value.grad.detach().norm()) if value.grad is not None else None for name,value in parameters},
                    'body64_gradient_norm':float(body_grad.norm()),'normal2_gradient_norm':float(raw_grad[:,:,:2].norm()),
                    'scalar7_gradient_norm':float(raw_grad[:,:,2:].norm()),'style_norm':float(inputs[owner]['style'].detach().norm()),
                    'constant_mask9':mask.cpu().tolist(),'constant_fields_exact':True,
                    'geometry':geometry_statistics(diag),'scalar':scalar_statistics(diag),
                    'source_boundaries':boundary_statistics(target),'candidate_boundaries':boundary_statistics(candidate),
                    'read_receipt':condition['read_receipt']})
                torch.cuda.synchronize()
                sample['seconds'] = time.monotonic()-tick
                sample['updated'] = not args.resource_only
                if args.resource_only:
                    resource_samples.append(sample)
                else:
                    optimizer.step()
                    step += 1
                    owner_updates[owner] += 1
                    last_sample = sample
                log.write(json.dumps(sample,allow_nan=False)+'\n')
                log.flush()
                peak_rss = max(peak_rss,guard(output)['RSS_B'])
                if not args.resource_only and step % 64 == 0:
                    os.fsync(log.fileno())
                    checkpoint(output,'latest.pt',state(),rotate=True)
            if not args.resource_only:
                log.flush()
                os.fsync(log.fileno())
                checkpoint(output,'latest.pt',state(),rotate=True)
    except BaseException as error:
        failure = {'step':step,'error':repr(error),'sample':sample,'dataset_identity':dataset_identity,
                   'protocol':protocol,'code_identity':codes,'last_committed_resume':str(resume)}
        try:
            failure['diagnostic_state'] = checkpoint(output,'failure_state_'+str(time.time_ns())+'.pt',state())
        except BaseException as snapshot_error:
            failure['diagnostic_state_error'] = repr(snapshot_error)
        json_write(output/('failure_'+str(time.time_ns())+'.json'),failure)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        native.close()
        reader.close()
    sharing = {name:(value.sum(0)>=2).sum().item() for name,value in support.items()}
    report = {'status':'SEGMENT_COMPLETE','step':step,'seconds':time.monotonic()-started,
        'peak_sampled_RSS_B':peak_rss,'resource':guard(output),'dataset_identity':dataset_identity,
        'protocol':protocol,'code_identity':codes,'loss_identity':loss_identity,'owner_updates':owner_updates,
        'source_bindings_declared':len(wanted),'units_active_in_at_least_two_owners_by_layer':sharing,
        'activation_support_owner_counts':{name:value.sum(0).cpu().tolist() for name,value in support.items()},
        'noise_cache':{'hits':noise_cache.hits,'misses':noise_cache.misses,'bytes':noise_cache.bytes}}
    if args.resource_only:
        if fingerprint != state_fingerprint(model,inputs):
            raise ValueError('Resource point changed shared/owner state')
        report.update(status='TWO_OWNER_FIELD_RESOURCE_PASS',finite_and_constant_exact=True,
                      optimizer_steps_executed=0,state_unchanged=True,samples=resource_samples)
        json_write(output/'resource_report.json',report)
    else:
        if step == TOTAL_UPDATES:
            counts=list(owner_updates.values())
            if counts.count(144)!=41 or counts.count(143)!=16:
                raise ValueError('Field owner schedule counts differ')
            from joint_train import publish
            publish(output/'frozen_step_8192.pt',latest.read_bytes())
            report.update(status='REGISTERED8192_FIELD_UPDATES_COMPLETE',final_checkpoint=reference(output/'frozen_step_8192.pt'))
        json_write(output/('segment_step_'+str(step)+'.json'),report)
        json_write(output/'segment_report.json',report)
    print(json.dumps({key:report[key] for key in ('status','step','seconds','resource')}),flush=True)


def main():
    base = TMP_GPU_PROBES_DIR/'k2_scene_capacity_20261230'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions',default=str(base/'joint_conditions_v1/bundle/manifest.json'))
    parser.add_argument('--native-manifest',default=str(base/'g_data_full_v1/manifest.json'))
    parser.add_argument('--constants',default=str(base/'joint_constants_v1/bundle/constants.bin'))
    parser.add_argument('--source-scale',default=str(base/'field_source_scale_v2/manifest.json'))
    parser.add_argument('--resource-receipt',default=str(base/'field_training_resource_v2/resource_report.json'))
    parser.add_argument('--resource-only',action='store_true')
    parser.add_argument('--resource-owners',default='5,207')
    parser.add_argument('--output')
    parser.add_argument('--segment-seconds',type=float,default=300.)
    args=parser.parse_args()
    if not 0 < args.segment_seconds <= 300:
        parser.error('Field segment must be at most300s')
    args.output=args.output or str(base/('field_training_resource_v2' if args.resource_only else 'field_training_v2'))
    output=Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Field output outside authorized tmp_probes')
    output.mkdir(parents=True,exist_ok=True)
    with writer_lock(output),gpu_lock('oegproc-field-resource' if args.resource_only else 'oegproc-field-training',timeout_sec=5):
        run(args)


if __name__ == '__main__':
    main()
