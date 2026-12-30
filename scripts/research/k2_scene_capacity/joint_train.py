"""Recoverable source-only fitting of one shared joint16 generator.

Only the declared paid root10 condition, paid whole-owner constants and
verified offline native cache are consumed. Resource-only uses fresh state,
performs backward without Adam updates, and never publishes training state.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
import numpy as np
import torch
from g_dataset import reference, rss_bytes, writer_lock
from g_train import NativeReaders, reconcile_draw_log
from g_model import noise_features_numpy
from joint_constants import parse_packet

FORMAT = 'oegproc-joint16-training-v1'
PROTOCOL = '9b895470266f59316a5993bf9baae9bdac7a2d2e'
NATIVE_SHA = '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689'
GIB = 1024 ** 3
TOTAL_UPDATES = 8192
MODEL_COMMIT = '49ee793'


def replace_with_retry(source, destination):
    for attempt in range(6):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * 2**attempt)


def publish(path, data):
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    replace_with_retry(temporary, path)


def json_write(path, value):
    publish(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def code_identity():
    names = ('joint_train.py', 'joint_model.py', 'joint_numpy.py', 'joint_conditions.py',
             'joint_constants.py', 'joint_source.py', 'stereographic_joint.py', 'centroid_tree.py',
             'g_model.py', 'g_train.py', 'g_dataset.py', 'g_losses.py', 'g_physics.py', 'stable_noise.py')
    return {name: reference(HERE / name) for name in names}


def guard(output):
    resident = rss_bytes()
    free = shutil.disk_usage(output).free
    used = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    if resident > 3 * GIB or free < 40 * GIB or used > 2 * GIB:
        raise RuntimeError(f'Joint resource limit RSS={resident} free={free} output={used}')
    if torch.cuda.max_memory_allocated() > 5 * GIB or torch.cuda.max_memory_reserved() > 5 * GIB:
        raise RuntimeError('Joint GPU working set exceeds5GiB')
    return {'RSS_B': resident, 'disk_free_B': free, 'output_B': used,
            'gpu_peak_allocated_B': torch.cuda.max_memory_allocated(),
            'gpu_peak_reserved_B': torch.cuda.max_memory_reserved()}


class AnchorNoise:
    def __init__(self):
        self.items = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, inputs, shape, owner, tx, ty, anchors):
        key = (owner, tx, ty)
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        data = {name: inputs[name].detach().cpu().numpy() for name in ('matrices', 'seeds')}
        value = noise_features_numpy(data, shape, anchors)
        while self.bytes + value.nbytes > 16 * 1024 ** 2:
            _, old = self.items.popitem(last=False)
            self.bytes -= old.nbytes
        self.items[key] = value
        self.bytes += value.nbytes
        return value


def constants(path):
    parsed = parse_packet(path)
    result = {}
    for row in parsed['owners']:
        mask = torch.zeros(9, dtype=torch.bool)
        values = torch.zeros(9, dtype=torch.float32)
        for field in row['fields']:
            mask[field['channel']] = True
            values[field['channel']] = field['value']
        result[row['owner']] = {'mask': mask, 'native': values}
    return result


def initialize_inputs(owners):
    generator = torch.Generator().manual_seed(20261230)
    return {owner: {'style': torch.rand(64, generator=generator) * 2 - 1,
                    'matrices': torch.eye(2, dtype=torch.int16).repeat(8, 1, 1) * 16,
                    'seeds': torch.randint(0, 2**32, (8, 3), generator=generator, dtype=torch.int64)}
            for owner in sorted(owners)}


def draw_owner(sampler, owners, rng):
    if sampler['cursor'] == len(sampler['permutation']):
        sampler['permutation'] = rng.permutation(owners).tolist()
        sampler['cursor'] = 0
        sampler['cycle'] += 1
    owner = sampler['permutation'][sampler['cursor']]
    sampler['cursor'] += 1
    return owner


def state_fingerprint(model, inputs):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    for owner, values in sorted(inputs.items()):
        digest.update(str(owner).encode())
        for name, value in values.items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def boundary_statistics(value):
    from g_physics import joint10
    fields = joint10(value.detach())
    dx = fields[:, :, :, 1:] - fields[:, :, :, :-1]
    dy = fields[:, :, 1:, :] - fields[:, :, :-1, :]
    bx = torch.arange(dx.shape[3], device=value.device) % 4 == 3
    by = torch.arange(dy.shape[2], device=value.device) % 4 == 3
    boundary = torch.cat([dx[:, :, :, bx].flatten(2), dy[:, :, by, :].flatten(2)], dim=2)
    interior = torch.cat([dx[:, :, :, ~bx].flatten(2), dy[:, :, ~by, :].flatten(2)], dim=2)
    return {'boundary_RMS_joint10': boundary.square().mean((0, 2)).sqrt().cpu().tolist(),
            'interior_RMS_joint10': interior.square().mean((0, 2)).sqrt().cpu().tolist()}


def geometry_statistics(diag):
    values = diag['lambda'].detach()
    budget = diag['source_p_rms'].detach()
    actual = diag['actual_p_rms'].detach()
    positive = budget > 0
    ratio = actual[positive] / budget[positive]
    return {'lambda_min': float(values.min()), 'lambda_mean': float(values.mean()),
            'lambda_max': float(values.max()), 'lambda_less_than_one': int((values < 1).sum()),
            'source_sigma_positive_groups': int(positive.sum()),
            'source_sigma_zero_groups': int((~positive).sum()),
            'actual_to_budget_RMS_min': float(ratio.min()) if len(ratio) else None,
            'actual_to_budget_RMS_mean': float(ratio.mean()) if len(ratio) else None,
            'actual_p_RMS_mean': float(actual.mean()), 'source_p_RMS_mean': float(budget.mean())}


def checkpoint(output, name, state, rotate=False):
    journal = output / 'checkpoint_writes.jsonl'
    written = sum(json.loads(line)['bytes'] for line in journal.read_text().splitlines()) if journal.exists() else 0
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data = buffer.getvalue()
    if written + len(data) > 2 * GIB:
        raise RuntimeError('Cumulative checkpoint writes exceed2GiB')
    path = output / name
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if rotate and path.exists():
        replace_with_retry(path, output / 'previous.pt')
    replace_with_retry(temporary, path)
    receipt = {'path': str(path), 'step': state['step'], 'bytes': len(data),
               'sha256': hashlib.sha256(data).hexdigest(), 'cumulative_written_B': written + len(data)}
    with journal.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(receipt) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    if name == 'latest.pt':
        json_write(output / 'latest.json', receipt)
    return receipt


def run(args):
    from joint_conditions import Reader
    from joint_model import JointG, features_numpy, groups_to_nchw
    from g_losses import GSourceLoss
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        raise ValueError('Joint output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_HOME'] = str(output / 'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH'] = str(output / 'kernel_cache')
    native_path = Path(args.native_manifest).resolve()
    if reference(native_path)['sha256'] != NATIVE_SHA:
        raise ValueError('Unexpected native manifest')
    native_manifest = json.loads(native_path.read_bytes())
    conditions_path = Path(args.conditions).resolve()
    manifest = json.loads(conditions_path.read_bytes())
    if manifest.get('format') != 'OEG_JOINT_ROOT10_BUNDLE_V1' or not manifest.get('complete_cohort'):
        raise ValueError('Full58 joint root bundle is not ready')
    constant_path = Path(args.constants).resolve()
    cohort_path = constant_path.with_name('cohort.json')
    identity = {'conditions_manifest': reference(conditions_path), 'native_manifest': reference(native_path),
        'native_identity': native_manifest['identity'], 'constants_packet': reference(constant_path),
        'constants_cohort_manifest': reference(cohort_path)}
    protocol_blob = subprocess.check_output(['git', 'show', PROTOCOL + ':docs/research/20261230-k2-scene-capacity.md'], cwd=ROOT, timeout=15)
    protocol = {'commit': PROTOCOL, 'sha256': hashlib.sha256(protocol_blob).hexdigest()}
    codes = code_identity()
    for name in ('joint_model.py', 'joint_numpy.py', 'joint_constants.py'):
        frozen = subprocess.check_output(['git', 'show', MODEL_COMMIT + ':scripts/research/k2_scene_capacity/' + name], cwd=ROOT, timeout=15)
        if hashlib.sha256(frozen).hexdigest() != codes[name]['sha256']:
            raise ValueError('Joint frozen source changed ' + name)
    reader = Reader(conditions_path, verify_files=False)
    wanted = {row['material']: row for row in native_manifest['materials']}
    if reader.materials != wanted:
        raise ValueError('Paid root binding/source semantics differ from native manifest')
    constant = constants(constant_path)
    all_owners = sorted({row['owner'] for row in wanted.values()})
    owners = [owner for owner in all_owners if not bool(constant[owner]['mask'].all())]
    if len(all_owners) != 58 or len(owners) != 57:
        raise ValueError('Expected58 source owners with57 actual optimizer owners')
    consumers = {owner: [row for row in wanted.values() if row['owner'] == owner] for owner in owners}
    free_gpu, total_gpu = torch.cuda.mem_get_info()
    if free_gpu < 5 * GIB:
        raise RuntimeError('Insufficient free GPU memory for bounded joint stage')
    torch.cuda.set_per_process_memory_fraction(min(5 * GIB / total_gpu, 1.))
    model = JointG().cuda()
    if sum(value.numel() for value in model.parameters()) != 296841:
        raise ValueError('Unexpected shared joint model capacity')
    inputs = initialize_inputs(owners)
    rng = np.random.default_rng(20261230)
    sampler = {'permutation': [], 'cursor': 0, 'cycle': -1}
    owner_updates = {owner: 0 for owner in owners}
    step = 0
    last_sample = None
    restored = None
    latest = output / 'latest.pt'
    previous = output / 'previous.pt'
    resume = latest if latest.exists() else previous if previous.exists() else output / 'initial.pt'
    if args.resource_only and (resume.exists() or (output / 'initial.pt').exists()):
        raise ValueError('Resource-only must use an isolated fresh directory')
    if not args.resource_only and resume.exists():
        restored = torch.load(resume, map_location='cpu', weights_only=False)
        for key, expected in [('format', FORMAT), ('dataset_identity', identity), ('protocol', protocol), ('code_identity', codes)]:
            if restored[key] != expected:
                raise ValueError('Joint resume identity mismatch ' + key)
        model.load_state_dict(restored['model_state'], strict=True)
        inputs = restored['owner_inputs']
        step = int(restored['step'])
        sampler = restored['sampler']
        owner_updates = restored['owner_updates']
        last_sample = restored['last_sample']
        rng.bit_generator.state = restored['rng']['sampling']
    if set(inputs) != set(owners) or set(owner_updates) != set(owners) or sum(owner_updates.values()) != step:
        raise ValueError('Owner input/update state differs from actual owner set')
    for item in inputs.values():
        item['style'] = torch.nn.Parameter(item['style'].cuda())
        item['matrices'] = item['matrices'].cpu()
        item['seeds'] = item['seeds'].cpu()
    optimizer = torch.optim.Adam(list(model.parameters()) + [inputs[owner]['style'] for owner in owners],
                                 lr=1e-4, weight_decay=1e-4)
    if restored is not None:
        optimizer.load_state_dict(restored['optimizer'])
    loss_fn = GSourceLoss(args.weights).cuda()
    loss_identity = loss_fn.source_identity()
    if restored is not None:
        if restored['loss_identity'] != loss_identity:
            raise ValueError('Joint loss/VGG/source proxy changed across resume')
        torch.set_rng_state(restored['rng']['torch_cpu'])
        torch.cuda.set_rng_state_all(restored['rng']['torch_cuda'])
    activation_support = torch.zeros((len(owners), 4, 256), dtype=torch.bool, device='cuda')
    if restored is not None:
        activation_support.copy_(restored['activation_support'].cuda())
    active_owner = [None]
    owner_positions = {owner: index for index, owner in enumerate(owners)}
    hooks = []
    for layer, block in enumerate([model.mlp.first_conv, *model.mlp.res_blocks]):
        def observe(module, arguments, value, layer_index=layer):
            if active_owner[0] is not None:
                activation_support[active_owner[0], layer_index] |= (value.detach() > 0).any(dim=(0, 2, 3))
        hooks.append(block.register_forward_hook(observe))
    if not args.resource_only:
        resource = json.loads(Path(args.resource_receipt).read_bytes())
        if not resource['finite_and_constant_exact'] or resource['optimizer_steps_executed'] != 0:
            raise ValueError('Joint resource qualification did not pass')
        for key, expected in [('dataset_identity', identity), ('code_identity', codes), ('loss_identity', loss_identity)]:
            if resource[key] != expected:
                raise ValueError('Resource point identity differs from training ' + key)
        reconcile_draw_log(output, step)
    native = NativeReaders(native_manifest['cache_owners'])
    noise_cache = AnchorNoise()
    initial_fingerprint = state_fingerprint(model, inputs) if args.resource_only else None
    resource_owners = [int(value) for value in args.resource_owners.split(',')] if args.resource_only else []
    if args.resource_only and (len(resource_owners) != 2 or not set(resource_owners).issubset(owners)):
        raise ValueError('Resource qualification requires exactly two nonconstant owners')
    samples_path = output / ('resource_samples.jsonl' if args.resource_only else 'samples.jsonl')
    started = time.monotonic()
    peak_rss = 0
    resource_samples = []
    status = 'SEGMENT_COMPLETE'

    def state():
        return {'format': FORMAT, 'model_state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
            'owner_inputs': {owner: {key: value.detach().cpu() for key, value in item.items()} for owner, item in inputs.items()},
            'step': step, 'protocol': protocol, 'code_identity': codes, 'dataset_identity': identity,
            'loss_identity': loss_identity, 'optimizer': optimizer.state_dict(),
            'rng': {'sampling': rng.bit_generator.state, 'torch_cpu': torch.get_rng_state(),
                    'torch_cuda': torch.cuda.get_rng_state_all()},
            'sampler': sampler, 'owner_updates': owner_updates, 'last_sample': last_sample,
            'activation_owner_order': owners, 'activation_support': activation_support.cpu(),
            'config': {'updates': TOTAL_UPDATES, 'seed': 20261230, 'tile': 128, 'checkpoint_every': 64,
                       'optimizer': 'torch.optim.Adam', 'lr': 1e-4, 'weight_decay': 1e-4,
                       'float32_matmul_precision': 'highest', 'cuda_matmul_allow_tf32': False,
                       'cudnn_allow_tf32': False, 'torch_num_threads': 2,
                       'sampling': 'Uniform shuffled57owner cycles, no CONST optimizer draws'}}

    try:
        if not args.resource_only and not (output / 'initial.pt').exists():
            if step != 0:
                raise ValueError('Initial joint state is missing on resume')
            checkpoint(output, 'initial.pt', state())
        with samples_path.open('a', encoding='utf-8', newline='\n') as log:
            while (len(resource_samples) < 2 if args.resource_only else step < TOTAL_UPDATES):
                if time.monotonic() - started >= args.segment_seconds:
                    if args.resource_only:
                        raise TimeoutError('Two-owner resource qualification timed out')
                    break
                resource_usage = guard(output)
                peak_rss = max(peak_rss, resource_usage['RSS_B'])
                index = len(resource_samples) if args.resource_only else step
                owner = resource_owners[index] if args.resource_only else draw_owner(sampler, owners, rng)
                choices = consumers[owner]
                row = choices[int(rng.integers(len(choices)))]
                height, width, _ = row['native_shape']
                tx, ty = int(rng.integers(math.ceil(width / 128))), int(rng.integers(math.ceil(height / 128)))
                sample = {'step': step, 'resource_index': index if args.resource_only else None,
                    'owner': owner, 'material': row['material'], 'group': row['source_semantics']['group'],
                    'source_sha': row['source_sha'], 'tile': [tx, ty], 'view_index': index % 3,
                    'cycle': sampler['cycle'], 'cycle_cursor': sampler['cursor']}
                tick = time.monotonic()
                yy, xx = np.mgrid[ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
                anchors = np.stack([xx.ravel() * 4, yy.ravel() * 4], axis=1)
                condition = reader.query(row['material'], anchors)
                root_tensor = torch.from_numpy(condition['root10']).cuda()
                noise = noise_cache.get(inputs[owner], row['native_shape'], owner, tx, ty, anchors)
                fixed = features_numpy(np.zeros(64, np.float32), noise, condition['context90'])
                fixed = torch.from_numpy(fixed[:, 64:].copy()).cuda()
                style = inputs[owner]['style'][None].expand(len(anchors), 64)
                features = torch.cat([style, fixed], dim=1)
                source = native.get(owner).tile(tx, ty)['values']
                target = torch.from_numpy(source.transpose(2, 0, 1).copy()[None]).cuda()
                mask = constant[owner]['mask'].cuda()
                exact_values = constant[owner]['native'].cuda()
                optimizer.zero_grad(set_to_none=True)
                active_owner[0] = owner_positions[owner]
                values, diag = model(features, root_tensor, mask, exact_values)
                diag['head'].retain_grad()
                candidate = groups_to_nchw(values, 128, 128)
                expected_constants = exact_values.clone()
                expected_constants[3:5] = (expected_constants[3:5] + 1) * .5
                if not torch.equal(values[:, :, mask], expected_constants[mask][None, None].expand(len(values), 16, -1)):
                    raise ValueError('Source-native constant route changed a field')
                loss, terms = loss_fn(candidate, target, row['source_semantics'], {'view_index': index % 3})
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite joint source loss')
                loss.backward()
                parameters = list(model.named_parameters()) + [('style', inputs[owner]['style'])]
                if any(value.grad is not None and not bool(torch.isfinite(value.grad).all()) for _, value in parameters):
                    raise FloatingPointError('Nonfinite joint common/style gradient')
                head_grad = diag['head'].grad
                if head_grad is None or not bool(torch.isfinite(head_grad).all()):
                    raise FloatingPointError('Invalid joint137 head gradient')
                gradients = {name: float(value.grad.detach().norm()) if value.grad is not None else None for name, value in parameters}
                sample.update({'loss': float(loss.detach()), 'terms': {key: float(value.detach()) for key, value in terms.items()},
                    'gradients': gradients, 'normal32_gradient_norm': float(head_grad[:, :32].norm()),
                    'scalar105_gradient_norm': float(head_grad[:, 32:].norm()),
                    'style_norm': float(inputs[owner]['style'].detach().norm()),
                    'constant_mask9': mask.cpu().tolist(), 'constant_fields_exact': True,
                    'geometry': geometry_statistics(diag), 'source_boundaries': boundary_statistics(target),
                    'candidate_boundaries': boundary_statistics(candidate), 'read_receipt': condition['read_receipt']})
                torch.cuda.synchronize()
                sample['seconds'] = time.monotonic() - tick
                sample['updated'] = not args.resource_only
                if args.resource_only:
                    resource_samples.append(sample)
                else:
                    optimizer.step()
                    step += 1
                    owner_updates[owner] += 1
                    last_sample = sample
                log.write(json.dumps(sample, allow_nan=False) + '\n')
                log.flush()
                resource_usage = guard(output)
                peak_rss = max(peak_rss, resource_usage['RSS_B'])
                if not args.resource_only and step % 64 == 0:
                    os.fsync(log.fileno())
                    checkpoint(output, 'latest.pt', state(), rotate=True)
            if not args.resource_only:
                log.flush()
                os.fsync(log.fileno())
                checkpoint(output, 'latest.pt', state(), rotate=True)
    except BaseException as error:
        receipt = {'step': step, 'error': repr(error), 'dataset_identity': identity,
                   'protocol': protocol, 'code_identity': codes, 'last_committed_resume': str(resume),
                   'recovery': 'No automatic owner skipping. Existing committed checkpoint remains authoritative.'}
        try:
            receipt['diagnostic_state'] = checkpoint(output, 'failure_state_' + str(time.time_ns()) + '.pt', state())
        except BaseException as snapshot_error:
            receipt['diagnostic_state_error'] = repr(snapshot_error)
        json_write(output / ('failure_' + str(time.time_ns()) + '.json'), receipt)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        native.close()
        reader.close()
    report = {'status': status, 'step': step, 'seconds': time.monotonic() - started,
        'peak_sampled_RSS_B': peak_rss, 'resource': guard(output), 'dataset_identity': identity,
        'protocol': protocol, 'code_identity': codes, 'loss_identity': loss_identity,
        'owner_updates': owner_updates, 'source_bindings_declared': len(wanted),
        'activation_support_owner_counts': activation_support.sum(0).cpu().tolist(),
        'units_active_in_at_least_two_owners_by_layer': (activation_support.sum(0) >= 2).sum(1).cpu().tolist(),
        'numerics': {'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'torch_num_threads': torch.get_num_threads()},
        'noise_cache': {'hits': noise_cache.hits, 'misses': noise_cache.misses, 'bytes': noise_cache.bytes},
        'scope': 'Source-only joint model fitting/resource evidence. Independent physical quality and actual paid rate remain separate.'}
    if args.resource_only:
        unchanged = initial_fingerprint == state_fingerprint(model, inputs)
        if not unchanged:
            raise ValueError('Resource-only changed model or owner input state')
        report.update({'status': 'TWO_OWNER_RESOURCE_FORWARD_BACKWARD_PASS', 'finite_and_constant_exact': True,
                       'optimizer_steps_executed': 0, 'resource_owners': resource_owners,
                       'state_unchanged': unchanged, 'samples': resource_samples})
        json_write(output / 'resource_report.json', report)
    else:
        if step == TOTAL_UPDATES:
            counts = list(owner_updates.values())
            if sum(counts) != TOTAL_UPDATES or counts.count(144) != 41 or counts.count(143) != 16:
                raise ValueError('Committed owner schedule did not deliver exact143/144 updates')
            final = output / 'frozen_step_8192.pt'
            publish(final, latest.read_bytes())
            report.update({'status': 'REGISTERED8192_OPTIMIZER_UPDATES_COMPLETE', 'final_checkpoint': reference(final)})
        json_write(output / ('segment_step_' + str(step) + '.json'), report)
        json_write(output / 'segment_report.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'step', 'seconds', 'peak_sampled_RSS_B', 'resource')}, indent=2))


def main():
    base = TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', required=True)
    parser.add_argument('--native-manifest', default=str(base / 'g_data_full_v1/manifest.json'))
    parser.add_argument('--constants', default=str(base / 'joint_constants_v1/bundle/constants.bin'))
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output')
    parser.add_argument('--resource-only', action='store_true')
    parser.add_argument('--resource-owners', default='5,43')
    parser.add_argument('--resource-receipt', default=str(base / 'joint_training_resource_v1/resource_report.json'))
    parser.add_argument('--segment-seconds', type=float, default=300.)
    args = parser.parse_args()
    if not 0 < args.segment_seconds <= 300:
        parser.error('Joint segment limit is300seconds')
    args.output = args.output or str(base / ('joint_training_resource_v1' if args.resource_only else 'joint_training_v1'))
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Joint output outside tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output), gpu_lock('oegproc-joint16-training-resource' if args.resource_only else 'oegproc-joint16-training', timeout_sec=5):
        run(args)


if __name__ == '__main__':
    main()
