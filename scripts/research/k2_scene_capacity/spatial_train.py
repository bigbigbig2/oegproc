"""Recoverable mixed-owner fitting of the full spatial scene-common model."""
from __future__ import annotations

import argparse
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

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '2'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
import numpy as np
import torch

from g_dataset import reference, rss_bytes, writer_lock
from g_train import NativeReaders, reconcile_draw_log
from joint_train import draw_owner, json_write, publish, replace_with_retry
from spatial_loss import SpatialSourceLoss, PROTOCOL, ALPHA_PROTOCOL

FORMAT = 'OEG_SPATIAL_COMMON_TRAINING_V1'
INFERENCE_PROTOCOL = '43d7e366630d38c1d06b39162143a01b251d5591'
NATIVE_SHA = '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689'
TOTAL_UPDATES = 8192
BATCH = 8
GIB = 2**30


def code_identity():
    names = ('spatial_train.py', 'spatial_model.py', 'spatial_numpy.py', 'spatial_conditions.py',
             'spatial_ranges.py', 'spatial_ranges_torch.py', 'spatial_loss.py',
             'field_loss.py', 'field_model.py', 'field_numpy.py', 'field_scalar.py',
             'field_scalar_torch.py', 'joint_model.py', 'joint_numpy.py', 'joint_conditions.py',
             'joint_constants.py', 'g_dataset.py', 'g_train.py', 'joint_train.py',
             'g_physics.py', 'stable_noise.py')
    return {name: reference(HERE / name) for name in names}


def guard(output):
    result = {'RSS_B': rss_bytes(), 'disk_free_B': shutil.disk_usage(output).free,
              'output_B': sum(path.stat().st_size for path in output.rglob('*') if path.is_file()),
              'gpu_peak_allocated_B': torch.cuda.max_memory_allocated(),
              'gpu_peak_reserved_B': torch.cuda.max_memory_reserved()}
    if result['RSS_B'] > 3*GIB or result['disk_free_B'] < 40*GIB or result['output_B'] > 2*GIB:
        raise RuntimeError('Spatial CPU/disk boundary ' + str(result))
    if max(result['gpu_peak_allocated_B'], result['gpu_peak_reserved_B']) > 5*GIB:
        raise RuntimeError('Spatial GPU5GiB boundary ' + str(result))
    return result


def configure():
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    torch.backends.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def groups_to_image(values):
    return values.reshape(32, 32, 4, 4, 9).permute(4, 0, 2, 1, 3).reshape(1, 9, 128, 128)


def image_to_groups(values):
    return values.reshape(9, 32, 4, 32, 4).permute(1, 3, 2, 4, 0).reshape(1024, 16, 9)


def initialize_inputs(owners):
    generator = torch.Generator().manual_seed(20261230)
    return {owner: {'style': torch.rand(20, generator=generator)*2-1,
                    'seeds': torch.randint(0, 2**32, (10,), generator=generator, dtype=torch.int64)}
            for owner in owners}


def parameter_fingerprint(model, inputs):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    for owner, item in sorted(inputs.items()):
        digest.update(str(owner).encode())
        digest.update(item['style'].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def bn_buffers(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_buffers()}


def checkpoint_written_bytes(output):
    """Preserve a torn final journal append without discarding its evidence."""
    journal = output / 'checkpoint_writes.jsonl'
    if not journal.exists():
        return 0
    data = journal.read_bytes()
    lines = data.splitlines(keepends=True)
    written, prefix_B = 0, 0
    for index, line in enumerate(lines):
        try:
            if not line.endswith(b'\n'):
                raise ValueError('Unterminated journal append')
            row = json.loads(line)
            if type(row['bytes']) is not int or row['bytes'] < 0:
                raise ValueError('Invalid checkpoint byte count')
        except (ValueError, KeyError, TypeError) as error:
            if index != len(lines)-1:
                raise ValueError('Checkpoint journal has interior corruption') from error
            archive = output / ('checkpoint_journal_torn_tail_'+str(time.time_ns())+'.jsonl')
            publish(archive, data[prefix_B:])
            publish(journal, data[:prefix_B])
            json_write(archive.with_suffix('.json'), {
                'original_sha256': hashlib.sha256(data).hexdigest(), 'valid_prefix_B': prefix_B,
                'preserved_tail': reference(archive), 'known_complete_writes_B': written,
                'scope': 'Final incomplete receipt retained. Published checkpoint remains the restore authority. This tail gives no certified cumulative byte count.'})
            return written
        written += row['bytes']
        prefix_B += len(line)
    return written


def checkpoint(output, name, state, rotate=False):
    """Same atomic writer, with the stage-B resident output budget."""
    journal = output / 'checkpoint_writes.jsonl'
    written = checkpoint_written_bytes(output)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data = buffer.getvalue()
    guard(output)
    if shutil.disk_usage(output).free-len(data) < 40*GIB:
        raise RuntimeError('Checkpoint would violate spatial disk reserve')
    path = output / name
    temporary = path.with_name(path.name+'.partial')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if rotate and path.exists():
        replace_with_retry(path, output / 'previous.pt')
    replace_with_retry(temporary, path)
    receipt = {'path': str(path), 'step': state['step'], 'bytes': len(data),
               'sha256': hashlib.sha256(data).hexdigest(), 'cumulative_written_B': written+len(data)}
    with journal.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(receipt)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    if name == 'latest.pt':
        json_write(output / 'latest.json', receipt)
    guard(output)
    return receipt


def run(args):
    import spatial_model
    from spatial_conditions import Reader
    from spatial_ranges_torch import decode

    configure()
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        raise ValueError('Spatial output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_HOME'] = str(output / 'torch_cache')
    os.environ['PYTORCH_KERNEL_CACHE_PATH'] = str(output / 'kernel_cache')
    native_path, scale_path = Path(args.native_manifest).resolve(), Path(args.source_scale).resolve()
    if reference(native_path)['sha256'] != NATIVE_SHA:
        raise ValueError('Frozen native manifest changed')
    native_manifest = json.loads(native_path.read_bytes())
    reader = Reader(args.conditions, verify_files=True)
    if not reader.manifest['complete_cohort']:
        raise ValueError('Spatial fitting requires complete conditions')
    wanted = {row['material']: row for row in native_manifest['materials']}
    if reader.materials != wanted:
        raise ValueError('Spatial condition/native source binding differs')
    all_owners = sorted({row['owner'] for row in wanted.values()})
    consumers = {owner: [row for row in wanted.values() if row['owner'] == owner] for owner in all_owners}
    constant = {owner: reader.constants(consumers[owner][0]['material']) for owner in all_owners}
    owners = [owner for owner in all_owners if not bool(constant[owner][0].all())]
    if len(all_owners) != 58 or len(owners) != 57:
        raise ValueError('Spatial cohort must have58 owners and57 fitting owners')
    identities = {'native_manifest': reference(native_path), 'native_identity': native_manifest['identity'],
                  'conditions_manifest': reference(Path(args.conditions)), 'source_scale': reference(scale_path)}
    protocols = {}
    for label, commit in [('architecture', PROTOCOL), ('units', ALPHA_PROTOCOL),
                          ('independent_reference', INFERENCE_PROTOCOL)]:
        blob = subprocess.check_output(['git', 'show', commit+':docs/research/20261230-k2-scene-capacity.md'],
                                       cwd=ROOT, timeout=15)
        protocols[label] = {'commit': commit, 'sha256': hashlib.sha256(blob).hexdigest()}
    codes = code_identity()
    execution = {'torch': torch.__version__, 'cuda': torch.version.cuda,
                 'numpy': np.__version__, 'device': torch.cuda.get_device_name(),
                 'cudnn_enabled': torch.backends.cudnn.enabled,
                 'precision': 'F32 IEEE training, F64 independent capacity inference'}
    free, total = torch.cuda.mem_get_info()
    if free < 5*GIB:
        raise RuntimeError('Spatial execution requires5GiB actual free GPU memory')
    torch.cuda.set_per_process_memory_fraction(min(5*GIB/total, 1.))
    model = spatial_model.SpatialG().cuda()
    if sum(parameter.numel() for parameter in model.parameters()) != 2001939:
        raise ValueError('Unexpected full spatial model capacity')
    inputs = initialize_inputs(owners)
    rng = np.random.default_rng(20261230)
    sampler = {'permutation': [], 'cursor': 0, 'cycle': -1}
    owner_samples = {owner: 0 for owner in owners}
    step, last_sample, restored = 0, None, None
    latest, previous, initial = (output / name for name in ('latest.pt', 'previous.pt', 'initial.pt'))
    resume = latest if latest.exists() else previous if previous.exists() else initial
    if args.resource_only and resume.exists():
        raise ValueError('Resource point requires fresh isolated output')
    if not args.resource_only and resume.exists():
        restored = torch.load(resume, map_location='cpu', weights_only=False)
        for key, expected in [('format', FORMAT), ('protocol', protocols), ('code_identity', codes),
                              ('dataset_identity', identities), ('execution_identity', execution)]:
            if restored[key] != expected:
                raise ValueError('Spatial restore identity mismatch '+key)
        model.load_state_dict(restored['model_state'], strict=True)
        inputs = restored['owner_inputs']
        step, sampler = int(restored['step']), restored['sampler']
        owner_samples, last_sample = restored['owner_samples'], restored['last_sample']
        rng.bit_generator.state = restored['rng']['sampling']
    if set(inputs) != set(owners) or set(owner_samples) != set(owners) or sum(owner_samples.values()) != BATCH*step:
        raise ValueError('Spatial committed sample schedule differs')
    for item in inputs.values():
        item['style'] = torch.nn.Parameter(item['style'].cuda())
        item['seeds'] = item['seeds'].cpu()
    optimizer = torch.optim.Adam(list(model.parameters()) + [inputs[owner]['style'] for owner in owners],
                                 lr=1e-4, weight_decay=1e-4)
    loss_fn = SpatialSourceLoss(scale_path).cuda()
    loss_identity = loss_fn.source_identity()
    if restored is not None:
        if restored['loss_identity'] != loss_identity:
            raise ValueError('Spatial restore source objective changed')
        optimizer.load_state_dict(restored['optimizer'])
        torch.set_rng_state(restored['rng']['torch_cpu'])
        torch.cuda.set_rng_state_all(restored['rng']['torch_cuda'])
    if not args.resource_only:
        receipt = json.loads(Path(args.resource_receipt).read_bytes())
        for key, expected in [('dataset_identity', identities), ('protocol', protocols),
                              ('code_identity', codes), ('loss_identity', loss_identity),
                              ('execution_identity', execution)]:
            if receipt[key] != expected:
                raise ValueError('Spatial resource point differs '+key)
        if receipt['optimizer_steps_executed'] != 0 or not receipt['finite_and_constant_exact']:
            raise ValueError('Complete mixed-owner resource point required')
        reconcile_draw_log(output, step)
    native = NativeReaders(native_manifest['cache_owners'])
    model.train()
    positions = {owner: index for index, owner in enumerate(owners)}
    support = {str(index): torch.zeros((len(owners), block[1].out_channels), dtype=torch.bool, device='cuda')
               for index, block in enumerate(model.blocks)}
    if restored is not None:
        if restored['activation_owner_order'] != owners or set(restored['activation_support']) != set(support):
            raise ValueError('Spatial activation support owner/layer schema changed')
        for name, values in support.items():
            values.copy_(restored['activation_support'][name].cuda())
    active_owners = []
    hooks = []
    for index, block in enumerate(model.blocks):
        def observe(module, arguments, value, key=str(index)):
            for batch_index, owner in enumerate(active_owners):
                support[key][positions[owner]] |= (value[batch_index].detach() > 0).any(dim=(1, 2))
        hooks.append(block.register_forward_hook(observe))
    before_parameters = parameter_fingerprint(model, inputs) if args.resource_only else None
    before_bn = bn_buffers(model)
    started = time.monotonic()
    batches = []

    def state():
        return {'format': FORMAT, 'model_state': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                'owner_inputs': {owner: {key: value.detach().cpu() for key, value in item.items()}
                                 for owner, item in inputs.items()},
                'step': step, 'protocol': protocols, 'code_identity': codes, 'dataset_identity': identities,
                'execution_identity': execution,
                'loss_identity': loss_identity, 'optimizer': optimizer.state_dict(),
                'rng': {'sampling': rng.bit_generator.state, 'torch_cpu': torch.get_rng_state(),
                        'torch_cuda': torch.cuda.get_rng_state_all()},
                'sampler': sampler, 'owner_samples': owner_samples, 'last_sample': last_sample,
                'activation_owner_order': owners,
                'activation_support': {name: values.cpu() for name, values in support.items()},
                'config': {'updates': TOTAL_UPDATES, 'batch': BATCH, 'tile': 128, 'seed': 20261230,
                           'optimizer': 'torch.optim.Adam', 'lr': 1e-4, 'weight_decay': 1e-4,
                           'cudnn_enabled': False, 'precision': 'F32 IEEE', 'checkpoint_every': 64,
                           'BN': 'Original training mixed-owner batch, eval common frozen running stats'}}

    try:
        if not args.resource_only and not initial.exists():
            if step != 0:
                raise ValueError('Missing spatial initial checkpoint')
            checkpoint(output, 'initial.pt', state())
        logpath = output / ('resource_samples.jsonl' if args.resource_only else 'samples.jsonl')
        with logpath.open('a', encoding='utf-8', newline='\n') as log:
            while (not batches if args.resource_only else step < TOTAL_UPDATES):
                if time.monotonic()-started >= args.segment_seconds:
                    if args.resource_only:
                        raise TimeoutError('Spatial complete resource point timed out')
                    break
                guard(output)
                tick = time.monotonic()
                draws, prepared, targets, masks, exacts, bounds = [], [], [], [], [], []
                resource_owners = [5, 215, 207, 15, 39, 43, 143, 205]
                for batch_index in range(BATCH):
                    owner = resource_owners[batch_index] if args.resource_only else draw_owner(sampler, owners, rng)
                    choices = consumers[owner]
                    row = choices[int(rng.integers(len(choices)))]
                    height, width, unused = row['native_shape']
                    tx, ty = int(rng.integers(math.ceil(width/128))), int(rng.integers(math.ceil(height/128)))
                    prepared.append(spatial_model.prepare_inputs(reader, row['material'], tx, ty,
                                                                  inputs[owner]['seeds'].numpy()))
                    source = native.get(owner).tile(tx, ty)
                    targets.append(torch.from_numpy(source['values'].transpose(2, 0, 1).copy()[None]).cuda())
                    mask, exact = constant[owner]
                    masks.append(torch.from_numpy(mask).cuda())
                    exacts.append(torch.from_numpy(exact).cuda())
                    bounds.append(torch.from_numpy(reader.ranges(row['material'])).cuda())
                    draws.append({'owner': owner, 'material': row['material'], 'tile': [tx, ty],
                                  'source_sha': row['source_sha'], 'source_tile_sha': source['sha256'],
                                  'semantics': row['source_semantics'], 'cycle': sampler['cycle'],
                                  'cursor': sampler['cursor'], 'read_receipt': prepared[-1]['read_receipt']})
                noise = torch.from_numpy(np.stack([item['noise'] for item in prepared])).cuda()
                style = torch.stack([inputs[item['owner']]['style'] for item in draws])
                latent = torch.cat((style[:, :, None, None].expand(-1, -1, 12, 12), noise), dim=1)
                conditions = [torch.from_numpy(np.stack([item['conditions'][index] for item in prepared])).cuda()
                              for index in range(4)]
                optimizer.zero_grad(set_to_none=True)
                active_owners[:] = [item['owner'] for item in draws]
                generated = model(latent, conditions)
                if generated.shape != (BATCH, 9, 128, 128):
                    raise ValueError('Spatial model must return cropped native128 Tanh9')
                losses, records = [], []
                for index, item in enumerate(draws):
                    roots = torch.from_numpy(prepared[index]['root10']).cuda()
                    values, diag = decode(image_to_groups(generated[index]), roots, bounds[index], masks[index], exacts[index])
                    expected = exacts[index].clone()
                    expected[3:5] = (expected[3:5]+1)*.5
                    mask = masks[index]
                    if not torch.equal(values[:, :, mask], expected[mask][None, None].expand(1024, 16, -1)):
                        raise ValueError('Spatial output changed exact native constant')
                    candidate = groups_to_image(values)
                    item['patch_rng_before'] = rng.bit_generator.state
                    loss, terms = loss_fn(candidate, targets[index], item['semantics'], item['owner'], rng,
                                          diag, mask, bounds[index])
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite spatial objective')
                    losses.append(loss)
                    records.append(dict(item, loss=float(loss.detach()),
                                        terms={key: float(value.detach()) for key, value in terms.items()},
                                        constant_exact=True, lambda_min=float(diag['lambda'].detach().min()),
                                        normal_rms_mean=float(diag['actual_p_rms'].detach().mean())))
                objective = torch.stack(losses).mean()
                objective.backward()
                active = list(model.named_parameters()) + [('style_'+str(owner), inputs[owner]['style'])
                                                            for owner in sorted({item['owner'] for item in draws})]
                gradients = {}
                for name, parameter in active:
                    if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                        raise FloatingPointError('Missing/nonfinite spatial gradient '+name)
                    gradients[name] = float(parameter.grad.detach().norm())
                if not args.resource_only:
                    optimizer.step()
                    for item in draws:
                        owner_samples[item['owner']] += 1
                    step += 1
                torch.cuda.synchronize()
                if args.resource_only and time.monotonic()-started > args.segment_seconds:
                    raise TimeoutError('Complete spatial resource point exceeded its time budget')
                record = {'step': step-1 if not args.resource_only else 0, 'optimizer_updated': not args.resource_only,
                          'batch': records, 'mean_loss': float(objective.detach()), 'gradient_norms': gradients,
                          'seconds': time.monotonic()-tick, 'resource': guard(output)}
                if args.resource_only:
                    batches.append(record)
                last_sample = record
                log.write(json.dumps(record, allow_nan=False)+'\n')
                log.flush()
                if not args.resource_only and step % 64 == 0:
                    os.fsync(log.fileno())
                    checkpoint(output, 'latest.pt', state(), rotate=True)
                del generated, losses, objective, candidate, values, diag, loss, conditions, latent, noise
            if not args.resource_only:
                os.fsync(log.fileno())
                checkpoint(output, 'latest.pt', state(), rotate=True)
    except BaseException as error:
        failure = {'error': repr(error), 'step': step, 'protocol': protocols, 'code_identity': codes,
                   'dataset_identity': identities, 'last_committed_resume': str(resume)}
        try:
            failure['diagnostic_state'] = checkpoint(output, 'failure_state_'+str(time.time_ns())+'.pt', state())
        except BaseException as snapshot_error:
            failure['snapshot_error'] = repr(snapshot_error)
        json_write(output / ('failure_'+str(time.time_ns())+'.json'), failure)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        native.close()
        reader.close()
    report = {'protocol': protocols, 'code_identity': codes, 'dataset_identity': identities,
              'execution_identity': execution,
              'loss_identity': loss_identity, 'step': step, 'owner_samples': owner_samples,
              'units_active_in_at_least_two_owners': {name: int((values.sum(0) >= 2).sum())
                                                     for name, values in support.items()},
              'activation_support_owner_counts': {name: values.sum(0).cpu().tolist()
                                                   for name, values in support.items()},
              'seconds': time.monotonic()-started, 'resource': guard(output)}
    if args.resource_only:
        if parameter_fingerprint(model, inputs) != before_parameters:
            raise ValueError('Resource point changed model parameters or styles')
        report.update(status='COMPLETE_MIXED_OWNER_RESOURCE_PASS', optimizer_steps_executed=0,
                      finite_and_constant_exact=True, parameter_state_unchanged=True, batches=batches,
                      BN_buffer_changes={name: {'max_abs': float((value.cpu()-before_bn[name]).abs().max()),
                                                'before_sha': hashlib.sha256(before_bn[name].numpy().tobytes()).hexdigest(),
                                                'after_sha': hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()}
                                         for name, value in model.named_buffers()})
        json_write(output / 'resource_report.json', report)
    else:
        report['status'] = 'RESUMABLE_SPATIAL_SEGMENT'
        if step == TOTAL_UPDATES:
            counts = list(owner_samples.values())
            if max(counts)-min(counts) > 1 or sum(counts) != BATCH*TOTAL_UPDATES:
                raise ValueError('Complete spatial uniform owner schedule differs')
            publish(output / 'frozen_step_8192.pt', latest.read_bytes())
            report.update(status='REGISTERED8192_SPATIAL_UPDATES_COMPLETE',
                          frozen_checkpoint=reference(output / 'frozen_step_8192.pt'))
        json_write(output / ('segment_step_'+str(step)+'.json'), report)
        json_write(output / 'segment_report.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'step', 'seconds', 'resource')}), flush=True)


def main():
    base = TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', default=str(base / 'spatial_conditions_v1/bundle/manifest.json'))
    parser.add_argument('--native-manifest', default=str(base / 'g_data_full_v1/manifest.json'))
    parser.add_argument('--source-scale', default=str(base / 'field_source_scale_v2/manifest.json'))
    parser.add_argument('--resource-receipt', default=str(base / 'spatial_training_resource_v1/resource_report.json'))
    parser.add_argument('--resource-only', action='store_true')
    parser.add_argument('--segment-seconds', type=float)
    parser.add_argument('--output')
    args = parser.parse_args()
    args.segment_seconds = args.segment_seconds or (180. if args.resource_only else 300.)
    if not 0 < args.segment_seconds <= (180 if args.resource_only else 300):
        parser.error('Spatial segment exceeds frozen time boundary')
    args.output = args.output or str(base / ('spatial_training_resource_v1' if args.resource_only else 'spatial_training_v1'))
    output = Path(args.output).resolve()
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Spatial output outside authorized tmp_probes')
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output), gpu_lock('oegproc-spatial-resource' if args.resource_only else 'oegproc-spatial-training', timeout_sec=5):
        run(args)


if __name__ == '__main__':
    main()
