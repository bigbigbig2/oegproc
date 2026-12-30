"""Recoverable shared direct-G fitting of the frozen paid coarse/native cohort."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
import numpy as np
import torch
from g_dataset import CoarseReader, NativeCacheReader, reference, rss_bytes, writer_lock
from g_model import DirectG, FORMAT, PROTOCOL, NoiseTileCache, features_numpy, source_identity

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3


def json_write(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def code_identity():
    names = ('g_model.py', 'g_train.py', 'g_dataset.py', 'g_losses.py', 'g_physics.py', 'stable_noise.py')
    result = {name: reference(HERE/name) for name in names}
    result['upstream'] = source_identity()
    return result


def reconcile_draw_log(out, committed_step):
    """Keep precisely the checkpoint's committed prefix, archiving any tail."""
    path=out/'samples.jsonl'
    if not path.exists():
        if committed_step:
            raise ValueError('Committed draw log is missing')
        return
    data=path.read_bytes()
    lines=data.splitlines(keepends=True)
    if len(lines)<committed_step:
        raise ValueError('Draw log is shorter than the committed checkpoint')
    for index,line in enumerate(lines[:committed_step]):
        if json.loads(line)['step'] != index:
            raise ValueError('Committed draw prefix has duplicate or missing steps')
    tail=b''.join(lines[committed_step:])
    if not tail:
        return
    stamp=str(time.time_ns())
    archive=out/('uncommitted_draw_tail_'+str(committed_step)+'_'+stamp+'.jsonl')
    with archive.open('wb') as stream:
        stream.write(tail)
        stream.flush()
        os.fsync(stream.fileno())
    receipt={'committed_step':committed_step,'original_log':reference(path),'archived_tail':reference(archive),
        'policy':'Only the frozen checkpoint prefix is counted. Uncommitted source evidence is preserved verbatim.'}
    json_write(archive.with_suffix('.json'),receipt)
    temporary=path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        stream.write(b''.join(lines[:committed_step]))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def resources(out):
    free = shutil.disk_usage(out).free
    resident = rss_bytes()
    disk = sum(path.stat().st_size for path in out.rglob('*') if path.is_file())
    if free < 40*GIB or resident > 3*GIB or disk > 2*GIB:
        raise RuntimeError(f'Resource budget exceeded free={free} RSS={resident} output={disk}')
    if torch.cuda.max_memory_allocated() > 5*GIB or torch.cuda.max_memory_reserved() > 5*GIB:
        raise RuntimeError('GPU active/reserved working set exceeds 5 GiB')
    return {'disk_free_B':free, 'RSS_B':resident, 'output_B':disk,
        'gpu_peak_allocated_B':torch.cuda.max_memory_allocated(),
        'gpu_peak_reserved_B':torch.cuda.max_memory_reserved()}


class NativeReaders:
    def __init__(self, rows, capacity=2):
        self.rows = {int(row['owner']):row for row in rows}
        self.items = OrderedDict()
        self.capacity = capacity
        self.verified = {}

    def get(self, owner):
        row = self.rows[owner]
        path = Path(row['path'])
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        if owner in self.items:
            if self.verified[owner] != identity:
                raise ValueError('Native input changed while reader was open')
            self.items.move_to_end(owner)
            return self.items[owner]
        expected = None if self.verified.get(owner) == identity else row['sha256']
        reader = NativeCacheReader(path, expected)
        if stat.st_size != row['bytes']:
            reader.close()
            raise ValueError('Native input size mismatch')
        self.verified[owner] = identity
        while len(self.items) >= self.capacity:
            _, old = self.items.popitem(last=False)
            old.close()
        self.items[owner] = reader
        return reader

    def close(self):
        for reader in self.items.values():
            reader.close()


def owner_inputs(reader, generator):
    result = {}
    for owner, item in sorted(reader.owners.items()):
        if item['route'] == 'CONST9':
            continue
        result[owner] = {'style':torch.rand(64, generator=generator)*2-1,
            'matrices':torch.eye(2,dtype=torch.int16).repeat(8,1,1)*16,
            'seeds':torch.randint(0,2**32,(8,3),generator=generator,dtype=torch.int64)}
    return result


def checkpoint(path, model, inputs, optimizer, identity, protocol, codes, loss_identity, migrations, rng, step, sampled):
    state = {'format':FORMAT, 'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'owner_inputs':{owner:{k:v.detach().cpu() for k,v in value.items()} for owner,value in inputs.items()},
        'dataset_identity':identity, 'protocol':protocol, 'code_identity':codes, 'loss_identity':loss_identity,
        'code_migrations':migrations, 'step':step,
        'rng':{'sampling':rng.bit_generator.state, 'torch_cpu':torch.get_rng_state(), 'torch_cuda':torch.cuda.get_rng_state_all()},
        'optimizer':optimizer.state_dict(), 'last_sample':sampled,
        'config':{'seed':20261230,'lr':1e-4,'weight_decay':1e-4,'tile':128,'steps':8192}}
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    previous = path.with_name('previous.pt')
    if path.exists():
        path.replace(previous)
    temporary.replace(path)
    json_write(path.with_suffix('.json'), {'checkpoint':reference(path),'step':step,'dataset_identity':identity,'protocol':protocol})


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(20261230)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.output).resolve()
    root = TMP_GPU_PROBES_DIR.resolve()
    if not out.is_relative_to(root):
        raise ValueError('G outputs must remain under tmp_probes')
    out.mkdir(parents=True,exist_ok=True)
    for name, child in [('TORCH_HOME','torch_cache'), ('PYTORCH_KERNEL_CACHE_PATH','kernel_cache')]:
        os.environ[name] = str(out/child)
    manifest_path=Path(args.manifest).resolve()
    manifest=json.loads(manifest_path.read_bytes())
    if manifest.get('status') != 'READY' or len(manifest['materials']) != 60:
        raise ValueError('Requires complete frozen 60-material READY cohort')
    identity={'manifest':reference(manifest_path), 'identity':manifest['identity'], 'coarse_packet':manifest['coarse_packet']}
    if identity['manifest']['sha256'] != '650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689':
        raise ValueError('Unexpected frozen full dataset manifest')
    commit=subprocess.check_output(['git','rev-parse',PROTOCOL],cwd=ROOT,timeout=15).decode().strip()
    blob=subprocess.check_output(['git','show',commit+':docs/research/20261230-k2-scene-capacity.md'],cwd=ROOT,timeout=15)
    protocol={'commit':commit,'sha256':hashlib.sha256(blob).hexdigest()}
    codes=code_identity()
    reader=CoarseReader(manifest['coarse_packet']['path'],manifest['coarse_packet']['sha256'])
    native=NativeReaders(manifest['cache_owners'])
    cache=NoiseTileCache()
    rng=np.random.default_rng(20261230)
    init=torch.Generator().manual_seed(20261230)
    free_gpu,total_gpu=torch.cuda.mem_get_info()
    if free_gpu < 5*GIB:
        raise RuntimeError(f'Insufficient free GPU memory for bounded resource stage: {free_gpu}')
    torch.cuda.set_per_process_memory_fraction(min(5*GIB/total_gpu,1.0))
    model=DirectG().cuda()
    inputs=owner_inputs(reader,init)
    step=0
    last_sample=None
    resume_path=out/'latest.pt'
    load_path=resume_path if resume_path.exists() else out/'previous.pt'
    restored=None
    migrations=[]
    if load_path.exists():
        restored=torch.load(load_path,map_location='cpu',weights_only=False)
        for key,wanted in [('format',FORMAT),('dataset_identity',identity),('protocol',protocol)]:
            if restored[key] != wanted:
                raise ValueError('Resume identity mismatch '+key)
        migrations=list(restored.get('code_migrations',[]))
        old_codes=restored['code_identity']
        if old_codes != codes:
            same_dependencies=({k:v for k,v in old_codes.items() if k!='g_train.py'} ==
                               {k:v for k,v in codes.items() if k!='g_train.py'})
            allowed_previous={'b86aba14d8f43c5d2c31ff3e3d77b53c0dcac92668bea4c88f98bd4a9e274a3f',
                'c02a63013491f8d90737bb028333c070eccbbcf5e4b003de5726962c1cfd722b'}
            if not same_dependencies or old_codes['g_train.py']['sha256'] not in allowed_previous:
                raise ValueError('Resume code identity mismatch outside explicit recovery/diagnostic migration')
            migration={'from_checkpoint':reference(load_path),'from_code':old_codes['g_train.py'],
                'to_code':codes['g_train.py'],'step':int(restored['step']),
                'changes':['fallback to previous when latest missing at interrupted atomic publication',
                           'restore Torch RNG after loss construction',
                           'record existing shared/style gradient norms without extra forward',
                           'fsync committed draw log before checkpoint; archive uncommitted tail before replay'],
                'state_policy':'Model, optimizer, owner data, sampling RNG and Torch RNG restored without resetting'}
            migrations.append(migration)
            json_write(out/('code_migration_step_'+str(restored['step'])+'.json'),migration)
        model.load_state_dict(restored['model_state'],strict=True)
        inputs=restored['owner_inputs']
        step=int(restored['step'])
        last_sample=restored['last_sample']
        rng.bit_generator.state=restored['rng']['sampling']
    expected_owners={owner for owner,item in reader.owners.items() if item['route']!='CONST9'}
    if set(inputs)!=expected_owners:
        raise ValueError('Owner input set differs from paid nonconstant routes')
    for item in inputs.values():
        item['style']=torch.nn.Parameter(item['style'].cuda())
        item['matrices']=item['matrices'].cpu()
        item['seeds']=item['seeds'].cpu()
    optimizer=torch.optim.Adam(list(model.parameters())+[inputs[k]['style'] for k in sorted(inputs)],lr=1e-4,weight_decay=1e-4)
    if restored is not None:
        optimizer.load_state_dict(restored['optimizer'])
    from g_losses import GSourceLoss
    loss_fn=GSourceLoss(args.weights).cuda()
    loss_identity=loss_fn.source_identity()
    if restored is not None and restored['loss_identity'] != loss_identity:
        raise ValueError('Resume loss/weights/physical-proxy identity mismatch')
    if restored is not None:
        torch.set_rng_state(restored['rng']['torch_cpu'])
        torch.cuda.set_rng_state_all(restored['rng']['torch_cuda'])
    reconcile_draw_log(out,step)
    groups={}
    for row in manifest['materials']:
        group=int(row['source_semantics']['group'])
        groups.setdefault(group,{}).setdefault(int(row['owner']),[]).append(row)
    group_ids=sorted(groups)
    started=time.monotonic()
    max_step=min(8192,step+args.steps)
    samples_path=out/('resource_samples.jsonl' if args.resource_only else 'samples.jsonl')
    status='SEGMENT_COMPLETE'
    peak_rss=0
    try:
        with samples_path.open('a',encoding='utf-8',newline='\n') as log:
            while step < max_step and time.monotonic()-started < args.seconds:
                before_rng=rng.bit_generator.state
                group=group_ids[int(rng.integers(len(group_ids)))]
                owners=sorted(groups[group])
                owner=owners[int(rng.integers(len(owners)))]
                consumers=groups[group][owner]
                row=consumers[int(rng.integers(len(consumers)))]
                height,width,_=row['native_shape']
                tx=int(rng.integers(math.ceil(width/128)))
                ty=int(rng.integers(math.ceil(height/128)))
                view=step%3
                sample={'step':step,'group':group,'owner':owner,'material':row['material'],'tile':[tx,ty],'view_index':view}
                tick=time.monotonic()
                guard=resources(out)
                peak_rss=max(peak_rss,guard['RSS_B'])
                yy,xx=np.mgrid[ty*128:(ty+1)*128,tx*128:(tx+1)*128]
                xy=np.stack([xx.ravel(),yy.ravel()],axis=1)
                coarse=reader.query(row['material'],xy)
                target=native.get(owner).tile(tx,ty)['values']
                target=torch.from_numpy(target.transpose(2,0,1).copy()[None]).cuda()
                base=torch.from_numpy(coarse['base9'].T.copy().reshape(1,9,128,128)).cuda()
                optimizer.zero_grad(set_to_none=True)
                if reader.owners[owner]['route']=='CONST9':
                    sample.update({'route':'CONST9','seconds':time.monotonic()-tick,'loss':0.0,'updated':False})
                else:
                    item=inputs[owner]
                    noise_inputs={k:item[k].detach().cpu().numpy() for k in ('matrices','seeds')}
                    noise=cache.get(noise_inputs,row['native_shape'],tx*128,ty*128)
                    fixed=features_numpy(np.zeros(64,np.float32),noise,coarse['context81'],coarse['cell_phase'])
                    fixed=torch.from_numpy(fixed[:,64:].T.copy().reshape(1,179,128,128)).cuda()
                    style=item['style'][None,:,None,None].expand(1,64,128,128)
                    candidate=model(torch.cat([style,fixed],dim=1),base)
                    loss,terms=loss_fn(candidate,target,row['source_semantics'],{'view_index':view})
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite source loss')
                    loss.backward()
                    parameters=list(model.parameters())+[item['style']]
                    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in parameters):
                        raise FloatingPointError('Nonfinite shared/style gradient')
                    named_parameters=list(model.named_parameters())
                    norms=torch.stack([p.grad.detach().norm() if p.grad is not None else p.new_zeros(())
                        for _,p in named_parameters]+[item['style'].detach().norm(),item['style'].grad.detach().norm()]).cpu().tolist()
                    shared_norms={name:norms[i] for i,(name,_) in enumerate(named_parameters)}
                    sample['shared_gradient_norms']=shared_norms
                    sample['style_norm']=norms[-2]
                    sample['style_gradient_norm']=norms[-1]
                    sample['all_hidden_weight_gradients_zero']=all(value==0 for name,value in shared_norms.items()
                        if name.endswith('.weight') and 'last_conv' not in name)
                    torch.cuda.synchronize()
                    sample.update({'route':'SHARED_G','seconds':time.monotonic()-tick,'loss':float(loss.detach()),
                        'terms':{k:float(v.detach()) for k,v in terms.items()},'updated':not args.resource_only})
                    if not args.resource_only:
                        optimizer.step()
                log.write(json.dumps(sample,allow_nan=False)+'\n')
                log.flush()
                guard=resources(out)
                peak_rss=max(peak_rss,guard['RSS_B'])
                if args.resource_only:
                    rng.bit_generator.state=before_rng
                    status='RESOURCE_FORWARD_BACKWARD_ONLY'
                    break
                step+=1
                last_sample=sample
                if step%args.checkpoint_every==0:
                    log.flush()
                    os.fsync(log.fileno())
                    checkpoint(resume_path,model,inputs,optimizer,identity,protocol,codes,loss_identity,migrations,rng,step,last_sample)
            if not args.resource_only:
                log.flush()
                os.fsync(log.fileno())
                checkpoint(resume_path,model,inputs,optimizer,identity,protocol,codes,loss_identity,migrations,rng,step,last_sample)
    except BaseException as error:
        json_write(out/'failure.json',{'step':step,'error':repr(error),'seconds':time.monotonic()-started,
            'dataset_identity':identity,'protocol':protocol,'last_sample':last_sample,
            'recovery':'Existing atomic checkpoint retained. Failed partial step not published.'})
        raise
    finally:
        native.close()
        reader.close()
    report={'status':status,'step':step,'seconds':time.monotonic()-started,'peak_RSS_B':peak_rss,
        'resource':resources(out),'noise_cache':{'hits':cache.hits,'misses':cache.misses,'bytes':cache.bytes},
        'dataset_identity':identity,'protocol':protocol,'code_identity':codes,'loss_identity':loss_fn.source_identity(),
        'scope':'Source-side fitting/resource evidence only. Optical quality and compression remain unqualified.'}
    json_write(out/('resource_report.json' if args.resource_only else 'segment_report.json'),report)
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--output',default=str(TMP_GPU_PROBES_DIR/'k2_scene_capacity_20261230/g_training'))
    parser.add_argument('--steps',type=int,default=8192)
    parser.add_argument('--seconds',type=float,default=900)
    parser.add_argument('--checkpoint-every',type=int,default=50)
    parser.add_argument('--resource-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.steps<=8192 or not 0<args.seconds<=900 or args.checkpoint_every<1:
        parser.error('Training segments require 1..8192 steps, 0..900 seconds and positive checkpoint period')
    out=Path(args.output).resolve()
    if not out.is_relative_to(TMP_GPU_PROBES_DIR.resolve()):
        parser.error('Output outside allowed tmp_probes')
    out.mkdir(parents=True,exist_ok=True)
    with writer_lock(out),gpu_lock('oegproc-direct-g-training',timeout_sec=5):
        run(args)


if __name__=='__main__':
    main()
