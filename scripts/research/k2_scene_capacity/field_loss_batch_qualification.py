"""Original GeomLoss batched execution qualification, protocol16c16fc."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from geomloss import SamplesLoss
from geomloss.sinkhorn_divergence import max_diameter, epsilon_schedule
from g_dataset import reference, rss_bytes
from joint_train import json_write

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from oegproc.paths import TMP_GPU_PROBES_DIR
from oegproc.bc_tail import gpu_lock
PROTOCOL = '16c16fc2cdbff9ed43f2748f48882c85aae1949c'
BASE = TMP_GPU_PROBES_DIR / 'k2_scene_capacity_20261230'
SIZES = (1, 2, 4, 8)


def solve(candidate, source, diameter, blur=.1):
    return SamplesLoss(loss='sinkhorn', p=2, blur=blur, scaling=.99, reach=None,
                       debias=True, backend='tensorized', diameter=diameter)(candidate, source)


def control(inputs, mode, blur=.1):
    """Three controls share source/points; each input cloud remains independent."""
    diameters = [max(max_diameter(x.detach(), y.detach()), blur) for x, y in inputs]
    common = max(diameters)
    if mode == 'A':
        values = torch.stack([solve(y, x, d, blur) for (x,y),d in zip(inputs,diameters)])
    else:
        sources = [F.pad(x, (0,640-x.shape[1])) for x,y in inputs]
        candidates = [F.pad(y, (0,640-y.shape[1])) for x,y in inputs]
        if mode == 'B':
            values = torch.stack([solve(y,x,common,blur) for x,y in zip(sources,candidates)])
        else:
            values = solve(torch.stack(candidates),torch.stack(sources),common,blur)
    return values, diameters, common


def math_qualification(output):
    from joint_patch_loss_qualification import closed_divergence
    records = []
    x = np.array([[-.2,.4],[.7,-.1]])
    pairs = [(x,x.copy()),(x,x[::-1].copy()),(x,x+[.15,-.07]),(np.zeros((2,2)),np.zeros((2,2)))]
    for dtype in (torch.float64,torch.float32):
        for eps in (.01,.04,.49):
            rows = {}
            for mode in ('A','B','C'):
                inputs = []
                truth, derivatives = [], []
                for size,(a,b) in zip(SIZES,pairs):
                    d=10*size*size
                    pa=np.pad(a,((0,0),(0,d-2)))
                    pb=np.pad(b,((0,0),(0,d-2)))
                    inputs.append((torch.tensor(pa,dtype=dtype),torch.tensor(pb,dtype=dtype,requires_grad=True)))
                    value,gradient=closed_divergence(pb.astype(np.float64),pa.astype(np.float64),eps)
                    truth.append(value);derivatives.append(gradient/4)
                values,diameters,common=control(inputs,mode,np.sqrt(eps))
                values.mean().backward()
                gradient_error=max(float(np.max(np.abs(y.grad.numpy()-g))) for (_,y),g in zip(inputs,derivatives))
                rows[mode]={'values':values.detach().tolist(),'closed_max_error':float(np.max(np.abs(values.detach().numpy()-truth))),
                            'gradient_closed_max_error':gradient_error,'diameters':diameters,'common':common,
                            'gradients':[y.grad.numpy().tolist() for x,y in inputs]}
            bc_value=max(abs(a-b) for a,b in zip(rows['B']['values'],rows['C']['values']))
            bc_grad=max(float(np.max(np.abs(np.array(a)-np.array(b)))) for a,b in zip(rows['B']['gradients'],rows['C']['gradients']))
            for row in rows.values(): row.pop('gradients')
            records.append({'dtype':str(dtype),'epsilon':eps,'controls':rows,'BC_value_max':bc_value,'BC_gradient_max':bc_grad})
    report={'status':'CPU_TWO_ATOM_ORIGINAL_BATCH_RECORDED','records':records,'code':reference(__file__),
            'providers':{name:reference(importlib.import_module(name).__file__) for name in
                ('geomloss.samples_loss','geomloss.sinkhorn_samples','geomloss.sinkhorn_divergence','geomloss.utils')}}
    json_write(output/'math.json',report)
    print(json.dumps({'math_records':len(records),'closed_value_max':max(x['controls'][m]['closed_max_error'] for x in records for m in ('A','B','C')),
                     'BC_value_max':max(x['BC_value_max'] for x in records),'BC_gradient_max':max(x['BC_gradient_max'] for x in records)}),flush=True)


def prepare_fixtures(device):
    from field_model import FieldG, features_numpy, groups_to_nchw
    from field_loss import physical10, origins
    from field_train import noise_inputs
    from g_model import NoiseTileCache
    from g_train import NativeReaders
    from joint_train import constants,initialize_inputs
    from joint_conditions import Reader
    torch.manual_seed(20261230)
    model=FieldG().to(device)
    metadata=json.loads((BASE/'g_data_full_v1/manifest.json').read_bytes())
    scale=json.loads((BASE/'field_source_scale_v2/manifest.json').read_bytes())
    exact=constants(BASE/'joint_constants_v1/bundle/constants.bin')
    inputs=initialize_inputs([int(o) for o in scale['owners'] if int(o)!=10])
    reader=Reader(BASE/'joint_conditions_v1/bundle/manifest.json',verify_files=False)
    native=NativeReaders(metadata['cache_owners'])
    cache=NoiseTileCache(16*2**20)
    rows={r['material']:r for r in metadata['materials']}
    resource=[json.loads(s) for s in (BASE/'field_training_resource_v1/resource_samples.jsonl').read_text().splitlines()]
    fixtures=[]
    try:
        for owner,tx,ty in ((5,26,28),(207,1,13)):
            raw=cache.get({n:inputs[owner][n].numpy() for n in ('matrices','seeds')},rows[owner]['native_shape'],tx*128,ty*128)
            anchor,leaf=noise_inputs(raw)
            yy,xx=np.mgrid[ty*32:(ty+1)*32,tx*32:(tx+1)*32]
            context=reader.query(owner,np.stack([xx.ravel()*4,yy.ravel()*4],axis=1))
            features=features_numpy(inputs[owner]['style'].numpy(),anchor,context['context90'])
            with torch.no_grad():
                values,diag=model(torch.from_numpy(features).to(device),torch.from_numpy(context['root10']).to(device),
                    torch.from_numpy(leaf.copy()).to(device),exact[owner]['mask'].to(device),exact[owner]['native'].to(device))
                candidate=groups_to_nchw(values,128,128)
                target=torch.from_numpy(native.get(owner).tile(tx,ty)['values'].transpose(2,0,1).copy()[None]).to(device)
                mean=candidate.new_tensor(scale['owners'][str(owner)]['mean10'])[None,:,None,None]
                units=candidate.new_tensor(scale['owners'][str(owner)]['scale10'])[None,:,None,None]
                source=(physical10(target)-mean)/units
                generated=(physical10(candidate)-mean)/units
            rng=np.random.default_rng()
            record=next(x for x in resource if x['owner']==owner)
            rng.bit_generator.state=record['patch_rng_before']
            xy={size:origins(rng,128,128,size) for size in SIZES}
            fixtures.append({'owner':owner,'tile':[tx,ty],'source_sha':rows[owner]['source_sha'],
                             'source':source,'candidate':generated,'origins':xy})
    finally:
        native.close();reader.close()
    return fixtures


def source_qualification(output,device):
    from field_loss import patches
    started=time.perf_counter()
    fixtures=prepare_fixtures(device)
    preparation=time.perf_counter()-started
    jobs=[('p8_batch2',[(f,8) for f in fixtures])]
    jobs += [('owner_'+str(f['owner'])+'_all4',[(f,s) for s in SIZES]) for f in fixtures]
    report={'device':str(device),'preparation_seconds':preparation,'jobs':{},'protocol':PROTOCOL,'code':reference(__file__),
            'fixtures':[{'owner':f['owner'],'tile':f['tile'],'source_sha':f['source_sha'],
                'origins':{str(s):v.tolist() for s,v in f['origins'].items()}} for f in fixtures]}
    for label,items in jobs:
        result={};grads={}
        for mode in ('A','B','C'):
            times=[]
            repetitions=4 if device.type=='cuda' else 1
            for repeat in range(repetitions):
                if device.type=='cuda': torch.cuda.synchronize()
                tick=time.perf_counter()
                fields=[f['candidate'].detach().clone().requires_grad_(True) for f,s in items]
                clouds=[(patches(f['source'],f['origins'][s],s),patches(value,f['origins'][s],s)) for (f,s),value in zip(items,fields)]
                values,diameters,common=control(clouds,mode)
                values.mean().backward()
                if device.type=='cuda': torch.cuda.synchronize()
                times.append(time.perf_counter()-tick)
            gradient=np.stack([value.grad.detach().cpu().numpy() for value in fields])
            grads[mode]=gradient
            result[mode]={'values':values.detach().cpu().tolist(),'total_mean':float(values.detach().mean()),
                'cold_seconds':times[0],'warm_seconds':times[1:],'median_seconds':float(np.median(times[1:] or times)),
                'diameters':diameters,'common_diameter':common,
                'epsilon_steps':len(epsilon_schedule(2,common,.1,.99)),
                'gradient_sha256':hashlib.sha256(gradient.tobytes()).hexdigest(),'gradient_norm':float(np.linalg.norm(gradient))}
            report['jobs'][label]={'controls':result}
            report['elapsed_seconds']=time.perf_counter()-started
            json_write(output/('source_'+device.type+'.json'),report)
            print(json.dumps({'job':label,'mode':mode,'device':device.type,'seconds':result[mode]['median_seconds']}),flush=True)
        for first,second in (('B','C'),('A','C')):
            key=first+second
            report['jobs'][label][key]={'value_max_error':float(np.max(np.abs(np.array(result[first]['values'])-result[second]['values']))),
                'gradient_max_error':float(np.max(np.abs(grads[first]-grads[second]))),
                'gradient_relative_L2':float(np.linalg.norm(grads[first]-grads[second])/max(np.linalg.norm(grads[first]),1e-30)),
                'speedup':result[first]['median_seconds']/result[second]['median_seconds']}
        np.savez_compressed(output/(label+'_'+device.type+'_gradients.npz'),**grads)
        report['RSS_B']=rss_bytes()
        if device.type=='cuda':
            report['peak_allocated_B']=torch.cuda.max_memory_allocated();report['peak_reserved_B']=torch.cuda.max_memory_reserved()
            if max(report['peak_allocated_B'],report['peak_reserved_B'])>2*2**30: raise MemoryError('GPU2GiB boundary')
        if report['RSS_B']>3*2**30: raise MemoryError('RSS3GiB boundary')
        json_write(output/('source_'+device.type+'.json'),report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-worker',choices=('cpu','cuda'))
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--output',default=str(BASE/'field_loss_batch_qualification_v1'))
    args=parser.parse_args()
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    if not output.is_relative_to(TMP_GPU_PROBES_DIR.resolve()): raise ValueError('Output outside tmp_probes')
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.source_worker:
        device=torch.device(args.source_worker)
        if device.type=='cuda':
            with gpu_lock('oegproc-field-batch-qualification',timeout_sec=5):
                free,total=torch.cuda.mem_get_info()
                if free<2*2**30: raise MemoryError('GPU free<2GiB')
                torch.cuda.set_per_process_memory_fraction(min(2*2**30/total,1.))
                source_qualification(output,device)
        else: source_qualification(output,device)
        return
    math_qualification(output)
    device='cuda' if args.gpu else 'cpu'
    timeout=180 if args.gpu else 30
    with (output/('execution_'+device+'.log')).open('wb') as log:
        try:
            result=subprocess.run([sys.executable,'-B',__file__,'--source-worker',device,'--output',str(output)],
                                  cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            status={'returncode':result.returncode,'timeout_seconds':timeout}
        except subprocess.TimeoutExpired:
            status={'status':'TIMEOUT','timeout_seconds':timeout,'scope':'Unfinished source controls remain unmeasured'}
    json_write(output/('execution_'+device+'_receipt.json'),status)
    print(json.dumps(status),flush=True)


if __name__=='__main__': main()
