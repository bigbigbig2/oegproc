"""C28 faithful bounded Torch port ONLY of original author ASTex RPnoise source filter.

Original algorithms: local_spectrum.cpp, fourier.cpp, bilateral_filters.cpp,
Algo/BLTS/noise_filter.cpp, special_io.cpp. Original 8x8 rectangular DFT,
Welch RMS 8x8, 16x16 guide distances, six saved bilateral passes.
No author clustering / synthesis / Wang tile implementation claimed.
"""
from pathlib import Path
import argparse, math, subprocess, time, json, contextlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import codec as cc,audit
import astex_author_structure as author
from common import canonical_source,sha,write_json,restrict_cpu
from oegproc.bc_tail import gpu_lock
restrict_cpu();torch.set_num_threads(2)
W=author.W;R=author.R;TILE=256;HALO=48
SIG_SPACE=16.;SIG_FREQ=.03;FFT=8;PASSES=6
def idle():
    a=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(a[0])<=12 and int(a[1])<2500
def spectral_descriptor(gray,rect,device,dtype):
    x0,y0,x1,y1=rect;h,w=gray.shape
    # Author FFT crop centre clamp, even-sized window [-3,+4].
    # Welch post-loading window [-4,+3], each neighbour clamped at native edges.
    xx=np.clip(np.arange(x0-4,x1+3),0,w-1)
    yy=np.clip(np.arange(y0-4,y1+3),0,h-1)
    bx=np.clip(xx-3,0,w-8);by=np.clip(yy-3,0,h-8)
    X0,X1=int(bx.min()),int(bx.max());Y0,Y1=int(by.min()),int(by.max())
    a=torch.as_tensor(np.ascontiguousarray(gray[Y0:Y1+8,X0:X1+8]),device=device,dtype=dtype)[None,None]
    # Actual original FFT power with preserve_energy=true, equivalent orthonormal FFT.
    patches=F.unfold(a,kernel_size=(8,8)).squeeze(0).transpose(0,1).contiguous().reshape(-1,8,8)
    fft=torch.fft.fft2(patches,norm='ortho')
    power=(fft.real.square()+fft.imag.square()).reshape(Y1-Y0+1,X1-X0+1,64).permute(2,0,1)
    iy=torch.as_tensor(by-Y0,device=device,dtype=torch.long)
    ix=torch.as_tensor(bx-X0,device=device,dtype=torch.long)
    p=power.index_select(1,iy).index_select(2,ix)
    d=torch.sqrt(torch.clamp_min(F.avg_pool2d(p[None],kernel_size=8,stride=1)[0],0))
    assert d.shape==(64,y1-y0,x1-x0)
    return d
def guidance(desc):
    _,h,w=desc.shape;weights=torch.zeros((256,h,w),device=desc.device,dtype=desc.dtype)
    i=0
    for dy in range(-7,9):
        for dx in range(-7,9):
            y0=max(0,-dy);y1=min(h,h-dy);x0=max(0,-dx);x1=min(w,w-dx)
            if y0<y1 and x0<x1:
                a=desc[:,y0:y1,x0:x1];b=desc[:,y0+dy:y1+dy,x0+dx:x1+dx]
                # Original author squared uniform spectral distance with weight 1/T.
                dist=(a-b).square().sum(0)/FFT
                weights[i,y0:y1,x0:x1]=torch.exp(-dist/(2*SIG_FREQ**2)-(dx*dx+dy*dy)/(2*SIG_SPACE**2))
            i+=1
    assert i==256
    return weights
def actual_filter_tile(rgb,gray,core,device,dtype):
    x,y,X,Y=core;h,w=gray.shape
    x0=max(0,x-HALO);y0=max(0,y-HALO);x1=min(w,X+HALO);y1=min(h,Y+HALO)
    desc=spectral_descriptor(gray,(x0,y0,x1,y1),device,dtype)
    weights=guidance(desc);del desc
    ww=weights.reshape(256,-1);den=ww.sum(0).clamp_min(1e-20)
    v=torch.as_tensor(np.ascontiguousarray(rgb[y0:y1,x0:x1]),device=device,dtype=dtype).permute(2,0,1).contiguous()
    for i in range(PASSES):
        # Actual finite 16x16 Author weight matrix, each source colour component same guidance.
        pad=F.pad(v[None],(7,8,7,8),mode='constant',value=0)
        patches=F.unfold(pad,kernel_size=(16,16)).reshape(3,256,-1)
        v=((patches*ww[None]).sum(1)/den[None]).reshape(3,y1-y0,x1-x0).contiguous()
    # Work boundary beyond all six passes' finite support; crop core only.
    return v[:,y-y0:Y-y0,x-x0:X-x0].permute(1,2,0).contiguous().cpu().numpy()
def physical_input(mi):
    if mi==125:return author.INPUT
    assert mi==5
    p=W/'mat5_source_normal_native.png'
    if p.exists():return p
    sc,md,s=canonical_source(mi)
    nx,ny=s['nx'],s['ny'];assert nx.shape==(4096,4096)
    nz=np.sqrt(np.maximum(1e-8,1-nx*nx-ny*ny));l=np.sqrt(nx*nx+ny*ny+nz*nz)
    q=np.rint(np.clip(np.stack([nx/l,ny/l,nz/l],axis=2)*.5+.5,0,1)*255).astype(np.uint8)
    Image.fromarray(q).save(p);return p
def writer(a):return np.clip(a*255,0,255).astype(np.uint8)
@torch.no_grad()
def run(mi,device='cuda',use_double=False):
    d=W/f'port_mat{mi}';d.mkdir(exist_ok=True)
    rr=R/f'port_mat{mi}';rr.mkdir(exist_ok=True)
    assert not (rr/'summary.json').exists()
    if mi==5:
        parity=json.loads((R/'port_mat125'/'parity_review.json').read_text('utf8'))
        assert parity.get('actual_original_source_parity_reviewed'), 'No actual original author parity reviewed'
    p=physical_input(mi);inp=np.asarray(Image.open(p).convert('RGB'))
    rgb=inp.astype(np.float32)/255
    # Author colorRGBtoXYZ, direct linear RGB interface values.
    gray=np.ascontiguousarray(np.sum(rgb*np.asarray([.212671,.715160,.072169],np.float32),axis=2))
    h,w=gray.shape;assert (h,w)==({125:(1024,1024),5:(4096,4096)}[mi])
    dtype=torch.float64 if use_double else torch.float32
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    out=np.empty_like(rgb)
    count=0
    for y in range(0,h,TILE):
        for x in range(0,w,TILE):
            X=min(x+TILE,w);Y=min(y+TILE,h)
            out[y:Y,x:X]=actual_filter_tile(rgb,gray,(x,y,X,Y),device,dtype)
            count+=1
            if count%4==0:print('C28_PORT_PROGRESS',mi,count,round(time.perf_counter()-start,2),flush=True)
    if device=='cuda':torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    np.save(d/'structure_float32.npy',out)
    S=writer(out);N=writer(np.clip(rgb-out+.5,0,1))
    Image.fromarray(S).save(rr/'structure.png');Image.fromarray(N).save(rr/'residual.png')
    result=dict(status='ACTUAL_FULL_NATIVE_AUTHOR_STRUCTURE_FILTER_PORT_RESEARCH_ONLY',material=mi,input_sha256=sha(p),actual_native_shape=[h,w],device=device,dtype=str(dtype),core_tile=TILE,halo=HALO,elapsed_seconds=elapsed,original_window=8,original_welch=8,original_filter=16,original_passes=PASSES,original_structure_output_sha256=sha(rr/'structure.png'),original_residual_output_sha256=sha(rr/'residual.png'),actual_structure_float_sha256=sha(d/'structure_float32.npy'),peak_gpu_alloc_B=int(torch.cuda.max_memory_allocated()) if device=='cuda' else None,peak_gpu_reserved_B=int(torch.cuda.max_memory_reserved()) if device=='cuda' else None)
    if mi==125:
        result.update(actual_original_source_parity_reviewed=False)
        if original_ready():
            result.update(compare_author(rr))
        else:
            result.update(status='ACTUAL_FULL_NATIVE_PORT_AWAITING_ORIGINAL_AUTHOR_STAGE')
    write_json(rr/'summary.json',result);print('C28_PORT_COMPLETE',result,flush=True)
def original_ready():
    a=author.INPUT.with_name(author.INPUT.stem+'_Generated')
    return author.complete(a/(author.INPUT.stem+'_filtered_S.png')) and author.complete(a/(author.INPUT.stem+'_filtered_N.png'))
def compare_author(rr):
    a=author.INPUT.with_name(author.INPUT.stem+'_Generated')
    assert original_ready()
    sp=a/(author.INPUT.stem+'_filtered_S.png');npth=a/(author.INPUT.stem+'_filtered_N.png')
    s=np.asarray(Image.open(sp).convert('RGB'));n=np.asarray(Image.open(npth).convert('RGB'))
    S=np.asarray(Image.open(rr/'structure.png').convert('RGB'));N=np.asarray(Image.open(rr/'residual.png').convert('RGB'))
    ds=np.abs(s.astype(np.int16)-S.astype(np.int16));dn=np.abs(n.astype(np.int16)-N.astype(np.int16))
    return dict(author_S_sha256=sha(sp),author_N_sha256=sha(npth),author_S_max_code_delta=int(ds.max()),author_N_max_code_delta=int(dn.max()),author_S_equal_fraction=float(np.mean(ds==0)),author_N_equal_fraction=float(np.mean(dn==0)),author_S_within_one_fraction=float(np.mean(ds<=1)),author_N_within_one_fraction=float(np.mean(dn<=1)),author_S_MAE_codes=float(ds.mean()),author_N_MAE_codes=float(dn.mean()),actual_original_source_parity_reviewed=False)
def compare_existing():
    rr=R/'port_mat125';p=rr/'summary.json';data=json.loads(p.read_text('utf8'))
    a=compare_author(rr)
    write_json(rr/'independent_original_author_parity.json',dict(a,actual_port_summary_sha256=sha(p),original_author_result_sha256=sha(R/'actual_author_stage.json') if (R/'actual_author_stage.json').exists() else None))
    print('C28_ACTUAL_ORIGINAL_COMPARE',a,flush=True)
@torch.no_grad()
def verify_local_125(device="cuda"):
    rr=R/'port_mat125';d=W/'port_mat125'
    orig=json.loads((rr/'independent_original_author_parity.json').read_text('utf8'))
    assert orig['author_S_within_one_fraction']==orig['author_N_within_one_fraction']==1.0
    assert orig['author_S_max_code_delta']<=1 and orig['author_N_max_code_delta']<=1
    p=author.INPUT;rgb=np.asarray(Image.open(p).convert('RGB')).astype(np.float32)/255
    gray=np.ascontiguousarray(np.sum(rgb*np.asarray([.212671,.715160,.072169],np.float32),axis=2))
    full=np.load(d/'structure_float32.npy',mmap_mode='r')
    if device=='cuda' and not idle():raise SystemExit(100)
    rows=[]
    with (gpu_lock('oegproc-c28-author-structure-local-parity',timeout_sec=5) if device=='cuda' else contextlib.nullcontext()):
        if device=='cuda' and not idle():raise SystemExit(100)
        for x,y in ((103,217),(388,455),(0,0),(736,736)):
            t=time.perf_counter();a=actual_filter_tile(rgb,gray,(x,y,x+288,y+288),device,torch.float32)
            b=full[y:y+288,x:x+288]
            delta=np.abs(a-b)
            code_delta=np.abs(writer(a).astype(np.int16)-writer(b).astype(np.int16))
            row=dict(origin=[x,y],independent_device=device,max_float_delta=float(delta.max()),max_code_delta=int(code_delta.max()),within_one_fraction=float(np.mean(code_delta<=1)),seconds=time.perf_counter()-t)
            assert row['max_float_delta']<2e-5 and row['max_code_delta']<=1,row
            rows.append(row);print('C28_LOCAL_PARITY',row,flush=True)
    write_json(rr/'parity_review.json',dict(actual_original_source_parity_reviewed=True,actual_author_first_stage_sha256=sha(R/'actual_author_stage.json'),actual_independent_full_original_parity_sha256=sha(rr/'independent_original_author_parity.json'),original_port_summary_sha256=sha(rr/'summary.json'),actual_independent_local_requests=rows,scope='Complete native original author S/N output all codes within 1, independently varied absolute source tile/halo requests for actual author filter. Scientific material performance/quality not yet qualified.'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mat',type=int,choices=[125,5],default=125);ap.add_argument('--compare-existing',action='store_true');ap.add_argument('--verify-local',action='store_true');ap.add_argument('--double',action='store_true');ap.add_argument('--cpu',action='store_true');a=ap.parse_args()
    if a.compare_existing:compare_existing()
    elif a.verify_local:verify_local_125('cpu' if a.cpu else 'cuda')
    elif a.cpu:run(a.mat,'cpu',a.double)
    else:
        if not idle():raise SystemExit(100)
        with gpu_lock('oegproc-c28-actual-author-structure-port',timeout_sec=5):
            if not idle():raise SystemExit(100)
            run(a.mat,'cuda',a.double)
