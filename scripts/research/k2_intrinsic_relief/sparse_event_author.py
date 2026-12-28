"""C30 original SPORCO author numerical qualification and fixed shared dictionary training."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import numpy as np
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C30_sparse_events';R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C30_sparse_events'
AUTHOR=W.parent/'SPORCO_author';sys.path[:0]=[str(AUTHOR),str(ROOT/'src')]
from sporco import fft
fft.pyfftw_threads=2;fft.pyfftw_planner_effort='FFTW_ESTIMATE'
from sporco.admm import cbpdn
from sporco.dictlrn import onlinecdl
from oegproc.bc_tail import gpu_lock
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2),encoding='utf8')
def idle():
    # Desktop display compositor is not a live compute workload; verify sustained low power/usage.
    samples=[]
    for _ in range(4):
        a=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
        samples.append((int(a[0]),int(a[1]),float(a[2])));time.sleep(.5)
    procs=subprocess.check_output(['tasklist','/FO','CSV','/NH'],text=True,errors='replace').lower()
    busy=any(q in procs for q in ('funsim','blender.exe','unity.exe','unrealeditor.exe'))
    print('C30_GPU_IDLE_EVIDENCE',samples,'external_render_simulation',busy,flush=True)
    return not busy and all(u<=25 and m<2500 and p<=35 for u,m,p in samples)
def opt(cls,mi=50):
    return cls.Options({'Verbose':False,'MaxMainIter':mi,'RelStopTol':1e-4,'AutoRho':{'Enabled':True},'AuxVarObj':False,'DataType':np.float32})
def load():
    assert subprocess.check_output(['git','-C',str(AUTHOR),'rev-parse','HEAD'],text=True).strip()=='48e672d2ce1c97d0f9731087421e044913a78fd9'
    proof=json.loads((R/'training_sources.json').read_text('utf8'))
    assert sha(W/'train_patches.npy')==proof['patches_sha']
    return np.load(W/'train_patches.npy')
def initialization():
    return np.random.default_rng(20261229).standard_normal((16,16,2,32),dtype=np.float32)
def solve_test_cpu():
    a=load()[0];d=initialization();d/=np.sqrt((d*d).sum(axis=(0,1,2),keepdims=True))
    t=time.monotonic();b=cbpdn.ConvBPDN(d,a,.2,opt(cbpdn.ConvBPDN),dimK=0);x=b.solve()
    r=b.reconstruct().squeeze();assert r.shape==a.shape and np.isfinite(r).all()
    rr=dict(seconds=time.monotonic()-t,actual_source_shape=list(a.shape),actual_coeff_shape=list(x.shape),actual_nonzero=int(np.count_nonzero(x)),actual_source_residual_mse=float(np.mean((r-a)**2)),objective=float(b.getitstat().ObjFun[-1]))
    np.savez(W/'cpu_author_qualification.npz',X=x,reconstructed=r)
    save(R/'cpu_author_qualification.json',rr);print('C30_CPU',rr,flush=True)
def gpu():
    # Actual unmodified author's CuPy dynamic module, never silently use CPU fallback.
    import cupy as cp
    from sporco.cupy import cupy_enabled
    assert cupy_enabled(),'Actual CUDA unavailable, not permitted silent fallback'
    from sporco.cupy.admm import cbpdn as cpg
    from sporco.cupy.dictlrn import onlinecdl as olg
    cp.get_default_memory_pool().set_limit(size=4*1024**3)
    return cp,cpg,olg
def train():
    if not idle():raise SystemExit(100)
    with gpu_lock('oegproc-c30-original-sporco-shared-dictionary',timeout_sec=5):
        if not idle():raise SystemExit(100)
        cp,g,bg=gpu();a=load();d=initialization();d/=np.sqrt((d*d).sum(axis=(0,1,2),keepdims=True))
        t=time.monotonic();b=g.ConvBPDN(cp.asarray(d),cp.asarray(a[0]),.2,opt(g.ConvBPDN),dimK=0);x=b.solve();r=cp.asnumpy(b.reconstruct().squeeze())
        c=np.load(W/'cpu_author_qualification.npz');err=float(np.max(np.abs(r-c['reconstructed'])));rms=float(np.sqrt(np.mean((r-c['reconstructed'])**2)))
        cpu=json.loads((R/'cpu_author_qualification.json').read_text('utf8'))
        row=dict(gpu_seconds=time.monotonic()-t,max_difference=err,rms_difference=rms,objective=float(b.getitstat().ObjFun[-1]),cpu=cpu,actual_cuda=cp.cuda.runtime.runtimeGetVersion(),actual_cuda_device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        save(R/'gpu_author_qualification.json',row);print('C30_GPU_PARITY',row,flush=True)
        assert rms<1e-3 and abs(row['objective']-cpu['objective'])/max(abs(cpu['objective']),1e-6)<.005
        del b,x,r,c;cp.get_default_memory_pool().free_all_blocks()
        options=bg.OnlineConvBPDNDictLearn.Options({'Verbose':False,'ZeroMean':True,'eta_a':10.,'eta_b':20.,'DataType':np.float32,'CBPDN':{'rho':5.,'AutoRho':{'Enabled':True},'RelaxParam':1.8,'RelStopTol':1e-7,'MaxMainIter':50,'FastSolve':False,'DataType':np.float32}})
        model=bg.OnlineConvBPDNDictLearn(cp.asarray(d),.2,options,dimK=0)
        # Round robin independent source names rather than consecutive source-family bias.
        seq=[j*8+i for i in range(8) for j in range(8)]
        t=time.monotonic()
        for i,k in enumerate(seq):
            model.solve(cp.asarray(a[k]))
            if (i+1)%8==0:print('C30_CDL',i+1,time.monotonic()-t,cp.get_default_memory_pool().used_bytes(),flush=True)
        dd=cp.asnumpy(model.getdict()).squeeze()
        assert dd.shape==(16,16,2,32) and np.isfinite(dd).all()
        pp=W/'trained_dictionary_float.npy';np.save(pp,dd)
        save(R/'dictionary_training.json',dict(status='ACTUAL_ORIGINAL_AUTHOR_CDL',dictionary_shape=list(dd.shape),dictionary_sha256=sha(pp),actual_train_patches=64,actual_patch_sha256=sha(W/'train_patches.npy'),actual_train_seconds=time.monotonic()-t,original_source='https://github.com/bwohlberg/sporco',original_revision='48e672d2ce1c97d0f9731087421e044913a78fd9',original_cdl_sha256=sha(AUTHOR/'sporco/dictlrn/onlinecdl.py'),original_csc_sha256=sha(AUTHOR/'sporco/admm/cbpdn.py'),actual_gpu_memory_pool_total_B=cp.get_default_memory_pool().total_bytes(),dictionary_dtype=str(dd.dtype),lambda_value=.2,actual_train_updates=64,no_source_eval=True))
        print('C30_DICTIONARY_COMPLETE',pp,flush=True)
def solve_sources():
    if not idle():raise SystemExit(100)
    with gpu_lock('oegproc-c30-original-source-event-solver',timeout_sec=5):
        if not idle():raise SystemExit(100)
        cp,g,bg=gpu()
        dic=np.load(W/'actual_dictionary_float.npy')
        proof=json.loads((R/'dictionary_packet.json').read_text('utf8'));assert sha(W/'actual_dictionary_float.npy')==proof['actual_dictionary_sha256']
        d=cp.asarray(dic);total_start=time.monotonic()
        for mi in (5,105):
            p=W/f'mat{mi}';r=R/f'mat{mi}';work=p/'source_events';work.mkdir(exist_ok=True)
            rec=json.loads((r/'coarse.json').read_text('utf8'));assert sha(p/'source_residual.npy')==rec['source_encoder_residual_sha']
            src=np.load(p/'source_residual.npy',mmap_mode='r');h,w=src.shape[:2];rows=[]
            for y in range(0,h,512):
                for x in range(0,w,512):
                    fn=work/f'y{y:04d}_x{x:04d}.npy';log=fn.with_suffix('.json')
                    if fn.is_file():
                        row=json.loads(log.read_text('utf8'));assert sha(fn)==row['actual_events_sha256'];rows.append(row);continue
                    # User simulation or other render jobs take priority, release lock at checkpoint.
                    ps=subprocess.check_output(['tasklist','/FO','CSV','/NH'],text=True,errors='replace').lower()
                    if any(q in ps for q in ('funsim','blender.exe','unity.exe','unrealeditor.exe')):
                        print('C30_EXTERNAL_GPU_USER_WORK_PAUSE',mi,x,y,flush=True);raise SystemExit(100)
                    yy=np.arange(y-32,y+544)%h;xx=np.arange(x-32,x+544)%w
                    a=src[np.ix_(yy,xx)]
                    t=time.monotonic();b=g.ConvBPDN(d,cp.asarray(a),.2,opt(g.ConvBPDN),dimK=0)
                    z=b.solve();q=cp.asnumpy(z[32:544,32:544,0,0,:]);assert q.shape==(512,512,32) and np.isfinite(q).all()
                    f=q.reshape(-1);nz=np.flatnonzero(f)
                    # Candidate cap per core. Final selected count is checked below this cap,
                    # so the actual global strongest set is not truncated here.
                    keep=min(len(nz),rec['material_budget'])
                    if len(nz)>keep:nz=nz[np.argpartition(np.abs(f[nz]),-keep)[-keep:]]
                    yy,xx,kk=np.unravel_index(nz,q.shape)
                    arr=np.stack([yy+y,xx+x,kk,f[nz]],axis=1).astype(np.float32)
                    np.save(fn,arr)
                    row=dict(material=mi,x=x,y=y,source_core=512,encoder_halo=32,author_iterations=len(b.getitstat().ObjFun),actual_obj=float(b.getitstat().ObjFun[-1]),actual_original_nonzeros=int(np.count_nonzero(f)),encoder_candidate_events=len(arr),actual_events_sha256=sha(fn),gpu_pool_B=cp.get_default_memory_pool().total_bytes(),seconds=time.monotonic()-t)
                    save(log,row);rows.append(row)
                    if x==0 and y==0 and mi==5:
                        # The original actual author reconstruct from fixed (sparse, half quantized)
                        # actual source coefficient locations. A separate parser/convolution checks this.
                        a0=arr[np.argsort(-np.abs(arr[:,3]))[:min(1000,len(arr))]].copy()
                        a0[:,3]=a0[:,3].astype(np.float16).astype(np.float32)
                        X=cp.zeros((512,512,1,1,32),dtype=cp.float32)
                        ind=a0[:,:3].astype(np.int32);X[ind[:,0],ind[:,1],0,0,ind[:,2]]=cp.asarray(a0[:,3])
                        b0=g.ConvBPDN(d,cp.asarray(src[:512,:512]),.2,opt(g.ConvBPDN),dimK=0)
                        out=cp.asnumpy(b0.reconstruct(X).squeeze())
                        np.save(wp:=W/'author_reconstruction_parity_events.npy',a0)
                        np.save(W/'author_reconstruction_parity_float.npy',out)
                        save(R/'author_reconstruction_parity.json',dict(original_author_actual_event_count=len(a0),events_sha256=sha(wp),author_float_sha256=sha(W/'author_reconstruction_parity_float.npy'),scope='Actual sparse source-location event coefficients, original author reconstruct, not source fidelity gate'))
                        del b0,X,out
                    del b,z,q,f,arr;cp.get_default_memory_pool().free_all_blocks()
                    print('C30_SOURCE_EVENT',mi,x,y,row['actual_original_nonzeros'],row['encoder_candidate_events'],row['seconds'],row['gpu_pool_B'],flush=True)
            save(r/'source_events.json',dict(status='ORIGINAL_AUTHOR_COMPLETE_FULL_NATIVE_SOURCE_CSC',rows=rows,actual_cores=len(rows),native_wh=[w,h],elapsed_total_seconds=time.monotonic()-total_start,author_source_sha=sha(AUTHOR/'sporco/admm/cbpdn.py'),actual_dictionary_sha=proof['actual_dictionary_sha256']))

if __name__=='__main__':
    if sys.argv[1]=='cpu':solve_test_cpu()
    elif sys.argv[1]=='train':train()
    else:solve_sources()
