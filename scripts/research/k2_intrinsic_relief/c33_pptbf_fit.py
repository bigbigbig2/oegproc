"""C33 finite actual native source inverse optimization, original PPTBF forward.
Nine continuous/discrete source physical shape parameters, no Judge/DISTS access."""
from pathlib import Path
import sys,os,ast,subprocess,time,json
import numpy as np
from c33_pptbf_qualify import W,R,ENV,AUTHOR,ROOT,sha,save,gpu_state,idle
from scipy.optimize import differential_evolution
SHA='21da8bce15936d64ae8e52715395fbc3007ae7129160d0b7f0bb58e5560602b4'
SELECTION=(4,5,6,7) # source-only visual morphology: true irregular cellular metal; rows0-3 regular grooves
def feat():
    # Reuse exact source feature function without importing unavailable project dependencies.
    f=Path(__file__).with_name('c33_pptbf_source.py');t=ast.parse(f.read_text('utf-8-sig'));n=next(q for q in t.body if isinstance(q,ast.FunctionDef) and q.name=='features')
    ns={'np':np};exec(compile(ast.Module(body=[n],type_ignores=[]),str(f),'exec'),ns);return ns['features']
def physical_args(v):
    return np.asarray([.37,.23,np.exp(v[0]),0.,v[1],v[2],.5,.65,.65,v[3],.5,v[4],v[8],v[6],v[5],.5,v[7]],dtype=np.float32)
class Author:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl;dev=next(d for p in cl.get_platforms() for d in p.get_devices() if 'RTX 5060' in d.name)
        self.ctx=cl.Context([dev]);self.queue=cl.CommandQueue(self.ctx);p=W/'pptbf_compatibility.cl';assert sha(p)==SHA
        self.program=cl.Program(self.ctx,p.read_bytes().decode('latin1')).build()
        self.local=cl.Kernel(self.program,'pptbf_local');self.device=dev.name
    def height(self,rect,args):
        x,y,w,h=map(int,rect);cl=self.cl
        z=np.zeros((h,w),np.float32);b=cl.Buffer(self.ctx,cl.mem_flags.WRITE_ONLY,z.nbytes)
        par=[np.float32(v) if i!=4 else np.int32(v) for i,v in enumerate(args)]
        self.local(self.queue,(h,w),None,np.uint32(4096),np.int32(x),np.int32(y),np.int32(w),*par,b)
        cl.enqueue_copy(self.queue,z,b).wait();return z
def worker():
    t0=time.monotonic();a=Author();d=np.load(W/'source_observations.npz');f=feat();rects=d['rects'][list(SELECTION)];target=d['features'][list(SELECTION)]
    # robust standardization only by source morphology variation/magnitude
    med=np.median(target,axis=0);scale=np.maximum(.15,np.maximum(np.abs(med)*.2,np.std(target,axis=0)))
    best=None;records=[];rng=13579;maxeval=270;maxsec=180.
    def loss(v):
        nonlocal best
        if time.monotonic()-t0>maxsec or len(records)>=maxeval:raise TimeoutError('fixed source evaluation budget reached')
        args=physical_args(v);patches=[a.height(r,args) for r in rects]
        losses=[]
        for sign in (1,-1):
            fs=[];norm=[]
            for patch in patches:
                q,n=f(sign*patch);fs.append(q);norm.append(n)
            vv=np.asarray(fs)
            if not np.isfinite(vv).all() or min(norm)<1e-6:cost=1e8
            else:cost=float(np.mean(np.sqrt(1.+((np.median(vv,axis=0)-med)/scale)**2)-1.))
            losses.append((cost,sign,float(np.median(norm)),vv))
        value,sign,norm,vv=min(losses,key=lambda x:x[0]);records.append((float(value),[float(q) for q in v],sign,norm))
        if best is None or value<best[0]:
            best=(value,args.copy(),sign,norm,vv.copy())
            print('C33_BEST',len(records),value,sign,norm,args.tolist(),flush=True)
        return value
    bounds=[(np.log(40),np.log(900)),(0,13),(.2,.98),(0,.10),(.05,.98),(.04,.95),(0,.5),(0,.99),(.1,.98)]
    # fixed 45-population, 5 generations =270 maximum actual invocations, no polishing.
    result=None
    try:
        result=differential_evolution(loss,bounds,integrality=[False,True,False,False,False,False,False,False,False],seed=rng,popsize=5,maxiter=5,polish=False,workers=1,updating='immediate')
    except TimeoutError as e:
        print(str(e),flush=True)
    assert best is not None
    val,args,sign,norm,v=best
    # Actual fitted shape distribution vs source. No claim source pixel parity.
    row=dict(status='ORIGINAL_COMPLETE_PPTBF_SOURCE_ONLY_FIXED_INVERSE',source_patch_selection=list(SELECTION),source_rects=rects.tolist(),source_target_features=target.tolist(),actual_generated_features=v.tolist(),fixed_bounds=[list(map(float,q)) for q in bounds],fixed_max_evals=maxeval,evaluations=len(records),seed=rng,elapsed_seconds=time.monotonic()-t0,actual_candidate_parameters=args.tolist(),sign=sign,raw_slope_norm=norm,objective_best=val,first_eval=records[0][0],successful=bool(val<1e8),records=records,source_sha256=sha(W/'source_observations.npz'),author_compatibility_sha256=SHA,device=a.device,scope='Fixed native 128x128 actual source chart patches; original complete forward, SciPy differential_evolution; distribution/curvature/lag source-only objective, no author inverse paper claim.')
    save('inverse_fit.json',row);print('C33_FIT',val,sign,norm,len(records),time.monotonic()-t0,flush=True)
    # Full native scalar original program generated independently using actual fit params,
    # chunks to keep bounded per-dispatch working set.
    if not row['successful']:return 3
    for q in range(0,2048,256):
        z=a.height((-1,q-1,4098,min(256,2048-q)+2),args)
        if not np.isfinite(z).all():return 4
        np.save(W/f'author_height_y{q:04d}.npy',z)
    # Independent source-free local requests including both selected texture zones.
    for i,(x,y) in enumerate(((2192,1696),(2400,736),(3060,1280))):
        z=a.height((x-1,y-1,290,290),args);np.save(W/f'author_local{i}.npy',z)
    save('actual_native_author_forward.json',dict(status='ORIGINAL_AUTHOR_NATIVE_COMPLETE_RAW_SCALAR',source_free=True,raw_kernel_hash=SHA,actual_shape=[2048,4096],local_rects=[[2192,1696,288,288],[2400,736,288,288],[3060,1280,288,288]],slabs=[dict(y=y,sha=sha(W/f'author_height_y{y:04d}.npy')) for y in range(0,2048,256)],local_hashes=[sha(W/f'author_local{i}.npy') for i in range(3)],total_raw_seconds=time.monotonic()-t0))
    return 0
def launch():
    sys.path.insert(0,str(ROOT/'src'));from oegproc.bc_tail import gpu_lock
    a=gpu_state();print('BEFORE',a,flush=True)
    if not idle(a):return 100
    with gpu_lock('oegproc-c33-original-pptbf-inverse',timeout_sec=5):
        a=gpu_state();print('LOCKED',a,flush=True)
        if not idle(a):return 100
        with (R/'inverse_fit.log').open('wb') as f:
            r=subprocess.run([str(ENV),'-B',str(Path(__file__).resolve()),'worker'],cwd=AUTHOR,stdout=f,stderr=subprocess.STDOUT,timeout=240,env=dict(os.environ,PYOPENCL_NO_CACHE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
    return r.returncode
if __name__=='__main__':raise SystemExit(worker() if len(sys.argv)>1 else launch())
