"""C33 original author OpenCL compatibility and absolute-coordinate qualification only."""
from pathlib import Path
import sys,os,subprocess,time,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C33_pptbf'
R=ROOT/'artifacts/gate_reports/k2_intrinsic_relief_20261228/C33_pptbf'
AUTHOR=ROOT/'open_source_refs/DiffPPTBF/estimation2'
ENV=W.parent/'multiscale_label_env/Scripts/python.exe'
REG='1a6e67f';DOC='docs/research/20261228-k2-intrinsic-relief.md'
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=R/name;assert not p.exists();p.write_text(json.dumps(value,indent=2)+'\n','utf-8')
def gpu_state():
    r=[]
    for _ in range(4):
        v=tuple(map(float,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')));r.append(v);time.sleep(.4)
    return r
def idle(a):
    s=subprocess.check_output(['tasklist'],text=True,errors='replace').lower()
    return all(u<25 and m<2500 and p<=35 for u,m,p in a) and not any(v in s for v in ('funsim.exe','blender.exe','unity.exe','unrealeditor.exe'))
def launch():
    sys.path.insert(0,str(ROOT/'src'))
    from oegproc.bc_tail import gpu_lock
    raw=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT)
    assert (ROOT/DOC).read_bytes().startswith(raw)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    if not (R/'preregistered_protocol.md').exists():(R/'preregistered_protocol.md').write_bytes(raw)
    a=gpu_state();print('BEFORE',a,flush=True)
    if not idle(a):return 100
    with gpu_lock('oegproc-c33-original-pptbf-qualification',timeout_sec=5):
        a=gpu_state();print('LOCKED',a,flush=True)
        if not idle(a):return 100
        with (R/'original_author_compile.log').open('wb') as f:
            original=subprocess.run([str(ENV),'-B','-c',"import pptbf_opencl_module as m;print(m.device.name)"],cwd=AUTHOR,stdout=f,stderr=subprocess.STDOUT,timeout=60,env=dict(os.environ,PYOPENCL_NO_CACHE='1',PYTHONDONTWRITEBYTECODE='1'))
        print('ORIGINAL_EXIT',original.returncode,flush=True)
        with (R/'compatibility_qualification.log').open('wb') as f:
            result=subprocess.run([str(ENV),'-B',str(Path(__file__).resolve()),'worker'],cwd=AUTHOR,stdout=f,stderr=subprocess.STDOUT,timeout=80,env=dict(os.environ,PYOPENCL_NO_CACHE='1',PYTHONDONTWRITEBYTECODE='1'))
    return result.returncode

def worker():
    import pyopencl as cl
    dev=next(d for p in cl.get_platforms() for d in p.get_devices() if 'RTX 5060' in d.name)
    ctx=cl.Context([dev]);queue=cl.CommandQueue(ctx)
    raw=(AUTHOR/'pptbf_opencl.cl').read_bytes().decode('latin1')
    assert raw.count('__global __write_only')==5
    # OpenCL pointer access flags are valid only for image/pipe; buffer objects
    # remain host WRITE_ONLY, actual pointee and all author computations unchanged.
    fixed=raw.replace('__global __write_only','__global')
    assert fixed.replace('__global float *agauss_values','__global __write_only float *agauss_values') != raw
    wrapper=r"""
__kernel void pptbf_local(const uint size, const int x0, const int y0,
  const int width, float tx, float ty, float zoom, float alpha, int tt,
  float jitter, float theta, float zetax, float zetay, float amp, float larp,
  float normblend, float winfeatcorrel, float feataniso, float sigcos,
  float deltaorient, float wsmooth, __global float *image_g) {
  int i=get_global_id(0),j=get_global_id(1);
  float x=(float)(j+x0)/(float)size,y=(float)(i+y0)/(float)size;
  image_g[i*width+j]=procedural_pptbf(x,y,tx,ty,zoom,alpha,tt,jitter,
    theta,zetax,zetay,amp,larp,normblend,winfeatcorrel,feataniso,sigcos,deltaorient,wsmooth);
}
"""
    # Exact original nonstandard vector table remains as authored, compiler diagnostics retained.
    text=fixed+wrapper
    (W/'pptbf_compatibility.cl').write_bytes(text.encode('latin1'))
    prog=cl.Program(ctx,text).build();orig=cl.Kernel(prog,'pptbf');loc=cl.Kernel(prog,'pptbf_local')
    params=[np.float32(v) for v in (.37,.23,19.,0.)]+[np.int32(8)]+[np.float32(v) for v in (.7,.5,.5,.5,.3,.5,.5,.4,.2,.4,.5,.5)]
    def gen(rect=None):
        size=256
        if rect:
            x,y,w,h=rect
        else:
            x=y=0;w=h=size
        out=np.zeros((h,w),np.float32);b=cl.Buffer(ctx,cl.mem_flags.WRITE_ONLY,out.nbytes)
        args=[np.uint32(size)]+([np.int32(x),np.int32(y),np.int32(w)] if rect else [])+params+[b]
        t=time.perf_counter()
        (loc if rect else orig)(queue,(h,w),None,*args)
        cl.enqueue_copy(queue,out,b).wait()
        return out,time.perf_counter()-t
    a,t0=gen();b,t1=gen();rect=(67,39,91,113);c,t2=gen(rect)
    q=a[39:152,67:158]
    finite=bool(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all())
    row=dict(status='ORIGINAL_CORE_COMPATIBILITY_ONLY_NOT_MATERIAL',author_hash=sha(AUTHOR/'pptbf_opencl.cl'),noise_hash=sha(AUTHOR/'noise.h'),original_wrapper_hash=sha(AUTHOR/'pptbf_opencl_module.py'),compatibility_hash=sha(W/'pptbf_compatibility.cl'),author_revision=subprocess.check_output(['git','-C',str(AUTHOR.parent),'rev-parse','HEAD'],text=True).strip(),device=dev.name,driver=dev.driver_version,cl_c=dev.opencl_c_version,finite=finite,std=float(a.std()),repeat_exact=bool(np.array_equal(a,b)),local_exact=bool(np.array_equal(q,c)),repeat_max_delta=float(np.max(np.abs(a-b))),local_max_delta=float(np.max(np.abs(q-c))),seconds=[t0,t1,t2],parameters=[float(x) for x in params],scope='Only five invalid buffer-output qualifiers removed. Original whole forward and thin absolute-coordinate output adapter; author G table warnings preserved. Not fitted material or native quality; no user GPU workload interrupted.')
    save('author_compatibility.json',row);print(row,flush=True)
    return 0 if finite and a.std()>1e-6 and row['repeat_exact'] and row['local_exact'] else 2

if __name__=='__main__':
    raise SystemExit(worker() if len(sys.argv)>1 else launch())
