"""C19 actual nested source-relief and scalar author Texton micro-height, gradient together."""
from pathlib import Path
import sys,inspect,json,gc,math,struct,zlib,time,subprocess,hashlib
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
import codec as cc
import audit,chart_codec as c,chart_data_fix as f,source_correspondence as corr,texton_noise as tn
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W;R=cc.R;REG='56a5e24';LOCK='bd828779c01aabf3295eeeb896d1de7635a69fa84e949b9d16c15022a4598315'
MAGIC=b'OEGMHR01';HEAD=struct.Struct('<8sHHHfI');SEED=2021
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert hashlib.sha256(old).hexdigest()==LOCK and (cc.ROOT/audit.DOC).read_bytes().startswith(old)
    (R/'micro_preregistration.md').write_bytes(old)
    assert subprocess.check_output(['git','-C',str(tn.AUTHOR),'rev-parse','HEAD'],text=True).strip()==tn.REV
    # The actual existing author port is preserved; 1-channel np.cov returns a scalar, original math requires 1x1.
    code=inspect.getsource(tn.compute_texton)
    needle='target=np.cov(u.reshape(-1,nc).T,bias=True)'
    assert code.count(needle)==1
    ns=dict(tn.__dict__);exec(compile(code.replace(needle,'target=np.atleast_2d(np.cov(u.reshape(-1,nc).T,bias=True))'),str(Path(tn.__file__)), 'exec'),ns)
    return ns['compute_texton']
def base_parts(p):
    off=cc.HEAD.size;parts=[]
    for name in ('color','physical1','physical2'):
        n=struct.unpack_from('<I',p,off)[0];off+=4;parts.append((name,p[off:off+n]));off+=n
    return parts
def noise_periodic(kernel,rect,w,h,seed):
    x,y,X,Y=rect;out=np.empty((Y-y,X-x),np.float32);stats=dict(cells=0,points=0,negative_count_clamps=0,positive_cap_clamps=0)
    y0=y
    while y0<Y:
        ry=y0%h;ny=min(Y-y0,h-ry);x0=x
        while x0<X:
            rx=x0%w;nx=min(X-x0,w-rx)
            a,s=tn.synth(kernel,(rx,ry,rx+nx,ry+ny),seed);out[y0-y:y0-y+ny,x0-x:x0-x+nx]=a[:,:,0]
            for k in stats:stats[k]+=s[k]
            x0+=nx
        y0+=ny
    return out,stats
def height_rect(inner,rect):
    if rect is None:return inner.wave(0)
    x,y,X,Y=rect;Q=cc.Q;M=cc.MARGIN
    ox=(x//Q)*Q-M;oy=(y//Q)*Q-M;Xr=math.ceil(X/Q)*Q+M;Yr=math.ceil(Y/Q)*Q+M
    a=inner.wave(0,(ox,oy,Xr,Yr));return a[y-oy:Y-oy,x-ox:X-ox]
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        magic,self.w,self.h,self.g,scale,self.seed=HEAD.unpack_from(data);assert magic==MAGIC and self.g in (16,32)
        off=HEAD.size;parts=[]
        for _ in range(3):
            n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.inner=cc.Decoder(parts[0],work);assert self.inner.height==1 and (self.inner.w,self.inner.h)==(self.w,self.h)
        self.kernel=((corr.unpack_scalar(parts[1],tn.S,tn.S,work/'dec_kernel').astype(np.float32)-128)*np.float32(scale))[:,:,None]
        self.gain=2**(corr.unpack_scalar(parts[2],self.g,self.g,work/'dec_gain').astype(np.float32)/255*4-2)
        self.outer_cost=len(data)-len(parts[0]);self.size=len(data)
    def decode(self,rect=None):
        self.inner.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h)
        rr=(x-1,y-1,X+1,Y+1) if rect is not None else (0,0,self.w,self.h)
        z=height_rect(self.inner,rr if rect is not None else None);noise,stats=noise_periodic(self.kernel,rr,self.w,self.h,self.seed)
        z+=noise*corr.grid_sample(self.gain,rr,self.w,self.h)
        nx=audit.deriv(z,1)+self.inner.mx;ny=audit.deriv(z,0)+self.inner.my
        if rect is not None:nx=nx[1:-1,1:-1];ny=ny[1:-1,1:-1]
        l=np.sqrt(1+nx*nx+ny*ny);nx/=l;ny/=l
        lo=corr.grid_sample(self.inner.base,(x,y,X,Y),self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3]=c.rgb8(nx*.5+.5);out[:,:,4]=c.rgb8(ny*.5+.5);out[:,:,5:]=lo[:,:,3:]
        stats.update(logical_selected_read_B=self.outer_cost+self.inner.base_and_index_read+sum(self.inner.directory[k][1] for k in self.inner.read),actual_full_input_B=self.size,tiles=len(self.inner.read),kernel_B=self.kernel.nbytes,gain_B=self.gain.nbytes)
        return out,stats
def run(mi,compute):
    work=W/f'mat{mi}/micro';rep=R/f'mat{mi}/micro';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
    assert not (work/'actual.oegmhr').exists();sc,md,src=canonical_source(mi)
    h,w=src['nx'].shape;budget=math.floor(w*h*.05/8);reserve=3072 if w>=4096 else 2048;g=32 if w>=4096 else 16
    old=W/f'mat{mi}/relief/actual.oegrlf';ob=old.read_bytes();base=base_parts(ob)
    sx,sy,clip=audit.slope(src);mx=float(sx.mean());my=float(sy.mean());sx-=mx;sy-=my
    z=audit.author_fft(sy,sx);z-=z.mean();del sx,sy;gc.collect()
    if len(ob)<=budget-reserve:
        inner=ob;repack=False;attempts=[]
    else:
        fields=cc.bands(z);best,attempts=cc.fit(fields,True,w,h,(mx,my),base,budget-reserve,work);del fields;gc.collect()
        if best is None:write_json(rep/'summary.json',dict(status='NO_INNER_ACTUAL_PACKET',attempts=attempts));return
        inner=best[0];repack=True
    ip=work/'inner.oegrlf';ip.write_bytes(inner);dd=work/'decode';dd.mkdir(exist_ok=True);ctx=cc.Decoder(ip.read_bytes(),dd);hz=ctx.wave(0);resid=z-hz;del z,hz,ctx;gc.collect()
    hp=resid-gaussian_filter(resid,4,mode='wrap');del resid;gc.collect()
    sd=float(hp.std());mu=float(hp.mean());scores=[]
    for y in range(0,h-511,256):
        for x in range(0,w-511,256):
            q=hp[y:y+512,x:x+512];scores.append((((float(q.mean())-mu)/max(sd,1e-5))**2+((float(q.std())-sd)/max(sd,1e-5))**2,y,x))
    _,y,x=min(scores);sample=hp[y:y+512,x:x+512,None].copy();tk=time.perf_counter();kernel,ast=compute(sample,SEED);ast['seconds']=time.perf_counter()-tk
    scale=np.float32(max(1e-8,np.abs(kernel).max()/127));codes=np.rint(kernel/scale+128).clip(1,255).astype(np.uint8)[:,:,0];kb,ks=corr.pack_scalar(codes,work/'kernel')
    actualkernel=((corr.unpack_scalar(kb,tn.S,tn.S,work/'actual_kernel').astype(np.float32)-128)*scale)[:,:,None]
    znoise,ns=noise_periodic(actualkernel,(0,0,w,h),w,h,SEED)
    e=corr.box(audit.deriv(hp,0)**2+audit.deriv(hp,1)**2,g,g);ne=corr.box(audit.deriv(znoise,0)**2+audit.deriv(znoise,1)**2,g,g)
    gain=np.clip(np.sqrt(e/np.maximum(ne,1e-10)),.25,4);q=c.rgb8((np.log2(gain)+2)/4);gb,gs=corr.pack_scalar(q,work/'gain')
    physical=dict(source_highpass_height_std=sd,source_gradient_energy=float(e.mean()),actual_noise_gradient_energy_before_gain=float(ne.mean()),gain_min=float(gain.min()),gain_max=float(gain.max()),gain_mean=float(gain.mean()),clamp_frac=[float((gain<=.25).mean()),float((gain>=4).mean())])
    del znoise,hp,e,ne;gc.collect()
    blob=HEAD.pack(MAGIC,w,h,g,float(scale),SEED);cost={}
    for n,p in (('actual_inner',inner),('kernel',kb),('gain',gb)):blob=cc.partpack(blob,n,cost,p)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    ledger=dict(actual_bytes=len(blob),bpp=len(blob)*8/(h*w),budget=budget,sections_B=cost,header_crc_B=len(blob)-sum(cost.values()),actual_inner_sha256=sha(ip),original_C18_inner_sha256=sha(old),repack_rate_only=repack,inner_bytes=len(inner),original_C18_bytes=len(ob),same_original_base_bytes=base_parts(inner)==base)
    print('C19_RATE',mi,ledger,flush=True)
    result=dict(ledger=ledger,inner_rate_attempts=attempts,author_stats=ast,source_crop=[x,y,512,512],source_physical=physical,actual_kernel=ks,actual_gain=gs,noise_prior=ns,original_core_sha256=sha(tn.__file__),source_scalar_compatibility='np.atleast_2d for 1x1 covariance only')
    if len(blob)>budget:
        (work/'over_budget.oegmhr').write_bytes(blob);write_json(rep/'summary.json',dict(result,status='OVER_ACTUAL_BUDGET'));return
    fp=work/'actual.oegmhr';fp.write_bytes(blob);ledger.update(packet=str(fp),sha256=sha(fp))
    t=time.perf_counter();d=Decoder(fp.read_bytes(),dd);out,full=d.decode();full['seconds']=time.perf_counter()-t;np.save(work/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
        t=time.perf_counter();a=Decoder(fp.read_bytes(),dd);q,ss=a.decode((x,y,x+288,y+288));delta=np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16));ss.update(origin=[x,y],seconds=time.perf_counter()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)));assert delta.max()<=1 and np.count_nonzero(delta)<16;loc.append(ss)
    vis=save_ab(src,c.to_maps(out),rep);write_json(rep/'summary.json',dict(result,status='ACTUAL_C19_RESEARCH_NOT_CERTIFIED',full=full,independent_local=loc,native_ab=vis))
    print('C19_FINISHED',mi,len(blob),loc,flush=True)
if __name__=='__main__':
    compute=setup()
    for mi in map(int,sys.argv[1:]):run(mi,compute)
