"""C22 one actual colour-only author Texton extension of immutable C19 geometry packet."""
import sys,math,struct,zlib,json,inspect,time,hashlib,subprocess,gc
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
import codec as cc,micro_relief as mr,chart_codec as c,source_correspondence as corr,texton_noise as tn
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W;R=cc.R;REG='cdc1b7d';LOCK='f068550bbf37a8f022078a6fe67866070c8cb1491bd47414bf76447abfa22adf'
MAGIC=b'OEGCRI01';HEAD=struct.Struct('<8sHHHBI6f');SEED=7019
def setup():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert hashlib.sha256(b).hexdigest()==LOCK and (cc.ROOT/cc.audit.DOC).read_bytes().startswith(b)
    (R/'color_micro_preregistration.md').write_bytes(b)
    code=inspect.getsource(tn.compute_texton);needle='target=np.cov(u.reshape(-1,nc).T,bias=True)';assert code.count(needle)==1
    ns=dict(tn.__dict__);exec(compile(code.replace(needle,'target=np.atleast_2d(np.cov(u.reshape(-1,nc).T,bias=True))'),str(tn.__file__),'exec'),ns)
    return ns['compute_texton']
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        magic,self.w,self.h,g,nc,self.seed,*vals=HEAD.unpack_from(data);assert magic==MAGIC and nc in (1,3)
        off=HEAD.size;parts=[]
        for i in range(2+nc):
            n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.inner=mr.Decoder(parts[0],work);assert (self.w,self.h)==(self.inner.w,self.inner.h)
        self.kernel=np.stack([(corr.unpack_scalar(parts[1+i],tn.S,tn.S,work/f'color_k{i}').astype(np.float32)-128)*np.float32(vals[i]) for i in range(nc)],axis=2)
        self.gain=2**(corr.unpack_scalar(parts[-1],g,g,work/'color_gain').astype(np.float32)/255*4-2)
        self.axis=np.array(vals[3:],np.float32);self.nc=nc;self.increment_B=len(data)-len(parts[0]);self.size=len(data)
    def decode(self,rect=None):
        a,info=self.inner.decode(rect);rr=rect or (0,0,self.w,self.h)
        noise,s=tn.synth(self.kernel,rr,self.seed)
        if self.nc==1:noise=noise*self.axis[None,None,:]
        lin=tn.lin(a[:,:,:3].astype(np.float32)/255)+noise*corr.grid_sample(self.gain,rr,self.w,self.h)[:,:,None]
        a[:,:,:3]=c.rgb8(tn.srgb(np.clip(lin,0,1)))
        return a,dict(inner=info,actual_full_input_B=self.size,increment_B=self.increment_B,color_kernel_B=self.kernel.nbytes,color_gain_B=self.gain.nbytes,color_sampler=s)
def run(mi,compute):
    work=W/f'mat{mi}/color_micro';rep=R/f'mat{mi}/color_micro';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);assert not (work/'actual.oegcri').exists()
    sc,md,src=canonical_source(mi);h,w=src['nx'].shape;assert h==w==4096
    orig=W/f'mat{mi}/micro';packet=orig/'actual.oegmhr';inner=packet.read_bytes();base=np.load(orig/'reconstructed_u8.npy',mmap_mode='r')
    res=tn.lin(src['albedo'])-tn.lin(base[:,:,:3].astype(np.float32)/255);hp=res-gaussian_filter(res,(8,8,0),mode='wrap');del res;gc.collect()
    co=np.cov(hp[::4,::4,:].reshape(-1,3),rowvar=False,bias=True);ev,U=np.linalg.eigh(co);share=float(ev[-1]/max(1e-16,ev.sum()))
    nc=1 if share>=.92 else 3
    axis=U[:,-1].astype(np.float32)
    if axis[np.argmax(np.abs(axis))]<0:axis=-axis
    field=np.einsum('hwi,i->hw',hp,axis)[:,:,None] if nc==1 else hp
    if nc==1:del hp
    mu=field.mean((0,1));sd=np.maximum(1e-8,field.std((0,1)));scores=[]
    for y in range(0,h-511,256):
        for x in range(0,w-511,256):
            q=field[y:y+512,x:x+512];scores.append((float(np.mean(((q.mean((0,1))-mu)/sd)**2+((q.std((0,1))-sd)/sd)**2)),y,x))
    _,y,x=min(scores);sample=field[y:y+512,x:x+512].copy();t=time.perf_counter();kernel,ast=compute(sample,SEED);ast['seconds']=time.perf_counter()-t
    scales=np.maximum(1e-8,np.abs(kernel).max((0,1))/127).astype(np.float32)
    qs=np.rint(kernel/scales+128).clip(1,255).astype(np.uint8);parts=[('inner_actual',inner)];actual=[];qstats=[]
    for i in range(nc):
        b,st=corr.pack_scalar(qs[:,:,i],work/f'kernel{i}');parts.append((f'color_kernel{i}',b));qstats.append(st);actual.append((corr.unpack_scalar(b,tn.S,tn.S,work/f'actual_kernel{i}').astype(np.float32)-128)*scales[i])
    kernel=np.stack(actual,axis=2);noise,ns=tn.synth(kernel,(0,0,w,h),SEED);g=64 if nc==1 else 32
    se=corr.box(np.sum(field*field,axis=2),g,g);ne=corr.box(np.sum(noise*noise,axis=2),g,g);gain=np.clip(np.sqrt(se/np.maximum(ne,1e-12)),.25,4);q=c.rgb8((np.log2(gain)+2)/4);gb,gs=corr.pack_scalar(q,work/'gain');parts.append(('color_gain',gb))
    scales=list(scales)+[0.]*(3-nc);data=HEAD.pack(MAGIC,w,h,g,nc,SEED,*scales,*axis);cost={}
    for name,p in parts:data=cc.partpack(data,name,cost,p)
    data+=struct.pack('<I',zlib.crc32(data)&0xffffffff)
    physical=dict(source_covariance=co.tolist(),PCA_eigenvalues=ev.tolist(),first_direction_energy_fraction=share,actual_channels=nc,source_representative_crop=[x,y,512,512],actual_gain_grid=g,source_energy=float(se.mean()),actual_generated_energy_before_gain=float(ne.mean()),gain_clamp_fraction=[float((gain<=.25).mean()),float((gain>=4).mean())])
    del noise,field,se,ne,gain;gc.collect()
    ledger=dict(actual_bytes=len(data),actual_bpp=len(data)*8/(w*h),immutable_C19_B=len(inner),immutable_C19_sha256=sha(packet),actual_increment_B=len(data)-len(inner),increment_cap_B=6000,section_B=cost,header_crc_B=len(data)-sum(cost.values()))
    report=dict(material=mi,ledger=ledger,physical=physical,author_stats=ast,author_numeric_kernel=qstats,actual_gain=gs,encode_noise_sampler=ns)
    print('C22_RATE',mi,ledger,physical,flush=True)
    if ledger['actual_increment_B']>6000:
        (work/'over_cap.oegcri').write_bytes(data);write_json(rep/'summary.json',dict(report,status='OVER_INCREMENTAL_CAP_STOP'));return
    p=work/'actual.oegcri';p.write_bytes(data);ledger.update(path=str(p),sha256=sha(p));dd=work/'decode';dd.mkdir(exist_ok=True);t=time.perf_counter();d=Decoder(p.read_bytes(),dd);out,full=d.decode();full['seconds']=time.perf_counter()-t
    assert np.array_equal(out[:,:,3:],base[:,:,3:]);np.save(work/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
        t=time.perf_counter();d=Decoder(p.read_bytes(),dd);q,st=d.decode((x,y,x+288,y+288));delta=np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16));assert delta.max()==0;st.update(origin=[x,y],seconds=time.perf_counter()-t,self_full_delta=int(delta.max()));loc.append(st)
    report.update(status='ACTUAL_COLOR_MICRO_RESEARCH_NOT_CERTIFIED',original_C19_all_six_noncolor_codes_exact=True,full=full,independent_local=loc,native_ab=save_ab(src,c.to_maps(out),rep));write_json(rep/'summary.json',report);print('C22_FINISHED',mi,len(data),flush=True)
if __name__=='__main__':
    compute=setup()
    for mi in (5,202):run(mi,compute)
