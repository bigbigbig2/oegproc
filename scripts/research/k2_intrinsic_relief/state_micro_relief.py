"""C25 actual original Texton scalar-height states, original source relief and complete true bytes."""
from pathlib import Path
import gc,json,math,struct,subprocess,time,zlib
import cv2,numpy as np
from scipy.ndimage import gaussian_filter
import codec as cc,audit,micro_relief as mr,label_state_capacity as ls,texton_noise as tn
import chart_codec as c,source_correspondence as corr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'mat5/state_micro';R=cc.R/'mat5/state_micro'
REG='cc7d3f1';MAGIC=b'OEGSMH01';HEAD=struct.Struct('<8sHHBBI')
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(old)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)
    return mr.setup()
def sections(data,head,count):
    assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    off=head.size;parts=[]
    for _ in range(count):
        n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
    assert off==len(data)-4
    return parts
def state_sample(hp,q,j):
    g=q.shape[0];n=hp.shape[0];cell=n//g
    for px in (512,256,128):
        size=px//cell
        mask=(q==j).astype(np.float32)
        a=cv2.copyMakeBorder(mask,size,size,size,size,cv2.BORDER_WRAP)
        purity=cv2.boxFilter(a,-1,(size,size),normalize=True)[size:-size,size:-size]
        y,x=np.unravel_index(np.argmax(purity),purity.shape);val=float(purity[y,x])
        if val>=.9:
            X=(x-size//2)*cell;Y=(y-size//2)*cell
            ix=np.arange(X,X+px)%n;iy=np.arange(Y,Y+px)%n
            return hp[np.ix_(iy,ix)][:,:,None].copy(),dict(label=j,source_crop=[int(X),int(Y),px,px],label_purity=val)
    raise RuntimeError(f'No registered source patch purity for state {j}')
def slope_covariance(kernel):
    # Original author exact bilinear spline covariance applied to a finite padded central derivative kernel.
    p=np.pad(kernel.astype(np.float64),((4,4),(4,4),(0,0)))
    return float(tn.covariance_noise(audit.deriv(p,0),1)[0,0]+tn.covariance_noise(audit.deriv(p,1),1)[0,0])
def quant_kernel(kernel,work):
    scale=np.float32(max(1e-8,np.abs(kernel).max()/127))
    q=np.rint(kernel/scale+128).clip(1,255).astype(np.uint8)[:,:,0]
    blob,stats=corr.pack_scalar(q,work)
    return struct.pack('<f',scale)+blob,stats
def read_kernel(blob,work):
    scale=struct.unpack_from('<f',blob)[0]
    return ((corr.unpack_scalar(blob[4:],tn.S,tn.S,work).astype(np.float32)-128)*np.float32(scale))[:,:,None]
class Decoder:
    def __init__(self,data,work):
        work.mkdir(exist_ok=True)
        magic,self.w,self.h,g,k,self.seed=HEAD.unpack_from(data);assert magic==MAGIC and (self.w,self.h,g,k)==(4096,4096,128,11)
        parts=sections(data,HEAD,3+k)
        self.inner=cc.Decoder(parts[0],work)
        assert self.inner.height==1 and (self.inner.w,self.inner.h)==(self.w,self.h)
        w,h,self.state=ls.unpack(parts[1]);assert self.state.shape==(g,g) and (w,h)==(self.w,self.h)
        self.gain=2**(corr.unpack_scalar(parts[2],32,32,work/'dec_gain').astype(np.float32)/255*4-2)
        self.kernels=[read_kernel(p,work/f'dec_state{i}') for i,p in enumerate(parts[3:])]
        self.kernel_cost=[len(p)+4 for p in parts[3:]]
        self.fixed_outer=len(data)-len(parts[0])-sum(self.kernel_cost);self.size=len(data)
    def state_height(self,rect):
        x,y,X,Y=rect
        out=np.zeros((Y-y,X-x),np.float32);sum2=np.zeros_like(out)
        used=[];ncells=0;npoints=0;neg=0;cap=0
        for j,k in enumerate(self.kernels):
            wt=corr.grid_sample((self.state==j).astype(np.float32),rect,self.w,self.h)
            if not np.any(wt):continue
            used.append(j)
            a,stats=mr.noise_periodic(k,rect,self.w,self.h,(self.seed+104729*j)&0xffffffff)
            out+=a*wt;sum2+=wt*wt
            ncells+=stats['cells'];npoints+=stats['points'];neg+=stats['negative_count_clamps'];cap+=stats['positive_cap_clamps']
        assert np.min(sum2)>.15
        out/=np.sqrt(sum2)
        return out,dict(states=used,states_count=len(used),cells=ncells,points=npoints,negative_count_clamps=neg,positive_cap_clamps=cap)
    def decode(self,rect=None):
        self.inner.read.clear()
        x,y,X,Y=rect or (0,0,self.w,self.h)
        rr=(x-1,y-1,X+1,Y+1) if rect else (0,0,self.w,self.h)
        z=mr.height_rect(self.inner,rr if rect else None)
        a,stats=self.state_height(rr)
        z+=a*corr.grid_sample(self.gain,rr,self.w,self.h)
        nx=audit.deriv(z,1)+self.inner.mx;ny=audit.deriv(z,0)+self.inner.my
        if rect:nx=nx[1:-1,1:-1];ny=ny[1:-1,1:-1]
        l=np.sqrt(1+nx*nx+ny*ny);nx/=l;ny/=l
        lo=corr.grid_sample(self.inner.base,(x,y,X,Y),self.w,self.h)
        out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3]=c.rgb8(nx*.5+.5);out[:,:,4]=c.rgb8(ny*.5+.5);out[:,:,5:]=lo[:,:,3:]
        stats.update(actual_full_input_B=self.size,logical_selected_read_B=self.fixed_outer+self.inner.base_and_index_read+sum(self.inner.directory[k][1] for k in self.inner.read)+sum(self.kernel_cost[j] for j in stats['states']),tiles=len(self.inner.read),max_states_per_texel=4,kernel_bank_decoded_B=sum(k.nbytes for k in self.kernels))
        return out,stats
def witness(path,kind,src):
    w=W/kind;r=R/kind;w.mkdir(exist_ok=True);r.mkdir(exist_ok=True);d=w/'decoder';d.mkdir(exist_ok=True)
    cls=Decoder if kind=='state' else mr.Decoder
    t=time.perf_counter();out,full=cls(path.read_bytes(),d).decode();full['seconds']=time.perf_counter()-t
    np.save(w/'reconstructed_u8.npy',out)
    rows=[]
    for x,y in ((2048-137,2048-121),(1024-125,1024-117),(0,0)):
        t=time.perf_counter()
        q,stat=cls(path.read_bytes(),d).decode((x,y,x+288,y+288))
        delta=np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        stat.update(origin=[x,y],seconds=time.perf_counter()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)))
        assert delta.max()==0,stat
        rows.append(stat)
    old=np.load(cc.W/'mat5/micro/reconstructed_u8.npy',mmap_mode='r')
    assert np.array_equal(out[:,:,:3],old[:,:,:3]) and np.array_equal(out[:,:,5:],old[:,:,5:])
    vis=save_ab(src,c.to_maps(out),r)
    return dict(packet=str(path),actual_bytes=path.stat().st_size,bpp=path.stat().st_size*8/(4096**2),packet_sha256=sha(path),full=full,independent_local=rows,non_normal_fields_exact_same_C19=True,native_ab=vis)
def main():
    compute=setup()
    assert not (W/'actual.oegsmh').exists()
    oldp=cc.W/'mat5/micro/actual.oegmhr';old=oldp.read_bytes()
    magic,w,h,g,sc,seed=mr.HEAD.unpack_from(old);assert (w,h,g)==(4096,4096,32)
    op=sections(old,mr.HEAD,3)
    # Exact existing C24 paid middle state packet.
    p=cc.R/'C24_physical_state_capacity/physical_layer1_state128.oegstf'
    sp=p.read_bytes();ww,hh,q=ls.unpack(sp);assert (ww,hh)==(w,h) and (q.shape,q.max())==((128,128),10)
    scn,mat,src=canonical_source(5)
    old_d=W/'old_decoder';old_d.mkdir(exist_ok=True)
    od=mr.Decoder(old,old_d);expected=slope_covariance(od.kernel)
    sx,sy,_=audit.slope(src);mx=float(sx.mean());my=float(sy.mean());sx-=mx;sy-=my
    z=audit.author_fft(sy,sx);z-=z.mean();del sx,sy
    res=z-od.inner.wave(0);hp=res-gaussian_filter(res,4,mode='wrap');del res,od;gc.collect()
    kernels=[];records=[]
    for j in range(11):
        sample,row=state_sample(hp,q,j)
        ker,origstat=compute(sample,seed)
        current=slope_covariance(ker);assert current>1e-12
        ker*=np.float32(math.sqrt(expected/current))
        blob,qs=quant_kernel(ker,W/f'kernel{j}')
        actual=read_kernel(blob,W/f'actual_kernel{j}')
        row.update(original_author_stats=origstat,source_kernel_slope_covariance=current,target_old_paid_slope_covariance=expected,actual_quantized_slope_covariance=slope_covariance(actual),actual_B=len(blob)+4,actual_numeric=qs)
        kernels.append(blob);records.append(row)
        print('C25_KERNEL',j,row['source_crop'],row['label_purity'],len(blob)+4,row['actual_quantized_slope_covariance']/expected,flush=True)
    del hp;gc.collect()
    budget=104857
    parts=[('actual_state_map',sp),('exact_C19_gain',op[2])]+[(f'state_kernel{i}',b) for i,b in enumerate(kernels)]
    fixed=HEAD.size+4+4+sum(4+len(b) for _,b in parts)
    base=mr.base_parts(op[0]);fields=cc.bands(z);del z
    best,attempts=cc.fit(fields,True,w,h,(mx,my),base,budget-fixed,W);del fields;gc.collect()
    result=dict(original_C19_sha256=sha(oldp),actual_C24_state_sha256=sha(p),source_state_kernels=records,actual_fixed_outer_bytes=fixed,inner_rate_attempts=attempts,budget=budget)
    if best is None:
        write_json(R/'summary.json',dict(result,status='NO_ACTUAL_INNER_AT_TRUE_BUDGET'));return
    inner=best[0];assert mr.base_parts(inner)==base
    inner_path=W/'inner.oegrlf';inner_path.write_bytes(inner)
    cost={}
    blob=HEAD.pack(MAGIC,w,h,128,11,seed)
    for name,pay in [('inner',inner)]+parts:blob=cc.partpack(blob,name,cost,pay)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    assert len(blob)<=budget
    p=W/'actual.oegsmh';p.write_bytes(blob)
    ctl=mr.HEAD.pack(mr.MAGIC,w,h,g,sc,seed);ct={}
    for name,pay in [('inner',inner),('original_C19_kernel',op[1]),('original_C19_gain',op[2])]:ctl=cc.partpack(ctl,name,ct,pay)
    ctl+=struct.pack('<I',zlib.crc32(ctl)&0xffffffff);cp=W/'ratecontrol.oegmhr';cp.write_bytes(ctl)
    result.update(actual_inner_sha256=sha(inner_path),actual_inner_B=len(inner),actual_state_B=len(blob),actual_state_section_B=cost,actual_outer_head_crc_B=len(blob)-sum(cost.values()),actual_matched_control_B=len(ctl),actual_matched_control_sections_B=ct)
    write_json(R/'rate_receipt.json',result)
    print('C25_RATE',len(blob),len(ctl),len(inner),cost,flush=True)
    control=witness(cp,'ratecontrol',src);state=witness(p,'state',src)
    write_json(R/'summary.json',dict(result,status='REAL_C25_PREBC_RESEARCH_NOT_CERTIFIED',state=state,matched_control=control,scope='Complete native nine fields. No product Mip/Halo/BC, runtime or visual verdict.'))
    print('C25_FINISHED',len(blob),state['full']['seconds'],state['independent_local'],flush=True)
if __name__=='__main__':main()
