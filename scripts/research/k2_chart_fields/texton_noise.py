"""C13 direct port of Galerne/Leclaire/Moisan Texton Noise MATLAB projections and bounded GLSL cell sampler."""
from pathlib import Path
import sys,math,struct,zlib,json,hashlib,subprocess,time,gc
import numpy as np,cv2
from scipy import fft,linalg
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_chart_fields'),str(ROOT/'scripts/research/k2_upv')]
import source_correspondence as corr
import chart_codec as c
import chart_data_fix as f
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_texton_20261228';R=ROOT/'artifacts/gate_reports/k2_texton_20261228'
AUTHOR=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228/TextonNoise_author';REV='992e9be8c61f758722f73d2662513e6742faf9de'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='61b800e';LOCK='cef001c6aa49b085cd13dc3d7a0b2538efc9a7e9b5841d478bbeb1580afa9db6'
MAGIC=b'OEGTXN01';HEAD=struct.Struct('<8s5HBI3f');SEED=2021;S=32;N=30.;DIV=1.6;MASK=(1<<32)-1
FILES=['compute_texton/perdecomp.m','compute_texton/tn_compute_interp_coeff.m','compute_texton/tn_color_correction.m','compute_texton/spline_kernel.m','display_texton_noise/shader/texton_noise_2d.frag']
def setup():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(b)
    assert subprocess.check_output(['git','-c',f'safe.directory={AUTHOR.as_posix()}','-C',str(AUTHOR),'rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(['git','-c',f'safe.directory={AUTHOR.as_posix()}','-C',str(AUTHOR),'diff','--name-only'],text=True).strip()
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(b)
# Direct numerical translation of original perdecomp.m: same interior Laplacian, periodic solution and DC.
def perdecomp(u):
    m,n,_=u.shape;lap=np.zeros_like(u);d=u[:-1]-u[1:];lap[:-1]+=d;lap[1:]-=d;d=u[:,:-1]-u[:,1:];lap[:,:-1]+=d;lap[:,1:]-=d
    F=fft.fft2(lap,axes=(0,1),workers=2)
    C=4-2*np.cos(2*np.pi*np.arange(m)/m)[:,None]-2*np.cos(2*np.pi*np.arange(n)/n)[None,:];C[0,0]=1
    F/=C[:,:,None];F[0,0]=u.sum(axis=(0,1));return fft.ifft2(F,axes=(0,1),workers=2).real
# Direct original spline_kernel.m power-sum formula, order n.
def spline(t,n):
    return sum((n+1)*(-1)**k/(math.factorial(k)*math.factorial(n+1-k))*max(0,(n+1)/2+t-k)**n for k in range(n+2))
def covariance_noise(alpha,order):
    m,n,nc=alpha.shape;A=np.zeros((nc,nc),np.float64);q=alpha.reshape(-1,nc)
    for tx in range(-2*order,2*order+1):
        for ty in range(-2*order,2*order+1):
            z=spline(tx,2*order+1)*spline(ty,2*order+1)
            if z:A+=z*(q.T@np.roll(alpha,(-tx,-ty),(0,1)).reshape(-1,nc))
    return (A+A.T)*.5
def compute_texton(src,seed):
    # Original MATLAB alternating spectral/support projections. Generalize literal repmat(...,3) to C axes.
    u=perdecomp(src.astype(np.float64));m,n,nc=u.shape;order=1
    b=np.zeros((m,n),np.float64)
    for t1 in (-1,0,1):
        for t2 in (-1,0,1):b[t1%m,t2%n]=spline(t1,3)*spline(t2,3)
    modb=fft.fft2(b,workers=2).real;assert modb.min()>0
    fproj=fft.fft2((u-u.mean((0,1)))/math.sqrt(m*n),axes=(0,1),workers=2)/np.sqrt(modb)[:,:,None]
    alpha=np.random.Generator(np.random.MT19937(seed)).standard_normal(u.shape)
    for it in range(50):
        falpha=fft.fft2(alpha,axes=(0,1),workers=2);sp=np.exp(1j*np.angle(np.sum(falpha*np.conj(fproj),axis=2)))
        alpha=fft.ifft2(sp[:,:,None]*fproj,axes=(0,1),workers=2).real
        alpha[S:]=0;alpha[:,S:]=0
    target=np.cov(u.reshape(-1,nc).T,bias=True);A=covariance_noise(alpha,order)
    # Original tn_color_correction.m: SB*inv(SA). Real-valued roundoff verified.
    SA=np.real_if_close(linalg.sqrtm(A));SB=np.real_if_close(linalg.sqrtm(target));assert np.isrealobj(SA) and np.isrealobj(SB)
    assert np.linalg.eigvalsh(A).min()>1e-15,'Source kernel covariance singular'
    C=SB@linalg.inv(SA);beta=alpha@C.T;B=covariance_noise(beta,order)
    return beta[:S,:S].astype(np.float32),dict(source_covariance=target.tolist(),kernel_covariance_before=A.tolist(),kernel_covariance_after=B.tolist(),max_covariance_abs_error=float(np.abs(B-target).max()),iterations=50,projection_source_shape=list(src.shape),spline_order=1)
# Exact integer operations of texton_noise_2d.frag. Scalar CPU implementation of author PRNG.
def wang(seed):
    seed=(seed^61)^(seed>>16);seed=seed*9&MASK;seed^=seed>>4;seed=seed*668265261&MASK;seed^=seed>>15;return seed&MASK
def rng_next(state):
    state^=(state<<13)&MASK;state^=state>>17;state^=(state<<5)&MASK;return state&MASK
def cell_points(cx,cy,offset):
    s=(((cy%1024)*1024+(cx%1024))*1024+offset)&MASK
    p=wang(s or 1)
    p=rng_next(p);u=max(p/MASK,1/MASK)
    p=rng_next(p);v=p/MASK
    # Author normal approximation, bounded explicitly for local decoder.
    lam=N/(DIV*DIV);unbounded=math.floor(lam+.5+math.sqrt(lam)*math.sqrt(-2*math.log(u))*math.cos(2*math.pi*v))
    count=min(64,max(0,unbounded));pts=[]
    for _ in range(count):
        p=rng_next(p);rx=p/MASK;p=rng_next(p);ry=p/MASK
        pts.append(((cx+rx)*S/DIV,(cy+ry)*S/DIV))
    return pts,unbounded
def synth(kernel,rect,seed):
    x0,y0,X,Y=rect;nc=kernel.shape[2];d=np.zeros((Y-y0,X-x0,nc),np.float32);pad=np.pad(kernel,((1,1),(1,1),(0,0)))
    cells=points=negative=capped=0
    for cx in range(math.floor(DIV*((x0+.5)/S-.5)),math.floor(DIV*((X-.5)/S+.5))+1):
        for cy in range(math.floor(DIV*((y0+.5)/S-.5)),math.floor(DIV*((Y-.5)/S+.5))+1):
            pts,num=cell_points(cx,cy,seed);cells+=1;points+=len(pts);negative+=num<0;capped+=num>64
            for px,py in pts:
                x=max(x0,math.ceil(px-S/2-.5));r=min(X,math.floor(px+S/2-.5)+1)
                y=max(y0,math.ceil(py-S/2-.5));b=min(Y,math.floor(py+S/2-.5)+1)
                if x>=r or y>=b:continue
                ox=S/2-px;oy=S/2-py;ix=math.floor(ox)+x+1;iy=math.floor(oy)+y+1
                fx=np.float32(ox-math.floor(ox));fy=np.float32(oy-math.floor(oy))
                sx=slice(ix,ix+r-x);sy=slice(iy,iy+b-y);sx2=slice(ix+1,ix+1+r-x);sy2=slice(iy+1,iy+1+b-y)
                a=pad[sy,sx]*(1-fx)+pad[sy,sx2]*fx
                z=pad[sy2,sx]*(1-fx)+pad[sy2,sx2]*fx
                d[y-y0:b-y0,x-x0:r-x0]+=a*(1-fy)+z*fy
    lam=N/(S*S);d=(d-np.float32(lam)*kernel.sum(axis=(0,1),dtype=np.float32))*np.float32(1/math.sqrt(lam))
    return d,dict(cells=cells,points=points,negative_count_clamps=negative,positive_cap_clamps=capped,max_points_per_cell=64,max_cells_per_texel=9)
def lin(s):return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def srgb(s):
    s=np.maximum(0,s);return np.where(s<=.0031308,s*12.92,1.055*s**(1/2.4)-.055)
def assemble(head,parts):
    b=HEAD.pack(*head);cost={}
    for name,p in parts:b+=struct.pack('<I',len(p))+p;cost[name]=len(p)+4
    b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);return b,cost
def parse(data,work):
    magic,w,h,gbs,gg,k,mode,seed,*scales=HEAD.unpack_from(data);assert magic==MAGIC and k==S and mode in (0,1)
    nc=2 if mode==0 else 3;assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
    off=HEAD.size;parts=[]
    for _ in range(4+nc):
        n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
    assert off==len(data)-4
    base=np.concatenate([c.jxl_decode(parts[0],work/'bc'),f.group_decode(parts[1],work/'nr'),f.group_decode(parts[2],work/'other')],axis=2)
    q=np.stack([corr.unpack_scalar(parts[3+i],S,S,work/f'k{i}') for i in range(nc)],axis=2)
    kernel=(q.astype(np.float32)-128)*np.array(scales[:nc],np.float32)
    gain=2**(corr.unpack_scalar(parts[-1],gg,gg,work/'gain').astype(np.float32)/255*4-2)
    return w,h,mode,seed,base,kernel,gain,dict(paid_read_B=len(data),kernel_B=kernel.nbytes,base_B=base.nbytes,gain_B=gain.nbytes)
def decode_region(ctx,rect):
    w,h,mode,seed,base,kernel,gain,_=ctx;low=corr.grid_sample(base,rect,w,h);noise,stats=synth(kernel,rect,seed)
    noise*=corr.grid_sample(gain,rect,w,h)[:,:,None]
    if mode==0:
        xy=low[:,:,3:5].astype(np.float32)/127.5-1+noise;xy/=np.maximum(1,np.linalg.norm(xy,axis=2))[:,:,None]
        low[:,:,3:5]=c.rgb8(xy*.5+.5)
    else:
        linear=lin(low[:,:,:3].astype(np.float32)/255)+noise;low[:,:,:3]=c.rgb8(srgb(np.clip(linear,0,1)))
    return low,stats
def run(mi):
    assert mi in (4,46);mode=0 if mi==4 else 1;nc=2 if mode==0 else 3
    work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);assert not (work/'actual.oegtxn').exists()
    sc,md,src=canonical_source(mi);h,w=src['nx'].shape;assert w==h==2048;gbs=h//32;gg=h//64;budget=int(w*h*.025/8)
    box=corr.box;base=np.empty((gbs,gbs,9),np.uint8);base[:,:,:3]=c.rgb8(box(src['albedo'],gbs,gbs))
    for j,k in enumerate(('nx','ny'),3):base[:,:,j]=c.rgb8(box(src[k],gbs,gbs)*.5+.5)
    for j,k in enumerate(('rough','ao','metal','aux'),5):base[:,:,j]=c.rgb8(box(src[k],gbs,gbs))
    bc=c.jxl_encode(base[:,:,:3],work/'basecolor',1.,False);base[:,:,:3]=c.jxl_decode(bc,work/'actual_basecolor')
    b1=f.fixed_group(base[:,:,3:6],work/'basenumeric',(1,1,1));b2=f.fixed_group(base[:,:,6:9],work/'baseother',(1,1,1))
    resid=np.empty((h,w,nc),np.float32)
    for y in range(0,h,256):
        rect=(0,y,w,min(h,y+256));low=corr.grid_sample(base,rect,w,h)
        if mode==0:
            resid[y:y+256,:,0]=src['nx'][y:y+256]-(low[:,:,3].astype(np.float32)/127.5-1)
            resid[y:y+256,:,1]=src['ny'][y:y+256]-(low[:,:,4].astype(np.float32)/127.5-1)
        else:resid[y:y+256]=lin(src['albedo'][y:y+256])-lin(low[:,:,:3].astype(np.float32)/255)
    # Representative source-only sample selection; no candidate evaluated before picking.
    mus=resid.mean(axis=(0,1));stds=np.maximum(1e-6,resid.std(axis=(0,1)));scores=[]
    for y in range(0,h-511,256):
        for x in range(0,w-511,256):
            q=resid[y:y+512,x:x+512];score=float(np.mean(((q.mean(axis=(0,1))-mus)/stds)**2+((q.std(axis=(0,1))-stds)/stds)**2))
            scores.append((score,y,x))
    _,ey,ex=min(scores);sample=resid[ey:ey+512,ex:ex+512].copy();print('C13_SOURCE',mi,ex,ey,flush=True)
    t=time.perf_counter();kernel,stats=compute_texton(sample,SEED);stats['compute_seconds']=time.perf_counter()-t
    scales=np.maximum(1e-8,np.abs(kernel).max(axis=(0,1))/127).astype(np.float32)
    codes=np.rint(kernel/scales+128).clip(1,255).astype(np.uint8);dec=(codes.astype(np.float32)-128)*scales
    parts=[('base_color',bc),('base_numeric',b1),('base_other',b2)];qstats=[]
    for i in range(nc):
        blob,s=corr.pack_scalar(codes[:,:,i],work/f'kernel{i}');parts.append((f'kernel_scalar{i}',blob));qstats.append(s)
    t=time.perf_counter();actual_noise,noise_stats=synth(dec,(0,0,w,h),SEED)
    source_energy=box(np.sum(resid*resid,axis=2),gg,gg);noise_energy=box(np.sum(actual_noise*actual_noise,axis=2),gg,gg)
    gain=np.clip(np.sqrt(source_energy/np.maximum(noise_energy,1e-10)),.25,4);gain_code=c.rgb8((np.log2(gain)+2)/4);gb,gs=corr.pack_scalar(gain_code,work/'gain');parts.append(('actual_gain_scalar',gb))
    noise_stats.update(seconds=time.perf_counter()-t,source_dynamic_std=resid.std(axis=(0,1)).tolist(),decoded_noise_std=actual_noise.std(axis=(0,1)).tolist(),gain_clamp_fractions=[float((gain<=.25).mean()),float((gain>=4).mean())]);del actual_noise,resid;gc.collect()
    head=(MAGIC,w,h,gbs,gg,S,mode,SEED,*list(scales),*([0.] if nc==2 else []));blob,cost=assemble(head,parts)
    audit=dict(material=mi,name=md['name'],native_wh=[w,h],mode='normal XY numeric' if mode==0 else 'linear RGB',source_crop=[ex,ey,512,512],author_revision=REV,source_code_sha256={n:sha(AUTHOR/n) for n in FILES},author_stats=stats,numeric_quantization=qstats,gain_scalar=gs,noise_stats=noise_stats,ledger=dict(actual_bytes=len(blob),bpp=len(blob)*8/(h*w),budget=budget,section_bytes=cost,header_B=len(blob)-sum(cost.values())))
    if len(blob)>budget:
        (work/'over_budget.oegtxn').write_bytes(blob);write_json(rep/'summary.json',dict(audit,status='OVER_0P025_BUDGET'));print('OVER',mi,len(blob));return
    p=work/'actual.oegtxn';p.write_bytes(blob);dd=work/'decode';dd.mkdir(exist_ok=True)
    t=time.perf_counter();ctx=parse(p.read_bytes(),dd);cold=time.perf_counter()-t;out,full=decode_region(ctx,(0,0,w,h));full['cold_parse_seconds']=cold
    np.save(work/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
        t=time.perf_counter();d=parse(p.read_bytes(),dd);ct=time.perf_counter()-t;t=time.perf_counter()
        q,st=decode_region(d,(x,y,x+288,y+288));dt=time.perf_counter()-t;delta=int(np.abs(q.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16)).max())
        st.update(rect=[x,y,x+288,y+288],cold_seconds=ct,local_seconds=dt,max_code_delta=delta,**d[-1]);loc.append(st);assert delta==0
    vis=save_ab(src,c.to_maps(out),rep);audit['ledger'].update(packet=str(p),sha256=sha(p));write_json(rep/'summary.json',dict(audit,status='ACTUAL_TEXTON_CANDIDATE_NOT_CERTIFIED',full=full,independent_local=loc,native_ab=vis));print('C13_FINISHED',mi,len(blob),stats['max_covariance_abs_error'],loc,flush=True)
if __name__=='__main__':
    setup()
    for mi in map(int,sys.argv[1:]):run(mi)
