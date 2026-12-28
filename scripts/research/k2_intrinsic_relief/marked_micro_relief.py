"""C27 physically derived sparse marked original Texton height process. Fixed paid inner."""
from pathlib import Path
import gc,inspect,math,struct,subprocess,time,zlib,difflib,json
import cv2,numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
import codec as cc,audit,micro_relief as mr,texton_noise as tn,state_micro_relief as sm
import chart_codec as c,source_correspondence as corr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'mat5/marked_micro';R=cc.R/'mat5/marked_micro';REG='279db2b'
MAGIC=b'OEGMMH01';HEAD=struct.Struct('<8sHHHffI');GRID=128
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(old)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(old)
def moment_kernel(k):
    # Exact polynomial Gaussian quadrature over all continuous bilinear kernel cells,
    # finite support extended by one texel for central slopes.
    nodes,weights=np.polynomial.legendre.leggauss(5)
    nodes=(nodes+1)*.5;weights*=.5
    coords=(np.arange(-2,33)[:,None]+nodes[None,:]).ravel()
    ww=np.tile(weights,35);yy,xx=np.meshgrid(coords,coords,indexing='ij');mass=ww[:,None]*ww[None,:]
    def sample(y,x):
        return map_coordinates(k[:,:,0].astype(np.float64),[y,x],order=1,mode='grid-constant',cval=0,prefilter=False)
    gx=(sample(yy,xx+1)-sample(yy,xx-1))*.5;gy=(sample(yy+1,xx)-sample(yy-1,xx))*.5
    A=np.array([[np.sum(gx*gx*mass),np.sum(gx*gy*mass)],[np.sum(gx*gy*mass),np.sum(gy*gy*mass)]])
    s=np.trace(A);R4=float(np.sum((gx*gx+gy*gy)**2*mass));checked=sm.slope_covariance(k)
    assert abs(s-checked)/max(s,1e-12)<1e-6,(s,checked)
    lam=tn.N/(tn.S*tn.S)
    return dict(covariance=A.tolist(),R2=float(s),R4=R4,original_author_R2=float(checked),lambda0=lam,K_gaussian=float(1+2*np.sum(A*A)/(s*s)),K_excess_at_p1=R4/(lam*s*s),relative_covariance_parity=float(abs(s-checked)/s))
def mark_points(cx,cy,pts,seed,pmap,gmap,w,h):
    if not pts:return []
    a=np.asarray(pts,np.float32)
    x=(a[:,0]*pmap.shape[1]/w-.5).reshape(1,-1);y=(a[:,1]*pmap.shape[0]/h-.5).reshape(1,-1)
    ps=cv2.remap(pmap,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).ravel()
    gs=cv2.remap(gmap,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).ravel()
    out=np.zeros(len(pts),np.float32)
    cell=(((cy%1024)*1024+(cx%1024))*1024+seed)&tn.MASK
    for i,(p,g) in enumerate(zip(ps,gs)):
        s=(cell^0xA511E9B3^((i+1)*0x9E3779B9))&tn.MASK
        q=tn.rng_next(tn.wang(s or 1))
        if q/tn.MASK<float(p):
            sign=1. if tn.rng_next(q)&1 else -1.
            out[i]=np.float32(sign*float(g)/math.sqrt(float(p)))
    return out
def make_synth():
    # Reuse actual author translated original sampler, including bounded impact locations,
    # interpolation, periodic absolute PRNG. Only mark multiplier + zero mean normalization.
    src=inspect.getsource(tn.synth);code=src
    edits=[
        ('def synth(kernel,rect,seed):','def synth(kernel,rect,seed,pmap,gmap,w,h):'),
        ('cells=points=negative=capped=0','cells=points=negative=capped=retained=0'),
        ('for px,py in pts:', 'for (px,py),mark in zip(pts,mark_points(cx,cy,pts,seed,pmap,gmap,w,h)):\n                if mark==0:continue\n                retained+=1'),
        ('d[y-y0:b-y0,x-x0:r-x0]+=a*(1-fy)+z*fy','d[y-y0:b-y0,x-x0:r-x0]+=mark*(a*(1-fy)+z*fy)'),
        ('d=(d-np.float32(lam)*kernel.sum(axis=(0,1),dtype=np.float32))*np.float32(1/math.sqrt(lam))','d*=np.float32(1/math.sqrt(lam))'),
        ('dict(cells=cells,points=points,negative_count_clamps=negative','dict(cells=cells,points=points,retained_points=retained,negative_count_clamps=negative')
    ]
    for a,b in edits:
        assert code.count(a)==1,a
        code=code.replace(a,b)
    ns=dict(tn.__dict__,mark_points=mark_points)
    exec(compile(code,'actual_marked_texton_sampler','exec'),ns)
    diff=''.join(difflib.unified_diff(src.splitlines(True),code.splitlines(True),fromfile='original_author_Texton_sampler',tofile='actual_marked_Texton_sampler'))
    return ns['synth'],diff
SYNTH,PATCH=make_synth()
def noise_periodic(kernel,pmap,gmap,rect,w,h,seed):
    x,y,X,Y=rect
    out=np.empty((Y-y,X-x),np.float32)
    totals=dict(cells=0,points=0,retained_points=0,negative_count_clamps=0,positive_cap_clamps=0)
    y0=y
    while y0<Y:
        ry=y0%h;ny=min(Y-y0,h-ry);x0=x
        while x0<X:
            rx=x0%w;nx=min(X-x0,w-rx)
            a,s=SYNTH(kernel,(rx,ry,rx+nx,ry+ny),seed,pmap,gmap,w,h)
            out[y0-y:y0-y+ny,x0-x:x0-x+nx]=a[:,:,0]
            for key in totals:totals[key]+=s[key]
            x0+=nx
        y0+=ny
    return out,totals
def read_maps(blob,lo,hi,g,work):
    q=corr.unpack_scalar(blob,g,g,work)
    p=np.exp2((q&15).astype(np.float32)*np.float32(8/15)-8.)
    gain=np.exp2((q>>4).astype(np.float32)*np.float32((hi-lo)/15)+np.float32(lo))
    return p.astype(np.float32),gain.astype(np.float32)
def grid(a,g):return cv2.resize(a,(g,g),interpolation=cv2.INTER_AREA)
def source_fields(src,inner,mom):
    sx,sy,_=audit.slope(src)
    z=inner.wave(0)
    rx=sx-audit.deriv(z,1)-inner.mx;ry=sy-audit.deriv(z,0)-inner.my
    del z,sx,sy
    rx-=gaussian_filter(rx,4,mode='wrap');ry-=gaussian_filter(ry,4,mode='wrap')
    mag=rx*rx+ry*ry;del rx,ry
    e=grid(mag,GRID);k=grid(mag*mag,GRID)/np.maximum(e*e,1e-20);del mag
    p=np.clip(mom['K_excess_at_p1']/np.maximum(k-mom['K_gaussian'],mom['K_excess_at_p1']),1/256,1)
    gain=np.sqrt(np.maximum(e,1e-12)/mom['R2'])
    logg=np.log2(gain)
    lo,hi=np.percentile(logg,(1,99)).astype(np.float32);assert hi>lo
    qg=np.rint(np.clip((logg-lo)/(hi-lo),0,1)*15).astype(np.uint8)
    qp=np.rint(np.clip((np.log2(p)+8)/8,0,1)*15).astype(np.uint8)
    q=(qg<<4)|qp
    blob,stats=corr.pack_scalar(q,W/'source_joint_fields')
    pp,gg=read_maps(blob,lo,hi,GRID,W/'verify_joint_fields')
    return blob,lo,hi,dict(numeric_codec=stats,source_residual_E_percentiles=np.percentile(e,(1,5,25,50,75,95,99)).tolist(),source_K_percentiles=np.percentile(k,(1,5,25,50,75,95,99)).tolist(),source_p_percentiles=np.percentile(p,(1,5,25,50,75,95,99)).tolist(),decoded_p_percentiles=np.percentile(pp,(1,5,25,50,75,95,99)).tolist(),source_gain_percentiles=np.percentile(gain,(1,5,25,50,75,95,99)).tolist(),decoded_gain_percentiles=np.percentile(gg,(1,5,25,50,75,95,99)).tolist(),expected_mean_retention=float(pp.mean()),gain_log_range=[float(lo),float(hi)])
class Decoder:
    def __init__(self,data,work):
        work.mkdir(exist_ok=True)
        magic,self.w,self.h,g,lo,hi,self.seed=HEAD.unpack_from(data)
        assert magic==MAGIC and (self.w,self.h,g)==(4096,4096,128)
        parts=sm.sections(data,HEAD,3)
        self.inner=cc.Decoder(parts[0],work);assert self.inner.height==1
        self.kernel=sm.read_kernel(parts[1],work/'dec_kernel')
        self.p,self.gain=read_maps(parts[2],lo,hi,g,work/'dec_fields')
        self.outer=len(data)-len(parts[0]);self.size=len(data)
    def decode(self,rect=None):
        self.inner.read.clear()
        x,y,X,Y=rect or (0,0,self.w,self.h)
        rr=(x-1,y-1,X+1,Y+1) if rect else (0,0,self.w,self.h)
        z=mr.height_rect(self.inner,rr if rect else None)
        a,stats=noise_periodic(self.kernel,self.p,self.gain,rr,self.w,self.h,self.seed)
        z+=a
        nx=audit.deriv(z,1)+self.inner.mx;ny=audit.deriv(z,0)+self.inner.my
        if rect:nx=nx[1:-1,1:-1];ny=ny[1:-1,1:-1]
        l=np.sqrt(1+nx*nx+ny*ny);nx/=l;ny/=l
        lo=corr.grid_sample(self.inner.base,(x,y,X,Y),self.w,self.h)
        out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3]=c.rgb8(nx*.5+.5);out[:,:,4]=c.rgb8(ny*.5+.5);out[:,:,5:]=lo[:,:,3:]
        stats.update(actual_full_input_B=self.size,logical_selected_read_B=self.outer+self.inner.base_and_index_read+sum(self.inner.directory[k][1] for k in self.inner.read),tiles=len(self.inner.read))
        return out,stats
def activity(m):
    sx,sy,_=audit.slope(m)
    hx=sx-gaussian_filter(sx,4,mode='wrap');hy=sy-gaussian_filter(sy,4,mode='wrap')
    mag=hx*hx+hy*hy;del sx,sy,hx,hy
    data={}
    for g in (32,128):
        e=grid(mag,g);k=grid(mag*mag,g)/np.maximum(e*e,1e-20)
        data[g]=(e,k)
    return data
def main():
    setup();assert not (R/'rate_receipt.json').exists()
    old=cc.W/'mat5/micro/actual.oegmhr';ob=old.read_bytes()
    magic,w,h,g,sc,seed=mr.HEAD.unpack_from(ob)
    op=sm.sections(ob,mr.HEAD,3)
    # Actual paid matched-rate inner, unchanged.
    ip=cc.W/'mat5/state_micro/inner.oegrlf';inner=ip.read_bytes();assert len(inner)==90411
    kernel=struct.pack('<f',sc)+op[1]
    work=W/'decoder';work.mkdir(exist_ok=True)
    k=sm.read_kernel(kernel,work/'source_paid_kernel')
    mom=moment_kernel(k);print('C27_MOMENTS',mom,flush=True)
    scn,md,src=canonical_source(5)
    id=cc.Decoder(inner,work)
    fmap,lo,hi,field=source_fields(src,id,mom)
    (W/'actual_sampler_patch.diff').write_text(PATCH,'utf8',newline='\n')
    blob=HEAD.pack(MAGIC,w,h,GRID,lo,hi,seed);cost={}
    for name,data in [('exact_C25_inner',inner),('exact_C19_kernel_and_scale',kernel),('actual_joint_probability_gain',fmap)]:
        blob=cc.partpack(blob,name,cost,data)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    budget=104857
    row=dict(actual_B=len(blob),bpp=len(blob)*8/(w*h),budget_B=budget,sections_B=cost,header_crc_B=len(blob)-sum(cost.values()),exact_paid_inner_sha256=sha(ip),original_C19_outer_sha256=sha(old),actual_author_sampler_source_sha256=sha(tn.__file__),actual_sampler_patch_sha256=sha(W/'actual_sampler_patch.diff'),kernel_moments=mom,source_field_stats=field)
    write_json(R/'rate_receipt.json',row)
    print('C27_RATE',len(blob),cost,field,flush=True)
    if len(blob)>budget:
        (W/'overbudget.oegmmh').write_bytes(blob)
        write_json(R/'summary.json',dict(row,status='OVER_TRUE_FINAL_BUDGET_NO_MATERIAL_RESULT'));return
    p=W/'actual.oegmmh';p.write_bytes(blob)
    perform_actual(p,row,src,work)

def perform_actual(p,row,src,work,diagnostic=False):
    t=time.perf_counter();d=Decoder(p.read_bytes(),work);out,full=d.decode();full['seconds']=time.perf_counter()-t
    np.save(W/'reconstructed_u8.npy',out)
    controls=[]
    for x,y in ((2048-137,2048-121),(1024-125,1024-117),(0,0)):
        t=time.perf_counter();v,s=Decoder(p.read_bytes(),work).decode((x,y,x+288,y+288))
        delta=np.abs(v.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        s.update(origin=[x,y],seconds=time.perf_counter()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)))
        assert delta.max()==0,s
        controls.append(s)
    oldq=np.load(cc.W/'mat5/state_micro/ratecontrol/reconstructed_u8.npy',mmap_mode='r')
    assert np.array_equal(out[:,:,:3],oldq[:,:,:3]) and np.array_equal(out[:,:,5:],oldq[:,:,5:])
    m=c.to_maps(out)
    vis=save_ab(src,m,R)
    act1=activity(src);act2=activity(m);act={}
    for g in (32,128):
        a,ka=act1[g];b,kb=act2[g]
        act[g]=dict(source_log_activity_actual_correlation=float(np.corrcoef(np.log(np.maximum(a,1e-8)).ravel(),np.log(np.maximum(b,1e-8)).ravel())[0,1]),source_K_percentiles=np.percentile(ka,(5,25,50,75,95)).tolist(),actual_K_percentiles=np.percentile(kb,(5,25,50,75,95)).tolist())
    write_json(R/('summary_near_budget_DIAGNOSTIC_ONLY.json' if diagnostic else 'summary.json'),dict(row,status=('ACTUAL_COMPLETE_C27_INDIVIDUAL_REFERENCE_OVER_120B_DIAGNOSTIC_ONLY' if diagnostic else 'ACTUAL_COMPLETE_C27_PREBC_RESEARCH_NOT_CERTIFIED'),packet=str(p),packet_sha256=sha(p),full=full,independent_local=controls,other_seven_fields_exact=True,actual_physical_activity=act,native_ab=vis))
    print('C27_FINISHED',p.stat().st_size,full,act,flush=True)
def evaluate_existing_over_reference():
    # Preserve original preregistered failed single-source result and exact packet.
    assert not (R/'summary_near_budget_DIAGNOSTIC_ONLY.json').exists()
    p=W/'overbudget.oegmmh'
    row=json.loads((R/'rate_receipt.json').read_text('utf8'))
    assert p.stat().st_size==row['actual_B']==104977
    assert json.loads((R/'summary.json').read_text('utf8'))['status']=='OVER_TRUE_FINAL_BUDGET_NO_MATERIAL_RESULT'
    protocol=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'9533ac9:{audit.DOC}'],cwd=cc.ROOT)
    (R/'pre_image_reference_exception.md').write_bytes(protocol)
    scn,md,src=canonical_source(5)
    perform_actual(p,row,src,W/'decoder',True)
if __name__=='__main__':
    import sys
    (evaluate_existing_over_reference if '--evaluate-existing-diagnostic' in sys.argv else main)()
