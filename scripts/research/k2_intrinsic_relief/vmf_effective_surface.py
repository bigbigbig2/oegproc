"""C32b actual effective physical mean/roughness source grid, official LERC independent local tiles."""
from pathlib import Path
import hashlib,sys,struct,zlib,zipfile,json,subprocess,time,gc,math
import numpy as np,cv2
import codec as cc,audit,micro_relief as mr,vmf_source_diagnostic as vmf
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C32b_effective_surface';R=cc.R/'C32b_effective_surface';W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
SRC=cc.W/'C32_vmf_substitution'
WHEEL=cc.ROOT/'artifacts/tmp_probes/adaptive_phase1_20261225/rd/pylerc-4.1.1-py3-none-win_amd64.whl'
assert sha(WHEEL)=='8aa86728a77f0a132d2ec549a17ca007cc4011304616f36e2337a072b077d7a0'
PKG=W/'original_lerc';PKG.mkdir(exist_ok=True);(PKG/'lerc').mkdir(exist_ok=True)
with zipfile.ZipFile(WHEEL) as z:
    for f in ('Lerc.dll','__init__.py','_lerc.py'):
        p=PKG/'lerc'/f;v=z.read('pylerc-4.1.1.data/purelib/lerc/'+f)
        if p.exists():assert p.read_bytes()==v
        else:p.write_bytes(v)
assert sha(PKG/'lerc/Lerc.dll')=='10b119718fbd5c3f73c31c1284245642d77804c123d8b72443753cd567fe3b82'
sys.path.insert(0,str(PKG));import lerc
H=struct.Struct('<8sHHBBH');ENT=struct.Struct('<II');MAGIC=b'OEGVME01';F=4;T=128
IDS={5:104857,105:26215}
def source_mean(v):
    v*=2;v-=1;v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None];h,w=v.shape[:2]
    mean=cv2.resize(v,(w//F,h//F),interpolation=cv2.INTER_AREA)
    lens=np.sqrt((mean*mean).sum(2))
    mean/=np.maximum(lens,1e-8)[:,:,None]
    return mean,lens
def source_original_alpha(mi,src,meanlens,raw,work):
    h,w=src['nx'].shape
    alpha=cv2.resize(src['rough']**2,(w//F,h//F),interpolation=cv2.INTER_AREA).astype('<f4')
    if mi==5:
        r=np.fromfile(SRC/'actual_original_author_alpha.raw','<f4').reshape(h//F,w//F)
        assert sha(SRC/'actual_original_author_alpha.raw')=='8672a3b6fe7aa4b420f5ff9bafb4c5848c726ba069dbbf23de7a5732195f1c08'
        assert abs(float(alpha.mean())-.0016)<1e-6
        proof=dict(actual_author_reference_reused=True,actual_alpha_sha=sha(SRC/'actual_original_author_alpha.raw'))
    else:
        # Same exact original original Filament solveVMF + normalFiltering.
        # Variable per-cell alpha is BOX averaged as original CLI source roughness mipmap.
        s=(vmf.A/'main.cpp').read_text('utf8');original=s[s.index('float normalFiltering('):s.index('\nvoid prefilter(',s.index('float normalFiltering('))]
        suf=vmf.SUFFIX.replace('float alpha=std::stof(argv[4]);','std::vector<float> alpha(w/factor*h/factor);std::ifstream af(argv[4],std::ios::binary);af.read(reinterpret_cast<char*>(alpha.data()),alpha.size()*sizeof(float));if(!af)return 3;').replace('factor,alpha,normal);','factor,alpha[y*(w/factor)+x],normal);')
        assert original.count('solveVMF')==1 and 'alpha[y*(w/factor)+x]' in suf
        p=work/'original_variable_solve.cpp';p.write_text(vmf.PREFIX+original+suf,'utf8',newline='\n')
        vc=Path('C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat')
        cmd=f'call "{vc}" >nul && cl /nologo /O2 /EHsc /fp:precise original_variable_solve.cpp /Fe:original_variable_solve.exe /Fo:original_variable_solve.obj'
        (work/'build_author.cmd').write_text('@echo off\n'+cmd+'\n','ascii',newline='\r\n')
        m=subprocess.run(['cmd.exe','/d','/c','build_author.cmd'],cwd=work,capture_output=True);(work/'author_compile.log').write_bytes(m.stdout+m.stderr);m.check_returncode()
        ai=work/'actual_source_alpha_box.raw';alpha.tofile(ai);out=work/'actual_original_vmf_alpha.raw';t=time.monotonic()
        subprocess.run([str(work/'original_variable_solve.exe'),str(w),str(h),str(F),str(ai),str(raw),str(out)],check=True)
        r=np.fromfile(out,'<f4').reshape(h//F,w//F);proof=dict(original_variable_alpha_wrapper_source_sha=sha(p),actual_original_alpha_sha=sha(out),actual_reference_seconds=time.monotonic()-t,actual_author_reference_reused=False,actual_source_input_alpha_sha=sha(ai))
    m=meanlens;v2=m*m;k=(3*m-m*v2)/np.maximum(1-v2,1e-30);var=np.where(m<1,.25/np.maximum(k,1e-30),0).astype(np.float32)
    vp=np.sqrt(alpha*alpha+np.minimum(2*var,.2**2));err=np.abs(vp-r)
    proof.update(actual_max_alpha_delta=float(err.max()),actual_rms_alpha_delta=float(np.sqrt((err*err).mean())),actual_source_roughness_range=[float(src['rough'].min()),float(src['rough'].max())],actual_roughness_grid_quantiles=np.percentile(np.sqrt(r),[0,5,50,95,100]).tolist())
    assert proof['actual_max_alpha_delta']<.001 and proof['actual_rms_alpha_delta']<1e-5
    return np.sqrt(r),proof
def prepare_grid(mi,src,work):
    h,w=src['nx'].shape;nx,ny=src['nx'],src['ny'];nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));v=np.stack([nx,ny,nz],-1);v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
    v*=.5;v+=.5
    if mi==5:
        raw=SRC/'actual_source_normal_float01.raw';assert sha(raw)==hashlib.sha256(memoryview(np.ascontiguousarray(v))).hexdigest()
    else:
        raw=work/'actual_source_normal_float01.raw';v.astype('<f4',copy=False).tofile(raw)
    mean,lens=source_mean(v);del v;gc.collect()
    rough,proof=source_original_alpha(mi,src,lens,raw,work);del lens
    q=np.empty((h//F,w//F,3),np.uint8);q[:,:,:2]=cc.c.rgb8(mean[:,:,:2]*.5+.5);q[:,:,2]=cc.c.rgb8(rough)
    del mean,rough;np.save(work/'actual_effective_observation_u8.npy',q)
    proof.update(actual_observation_grid_sha=sha(work/'actual_effective_observation_u8.npy'),actual_source_normal_sha=sha(raw),observation_grid_wh=[w//F,h//F],native_wh=[w,h],original_alpha_mapping=True,mean_unit_normal_xy_and_perceptual_roughness=True)
    return q,proof
def encode_lerc(a,e):
    a=np.ascontiguousarray(a);assert a.dtype==np.uint8 and a.shape[-1]==3
    rc,n,p=lerc.encode(a,3,False,None,float(e),1)
    assert rc==0 and n>0 and n<=len(p.raw)
    return bytes(p.raw[:n])
def decode_lerc(b,h,w,e):
    info=lerc.getLercBlobInfo_4D(b);assert len(info)==14 and info[0]==0
    _,version,typ,depth,ww,hh,bands,valid,nbytes,masks,zmin,zmax,err,nodata=info
    assert (version,typ,depth,ww,hh,bands,valid,nbytes,masks,nodata)==(6,1,3,w,h,1,w*h,len(b),0,0)
    assert 0<=zmin<=zmax<=255 and 0<=err<=max(.5,e)
    rc,a,m=lerc.decode(b);assert rc==0 and m is None and a.dtype==np.uint8 and a.shape==(h,w,3)
    return a
def pack(q,e,base,w,h):
    assert q.shape==(h//F,w//F,3);p=bytearray();idx=bytearray()
    for y in range(0,h//F,T):
        for x in range(0,w//F,T):
            b=encode_lerc(q[y:y+T,x:x+T],e);idx.extend(ENT.pack(len(p),len(b)));p.extend(b)
    blob=H.pack(MAGIC,w,h,F,T,e);led={}
    for k,b in base:blob=cc.partpack(blob,k,led,b)
    for k,b in [('numeric_index',idx),('numeric_effective_tiles',p)]:blob=cc.partpack(blob,k,led,b)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff);return blob,dict(section_B=led,header_crc_B=len(blob)-sum(led.values()),actual_bytes=len(blob),actual_error_codes=e)
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        m,self.w,self.h,f,t,self.e=H.unpack_from(data);assert (m,f,t)==(MAGIC,F,T)
        off=H.size;parts=[]
        for _ in range(5):
            n,=struct.unpack_from('<I',data,off);off+=4;parts.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.base=cc.decode_base(parts[:3],self.w,self.h,work);self.payload=parts[4];self.directory=list(ENT.iter_unpack(parts[3]))
        self.gw=self.w//F;self.gh=self.h//F;self.ntx=math.ceil(self.gw/T)
        assert len(self.directory)==self.ntx*math.ceil(self.gh/T)
        off=0
        for o,n in self.directory:assert o==off and n>0 and o+n<=len(self.payload);off+=n
        assert off==len(self.payload)
        self.actual_size=len(data);self.base_idx_B=len(data)-len(self.payload);self.read=set()
    def tile(self,x,y):
        i=y*self.ntx+x;o,n=self.directory[i];self.read.add(i)
        return decode_lerc(self.payload[o:o+n],min(T,self.gh-y*T),min(T,self.gw-x*T),self.e)
    def cut(self,x,y,X,Y):
        yy=np.arange(y,Y)%self.gh;xx=np.arange(x,X)%self.gw;out=np.empty((Y-y,X-x,3),np.uint8)
        for py in np.unique(yy//T):
            iy=np.flatnonzero(yy//T==py)
            for px in np.unique(xx//T):
                ix=np.flatnonzero(xx//T==px);t=self.tile(int(px),int(py));out[np.ix_(iy,ix)]=t[np.ix_(yy[iy]%T,xx[ix]%T)]
        return out
    def decode(self,rect=None):
        self.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h)
        xx=(np.arange(x,X,dtype=np.float64)+.5)/F-.5;yy=(np.arange(y,Y,dtype=np.float64)+.5)/F-.5
        ox=int(np.floor(xx[0]));oy=int(np.floor(yy[0]));ex=int(np.floor(xx[-1]))+2;ey=int(np.floor(yy[-1]))+2
        a=self.cut(ox,oy,ex,ey);nx=a[:,:,0].astype(np.float32)/127.5-1;ny=a[:,:,1].astype(np.float32)/127.5-1;nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
        v=np.stack([nx,ny,nz],-1);v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
        b=np.meshgrid((xx-ox).astype(np.float32),(yy-oy).astype(np.float32));vx=cv2.remap(v,*b,cv2.INTER_LINEAR)
        vx/=np.maximum(np.sqrt((vx*vx).sum(2)),1e-8)[:,:,None]
        rq=cv2.remap(a[:,:,2],*b,cv2.INTER_LINEAR)
        lo=cc.corr.grid_sample(self.base,(x,y,X,Y),self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3:5]=cc.c.rgb8(vx[:,:,:2]*.5+.5);out[:,:,5]=rq;out[:,:,6:]=lo[:,:,4:]
        return out,dict(actual_complete_input_B=self.actual_size,logical_selected_B=self.base_idx_B+sum(self.directory[i][1] for i in self.read),actual_numeric_local_tiles=len(self.read),actual_output_B=out.nbytes)
def run(mi,cap):
    work=W/f'mat{mi}';r=R/f'mat{mi}';work.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    sc,md,src=canonical_source(mi);h,w=src['nx'].shape
    q,proof=prepare_grid(mi,src,work);write_json(r/'actual_observation_argument.json',proof)
    base=mr.base_parts((cc.W/f'mat{mi}/relief/actual.oegrlf').read_bytes());room=cap-sum(len(b)+4 for k,b in base);assert room>1024
    best=None;tries=[];low=0;high=None;e=8
    attempted=set()
    for j in range(6):
        if e in attempted:break
        attempted.add(e)
        t=time.monotonic();blob,led=pack(q,e,base,w,h);tries.append(dict(e=e,actual_B=len(blob),seconds=time.monotonic()-t));print('C32B_RATE',mi,e,len(blob),flush=True)
        if len(blob)<=cap:
            if best is None or e<best[1]['actual_error_codes']:best=(blob,led)
            high=e if high is None else min(high,e)
            if len(blob)>=.95*cap or e==1:break
        else:low=max(low,e)
        if high is not None and high-low<=1:break
        if high is None:e=min(64,max(e+1,int(math.ceil(e*((len(blob)-cap+room)/room)**.7))))
        elif low==0:e=max(1,min(high-1,int(e*((len(blob)-cap+room)/room)**.7)))
        else:e=(low+high)//2
    if best is None:
        write_json(r/'summary.json',dict(status='NO_ACTUAL_EFFECTIVE_FIELD_PACKET',actual_observation=proof,actual_rate_attempts=tries));return
    blob,led=best;f=work/'actual.oegvme';f.write_bytes(blob);dd=work/'decode';dd.mkdir(exist_ok=True)
    t=time.monotonic();d=Decoder(f.read_bytes(),dd);actual=d.cut(0,0,w//F,h//F)
    delta=np.abs(actual.astype(np.int16)-q.astype(np.int16));maximum=int(delta.max());assert maximum<=d.e
    proof.update(actual_effective_numeric_max_error=maximum,actual_effective_mean_abs_errors=delta.mean(axis=(0,1)).tolist())
    del delta,q,actual;gc.collect();out,full=d.decode();full['seconds']=time.monotonic()-t
    np.save(work/'reconstructed_u8.npy',out);local=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
        t=time.monotonic();a,row=Decoder(f.read_bytes(),dd).decode((x,y,x+288,y+288));delta=np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.monotonic()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)));assert delta.max()<=1 and np.count_nonzero(delta)<16,row;local.append(row)
    baseline=np.load(cc.W/f'mat{mi}/relief/reconstructed_u8.npy',mmap_mode='r')
    assert np.array_equal(baseline[:,:,:3],out[:,:,:3]) and np.array_equal(baseline[:,:,6:],out[:,:,6:])
    vs=save_ab(src,cc.c.to_maps(out),r)
    led.update(actual_packet_sha=sha(f),bpp=len(blob)*8/(w*h),budget=cap,actual_paid_original_base_bytes=sum(len(b)+4 for k,b in base))
    write_json(r/'summary.json',dict(status='ACTUAL_EFFECTIVE_OBSERVATION_MATERIAL_NO_CERTIFICATION',material=mi,source_observation=proof,ledger=led,rate_attempts=tries,full=full,local=local,actual_other_six_fields_exact=True,native_ab=vs))
    print('C32B_ACTUAL',mi,led,local,flush=True)
if __name__=='__main__':
    p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','1a6e67f:'+audit.DOC],cwd=cc.ROOT);assert (cc.ROOT/audit.DOC).read_bytes().startswith(p);(R/'preregistered_protocol.md').write_bytes(p)
    for mi in map(int,sys.argv[1:]):run(mi,IDS[mi])
