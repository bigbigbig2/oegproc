"""C31 explicit genuine source Fourier pairs and mature residual wavelet material codec."""
from pathlib import Path
import json,struct,zlib,subprocess,hashlib,sys,math,gc,time
import numpy as np
from scipy import fft
import codec as cc,audit
from coherent_carrier_capacity import weights
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();W=cc.W/'C31_coherent_carriers';R=cc.R/'C31_coherent_carriers'
IDS={35:26214,121:13107,122:26215};MAGIC=b'OEGFCM01';HEAD=struct.Struct('<8sHH');NH=struct.Struct('<H');K=64
def linear(v):return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4).astype(np.float32)
def srgb(v):
    v=np.clip(v,0,1)
    return np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055).astype(np.float32)
def dtype(c):return np.dtype([('kx','<i2'),('ky','<i2'),('coeff','<f2',(c,2))])
def extract(v):
    h,w,c=v.shape;wt,mask=weights(h,w);z=fft.rfft2(v,axes=(0,1),workers=2)
    p=((z.real*z.real+z.imag*z.imag).sum(axis=-1)*wt);p[~mask]=0;flat=p.ravel()
    inds=np.argpartition(flat,-K)[-K:];inds=inds[np.argsort(-flat[inds])]
    j=inds//(w//2+1);k=inds%(w//2+1);dy=np.where(j<=h//2,j,j-h)
    a=z[j,k]*(wt[j,k]/(h*w))[:,None]
    out=np.empty(K,dtype=dtype(c));out['kx']=k;out['ky']=dy
    out['coeff']=np.stack([a.real,a.imag],axis=-1).astype(np.float16)
    assert np.isfinite(out['coeff']).all();del z
    b=NH.pack(K)+cc.Z.compress(out.tobytes())
    obj=dict(actual_K=K,actual_B=len(b),source_highband_pair_energy=float(flat[inds].sum(dtype=np.float64)/max(1e-30,flat.sum(dtype=np.float64))),source_key_coords=np.stack([k,dy],1).tolist())
    return b,obj
def parse(blob,c,w,h):
    k,=NH.unpack_from(blob);assert k==K
    b=cc.ZD.decompress(blob[NH.size:],max_output_size=k*dtype(c).itemsize)
    q=np.frombuffer(b,dtype(c));assert len(q)==K
    assert ((q['kx']>=0)&(q['kx']<=w//2)&(q['ky']>=-h//2)&(q['ky']<=h//2)).all()
    assert np.isfinite(q['coeff']).all() and len(set(zip(q['kx'],q['ky'])))==K
    return q
def evaluate(q,w,h,rect):
    x,y,X,Y=rect;c=q.dtype['coeff'].shape[0]
    a=np.arange(x,X,dtype=np.int64)%w;b=np.arange(y,Y,dtype=np.int64)%h
    out=np.zeros((Y-y,X-x,c),np.float32)
    for r in q:
        k=int(r['kx']);j=int(r['ky'])
        px=np.exp((2j*np.pi/w)*(k*a%w));py=np.exp((2j*np.pi/h)*(j*b%h))
        phase=np.multiply.outer(py,px)
        for i in range(c):
            z=complex(float(r['coeff'][i,0]),float(r['coeff'][i,1]));out[:,:,i]+=(phase*z).real.astype(np.float32)
    return out
def scipy_reference(q,w,h):
    c=q.dtype['coeff'].shape[0];z=np.zeros((h,w//2+1,c),np.complex64)
    for r in q:
        k=int(r['kx']);j=int(r['ky'])%h
        self_pair=(k in (0,w//2) and j in (0,h//2))
        f=(r['coeff'][:,0].astype(np.float32)+1j*r['coeff'][:,1].astype(np.float32))*(h*w/(1 if self_pair else 2))
        z[j,k]=f
        if k in (0,w//2) and not self_pair:z[(-j)%h,k]=f.conjugate()
    return fft.irfft2(z,s=(h,w),axes=(0,1),workers=2)
def parity(b,c,w,h):
    q=parse(b,c,w,h);v=evaluate(q,w,h,(0,0,w,h));r=scipy_reference(q,w,h)
    err=float(np.max(np.abs(v-r)));rms=float(np.sqrt(np.mean((v-r)**2)))
    assert err<2e-4 and rms<2e-5,(err,rms)
    for x,y in ((0,0),(w//2-137,h//2-117)):
        a=evaluate(q,w,h,(x,y,x+288,y+288));assert np.array_equal(a,v[y:y+288,x:x+288])
    return v,dict(max_actual_quantized_reference_delta=err,rms_delta=rms,local_field_exact=True)
def pack(inner,n,c,w,h):
    blob=HEAD.pack(MAGIC,w,h);led={}
    for k,b in [('inner',inner),('actual_normal_harmonics',n),('actual_linear_rgb_harmonics',c)]:blob=cc.partpack(blob,k,led,b)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    return blob,led
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0];m,self.w,self.h=HEAD.unpack_from(data);assert m==MAGIC
        off=HEAD.size;ps=[]
        for _ in range(3):
            n,=struct.unpack_from('<I',data,off);off+=4;ps.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.inner=cc.Decoder(ps[0],work);assert not self.inner.height
        self.normal=parse(ps[1],2,self.w,self.h);self.color=parse(ps[2],3,self.w,self.h)
        self.outer_B=len(data)-len(ps[0]);self.size=len(data)
    def decode(self,rect=None):
        d=self.inner;d.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h);rr=(x,y,X,Y)
        if rect is None:roi=None;sl=(slice(None),slice(None))
        else:
            q=cc.Q;m=cc.MARGIN;ox=x//q*q-m;oy=y//q*q-m;ex=math.ceil(X/q)*q+m;ey=math.ceil(Y/q)*q+m
            roi=(ox,oy,ex,ey);sl=(slice(y-oy,Y-oy),slice(x-ox,X-ox))
        v=d.wave(0,roi)[sl]+d.mx;u=d.wave(1,roi)[sl]+d.my;a=evaluate(self.normal,self.w,self.h,rr)
        v+=a[:,:,0];u+=a[:,:,1];del a
        l=np.sqrt(1+v*v+u*u)
        base=cc.corr.grid_sample(d.base,rr,self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=cc.c.rgb8(srgb(linear(base[:,:,:3].astype(np.float32)/255)+evaluate(self.color,self.w,self.h,rr)))
        out[:,:,3]=cc.c.rgb8(v/l*.5+.5);out[:,:,4]=cc.c.rgb8(u/l*.5+.5);out[:,:,5:]=base[:,:,3:]
        return out,dict(logical_selected_read_B=self.outer_B+d.base_and_index_read+sum(d.directory[k][1] for k in d.read),actual_full_input_B=self.size,actual_residual_tiles=len(d.read),actual_global_wave_arithmetic_mode_count=2*K)
def decode_save(blob,kind,work,report,src):
    work.mkdir(exist_ok=True);report.mkdir(exist_ok=True)
    f=work/('actual.oegfcm' if kind=='harmonic' else 'actual.oegrlf');f.write_bytes(blob)
    dd=work/'decode';dd.mkdir(exist_ok=True);D=Decoder if kind=='harmonic' else cc.Decoder
    t=time.monotonic();a,full=D(f.read_bytes(),dd).decode();full['seconds']=time.monotonic()-t;h,w=a.shape[:2];np.save(work/'reconstructed_u8.npy',a)
    local=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
        t=time.monotonic();v,row=D(f.read_bytes(),dd).decode((x,y,x+288,y+288));err=np.abs(v.astype(np.int16)-a[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.monotonic()-t,max_code_delta=int(err.max()),different_codes=int(np.count_nonzero(err)));assert row['max_code_delta']<=1 and row['different_codes']<16,row;local.append(row)
    vs=save_ab(src,cc.c.to_maps(a),report);return dict(actual_B=len(blob),bpp=len(blob)*8/(w*h),actual_sha256=sha(f),native_ab=vs,full=full,local=local)
def run(mi,cap):
    w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    sc,md,src=canonical_source(mi);h,n=src['nx'].shape
    rawx,rawy,_=audit.slope(src);base=cc.canvas(src,n,h,w)
    means=(float(rawx.mean()),float(rawy.mean()))
    control,ct=cc.fit(cc.bands(rawx-means[0])+cc.bands(rawy-means[1]),False,n,h,means,base,cap,w)
    assert control is not None,(mi,ct);p,lg=control;assert len(p)<=cap
    row=decode_save(p,'control',w/'control',r/'control',src);row.update(actual_rate_attempts=ct,actual_control_ledger=lg)
    print('C31_ACTUAL_CONTROL',mi,len(p),flush=True)
    d=cc.Decoder(p,w/'control/decode');rgb=cc.corr.grid_sample(d.base,(0,0,n,h),n,h)[:,:,:3];del d
    color=linear(src['albedo'])-linear(rgb.astype(np.float32)/255);del rgb
    c,cr=extract(color);del color;cv,cp=parity(c,3,n,h);del cv;gc.collect()
    sx=np.stack([rawx,rawy],axis=-1);a,ar=extract(sx);del sx
    v,np0=parity(a,2,n,h);rawx-=v[:,:,0];rawy-=v[:,:,1];del v;gc.collect()
    cap2=cap-HEAD.size-3*4-4-len(a)-len(c);assert cap2>0
    means=(float(rawx.mean()),float(rawy.mean()))
    best,attempts=cc.fit(cc.bands(rawx-means[0])+cc.bands(rawy-means[1]),False,n,h,means,base,cap2,w);del rawx,rawy;gc.collect()
    if best is None:
        write_json(r/'summary.json',dict(status='NO_TRUE_HARMONIC_PACKET',control=row,actual_rate_attempts=attempts,actual_normal_harmonics=ar,actual_color_harmonics=cr));return
    ip,_=best;blob,ledger=pack(ip,a,c,n,h);assert len(blob)<=cap
    hr=decode_save(blob,'harmonic',w/'harmonic',r/'harmonic',src)
    raw=np.load(w/'control/reconstructed_u8.npy',mmap_mode='r');alt=np.load(w/'harmonic/reconstructed_u8.npy',mmap_mode='r');assert np.array_equal(raw[:,:,5:],alt[:,:,5:])
    hr.update(ledger=ledger,actual_rate_attempts=attempts,actual_normal_harmonics=ar,actual_color_harmonics=cr,actual_normal_author_parity=np0,actual_color_author_parity=cp,actual_other_numeric_fields_exact=True)
    write_json(r/'summary.json',dict(status='ACTUAL_FULL_SOURCE_C31_RESEARCH_NO_CERTIFICATION',material=mi,native_wh=[n,h],actual_budget=cap,control=row,harmonic=hr))
    print('C31_ACTUAL_HARMONIC',mi,len(blob),ledger,ar['source_highband_pair_energy'],cr['source_highband_pair_energy'],flush=True)
if __name__=='__main__':
    p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','edc355e:'+audit.DOC],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(p);(R/'candidate_preregistered_protocol.md').write_bytes(p);W.mkdir(exist_ok=True)
    for mi in map(int,sys.argv[1:]):run(mi,IDS[mi])
