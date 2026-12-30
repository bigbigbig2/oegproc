"""Paid full-native QTT capacity screen; original TensorLy Oseledets TT-SVD.
No production claim; source input only to encode. Packet decoder requires no source file.
"""
import argparse, hashlib, json, math, struct, time, zlib
from pathlib import Path
import numpy as np

MAGIC=b'OEGQTT01'
HDR=struct.Struct('<8sBBHII9f9f') # magic,version,levels,active bitmask,w,h,source means,domain scales
CORE=struct.Struct('<HHH')
DOMAIN=np.array([1,1,1,2,2,1,1,1,1], dtype=np.float32)
SIZE=256

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while b:=f.read(1<<20): h.update(b)
    return h.hexdigest()

def ranks(dims,r):
    return [1]+[min(r,math.prod(dims[:i]),math.prod(dims[i:])) for i in range(1,len(dims))]+[1]

def cost(dims,r):
    rr=ranks(dims,r)
    return HDR.size+4+len(dims)*CORE.size+2*sum(rr[i]*d*rr[i+1] for i,d in enumerate(dims))

def choose_rank(dims,budget):
    return max(r for r in range(1,1025) if cost(dims,r)<=budget)

def morton_tensor(a):
    h,w,c=a.shape
    if h!=w or h&(h-1): raise ValueError('power-of-two square')
    l=h.bit_length()-1
    return np.ascontiguousarray(a.reshape([2]*l*2+[c]).transpose([j for k in range(l) for j in (k,k+l)]+[2*l])).reshape([4]*l+[c])

def pack(out,w,mean,scale,active,cores):
    l=w.bit_length()-1
    mask=sum(1<<int(i) for i in active)
    data=bytearray(HDR.pack(MAGIC,1,l,mask,w,w,*mean,*scale))
    for core in cores:
        raw=np.asarray(core,dtype='<f2')
        if not np.isfinite(raw).all(): raise ValueError('nonfinite fp16 core')
        data.extend(CORE.pack(*raw.shape)); data.extend(raw.tobytes())
    data.extend(struct.pack('<I',zlib.crc32(data)))
    Path(out).write_bytes(data)

class Packet:
    def __init__(self,path):
        # Complete finite core packet is paid and read (not a free shared model).
        path=Path(path); self.bytes=path.stat().st_size
        if self.bytes< HDR.size+4 or self.bytes>1<<20: raise ValueError('packet length')
        buf=path.read_bytes()
        if zlib.crc32(buf[:-4])!=struct.unpack_from('<I',buf,len(buf)-4)[0]: raise ValueError('CRC')
        magic,version,l,mask,w,h,*values=HDR.unpack_from(buf)
        if magic!=MAGIC or version!=1 or not 8<=l<=13 or w!=h or w!=1<<l or not 0<mask<512:raise ValueError('header')
        self.w=w; self.l=l; self.mean=np.array(values[:9],np.float32); self.scale=np.array(values[9:],np.float32)
        if not np.isfinite(self.mean).all() or not np.array_equal(self.scale,DOMAIN):raise ValueError('field data')
        self.active=[i for i in range(9) if mask>>i&1]; self.cores=[]; pos=HDR.size; prior=1
        for d in [4]*l+[len(self.active)]:
            if pos+CORE.size>len(buf)-4:raise ValueError('truncated core')
            r,n,s=CORE.unpack_from(buf,pos);pos+=CORE.size; nbytes=r*n*s*2
            if r!=prior or n!=d or not 0<s<=1024 or pos+nbytes>len(buf)-4:raise ValueError('core shape')
            a=np.frombuffer(buf,dtype='<f2',count=r*n*s,offset=pos).reshape(r,n,s).astype(np.float32)
            if not np.isfinite(a).all():raise ValueError('core data')
            self.cores.append(a); prior=s; pos+=nbytes
        if prior!=1 or pos!=len(buf)-4:raise ValueError('core termination')

    def block(self,x,y):
        # Aligned 256 block: contract fixed coarse prefix, then dense local suffix using GEMM.
        if x%SIZE or y%SIZE:raise ValueError('block alignment')
        x%=self.w; y%=self.w
        v=np.ones(1,dtype=np.float32)
        for k in range(self.l-8):
            bit=self.l-1-k; d=((y>>bit)&1)*2+((x>>bit)&1)
            v=v@self.cores[k][:,d,:]
        v=v.reshape(1,-1)
        for g in self.cores[self.l-8:-1]:
            v=(v@g.reshape(g.shape[0],-1)).reshape(-1,g.shape[-1])
        raw=(v@self.cores[-1].reshape(self.cores[-1].shape[0],-1)).reshape([2,2]*8+[len(self.active)])
        raw=raw.transpose(list(range(0,16,2))+list(range(1,16,2))+[16]).reshape(SIZE,SIZE,-1)
        arr=np.broadcast_to(self.mean,(SIZE,SIZE,9)).copy()
        arr[...,self.active]+=raw*self.scale[self.active]
        # Canonical physical ranges and legal tangent unit hemisphere.
        arr[...,:3]=np.clip(arr[...,:3],0,1)
        arr[...,5:]=np.clip(arr[...,5:],0,1)
        n=arr[...,3:5]; n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1)
        return arr

    def page(self,x,y,side=288):
        # Arbitrary wrapped window, at most 9 unique aligned blocks when side=288.
        xx=np.arange(x,x+side)%self.w; yy=np.arange(y,y+side)%self.w
        out=np.empty((side,side,9),np.float32); fetched=0
        for by in np.unique(yy//SIZE):
            yi=np.flatnonzero(yy//SIZE==by)
            for bx in np.unique(xx//SIZE):
                xi=np.flatnonzero(xx//SIZE==bx);a=self.block(int(bx*SIZE),int(by*SIZE)); fetched+=1
                out[np.ix_(yi,xi)]=a[np.ix_(yy[yi]%SIZE,xx[xi]%SIZE)]
        return out,fetched

def native_u8(a):
    v=a.copy();v[...,3:5]=(v[...,3:5]+1)*.5
    return np.clip(np.rint(v*255),0,255).astype('u1')

def encode(args):
    import tensorly as tl
    from tensorly.decomposition import tensor_train
    from sklearn.utils.extmath import randomized_svd
    from scipy.linalg import svd
    from threadpoolctl import threadpool_limits
    # Exact full rank when dimension <= requested rank; mature scipy LAPACK, otherwise
    # fixed established Halko accelerated sklearn implementation via TensorLy callback.
    # No custom optimizer, rate sweep, or source evaluation feedback.
    records=[]
    def solver(matrix,n_eigenvecs,**kw):
        t=time.perf_counter(); r=n_eigenvecs
        if r>=min(matrix.shape):
            u,s,v=svd(matrix,full_matrices=False,check_finite=False,lapack_driver='gesdd');kind='scipy-gesdd'
            u,s,v=u[:,:r],s[:r],v[:r]
        else:
            u,s,v=randomized_svd(matrix,n_components=r,n_iter=2,n_oversamples=5,random_state=42,flip_sign=False);kind='sklearn-halko'
        total=float(np.sum(matrix.astype(np.float64)**2)) if matrix.size<2_000_000 else float(np.einsum('ij,ij->',matrix,matrix,dtype=np.float64))
        kept=float(np.sum(s.astype(np.float64)**2)); rec=dict(shape=list(matrix.shape),rank=r,algorithm=kind,capture=kept/max(total,1e-30),seconds=time.perf_counter()-t);records.append(rec); print(rec,flush=True)
        return u,s,v
    src=Path(args.source); actual_sha=sha(src)
    if actual_sha!=args.sha: raise ValueError('source hash mismatch')
    a=np.load(src,mmap_mode='r',allow_pickle=False); w=a.shape[0]
    if a.shape!=(w,w,9) or a.dtype!=np.float32: raise ValueError('source format')
    lo=np.array([a[...,i].min() for i in range(9)],np.float32); hi=np.array([a[...,i].max() for i in range(9)],np.float32)
    mean=np.array([a[...,i].mean(dtype=np.float64) for i in range(9)],np.float32);active=np.flatnonzero(lo!=hi);mean[lo==hi]=lo[lo==hi]
    dims=[4]*(w.bit_length()-1)+[len(active)]; budget=math.floor(w*w*args.rate/8); r=choose_rank(dims,budget)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    prereg=dict(source_sha256=actual_sha,source_path=str(src),native_shape=a.shape,source_min=lo.tolist(),source_max=hi.tolist(),source_mean=mean.tolist(),active=active.tolist(),maximum_packet_B=budget,rank_cap=r,predicted_B=cost(dims,r),rate=args.rate,shape=dims,scope='M0 full native nine channels, all core+metadata+CRC bytes; Mips/BC/product timing NOT included. Fixed physical scaling normals divide2, other fields divide1 after paid mean. Solver rank from byte budget, no score selection.')
    (out/'preregistered_encode.json').write_text(json.dumps(prereg,indent=2));print(prereg,flush=True)
    t=time.perf_counter()
    # Operate with fixed canonical dimensions. Transpose copy <500MB for actual mat8.
    data=np.empty((w,w,len(active)),np.float32)
    for j,i in enumerate(active):np.subtract(a[...,i],mean[i],out=data[...,j]);data[...,j]/=DOMAIN[i]
    q=morton_tensor(data);del data
    with threadpool_limits(limits=2):
        result=tensor_train(q,rank=r,svd=solver,verbose=True)
    del q
    pp=out/'actual.oegqtt';pack(pp,w,mean,DOMAIN,active,result.factors)
    if pp.stat().st_size>budget:raise ValueError('packet budget exceeded')
    rec=prereg|dict(packet_B=pp.stat().st_size,packet_sha256=sha(pp),bpp=pp.stat().st_size*8/(w*w),actual_ranks=[list(g.shape) for g in result.factors],tensorly=tl.__version__,svd_receipts=records,wall_s=time.perf_counter()-t)
    (out/'actual_encode_receipt.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)

def decode(args):
    from threadpoolctl import threadpool_limits
    out=Path(args.out); p=Packet(args.packet); file=out/'native_u8.npy'; t=time.perf_counter()
    with threadpool_limits(limits=2):
        v=np.lib.format.open_memmap(file,mode='w+',dtype='u1',shape=(p.w,p.w,9))
        for y in range(0,p.w,SIZE):
            for x in range(0,p.w,SIZE):v[y:y+SIZE,x:x+SIZE]=native_u8(p.block(x,y))
        v.flush(); checks=[]
        for x,y in [(-16,-16),(p.w//2-16,p.w//2-16),(p.w-144,p.w-144)]:
            z,blocks=p.page(x,y); again,_=p.page(x,y); a=native_u8(z)
            yy=np.arange(y,y+288)%p.w;xx=np.arange(x,x+288)%p.w
            diff=np.abs(a.astype('i2')-v[np.ix_(yy,xx)].astype('i2'))
            checks.append(dict(origin=[x,y],blocks=blocks,cold_packet_B=p.bytes,source_free_self_delta=int(diff.max()),repeat_max=float(np.max(np.abs(z-again)))))
        del v
    rec=dict(packet_sha256=sha(args.packet),packet_B=p.bytes,native_shape=[p.w,p.w,9],native_dtype='uint8 RGB sRGB NXNY encoded AO rough metal aux',native_path=str(file),native_sha256=sha(file),max_page_block_reads=max(c['blocks'] for c in checks),checks=checks,wall_s=time.perf_counter()-t,scope='independent packet-only M0 full and same representation 288 page; CPU reference, no product timing/BC/Mip')
    if any(c['source_free_self_delta'] or c['repeat_max'] for c in checks):raise ValueError('local replay')
    (out/'actual_decode_receipt.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True);e=s.add_parser('encode');e.add_argument('--source',required=True);e.add_argument('--sha',required=True);e.add_argument('--rate',type=float,choices=[.025,.05],required=True);e.add_argument('--out',required=True);d=s.add_parser('decode');d.add_argument('--packet',required=True);d.add_argument('--out',required=True);a=p.parse_args(); (encode if a.mode=='encode' else decode)(a)
