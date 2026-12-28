"""C18 source-authored sparse wavelet relief; PyWavelets exact forward/inverse, actual indexed tiles."""
from pathlib import Path
import sys,math,struct,zlib,time,subprocess,hashlib,json,gc
import numpy as np,pywt,cv2,zstandard as zstd
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_chart_fields')]
import audit
import chart_codec as c
import chart_data_fix as f
import source_correspondence as corr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=audit.W;R=audit.R;REG='2a992fa';LOCK='45dfe0d30a234553b4f1d31b08c22d76e099f164ddcee67c255f33932a7783bb'
IDS=(5,202,105);L=6;Q=2**L;T=64; MARGIN=6*Q;WAVE='bior4.4';MODE='periodization';PAGE=256
MAGIC=b'OEGRLF01'; HEAD=struct.Struct('<8sHHHHBBfff'); ENTRY=struct.Struct('<BHHBI')
Z=zstd.ZstdCompressor(level=9);ZD=zstd.ZstdDecompressor()
def setup():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=ROOT)
    assert hashlib.sha256(old).hexdigest()==LOCK and (ROOT/audit.DOC).read_bytes().startswith(old)
    assert pywt.__version__=='1.8.0'
    (R/'candidate_preregistration.md').write_bytes(old)
def canvas(src,w,h,work):
    bw,bh=w//16,h//16
    rgb=c.rgb8(corr.box(src['albedo'],bw,bh))
    u=[c.rgb8(corr.box(src[k],bw,bh)) for k in ('rough','ao','metal','aux')]
    return [('color',c.jxl_encode(rgb,work/'base_color',1.,False)),
            ('physical1',f.fixed_group(np.stack(u[:3],axis=2),work/'base_rough_ao_metal',(1,1,2))),
            ('physical2',f.fixed_scalar(u[3],1,work/'base_aux')[0])]
def decode_base(parts,w,h,work):
    rgb=c.jxl_decode(parts[0],work/'dec_color')
    numeric=f.group_decode(parts[1],work/'dec_physical')
    aux=corr.unpack_scalar(parts[2],h//16,w//16,work/'dec_aux')
    assert rgb.shape[:2]==numeric.shape[:2]==aux.shape==(h//16,w//16)
    return np.concatenate([rgb,numeric,aux[:,:,None]],axis=2)
def bands(field):
    """Original maintained library, flatten coarse→fine bands with known level."""
    r=pywt.wavedec2(field,WAVE,mode=MODE,level=L)
    out=[(L,r[0])]
    for i,xyz in enumerate(r[1:]):out.extend((L-i,a) for a in xyz)
    return out
def band_shapes(w,h):
    return [(L,w//Q,h//Q)]+[(j,w//2**j,h//2**j) for j in range(L,0,-1) for _ in range(3)]
def partpack(blob,name,cost,data):cost[name]=len(data)+4;return blob+struct.pack('<I',len(data))+data
def quantize_tiles(fields,height,step):
    raw=bytearray();payload=bytearray();n=0;nonzero=0;levels={}
    for bi,(j,a) in enumerate(fields):
        scale=step*(2**j if height else 1.)
        rounded=np.rint(a/scale)
        dtype='<i2' if float(np.max(np.abs(rounded)))<=32767 else '<i4'
        ar=rounded.astype(dtype);del rounded
        bcount=0;h,w=a.shape
        tile_mass=np.any(ar.reshape(h//T,T,w//T,T),axis=(1,3)) if h>=T and w>=T and not h%T and not w%T else None
        positions=np.argwhere(tile_mass) if tile_mass is not None else [(y,x) for y in range(math.ceil(h/T)) for x in range(math.ceil(w/T))]
        for ty,tx in positions:
            q=ar[ty*T:min(h,(ty+1)*T),tx*T:min(w,(tx+1)*T)]
            nz=int(np.count_nonzero(q))
            if not nz:continue
            p=Z.compress(q.tobytes());raw.extend(ENTRY.pack(bi,tx,ty,2 if dtype=='<i2' else 4,len(p)));payload.extend(p);n+=1;nonzero+=nz;bcount+=len(p)
        levels[str(bi)]=dict(level=j,payload_B=bcount,quant_step=float(scale))
    directory=Z.compress(bytes(raw))
    return directory,bytes(payload),dict(tiles=n,nonzero=nonzero,uncompressed_directory_B=len(raw),bands=levels)
def make_packet(fields,height,w,h,means,step,base):
    b=HEAD.pack(MAGIC,w,h,w//16,h//16,L,int(height),float(step),*means);counts={}
    for n,p in base:b=partpack(b,n,counts,p)
    a,q,st=quantize_tiles(fields,height,step);b=partpack(b,'paid_tile_directory',counts,a);b=partpack(b,'paid_tile_payloads',counts,q)
    b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
    return b,dict(st,actual_bytes=len(b),step=float(step),section_B=counts,header_crc_B=len(b)-sum(counts.values()))
class Decoder:
    def __init__(self,data,work):
        self.data=data
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        magic,self.w,self.h,bw,bh,level,self.height,self.step,self.mx,self.my=HEAD.unpack_from(data)
        assert magic==MAGIC and self.height in (0,1) and level==L and (bw,bh)==(self.w//16,self.h//16)
        off=HEAD.size;parts=[]
        for _ in range(5):
            n=struct.unpack_from('<I',data,off)[0];off+=4;parts.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.base=decode_base(parts,self.w,self.h,work);self.payload=parts[4];self.shapes=band_shapes(self.w,self.h)*(1 if self.height else 2)
        raw=ZD.decompress(parts[3],max_output_size=1000000);assert len(raw)%ENTRY.size==0
        self.directory={};p=0
        for band,tx,ty,ds,n in ENTRY.iter_unpack(raw):
            j,gw,gh=self.shapes[band];key=(band,tx,ty);assert key not in self.directory and tx*T<gw and ty*T<gh and ds in (2,4) and p+n<=len(self.payload)
            self.directory[key]=(p,n,ds);p+=n
        assert p==len(self.payload);self.base_and_index_read=len(data)-len(self.payload)
        self.meta_bytes=len(raw);self.read=set()
    def tile(self,band,tx,ty):
        j,w,h=self.shapes[band];th=min(T,h-ty*T);tw=min(T,w-tx*T)
        key=(band,tx,ty)
        if key not in self.directory:return np.zeros((th,tw),np.float32)
        off,n,ds=self.directory[key];self.read.add(key)
        b=ZD.decompress(self.payload[off:off+n],max_output_size=th*tw*ds);assert len(b)==th*tw*ds
        step=np.float32(self.step*(2**j if self.height else 1.))
        return np.frombuffer(b,'<i2' if ds==2 else '<i4').reshape(th,tw).astype(np.float32)*step
    def cut(self,band,x,y,X,Y):
        j,w,h=self.shapes[band];q=np.zeros((Y-y,X-x),np.float32)
        # Read only necessary tiles; periodization coordinates wrap globally.
        yy=np.arange(y,Y)%h;xx=np.arange(x,X)%w
        for ty in np.unique(yy//T):
            ry=np.flatnonzero(yy//T==ty)
            for tx in np.unique(xx//T):
                rx=np.flatnonzero(xx//T==tx)
                if (band,int(tx),int(ty)) not in self.directory:continue
                p=self.tile(band,int(tx),int(ty));q[np.ix_(ry,rx)]=p[np.ix_(yy[ry]%T,xx[rx]%T)]
        return q
    def wave(self,field,rect=None):
        n=1+3*L;start=n*field;bs=[]
        for bi in range(start,start+n):
            j,w,h=self.shapes[bi]
            if rect is None:a=self.cut(bi,0,0,w,h)
            else:
                x,y,X,Y=rect;f=2**j;a=self.cut(bi,x//f,y//f,X//f,Y//f)
            bs.append(a)
        coeff=[bs[0]]+[tuple(bs[j:j+3]) for j in range(1,n,3)]
        return pywt.waverec2(coeff,WAVE,mode=MODE)
    def normal(self,rect=None):
        if rect is None:
            x,y,X,Y=0,0,self.w,self.h;roi=None;sliceout=(slice(None),slice(None))
        else:
            x,y,X,Y=rect;l=(x//Q)*Q-MARGIN;t=(y//Q)*Q-MARGIN;r=math.ceil(X/Q)*Q+MARGIN;b=math.ceil(Y/Q)*Q+MARGIN
            roi=(l,t,r,b);sliceout=(slice(y-t,Y-t),slice(x-l,X-l))
        a=self.wave(0,roi)
        if self.height:
            nx=audit.deriv(a,1)[sliceout]+self.mx;ny=audit.deriv(a,0)[sliceout]+self.my
        else:
            nx=a[sliceout]+self.mx;ny=self.wave(1,roi)[sliceout]+self.my
        length=np.sqrt(1+nx*nx+ny*ny);return nx/length,ny/length
    def decode(self,rect=None):
        self.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h);lo=corr.grid_sample(self.base,(x,y,X,Y),self.w,self.h)
        nx,ny=self.normal(rect);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3]=c.rgb8(nx*.5+.5);out[:,:,4]=c.rgb8(ny*.5+.5);out[:,:,5:]=lo[:,:,3:]
        return out,dict(actual_read_B=self.base_and_index_read+sum(self.directory[k][1] for k in self.read),actual_tile_count=len(self.read),decoded_base_B=self.base.nbytes,decoded_directory_B=self.meta_bytes,output_B=out.nbytes)
def starting_step(fields,height,budget):
    # Rate-only estimate; roughly 2.5 paid bytes per significance event.
    a=np.concatenate([np.abs(v).ravel()/(2**j if height else 1.) for j,v in fields])
    k=max(64,min(len(a)-1,budget//3));step=float(np.partition(a,len(a)-k)[len(a)-k]*2)
    return max(step,1e-5)
def fit(fields,height,w,h,means,base,budget,work):
    space=budget-HEAD.size-sum(len(p)+4 for _,p in base)-20;assert space>1000
    step=starting_step(fields,height,space);low=high=None;best=None;attempts=[]
    # Six bounded, purely rate-directed corrections (initial and up to five).
    for i in range(6):
        t=time.perf_counter();p,row=make_packet(fields,height,w,h,means,step,base)
        row['seconds']=time.perf_counter()-t;attempts.append(row);print('C18_RATE',work.name,i,len(p),step,row['tiles'],flush=True)
        if len(p)<=budget:
            if best is None or step<best[1]['step']:best=(p,row)
            high=step if high is None else min(high,step)
            if len(p)>=.95*budget:break
        else:low=step if low is None else max(low,step)
        if low and high:step=math.sqrt(low*high)
        else:step*=max(.55,min(1.8,((len(p)-budget+space)/space)**.63))
    return best,attempts
def run(mi):
    st=time.perf_counter();work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);sc,md,src=canonical_source(mi);h,w=src['nx'].shape;budget=math.floor(w*h*.05/8)
    b=canvas(src,w,h,work);means_x,means_y=audit.slope(src)[:2];mx=float(means_x.mean());my=float(means_y.mean());sx=means_x-mx;sy=means_y-my;del means_x,means_y
    result=dict(mat=mi,native_wh=[w,h],budget=budget,source_slope_mean=[mx,my],base_field_bytes={n:len(v) for n,v in b},arms={})
    census=json.loads((ROOT/'artifacts/gate_reports/k2_chart_coverage_20261228/scene_census.json').read_text('utf-8'))['materials']
    for height in (True,False):
        arm='relief' if height else 'direct';case=work/arm;rr=rep/arm;case.mkdir(exist_ok=True);rr.mkdir(exist_ok=True)
        if (rr/'summary.json').exists():result['arms'][arm]=json.loads((rr/'summary.json').read_text('utf8'));continue
        if height:
            z=audit.author_fft(sy,sx);z-=z.mean();fields=bands(z);del z
        else:fields=bands(sx)+bands(sy)
        best,attempts=fit(fields,height,w,h,(mx,my),b,budget,case);del fields;gc.collect()
        if best is None:
            result['arms'][arm]=dict(status='NO_ACTUAL_BUDGET_PACKET',rate_attempts=attempts);continue
        p,row=best;fn=case/'actual.oegrlf';fn.write_bytes(p);dd=case/'decode';dd.mkdir(exist_ok=True)
        t=time.perf_counter();dec=Decoder(fn.read_bytes(),dd);out,full=dec.decode();full['seconds']=time.perf_counter()-t;np.save(case/'reconstructed_u8.npy',out)
        local=[]
        for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117),(0,0)):
            t=time.perf_counter();d=Decoder(fn.read_bytes(),dd);ar,info=d.decode((x,y,x+288,y+288));cmp=out[y:y+288,x:x+288]
            delta=np.abs(ar.astype(np.int16)-cmp.astype(np.int16));info.update(origin=[x,y],seconds=time.perf_counter()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)));assert delta.max()<=1 and np.count_nonzero(delta)<16
            local.append(info)
        vis=save_ab(src,c.to_maps(out),rr)
        row.update(packet=str(fn),sha256=sha(fn),bpp=len(p)*8/(w*h))
        summary=dict(status='ACTUAL_BUDGET_RESEARCH_PACKET_NOT_CERTIFIED',ledger=row,rate_attempts=attempts,full_decode=full,local_decode=local,native_ab=vis)
        write_json(rr/'summary.json',summary);result['arms'][arm]=summary;del out,dec;gc.collect()
        print('C18_ACTUAL',mi,arm,len(p),row['bpp'],local,flush=True)
    result['elapsed_seconds']=time.perf_counter()-st;write_json(rep/'summary.json',result)
if __name__=='__main__':
    setup()
    for mi in map(int,sys.argv[1:]):
        assert mi in IDS;run(mi)
