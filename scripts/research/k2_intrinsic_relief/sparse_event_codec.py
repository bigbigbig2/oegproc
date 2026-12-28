"""Actual shared quantized physical atoms and indexed source event material packets."""
import sys,struct,zlib,math,json,time,gc,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import codec as cc,audit,micro_relief as mr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu()
W=cc.W/'C30_sparse_events';R=cc.R/'C30_sparse_events'
K=32;S=16;P=256;DS=b'OEGCSC01';MS=b'OEGCSM01'
HEAD=struct.Struct('<8sHH32s');DH=struct.Struct('<8sHHH');ENT=struct.Struct('<II')
DT=np.dtype([('coord','<u2'),('atom','u1'),('amp','<f2')])
def seal(blob):return blob+struct.pack('<I',zlib.crc32(blob)&0xffffffff)
def check(blob):assert zlib.crc32(blob[:-4])&0xffffffff==struct.unpack_from('<I',blob,len(blob)-4)[0]
def block(blob,b):return blob+struct.pack('<I',len(b))+b
def unblocks(blob,off,n):
    b=[]
    for _ in range(n):
        k=struct.unpack_from('<I',blob,off)[0];off+=4;b.append(blob[off:off+k]);off+=k
    assert off==len(blob)-4
    return b
def dict_pack():
    src=W/'trained_dictionary_float.npy';assert sha(src)==json.loads((R/'dictionary_training.json').read_text('utf8'))['dictionary_sha256']
    d=np.load(src);s=np.maximum(np.abs(d).max(axis=(0,1,2))/127,1e-9).astype('<f4');q=np.rint(d/s).clip(-127,127).astype('i1')
    p=seal(DH.pack(DS,S,2,K)+s.tobytes()+cc.Z.compress(q.tobytes()))
    fn=W/'actual_shared.oegcsd';fn.write_bytes(p);actual=dict_decode(p);np.save(W/'actual_dictionary_float.npy',actual)
    write_json(R/'dictionary_packet.json',dict(actual_B=len(p),sha256=sha(fn),actual_scales_B=s.nbytes,raw_quantized_atom_B=q.nbytes,compressed_atom_B=len(p)-DH.size-s.nbytes-4,header_crc_B=DH.size+4,quantized_max_difference=float(np.max(np.abs(d-actual))),actual_dictionary_sha256=sha(W/'actual_dictionary_float.npy')))
    return p
def dict_decode(blob):
    check(blob);a,b,c,k=DH.unpack_from(blob);assert (a,b,c,k)==(DS,S,2,K)
    s=np.frombuffer(blob,'<f4',K,DH.size);assert np.isfinite(s).all() and (s>0).all()
    v=cc.ZD.decompress(blob[DH.size+4*K:-4],max_output_size=S*S*2*K);assert len(v)==S*S*2*K
    return np.frombuffer(v,'i1').reshape(S,S,2,K).astype(np.float32)*s
def coarse(mi,budget):
    w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    sc,md,src=canonical_source(mi);h,n=src['nx'].shape;assert h==n
    a,b,_=audit.slope(src);base=mr.base_parts((cc.W/f'mat{mi}/relief/actual.oegrlf').read_bytes())
    smooth=[gaussian_filter(v,8,mode='wrap') for v in (a,b)]
    means=[float(x.mean()) for x in smooth];fields=cc.bands(smooth[0]-means[0])+cc.bands(smooth[1]-means[1]);del smooth;gc.collect()
    cap=math.floor(budget*.45)
    best,attempts=cc.fit(fields,False,n,h,means,base,cap,w);del fields;gc.collect()
    if best is None:write_json(r/'coarse.json',dict(status='NO_TRUE_COARSE_BUDGET',budget=budget,coarse_cap=cap,attempts=attempts));raise ValueError('no actual coarse packet')
    p,led=best;assert len(p)<=cap and mr.base_parts(p)==base
    (w/'actual_coarse.oegrlf').write_bytes(p);d=w/'coarse_decode';d.mkdir(exist_ok=True);dec=cc.Decoder(p,d)
    actualx=dec.wave(0)+dec.mx;actualy=dec.wave(1)+dec.my
    a-=actualx;b-=actualy;del actualx,actualy;gc.collect()
    resid=np.stack([a,b],axis=-1);del a,b
    np.save(w/'source_residual.npy',resid);del resid;gc.collect()
    write_json(r/'coarse.json',dict(status='ACTUAL_COARSE_PACKET_SOURCE_ONLY_RESIDUAL_FOR_ENCODER',material=mi,native_wh=[n,h],material_budget=budget,coarse_cap=cap,actual_coarse_B=len(p),actual_coarse_sha=sha(w/'actual_coarse.oegrlf'),source_encoder_residual_sha=sha(w/'source_residual.npy'),common_original_base_exact=True,rate_attempts=attempts))
    print('C30_ACTUAL_COARSE',mi,len(p),budget,flush=True)
def prepare():
    p=dict_pack();total=131072-len(p);bud={5:total*4//5,105:total-total*4//5}
    write_json(R/'budget.json',dict(aggregate_reference_B=131072,actual_shared_dictionary_B=len(p),material_budget=bud,actual_total_native_texels=4096**2+2048**2,source_dictionary_paid_once=True))
    for mi,b in bud.items():coarse(mi,b)
def encode_pages(events,w,h,n):
    # Each selected event has true absolute source coefficient coordinates and fixed atom index.
    # Independent page raw 5-byte events sorted by local coord then atom, numeric half amplitude.
    v=events[:n]
    if not len(v):return b''.join(ENT.pack(0,0) for _ in range((w//P)*(h//P))),b'',0
    y=v[:,0].astype(np.int32);x=v[:,1].astype(np.int32);a=v[:,2].astype(np.int32)
    pi=(y//P)*(w//P)+x//P;pos=(y%P)*P+x%P
    order=np.lexsort((a,pos,pi));pi=pi[order];pos=pos[order];a=a[order];amp=v[order,3]
    directory=bytearray();data=bytearray();j=0
    for i in range((w//P)*(h//P)):
        e=int(np.searchsorted(pi,i+1,side='left'))
        if e==j:directory.extend(ENT.pack(len(data),0));continue
        q=np.empty(e-j,dtype=DT);q['coord']=pos[j:e];q['atom']=a[j:e];q['amp']=amp[j:e]
        assert np.isfinite(q['amp']).all()
        b=cc.Z.compress(q.tobytes());directory.extend(ENT.pack(len(data),len(b)));data.extend(b);j=e
    assert j==len(v)
    return bytes(directory),bytes(data),j
def material_packet(coarse,db,w,h,events,n):
    d,p,m=encode_pages(events,w,h,n)
    blob=HEAD.pack(MS,w,h,hashlib.sha256(db).digest())
    for b in (coarse,d,p):blob=block(blob,b)
    return seal(blob),dict(coarse_section_B=len(coarse)+4,index_section_B=len(d)+4,event_payload_section_B=len(p)+4,selected_source_events=m,header_crc_B=HEAD.size+4)
class Decoder:
    def __init__(self,blob,db,work):
        check(blob);a,self.w,self.h,s=HEAD.unpack_from(blob);assert a==MS and s==hashlib.sha256(db).digest()
        self.dict=dict_decode(db);self.shared_B=len(db);self.actual_B=len(blob);self.read=set()
        p,d,self.payload=unblocks(blob,HEAD.size,3);self.coarse=cc.Decoder(p,work)
        assert not self.coarse.height and (self.coarse.w,self.coarse.h)==(self.w,self.h)
        self.directory=list(ENT.iter_unpack(d));assert len(self.directory)==self.w//P*self.h//P
        off=0
        for o,n in self.directory:assert o==off and o+n<=len(self.payload);off+=n
        assert off==len(self.payload);self.outer_index_B=len(blob)-len(self.payload)-len(p);self.paid_coarse_B=len(p)
    def event_page(self,i):
        o,n=self.directory[i]
        if not n:return np.empty(0,DT)
        self.read.add(i);b=cc.ZD.decompress(self.payload[o:o+n],max_output_size=P*P*K*DT.itemsize)
        assert len(b)%DT.itemsize==0
        q=np.frombuffer(b,DT);assert (q['atom']<K).all() and np.isfinite(q['amp']).all()
        return q
    def event_field(self,rect):
        x,y,X,Y=rect;h,w=self.h,self.w
        assert X>x and Y>y and X-x<=w and Y-y<=h
        out=np.zeros((Y-y,X-x,2),np.float32);self.read.clear()
        # Sources from 15 earlier native texels can affect a requested region. Periodic exact pages.
        ix={i%(w//P) for i in range((x-S+1)//P,(X-1)//P+1)}
        iy={i%(h//P) for i in range((y-S+1)//P,(Y-1)//P+1)}
        for py in sorted(iy):
            for px in sorted(ix):
                i=py*(w//P)+px;q=self.event_page(i)
                for v in q:
                    yy=py*P+int(v['coord'])//P;xx=px*P+int(v['coord'])%P
                    k=self.dict[:,:,:,int(v['atom'])]*np.float32(v['amp'])
                    # At most two periodic source copies per axis can intersect bounded rect.
                    for aa in range((y-yy-S)//h+1,(Y-1-yy)//h+1):
                        sy=yy+aa*h;dy=max(y,sy);ey=min(Y,sy+S)
                        if dy>=ey:continue
                        for bb in range((x-xx-S)//w+1,(X-1-xx)//w+1):
                            sx=xx+bb*w;dx=max(x,sx);ex=min(X,sx+S)
                            if dx<ex:out[dy-y:ey-y,dx-x:ex-x]+=k[dy-sy:ey-sy,dx-sx:ex-sx]
        return out
    def decode(self,rect=None):
        a=self.coarse;a.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h)
        rr=(x,y,X,Y);sl=(slice(None),slice(None))
        if rect:
            q=cc.Q;m=cc.MARGIN;ox=x//q*q-m;oy=y//q*q-m;ex=math.ceil(X/q)*q+m;ey=math.ceil(Y/q)*q+m
            wave=(ox,oy,ex,ey);sl=(slice(y-oy,Y-oy),slice(x-ox,X-ox))
        else:wave=None
        sx=a.wave(0,wave)[sl]+a.mx;sy=a.wave(1,wave)[sl]+a.my
        ef=self.event_field(rr);sx+=ef[:,:,0];sy+=ef[:,:,1];del ef
        norm=np.sqrt(1+sx*sx+sy*sy);sx/=norm;sy/=norm
        lo=cc.corr.grid_sample(a.base,rr,self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3]=cc.c.rgb8(sx*.5+.5);out[:,:,4]=cc.c.rgb8(sy*.5+.5);out[:,:,5:]=lo[:,:,3:]
        return out,dict(actual_full_input_B=self.actual_B+self.shared_B,actual_shared_B=self.shared_B,logical_selected_read_B=self.shared_B+self.outer_index_B+a.base_and_index_read+sum(a.directory[k][1] for k in a.read)+sum(self.directory[i][1] for i in self.read),actual_event_pages_read=len(self.read),actual_coarse_tiles=len(a.read),actual_output_B=out.nbytes)
def independent_author_event_parity():
    # Actual source location coefficients already reconstructed by original author algorithm.
    rec=json.loads((R/'author_reconstruction_parity.json').read_text('utf8'))
    ep=W/'author_reconstruction_parity_events.npy';fp=W/'author_reconstruction_parity_float.npy'
    assert sha(ep)==rec['events_sha256'] and sha(fp)==rec['author_float_sha256']
    a=np.load(ep);ref=np.load(fp);assert ref.shape==(512,512,2)
    D,PAY,count=encode_pages(a,512,512,len(a))
    assert count==len(a)
    q=Decoder.__new__(Decoder);q.dict=dict_decode((W/'actual_shared.oegcsd').read_bytes());q.w=q.h=512;q.directory=list(ENT.iter_unpack(D));q.payload=PAY;q.read=set()
    actual=q.event_field((0,0,512,512))
    err=np.abs(actual-ref)
    out=dict(actual_event_count=len(a),actual_max_float_delta=float(err.max()),actual_rms=float(np.sqrt(np.mean(err*err))),maximum_reference_abs=float(np.max(np.abs(ref))),actual_encoded_page_bytes=len(D)+len(PAY),source_author_actual_receipt_sha=sha(R/'author_reconstruction_parity.json'))
    assert out['actual_max_float_delta']<2e-4 and out['actual_rms']<2e-5,out
    for x,y in ((27,37),(223,111),(0,0)):
        t=q.event_field((x,y,x+288,y+288));delta=np.abs(t-actual[y:y+288,x:x+288]);assert delta.max()==0,float(delta.max())
    write_json(R/'independent_event_decoder_parity.json',out);print('C30_AUTHOR_EVENT_DECODER_PARITY',out,flush=True)

def finalize(mi):
    w=W/f'mat{mi}';r=R/f'mat{mi}'
    c=json.loads((r/'coarse.json').read_text('utf8'));cap=c['material_budget'];n,h=c['native_wh']
    p=(w/'actual_coarse.oegrlf').read_bytes();db=(W/'actual_shared.oegcsd').read_bytes();parts=[]
    for f in sorted((w/'source_events').glob('*.npy')):parts.append(np.load(f))
    assert len(parts)==(n//512)*(h//512)
    events=np.concatenate(parts);del parts
    events=events[np.argsort(-np.abs(events[:,3]),kind='stable')]
    assert len(events)>0
    # Byte-only bisection over number of strongest original author coefficients.
    empty,_=material_packet(p,db,n,h,events,0);assert len(empty)<cap
    avail=cap-len(empty);k=min(len(events),avail//4);lo=0;hi=len(events);best=None;tries=[]
    for i in range(12):
        blob,led=material_packet(p,db,n,h,events,k)
        tries.append(dict(events=k,actual_B=len(blob)))
        if len(blob)<=cap:
            if best is None or k>best[1]['selected_source_events']:best=(blob,led)
            lo=max(lo,k)
            if len(blob)>=.985*cap or k==hi:break
        else:hi=min(hi,k-1)
        if hi<=lo:break
        k=max(lo+1,min(hi,(lo+hi)//2 if (lo and hi<len(events)) else round(k*avail/max(len(blob)-len(empty),1))))
    assert best is not None
    blob,led=best;assert len(blob)<=cap and led['selected_source_events']<=cap;led.update(actual_material_B=len(blob),bpp_material_excluding_paid_shared=len(blob)*8/(n*h),material_budget=cap,actual_dictionary_sha=sha(W/'actual_shared.oegcsd'),before_selection_events=len(events))
    fp=w/'actual.oegcsm';fp.write_bytes(blob);led['actual_material_sha']=sha(fp)
    d=w/'decode';d.mkdir(exist_ok=True);t=time.monotonic();out,full=Decoder(fp.read_bytes(),db,d).decode();full['seconds']=time.monotonic()-t
    np.save(w/'reconstructed_u8.npy',out);local=[]
    for x,y in ((n//2-137,h//2-121),(n//4-125,h//4-117),(0,0)):
        t=time.monotonic();a,row=Decoder(fp.read_bytes(),db,d).decode((x,y,x+288,y+288));delta=np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.monotonic()-t,max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)));assert delta.max()<=1 and np.count_nonzero(delta)<16,row
        local.append(row)
    sc,md,src=canonical_source(mi);visual=save_ab(src,cc.c.to_maps(out),r)
    write_json(r/'summary.json',dict(status='ACTUAL_SOURCE_EVENT_RESEARCH_PACKET_NOT_CERTIFIED',ledger=led,rate_attempts=tries,full=full,independent_local=local,native_ab=visual))
    print('C30_ACTUAL',mi,led,local,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='parity':independent_author_event_parity()
    else:
        for i in map(int,sys.argv[1:]):finalize(i)
