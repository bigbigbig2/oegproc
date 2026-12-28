"""K2-UPV-GH: real budgeted anisotropic source field + sparse signed optical events.

Uses OpenCV native AREA/REMAP, LSD_ADV, LINE_AA and NumPy least squares directly.
No handwritten line detector, procedural texture, dense exact contour or learned prior.
"""
from pathlib import Path
import math,struct,zlib,subprocess,hashlib,time,json,sys
import cv2
import numpy as np
import zstandard as zstd
from graph_common import ROOT,WORK,REPORT,setup,canonical_source,save_ab,restrict_cpu,sha,write_json
from run_graph import decode_bake
N=2048;LANES=16;LO=np.float32(-.14);HI=np.float32(.12);PAGE=256
MAGIC=b'UPVDIR01';FMT='<8sHHHfffIIII';EV=struct.Struct('<4HB4b');BUDGETS={'lower':13107,'upper':26214}
DOC='docs/research/20261228-k2-upv-source-anchored-bronze.md';PREREG='7281caf';PREREG_HASH='3b82b6a5a61bac6d1fcabcc5250f004cab83bc42f0a6be750e68f53dd7cbadd8'
CASE=WORK/'mat189';OUT=WORK/'source_anchored_bronze';R=REPORT/'source_anchored_bronze'
Z=zstd.ZstdCompressor(level=19);D=zstd.ZstdDecompressor()


def field_encode(ny):
    lane=cv2.resize(ny,(LANES,N),interpolation=cv2.INTER_AREA)
    q=np.rint(np.clip((lane-LO)/(HI-LO),0,1)*15).astype(np.uint8)
    d=np.empty_like(q);d[:,0]=q[:,0];d[:,1:]=(q[:,1:]-q[:,:-1])&15
    a=d.ravel();bitpacked=(a[::2] | (a[1::2]<<4)).tobytes()
    return Z.compress(bitpacked)


def field_unpack(data,lo,hi):
    raw=np.frombuffer(D.decompress(data,max_output_size=N*LANES//2),dtype=np.uint8)
    if len(raw)!=N*LANES//2:raise ValueError('Directional field length')
    n=np.empty(N*LANES,dtype=np.uint8);n[::2]=raw&15;n[1::2]=raw>>4
    q=np.cumsum(n.reshape(N,LANES),axis=1,dtype=np.uint16)&15
    return np.float32(lo)+q.astype(np.float32)*np.float32((hi-lo)/15)


def field_region(f,nx,rect):
    x,y,w,h=rect
    xx=np.broadcast_to(((np.arange(x,x+w,dtype=np.float32)+.5)*LANES/N-.5)[None,:],(h,w)).copy()
    yy=np.broadcast_to(np.arange(y,y+h,dtype=np.float32)[:,None],(h,w)).copy()
    ny=cv2.remap(f,xx,yy,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return np.stack((np.full((h,w),nx,np.float32),ny),axis=-1)


def geometry(e):
    q=np.asarray(e[:4],np.float64).reshape(2,2)/16;v=q[1]-q[0];length=float(np.linalg.norm(v));
    if length<1:raise ValueError('Short event')
    # Canonical local mask bounds include all antialiased support, independent of requested page.
    a=np.floor(q.min(axis=0)-4).astype(int);b=np.ceil(q.max(axis=0)+5).astype(int);a=np.maximum(a,0);b=np.minimum(b,N)
    if np.any(b<=a):raise ValueError('Bad event bounds')
    offs=np.array([-v[1],v[0]])/length*(e[4]/16)
    masks=[]
    for sign in (-1,1):
        points=np.rint((q+sign*offs-a)*16).astype(int)
        mask=np.zeros((b[1]-a[1],b[0]-a[0]),np.uint8)
        cv2.line(mask,tuple(points[0]),tuple(points[1]),255,thickness=1,lineType=cv2.LINE_AA,shift=4)
        masks.append(mask.astype(np.float32)/255)
    return (int(a[0]),int(a[1]),int(b[0]),int(b[1])),np.stack(masks,axis=-1)


def fit(e,target):
    (x0,y0,x1,y1),m=geometry(e);T=target[y0:y1,x0:x1];A=m.reshape(-1,2);B=T.reshape(-1,2)
    coeff=np.linalg.lstsq(A,B,rcond=None)[0];q=np.rint(np.clip(coeff*256,-127,127)).astype(np.int8)
    delta=(A@(q.astype(np.float32)/256)).reshape(T.shape)
    gain=float(np.sum((2*T-delta)*delta,dtype=np.float64))
    return (*e[:5],*map(int,q.ravel())),gain,delta,(x0,y0,x1,y1)


def detect_events(res):
    mag=np.linalg.norm(res,axis=-1);u=np.rint(np.clip(mag/.10,0,1)*255).astype(np.uint8)
    det=cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV);lines,width,prec,nfa=det.detect(u)
    if lines is None:return [],0,0
    candidates=[];total=len(lines);seen=set()
    for l,w in zip(lines.reshape(-1,4),width.reshape(-1)):
        length=float(np.linalg.norm(l[2:]-l[:2]))
        if length<10 or abs(l[3]-l[1])<.1*length:continue
        xy=tuple(map(int,np.rint(np.clip(l,0,N-1/16)*16)));sep=int(round(np.clip(w*.35,.6,1.7)*16))
        key=tuple(xy)+ (sep,)
        if key in seen:continue
        seen.add(key)
        q,g,_,_=fit((*key,0,0,0,0),res)
        if g>0:candidates.append((g,q))
    candidates.sort(key=lambda v:v[0],reverse=True)
    rest=res.copy();events=[];start_energy=float(np.sum(rest*rest,dtype=np.float64));
    for _,e in candidates:
        ev,g,delta,(x0,y0,x1,y1)=fit(e,rest)
        if g<=0:continue
        events.append(ev);rest[y0:y1,x0:x1]-=delta
    print('LSD actual raw',total,'positive initial',len(candidates),'selected positive unique',len(events),'source energy reduction',start_energy-float(np.sum(rest*rest,dtype=np.float64)),flush=True)
    return events,total,len(candidates)


def event_bbox(e):
    q=np.asarray(e[:4],np.float64).reshape(2,2)/16;a=np.maximum(np.floor(q.min(axis=0)-4).astype(int),0);b=np.minimum(np.ceil(q.max(axis=0)+5).astype(int),N)
    return int(a[0]),int(a[1]),int(b[0]),int(b[1])


def make_index(events):
    page_lists=[[] for _ in range((N//PAGE)**2)]
    for i,e in enumerate(events):
        x0,y0,x1,y1=event_bbox(e)
        for py in range(y0//PAGE,(y1-1)//PAGE+1):
            for px in range(x0//PAGE,(x1-1)//PAGE+1):page_lists[py*(N//PAGE)+px].append(i)
    starts=[0];flat=[]
    for l in page_lists:flat.extend(l);starts.append(len(flat))
    raw=struct.pack('<65I',*starts)+np.asarray(flat,dtype='<u2').tobytes()
    return Z.compress(raw),page_lists


def packetize(graph,field,nx,events):
    ep=Z.compress(b''.join(EV.pack(*v) for v in events));ip,lists=make_index(events);sections=[graph,field,ep,ip]
    body=struct.pack(FMT,MAGIC,N,LANES,len(events),float(LO),float(HI),float(nx),*map(len,sections))+b''.join(sections)
    data=body+struct.pack('<I',zlib.crc32(body)&0xffffffff)
    return data,{'bytes':len(data),'bpp':8*len(data)/(N*N),'graph':len(graph),'paid_direction_field':len(field),'paid_event_stream':len(ep),'paid_index':len(ip),'header_crc':struct.calcsize(FMT)+4,'events':len(events),'page_max_events':max(map(len,lists)),'page_mean_events':sum(map(len,lists))/len(lists)}


def rate_prefix(graph,field,nx,events,budget):
    # Fixed, source-ranked event ordering; byte-budget selection, not visual parameter scanning.
    lo=0;hi=len(events);best=None
    while lo<=hi:
        j=(lo+hi)//2;d,receipt=packetize(graph,field,nx,events[:j])
        if len(d)<=budget:best=(d,receipt);lo=j+1
        else:hi=j-1
    if best is None:raise RuntimeError('Even paid directional base exceeds realistic budget')
    return best


def parse(data):
    s=struct.calcsize(FMT)
    if len(data)<s+4 or (zlib.crc32(data[:-4])&0xffffffff)!=struct.unpack('<I',data[-4:])[0]:raise ValueError('CRC')
    m,n,l,c,lo,hi,nx,*lens=struct.unpack(FMT,data[:s]);
    if (m,n,l)!=(MAGIC,N,LANES) or c>5000 or not -1<=lo<hi<=1 or not -1<=nx<=1 or s+sum(lens)+4!=len(data):raise ValueError('Header')
    parts=[];off=s
    for k in lens:parts.append(data[off:off+k]);off+=k
    graph=parts[0];f=field_unpack(parts[1],lo,hi);evraw=D.decompress(parts[2],max_output_size=max(c*EV.size,1));
    if len(evraw)!=c*EV.size:raise ValueError('Event payload')
    events=list(EV.iter_unpack(evraw))
    for e in events:
        if max(e[:4])>=N*16 or not 1<=e[4]<=32:raise ValueError('Event bound')
    idx=D.decompress(parts[3],max_output_size=260+c*64*2+4)
    st=struct.unpack_from('<65I',idx,0);ids=np.frombuffer(idx[260:],dtype='<u2')
    if st[0]!=0 or st[-1]!=len(ids) or any(a>b for a,b in zip(st,st[1:])) or (len(ids) and int(ids.max())>=c):raise ValueError('Index bounds')
    return graph,f,nx,events,[ids[st[i]:st[i+1]] for i in range(64)]


def decode_region(data,rect):
    graph,f,nx,events,lists=parse(data);x,y,w,h=rect
    if not(0<=x<x+w<=N and 0<=y<y+h<=N):raise ValueError('Region')
    ids=set()
    for py in range(y//PAGE,(y+h-1)//PAGE+1):
        for px in range(x//PAGE,(x+w-1)//PAGE+1):ids.update(map(int,lists[py*(N//PAGE)+px]))
    out=field_region(f,nx,rect)
    for i in sorted(ids):
        e=events[i];(x0,y0,x1,y1),mask=geometry(e);a,b,c,d=max(x,x0),max(y,y0),min(x+w,x1),min(y+h,y1)
        if a>=c or b>=d:continue
        delta=mask[b-y0:d-y0,a-x0:c-x0]@(np.asarray(e[5:],np.float32).reshape(2,2)/256)
        out[b-y:d-y,a-x:c-x]+=delta
    # Valid canonical unit normal from real signed tangent XY components.
    length=np.linalg.norm(out,axis=-1);out/=np.maximum(1,length/.999999)[...,None]
    return out,len(ids)


def main():
    setup();restrict_cpu();cv2.setNumThreads(2);origin=subprocess.check_output(['git','show',f'{PREREG}:{DOC}'],cwd=ROOT)
    if hashlib.sha256(origin).hexdigest()!=PREREG_HASH or not(ROOT/DOC).read_bytes().startswith(origin):raise RuntimeError('Protocol')
    OUT.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(origin)
    source_graph=(CASE/'revised.oegupvg').read_bytes();_,_,src=canonical_source(189);t=time.perf_counter()
    nx=np.float32(np.median(src['nx']));field=field_encode(src['ny']);f=field_unpack(field,LO,HI)
    baseline=field_region(f,nx,(0,0,N,N));actual=np.stack([src['nx'],src['ny']],axis=-1);res=actual-baseline
    direction={'source_std':np.std(actual,axis=(0,1),dtype=np.float64).tolist(),'direction_std':np.std(baseline,axis=(0,1),dtype=np.float64).tolist(),'residual_std':np.std(res,axis=(0,1),dtype=np.float64).tolist(),'actual_paid_field_bytes':len(field)};print('direction',direction,flush=True)
    events,raw_count,candidate_count=detect_events(res);direction.update(raw_detected_lines=raw_count,positive_candidates=candidate_count,greedy_events=len(events),encode_seconds=time.perf_counter()-t)
    # Decode the nested graph from the exact bytes embedded in the actual hybrid packet. Both rates contain identical nested material graph.
    streams={}
    for name,budget in BUDGETS.items():
        data,rec=rate_prefix(source_graph,field,nx,events,budget);packet=OUT/(name+'.oegupvh');packet.write_bytes(data);rec.update(budget=budget,packet=str(packet),sha256=sha(packet));streams[name]=rec;print(name,rec,flush=True)
    g,*_=parse((OUT/'upper.oegupvh').read_bytes());g2,*_=parse((OUT/'lower.oegupvh').read_bytes())
    if g!=g2 or g!=source_graph:raise RuntimeError('Nested graph differs')
    nested=OUT/'decoded_nested_graph.oegupvg';nested.write_bytes(g);base,graph_receipt=decode_bake(nested,OUT/'nested_reference','cpu')
    for name,rec in streams.items():
        data=Path(rec['packet']).read_bytes();start=time.perf_counter();normal,count=decode_region(data,(0,0,N,N));sub,subcount=decode_region(data,(504,504,288,288));diff=np.abs(normal[504:792,504:792]-sub)
        decoded=dict(base);decoded.update(nx=normal[...,0],ny=normal[...,1]);rec.update(actual_full_plus_local_normal_decode_seconds=time.perf_counter()-start,decoded_total_event_count=count,local_288_event_count=subcount,local_288_same_reconstruction_max=float(diff.max()),local_288_same_reconstruction_mean=float(diff.mean(dtype=np.float64)),max_cold_packet_bytes=len(data),normal_std=np.std(normal,axis=(0,1),dtype=np.float64).tolist())
        ev=save_ab(src,decoded,R/name);rec['native_ab']=ev;print(name,'local parity',rec['local_288_same_reconstruction_max'],'full native A/B complete',flush=True)
    write_json(R/'summary.json',{'scope':'Actual directional field plus lossy sparse signed event residual and paid nested graph, complete source-independent native nine channel research decode. No product or whole-scene claim.','direction':direction,'streams':streams,'nested_reference_bake':graph_receipt,'product_certification':'NOT_CERTIFIED'})
    return 0

if __name__=='__main__':raise SystemExit(main())
