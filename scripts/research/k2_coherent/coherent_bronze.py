"""Coherent physical scratch event codec: author VTracer LineArt + SciPy cubic/KDTree.

Actual same paid direction field and nested graph as previous source-anchored bronze.
No custom curve extraction/composition engine: use original LineArt/Schneider, SciPy
BPoly (Bernstein cubic) and cKDTree; source cross-section is a tiny linear physical
fit to signed normal residual, shared over an entire coherent curve.
"""
from pathlib import Path
import sys,struct,zlib,subprocess,time,json,math,hashlib
import numpy as np,cv2,zstandard as zstd
from scipy.interpolate import BPoly
from scipy.spatial import cKDTree
from skimage.filters import sato,apply_hysteresis_threshold
from skimage.morphology import remove_small_objects,binary_closing,disk
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv_graph'))
from graph_common import WORK as PRIOR_WORK,canonical_source,save_ab,restrict_cpu,sha,write_json,setup as prior_setup
from run_graph import decode_bake
import source_anchored_bronze as old
WORK=ROOT/'artifacts/tmp_probes/k2_coherent_20261228';REPORT=ROOT/'artifacts/gate_reports/k2_coherent_20261228';CASE=WORK/'bronze';R=REPORT/'bronze'
DOC='docs/research/20261228-k2-coherent-source-structures.md';PREREG='7d15758';PREREG_HASH='31fe369eb987d91666e632a16b680dbc856c0fbb12507dfce21a96eabab8d04f'
VTRACER=WORK/'vtracer_target/release/upv_lineart_adapter.exe';VT_REV='959f15608d97d00c088ff2492d50227800f97d12'
BUDGETS={'lower':13107,'upper':26214};N=old.N;LANES=old.LANES;PAGE=old.PAGE;Z=zstd.ZstdCompressor(level=19);D=zstd.ZstdDecompressor();MAGIC=b'UPVCURV1';FMT='<8sHHHfffIIII';EVH=struct.Struct('<HB4h');COORD_SCALE=8.;HEIGHT_SCALE=4096.


def setup():
    prior_setup();restrict_cpu();cv2.setNumThreads(2)
    expected=subprocess.check_output(['git','show',f'{PREREG}:{DOC}'],cwd=ROOT)
    if hashlib.sha256(expected).hexdigest()!=PREREG_HASH or not (ROOT/DOC).read_bytes().startswith(expected):raise RuntimeError('Preregistered protocol changed')
    if subprocess.check_output(['git','-C',str(ROOT/'open_source_refs/vtracer'),'rev-parse','HEAD'],text=True).strip()!=VT_REV:raise RuntimeError('VTracer revision')
    WORK.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True);CASE.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    (REPORT/'preregistered_protocol.md').write_bytes(expected)


def paid_prior():
    data=(PRIOR_WORK/'source_anchored_bronze/upper.oegupvh').read_bytes();graph,f,nx,_,_=old.parse(data)
    s=struct.calcsize(old.FMT);m,n,l,c,lo,hi,_,gl,fl,*_=struct.unpack(old.FMT,data[:s]);field=data[s+gl:s+gl+fl]
    assert field==old.Z.compress(old.D.decompress(field))
    return graph,field,nx,lo,hi,old.field_unpack(field,lo,hi)


def trace_source(res):
    # Source-only actual optical residual: favour non-brush transverse XY signal.
    salience=np.abs(res[...,0])+.30*np.abs(res[...,1]);smooth=cv2.GaussianBlur(salience,(0,0),.65,.65)
    response=sato(smooth,sigmas=[.7,1.2,1.8],black_ridges=False)
    low,high=map(float,np.quantile(response,[.98,.995]));ink=apply_hysteresis_threshold(response,low,high)
    ink=binary_closing(ink,disk(1));ink=remove_small_objects(ink,max_size=7,connectivity=2)
    raw=np.where(ink,0,255).astype(np.uint8);(CASE/'ink_source.raw').write_bytes(raw.tobytes());cv2.imwrite(str(CASE/'ink_source.png'),raw)
    st=time.perf_counter();subprocess.run([str(VTRACER),str(CASE/'ink_source.raw'),str(N),str(N),str(CASE/'author_lineart_ir.txt')],check=True,cwd=CASE)
    lines=(CASE/'author_lineart_ir.txt').read_text('utf-8').splitlines();head=lines[0].split();assert head[:3]==['VTRACER_LINEART_IR1',str(N),str(N)]
    paths=[];i=1
    while i<len(lines):
        p,width,count=lines[i].split();assert p=='P';i+=1;width=float(width);count=int(count);cmd=lines[i:i+count];i+=count
        start=prev=None;ctrl=[]
        for l in cmd:
            tok=l.split();kind=tok[0];v=np.array(list(map(float,tok[1:])),np.float64).reshape(-1,2)
            if kind=='M':start=prev=v[0];ctrl=[prev]
            elif kind=='C':assert prev is not None;ctrl.extend(v);prev=v[-1]
            elif kind in {'L','Z'}:
                assert prev is not None;end=v[0] if kind=='L' else start
                if np.linalg.norm(end-prev)>1e-8:ctrl.extend([prev+(end-prev)/3,prev+2*(end-prev)/3,end]);prev=end
            else:raise ValueError('Unexpected author path command')
        if len(ctrl)<4:continue
        q=np.rint(np.asarray(ctrl)*COORD_SCALE).astype(np.int16);delta=np.diff(q.astype(np.float64),axis=0)/COORD_SCALE;length=float(np.linalg.norm(delta,axis=1).sum())
        if length<10 or np.ptp(q[:,1])/COORD_SCALE<.08*length:continue
        paths.append((q,max(1,min(128,int(round(width*16))))))
    witness={'author_commit':VT_REV,'author_ir_sha256':sha(CASE/'author_lineart_ir.txt'),'adapter_sha256':sha(VTRACER),'mask_source_sha256':sha(CASE/'ink_source.raw'),'ink_fraction':float(ink.mean()),'ridge_low':low,'ridge_high':high,'author_shapes':int(head[3]),'nonhorizontal_length_candidates':len(paths),'trace_seconds':time.perf_counter()-st,'scope':'Source-derived mature Sato/hysteresis; unmodified VTracer1.1 actual LineArt coherent paths; mask is encoder-only, NOT transmitted.'}
    write_json(CASE/'lineart_witness.json',witness);print('Actual complete author paths',witness,flush=True);return paths,witness


def bbox(q,w):
    qf=q.astype(np.float64)/COORD_SCALE;margin=max(4.,w/16*1.5+2)
    amin=np.maximum(np.floor(qf.min(axis=0)-margin).astype(int),0);amax=np.minimum(np.ceil(qf.max(axis=0)+margin).astype(int),N)
    if np.any(amax<=amin):raise ValueError('Bad curve bounds')
    return int(amin[0]),int(amin[1]),int(amax[0]),int(amax[1])


def basis(q,width):
    # Exact author control points with mature SciPy Bernstein cubic evaluation;
    # dense subpixel samples retain continuous tangent orientation of a curve.
    v=q.astype(np.float64)/COORD_SCALE;points=[];vectors=[]
    for i in range(0,len(v)-1,3):
        c=v[i:i+4];lp=float(np.linalg.norm(np.diff(c,axis=0),axis=1).sum());ts=np.linspace(0,1,max(3,min(2049,int(math.ceil(lp/.30))+1)))
        b=BPoly(c[:,None,:],[0.,1.]);p=b(ts);t=b.derivative()(ts);norm=np.linalg.norm(t,axis=-1);ok=norm>1e-8
        if ok.any():points.append(p[ok]);vectors.append(t[ok]/norm[ok,None])
    if not points:raise ValueError('Degenerate curve')
    p=np.concatenate(points);t=np.concatenate(vectors);x0,y0,x1,y1=bbox(q,width)
    # Actual query points are SVG pixel centres (author at() adds 0.5).
    yy,xx=np.mgrid[y0:y1,x0:x1];xy=np.stack((xx+.5,yy+.5),axis=-1);dist,idx=cKDTree(p).query(xy,k=1,workers=1)
    tang=t[idx];normal=np.stack((-tang[...,1],tang[...,0]),axis=-1);signed=np.sum((xy-p[idx])*normal,axis=-1)
    w=width/16.;sep=max(.4,min(2.6,w*.27));sig=max(.48,min(1.9,w*.24));support=(dist<=sep+3*sig)
    # Fixed, continuous optical cross-section; amplitudes fit actual source residual. It follows local curved tangent/normal, not independent straight directional vectors.
    g0=np.exp(-.5*((signed-sep)/sig)**2)*support;g1=np.exp(-.5*((signed+sep)/sig)**2)*support
    A=np.stack((g0[...,None]*normal,g1[...,None]*normal,g0[...,None]*tang,g1[...,None]*tang),axis=-1).astype(np.float32)
    return A,(x0,y0,x1,y1)


def fit(q,w,res):
    A,rect=basis(q,w);x0,y0,x1,y1=rect;T=res[y0:y1,x0:x1];B=A.reshape(-1,4);coeff=np.linalg.lstsq(B,T.reshape(-1),rcond=None)[0]
    z=np.rint(np.clip(coeff,-.5,.5)*HEIGHT_SCALE).astype(np.int16);pred=A@(z.astype(np.float32)/HEIGHT_SCALE)
    gain=float(np.sum((2*T-pred)*pred,dtype=np.float64))
    return (q,w,z),gain,pred,rect


def fit_events(paths,res):
    st=time.perf_counter();c=[];bad=0
    for path,w in paths:
        try:e,g,_,_=fit(path,w,res)
        except ValueError:bad+=1;continue
        if g>0:c.append((g/(EVH.size+path.nbytes),e,g))
    c.sort(key=lambda x:x[0],reverse=True);rest=res.copy();selected=[];before=float(np.sum(rest*rest,dtype=np.float64))
    for _,e,_ in c:
        q,w,_=e;event,g,pred,(x0,y0,x1,y1)=fit(q,w,rest)
        if g<=0:continue
        selected.append(event);rest[y0:y1,x0:x1]-=pred
    energy=before-float(np.sum(rest*rest,dtype=np.float64));stats={'positive_source_fit_candidates':len(c),'selected_coherent_curves':len(selected),'degenerate_paths':bad,'actual_source_residual_energy_reduction':energy,'source_fitting_seconds':time.perf_counter()-st,'total_cubic_segments':sum((len(v[0])-1)//3 for v in selected)}
    print('Coherent path fitting',stats,flush=True);return selected,stats


def make_index(events):
    pages=[[] for _ in range(64)]
    for j,(q,w,_) in enumerate(events):
        x0,y0,x1,y1=bbox(q,w)
        for py in range(y0//PAGE,(y1-1)//PAGE+1):
            for px in range(x0//PAGE,(x1-1)//PAGE+1):pages[py*8+px].append(j)
    starts=[0];flat=[]
    for page in pages:flat.extend(page);starts.append(len(flat))
    return Z.compress(struct.pack('<65I',*starts)+np.asarray(flat,dtype='<u2').tobytes()),pages


def make_packet(g,f,nx,lo,hi,events):
    eraw=b''.join(EVH.pack((len(q)-1)//3,w,*map(int,z))+q.astype('<i2').tobytes() for q,w,z in events);e=Z.compress(eraw);idx,lists=make_index(events);sections=[g,f,e,idx]
    body=struct.pack(FMT,MAGIC,N,LANES,len(events),lo,hi,nx,*map(len,sections))+b''.join(sections);data=body+struct.pack('<I',zlib.crc32(body)&0xffffffff)
    return data,{'actual_bytes':len(data),'bpp':8*len(data)/(N*N),'paid_graph':len(g),'paid_direction':len(f),'paid_curves':len(e),'paid_index':len(idx),'paid_header_crc':struct.calcsize(FMT)+4,'curves':len(events),'cubic_segments':sum((len(q)-1)//3 for q,w,z in events),'page_max_curve_count':max(map(len,lists))}


def rate_prefix(g,f,nx,lo,hi,events,budget):
    # Fixed representation, ordered indivisible coherent source events, only vary count by real-byte budget.
    l=0;h=len(events);best=None
    while l<=h:
        j=(l+h)//2;d,rec=make_packet(g,f,nx,lo,hi,events[:j])
        if len(d)<=budget:best=(d,rec);l=j+1
        else:h=j-1
    if best is None:raise RuntimeError('Paid physical base cannot meet budget')
    return best


def parse(data):
    sz=struct.calcsize(FMT)
    if len(data)<sz+4 or zlib.crc32(data[:-4])&0xffffffff!=struct.unpack('<I',data[-4:])[0]:raise ValueError('CRC')
    mg,n,l,c,lo,hi,nx,*lens=struct.unpack(FMT,data[:sz])
    if (mg,n,l)!=(MAGIC,N,LANES) or c>8192 or not -1<=lo<hi<=1 or not -1<=nx<=1 or sz+sum(lens)+4!=len(data):raise ValueError('Header')
    ptr=sz;parts=[]
    for b in lens:parts.append(data[ptr:ptr+b]);ptr+=b
    g,field,raw_e,raw_idx=parts;f=old.field_unpack(field,lo,hi);es=D.decompress(raw_e,max_output_size=16*1024*1024);events=[];ptr=0
    for j in range(c):
        if ptr+EVH.size>len(es):raise ValueError('Curve truncated')
        k,w,*z=EVH.unpack_from(es,ptr);ptr+=EVH.size;stride=(1+3*k)*4
        if not 1<=k<=1024 or not 1<=w<=128 or ptr+stride>len(es):raise ValueError('Curve bounds')
        q=np.frombuffer(es[ptr:ptr+stride],dtype='<i2').reshape(-1,2);ptr+=stride;events.append((q,w,np.array(z,dtype=np.int16)))
    if ptr!=len(es):raise ValueError('Curve trailing')
    idx=D.decompress(raw_idx,max_output_size=260+c*64*2+4);starts=struct.unpack_from('<65I',idx);ids=np.frombuffer(idx[260:],dtype='<u2')
    if starts[0]!=0 or starts[-1]!=len(ids) or any(x>y for x,y in zip(starts,starts[1:])) or (len(ids) and int(ids.max())>=c):raise ValueError('Index')
    return g,f,nx,events,[ids[starts[j]:starts[j+1]] for j in range(64)]


def decode_region(data,rect):
    g,f,nx,events,pages=parse(data);x,y,w,h=rect;out=old.field_region(f,nx,rect);ids=set()
    for py in range(y//PAGE,(y+h-1)//PAGE+1):
        for px in range(x//PAGE,(x+w-1)//PAGE+1):ids.update(map(int,pages[py*8+px]))
    for j in sorted(ids):
        q,width,z=events[j];A,(x0,y0,x1,y1)=basis(q,width);a,b,c,d=max(x,x0),max(y,y0),min(x+w,x1),min(y+h,y1)
        if a>=c or b>=d:continue
        out[b-y:d-y,a-x:c-x]+=A[b-y0:d-y0,a-x0:c-x0]@(z.astype(np.float32)/HEIGHT_SCALE)
    norm=np.linalg.norm(out,axis=-1);out/=np.maximum(1,norm/.999999)[...,None]
    return out,len(ids)


def main():
    setup();_,_,source=canonical_source(189);g,field,nx,lo,hi,f=paid_prior();actual=np.stack([source['nx'],source['ny']],axis=-1);base=old.field_region(f,nx,(0,0,N,N));res=actual-base
    paths,trace=trace_source(res);events,stats=fit_events(paths,res)
    rates={}
    for name,budget in BUDGETS.items():
        d,rec=rate_prefix(g,field,nx,lo,hi,events,budget);packet=CASE/(name+'.oegcs1');packet.write_bytes(d);rec.update(packet=str(packet),sha256=sha(packet),budget=budget);rates[name]=rec;print('Real packet',name,rec,flush=True)
    # Material decoder uses only the real nested graph bytes; no reference supplied to graph bake.
    g0,*_=parse((CASE/'lower.oegcs1').read_bytes());g1,*_=parse((CASE/'upper.oegcs1').read_bytes());assert g==g0==g1
    nested=CASE/'decoded_nested_graph.oegupvg';nested.write_bytes(g0);reference_graph,graph_receipt=decode_bake(nested,CASE/'nested_graph_native','cpu')
    for name,row in rates.items():
        d=Path(row['packet']).read_bytes();start=time.perf_counter();n,ct=decode_region(d,(0,0,N,N));full=time.perf_counter()-start;start=time.perf_counter();local,lct=decode_region(d,(504,504,288,288));ptime=time.perf_counter()-start;diff=np.abs(n[504:792,504:792]-local)
        maps=dict(reference_graph);maps.update(nx=n[...,0],ny=n[...,1]);row.update(normal_std=np.std(n,axis=(0,1),dtype=np.float64).tolist(),local_curve_candidates=lct,local_normal_decode_seconds=ptime,full_normal_decode_seconds=full,local_same_reconstruction_max=float(diff.max()),local_same_reconstruction_mean=float(diff.mean(dtype=np.float64)),max_private_cold_bytes=len(d),native_ab=save_ab(source,maps,R/name));print(name,'actual local parity',row['local_same_reconstruction_max'],'all native A/B complete',flush=True)
    write_json(R/'summary.json',{'scope':'Actual VTracer author centerline Bezier curve topology, source-fitted locally oriented cross-section, same previous paid direction/graph, full native nine channels; no product or whole-scene pass.','trace':trace,'source_fit':stats,'rates':rates,'graph_bake':graph_receipt,'product_certification':'NOT_CERTIFIED'})

if __name__=='__main__':main()
