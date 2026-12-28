"""Budgeted shared adaptive physical atlas fields, using unmodified author Delatin and SciPy Delaunay.
No runtime source access, no custom triangulation, no frozen evaluator input. All topology/indices paid.
"""
from pathlib import Path
import hashlib,json,zlib,struct,sys,time,subprocess,math,gc
import numpy as np,cv2,zstandard as zstd
from scipy.spatial import Delaunay
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,save_ab,write_json,sha,restrict_cpu,rgb8
restrict_cpu();cv2.setNumThreads(2)
W=ROOT/'artifacts/tmp_probes/k2_adaptive_atlas_20261228';R=ROOT/'artifacts/gate_reports/k2_adaptive_atlas_20261228'
AUTHOR=ROOT/'artifacts/tmp_probes/k2_continuous_scope_20261228/delatin_author/index.js'
PROTOCOL=ROOT/'docs/research/20261228-k2-relational-and-adaptive-atlas.md'
COMMIT='be1fbd4';PROTOCOL_SHA='0360adbcd8d28113beebbcd717f508f1549ae9122a2579709bede57d8ecc9158'
ADAPTER=Path(__file__).with_name('delatin_adapter.mjs')
MAGIC=b'OEGATIN1'; PAGE=256; HEAD=struct.Struct('<8sHHHIII'); Z=zstd.ZstdCompressor(level=12); ZD=zstd.ZstdDecompressor()
ORDER=('r','g','b','nx','ny','rough','ao','metal','aux')


def protocol():
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{COMMIT}:{PROTOCOL.relative_to(ROOT).as_posix()}'],cwd=ROOT)
    assert hashlib.sha256(old).hexdigest()==PROTOCOL_SHA and PROTOCOL.read_bytes().startswith(old)
    assert subprocess.check_output(['git','-C',str(AUTHOR.parent),'rev-parse','HEAD'],text=True).strip()=='9bb2f3455c0435bb66eafd9000a6f3161d8451a4'
    assert not subprocess.check_output(['git','-C',str(AUTHOR.parent),'diff','--name-only'],text=True).strip()
    W.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    (R/'preregistered_protocol.md').write_bytes(old)


def fields(m):
    h,w=m['nx'].shape
    a=np.empty((h,w,9),np.uint8); a[:,:,:3]=rgb8(m['albedo'])
    a[:,:,3]=rgb8(m['nx']*.5+.5);a[:,:,4]=rgb8(m['ny']*.5+.5)
    for i,k in enumerate(ORDER[5:],5):a[:,:,i]=rgb8(m[k])
    # At actual native sampling positions: source-conditioned, fixed 1.5 px optical carrier smoothing.
    for i in range(9):a[:,:,i]=cv2.GaussianBlur(a[:,:,i],(0,0),sigmaX=1.5,sigmaY=1.5,borderType=cv2.BORDER_REFLECT_101)
    return a


def author_vertices(a, case, max_verts):
    h,w=a.shape[:2];yc=cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2YCrCb)
    # Normal XY dominant; other true physical fields selected solely by nontrivial native range.
    raw=[('nx',a[:,:,3],.25),('ny',a[:,:,4],.25),('Y',yc[:,:,0],.15),('Cr',yc[:,:,1],.07),('Cb',yc[:,:,2],.07),('rough',a[:,:,5],.10),('metal',a[:,:,7],.07),('ao',a[:,:,6],.02),('aux',a[:,:,8],.02)]
    active=[(k,f,s) for k,f,s in raw if int(f.max())-int(f.min())>8]; total=sum(s for _,_,s in active); assert active
    out=[]; evidence=[]
    for k,f,s in active:
        cap=max(8,round(max_verts*s/total)+4); fn=case/(k+'.u8'); dst=case/(k+'_author_ir.json');fn.write_bytes(np.ascontiguousarray(f).tobytes())
        subprocess.run(['node',str(ADAPTER),str(AUTHOR),str(fn),str(w),str(h),str(cap),str(dst)],check=True,timeout=180,cwd=ROOT)
        rec=json.loads(dst.read_text('utf-8'));coord=np.array(rec.pop('coords'),dtype=np.int32).reshape(-1,2); assert len(coord)<=cap and np.all(coord[:,0]>=0) and np.all(coord[:,0]<w) and np.all(coord[:,1]>=0) and np.all(coord[:,1]<h)
        out.append(coord);evidence.append(dict(field=k,cap=cap,actual_vertices=len(coord),source_range=[int(f.min()),int(f.max())],source_sha256=sha(fn),original_IR_sha256=sha(dst),**rec));print('AUTHOR FIELD',k,evidence[-1],flush=True)
    return out,evidence


def compressed(data):return Z.compress(np.ascontiguousarray(data).tobytes() if isinstance(data,np.ndarray) else data)


def pack(a,coord_lists,fraction):
    h,w=a.shape[:2]; pts=np.unique(np.concatenate([q[:max(4,math.floor(len(q)*fraction))] for q in coord_lists],axis=0),axis=0)
    # Original SciPy/Qhull computes the one joint explicit topology. Sort coordinates/triangles for deterministic packing.
    pts=pts[np.lexsort((pts[:,0],pts[:,1]))].astype('<u2'); assert len(pts)<65535
    tri=np.sort(Delaunay(pts.astype(np.float64)).simplices.astype(np.uint32),axis=1)
    tri=tri[np.lexsort((tri[:,2],tri[:,1],tri[:,0]))].astype('<u2');assert len(tri)<65535
    attr=a[pts[:,1],pts[:,0]].copy(); tv=pts[tri].astype(np.int32); mn=tv.min(axis=1);mx=tv.max(axis=1)
    pw=(w+PAGE-1)//PAGE;ph=(h+PAGE-1)//PAGE; pv=[[] for _ in range(pw*ph)]
    for j,((x,y),(X,Y)) in enumerate(zip(mn,mx)):
        for yy in range(y//PAGE,Y//PAGE+1):
            for xx in range(x//PAGE,X//PAGE+1):pv[yy*pw+xx].append(j)
    assert max(map(len,pv))<65535
    # Monotone triangle ID differences bounded by uint16, complete per-page index stored.
    page_raw=b''.join(struct.pack('<H',len(lst))+np.diff(np.array([0,*lst],dtype=np.int32)).astype('<u2').tobytes() for lst in pv)
    tri_delta=np.column_stack((tri[:,0],tri[:,1]-tri[:,0],tri[:,2]-tri[:,1])).astype('<u2')
    parts={'xy':compressed(pts),'attributes':compressed(attr),'triangles':compressed(tri_delta),'page_index':compressed(page_raw)}
    blob=HEAD.pack(MAGIC,w,h,PAGE,len(pts),len(tri),len(pv)); costs={}
    for name,p in parts.items():blob+=struct.pack('<I',len(p))+p;costs[name]=len(p)+4
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    return blob,dict(fraction=fraction,vertices=len(pts),triangles=len(tri),page_count=len(pv),page_triangles_max=max(map(len,pv)),page_triangle_references=sum(map(len,pv)),sections_B=costs,header_crc_B=len(blob)-sum(costs.values()),actual_bytes=len(blob),bpp=8*len(blob)/(w*h))


def rate(a,coords,budget):
    best=None;lo=0.;hi=1.;attempts=[];f=1.
    for _ in range(7):
        blob,row=pack(a,coords,f);attempts.append(row);print('REAL RATE',row,flush=True)
        if len(blob)<=budget:
            if best is None or row['vertices']>best[1]['vertices']:best=(blob,row)
            lo=f
            if f==1. or len(blob)>=budget*.985 or hi-lo<.005: break
        else:hi=f
        if len(attempts)==1 and f==1.:f=max(.02,min(.99,budget/len(blob)*.985))
        else:f=(lo+hi)*.5
    if best is None:raise RuntimeError('No actual packet within budget, terminate field')
    return *best,attempts


def parse(data):
    body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0]
    magic,w,h,page,nv,nt,npages=HEAD.unpack_from(body); assert magic==MAGIC and page==PAGE and nv<65535 and nt<65535
    assert npages==((w+PAGE-1)//PAGE)*((h+PAGE-1)//PAGE)
    chunks=[];offset=HEAD.size
    for maxlen in (nv*4,nv*9,nt*6,npages*(nt*2+2)):
        ln=struct.unpack_from('<I',body,offset)[0];offset+=4;chunks.append(ZD.decompress(body[offset:offset+ln],max_output_size=maxlen));offset+=ln
    assert offset==len(body)
    xy=np.frombuffer(chunks[0],'<u2').reshape(nv,2).astype(np.int64);attr=np.frombuffer(chunks[1],np.uint8).reshape(nv,9)
    tri=np.cumsum(np.frombuffer(chunks[2],'<u2').reshape(nt,3).astype(np.int64),axis=1);assert tri.max()<nv
    p=chunks[3];off=0;pv=[]
    for _ in range(npages):
        n=struct.unpack_from('<H',p,off)[0];off+=2;q=np.cumsum(np.frombuffer(p[off:off+n*2],'<u2').astype(np.int64));off+=n*2
        if n:assert q.max()<nt
        pv.append(q)
    assert off==len(p);return w,h,xy,attr,tri,pv,sum(map(len,chunks))


def orient(ax,ay,bx,by,x,y):return (bx-ax)*(y-ay)-(by-ay)*(x-ax)


def decode_region(data,rect):
    t=time.perf_counter();w,h,xy,attr,tri,pv,raw_read=parse(data);x0,y0,X,Y=rect;assert 0<=x0<X<=w and 0<=y0<Y<=h
    pw=(w+PAGE-1)//PAGE;ids=[pv[yy*pw+xx] for yy in range(y0//PAGE,(Y-1)//PAGE+1) for xx in range(x0//PAGE,(X-1)//PAGE+1)];select=np.unique(np.concatenate(ids));out=np.empty((Y-y0,X-x0,9),np.uint8);covered=np.zeros(out.shape[:2],bool);scratch=0;contributing=0
    # Simple integer edge functions and affine interpolation of actual author-selected original triangulated fields.
    # Chunks limit scratch; same full triangle ownership/absolute coordinates in every region, no source input.
    for j in select:
        p=xy[tri[j]];attrs=attr[tri[j]].astype(np.int64);(ax,ay),(bx,by),(cx,cy)=p
        area=int(orient(ax,ay,bx,by,cx,cy));assert area!=0;sign=1 if area>0 else -1;area*=sign
        l=max(x0,int(p[:,0].min()));r=min(X,int(p[:,0].max())+1);u=max(y0,int(p[:,1].min()));d=min(Y,int(p[:,1].max())+1)
        if l>=r or u>=d:continue
        xx=np.arange(l,r,dtype=np.int64)[None,:];wrote=False
        for yy0 in range(u,d,32):
            yy1=min(d,yy0+32);yy=np.arange(yy0,yy1,dtype=np.int64)[:,None]
            wa=sign*orient(bx,by,cx,cy,xx,yy);wb=sign*orient(cx,cy,ax,ay,xx,yy);wc=sign*orient(ax,ay,bx,by,xx,yy)
            inside=(wa>=0)&(wb>=0)&(wc>=0)
            if not np.any(inside):continue
            numer=wa[inside,None]*attrs[0]+wb[inside,None]*attrs[1]+wc[inside,None]*attrs[2]
            dst=out[yy0-y0:yy1-y0,l-x0:r-x0];dst[inside]=((numer+area//2)//area).astype(np.uint8);covered[yy0-y0:yy1-y0,l-x0:r-x0][inside]=True;wrote=True
            scratch=max(scratch,wa.nbytes+wb.nbytes+wc.nbytes+inside.nbytes+numer.nbytes)
        if wrote:contributing+=1
    if not covered.all():raise RuntimeError(f'Triangular field incomplete: {int((~covered).sum())} uncovered')
    return out,dict(actual_paid_read_B=len(data),decompressed_fields_B=raw_read,pages=len(ids),candidate_triangles=len(select),contributing_triangles=contributing,max_reported_temporary_array_B=scratch,output_B=out.nbytes,decode_seconds=time.perf_counter()-t)


def maps(u):
    m={'albedo':u[:,:,:3].astype(np.float32)/255,'nx':u[:,:,3].astype(np.float32)/127.5-1,'ny':u[:,:,4].astype(np.float32)/127.5-1}
    for i,k in enumerate(ORDER[5:],5):m[k]=u[:,:,i].astype(np.float32)/255
    return m


def main(mi):
    protocol();case=W/f'mat{mi}';rep=R/f'mat{mi}';case.mkdir(exist_ok=True);rep.mkdir(exist_ok=True);assert not (case/'actual.oegatin').exists(), 'Do not overwrite actual result'
    scene,md,src=canonical_source(mi);h,w=src['nx'].shape;assert (h,w)==tuple(md['display_hw_svbrdf']);budget=math.floor(w*h*.05/8);a=fields(src)
    coords,sources=author_vertices(a,case,max_verts=max(1000,round(w*h/4096)))
    blob,ledger,attempts=rate(a,coords,budget);p=case/'actual.oegatin';p.write_bytes(blob);assert p.stat().st_size==ledger['actual_bytes'] and p.stat().st_size<=budget;ledger.update(packet=str(p),sha256=sha(p),budget=budget)
    del a,coords;gc.collect();rec,full=decode_region(p.read_bytes(),(0,0,w,h));np.save(case/'reconstruction_u8.npy',rec)
    locs=[]
    for x,y in ((w//2-137,h//2-121),(w//4-125,h//4-117)):
        q,log=decode_region(p.read_bytes(),(x,y,x+288,y+288));d=np.abs(q.astype(np.int16)-rec[y:y+288,x:x+288].astype(np.int16));log.update(rect=[x,y,x+288,y+288],max_code_delta=int(d.max()),same_reconstruction_exact=bool((d==0).all()));assert log['same_reconstruction_exact'];locs.append(log)
    vis=save_ab(src,maps(rec),rep);write_json(rep/'summary.json',dict(status='ACTUAL_FULL_NATIVE_ADAPTIVE_TRIANGLE_RESEARCH_NOT_PRODUCT_CERTIFIED',material=md['name'],native_wh=[w,h],source_slots=md['slots'],source_hashes={role:sha(scene.base_dir/scene.gltf['images'][int(i)]['uri']) for role,i in md['slots'].items() if role in ('bc','nm','mr','oc')},author_sources=sources,ledger=ledger,byte_prefix_attempts=attempts,full_decode=full,independent_local=locs,native_ab=vis,source_repo='https://github.com/mapbox/delatin',author_revision='9bb2f3455c0435bb66eafd9000a6f3161d8451a4',author_index_js_sha256=sha(AUTHOR),product='NOT_CERTIFIED; actual 9 channels, pre-BC only; no GPU/Mip/Halo/dynamic 3D'))
    print('FINISHED',ledger,full,locs,flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
