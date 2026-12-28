"""C15 actual source-specific leaf events over the established paid V2 residual fallback; source-free indexed decode."""
from pathlib import Path
import sys,struct,zlib,time,math,hashlib,subprocess,json,gc
import numpy as np,cv2,zstandard as zstd
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_coherent_instances'),str(ROOT/'scripts/research/k2_upv')]
import sprite_structural as v2
import sprite_codec as old
from common import sha,write_json,restrict_cpu,render_native,rgb8
restrict_cpu();cv2.setNumThreads(2);N=4096;PAGE=256;D=128;P=32;MAGIC=b'BUXPOSE1';EV=struct.Struct('<HHBBBB');Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
W=ROOT/'artifacts/tmp_probes/k2_leaf_pose_20261228';R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='dd9665a';LOCK='5439a48143d539a2119fe3ddd05e09ccdc2b199ad509194bb748b064c425c208'
BUDGET=int(N*N*.05/8);OLD=old.W/'structural_v2/mat207_structural_v2.oegsprite'
def setup():
    p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(p).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(p)
    assert sha(OLD)=='094773949f863dfe529be7af6fdaf6a9a8c1198f651524c15a670245b647a367'
    j=json.loads((R/'segmentation_summary.json').read_text('utf8'));assert len(j['rows'])==16
    return j
def old_sections(b):
    off=struct.calcsize(old.HEAD)+old.K*struct.calcsize(old.REC);parts=[]
    for _ in range(5):
        ln=struct.unpack_from('<I',b,off)[0];off+=4;parts.append(b[off:off+ln]);off+=ln
    assert off==len(b)-4;return parts
def best_pose(src,mask,rect,pro):
    x,y,w,h=rect
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    q=max(contours,key=cv2.contourArea);(cx,cy),(rw,rh),theta=cv2.minAreaRect(q)
    ww,hh=min(rw,rh)+4,max(rw,rh)+4
    if min(rw,rh)<4 or hh>255 or ww>255 or hh/ww>4.2 or cv2.contourArea(q)/(ww*hh)<.30:return None
    ang=math.radians(theta)+(math.pi/2 if rw>rh else 0)
    u=np.array([math.cos(ang),math.sin(ang)]);v=np.array([-u[1],u[0]])
    A=np.stack([u*(old.PW-1)/ww,v*(old.PH-1)/hh]);A=np.column_stack([A,np.array([(old.PW-1)/2,(old.PH-1)/2])-A@np.array([cx,cy])])
    p=cv2.warpAffine(src[y:y+h,x:x+w],A,(old.PW,old.PH),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    pm=cv2.warpAffine(mask.astype(np.uint8)*255,A,(old.PW,old.PH),flags=cv2.INTER_LINEAR);p[:,:,9]=np.minimum(p[:,:,9],pm)
    nx=p[:,:,3].astype(np.float32)/127.5-1;iy=-(p[:,:,4].astype(np.float32)/127.5-1);p[:,:,3]=rgb8(.5+.5*(u[0]*nx+u[1]*iy));p[:,:,4]=rgb8(.5-.5*(v[0]*nx+v[1]*iy))
    if (p[:,:,9]>=128).sum()<80:return None
    masks=pro[:,:,:,9]>=128;best=(1e9,None)
    for rev in (0,1):
        a=p if rev==0 else np.rot90(p,2).copy()
        if rev:
            a[:,:,3:5]=255-a[:,:,3:5]
        m=a[:,:,9]>=128;inter=m[None]&masks;union=m[None]|masks
        overlap=inter.sum((1,2));iou=overlap/np.maximum(1,union.sum((1,2)))
        err=np.abs(pro[:,:,:,:5].astype(np.float32)-a[None,:,:,:5])/255.;mean=(err*inter[:,:,:,None]).sum((1,2))/np.maximum(1,overlap[:,None])
        costs=1-iou+.25*mean[:,:3].mean(1)+.25*mean[:,3:5].mean(1)
        idx=int(np.argmin(costs));cost=float(costs[idx])
        if cost<best[0]:best=(cost,(idx,ang+math.pi*rev,float(iou[idx])))
    idx,theta,iou=best[1];return (int(np.clip(round(x+cx),0,N-1)),int(np.clip(round(y+cy),0,N-1)),int(round(ww)),int(round(hh)),int(round(theta/(2*math.pi)*256))%256,idx),iou
def collect(src,seg,pro,stem):
    leaf=(src[:,:,9]>=128)&~(stem>0);boundary=leaf&(cv2.distanceTransform(leaf.astype(np.uint8),cv2.DIST_L2,5)<=16)
    cand=[]
    for row in seg['rows']:
        if row['status']!='ACTUAL_SOURCE_TILE':continue
        x,y=row['core'];q=np.load(W/f'tile_{x}_{y}'/'accepted_roi_masks.npz')
        assert sha(W/f'tile_{x}_{y}'/'accepted_roi_masks.npz')==row['actual_roi_sha256']
        for i,rec in enumerate(q['records']):
            l,top,w,h=map(int,rec[:4]);bytesel=q['bits'][q['offsets'][i]:q['offsets'][i+1]].reshape(h,(w+7)//8);m=np.unpackbits(bytesel,axis=1,count=w).astype(bool)
            m&=leaf[top:top+h,l:l+w]
            if int(m.sum())<64:continue
            pose=best_pose(src,m,(l,top,w,h),pro)
            if pose is None:continue
            ev,iou=pose;bd=int((boundary[top:top+h,l:l+w]&m).sum());area=int(m.sum());priority=3*bd+area+iou
            cand.append(dict(event=ev,source_mask=m,rect=(l,top,w,h),area=area,boundary=bd,shape_iou=iou,priority=priority))
    # Nonredundant source event selection, descending boundary information; independent of quality scoring.
    cand.sort(key=lambda q:-q['priority']);cover=np.zeros(leaf.shape,bool);selected=[]
    for q in cand:
        x,y,w,h=q['rect'];m=q['source_mask'];dst=cover[y:y+h,x:x+w]
        if int((m&~dst).sum())<.35*q['area']:continue
        dst|=m;selected.append(q)
    report=dict(valid_pose_candidates=len(cand),actual_nonredundant_poses=len(selected),source_foreground=int(leaf.sum()),selected_source_union_foreground_fraction=float((cover&leaf).sum()/leaf.sum()),selected_source_boundary_fraction=float((cover&boundary).sum()/max(1,boundary.sum())),prototype_shape_match_iou_quantiles=np.quantile([q['shape_iou'] for q in selected],[0,.1,.5,.9,1]).tolist() if selected else [])
    print('POSE_CANDIDATES',report,flush=True);return selected,leaf,boundary,report
def pack(srcleaf,boundary,selected,num,meta,seed,means,oldp):
    cover=np.zeros(srcleaf.shape,bool)
    selected=selected[:num]
    for q in selected:
        x,y,w,h=q['rect'];cover[y:y+h,x:x+w]|=q['source_mask']
    fallback=srcleaf&~cover;den=np.rint(np.clip(cv2.resize(fallback.astype(np.float32),(D,D),interpolation=cv2.INTER_AREA)*15,0,15)).astype(np.uint8)
    mp=cv2.resize(means,(P,P),interpolation=cv2.INTER_AREA)
    events=sorted([q['event'] for q in selected],key=lambda e:((e[1]//PAGE)*(N//PAGE)+(e[0]//PAGE),e[1],e[0],e[-1]))
    page=(np.array([((e[1]//PAGE)*(N//PAGE)+(e[0]//PAGE)) for e in events],np.int32));counts=np.bincount(page,minlength=(N//PAGE)**2) if len(page) else np.zeros((N//PAGE)**2,np.int32)
    offsets=np.concatenate([[0],np.cumsum(counts)]).astype('<u4')
    parts=[('actual_residual_density_Q4',Z.compress(den.tobytes())),('actual_physical32',Z.compress(mp.tobytes())),('original_real_branch_paths',oldp[2]),('original_real_medoid_prototypes',oldp[3]),('original_orientation',oldp[4]),('actual_source_pose_events',Z.compress(b''.join(EV.pack(*e) for e in events))),('actual_event_page_offsets',Z.compress(offsets.tobytes()))]
    b=struct.pack(old.HEAD,MAGIC,N,PAGE,D,P,old.PW,old.PH,old.K,seed)+b''.join(struct.pack(old.REC,*p) for p in meta)+struct.pack('<I',len(events));cost={}
    for name,data in parts:b+=struct.pack('<I',len(data))+data;cost[name]=len(data)+4
    b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
    return b,dict(actual_bytes=len(b),bpp=8*len(b)/(N*N),actual_pose_count=len(events),section_bytes=cost,header_crc_B=len(b)-sum(cost.values()),source_pose_union_coverage=float((cover&srcleaf).sum()/srcleaf.sum()),source_pose_boundary_coverage=float((cover&boundary).sum()/max(1,boundary.sum())),max_pose_per_page=int(counts.max()),max_native_pose_reach=max((math.ceil((e[2]+e[3])*.5)+2 for e in events),default=0))
def parse(data):
    body=data[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',data[-4:])[0];m,n,page,d,ph,pw,hh,k,seed=struct.unpack_from(old.HEAD,body);assert (m,n,page,d,ph,pw,hh,k)==(MAGIC,N,PAGE,D,P,old.PW,old.PH,old.K)
    off=struct.calcsize(old.HEAD);meta=[]
    for _ in range(k):meta.append(struct.unpack_from(old.REC,body,off));off+=struct.calcsize(old.REC)
    count=struct.unpack_from('<I',body,off)[0];off+=4;parts=[]
    for _ in range(7):
        size=struct.unpack_from('<I',body,off)[0];off+=4;parts.append(body[off:off+size]);off+=size
    assert off==len(body)
    den=np.frombuffer(ZD.decompress(parts[0],max_output_size=D*D),np.uint8).reshape(D,D);ph=np.frombuffer(ZD.decompress(parts[1],max_output_size=P*P*9),np.uint8).reshape(P,P,9)
    assert den.max()<=15
    # Actual source-independent paid smaller fallbacks expanded to the original unchanged V2 codec grids.
    den=cv2.resize(den*17,(old.DENS,old.DENS),interpolation=cv2.INTER_LINEAR);ph=cv2.resize(ph,(old.PHYS,old.PHYS),interpolation=cv2.INTER_LINEAR)
    fallback=struct.pack(old.HEAD,v2.MAGIC2,N,PAGE,old.DENS,old.PHYS,old.PW,old.PH,old.K,seed)+b''.join(struct.pack(old.REC,*p) for p in meta)
    for p in [Z.compress(den.tobytes()),Z.compress(ph.tobytes()),parts[2],parts[3],parts[4]]:fallback+=struct.pack('<I',len(p))+p
    fallback+=struct.pack('<I',zlib.crc32(fallback)&0xffffffff)
    raw=ZD.decompress(parts[5],max_output_size=max(1,count*EV.size));assert len(raw)==count*EV.size
    ev=[EV.unpack_from(raw,i*EV.size) for i in range(count)];offs=np.frombuffer(ZD.decompress(parts[6],max_output_size=257*4),'<u4');assert len(offs)==257 and offs[0]==0 and offs[-1]==count and np.all(offs[1:]>=offs[:-1])
    return fallback,ev,offs
def decode(data,rect=(0,0,N,N)):
    fallback,events,offs=parse(data);out,stat=v2.composite(fallback,rect);meta,seed,den,mean,paths,pro,ori=v2.parse(fallback)
    x0,y0,X,Y=rect;stem=np.zeros((Y-y0,X-x0),bool)
    # Keep the exact existing real-branch raster and its alpha ownership; selected source events do not erase it.
    for q,wq,attr in paths:
        points=v2.sample_curve(q);width=wq/v2.WIDTH;pad=max(3,int(math.ceil(width*.5))+2);lo=np.maximum(np.floor(points.min(axis=0)-pad).astype(int),0);hi=np.minimum(np.ceil(points.max(axis=0)+pad+1).astype(int),N)
        bx,by=lo;ex,ey=hi;a,b,c0,d=max(bx,x0),max(by,y0),min(ex,X),min(ey,Y)
        if a>=c0 or b>=d:continue
        mr=np.zeros((ey-by,ex-bx),np.uint8);p=np.rint((points-np.array([bx,by]))*8).astype(np.int32);cv2.polylines(mr,[p],False,255,thickness=max(1,int(round(width))),lineType=cv2.LINE_AA,shift=3)
        stem[b-y0:d-y0,a-x0:c0-x0]|=mr[b-by:d-by,a-bx:c0-bx]>=128
    radmax=max((math.ceil((e[2]+e[3])*.5)+2 for e in events),default=0);g=N//PAGE
    a0=max(0,(x0-radmax)//PAGE);b0=max(0,(y0-radmax)//PAGE);a1=min(g,(X+radmax+PAGE-1)//PAGE);b1=min(g,(Y+radmax+PAGE-1)//PAGE)
    probs=np.array([p[2] for p in meta],np.float64);probs/=probs.sum();glob=np.sum(np.array([p[:,:,:3][p[:,:,9]>=128].mean(axis=0) for p in pro])*probs[:,None],axis=0)
    checked=painted=px=0
    for ty in range(b0,b1):
      for tx in range(a0,a1):
        page=ty*g+tx
        for x,y,w,h,q,idx in events[int(offs[page]):int(offs[page+1])]:
            checked+=1;theta=q/256*2*math.pi;u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
            rad=int(math.ceil((w+h)*.5))+2;bx=max(0,x-rad);by=max(0,y-rad);ex=min(N,x+rad+1);ey=min(N,y+rad+1);a,b,c0,d=max(x0,bx),max(y0,by),min(X,ex),min(Y,ey)
            if a>=c0 or b>=d:continue
            A=np.column_stack([u*w/(old.PW-1),v*h/(old.PH-1),np.array([x-bx,y-by])-u*w*.5-v*h*.5])
            p=cv2.warpAffine(pro[idx],A,(ex-bx,ey-by),flags=cv2.INTER_LINEAR)[b-by:d-by,a-bx:c0-bx].copy();sel=(p[:,:,9]>=128)&~stem[b-y0:d-y0,a-x0:c0-x0]
            if not sel.any():continue
            nx=p[:,:,3].astype(np.float32)/127.5-1;iy=-(p[:,:,4].astype(np.float32)/127.5-1)
            p[:,:,3]=rgb8(.5+.5*(u[0]*nx+v[0]*iy));p[:,:,4]=rgb8(.5-.5*(u[1]*nx+v[1]*iy));local=mean[min(old.PHYS-1,int(y*old.PHYS/N)),min(old.PHYS-1,int(x*old.PHYS/N)),:3].astype(np.float32)
            p[:,:,:3]=np.rint(np.clip(p[:,:,:3].astype(np.float32)+.75*(local-glob),0,255)).astype(np.uint8);p[:,:,9]=255
            out[b-y0:d-y0,a-x0:c0-x0][sel]=p[sel];painted+=1;px+=int(sel.sum())
    stat.update(paid_real_packet_B=len(data),expanded_in_memory_fallback_B=len(fallback),source_pose_records_checked=checked,source_pose_placements=painted,source_pose_pixel_writes=px,max_pose_radius=radmax,pose_pages=(a1-a0)*(b1-b0))
    return out,stat
def save_pair(ref,rec,a,b,name):
    rr=np.where(a[:,:,None],ref,44).astype(np.uint8);zz=np.where(b[:,:,None],rec,44).astype(np.uint8);im1=Image.fromarray(rr);im2=Image.fromarray(zz)
    for tag,im in (('original',im1),('reconstruction',im2)):
        im.save(R/f'{name}_{tag}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'{name}_{tag}_display.png')
    sheet=Image.new('RGB',(2048,1024));sheet.paste(im1.resize((1024,1024),Image.Resampling.LANCZOS),(0,0));sheet.paste(im2.resize((1024,1024),Image.Resampling.LANCZOS),(1024,0));sheet.save(R/f'{name}_AB_display.png')
def main():
    seg=setup();assert not (W/'actual.oegpose').exists();src,m,desc=old.source();olddata=OLD.read_bytes();meta,seed,den,means,paths,pro,ori=v2.parse(olddata);oldp=old_sections(olddata);a,stem,_,_=v2.stem_component(src)
    sel,leaf,boundary,qualification=collect(src,seg,pro,stem);attempts=[];num=len(sel);lo=0;hi=num;chosen=None
    if not num:
        write_json(R/'pose_result.json',dict(status='NO_VALID_SOURCE_POSES',qualification=qualification));return
    for i in range(4):
        blob,row=pack(leaf,boundary,sel,num,meta,seed,means,oldp);attempts.append(row);print('C15_ACTUAL_BYTES',row,flush=True)
        if len(blob)<=BUDGET:
            if chosen is None or row['actual_pose_count']>chosen[1]['actual_pose_count']:chosen=(blob,row)
            if num==len(sel) or len(blob)>.95*BUDGET:break
            lo=num
        else:hi=num
        num=max(1,(lo+hi)//2) if lo else max(1,round(num*.75))
        if any(r['actual_pose_count']==num for r in attempts):break
    if chosen is None:
        write_json(R/'pose_result.json',dict(status='NO_BUDGET',qualification=qualification,actual_attempts=attempts));return
    blob,row=chosen;fp=W/'actual.oegpose';fp.write_bytes(blob);row.update(packet=str(fp),sha256=sha(fp),budget=BUDGET);del sel,leaf,boundary;gc.collect()
    out,dec=decode(fp.read_bytes());np.save(W/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((2544,1264),(887,903)):
        rec,st=decode(fp.read_bytes(),(x,y,x+288,y+288));delta=int(np.abs(rec.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16)).max());assert delta==0
        st.update(rect=[x,y,x+288,y+288],max_code_delta=delta);loc.append(st)
    aa=src[:,:,9]>=128;bb=out[:,:,9]>=128
    for tag,k in [('original',aa),('reconstruction',bb)]:
        im=Image.fromarray(k.astype(np.uint8)*255);im.save(R/f'alpha_{tag}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'alpha_{tag}_display.png')
    sheet=Image.new('L',(2048,1024));sheet.paste(Image.open(R/'alpha_original_display.png'),(0,0));sheet.paste(Image.open(R/'alpha_reconstruction_display.png'),(1024,0));sheet.save(R/'alpha_AB_display.png')
    save_pair(src[:,:,:3],out[:,:,:3],aa,bb,'albedo');rr=render_native(m);re=render_native(old.maps_from_u8(out));save_pair(rr[0],re[0],aa,bb,'ordinary');save_pair(rr[1],re[1],aa,bb,'grazing82')
    write_json(R/'pose_result.json',dict(status='ACTUAL_SOURCE_POSE_PLUS_PAID_FALLBACK_NOT_PRODUCT_CERTIFIED',actual_source=desc,qualification=qualification,actual_attempts=attempts,ledger=row,independent_local=loc,decode=dec,source_foreground=int(aa.sum()),reconstructed_foreground=int(bb.sum()),relative_area=float(bb.sum()/aa.sum()),alpha_iou_diagnostic=float((aa&bb).sum()/(aa|bb).sum()),source_segmentation_summary_sha256=sha(R/'segmentation_summary.json'),prior_actual_v2_sha256=sha(OLD)))
    print('C15_FINISHED',row,dec,flush=True)
if __name__=='__main__':main()
