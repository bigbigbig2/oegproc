"""C38 actual source native crack contour + signed physical distance profile.
Original OpenCV contour/distance/morphology, NumPy fit, Zstd; actual source-free local code.
"""
from pathlib import Path
import sys,json,subprocess,struct,zlib,math,time
import numpy as np,cv2,zstandard as zstd
import codec as cc,source_cell_codec as base
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C38_source_crack_profiles';R=cc.R/'C38_source_crack_profiles';REG='3fb3f50'
MAGIC=b'OEGLIN38';H=struct.Struct('<8sHHHI');ENT=struct.Struct('<HII');COMP=struct.Struct('<HHHHH');COUNT=struct.Struct('<H')
KNOTS=np.array([-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,4.5,8.5],np.float32)
SCALE=np.array([32.,32.,256.,256.,256.],np.float32)
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def slope(nx,ny):
    nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));return np.stack([nx/np.maximum(.1,nz),ny/np.maximum(.1,nz)],axis=-1)
def phys(u):
    n=u[:,:,3:5].astype(np.float32)/127.5-1
    return slope(n[:,:,0],n[:,:,1]),base.lin(u[:,:,:3].astype(np.float32)/255)
def geom(shape,contours):
    m=np.zeros(shape,np.uint8)
    for a in contours:
        q=np.ascontiguousarray(a.reshape(-1,1,2),np.int32)
        if len(q)>=3:cv2.fillPoly(m,[q],1)
        elif len(q)==2:cv2.line(m,tuple(q[0,0]),tuple(q[1,0]),1,1)
        else:m[int(q[0,0,1]),int(q[0,0,0])]=1
    assert m.any()
    # Exact maintained distance transform, signed native distance, physically inward gradient.
    d=cv2.distanceTransform(m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)-cv2.distanceTransform(1-m,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    gx=cv2.Sobel(d,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(d,cv2.CV_32F,0,1,ksize=3)
    l=np.maximum(np.sqrt(gx*gx+gy*gy),1e-8);g=np.stack([gx/l,gy/l],axis=-1)
    return m,d,g
def basis(d):
    # Fixed piecewise-linear weights; uses ordinary source-only numerical least squares.
    v=np.clip(d,KNOTS[0],KNOTS[-1]);i=np.clip(np.searchsorted(KNOTS,v,side='right')-1,0,len(KNOTS)-2)
    t=(v-KNOTS[i])/(KNOTS[i+1]-KNOTS[i]);B=np.zeros((len(v),len(KNOTS)),np.float32)
    ar=np.arange(len(v));B[ar,i]=1-t;B[ar,i+1]=t
    return B
def reconstruct(d,g,profile):
    v=np.stack([np.interp(d,KNOTS,profile[:,j]) for j in range(5)],axis=-1).astype(np.float32)
    a,b=v[:,:,0],v[:,:,1];gx,gy=g[:,:,0],g[:,:,1]
    n=np.stack([a*gx-b*gy,a*gy+b*gx],axis=-1);rgb=v[:,:,2:]
    m=d>=KNOTS[0];n[~m]=0;rgb[~m]=0
    return n,rgb,m
def component_blob(bbox,contours,q):
    x,y,w,h=bbox;blob=COMP.pack(x,y,w,h,len(contours))
    for p in contours:
        p=p.astype(np.int32).reshape(-1,2);v=np.diff(p,axis=0,prepend=np.array([[0,0]]))
        assert np.max(np.abs(v))<32768;blob+=COUNT.pack(len(p))+v.astype('<i2').tobytes()
    blob+=q.astype('<i2').tobytes();return blob
def parse_component(data,off):
    x,y,w,h,n=COMP.unpack_from(data,off);off+=COMP.size;ctr=[]
    for _ in range(n):
        c=COUNT.unpack_from(data,off)[0];off+=COUNT.size
        assert c>0
        p=np.frombuffer(data,dtype='<i2',count=c*2,offset=off).reshape(c,2).astype(np.int32);off+=c*4
        p=np.cumsum(p,axis=0);assert np.all((p>=0)&(p<[w,h]));ctr.append(p)
    q=np.frombuffer(data,dtype='<i2',count=len(KNOTS)*5,offset=off).reshape(len(KNOTS),5).astype(np.float32)/SCALE;off+=len(KNOTS)*5*2
    return (x,y,w,h,ctr,q),off
def fit(src,d):
    u,st=d.decode();bn,bc=phys(u);h,w=u.shape[:2]
    nres=slope(src['nx'],src['ny'])-bn;cres=base.lin(src['albedo'])-bc
    # Source geometry exact phase, same fixed support as C37, native actual physical residual.
    mx,my,ids,weight=d.coords((0,0,w,h))
    yy=(np.arange(h,dtype=np.float64)+.5)*base.ROWS/h;xx=(np.arange(w,dtype=np.float64)+.5)*base.COLS/w
    j=np.floor(yy).astype(np.int32)%base.ROWS;fy=yy-np.floor(yy);xx=xx[None,:]-.5*(j[:,None]%2);fx=xx-np.floor(xx)
    dist=np.minimum(np.minimum(fx,1-fx)*w/base.COLS,np.minimum(fy,1-fy)[:,None]*h/base.ROWS)
    mag=np.linalg.norm(nres,axis=-1);high=(mag>1)&(dist>22)
    rows=[];entries=[];total_energy=0.;err_energy=0.;total_points=0;source_cnt=0
    for i in np.unique(ids[high]):
        i=int(i);selected=high&(ids==i);yy,xx=np.nonzero(selected)
        if len(xx)==0:continue
        x0=max(0,int(xx.min())-5);x1=min(w,int(xx.max())+6);y0=max(0,int(yy.min())-5);y1=min(h,int(yy.max())+6)
        s=np.s_[y0:y1,x0:x1];local=selected[s]
        closed=cv2.morphologyEx(local.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        closed[(ids[s]!=i)|(dist[s]<=16)]=0
        num,lab,stats,center=cv2.connectedComponentsWithStats(closed,8)
        blobs=[];cell_energy=0
        for k in range(1,num):
            count=int(np.count_nonzero(local&(lab==k)))
            if count<8:continue
            xx,yy,ww,hh,area=map(int,stats[k]);a=max(0,xx-4);b=max(0,yy-4);e=min(x1-x0,xx+ww+4);f=min(y1-y0,yy+hh+4)
            original=(lab[b:f,a:e]==k).astype(np.uint8)
            cs,_=cv2.findContours(original,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contours=[cv2.approxPolyDP(q,1.5,True).reshape(-1,2).astype(np.int32) for q in cs]
            if not contours:continue
            mask,distance,g=geom(original.shape,contours)
            yy0,xx0=y0+b,x0+a;ss=np.s_[yy0:y0+f,xx0:x0+e]
            support=distance>=KNOTS[0]
            gn=g[support];n=nres[ss][support];c=cres[ss][support]
            inward=np.sum(n*gn,axis=1);tangent=-n[:,0]*gn[:,1]+n[:,1]*gn[:,0]
            Y=np.column_stack([inward,tangent,c]);A=basis(distance[support])[:,1:]
            # Fixed outside support knot zero. Source-only least squares, no perceptual optimizer.
            profile=np.zeros((len(KNOTS),5),np.float32)
            if len(Y)>0:profile[1:]=np.linalg.lstsq(A,Y,rcond=1e-3)[0]
            profile[:,:2]=np.clip(profile[:,:2],-10,10);profile[:,2:]=np.clip(profile[:,2:],-1,1)
            q=np.rint(profile*SCALE).astype('<i2');nn,ccol,sup=reconstruct(distance,g,q.astype(np.float32)/SCALE)
            target=nres[ss][support];pred=nn[support];eng=float(np.sum(target*target));err=float(np.sum((target-pred)**2))
            intersection=int(np.count_nonzero(mask&original));union=int(np.count_nonzero(mask|original))
            assert np.all(ids[ss][support]==i),('Contour support leaves actual cell',i,xx0,yy0)
            bbox=(xx0,yy0,e-a,f-b);blob=component_blob(bbox,contours,q);blobs.append(blob);cell_energy+=eng;total_energy+=eng;err_energy+=err
            npoints=sum(len(c) for c in contours);total_points+=npoints;source_cnt+=count
            rows.append(dict(cell=i,native_bbox_xywh=bbox,actual_original_source_high_pixels=count,actual_shape_area=int(original.sum()),actual_decoded_shape_area=int(mask.sum()),actual_source_mask_shape_iou=intersection/max(1,union),actual_contour_vertices=npoints,source_physical_slope_energy=eng,actual_profile_retained_energy_fraction=1-err/max(eng,1e-8),actual_raw_component_B=len(blob),actual_support_pixels=int(sup.sum())))
        if blobs:
            raw=COUNT.pack(len(blobs))+b''.join(blobs);b=Z.compress(raw);assert ZD.decompress(b)==raw
            entries.append((i,b,cell_energy))
    receipt=dict(actual_native_source_high_pixels=int(high.sum()),actual_source_high_pixels_retained=source_cnt,actual_components=len(rows),actual_contour_vertices=total_points,actual_source_descriptive_profile_retained_energy_fraction=1-err_energy/max(total_energy,1e-8),actual_cell_stream_B={str(i):len(b) for i,b,_ in entries},actual_cells=len(entries),components=rows,actual_numeric_source_only=True)
    return entries,receipt
def packet(mid,w,h,inner,entries):
    blob=H.pack(MAGIC,mid,w,h,len(inner))+inner
    idx=bytearray();payload=bytearray()
    for i,b,e in sorted(entries):
        idx.extend(ENT.pack(i,len(payload),len(b)));payload.extend(b)
    ledger={}
    for k,b in [('actual_contour_directory',idx),('actual_contour_profiles_zstd',payload)]:blob=cc.partpack(blob,k,ledger,b)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    return blob,dict(actual_bytes=len(blob),actual_inner_template_B=len(inner),actual_sections_B=ledger,header_crc_B=len(blob)-len(inner)-sum(ledger.values()),actual_contour_cells=len(entries))
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        magic,mi,self.w,self.h,n=H.unpack_from(data);assert magic==MAGIC and mi==35
        at=H.size;self.inner=base.Decoder(data[at:at+n],work);at+=n;assert (self.w,self.h)==(self.inner.w,self.inner.h)
        parts=[]
        for _ in range(2):
            size=struct.unpack_from('<I',data,at)[0];at+=4;parts.append(data[at:at+size]);at+=size
        assert at==len(data)-4
        self.idx={};p=0
        for i,o,n in ENT.iter_unpack(parts[0]):
            assert i not in self.idx and o==p and n>0;self.idx[i]=(o,n);p+=n
        self.payload=parts[1];assert p==len(self.payload)
        self.base_B=len(data)-len(self.payload);self.actual_B=len(data)
    def decode(self,rect=None):
        rect=rect or (0,0,self.w,self.h);x,y,X,Y=rect
        u,st=self.inner.decode(rect);mx,my,ids,weight=self.inner.coords(rect)
        yy=np.arange(y,Y)%self.h;xx=np.arange(x,X)%self.w;h,w=u.shape[:2]
        n,c=phys(u);dn=np.zeros_like(n);dc=np.zeros_like(c);priority=np.full((h,w),-np.inf,np.float32);selected=[]
        for i in np.unique(ids):
            i=int(i)
            if i not in self.idx:continue
            o,ln=self.idx[i];raw=ZD.decompress(self.payload[o:o+ln]);nc=COUNT.unpack_from(raw)[0];off=COUNT.size;selected.append(i)
            for k in range(nc):
                (a,b,ww,hh,ctr,profile),off=parse_component(raw,off)
                iy=np.flatnonzero((yy>=b)&(yy<b+hh));ix=np.flatnonzero((xx>=a)&(xx<a+ww))
                if not len(ix) or not len(iy):continue
                mask,di,g=geom((hh,ww),ctr);nr,cr,sup=reconstruct(di,g,profile)
                rr=np.ix_(iy,ix);ss=np.ix_(yy[iy]-b,xx[ix]-a);d0=di[ss]
                ok=sup[ss]&(d0>priority[rr])&(ids[rr]==i)
                pp=priority[rr];pp[ok]=d0[ok];priority[rr]=pp
                vv=dn[rr];vv[ok]=nr[ss][ok];dn[rr]=vv
                vv=dc[rr];vv[ok]=cr[ss][ok];dc[rr]=vv
            assert off==len(raw)
        m=np.isfinite(priority)
        # Preserve exact inner code outside explicitly modeled source crack support.
        ns=n[m]+dn[m];l=np.sqrt(1+np.sum(ns*ns,axis=-1));u[:,:,3:5][m]=cc.c.rgb8(ns/l[:,None]*.5+.5)
        u[:,:,:3][m]=cc.c.rgb8(base.srgb(c[m]+dc[m]))
        return u,dict(actual_full_input_B=self.actual_B,logical_selected_B=self.base_B+sum(self.idx[i][1] for i in selected),actual_contour_cells=selected,actual_corrected_pixels=int(m.sum()),actual_native_out_B=u.nbytes,actual_dependency='Original paid short-cell template plus only spatially intersecting native source contour cell profiles; actual whole Python blob supplied, finite CPU reference.')
def main():
    mi=35;w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(parents=True,exist_ok=True);r.mkdir(parents=True,exist_ok=True);work=w/'decode';work.mkdir(exist_ok=True)
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/cc.audit.DOC).read_bytes().startswith(old);(R/'preregistered_protocol.md').write_bytes(old)
    p=cc.W/'C37_source_cells/mat35/template/actual.oegcel';inner=p.read_bytes();assert len(inner)==12064
    b=base.Decoder(inner,work);sc,md,src=canonical_source(mi);h,ww=src['nx'].shape;cap=math.floor(h*ww*.05/8)
    entries,rec=fit(src,b);pall,allled=packet(mi,ww,h,inner,entries);p0,_=packet(mi,ww,h,inner,[])
    used=len(p0);selected=[]
    for e in sorted(entries,key=lambda e:-(e[2]/(len(e[1])+ENT.size))):
        if used+len(e[1])+ENT.size<=cap:selected.append(e);used+=len(e[1])+ENT.size
    p,led=packet(mi,ww,h,inner,selected);assert len(p)==used and len(p)<=cap
    rec.update(actual_inner_sha=sha(cc.W/'C37_source_cells/mat35/template/actual.oegcel'),actual_complete_all_B=len(pall),actual_complete_selected_B=len(p),actual_selected_cells=[e[0] for e in selected],actual_omitted_cells=[e[0] for e in entries if e not in selected],actual_cap=cap)
    write_json(r/'actual_source_profile_fit_and_rate.json',rec)
    print('C38_ACTUAL_RATE',len(pall),len(p),len(entries),len(selected),rec['actual_components'],rec['actual_contour_vertices'],rec['actual_source_descriptive_profile_retained_energy_fraction'],flush=True)
    fn=w/'actual.oeglin';fn.write_bytes(p);t=time.perf_counter();d=Decoder(fn.read_bytes(),work);u,full=d.decode();full['seconds']=time.perf_counter()-t;np.save(w/'reconstructed_u8.npy',u)
    loc=[]
    for x,y in ((191,199),(ww//2-137,h//2-121),(-16,-16),(ww-125,h-117)):
        t=time.perf_counter();f=Decoder(fn.read_bytes(),work);a,st=f.decode((x,y,x+288,y+288));ref=u[np.ix_(np.arange(y,y+288)%h,np.arange(x,x+288)%ww)]
        e=np.abs(a.astype(np.int16)-ref.astype(np.int16));st.update(origin=[x,y],max_code_delta=int(e.max()),different_codes=int(np.count_nonzero(e)),seconds=time.perf_counter()-t);assert not e.any();loc.append(st)
    led.update(actual_packet_sha=sha(fn),actual_bpp=len(p)*8/(h*ww),actual_material_budget=cap)
    vis=save_ab(src,cc.c.to_maps(u),r);write_json(r/'summary.json',dict(status='ACTUAL_COMPLETE_SOURCE_CRACK_PROFILE_MATERIAL_NO_CERTIFICATION',ledger=led,full=full,local=loc,native_ab=vis))
    print('C38_COMPLETE_REAL',led,loc,flush=True)
if __name__=='__main__':main()
