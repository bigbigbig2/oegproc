"""C37 actual source short noninteger phase template plus real sparse source exceptions.
Mature OpenCV interpolation/morphology and Zstandard; source-free exactly bounded local reference.
"""
from pathlib import Path
import sys,json,subprocess,struct,zlib,math,time,hashlib,gc
import numpy as np,cv2,zstandard as zstd
import codec as cc,source_correspondence as corr,chart_data_fix as fix,prepare_mesh as pm
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C37_source_cells';R=cc.R/'C37_source_cells';REG='ca48ba5'
MAGIC=b'OEGCEL37';H=struct.Struct('<8sHHHHHHHfff');ENT=struct.Struct('<HII')
ROWS,COLS,P,Q=14,7,128,64;STAG=.5;NSTEP=32.;CSTEP=256.
Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)
def srgb(x):
    v=np.clip(x,0,1);return np.where(v<=.0031308,v*12.92,1.055*np.power(v,1/2.4)-.055)
def normalized_grid(h,w):
    x,y=np.meshgrid((np.arange(P,dtype=np.float32)+.5)/P,(np.arange(Q,dtype=np.float32)+.5)/Q)
    dist=np.minimum(np.minimum(x,1-x)*w/COLS,np.minimum(y,1-y)*h/ROWS)
    return x,y,dist
def cells(a):
    h,w=a.shape[:2];X,Y,_=normalized_grid(h,w);out=[]
    for j in range(ROWS):
        for i in range(COLS):
            mx=(((j%2)*STAG+i+X)*(w/COLS)-.5).astype(np.float32)
            my=((j+Y)*(h/ROWS)-.5).astype(np.float32)
            out.append(cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
    return np.asarray(out)
def fit(src):
    k=src['nx'].shape;h,w=k;X,Y,dist=normalized_grid(h,w);interior=dist>=22
    nz=np.sqrt(np.maximum(0,1-src['nx']**2-src['ny']**2))
    f=np.stack([src['nx']/np.maximum(.1,nz),src['ny']/np.maximum(.1,nz)],axis=-1)
    S=cells(f);L=cells(lin(src['albedo']));del f;n0=np.median(S,axis=0).astype(np.float32)
    c0=np.median(L,axis=0).astype(np.float32);c_code=cc.c.rgb8(srgb(c0));nd=np.rint(n0*NSTEP).astype('<i2')
    n=nd.astype(np.float32)/NSTEP;c=lin(c_code.astype(np.float32)/255)
    # Source palette only in face/interior, never alter source-derived typical mortar geometry.
    pal=np.median(L[:,interior]-c[interior],axis=1).astype('<f2')
    weight=np.clip((dist-16.)/6.,0.,1.)[:,:,None]
    packed=[('normal_template',Z.compress(nd.tobytes())),('color_template_srgb',Z.compress(c_code.tobytes())),('cell_palette_linear_fp16',Z.compress(pal.tobytes()))]
    entries=[];rows=[]
    for i in range(ROWS*COLS):
        residual=S[i]-n
        mag=np.linalg.norm(residual,axis=-1)
        mask=(mag>1.)&interior
        if not mask.any():continue
        support=(cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8),iterations=1)>0)&(dist>=16)
        rgb=L[i]-np.clip(c+pal[i].astype(np.float32)*weight,0,1)
        value=np.zeros((Q,P,5),dtype='<i2')
        value[:,:,:2][support]=np.rint(residual[support]*NSTEP).astype('<i2')
        value[:,:,2:][support]=np.rint(rgb[support]*CSTEP).astype('<i2')
        b=Z.compress(value.tobytes());assert ZD.decompress(b)==value.tobytes()
        energy=float(np.sum(mag[support]**2));entries.append((i,b,energy))
        rows.append(dict(cell=i,row=i//COLS,col=i%COLS,high_source_residual_pixels=int(mask.sum()),source_support_pixels=int(support.sum()),actual_stream_B=len(b),source_slope_energy=energy))
    source_energy=float(np.sum(S*S));re=float(np.sum((S-n)**2))
    before=float(np.sum((L-L.mean((0,1,2),keepdims=True))**2))
    color_re=float(np.sum((L-c)**2))
    result=dict(native_hw=[h,w],grid_wh=[P,Q],rows_cols=[ROWS,COLS],source_only_actual_source_slope_retained_fraction=1-re/source_energy,source_only_color_retained_fraction=1-color_re/before,actual_template_B={x:len(y) for x,y in packed},actual_exception_source_cells=rows,exception_stream_total_B=sum(len(b) for _,b,_ in entries),actual_source_only_exception_count=len(entries),quantization=dict(slope_step=1/NSTEP,linear_color_step=1/CSTEP),scope='Source-only discovery and actual serialized components, no Judge, no visual acceptance.')
    return packed,entries,result
def packet(mi,h,w,parts,entries):
    data=H.pack(MAGIC,mi,h,w,ROWS,COLS,P,Q,0.,0.,STAG);led={}
    for k,b in parts:data=cc.partpack(data,k,led,b)
    idx=bytearray();payload=bytearray()
    for i,b,e in sorted(entries):
        idx.extend(ENT.pack(i,len(payload),len(b)));payload.extend(b)
    for k,b in [('actual_cell_directory',idx),('actual_exception_streams',payload)]:data=cc.partpack(data,k,led,b)
    data+=struct.pack('<I',zlib.crc32(data)&0xffffffff)
    return data,dict(actual_bytes=len(data),actual_sections_B=led,header_crc_B=len(data)-sum(led.values()),actual_exception_cells=len(entries))
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        magic,self.mi,self.h,self.w,self.rows,self.cols,self.p,self.q,self.py,self.px,self.stag=H.unpack_from(data)
        assert (magic,self.rows,self.cols,self.p,self.q,self.py,self.px,self.stag)==(MAGIC,ROWS,COLS,P,Q,0.,0.,STAG)
        off=H.size;parts=[]
        for i in range(7):
            ln=struct.unpack_from('<I',data,off)[0];off+=4
            assert off+ln<=len(data)-4;parts.append(data[off:off+ln]);off+=ln
        assert off==len(data)-4
        self.n=np.frombuffer(ZD.decompress(parts[0]),'<i2').reshape(Q,P,2).astype(np.float32)/NSTEP
        self.c=lin(np.frombuffer(ZD.decompress(parts[1]),np.uint8).reshape(Q,P,3).astype(np.float32)/255)
        self.pal=np.frombuffer(ZD.decompress(parts[2]),'<f2').reshape(ROWS*COLS,3).astype(np.float32)
        self.ph=np.concatenate([fix.group_decode(parts[3],work/'numeric'),corr.unpack_scalar(parts[4],self.h//16,self.w//16,work/'aux')[:,:,None]],axis=-1)
        self.idx={};p=0
        for i,o,n in ENT.iter_unpack(parts[5]):
            assert i not in self.idx and i<ROWS*COLS and o==p and n>0
            self.idx[i]=(o,n);p+=n
        self.payload=parts[6];assert p==len(self.payload)
        self.base_B=len(data)-len(self.payload);self.actual_B=len(data)
    def coords(self,rect):
        x,y,X,Y=rect
        # Identical absolute center coordinates, including repeat seams, every independent request.
        yy=((np.arange(y,Y,dtype=np.int64)%self.h).astype(np.float64)+.5)*self.rows/self.h
        xx=((np.arange(x,X,dtype=np.int64)%self.w).astype(np.float64)+.5)*self.cols/self.w
        j=np.floor(yy).astype(np.int32)%self.rows;fy=yy-np.floor(yy)
        xx=xx[None,:]-self.stag*(j[:,None]%2);i=np.floor(xx).astype(np.int32)%self.cols;fx=xx-np.floor(xx)
        mx=(fx*self.p-.5).astype(np.float32);my=np.broadcast_to((fy*self.q-.5).astype(np.float32)[:,None],mx.shape).copy()
        ids=j[:,None]*self.cols+i
        dist=np.minimum(np.minimum(fx,1-fx)*(self.w/self.cols),np.minimum(fy,1-fy)[:,None]*(self.h/self.rows))
        return mx,my,ids,np.clip((dist-16.)/6.,0.,1.).astype(np.float32)[:,:,None]
    def decode(self,rect=None):
        rect=rect or (0,0,self.w,self.h);x,y,X,Y=rect
        mx,my,ids,weight=self.coords(rect)
        n=cv2.remap(self.n,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        c=cv2.remap(self.c,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        c=np.clip(c+self.pal[ids]*weight,0,1);read=[]
        for i in np.unique(ids):
            i=int(i)
            if i not in self.idx:continue
            o,ln=self.idx[i];q=np.frombuffer(ZD.decompress(self.payload[o:o+ln]),'<i2').reshape(Q,P,5).astype(np.float32)
            q[:,:,:2]/=NSTEP;q[:,:,2:]/=CSTEP;read.append(i)
            m=ids==i;yy,xx=np.nonzero(m);a,b=int(yy.min()),int(yy.max())+1;d,e=int(xx.min()),int(xx.max())+1
            sl=np.s_[a:b,d:e];l=m[sl]
            res=cv2.remap(q,mx[sl],my[sl],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            n[sl][l]+=res[:,:,:2][l];c[sl][l]+=res[:,:,2:][l]
        # Real source independent signed slope -> positive unit normal, source color -> sRGB.
        length=np.sqrt(1+np.sum(n*n,axis=-1));out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=cc.c.rgb8(srgb(c));out[:,:,3:5]=cc.c.rgb8(n/length[:,:,None]*.5+.5)
        out[:,:,5:]=corr.grid_sample(self.ph,rect,self.w,self.h)
        selected=self.base_B+sum(self.idx[i][1] for i in read)
        return out,dict(actual_full_input_B=self.actual_B,logical_selected_B=selected,actual_exception_cells=read,actual_material_template_and_directory_B=self.base_B,actual_native_out_B=out.nbytes,actual_dependency='One material template plus palette/physical base and only spatially intersecting exception fields; whole Python input held, no range IO certification.')
def main():
    mi=35;w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(parents=True,exist_ok=True);r.mkdir(parents=True,exist_ok=True)
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{cc.audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/cc.audit.DOC).read_bytes().startswith(old);(R/'preregistered_protocol.md').write_bytes(old)
    sc,md,src=canonical_source(mi);h,ww=src['nx'].shape;assert (h,ww)==(2048,2048);budget=math.floor(h*ww*.05/8)
    parts,entries,res=fit(src)
    c36=cc.W/'C36_artist_graph/mat35';q36=cc.R/'C36_artist_graph/mat35'
    a=json.loads((q36/'actual_paid_sevenfield_base.json').read_text('utf8'))
    for k in a['actual_fields'][1:]:
        p=Path(k['path']);assert sha(p)==k['sha'];parts.append((k['name'],p.read_bytes()))
    p0,led0=packet(mi,h,ww,parts,[]);all_bytes,all_led=packet(mi,h,ww,parts,entries)
    # Actual paid source-only energy per exact stream+index bytes, bounded fit; not renderer score.
    choice=[];used=len(p0);ordered=sorted(entries,key=lambda e:-(e[2]/(len(e[1])+ENT.size)))
    for e in ordered:
        if used+len(e[1])+ENT.size<=budget:choice.append(e);used+=len(e[1])+ENT.size
    p1,led1=packet(mi,h,ww,parts,choice);assert len(p1)<=budget and len(p1)==used
    res.update(actual_template_only_B=len(p0),actual_all_exception_B=len(all_bytes),actual_selected_B=len(p1),actual_selected_cell_ids=[e[0] for e in choice],actual_omitted_cell_ids=[e[0] for e in entries if e not in choice],actual_real_material_budget=budget)
    write_json(r/'actual_source_fit_and_rate.json',res);print('C37_ACTUAL_RATE',len(p0),len(all_bytes),len(p1),len(choice),len(entries),flush=True)
    for name,b,led in [('template',p0,led0),('exceptions',p1,led1)]:
        wr=w/name;rr=r/name;wr.mkdir(exist_ok=True);rr.mkdir(exist_ok=True);decdir=wr/'decode';decdir.mkdir(exist_ok=True)
        p=wr/'actual.oegcel';p.write_bytes(b);t=time.perf_counter();d=Decoder(p.read_bytes(),decdir);a,full=d.decode();full['seconds']=time.perf_counter()-t
        np.save(wr/'reconstructed_u8.npy',a);loc=[]
        for x,y in ((191,199),(ww//2-137,h//2-121),(-16,-16),(ww-125,h-117)):
            t=time.perf_counter();fresh=Decoder(p.read_bytes(),decdir);q,stats=fresh.decode((x,y,x+288,y+288));ref=a[np.ix_(np.arange(y,y+288)%h,np.arange(x,x+288)%ww)]
            e=np.abs(q.astype(np.int16)-ref.astype(np.int16));stats.update(origin=[x,y],max_code_delta=int(e.max()),different_codes=int(np.count_nonzero(e)),seconds=time.perf_counter()-t);assert not np.any(e);loc.append(stats)
        native=save_ab(src,cc.c.to_maps(a),rr)
        led.update(actual_packet_sha=sha(p),actual_bpp=len(b)*8/(h*ww),actual_material_budget=budget,actual_packet_path=str(p))
        write_json(rr/'summary.json',dict(status='ACTUAL_COMPLETE_SOURCE_CELL_PACKET_NO_CERTIFICATION',ledger=led,full=full,local=loc,native_ab=native,scope='Actual source native all9, finite indexed logical local requests, no target GPU/Mip/BC certification.'))
        print('C37_REAL_COMPLETE',name,len(b),loc,flush=True);del a,d;gc.collect()
if __name__=='__main__':main()
