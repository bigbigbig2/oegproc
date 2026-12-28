"""C34 complete original OpenJPEG actual bounded unit-normal observation-domain coding."""
from pathlib import Path
import io,sys,json,hashlib,struct,zlib,time,math,subprocess,gc
import numpy as np,cv2
from PIL import Image,features,__version__,Jpeg2KImagePlugin
import PIL
import codec as cc,audit,micro_relief as mr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C34_openjpeg_unit_observation';R=cc.R/'C34_openjpeg_unit_observation';SRC=cc.W/'C32b_effective_surface';SR=cc.R/'C32b_effective_surface'
H=struct.Struct('<8sHHBBf');ENT=struct.Struct('<II');MAGIC=b'OEGJ2M01';F=4;T=128;IDS={5:104857,105:26215}
def cod_info(b):
    assert b[:2]==b'\xff\x4f';off=2;cod=None
    while off+4<=len(b):
        m=b[off:off+2]
        if m==b'\xff\x90':break
        assert m[0]==255
        n=struct.unpack_from('>H',b,off+2)[0];assert n>=2 and off+2+n<=len(b)
        if m==b'\xff\x52':cod=dict(mct=b[off+8],transform=b[off+13]);assert cod['mct']==0 and cod['transform'] in (0,1)
        off+=2+n
    assert cod is not None
    return cod
def encode(a,ratio,lossless=False):
    a=np.ascontiguousarray(a);assert a.dtype==np.uint8 and a.shape[-1]==2
    bio=io.BytesIO();Image.fromarray(a).save(bio,format='JPEG2000',no_jp2=True,mct=0,irreversible=not lossless,quality_mode='rates',quality_layers=[float(ratio)])
    b=bio.getvalue();c=cod_info(b);assert c['transform']==int(lossless)
    return b
def decode(b,h,w):
    c=cod_info(b)
    with Image.open(io.BytesIO(b)) as im:
        assert im.mode=='LA' and im.size==(w,h)
        a=np.asarray(im).copy()
    assert a.dtype==np.uint8 and a.shape==(h,w,2)
    return a
def qualify():
    assert __version__=='13.0.0' and features.version('jpg_2000')=='2.5.4'
    p=Path(PIL.__file__).parent/'_imaging.cp312-win_amd64.pyd';assert sha(p)=='7140f56d38dd6cd51512f8122386bcb914c5df2a82eb5f719c973527d9213cee'
    assert sha(Jpeg2KImagePlugin.__file__)=='2e1f0aab8c845a8110ae0a71fa70ab59bc4dece7fa63bf29765f105a5220091d'
    q=np.load(SRC/'mat5/actual_effective_observation_u8.npy',mmap_mode='r')[128:256,128:256,:2].copy()
    rows=[]
    for lossless,ratio in ((True,1.),(False,24.)):
        b=encode(q,ratio,lossless);a=decode(b,128,128);d=np.abs(a.astype(np.int16)-q.astype(np.int16))
        if lossless:assert d.max()==0
        p=W/('actual_source_lossless_tile.j2k' if lossless else 'actual_source_lossy_tile.j2k');p.write_bytes(b)
        rows.append(dict(actual_B=len(b),actual_sha=sha(p),actual_original_source_numeric_tile=True,code_mean_abs_error=float(d.mean()),max_code_error=int(d.max()),actual_header_info=cod_info(b)))
    write_json(R/'actual_original_codec_qualification.json',dict(status='ACTUAL_ORIGINAL_OPENJPEG_SOURCE_TILE_QUALIFICATION_ONLY',pillow=__version__,openjpeg=features.version('jpg_2000'),original_compiled_binder_sha=sha(Path(PIL.__file__).parent/'_imaging.cp312-win_amd64.pyd'),original_image_plugin_sha=sha(Jpeg2KImagePlugin.__file__),rows=rows))
def pack(q,ratio,base,w,h):
    assert q.shape==(h//F,w//F,2);dat=bytearray();idx=bytearray()
    for y in range(0,h//F,T):
        for x in range(0,w//F,T):
            b=encode(q[y:y+T,x:x+T],ratio);idx.extend(ENT.pack(len(dat),len(b)));dat.extend(b)
    blob=H.pack(MAGIC,w,h,F,T,ratio);led={}
    for k,b in base:blob=cc.partpack(blob,k,led,b)
    for k,b in [('actual_tile_index',idx),('actual_openjpeg_tile_streams',dat)]:blob=cc.partpack(blob,k,led,b)
    blob+=struct.pack('<I',zlib.crc32(blob)&0xffffffff)
    return blob,dict(section_B=led,header_crc_B=len(blob)-sum(led.values()),actual_bytes=len(blob),actual_rate_ratio=ratio)
class Decoder:
    def __init__(self,data,work):
        assert zlib.crc32(data[:-4])&0xffffffff==struct.unpack_from('<I',data,len(data)-4)[0]
        m,self.w,self.h,f,t,self.ratio=H.unpack_from(data);assert (m,f,t)==(MAGIC,F,T)
        off=H.size;parts=[]
        for _ in range(5):
            n,=struct.unpack_from('<I',data,off);off+=4;parts.append(data[off:off+n]);off+=n
        assert off==len(data)-4
        self.base=cc.decode_base(parts[:3],self.w,self.h,work);self.directory=list(ENT.iter_unpack(parts[3]));self.payload=parts[4];self.gw=self.w//F;self.gh=self.h//F;self.ntx=math.ceil(self.gw/T)
        assert len(self.directory)==self.ntx*math.ceil(self.gh/T)
        off=0
        for o,n in self.directory:assert o==off and n>0 and o+n<=len(self.payload);off+=n
        assert off==len(self.payload)
        self.base_index_B=len(data)-len(self.payload);self.actual_B=len(data);self.read=set()
    def tile(self,x,y):
        i=y*self.ntx+x;o,n=self.directory[i];self.read.add(i)
        return decode(self.payload[o:o+n],min(T,self.gh-y*T),min(T,self.gw-x*T))
    def cut(self,x,y,X,Y):
        yy=np.arange(y,Y)%self.gh;xx=np.arange(x,X)%self.gw;out=np.empty((Y-y,X-x,2),np.uint8)
        for py in np.unique(yy//T):
            iy=np.flatnonzero(yy//T==py)
            for px in np.unique(xx//T):
                ix=np.flatnonzero(xx//T==px);t=self.tile(int(px),int(py));out[np.ix_(iy,ix)]=t[np.ix_(yy[iy]%T,xx[ix]%T)]
        return out
    def decode(self,rect=None):
        self.read.clear();x,y,X,Y=rect or (0,0,self.w,self.h)
        xx=(np.arange(x,X,dtype=np.float64)+.5)/F-.5;yy=(np.arange(y,Y,dtype=np.float64)+.5)/F-.5
        ox=int(np.floor(xx[0]));oy=int(np.floor(yy[0]));ex=int(np.floor(xx[-1]))+2;ey=int(np.floor(yy[-1]))+2
        a=self.cut(ox,oy,ex,ey);nx=a[:,:,0].astype(np.float32)/127.5-1;ny=a[:,:,1].astype(np.float32)/127.5-1
        nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));v=np.stack([nx,ny,nz],-1);v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
        b=np.meshgrid((xx-ox).astype(np.float32),(yy-oy).astype(np.float32));nv=cv2.remap(v,*b,cv2.INTER_LINEAR);nv/=np.maximum(np.sqrt((nv*nv).sum(2)),1e-8)[:,:,None]
        lo=cc.corr.grid_sample(self.base,(x,y,X,Y),self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3:5]=cc.c.rgb8(nv[:,:,:2]*.5+.5);out[:,:,5:]=lo[:,:,3:]
        return out,dict(actual_full_input_B=self.actual_B,logical_selected_B=self.base_index_B+sum(self.directory[i][1] for i in self.read),actual_effective_numeric_tiles=len(self.read),actual_native_out_B=out.nbytes)
def run(mi,cap):
    w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    p=SRC/f'mat{mi}/actual_effective_observation_u8.npy';pr=json.loads((SR/f'mat{mi}/actual_observation_argument.json').read_text('utf8'));assert sha(p)==pr['actual_observation_grid_sha']
    q=np.ascontiguousarray(np.load(p)[:,:,:2]);h,n=q.shape[0]*F,q.shape[1]*F;base=mr.base_parts((cc.W/f'mat{mi}/relief/actual.oegrlf').read_bytes())
    room=cap-H.size-4-5*4-sum(len(b) for _,b in base)-(h//F//T)*(n//F//T)*ENT.size
    assert room>1024;ratio=q.nbytes/room;best=None;tries=[]
    for j in range(4):
        t=time.monotonic();blob,led=pack(q,ratio,base,n,h);tries.append(dict(actual_ratio=ratio,actual_B=len(blob),seconds=time.monotonic()-t));print('C34_RATE',mi,ratio,len(blob),flush=True)
        if len(blob)<=cap:
            if best is None or len(blob)>len(best[0]):best=(blob,led)
            if len(blob)>=.985*cap:break
        # Deterministic pure byte control only. Target a slight reserve against container variation.
        factor=(len(blob)-cap+room)/room
        if abs(factor-1)<.005:break
        ratio=max(1.,ratio*max(.75,min(1.5,factor*1.006)))
    if best is None:
        write_json(r/'summary.json',dict(status='NO_ACTUAL_ORIGINAL_OPENJPEG_BUDGET_PACKET',actual_rate_attempts=tries));return
    blob,led=best;assert len(blob)<=cap;f=w/'actual.oegj2m';f.write_bytes(blob)
    d=w/'decode';d.mkdir(exist_ok=True);t=time.monotonic();dec=Decoder(f.read_bytes(),d);actual=dec.cut(0,0,n//F,h//F);delta=np.abs(actual.astype(np.int16)-q.astype(np.int16));obs=dict(actual_source_grid_sha=sha(p),actual_mean_abs_unit_normal_code_error=delta.mean((0,1)).tolist(),actual_max_code_error=int(delta.max()),actual_mct_zero=True,actual_dwt_not_dct=True);del delta,actual,q;gc.collect()
    out,full=dec.decode();full['seconds']=time.monotonic()-t;np.save(w/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((n//2-137,h//2-121),(n//4-125,h//4-117),(0,0)):
        t=time.monotonic();a,row=Decoder(f.read_bytes(),d).decode((x,y,x+288,y+288));err=np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.monotonic()-t,max_code_delta=int(err.max()),different_codes=int(np.count_nonzero(err)));assert err.max()<=1 and np.count_nonzero(err)<16,row;loc.append(row)
    old=np.load(cc.W/f'mat{mi}/relief/reconstructed_u8.npy',mmap_mode='r');assert np.array_equal(old[:,:,:3],out[:,:,:3]) and np.array_equal(old[:,:,5:],out[:,:,5:])
    _,_,src=canonical_source(mi);vs=save_ab(src,cc.c.to_maps(out),r)
    led.update(actual_packet_sha=sha(f),actual_material_budget=cap,bpp=len(blob)*8/(h*n),actual_all_outer_original_base_paid=True)
    write_json(r/'summary.json',dict(status='ACTUAL_ORIGINAL_OPENJPEG_UNIT_NORMAL_MATERIAL_NO_CERTIFICATION',material=mi,ledger=led,actual_rate_attempts=tries,actual_effective_observation=obs,actual_original_other_seven_fields_exact=True,native_ab=vs,full=full,local=loc))
    print('C34_ACTUAL',mi,led,obs,loc,flush=True)
if __name__=='__main__':
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','5e56a85:'+audit.DOC],cwd=cc.ROOT);assert (cc.ROOT/audit.DOC).read_bytes().startswith(b);(R/'preregistered_protocol.md').write_bytes(b)
    qualify()
    for mi in map(int,sys.argv[1:]):run(mi,IDS[mi])
