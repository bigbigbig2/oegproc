"""C32c fixed factor4 author mean observation field using actual maintained indexed wavelet."""
import json,sys,struct,zlib,math,gc,subprocess,time
from pathlib import Path
import numpy as np,cv2
import codec as cc,audit,micro_relief as mr
from common import canonical_source,sha,write_json,save_ab,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
W=cc.W/'C32c_effective_wavelet';R=cc.R/'C32c_effective_wavelet';SRC=cc.W/'C32b_effective_surface';SR=cc.R/'C32b_effective_surface'
# Research-only unchanged author-library wavelet mechanism; effective level4 support = native384 texels.
cc.L=4;cc.Q=16;cc.MARGIN=96;F=4
MAGIC=b'OEGVMW01';H=struct.Struct('<8sHHB');IDS={5:104857,105:26215}
def placeholder(w,h,work):
    # Existing unchanged inner container has base sections; tiny explicit constant fields are paid,
    # and never replace the original actual outer material base.
    a=np.zeros((h//16,w//16),np.uint8);rgb=np.zeros((*a.shape,3),np.uint8)
    return [('constant_color_placeholder',cc.c.jxl_encode(rgb,work/'dummy_color',0.,True)),('constant_numeric_placeholder',cc.f.fixed_group(rgb,work/'dummy_numeric',(1,1,1))),('constant_aux_placeholder',cc.f.fixed_scalar(a,1,work/'dummy_aux')[0])]
def pack(w,h,inner,base):
    b=H.pack(MAGIC,w,h,F);led={}
    for k,v in base:b=cc.partpack(b,k,led,v)
    b=cc.partpack(b,'actual_effective_mean_wavelet',led,inner);b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
    return b,dict(section_B=led,header_crc_B=len(b)-sum(led.values()),actual_bytes=len(b))
class Decoder:
    def __init__(self,b,work):
        assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack_from('<I',b,len(b)-4)[0]
        m,self.w,self.h,f=H.unpack_from(b);assert (m,f)==(MAGIC,F)
        off=H.size;ps=[]
        for _ in range(4):
            n,=struct.unpack_from('<I',b,off);off+=4;ps.append(b[off:off+n]);off+=n
        assert off==len(b)-4
        outer=work/'outer_base';outer.mkdir(exist_ok=True);iw=work/'inner';iw.mkdir(exist_ok=True)
        self.base=cc.decode_base(ps[:3],self.w,self.h,outer)
        self.inner=cc.Decoder(ps[3],iw);assert (self.inner.w,self.inner.h,self.inner.height)==(self.w//F,self.h//F,0)
        self.actual_B=len(b);self.outer_B=len(b)-len(ps[3])
    def decode(self,rect=None):
        d=self.inner;x,y,X,Y=rect or (0,0,self.w,self.h);d.read.clear()
        xx=(np.arange(x,X,dtype=np.float64)+.5)/F-.5;yy=(np.arange(y,Y,dtype=np.float64)+.5)/F-.5
        ox=int(np.floor(xx[0]));oy=int(np.floor(yy[0]));ex=int(np.floor(xx[-1]))+2;ey=int(np.floor(yy[-1]))+2
        nx,ny=d.normal((ox,oy,ex,ey));nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));v=np.stack([nx,ny,nz],axis=-1)
        v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
        b=np.meshgrid((xx-ox).astype(np.float32),(yy-oy).astype(np.float32));nv=cv2.remap(v,*b,cv2.INTER_LINEAR)
        nv/=np.maximum(np.sqrt((nv*nv).sum(2)),1e-8)[:,:,None]
        lo=cc.corr.grid_sample(self.base,(x,y,X,Y),self.w,self.h);out=np.empty((Y-y,X-x,9),np.uint8)
        out[:,:,:3]=lo[:,:,:3];out[:,:,3:5]=cc.c.rgb8(nv[:,:,:2]*.5+.5);out[:,:,5:]=lo[:,:,3:]
        return out,dict(actual_full_input_B=self.actual_B,logical_selected_B=self.outer_B+d.base_and_index_read+sum(d.directory[k][1] for k in d.read),actual_effective_wavelet_tiles=len(d.read),actual_native_output_B=out.nbytes)
def run(mi,cap):
    w=W/f'mat{mi}';r=R/f'mat{mi}';w.mkdir(exist_ok=True);r.mkdir(exist_ok=True)
    obs=SRC/f'mat{mi}/actual_effective_observation_u8.npy';proof=json.loads((SR/f'mat{mi}/actual_observation_argument.json').read_text('utf8'))
    assert sha(obs)==proof['actual_observation_grid_sha']
    q=np.load(obs);eh,ew=q.shape[:2];h,n=eh*F,ew*F
    sx,sy,_=audit.slope(dict(nx=q[:,:,0].astype(np.float32)/127.5-1,ny=q[:,:,1].astype(np.float32)/127.5-1));del q
    means=(float(sx.mean()),float(sy.mean()));fields=cc.bands(sx-means[0])+cc.bands(sy-means[1]);del sx,sy
    base=mr.base_parts((cc.W/f'mat{mi}/relief/actual.oegrlf').read_bytes());constant=placeholder(ew,eh,w)
    overhead=H.size+4+4*4+sum(len(p) for k,p in base);room=cap-overhead
    assert room>0
    best,attempts=cc.fit(fields,False,ew,eh,means,constant,room,w);del fields;gc.collect()
    if best is None:write_json(r/'summary.json',dict(status='NO_ACTUAL_EFFECTIVE_MEAN_PACKET',actual_rate_attempts=attempts));return
    inner,stat=best;blob,led=pack(n,h,inner,base);assert len(blob)<=cap
    f=w/'actual.oegvmw';f.write_bytes(blob);dd=w/'decode';dd.mkdir(exist_ok=True);t=time.monotonic();out,full=Decoder(f.read_bytes(),dd).decode();full['seconds']=time.monotonic()-t
    np.save(w/'reconstructed_u8.npy',out);loc=[]
    for x,y in ((n//2-137,h//2-121),(n//4-125,h//4-117),(0,0)):
        t=time.monotonic();a,row=Decoder(f.read_bytes(),dd).decode((x,y,x+288,y+288));diff=np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.monotonic()-t,max_code_delta=int(diff.max()),different_codes=int(np.count_nonzero(diff)));assert diff.max()<=1 and np.count_nonzero(diff)<16,row
        loc.append(row)
    bas=np.load(cc.W/f'mat{mi}/relief/reconstructed_u8.npy',mmap_mode='r')
    assert np.array_equal(out[:,:,:3],bas[:,:,:3]) and np.array_equal(out[:,:,5:],bas[:,:,5:])
    _,_,src=canonical_source(mi);vis=save_ab(src,cc.c.to_maps(out),r)
    led.update(actual_packet_sha=sha(f),native_bpp=len(blob)*8/(h*n),actual_budget=cap,inner_ledger=stat,actual_paid_placeholder_B=sum(len(v)+4 for k,v in constant),actual_outer_original_base_paid=True)
    write_json(r/'summary.json',dict(status='ACTUAL_EFFECTIVE_MEAN_SOURCE_MATERIAL_NOT_CERTIFIED',material=mi,native_wh=[n,h],actual_effective_wh=[ew,eh],actual_source_observation_sha=sha(obs),ledger=led,actual_rate_attempts=attempts,full=full,local=loc,actual_original_seven_fields_exact=True,native_ab=vis))
    print('C32C_ACTUAL',mi,led,loc,flush=True)
if __name__=='__main__':
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    now=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','df44a5e:'+audit.DOC],cwd=cc.ROOT);assert (cc.ROOT/audit.DOC).read_bytes().startswith(now);(R/'preregistered_protocol.md').write_bytes(now)
    for mi in map(int,sys.argv[1:]):run(mi,IDS[mi])
