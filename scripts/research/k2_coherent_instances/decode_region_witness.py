"""Source-free localized 288x288 semantic-sprite decode and full-output self-consistency.
Read actual 96KB packet; decode only overlapping bounded neighbor pages, no full native field.
No source image/alpha or encoder-side SAM state imported.
"""
from pathlib import Path
import math,struct,zlib,sys,hashlib,json,time
import cv2,numpy as np
from scipy.stats import qmc
from sprite_codec import ROOT,W,R,N,PAGE,DENS,PHYS,PW,PH,K,SEED,MAGIC,HEAD,REC,ZD,rgb8,sha,write_json,restrict_cpu
from PIL import Image
restrict_cpu();cv2.setNumThreads(2)

def deserialize(b):
 body=b[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',b[-4:])[0]
 magic,n,page,dens,phys,pw,ph,k,seed=struct.unpack_from(HEAD,body);assert magic==MAGIC and (n,page,dens,phys,pw,ph,k)==(N,PAGE,DENS,PHYS,PW,PH,K)
 off=struct.calcsize(HEAD);meta=[]
 for i in range(k):meta.append(struct.unpack_from(REC,body,off));off+=struct.calcsize(REC)
 fs=[]
 for shape in [(dens,dens),(phys,phys,9),(dens*2,dens*2),(k,ph,pw,10)]:
  ln=struct.unpack_from('<I',body,off)[0];off+=4;a=ZD.decompress(body[off:off+ln]);off+=ln;assert len(a)==math.prod(shape);fs.append(np.frombuffer(a,np.uint8).reshape(shape))
 assert off==len(body);return meta,seed,fs

def resize_roi(field,x0,y0,x1,y1):
 # Align to exact rational global scale, then add one aligned block of source halo.
 d=field.shape[0];step=N//math.gcd(N,d)
 left=max(0,(x0//step-1)*step);top=max(0,(y0//step-1)*step);right=min(N,((x1+step-1)//step+1)*step);bottom=min(N,((y1+step-1)//step+1)*step)
 tile=field[top*d//N:bottom*d//N,left*d//N:right*d//N]
 up=cv2.resize(tile,(right-left,bottom-top),interpolation=cv2.INTER_LINEAR)
 return up[y0-top:y1-top,x0-left:x1-left].copy()

def decode_region(b,x0,y0,sz):
 t=time.perf_counter();meta,seed,fs=deserialize(b);den,mean,stem,pro=fs;X=x0+sz;Y=y0+sz
 maxrad=int(math.ceil(max((w+h)/8*.5*1.22 for w,h,_ in meta)))+2
 tx0=max(0,(x0-maxrad)//PAGE);ty0=max(0,(y0-maxrad)//PAGE);tx1=min(N//PAGE,(X+maxrad+PAGE-1)//PAGE);ty1=min(N//PAGE,(Y+maxrad+PAGE-1)//PAGE)
 lx=min(x0,tx0*PAGE);ly=min(y0,ty0*PAGE);rx=max(X,tx1*PAGE);ry=max(Y,ty1*PAGE)
 den_roi=resize_roi(den,lx,ly,rx,ry);stem_roi=resize_roi(stem,x0,y0,X,Y);out=np.zeros((sz,sz,10),np.uint8);out[:,:,:9]=resize_roi(mean,x0,y0,X,Y);out[:,:,9]=np.where((den_roi[y0-ly:Y-ly,x0-lx:X-lx]>=228)|(stem_roi>=30),255,0).astype(np.uint8)
 probs=np.array([p[2] for p in meta],np.float64);probs/=probs.sum();glob=np.sum(np.array([p[:,:,:3][p[:,:,9]>=128].mean(axis=0) for p in pro])*probs[:,None],axis=0);used=0;considered=0
 for ty in range(ty0,ty1):
  for tx in range(tx0,tx1):
   pgseed=seed+ty*(N//PAGE)+tx;rng=np.random.default_rng(pgseed);sampler=qmc.PoissonDisk(d=2,radius=15.0/PAGE,rng=np.random.default_rng(pgseed),ncandidates=20);pts=sampler.random(200)*PAGE+np.array([tx*PAGE,ty*PAGE]);considered+=len(pts)
   for x,y in pts:
    ix,iy=min(N-1,int(x)),min(N-1,int(y));density=float(den_roi[iy-ly,ix-lx])/255
    if density<.035 or rng.random()>min(1.,-math.log(max(.01,1-density))/2.3):continue
    idx=int(rng.choice(K,p=probs));w,h,_=meta[idx];size=float(rng.uniform(.78,1.22));w=w/8*size;h=h/8*size;theta=float(rng.uniform(-math.pi,math.pi));u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
    rad=int(math.ceil((w+h)*.5))+2;bx=max(0,int(x)-rad);ex=min(N,int(x)+rad+1);by=max(0,int(y)-rad);ey=min(N,int(y)+rad+1);a,bx1,c,dy1=max(x0,bx),min(X,ex),max(y0,by),min(Y,ey)
    if a>=bx1 or c>=dy1:continue
    A=np.column_stack([u*w/(PW-1),v*h/(PH-1),np.array([x-bx,y-by])-u*w*.5-v*h*.5]);p=cv2.warpAffine(pro[idx],A,(ex-bx,ey-by),flags=cv2.INTER_LINEAR)[c-by:dy1-by,a-bx:bx1-bx].copy()
    sel=(p[:,:,9]>=128)&(den_roi[c-ly:dy1-ly,a-lx:bx1-lx]>=7)
    if not sel.any():continue
    nx=p[:,:,3].astype(np.float32)/127.5-1;iyv=-(p[:,:,4].astype(np.float32)/127.5-1);p[:,:,3]=rgb8(.5+.5*(u[0]*nx+v[0]*iyv));p[:,:,4]=rgb8(.5-.5*(u[1]*nx+v[1]*iyv));local=mean[min(PHYS-1,int(y*PHYS/N)),min(PHYS-1,int(x*PHYS/N)),:3].astype(np.float32);p[:,:,:3]=np.rint(np.clip(p[:,:,:3].astype(np.float32)+.75*(local-glob),0,255)).astype(np.uint8);p[:,:,9]=255;out[c-y0:dy1-y0,a-x0:bx1-x0][sel]=p[sel];used+=1
 return out,dict(crop=[x0,y0,sz,sz],read_packet_bytes=sum([struct.calcsize(HEAD),len(meta)*struct.calcsize(REC)])+len(b)-struct.calcsize(HEAD)-len(meta)*struct.calcsize(REC),decompressed_fields_prototypes_bytes=sum(x.nbytes for x in fs),density_window_shape=list(den_roi.shape),density_window_bytes=den_roi.nbytes,output_bytes=out.nbytes,neighbor_pages=(tx1-tx0)*(ty1-ty0),neighbor_page_rect=[tx0,ty0,tx1,ty1],candidate_count=considered,contributing_placements=used,charged_metadata_reach_native_px=maxrad,elapsed_s=time.perf_counter()-t,scope='Whole compressed payload read; no native full image or source; local field upsample uses rational alignment. CPU bounded dependency demonstrator, no runtime/GPU certificate.')

def main():
 f=W/'mat207_semantic_sprite_v1.oegsprite';rec,info=decode_region(f.read_bytes(),2544,1264,288);full=np.load(W/'mat207_decoded_9plus_alpha.npy',mmap_mode='r')[1264:1552,2544:2832]
 delta=np.abs(rec.astype(np.int16)-full.astype(np.int16));info.update(packet_sha256=sha(f),self_consistency_exact=bool(np.array_equal(rec,full)),max_channel_code_delta=int(delta.max()),different_scalar_fraction=float((delta>0).mean()),max_alpha_delta=int(delta[:,:,9].max()),alpha_mismatch_pixels=int((delta[:,:,9]>0).sum()),local_hash=hashlib.sha256(rec.tobytes()).hexdigest(),full_crop_hash=hashlib.sha256(full.tobytes()).hexdigest())
 write_json(R/'local_decode_witness.json',info);print(info,flush=True)
if __name__=='__main__':main()