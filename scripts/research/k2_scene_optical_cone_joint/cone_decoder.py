"""Source-specialized photometric cone transform decoder, independent of source.
Full native 9 fields: RGB sRGB, signed XY, AO, Rough, Metal, Aux.
Actual mature Pillow/OpenJPEG (13.0.0/2.5.4); MCT disabled. This is an
experimental CPU representation, not production ABI/GPU/BC certification.
All material-specific ranges/k/modes/tiles/offsets/CRC paid in packet.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, struct, zlib
from pathlib import Path
import numpy as np
from PIL import Image, features
HEADER=struct.Struct('<8sBIIHHf18f'); ENT=struct.Struct('<QII'); MAGIC=b'OEGOCN01'
WEIGHTS=np.array([.2126,.7152,.0722],np.float32)
GROUPS=(slice(0,3),slice(3,6),slice(6,9))

def check(ok,msg):
 if not ok:raise ValueError(msg)
def sha(x):return hashlib.sha256(x).hexdigest()
def srgb(x):
 x=np.clip(x,0,1);return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055).astype(np.float32)
def cod_info(b):
 check(b[:2]==b'\xff\x4f','not J2K');off=2;cod=None
 while off+4<=len(b):
  m=b[off:off+2]
  if m==b'\xff\x90':break
  check(m[0]==255,'J2K marker');n=struct.unpack_from('>H',b,off+2)[0];check(n>=2 and off+2+n<=len(b),'J2K segment boundary')
  if m==b'\xff\x52':
   check(n>=12,'short COD');cod=dict(mct=b[off+8],transform=b[off+13]);check(cod['mct']==0 and cod['transform'] in (0,1),'unexpected MCT/DWT')
  off+=2+n
 check(cod is not None,'missing COD');return cod

def from_fields(f,mode,k):
 u=np.asarray(f,np.float32);out=np.empty_like(u)
 if mode==0:y=u[...,0];nx=u[...,1];ny=u[...,2]
 else:
  vec=u[...,:3];rho=np.sqrt(np.sum(vec*vec,axis=-1,dtype=np.float32));y=rho-k;den=np.maximum(rho,1e-12);nx=np.where(rho>1e-12,vec[...,0]/den,0);ny=np.where(rho>1e-12,vec[...,1]/den,0)
 x=np.maximum(1,np.sqrt(nx*nx+ny*ny));out[...,3]=nx/x;out[...,4]=ny/x
 # affine source chroma uses R-Y and B-Y; inverse linear luminance exactly.
 r=y+u[...,3];b=y+u[...,4];g=(y-WEIGHTS[0]*r-WEIGHTS[2]*b)/WEIGHTS[1]
 out[...,0]=srgb(r);out[...,1]=srgb(g);out[...,2]=srgb(b)
 out[...,5:]=np.clip(u[...,5:],0,1)
 return out

class Decoder:
 def __init__(self,data):
  self.data=data;check(len(data)>=HEADER.size,'short header')
  magic,mode,w,h,T,ng,k,*params=HEADER.unpack_from(data);check(magic==MAGIC and mode in (0,1) and 1<=w<=32768 and 1<=h<=32768 and T==512 and ng==3 and math.isfinite(k) and k>0,'header');self.w=w;self.h=h;self.T=T;self.mode=mode;self.k=k;self.ranges=np.asarray(params,np.float32).reshape(9,2);check(np.isfinite(self.ranges).all() and np.all(self.ranges[:,1]>=self.ranges[:,0]),'ranges');self.cols=math.ceil(w/T);self.rows=math.ceil(h/T);n=self.cols*self.rows*3;self.off=HEADER.size+n*ENT.size;check(self.off<=len(data),'directory');self.ents=[ENT.unpack_from(data,HEADER.size+i*ENT.size) for i in range(n)]
  p=0
  for o,size,crc in self.ents:check(o==p and o+size<=len(data)-self.off and (size>0 or crc==0),'directory bounds');p+=size
  check(self.off+p==len(data),'trailing payload');self.read=set()
 def tile(self,tx,ty):
  check(0<=tx<self.cols and 0<=ty<self.rows,'tile bounds');h=min(self.T,self.h-ty*self.T);w=min(self.T,self.w-tx*self.T);f=np.empty((h,w,9),np.float32);idx=(ty*self.cols+tx)*3
  for gi,gs in enumerate(GROUPS):
   r=self.ranges[gs];active=np.flatnonzero(r[:,1]>r[:,0]);o,n,c=self.ents[idx+gi];a=f[...,gs];a[...]=r[:,0]
   check((len(active)>0)==(n>0),'constant field payload mismatch')
   if n:
    b=self.data[self.off+o:self.off+o+n];check((zlib.crc32(b)&0xffffffff)==c,'payload CRC mismatch');ci=cod_info(b);check(ci['transform']==0,'expected irreversible OpenJPEG');
    with Image.open(io.BytesIO(b)) as im:
     expected={1:'L',2:'LA',3:'RGB'}[len(active)];check(im.mode==expected and im.size==(w,h),'J2K decoded mode/size');q=np.asarray(im).copy()
    if len(active)==1:q=q[...,None]
    check(q.dtype==np.uint8 and q.shape==(h,w,len(active)),'decoded components')
    a[...,active]=r[active,0]+(r[active,1]-r[active,0])*(q.astype(np.float32)*np.float32(1/255));self.read.add(idx+gi)
  out=from_fields(f,self.mode,self.k);check(out.shape==(h,w,9) and np.isfinite(out).all(),'all nine fields');return out
 def rectangle(self,x,y,W,H):
  self.read.clear();xx=np.arange(x,x+W)%self.w;yy=np.arange(y,y+H)%self.h;out=np.empty((H,W,9),np.float32)
  for ty in np.unique(yy//self.T):
   iy=np.flatnonzero(yy//self.T==ty)
   for tx in np.unique(xx//self.T):
    ix=np.flatnonzero(xx//self.T==tx);q=self.tile(int(tx),int(ty));out[np.ix_(iy,ix)]=q[np.ix_(yy[iy]%self.T,xx[ix]%self.T)]
  read_B=self.off+sum(self.ents[j][1] for j in self.read)
  return out,dict(tile_stream_count=len(self.read),actual_read_B=read_B)

def cold(path,out):
 data=Path(path).read_bytes();d=Decoder(data);dest=Path(out);n=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float32,shape=(d.h,d.w,9));hh=hashlib.sha256()
 for ty in range(d.rows):
  for tx in range(d.cols):
   a=d.tile(tx,ty);y=ty*d.T;x=tx*d.T;n[y:y+a.shape[0],x:x+a.shape[1]]=a
 n.flush()
 for y in range(0,d.h,64):hh.update(n[y:y+64].tobytes())
 rows=[]
 for x,y in [(-16,-16),(d.T-128,d.T-128),(d.w-140,d.h-135)]:
  a,row=d.rectangle(x,y,288,288);b=np.asarray(n[np.ix_(np.arange(y,y+288)%d.h,np.arange(x,x+288)%d.w)]);check(np.array_equal(a,b),'local/Halo not identical');row.update(origin=[x,y],native_float_SHA=sha(a.tobytes()),different_values=0);rows.append(row)
 # CRC failure negative test in optimized interpreter, no writes to original packet.
 corrupt=bytearray(data); j=next((j for j,(_,size,_) in enumerate(d.ents) if size),None);check(j is not None,'missing physical stream');o,size,_=d.ents[j];corrupt[d.off+o+size//2]^=1;ty,tx=divmod(j//3,d.cols);rejected=False
 try:Decoder(corrupt).tile(tx,ty)
 except ValueError:rejected=True
 check(rejected,'corrupt payload not rejected')
 return dict(packet_B=len(data),packet_SHA=sha(data),full_native_float_SHA=hh.hexdigest(),native_shape=[d.h,d.w,9],native_f32_npy=str(dest),native_npy_SHA=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest(),source_reads=0,local=rows,corrupted_payload_rejected=True,pillow=Image.__version__,openjpeg=features.version('jpg_2000'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('packet',type=Path);p.add_argument('out',type=Path);a=p.parse_args();print(json.dumps(cold(a.packet,a.out),indent=2))
