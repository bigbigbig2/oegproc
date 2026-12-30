"""Paid glyph-support opacity law. Native source MASK cutoff 128. No source reads.
The same bounded two-pixel periodic morphology and 8x8 conditional opacity means
are reconstructed from paid exact shape, paid edge, paid means and paid repairs.
Uses mature libtiff CCITT Group4, OpenCV morphology and Zstandard.
Whole glyph slot M0 CPU research only, not macro GPU or production ABI.
"""
import io,struct,zlib,hashlib
import numpy as np,cv2,zstandard as zstd
from PIL import Image
H=struct.Struct('<8sHHBBH');ENTRY=struct.Struct('<II');CRC=struct.Struct('<I');MAG=b'OEGGLY01';BLOCK=8;RADIUS=2;STREAMS=5

def require(c,msg):
 if not c:raise ValueError(msg)
def edge(m):
 p=np.pad(m.astype('u1'),RADIUS,mode='wrap');k=np.ones((2*RADIUS+1,)*2,'u1')
 hi=cv2.dilate(p,k);lo=cv2.erode(p,k)
 return (hi!=lo)[RADIUS:-RADIUS,RADIUS:-RADIUS]
def blocks(a):
 h,w=a.shape;return a.reshape(h//BLOCK,BLOCK,w//BLOCK,BLOCK).transpose(0,2,1,3)
def unblocks(a):
 h,w,_,_=a.shape;return a.transpose(0,2,1,3).reshape(h*BLOCK,w*BLOCK)
def unpack_packet(data):
 require(len(data)>=H.size+STREAMS*ENTRY.size+CRC.size,'truncated')
 mg,w,h,bl,rad,n=H.unpack_from(data);require((mg,bl,rad,n)==(MAG,BLOCK,RADIUS,STREAMS) and 0<w<=4096 and 0<h<=4096 and w%BLOCK==h%BLOCK==0,'header')
 start=H.size+STREAMS*ENTRY.size+CRC.size;require(zlib.crc32(data[:start-4])==CRC.unpack_from(data,start-4)[0],'header CRC');parts=[];p=start
 for size,c in ENTRY.iter_unpack(data[H.size:start-4]):
  require(size>0 and p+size<=len(data),'stream extent');v=data[p:p+size];require(zlib.crc32(v)==c,'stream CRC');parts.append(v);p+=size
 require(p==len(data),'trailing data');return h,w,parts

def pack_packet(h,w,parts):
 require(len(parts)==STREAMS,'count');hd=H.pack(MAG,w,h,BLOCK,RADIUS,len(parts));ix=b''.join(ENTRY.pack(len(p),zlib.crc32(p)) for p in parts);return hd+ix+CRC.pack(zlib.crc32(hd+ix))+b''.join(parts)
def decompress(b,n):
 if n==0:require(zstd.ZstdDecompressor().decompress(b,max_output_size=0)==b'','empty');return b''
 x=zstd.ZstdDecompressor().decompress(b,max_output_size=n,allow_extra_data=False);require(len(x)==n,'field extent');return x

def predict(m,e,means,edgev):
 b=np.where(blocks(m),means[...,1,None,None],means[...,0,None,None]);v=unblocks(b).copy();v[e]=edgev
 require(np.array_equal(v>=128,m),'cutoff differs');return v

def decode(data):
 h,w,p=unpack_packet(data)
 with Image.open(io.BytesIO(p[0])) as im:
  require(im.size==(w,h) and im.mode=='1' and im.tag_v2.get(259)==4,'not Group4');m=np.asarray(im).copy()
 e=edge(m);ev=np.frombuffer(decompress(p[1],int(e.sum())),np.uint8);means=np.frombuffer(decompress(p[2],h*w//(BLOCK*BLOCK)*2),np.uint8).reshape(h//BLOCK,w//BLOCK,2)
 v=predict(m,e,means,ev);n=h*w//(BLOCK*BLOCK);flags=np.unpackbits(np.frombuffer(decompress(p[3],(n+7)//8),np.uint8),bitorder='little')[:n].reshape(h//BLOCK,w//BLOCK).astype(bool)
 b=blocks(v).copy();r=np.frombuffer(decompress(p[4],int(flags.sum())*BLOCK*BLOCK),np.uint8).reshape(-1,BLOCK,BLOCK);b[flags]=r;v=unblocks(b)
 require(np.array_equal(v>=128,m),'repair cutoff differs');return v
