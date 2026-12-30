"""Source-free two original author RGB slot outputs from three paid linear color factors.
Uses exact existing original TiledSlot 512 restart codec and original SG2MR receiver.
"""
from pathlib import Path
import struct,zlib
import numpy as np
from tiled_slot import TiledSlot
from basis_decoder import ns
M=struct.Struct('<8sHHHH')
MAGIC=b'OEGCLR01'
def matrix_bytes(mu,basis,lo,hi):
 a=np.concatenate([np.asarray(mu).ravel(),np.asarray(basis).ravel(),np.asarray(lo).ravel(),np.asarray(hi).ravel()]).astype('<f4')
 assert len(a)==30 and np.isfinite(a).all()
 z=M.pack(MAGIC,3,13,89,65534)+a.tobytes();return z+struct.pack('<I',zlib.crc32(z))
class Shared:
 def __init__(self,layer_path,matrix_path):
  p=Path(matrix_path).read_bytes();assert len(p)==M.size+30*4+4 and zlib.crc32(p[:-4])==struct.unpack('<I',p[-4:])[0]
  mg,k,i,j,latent=M.unpack_from(p);assert (mg,k,i,j,latent)==(MAGIC,3,13,89,65534)
  z=np.frombuffer(p,dtype='<f4',count=30,offset=M.size);self.mu=z[:6];self.basis=z[6:24].reshape(6,3);self.lo=z[24:27];self.hi=z[27:30];assert np.isfinite(z).all() and np.all(self.lo<self.hi)
  self.slot=TiledSlot(layer_path);assert self.slot.im==latent and self.slot.live==7 and self.slot.w==self.slot.h==4096
  self.matrix_B=len(p)
 def rgb(self,z,im):
  assert im in (13,89);i=0 if im==13 else 3
  v=np.stack([z[j] for j in range(3)],-1).astype('f4')/255.
  v=v*(self.hi-self.lo)+self.lo
  # Fixed per-pixel ordered contraction to preserve actual independent page/full exactness.
  a=self.mu[i:i+3]+v[...,0,None]*self.basis[i:i+3,0]+v[...,1,None]*self.basis[i:i+3,1]+v[...,2,None]*self.basis[i:i+3,2]
  a=np.rint(np.clip(ns['_linear_to_srgb'](np.clip(a,0,1)),0,1)*255).astype('u1')
  return {j:a[...,j] for j in range(3)}
class FactorSlot:
 def __init__(self,shared,im):
  assert im in (13,89);self.shared=shared;self.im=im;self.w=shared.slot.w;self.h=shared.slot.h;self.var=7;self.stats={}
 def window(self,x,y,w,h):
  z=self.shared.slot.window(x,y,w,h);a=self.shared.rgb(z,self.im)
  self.stats=dict(self.shared.slot.stats);self.stats['actual_color_matrix_B']=self.shared.matrix_B;self.stats['actual_cold_slot_read_B']+=self.shared.matrix_B
  self.stats['actual_output_source_field_B']=w*h*3
  self.stats['actual_explicit_factor_window_workspace_B']=w*h*(3+12+12+3)
  return a
 def full(self):return self.window(0,0,self.w,self.h)
