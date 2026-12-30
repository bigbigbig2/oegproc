"""Cold M0 research replay of exact adaptive scene route families.
No source datasets/native caches/catalog. Only SHA-approved immutable paid
functions/classes, same original physical conversion and codec runtime.
"""
from __future__ import annotations
import hashlib, io, json, math, struct, sys, time, types, zlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, features, Jpeg2KImagePlugin
import zstandard as zstd
from bundle import Bundle, require
from basis_replay import BasisReplay, selected, sha_file

SCENE_SHA='2473862b3a1625edc7db308a69e3c2ed1f671de940c5dbcc289910af5c3dd86e'
SCENE_B=9074724
BUX='0cbb4dfcc254ecb7a933a42ca30a7b649c973ec6d33fd6a555f8e54ef5ce0292'
TRANSFER='46ef52f7cd653da13e8ff6b05a62635fa9b9e4f9eb57f4f4d72f451919884bdc'
ORN='e5ac420ea097b22c94fb4af4fef3d7b3131a135ab129e1d981066aedb968569b'
WOOD='186efcc4d4098b062736fc713ce3dea4891b3c51131eb6c3d96dfb006ea2aa0e'
FAMILIES={
 'native_full_field_tile_mask_guarded_source':('buxus','private_full_group_guarded_background_packet',207,'reference_source.py',BUX),
 'actual_adaptive_alpha_transfer.py:Packet(path).page(mi,x,y)':('transfer','private_full_group_packet',None,'reference_transfer.py',TRANSFER),
 'actual_adaptive_ornament_raw.py:Packet(path).page(mi,x,y)':('ornament','private_full_raw_physical_group_packet',8,'reference_ornament.py',ORN),
 'actual_adaptive_group46_raw_alias.py:Packet(path).page(mi,x,y)':('wood','private_full_unique_source_group_packet',46,'reference_group46.py',WOOD),
}

def namespace():
 return dict(np=np,io=io,struct=struct,zlib=zlib,json=json,Path=Path,Image=Image,zstd=zstd,math=math,cv2=cv2)

def role(c,name,expected=None):
 require(name in c and (expected is None or c[name]['sha256']==expected), f'Missing/unapproved literal role {name}')
 return c[name]['sha256']

class LegacyAdaptive:
 def __init__(self,b,lerc_path):
  require(b.size==SCENE_B and sha_file(b.path)==SCENE_SHA,'Untrusted fixed scene; no native codec called')
  self.bundle=b;self.phys=BasisReplay(b,lerc_path,SCENE_SHA);self.runtime=self.phys.runtime
  self.code_used=set(self.phys.code_used)
 def load(self,mi,work):
  b=self.bundle;q=b.routes[mi];require(q['decoder'] in FAMILIES,'Unapproved decoder family')
  name,pr,group,ref,sha=FAMILIES[q['decoder']];c=b.components(mi);role(c,ref,sha);g=q['groups'][0];require(group is None or g==group,'Invalid closed group')
  bns=namespace();selected(b,BUX,{BUX},{'W','T','M0','HALO','N','MI','NT','NE','F','H','E','CRC','MAG','cod_info','decode_field','decode_mask'}|({'Packet'} if name=='buxus' else set()),bns);self.code_used.add(BUX)
  if name=='buxus':ns=bns
  elif name=='transfer':
   role(c,'reference_buxus.py',BUX);ns=namespace();ns.update({k:bns[k] for k in ('cod_info','decode_field','decode_mask')});selected(b,TRANSFER,{TRANSFER},{'W','T','NT','M0','HALO','N','H','E','CRC','MAG','ZZ','d_gray','rough_unpack','dec_exact','Packet'},ns);self.code_used.add(TRANSFER)
  elif name=='ornament':
   role(c,'reference_buxus.py',BUX);ns=namespace();ns.update(cod_info=bns['cod_info'],original=types.SimpleNamespace(**{'_eval_bistro_crop_maps':self.phys.physical['_eval_bistro_crop_maps']}));selected(b,ORN,{ORN},{'W','T','NT','M0','HALO','N','GROUP','F','CODES','H','E','CRC','MAG','ZZ','gloss_decode','field_decode','u8','canon','Packet'},ns);self.code_used.add(ORN)
  else:
   role(c,'reference_dependency_0',BUX);role(c,'reference_dependency_1',ORN);role(c,'reference_dependency_2',TRANSFER)
   tn=namespace();tn.update(cod_info=bns['cod_info']);selected(b,TRANSFER,{TRANSFER},{'T','d_gray'},tn)
   on=namespace();selected(b,ORN,{ORN},{'u8'},on)
   ns=namespace();ns.update(cod_info=bns['cod_info'],d_gray=tn['d_gray'],u8=on['u8'],original=types.SimpleNamespace(**{'_eval_bistro_crop_maps':self.phys.physical['_eval_bistro_crop_maps']}));selected(b,WOOD,{WOOD},{'W','T','NT','M0','HALO','N','GROUP','IDS','SLOTS','FIELDS','H','E','CRC','MAG','ZZ','fields_for','raw_canon','decode_part','Packet'},ns);self.code_used.update((TRANSFER,ORN,WOOD))
  data=b.blob(role(c,pr));path=Path(work)/f'packet_{g}.bin';require(not path.exists(),'Packet scratch already exists')
  with path.open('xb') as f:f.write(data)
  pkt=ns['Packet'](path)
  # Trusted exact packet SHA and complete original tile CRCs before any native codec call.
  with path.open('rb') as f:
   for off,n,crc in pkt.dir:
    require(n<=8<<20,'Legacy tile body extent')
    f.seek(off);part=f.read(n);require(len(part)==n and zlib.crc32(part)==crc,'Legacy tile body CRC')
  checks=0
  neg=Path(work)/f'negative_{g}.bin'
  for malformed in (data[:max(1,len(data)//2)],bytes([data[0]^1])+data[1:]):
   neg.write_bytes(malformed)
   try:ns['Packet'](neg)
   except (ValueError,struct.error,IndexError,UnicodeError):checks+=1
   else:raise ValueError('Malformed legacy packet accepted')
  require(checks==2,'Legacy packet negative controls')
  return name,ns,pkt,c[pr],checks
 def native_hash(self,mi,work):
  t=time.perf_counter();name,ns,pkt,ref,neg=self.load(mi,work);W,T=ns['W'],ns['T'];require(W==self.phys.md[mi]['display_hw_svbrdf'][0] and [W,W]==self.phys.md[mi]['display_hw_svbrdf'],'Paid native shape mismatch')
  pth=pkt.path;HH=hashlib.sha256();first=None
  with pth.open('rb') as f:
   for ty in range(W//T):
    strip=np.empty((T,W,9),np.uint8)
    for tx in range(W//T):
     v=pkt.tile(f,mi,tx,ty)[0] if name=='wood' else pkt.tile(f,tx,ty)[0]
     require(v.shape==(T,T,9) and v.dtype==np.uint8,'Legacy decoded tile shape')
     if ty==tx==0:first=v[:256,:256].copy()
     strip[:,tx*T:(tx+1)*T]=v
    HH.update(strip.tobytes())
  def page():return pkt.page(0,0) if name=='buxus' else pkt.page(mi,0,0)
  a,stats=page();b,_=page();require(a.shape==(288,288,9) and np.array_equal(a,b) and np.array_equal(a[16:272,16:272],first),'Legacy independent page repeat/native overlap')
  q=self.bundle.routes[mi];return dict(status='ACTUAL_COLD_LEGACY_UINT8_NATIVE_HASH',material=mi,recipe=q['id'],decoder=q['decoder'],native_shape=[W,W,9],native_code_sha256=HH.hexdigest(),packet_B=ref['B'],packet_SHA=ref['sha256'],actual_body_crc_count=len(pkt.dir),actual_negative_controls=neg,actual_page_SHA=hashlib.sha256(a.tobytes()).hexdigest(),actual_page_repeat_max=0,actual_page_vs_native_interior_max=0,actual_page_stats=stats,actual_decode_seconds=time.perf_counter()-t,scope='Cold source-free actual M0 native tile digest and repeated bounded original page; no visual/Mip/BC/product claim.')
