from __future__ import annotations
"""Actual sparse support atlas for the true closed ironwork pair, source-free replay."""
import os,sys,struct,zlib,json,math,time,hashlib,shutil,ctypes,argparse
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,cv2
from PIL import features
ROOT=Path(r'D:\oegproc'); WORK=ROOT/'artifacts/tmp_probes/k2_scene_mask_sparse_atlas_20261230'
OLD=ROOT/'artifacts/tmp_probes/k2_scene_adaptive_ironwork_20261229'
RAW=OLD/'source_transparent_direct'
sys.path[:0]=[str(RAW),str(OLD)]
from receiver import RawReceiver,Stream,unpackmeta,packmeta
from independent_ironwork_receiver import Bitonal,encode_j2k,decode_j2k,cod_info,sha,N
T=512;BLOCK=16;GUARD=6
MAG=b'OEGIRSA1';HEAD=struct.Struct('<8sHHHHI');ENTRY=struct.Struct('<III')
KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*GUARD+1,2*GUARD+1))
cv2.setNumThreads(2)
try:
 ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
except AttributeError: pass
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def shape_blocks(mask,tx,ty):
 x,y=tx*T,ty*T
 m=mask.cut((x-GUARD,y-GUARD,x+T+GUARD,y+T+GUARD)).astype('u1')
 m=cv2.dilate(m,KERNEL)[GUARD:-GUARD,GUARD:-GUARD]
 ij=np.argwhere(m.reshape(T//BLOCK,BLOCK,T//BLOCK,BLOCK).any((1,3)))
 return ij,m
def atlas_shape(n):
 if not n:return 0,0
 w=math.ceil(math.sqrt(n));return math.ceil(n/w)*BLOCK,w*BLOCK
def pack_atlas(tile,ij):
 h,w=atlas_shape(len(ij));out=np.full((h,w,2),128,np.uint8);cols=w//BLOCK
 for k,(iy,ix) in enumerate(ij):
  ay,ax=divmod(k,cols);out[ay*BLOCK:(ay+1)*BLOCK,ax*BLOCK:(ax+1)*BLOCK]=tile[iy*BLOCK:(iy+1)*BLOCK,ix*BLOCK:(ix+1)*BLOCK]
 return out
def unpack_atlas(a,ij):
 out=np.full((T,T,2),128,np.uint8);cols=a.shape[1]//BLOCK
 for k,(iy,ix) in enumerate(ij):
  ay,ax=divmod(k,cols);out[iy*BLOCK:(iy+1)*BLOCK,ix*BLOCK:(ix+1)*BLOCK]=a[ay*BLOCK:(ay+1)*BLOCK,ax*BLOCK:(ax+1)*BLOCK]
 return out
class SparseStream(Stream):
 def __init__(self,path,mask_path):
  self.p=Path(path);self.role='N';self.mask=Bitonal(mask_path);self.stats=[];self.maskstats=[]
  with self.p.open('rb') as f:
   h=f.read(HEAD.size);assert HEAD.unpack(h)==(MAG,N,N,T,BLOCK,64);ix=f.read(64*ENTRY.size);assert struct.unpack('<I',f.read(4))[0]==zlib.crc32(h+ix)
  self.index_B=HEAD.size+len(ix)+4;self.rows=list(ENTRY.iter_unpack(ix));off=self.index_B
  for o,n,c in self.rows:assert o==off and n>=0;off+=n
  assert off==self.p.stat().st_size
 def cut(self,r):
  self.maskstats=[]
  return super().cut(r)
 def tile(self,x,y):
  k=y*8+x;o,n,c=self.rows[k];self.stats.append((k,n))
  ij,_=shape_blocks(self.mask,x,y);self.maskstats+=list(self.mask.stats)
  if not n:
   assert not len(ij);return np.full((T,T,2),128,np.uint8)
  h,w=atlas_shape(len(ij));assert len(ij)>0
  with self.p.open('rb') as f:f.seek(o);b=f.read(n)
  assert len(b)==n and zlib.crc32(b)==c and cod_info(b)=={'mct':0,'transform':0}
  return unpack_atlas(decode_j2k(b,h,w),ij)
class SparseReceiver(RawReceiver):
 def __init__(self,folder):
  self.folder=Path(folder);b=(self.folder/'group.oegirg').read_bytes();self.meta=unpackmeta(b);self.meta_B=len(b);self.mask=Bitonal(self.folder/'exact_mask.oegirbt')
  assert self.meta['normal_codec']=='OpenJPEG 2.5.4 MCT0 mask geometry compact block atlas' and self.meta['normal_support_block']==BLOCK and self.meta['normal_support_guard']==GUARD
  self.normal=SparseStream(self.folder/'normal.oegirsa',self.folder/'exact_mask.oegirbt');self.rough=Stream(self.folder/'rough.oegirs','R')
 def decode(self,r):
  out,st=super().decode(r)
  st['additional_normal_mask_reads']=self.normal.maskstats
  st['actual_payload_selected_B']+=sum(n for _,n in self.normal.maskstats)
  return out,st
def write_stream(p,parts):
 head=HEAD.pack(MAG,N,N,T,BLOCK,64);off=HEAD.size+64*ENTRY.size+4;ix=[]
 for q in parts:ix.append(ENTRY.pack(off,len(q),zlib.crc32(q)));off+=len(q)
 ix=b''.join(ix);p.write_bytes(head+ix+struct.pack('<I',zlib.crc32(head+ix))+b''.join(parts));assert p.stat().st_size==off
def encode():
 assert features.version('jpg_2000')=='2.5.4'
 WORK.mkdir(exist_ok=False)
 old=RAW/'paid_group';rr=json.loads((RAW/'actual_packet_receipt.json').read_text('utf8'))
 for name in ('exact_mask.oegirbt','group.oegirg','rough.oegirs'):assert sha(old/name)==rr['actual_files'][name]['SHA']
 p=ROOT/'artifacts/tmp_probes/k2_physical_semantic_regions_20261229/window_rod/source_native_u8.npy';assert sha(p)==rr['source_u8_SHA']
 s=np.load(p,mmap_mode='r');assert s.shape==(N,N,9) and s.dtype==np.uint8
 # Pre-register separate rate exposures and algorithm before encoding. No evaluator or score read.
 pr=dict(aliases=[15,40],source_slots=[79,81],native=[N,N],block=BLOCK,guard=GUARD,cap_B=[120000,240000],fixed_codecs='original OpenJPEG MCT0 irreversible; prior exact G4 mask/paid alpha profile/rough Zstd unchanged',source_SHA=sha(p),policy='per 512 tile deterministic eligibility from paid binary MASK, keep original native 16x16 blocks in raster block order, near-square atlas; weights by atlas sample count, same compression ratio across actual payloads, at most one actual byte-only correction; no source-only selection beyond fixed support; no evaluator fitted.')
 dump(WORK/'preregister.json',pr); print('PREREG',sha(WORK/'preregister.json'),flush=True)
 m=unpackmeta((old/'group.oegirg').read_bytes());m.update(normal_codec='OpenJPEG 2.5.4 MCT0 mask geometry compact block atlas',normal_support_block=BLOCK,normal_support_guard=GUARD)
 mask=Bitonal(old/'exact_mask.oegirbt');ar=[];nblocks=missing=missing_binary=visible=source_ghost=0;rows=[]
 for y in range(8):
  for x in range(8):
   ij,g=shape_blocks(mask,x,y);tile=s[y*T:(y+1)*T,x*T:(x+1)*T];a=tile[:,:,8];sel=np.zeros((T,T),bool)
   for iy,ix in ij:sel[iy*BLOCK:(iy+1)*BLOCK,ix*BLOCK:(ix+1)*BLOCK]=True
   visible+=int((a>0).sum());missing+=int(((a>0)&~sel).sum());missing_binary+=int(((a>=128)&~sel).sum());source_ghost+=int(a[~sel].sum());nblocks+=len(ij)
   q=tile[:,:,3:5].copy();# Native physical fields, no synthesis or interpolation in retained blocks.
   z=pack_atlas(q,ij) if len(ij) else np.empty((0,0,2),np.uint8);ar.append(z)
   rows.append(dict(tile=[x,y],blocks=len(ij),actual_atlas_native_samples=z.size//2,actual_unselected_nonzero_alpha=int(((a>0)&~sel).sum())))
 assert missing_binary==0
 print('PAID MASK SUPPORT',nblocks,visible,missing,missing_binary,source_ghost,flush=True)
 for cap in pr['cap_B']:
  D=WORK/f'cap{cap}';D.mkdir()
  for name in ('exact_mask.oegirbt','rough.oegirs'):shutil.copyfile(old/name,D/name)
  (D/'group.oegirg').write_bytes(packmeta(m));fixed=sum(f.stat().st_size for f in D.iterdir());target=cap-fixed-(HEAD.size+64*ENTRY.size+4)
  raw=sum(z.nbytes for z in ar);factor=1.;att=[]
  for attempt in range(2):
   ratio=max(1,raw/(target*factor));bb=[encode_j2k(z,ratio) if z.size else b'' for z in ar];actual=sum(map(len,bb));att.append(dict(ratio=ratio,payload_B=actual));print('ENCODE',cap,attempt,actual,ratio,flush=True)
   if actual<=target:break
   factor*=target/actual*.98
  write_stream(D/'normal.oegirsa',bb);actual=sum(q.stat().st_size for q in D.iterdir())
  rec=dict(status='ACTUAL_PAID_MASK_SPARSE_BLOCK_ATLAS',preregister_SHA=sha(WORK/'preregister.json'),source_SHA=pr['source_SHA'],actual_private_B=actual,requested_cap_B=cap,actual_bpp=8*actual/(2*N*N),actual_components={q.name:dict(path=str(q),B=q.stat().st_size,SHA=sha(q)) for q in D.iterdir()},actual_normal_atlas_raw_B=raw,actual_rate_attempts=att,actual_blocks=nblocks,actual_support_area=nblocks*BLOCK*BLOCK,source_nonzero_alpha=visible,source_nonzero_alpha_omitted=missing,source_binary_alpha_omitted=missing_binary,omitted_source_alpha_u8_sum=source_ghost,source_tile_support=rows,scope='Only M0 private source data and header/index; separately charge actual decoder source dependencies; no full product evaluation.')
  dump(D/'receipt.json',rec);print('PACKET',cap,actual,sha(D/'receipt.json'),flush=True)
def u8(m):
 return np.rint(np.clip(np.concatenate([m['albedo'],(.5*np.stack([m['nx'],m['ny']],-1)+.5),np.stack([m['ao'],m['rough'],m['metal'],m['aux']],-1)],-1),0,1)*255).astype(np.uint8)
def decode(cap):
 D=WORK/f'cap{cap}';r=json.loads((D/'receipt.json').read_text('utf8'))
 for k,v in r['actual_components'].items():assert sha(D/k)==v['SHA'] and (D/k).stat().st_size==v['B']
 g=SparseReceiver(D);t=time.perf_counter();path=D/'native_u8.npy';full=np.lib.format.open_memmap(path,mode='w+',dtype='u1',shape=(N,N,9));full_alpha=np.empty((N,N),np.float32)
 for y in range(0,N,T):
  for x in range(0,N,T):
   a,st=g.decode((x,y,x+T,y+T));full[y:y+T,x:x+T]=u8(a);full_alpha[y:y+T,x:x+T]=a['aux']
  print('NATIVE',cap,y+T,flush=True)
 full.flush();checks=[]
 for mi,x,y in [(15,0,0),(40,0,0),(15,256,0),(40,0,256),(15,N-256,0),(40,0,N-256),(15,2048,2048),(40,3840,3840)]:
  m,st=g.page(mi,x,y);a=u8(m);xx=np.arange(x-16,x+272)%N;yy=np.arange(y-16,y+272)%N;mx=int(np.max(np.abs(a.astype('i2')-full[np.ix_(yy,xx)].astype('i2'))));assert mx==0
  checks.append(dict(mi=mi,xy=[x,y],max_u8_delta=mx,**st))
 # Verify float alpha is inherited exactly, and binary threshold matches paid mask, on every actual native tile.
 old=RAW/'candidate_shared_native.npz'
 with np.load(old) as z:
  a=np.rint(np.clip(z['aux'],0,1)*255).astype('u1');assert np.array_equal(a,full[:,:,8])
  assert np.array_equal(full_alpha,z['aux'])
 paid=g.mask.cut((0,0,N,N));assert np.array_equal(full_alpha>.5,paid)
 # Separate aliases evaluated through actual receiver interface; pay both original binding descriptors.
 for mi in [15,40]:
  dst=D/f'mat_{mi:03}.npy'
  if not dst.exists():os.link(path,dst)
 h=sha(path);assert all(sha(D/f'mat_{mi:03}.npy')==h for mi in [15,40]);dump(D/'decode_receipt.json',dict(status='ACTUAL_SOURCE_FREE_NATIVE9',actual_packet_receipt_SHA=sha(D/'receipt.json'),native_sha=h,native_paths={str(mi):str(D/f'mat_{mi:03}.npy') for mi in [15,40]},native_hw9=[N,N,9],native_fields='RGB,NxNy encoded GL,AO,Rough,Metal,Aux',binary_mask_exact_paid=True,actual_old_paid_alpha_float_exact=True,actual_checks=checks,seconds=time.perf_counter()-t,scope='Existing actual original alpha/rough profile and alias constants retained; Mip/BC/runtime performance not qualified. All decode from actual paid components; old candidate cache only verification.'))
 print('DECODE',cap,h,sha(D/'decode_receipt.json'),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['encode','decode']);p.add_argument('--cap',type=int);a=p.parse_args();encode() if a.mode=='encode' else decode(a.cap)
