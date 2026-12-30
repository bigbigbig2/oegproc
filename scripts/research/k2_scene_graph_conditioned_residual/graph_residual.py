"""Paid-anchor-conditioned graph-path transform diagnostic. Actual complete M0 9-code reconstruction.
Original SciPy orthonormal DCT-II is path graph Laplacian eigenbasis; no custom transform math.
All page groups are derived from paid anchor only; no source references or dictionary in decoder.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,struct,sys,time,zlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,zstandard as zs,scipy
from scipy.fft import dctn,idctn,dct,idct
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[3];T=ROOT/'artifacts/tmp_probes'
S=T/'k2_scene_transductive_20261229/source_cache'
O=T/'k2_scene_graph_conditioned_residual_20261230'
MODES=('identity','spatial_path','condition_path')
P=256;B=32;N=8;C=9;F=P*P*C
# magic, version, mode, material, H,W, pages, exact A packet SHA and model SHA
H=struct.Struct('<8sBBHHHI32s32s'); E=struct.Struct('<I'); CRC=struct.Struct('<I'); REC=struct.Struct('<H')
MAG=b'OEGGPR01';Z=zs.ZstdCompressor(level=12);ZD=zs.ZstdDecompressor()
BUDGET={202:104857,203:104858,215:52428}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def j(p):return json.loads(p.read_text('utf-8-sig'))
def low():
 if os.name=='nt':
  k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
def blocks(a):return a.reshape(N,B,N,B,C).transpose(0,2,1,3,4).reshape(N*N,B,B,C)
def raster(a):return a.reshape(N,N,B,B,C).transpose(0,2,1,3,4).reshape(P,P,C)
def groups(anchor,mode):
 if mode!='condition_path':return np.arange(64).reshape(8,8)
 # Exact integer sums over 8x8 subcells, entirely paid. Color and normal/physical scalars are
 # separate coordinates (no color-space mixing), and all features use the same code units.
 f=blocks(anchor).reshape(64,4,8,4,8,9).sum((2,4),dtype=np.int64).reshape(64,-1)
 # Squared distance on integer inputs is exactly representable in float64 (<2**53).
 dist=cdist(f,f,metric='sqeuclidean')
 # Stable anchored greedy path:, each group's start smallest unassigned raster index;
 # next smallest distance, tied by raster index, no random draw; fixed max eight.
 available=np.ones(64,bool);order=[]
 for g in range(8):
  here=int(np.flatnonzero(available)[0])
  for k in range(8):
   order.append(here);available[here]=False
   if k<7:
    ids=np.flatnonzero(available);here=int(ids[np.argmin(dist[here,ids])])
 return np.asarray(order).reshape(8,8)
def forward_from_spatial(c,order,mode):
 if mode=='identity':return c
 return dct(c[order],axis=1,norm='ortho',workers=2).reshape(64,B,B,9)
def inverse(z,order,mode):
 if mode!='identity':
  back=idct(z.reshape(8,8,B,B,9),axis=1,norm='ortho',workers=2)
  sp=np.empty_like(z);sp[order.ravel()]=back.reshape(64,B,B,9);z=sp
 return raster(idctn(z,axes=(1,2),norm='ortho',workers=2))
def reconstruct(anchor,res):
 v=np.clip(np.rint(anchor.astype(np.float32)+res),0,255).astype(np.uint8)
 # Canonical source-independent normal disk repair only where additive quantization creates >1.
 xy=v[...,3:5].astype(np.float32)/127.5-1
 n=np.maximum(1.,np.sqrt((xy*xy).sum(-1,keepdims=True)))
 v[...,3:5]=np.clip(np.rint((xy/n+1)*127.5),0,255).astype(np.uint8)
 return v
def pack(c,cap):
 flat=c.ravel()
 # Fixed integer coefficient quantization (one canonical code unit), no learned free scales.
 # Bounded heuristic ranked prefix with actual compression; not global optimum/theoretical bound.
 maxk=min(cap,F);idx=np.argpartition(abs(flat),-maxk)[-maxk:]
 idx=idx[np.lexsort((idx,-abs(flat[idx])))]
 def one(k):
  ids=np.sort(idx[:k]);value=np.clip(np.rint(flat[ids]),-32767,32767).astype('<i2')
  keep=value!=0;ids=ids[keep];value=value[keep]
  delta=np.diff(ids.astype(np.int64),prepend=0).astype('<u4')
  raw=np.empty(len(ids),dtype=[('i','<u4'),('v','<i2')]);raw['i']=delta;raw['v']=value
  blob=REC.pack(len(ids))+Z.compress(raw.tobytes())
  return blob+CRC.pack(zlib.crc32(blob))
 lo=0;hi=maxk+1;best=one(0);assert len(best)<=cap
 while hi-lo>1:
  k=(hi+lo)//2;rec=one(k)
  if len(rec)<=cap:lo=k;best=rec
  else:hi=k
 return best,lo
def unpack(b):
 assert len(b)>=REC.size+CRC.size and CRC.unpack_from(b,len(b)-4)[0]==zlib.crc32(b[:-4])
 count=REC.unpack_from(b)[0];raw=ZD.decompress(b[REC.size:-4],max_output_size=max(1,count*6))
 assert len(raw)==count*6
 arr=np.frombuffer(raw,dtype=[('i','<u4'),('v','<i2')]);d=arr['i'];v=arr['v']
 assert (d[1:]>0).all() and (v!=0).all()
 idx=np.cumsum(d,dtype=np.uint64);assert not len(idx) or idx[-1]<F
 z=np.zeros(F,np.float32);z[idx]=v
 return z.reshape(64,B,B,9),count
def write_packet(p,mode,mi,a,records):
 h=H.pack(MAG,1,MODES.index(mode),mi,*a['native_hw'],a['pages'],bytes.fromhex(a['anchor_packet_SHA']),bytes.fromhex(a['model_SHA']))
 offsets=[0]
 for r in records:offsets.append(offsets[-1]+len(r))
 header=h+b''.join(E.pack(i) for i in offsets);header+=CRC.pack(zlib.crc32(header))
 with p.open('wb') as f:
  f.write(header)
  for r in records:f.write(r)
 return len(header)
class Packet:
 def __init__(self,p,a,mi):
  self.path=p
  with p.open('rb') as f:
   h=f.read(H.size);magic,ver,mode,mat,hh,ww,n,ash,msh=H.unpack(h)
   assert (magic,ver,mat,[hh,ww],n,ash.hex(),msh.hex())==(MAG,1,mi,a['native_hw'],a['pages'],a['anchor_packet_SHA'],a['model_SHA']) and mode in range(3)
   d=f.read(E.size*(n+1));assert CRC.unpack(f.read(4))[0]==zlib.crc32(h+d)
   self.offs=np.frombuffer(d,dtype='<u4');self.start=f.tell();self.mode=MODES[mode];self.n=n
  assert self.offs[0]==0 and np.all(np.diff(self.offs.astype(np.int64))>0) and self.start+int(self.offs[-1])==p.stat().st_size
 def page(self,anchor,k):
  with self.path.open('rb') as f:
   f.seek(self.start+int(self.offs[k]));b=f.read(int(self.offs[k+1]-self.offs[k]))
  z,count=unpack(b);g=groups(anchor,self.mode)
  return reconstruct(anchor,inverse(z,g,self.mode)),len(b),count
def anchor(mi):
 a=j(O/str(mi)/'anchor_receipt.json');p=O/str(mi)/'paid_anchor_pages.raw'
 assert sha(p)==a['anchor_cache_SHA'] and p.stat().st_size==a['pages']*F
 return a,np.memmap(p,dtype=np.uint8,mode='r',shape=(a['pages'],P,P,C))
def source(mi,a):
 s=j(S/str(mi)/'source_cache.json');p=Path(s['page_file']['path']);assert sha(p)==s['page_file']['sha256'] and s['page_count']==a['pages']
 return s,np.memmap(p,dtype=np.uint8,mode='r',shape=(a['pages'],P,P,C))
def energy(y,z):return np.sum((y.astype(np.float32)-z.astype(np.float32))**2,axis=(0,1),dtype=np.float64)
def main_encode(mi):
 a,ac=anchor(mi);s,src=source(mi,a);d=O/str(mi);n=a['pages'];head=H.size+E.size*(n+1)+4
 cap=(BUDGET[mi]-a['anchor_packet_B']-head)//n
 assert cap>40
 recs={m:[] for m in MODES};stats={m:dict(err=np.zeros(9),counts=0,nnz=0) for m in MODES}
 anchor_err=np.zeros(9);t=time.perf_counter()
 for k in range(n):
  x=ac[k];y=src[k];r=y.astype(np.float32)-x.astype(np.float32)
  anchor_err+=energy(y,x);base=dctn(blocks(r),axes=(1,2),norm='ortho',workers=2)
  for m in MODES:
   g=groups(x,m);c=forward_from_spatial(base,g,m)
   if k==0:
    delta=float(np.max(abs(inverse(c,g,m)-r)));assert delta<.001
   b,_=pack(c,cap);z,count=unpack(b);recs[m].append(b)
   v=reconstruct(x,inverse(z,g,m));stats[m]['err']+=energy(y,v);stats[m]['counts']+=len(b);stats[m]['nnz']+=count
  if (k+1)%32==0:print('encode',mi,k+1,n,flush=True)
 for m in MODES:
  p=d/(m+'.oegr');header=write_packet(p,m,mi,a,recs[m])
  assert p.stat().st_size+a['anchor_packet_B']<=BUDGET[mi]
  q=stats[m];q['err']=q['err'].tolist();q.update(B=p.stat().st_size,sha=sha(p),header_directory_CRC_B=header,group_private_total_B=p.stat().st_size+a['anchor_packet_B'])
 receipt=dict(status='ACTUAL_ALL_NATIVE_PAGE_RESIDUAL_RATE_CAPACITY',material=mi,native_hw=a['native_hw'],page_count=n,anchor_receipt_SHA=sha(d/'anchor_receipt.json'),source_pages_SHA=s['page_file']['sha256'],anchor_B=a['anchor_packet_B'],shared_scene_model_B=a['model_B'],private_budget_B=BUDGET[mi],fixed_page_payload_cap_B=cap,anchor_sse=anchor_err.tolist(),arms=stats,scipy_version=scipy.__version__,seconds=time.perf_counter()-t,scope='Complete native M0 nine canonical codes; source-space diagnostic only, no source pixel quality veto. No free graph, model once fully paid per scene. No product Mip/BC/GPU certification. Fixed residual cap, ranked prefix heuristic not global optimum.')
 js(d/'encode_receipt.json',receipt);print(json.dumps(receipt),flush=True)
def main_decode(mi):
 a,ac=anchor(mi);d=O/str(mi);results={}
 # Independent receiver process explicitly rejects source and dataset opens.
 def policy(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   q=Path(os.fsdecode(args[0])).resolve()
   if q.is_relative_to(S) or q.is_relative_to(ROOT/'datasets'):raise PermissionError('source forbidden in graph residual decoder')
 sys.addaudithook(policy)
 try:open(S/str(mi)/'native_pages.raw','rb')
 except PermissionError:pass
 else:raise RuntimeError('source denial failed')
 for m in MODES:
  p=Packet(d/(m+'.oegr'),a,mi);out=d/(m+'_native_pages.raw');assert not out.exists()
  maxread=0;dig=hashlib.sha256()
  with out.open('wb') as f:
   for k in range(p.n):
    v,b,_=p.page(ac[k],k);maxread=max(maxread,b);buf=v.tobytes();f.write(buf);dig.update(buf)
  v,_b,_=p.page(ac[0],0)
  with out.open('rb') as f:assert f.read(F)==v.tobytes()
  results[m]=dict(native_pages_SHA=dig.hexdigest(),file_SHA=sha(out),native_B=out.stat().st_size,max_residual_page_payload_B=maxread,directory_B=p.start,repeat_exact=True)
 js(d/'decode_receipt.json',dict(status='ACTUAL_SOURCE_FREE_ALL_PAGES',material=mi,anchors_from_cold_paid_only=True,arms=results,scope='Receiver uses only verified cold anchor page cache and resident directory; no source input. Anchor cache can be recreated by cold_anchor.py using paid model/packet only. M0 page dependencies independent; Halo needs adjacent/wrapped page reads; full Mip/GPU not qualified.'))
 print('decode',mi,results,flush=True)
def main():
 low();p=argparse.ArgumentParser();p.add_argument('phase',choices=['encode','decode']);p.add_argument('--mi',type=int,nargs='+',default=[202,203,215]);o=p.parse_args()
 for mi in o.mi:(main_encode if o.phase=='encode' else main_decode)(mi)
if __name__=='__main__':main()
