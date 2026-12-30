"""Actual paired-author stable stone-interior partition prerequisite.
No candidate/evaluator data. Both observations only offline; actual geometry is serialized.
"""
import os,json,hashlib,struct,zlib,ctypes,time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,cv2,zstandard as zs
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
R=Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';M=T/'k2_scene_author_family_audit_20261230/actual_author_paired_source_training_manifest.json';O=T/'k2_scene_deformable_instances_20261230'
cv2.setNumThreads(2);k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
def h(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def j(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(p,o):p.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8')
def load_diff(role,n):
 p=Path(role['path']);assert h(p)==role['source_file_SHA']
 with Image.open(p) as im:
  assert list(im.size)==role['actual_native_wh'];image=np.asarray(im.convert('RGB'),np.uint8)
 y=image.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32);del image
 if y.shape!=(n,n):y=cv2.resize(y,(n,n),interpolation=cv2.INTER_LINEAR)
 return y
def encode_regions(labels,n,eps):
 order=np.unique(labels);order=order[order>0];buf=bytearray(struct.pack('<HHI',n,n,len(order)));rows=[]
 for i in order:
  ys,xs=np.where(labels==i);y0,y1=ys.min(),ys.max()+1;x0,x1=xs.min(),xs.max()+1
  mask=(labels[y0:y1,x0:x1]==i).astype(np.uint8);cs,hr=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);assert cs
  buf.extend(struct.pack('<HHHHH',int(x0),int(y0),int(x1-x0),int(y1-y0),len(cs)))
  for c,hh in zip(cs,hr[0]):
   xy=cv2.approxPolyDP(c,eps,True).reshape(-1,2).astype('<u2')
   buf.extend(struct.pack('<hH',int(hh[3]),len(xy)));buf.extend(xy.tobytes())
  rows.append((int(i),int(len(ys)),bool(y0==0 or x0==0 or y1==n or x1==n)))
 raw=bytes(buf);compressed=zs.ZstdCompressor(level=12).compress(raw);p=b'OEGDIP01'+struct.pack('<I',len(raw))+compressed;return p+struct.pack('<I',zlib.crc32(p)),rows
def decode_regions(p):
 assert p[:8]==b'OEGDIP01' and zlib.crc32(p[:-4])==struct.unpack_from('<I',p,len(p)-4)[0]
 d=zs.ZstdDecompressor().decompress(p[12:-4],max_output_size=struct.unpack_from('<I',p,8)[0]);h,w,n=struct.unpack_from('<HHI',d);i=8;out=np.zeros((h,w),np.int32)
 for r in range(1,n+1):
  x,y,ww,hh,k=struct.unpack_from('<HHHHH',d,i);i+=10;cs=[];parents=[]
  for a in range(k):
   parent,num=struct.unpack_from('<hH',d,i);i+=4
   c=np.frombuffer(d,dtype='<u2',count=num*2,offset=i).astype(np.int32).reshape(-1,1,2);i+=num*4;cs.append(c);parents.append(parent)
  m=np.zeros((hh,ww),np.uint8);cv2.drawContours(m,cs,-1,1,cv2.FILLED)
  out[y:y+hh,x:x+ww][m!=0]=r
 assert i==len(d);return out
def run(entry,mi,n):
 t=time.monotonic();d=O/f'mat{mi}';d.mkdir()
 # Fixed robust luminance normalization independently removes variant's global exposure.
 # Common two-observation mean emphasizes shared stone/mortar photometric contrast;
 # no use of source evaluator or known candidate, not a free decoder condition.
 ys=[load_diff(entry['actual_pair_raw_srcs'][a]['diff'],n) for a in ('a','b')]
 views=[]
 for y in ys:
  lo,hi=np.percentile(y,(5,95));views.append(np.clip((y-lo)/(hi-lo),0,1))
 # Subtract very-low frequency illumination/soil field with fixed 64 native-at-2k radius;
 # average observations then modest local blur to avoid sub-pixel dust.
 mean=(views[0]+views[1])*.5
 # Pure local contrast, preserve shared absolute dark mortar with a global 0.5 component.
 joint=mean-.5*gaussian_filter(mean,64*n/2048,mode='wrap')
 joint=gaussian_filter(joint,2*n/2048,mode='wrap')
 th=threshold_otsu(joint);mask=(joint>th).astype(np.uint8)
 # Conservative closing only bridges tiny holes; avoid opening gaps between genuine stones.
 ksize=int(2*n/2048)+1;kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ksize,ksize));mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
 nr,l,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8);keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=512*(n/2048)**2);keep=keep[keep>0]
 remap=np.zeros(nr,np.int32);remap[keep]=np.arange(1,len(keep)+1);labels=remap[l]
 p,rows=encode_regions(labels,n,2*n/2048);pkt=d/'geometry.oegdip';pkt.write_bytes(p);dec=decode_regions(pkt.read_bytes())
 area=(labels>0);recon=dec>0;iou=np.count_nonzero(area&recon)/max(1,np.count_nonzero(area|recon))
 # Show the genuine source variant and actual region boundaries; no reconstruction claim.
 vis=(views[1]*255).astype(np.uint8);vis=cv2.cvtColor(vis,cv2.COLOR_GRAY2BGR)
 edges=cv2.morphologyEx((labels>0).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0;vis[edges]=[40,50,255]
 for i,size,border in rows:
  yy,xx=np.where(labels==i);cy,cx=int(np.mean(yy)),int(np.mean(xx));cv2.putText(vis,str(i),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.55*n/2048,(255,180,0),1)
 cv2.imwrite(str(d/'full_native_partition_overlay.png'),vis)
 np.save(d/'source_only_labels.npy',labels)
 r=dict(material=mi,native=n,regions=len(rows),nonborder_regions=sum(not x[2] for x in rows),coverage=float(area.mean()),largest_fraction=max((x[1] for x in rows),default=0)/(n*n),actual_paid_geometry_B=len(p),actual_geometry_SHA=h(pkt),geometry_reconstructed_union_iou=iou,source_labels_SHA=h(d/'source_only_labels.npy'),actual_otsu_threshold=float(th),source_entry=entry['actual_pair_raw_srcs'],seconds=time.monotonic()-t,scope='Source-only partition prerequisite; exact diagnostic mask not free; actual lossy contours paid; no field approximation or full codec. Prior source partition negative remains. No visual gate or product certification.')
 save(d/'actual_partition_receipt.json',r);print(mi,{k:v for k,v in r.items() if k not in ('source_entry','source_labels_SHA')},flush=True)
def main():
 O.mkdir(exist_ok=False);q=j(M);es={v['author_base_stem']:v for v in q['actual_entries']}
 save(O/'fixed_preregister.json',dict(source_manifest_SHA=h(M),materials=[200,202],fixed_native=[2048,4096],geometry_contour_epsilon_px_at2048=2,method='paired per-source p5/p95 normalized luminance, joint-local 64px sigma lowfreq subtract half, 2px sigma gaussian, Otsu, 3px elliptical close, >512px regions all native scale',plan='Check real source stone interiors manually and paid contour costs before bijective geometric normalization and low-rank; stop if actual partition fails. No parameter sweep.'))
 for key,mi,n in [('cobble_02',200,2048),('pavement_cobblestone_01',202,4096)]:run(es[key],mi,n)
if __name__=='__main__':main()
