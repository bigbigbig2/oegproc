"""Source-only paired shared-structure extraction qualification: actual author raw DDS.
Uses original OpenCV morphology, Otsu, contour approximation and signed EDT. No eval or candidate.
"""
from pathlib import Path
import hashlib,json,struct,zlib,io,time,os,ctypes
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
import numpy as np,cv2,zstandard as zstd
from PIL import Image
R=Path(r'D:\oegproc');T=R/'artifacts/tmp_probes';W=T/'k2_scene_multi_author_inverse_20261230'
M=T/'k2_scene_author_family_audit_20261230/actual_author_paired_source_training_manifest.json'
cv2.setNumThreads(2)
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def J(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
def corr(a,b):
 a=np.asarray(a,dtype='f8').ravel();b=np.asarray(b,dtype='f8').ravel();a-=a.mean();b-=b.mean();return float(np.dot(a,b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
def raw(q,side):
 r={}
 for name in ('ddna','diff'):
  x=q[name];assert sha(x['path'])==x['source_file_SHA']
  im=Image.open(x['path']);assert list(im.size)==x['actual_native_wh']
  a=np.asarray(im.convert('RGBA').resize((side,side),Image.Resampling.BOX)).astype('f4')/255.;im.close()
  r[name]=a
 return r
def common_mask(a,b):
 # Smooth signed components first; magnitude of shared oriented physical slope, not absolute noise average.
 x=cv2.GaussianBlur(a,(0,0),1.5);y=cv2.GaussianBlur(b,(0,0),1.5)
 # Joint consensus magnitude: independent surplus micro-noise is not assigned to a shared boundary.
 agree=np.maximum((x*y).sum(-1),0)**.5
 q=np.clip(np.rint(agree/max(1e-6,float(np.quantile(agree,.99)))*255),0,255).astype('u1')
 th,mask=cv2.threshold(q,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
 return mask,agree,float(th)
def encode_geometry(mask):
 # Original mature contour extraction with hierarchical parity, one fixed 1-pixel tolerance at 512.
 cs,hi=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
 rows=[];out=bytearray(struct.pack('<HHI',mask.shape[1],mask.shape[0],len(cs)))
 for c,h in zip(cs,hi[0]):
  v=cv2.approxPolyDP(c,1.,True).reshape(-1,2).astype('<u2')
  out+=struct.pack('<iI',int(h[3]),len(v))+v.tobytes();rows.append((int(h[3]),v))
 # Context geometry is charged. Zstd native original implementation, real header/CRC.
 q=zstd.ZstdCompressor(level=6).compress(bytes(out));p=b'OEGMAST1'+struct.pack('<I',len(out))+q;return p+struct.pack('<I',zlib.crc32(p)),rows
def decode_geometry(p):
 assert p[:8]==b'OEGMAST1' and zlib.crc32(p[:-4])==struct.unpack('<I',p[-4:])[0]
 z=zstd.ZstdDecompressor().decompress(p[12:-4],max_output_size=struct.unpack('<I',p[8:12])[0]);w,h,n=struct.unpack_from('<HHI',z);assert w==h==512 and n<=100000
 pos=8;cs=[];parents=[]
 for i in range(n):
  parent,k=struct.unpack_from('<iI',z,pos);pos+=8;assert -1<=parent<i and 1<=k<=w*h and pos+4*k<=len(z)
  c=np.frombuffer(z,dtype='<u2',count=2*k,offset=pos).astype('i4').reshape(-1,1,2);pos+=4*k;assert np.all(c>=0) and np.all(c<w)
  cs.append(c);parents.append(parent)
 assert pos==len(z)
 m=np.zeros((h,w),np.uint8)
 # OpenCV contours + even/odd fill includes actual holes; no original source.
 cv2.drawContours(m,cs,-1,255,cv2.FILLED)
 return m
def qualifier(q):
 sid=q['author_base_stem'];side=512;a=raw(q['actual_pair_raw_srcs']['a'],side);b=raw(q['actual_pair_raw_srcs']['b'],side)
 x=a['ddna'][...,:2]*2-1;y=b['ddna'][...,:2]*2-1
 mask,shared,th=common_mask(x,y)
 # Same fixed geometry algorithm a-only causal arm, no b in its conditioning.
 sm,ss,st=common_mask(x,x)
 rows=[]
 for arm,m,v,thr in [('paired',mask,shared,th),('single',sm,ss,st)]:
  pkt,contours=encode_geometry(m);dec=decode_geometry(pkt);p=W/f'{sid}_{arm}.oegmast';p.write_bytes(pkt)
  d=dec>0;u=m>0;dist=cv2.distanceTransform((~d).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  # Source-only diagnostic: independent raw b has large/common physical slope in the same decoded support.
  sc=[]
  for label,n in [('a',x),('b',y)]:
   low=cv2.GaussianBlur(n,(0,0),1.5);mag=np.linalg.norm(low,axis=-1);power=mag**2
   sc.append(dict(observation=label,decoded_edge_energy_fraction=float(power[d].sum()/power.sum()),decoded_mask_magnitude_corr=corr(d,mag),decoded_distance_magnitude_corr=corr(-dist,mag),source_direction_signed_mean_inside=np.mean(low[d],axis=0).tolist()))
  rows.append(dict(arm=arm,packet=str(p),B=len(pkt),sha256=sha(p),actual_approx_contours=len(contours),actual_vertices=sum(len(c) for _,c in contours),source_mask_fraction=float(u.mean()),decoded_mask_fraction=float(d.mean()),decoded_mask_iou=float((d&u).sum()/max(1,(d|u).sum())),original_otsu_threshold=thr,observations=sc))
 print(sid,rows,flush=True);return dict(family=sid,source_pair=q['actual_pair_raw_srcs'],observations=rows)
def main():
 q=J(M);e={x['author_base_stem']:x for x in q['actual_entries']}
 reg=dict(source_manifest_SHA=sha(M),fixed_families=['brick_large_03','brick_small_03'],source_raw_native_sha=[[e[k]['actual_pair_raw_srcs']] for k in ['brick_large_03','brick_small_03']],scope='Both true raw author observations available offline. Compare paired oriented slope agreement vs single observation using same OpenCV actual morphology/threshold and actual paid independent contour geometry. Only diagnostic; no physical quality gate or source-free texture claims. Candidate graph/full physical outputs only after this actual evidence.',fixed_side=512,gaussian_sigma=1.5,threshold='Otsu normalized p99 absolute joint orientation agreement',contour_epsilon=1.0,joint_group_total_budget_B=104857)
 dump(W/'preregistered_geometry.json',reg);out=[qualifier(e[k]) for k in reg['fixed_families']];dump(W/'actual_geometry_qualification.json',dict(preregister_SHA=sha(W/'preregistered_geometry.json'),rows=out))
if __name__=='__main__':main()
