"""Paid source-anchored semantic sprite synthesis, real nine-channel + alpha prototype packet.
Encoder: canonical OEG data, original SAM2 masks, OpenCV oriented affine extraction/KMeans.
Decoder: only packet, SciPy PoissonDisk, OpenCV affine composition; deterministic per-page seeds.
No original pixel layout, masks, model weights, or source data at decode. Research-only.
"""
from pathlib import Path
import sys,struct,json,math,time,zlib,gc
import numpy as np,cv2,zstandard as zstd
from PIL import Image,ImageDraw
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';R=ROOT/'artifacts/gate_reports/k2_coherent_instances_20261228'
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source,restrict_cpu,sha,write_json,render_native,rgb8
restrict_cpu(); cv2.setNumThreads(2);cv2.setRNGSeed(207)
N=4096;PAGE=256;DENS=192;PHYS=64;PW=16;PH=32;K=16;CHANNELS=10;SEED=2072026
MAGIC=b'BUXS0001';HEAD='<8sHHHHHHHI';REC='<HHI';Z=zstd.ZstdCompressor(level=9);ZD=zstd.ZstdDecompressor()

def source():
 scene,md,m=canonical_source(207)
 alpha=np.array(Image.open(ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds').convert('RGBA'))[:,:,3]
 assert alpha.shape==(N,N) and m['nx'].shape==(N,N)
 a=np.empty((N,N,10),np.uint8);a[:,:,:3]=rgb8(m['albedo']);a[:,:,3]=rgb8(m['nx']*.5+.5);a[:,:,4]=rgb8(m['ny']*.5+.5)
 for i,k in enumerate(('rough','ao','metal','aux'),5):a[:,:,i]=rgb8(m[k])
 a[:,:,9]=alpha
 return a,m,dict(name=md['name'],slots=md['slots'],alpha_cutoff=.5)

def fields(a):
 alpha=(a[:,:,9]>=128).astype(np.uint8)
 dens=cv2.resize(alpha.astype(np.float32),(DENS,DENS),interpolation=cv2.INTER_AREA); dens=rgb8(dens)
 mean=np.empty((PHYS,PHYS,9),np.uint8);mass=cv2.resize(alpha.astype(np.float32),(PHYS,PHYS),interpolation=cv2.INTER_AREA)
 for k in range(9):
  val=cv2.resize(a[:,:,k].astype(np.float32)*alpha,(PHYS,PHYS),interpolation=cv2.INTER_AREA)
  mean[:,:,k]=np.where(mass>0,np.rint(val/np.maximum(mass,1e-9)),128).astype(np.uint8)
 # The one objectively sparse, high-aspect connected stem component is author structure rather than leaf canopy.
 # Preserve a low-resolution fractional coverage representation of such stems; no exact native source mask ships.
 n,l,stats,_=cv2.connectedComponentsWithStats(alpha,connectivity=8); twig=np.zeros(alpha.shape,np.uint8); ids=[]
 for i in range(1,n):
  x,y,w,h,area=map(int,stats[i]);
  if area>=1000 and max(w,h)/max(1,min(w,h))>=3 and area/(w*h)<.23:
   twig[y:y+h,x:x+w]|=(l[y:y+h,x:x+w]==i).astype(np.uint8);ids.append(i)
 # 2x higher than density field for isolated stems, very sparse and actually counted.
 stem=rgb8(cv2.resize(twig.astype(np.float32),(DENS*2,DENS*2),interpolation=cv2.INTER_AREA));del l,twig,alpha
 return dens,mean,stem,ids

def leaf_prototypes(src):
 npz=np.load(W/'sam2_accepted_masks_multiscale.npz');packed=npz['masks'];x,y=map(int,npz['offset']); crop=src[y:y+1024,x:x+1024]
 patches=[]; sizes=[]; feats=[]; evidence=[]
 for row in packed:
  m=np.unpackbits(row,axis=1,count=1024); contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  if not contours:continue
  contour=max(contours,key=cv2.contourArea);(cx,cy),(rw,rh),theta=cv2.minAreaRect(contour)
  if min(rw,rh)<4:continue
  # Use short x, long y, consistently right-handed image axes. Source-level semantic prototypes use actual visible masks.
  ang=math.radians(theta)+(math.pi/2 if rw>rh else 0);ww,hh=min(rw,rh)+4,max(rw,rh)+4
  area=float(cv2.contourArea(contour)); fill=area/(ww*hh)
  if fill<.30 or hh/ww>4.2:continue
  u=np.array([math.cos(ang),math.sin(ang)]);v=np.array([-u[1],u[0]]);A=np.stack([u*(PW-1)/ww,v*(PH-1)/hh]);A=np.column_stack([A, np.array([(PW-1)/2,(PH-1)/2])-A@np.array([cx,cy])]);
  p=cv2.warpAffine(crop,A,(PW,PH),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  pm=cv2.warpAffine(m*255,A,(PW,PH),flags=cv2.INTER_LINEAR);p[:,:,9]=np.minimum(pm,p[:,:,9]);vis=p[:,:,9]>=128
  if vis.sum()<80:continue
  # Rotate source image-space XY normal to prototype axes. Normal Y uses GL tangent convention.
  nx=(p[:,:,3].astype(np.float32)/127.5-1);iy=-(p[:,:,4].astype(np.float32)/127.5-1)
  p[:,:,3]=rgb8(.5+.5*(u[0]*nx+u[1]*iy));p[:,:,4]=rgb8(.5-.5*(v[0]*nx+v[1]*iy));
  values=p[vis]; mean=values[:,:3].mean(axis=0)/255
  feat=np.r_[mean*3, values[:,:3].std(axis=0)/255, np.log1p([ww,hh])/5, fill, values[:,3:5].mean(axis=0)/255,values[:,3:5].std(axis=0)/255]
  patches.append(p);sizes.append((ww,hh));feats.append(feat);evidence.append(dict(bbox=[cx+x,cy+y,ww,hh],angle=ang,source_mask_area=int(m.sum())))
 print('eligible SAM source prototypes',len(patches),flush=True)
 ff=np.ascontiguousarray(feats,np.float32); assert len(ff)>=K
 _,labels,cent=cv2.kmeans(ff,K,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-4),1,cv2.KMEANS_PP_CENTERS);labels=labels[:,0]
 result=[];meta=[];med=[]
 for i in range(K):
  ids=np.flatnonzero(labels==i);idx=int(ids[np.argmin(np.sum((ff[ids]-cent[i])**2,axis=1))]); result.append(patches[idx]);w,h=sizes[idx];meta.append((int(round(w*8)),int(round(h*8)),len(ids)));med.append(dict(prototype=i,cluster_count=len(ids),selected=evidence[idx]))
 return np.stack(result),meta,med,len(patches)

def encode(src):
 den,mean,stem,stemids=fields(src);proto,meta,med,count=leaf_prototypes(src)
 b=struct.pack(HEAD,MAGIC,N,PAGE,DENS,PHYS,PW,PH,K,SEED)+b''.join(struct.pack(REC,*p) for p in meta)
 segments=[('density',den.tobytes()),('physical',mean.tobytes()),('stem',stem.tobytes()),('prototype',proto.tobytes())];cost={}
 for k,a in segments:
  zz=Z.compress(a);b+=struct.pack('<I',len(zz))+zz;cost[k]=len(zz)+4
 b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);f=W/'mat207_semantic_sprite_v1.oegsprite';f.write_bytes(b)
 ledger=dict(packet=str(f),packet_bytes=len(b),sha256=sha(f),bpp=8*len(b)/(N*N),sections_B=cost,headers_metadata_crc_B=len(b)-sum(cost.values()),stem_source_components=stemids,source_eligible_leaf_masks=count,medoids=med,actual_target_budget_0p025=round(N*N*.025/8),actual_target_budget_0p05=round(N*N*.05/8),source_prototype_shape=[K,PH,PW,10],note='No source mask or source images ship beyond paid low-frequency density/stem/physical fields and 16 actual source medoids. Placements and IDs deterministic per page from paid seed/metadata and fields; no uncharged encoder data.')
 write_json(R/'semantic_sprite_packet_ledger.json',ledger);print('packet',len(b),'cost',cost,flush=True)
 return f,ledger

def decode_bytes(b):
 body=b[:-4];assert zlib.crc32(body)&0xffffffff==struct.unpack('<I',b[-4:])[0]
 magic,n,page,dens,phys,pw,ph,k,seed=struct.unpack_from(HEAD,body);assert magic==MAGIC and (n,page,dens,phys,pw,ph,k)==(N,PAGE,DENS,PHYS,PW,PH,K)
 off=struct.calcsize(HEAD);meta=[]
 for i in range(k):meta.append(struct.unpack_from(REC,body,off));off+=struct.calcsize(REC)
 fs=[]
 for shape in [(dens,dens),(phys,phys,9),(dens*2,dens*2),(k,ph,pw,10)]:
  ln=struct.unpack_from('<I',body,off)[0];off+=4;a=ZD.decompress(body[off:off+ln]);off+=ln;assert len(a)==math.prod(shape);fs.append(np.frombuffer(a,np.uint8).reshape(shape))
 assert off==len(body);den,mean,stem,pro=fs
 denf=cv2.resize(den,(n,n),interpolation=cv2.INTER_LINEAR);stemf=cv2.resize(stem,(n,n),interpolation=cv2.INTER_LINEAR)
 # Source-free low-frequency substrate. Sparse stem field is separately charged; dense foliage receives an occluded underlayer.
 out=np.zeros((n,n,10),np.uint8);out[:,:,:9]=cv2.resize(mean,(n,n),interpolation=cv2.INTER_LINEAR);out[:,:,9]=np.where((denf>=228)|(stemf>=30),255,0).astype(np.uint8)
 probabilities=np.array([p[2] for p in meta],np.float64);probabilities/=probabilities.sum();global_mean=np.sum(np.array([p[:,:,:3][p[:,:,9]>=128].mean(axis=0) for p in pro])*probabilities[:,None],axis=0)
 placements=0;perpage=[];t0=time.perf_counter()
 # Use original SciPy Bridson-style PoissonDisk over each finite macroblock, independent deterministic page seed.
 # Coarse field controls candidate density and silhouette; prototype and orientation choices regenerate, and any future random-access implementation need only neighbor page sampling.
 for ty in range(n//page):
  for tx in range(n//page):
   pgseed=seed+ty*(n//page)+tx; rng=np.random.default_rng(pgseed);sampler=qmc.PoissonDisk(d=2,radius=15.0/page,rng=np.random.default_rng(pgseed),ncandidates=20)
   pts=sampler.random(200)*page+np.array([tx*page,ty*page]);count=0
   for x,y in pts:
    ix,iy=min(n-1,int(x)),min(n-1,int(y));density=float(denf[iy,ix])/255
    # Occupancy inversion of independent-discs model; user permits equivalent leaf arrangements, not source-pixel matching.
    if density<.035 or rng.random()>min(1.,-math.log(max(.01,1-density))/2.3):continue
    idx=int(rng.choice(k,p=probabilities));w,h,_=meta[idx];size=float(rng.uniform(.78,1.22));w=w/8*size;h=h/8*size;theta=float(rng.uniform(-math.pi,math.pi));u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
    rad=int(math.ceil((w+h)*.5))+2;x0=max(0,int(x)-rad);x1=min(n,int(x)+rad+1);y0=max(0,int(y)-rad);y1=min(n,int(y)+rad+1)
    A=np.column_stack([u*w/(PW-1),v*h/(PH-1),np.array([x-x0,y-y0])-u*w*.5-v*h*.5]);p=cv2.warpAffine(pro[idx],A,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR)
    # Use only coarse paid support to limit silhouettes, never native source alpha.
    sel=(p[:,:,9]>=128)&(denf[y0:y1,x0:x1]>=7)
    if not sel.any():continue
    # PBR orientation and source-conditioned low-frequency color correction; actual material properties travel with prototype.
    nx=p[:,:,3].astype(np.float32)/127.5-1;iyv=-(p[:,:,4].astype(np.float32)/127.5-1)
    p[:,:,3]=rgb8(.5+.5*(u[0]*nx+v[0]*iyv));p[:,:,4]=rgb8(.5-.5*(u[1]*nx+v[1]*iyv));
    local=mean[min(PHYS-1,int(y*PHYS/n)),min(PHYS-1,int(x*PHYS/n)),:3].astype(np.float32)
    p[:,:,:3]=np.rint(np.clip(p[:,:,:3].astype(np.float32)+.75*(local-global_mean),0,255)).astype(np.uint8)
    p[:,:,9]=255;out[y0:y1,x0:x1][sel]=p[sel];placements+=1;count+=1
   perpage.append(count)
  print('decoded pages row',ty+1,'placements',placements,flush=True)
 return out,dict(placements=placements,placements_per_page_max=max(perpage),placements_per_page_median=float(np.median(perpage)),decode_composite_seconds=time.perf_counter()-t0,placement_grid='SciPy PoissonDisk per 256x256 page, 200 candidate cap; finite reach from charged prototype metadata; actual full-frame renderer independent, bounded production page/GPU not claimed.')

def maps_from_u8(a):
 f=lambda i:a[:,:,i].astype(np.float32)/255
 return dict(albedo=a[:,:,:3].astype(np.float32)/255,nx=f(3)*2-1,ny=f(4)*2-1,rough=f(5),ao=f(6),metal=f(7),aux=f(8))

def paired(ref_rgb,rec_rgb,ref_a,rec_a,name):
 a=np.where(ref_a[:,:,None],ref_rgb,44).astype(np.uint8);b=np.where(rec_a[:,:,None],rec_rgb,44).astype(np.uint8);im1=Image.fromarray(a);im2=Image.fromarray(b)
 # Save actual native side-by-side 8192-wide image; explicit display 1024 per side.
 for key,im in [('original',im1),('reconstruction',im2)]:im.save(R/f'{name}_{key}_native.png',compress_level=1);im.resize((1024,1024),Image.Resampling.LANCZOS).save(R/f'{name}_{key}_display.png')
 sheet=Image.new('RGB',(2048,1024));sheet.paste(im1.resize((1024,1024),Image.Resampling.LANCZOS),(0,0));sheet.paste(im2.resize((1024,1024),Image.Resampling.LANCZOS),(1024,0));sheet.save(R/f'{name}_AB_display.png')
 return str(R/f'{name}_AB_display.png')

def main():
 src,m,description=source();print('loaded canonical 9 + source alpha',description,flush=True);f,ledger=encode(src);rec,dec=decode_bytes(f.read_bytes());np.save(W/'mat207_decoded_9plus_alpha.npy',rec)
 a=src[:,:,9]>=128;b=rec[:,:,9]>=128;metrics=dict(source_foreground=int(a.sum()),reconstructed_foreground=int(b.sum()),relative_coverage=float(b.sum()/a.sum()),intersection_over_union=float((a&b).sum()/(a|b).sum()),non_phase_note='IoU diagnostic only; user visual equivalence on authored silhouette and dense foliage not based on exact alpha.',source_coverage_by_quadrants=[float(a[y:y+2048,x:x+2048].mean()) for y in (0,2048) for x in (0,2048)],rec_coverage_by_quadrants=[float(b[y:y+2048,x:x+2048].mean()) for y in (0,2048) for x in (0,2048)])
 visuals={'albedo':paired(src[:,:,:3],rec[:,:,:3],a,b,'albedo')};print('rendering native GGX',flush=True);rr=render_native(m);del m;re=render_native(maps_from_u8(rec));
 visuals['ordinary']=paired(rr[0],re[0],a,b,'ordinary');visuals['grazing82']=paired(rr[1],re[1],a,b,'grazing82')
 write_json(R/'semantic_sprite_result.json',dict(status='ACTUAL_FULL_9_CHANNEL_PLUS_ALPHA_SOURCE_FREE_RESEARCH_CANDIDATE_NOT_PRODUCT_ACCEPTED',packet=ledger,decode=dec,coverage=metrics,visual_paths=visuals,actual_source=description,decoder_data_only=True,scipy_version=__import__('scipy').__version__,opencv_version=cv2.__version__,zstandard_version=zstd.__version__,caveat='Pure procedural placement field: source instance arrangement not preserved; assess actual visible silhouette and lighting. Whole-frame native independent decode, no runtime ABI/BC Halo/Mip/GTX1650Ti proof.'))
 print('DONE',dec,metrics,flush=True)
if __name__=='__main__':main()