import os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1")
import ctypes,hashlib,struct,zlib,json,time,math
from pathlib import Path
import numpy as np,cv2,zstandard as zstd
from scipy.sparse.csgraph import connected_components,dijkstra
from skimage.graph import pixel_graph
from skimage.filters import sato,threshold_otsu
from skimage.morphology import skeletonize
import scipy,skimage
from PIL import Image
ROOT=Path(r"D:\oegproc")
OUT=ROOT/"artifacts/tmp_probes/k2_scene_author_seam_network_20261230"
SOURCE=ROOT/"artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source"
MAN=ROOT/"artifacts/tmp_probes/k2_scene_author_family_audit_20261230/actual_author_paired_source_training_manifest.json"
cv2.setNumThreads(2)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
MAGIC=b"OEGSEAM1";Z=zstd.ZstdCompressor(level=12);ZD=zstd.ZstdDecompressor()
D=16;S=4096;PAGE=256;OFF=np.arange(-D,D+1,2,dtype=np.float32)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
def write_packet(paths):
 raw=bytearray();idx=[[] for _ in range(256)]
 for i,p in enumerate(paths):
  xy=np.rint(p*4).astype("<i2")
  raw.extend(struct.pack("<H",len(xy)));raw.extend(xy.tobytes())
  a=np.maximum(np.floor(p.min(0)-D-1).astype(int),0)//PAGE
  b=np.minimum(np.ceil(p.max(0)+D+1).astype(int),S-1)//PAGE
  for yy in range(a[1],b[1]+1):
   for xx in range(a[0],b[0]+1):idx[yy*16+xx].append(i)
 offsets=np.cumsum([0]+[len(x) for x in idx],dtype="<u4")
 flat=np.asarray([i for v in idx for i in v],dtype="<u4")
 rp=Z.compress(raw);ip=Z.compress(offsets.tobytes()+flat.tobytes())
 d=struct.pack("<8sIIII",MAGIC,S,len(paths),len(rp),len(ip))+rp+ip
 return d+struct.pack("<I",zlib.crc32(d)),dict(curves_B=len(rp),index_B=len(ip),header_crc_B=28,page_max_refs=max(map(len,idx)))
def decode_packet(data):
 m,n,npaths,g,i=struct.unpack_from("<8sIIII",data);assert m==MAGIC and n==S and len(data)==24+g+i+4 and zlib.crc32(data[:-4])==struct.unpack_from("<I",data,len(data)-4)[0]
 raw=ZD.decompress(data[24:24+g]);off=0;paths=[]
 for j in range(npaths):
  l=struct.unpack_from("<H",raw,off)[0];off+=2;assert l>=2
  p=np.frombuffer(raw,dtype="<i2",count=2*l,offset=off).reshape(l,2).astype(np.float32)/4;off+=4*l
  assert np.all(p>=0) and np.all(p<S);paths.append(p)
 assert off==len(raw)
 idx=ZD.decompress(data[24+g:-4]);s=np.frombuffer(idx,dtype="<u4",count=257);ids=np.frombuffer(idx,dtype="<u4",offset=1028)
 assert s[-1]==len(ids) and (s[1:]>=s[:-1]).all() and (ids<npaths).all()
 return paths
def graphpaths(k):
 # Original prior intrinsic_curve_capacity uses pixel_graph and Dijkstra after splitting junctions.
 gr,nodes=pixel_graph(k,connectivity=2);deg=np.diff(gr.indptr);idx=np.flatnonzero(deg<=2)
 g=gr[idx][:,idx];nc,labels=connected_components(g,directed=False);side=k.shape[1];paths=[];rejected=0
 # group component labels once, not quadratic component search
 order=np.argsort(labels,kind="stable");bounds=np.r_[0,np.flatnonzero(np.diff(labels[order]))+1,len(order)]
 for lo,hi in zip(bounds[:-1],bounds[1:]):
  v=order[lo:hi]
  if len(v)<16:rejected+=len(v);continue
  h=g[v][:,v]; ends=np.flatnonzero(np.diff(h.indptr)==1)
  if len(ends)!=2:rejected+=len(v);continue
  start=int(ends[np.argmin(nodes[idx[v[ends]]])]);dd=dijkstra(h,directed=False,indices=start)
  j=v[np.argsort(dd,kind="stable")]; yy,xx=np.divmod(nodes[idx[j]],side)
  p=np.column_stack([2*xx+.5,2*yy+.5]).astype(np.float32)
  pp=cv2.approxPolyDP(p.reshape(-1,1,2),1.5,False).reshape(-1,2)
  if len(pp)>=2:paths.append(pp)
 return paths,dict(skeleton_px=int(k.sum()),branch_pixels=int((deg>2).sum()),rejected_short_or_loop_px=int(rejected),raw_nonbranch_components=int(nc))
def samples(p):
 ds=np.linalg.norm(np.diff(p,axis=0),axis=1);d=np.r_[0,np.cumsum(ds)]
 if d[-1]<32:return None
 u=np.arange(8,d[-1]-8,4,dtype=np.float32)
 if len(u)<4:return None
 x=np.interp(u,d,p[:,0]).astype("f4");y=np.interp(u,d,p[:,1]).astype("f4")
 tx=np.gradient(x);ty=np.gradient(y);n=np.maximum(np.hypot(tx,ty),1e-6);tx/=n;ty/=n
 return x,y,tx,ty
def run(m,a,entry):
 t=time.perf_counter()
 nx=np.asarray(a[:,:,3]);ny=np.asarray(a[:,:,4]);nz=np.sqrt(np.maximum(1-nx*nx-ny*ny,0))
 # h slopes in image coordinates x right, y down; canonical GL Ny points up.
 px=np.divide(-nx,np.maximum(nz,.1));py=np.divide(ny,np.maximum(nz,.1));del nz
 p=cv2.resize(px,(2048,2048),interpolation=cv2.INTER_AREA);q=cv2.resize(py,(2048,2048),interpolation=cv2.INTER_AREA)
 # Positive divergence of height gradients marks valleys, not scalar normal magnitude.
 # Fixed 2x detector resolution; native source field stays complete.
 p=cv2.GaussianBlur(p,(0,0),2);q=cv2.GaussianBlur(q,(0,0),2)
 curv=cv2.Sobel(p,cv2.CV_32F,1,0,ksize=3,scale=1/8)+cv2.Sobel(q,cv2.CV_32F,0,1,ksize=3,scale=1/8)
 score=sato(np.maximum(curv,0),sigmas=(2,4),black_ridges=False)
 thr=float(threshold_otsu(score));ridge=score>thr
 k=skeletonize(ridge);paths,stats=graphpaths(k)
 packet,parts=write_packet(paths);dest=OUT/f"mat{m}";dest.mkdir(exist_ok=True);fp=dest/"actual_geometry.oegseam";fp.write_bytes(packet)
 paths=decode_packet(fp.read_bytes())
 # Actual decoded geometry band at native sampling (clipped period boundary; wrap explicitly not certified).
 center=np.zeros((S,S),np.uint8)
 for path in paths:cv2.polylines(center,[np.rint(path*4).astype(np.int32)],False,1,1,cv2.LINE_8,2)
 dist=cv2.distanceTransform(1-center,cv2.DIST_L2,cv2.DIST_MASK_PRECISE);band=dist<=D
 energy=px*px+py*py
 total=float(np.sum(energy,dtype=np.float64));bandeng=float(np.sum(energy,where=band,dtype=np.float64))
 del energy
 hp=px-cv2.GaussianBlur(px,(0,0),2);en=hp*hp;hptotal=float(np.sum(en,dtype=np.float64));hpband=float(np.sum(en,where=band,dtype=np.float64));del hp,en
 hp=py-cv2.GaussianBlur(py,(0,0),2);en=hp*hp;hptotal+=float(np.sum(en,dtype=np.float64));hpband+=float(np.sum(en,where=band,dtype=np.float64));del hp,en
 # Source-only actual paired color, never fed to decoding; visual overlay includes both authors.
 colors=[];paired={}
 for role in sorted(entry["actual_pair_raw_srcs"]):
  rec=entry["actual_pair_raw_srcs"][role]["diff"];pfile=Path(rec["path"]);assert sha(pfile)==rec["source_file_SHA"]
  im=np.array(Image.open(pfile).convert("RGB").resize((1024,1024),Image.Resampling.BOX))
  vis=im.copy();red=cv2.resize(center,(1024,1024),interpolation=cv2.INTER_AREA)>0
  # max pooling visible native center line for inspection only.
  red=cv2.resize(cv2.dilate(center,np.ones((5,5),np.uint8)),(1024,1024),interpolation=cv2.INTER_AREA)>0
  vis[red]=(255,32,32);colors.extend([im,vis])
  paired[role]=rec["source_file_SHA"]
 Image.fromarray(np.concatenate(colors,1)).save(dest/"source_only_paired_ridge_network_preview.png")
 # Shared cross-section actual leave-whole-path-out; train odd, heldout even.
 sums=np.zeros((len(OFF),2),np.float64);cnt=0;hold=[];trainpaths=0
 for j,path in enumerate(paths):
  row=samples(path)
  if row is None:continue
  x,y,tx,ty=row
  xx=(x[:,None]-ty[:,None]*OFF).astype("f4");yy=(y[:,None]+tx[:,None]*OFF).astype("f4")
  # use actual physical slope fields with original OpenCV periodic sampling.
  sx=cv2.remap(px,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);sy=cv2.remap(py,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  v=np.stack([sx*tx[:,None]+sy*ty[:,None],-sx*ty[:,None]+sy*tx[:,None]],-1)
  if j%2:sums+=v.sum(0,dtype=np.float64);cnt+=len(v);trainpaths+=1
  else:hold.append(v)
 prof=(sums/max(cnt,1)).astype("f4");qp=np.rint(np.clip(prof,-8,8)*4096).astype("<i2");pb=Z.compress(qp.tobytes())
 profile= np.frombuffer(ZD.decompress(pb),dtype="<i2").reshape(len(OFF),2).astype("f4")/4096
 (dest/"actual_shared_profile.zst").write_bytes(pb)
 ee=bb=0.;hn=0
 for v in hold:ee+=float(np.sum((v-profile)**2,dtype=np.float64));bb+=float(np.sum(v*v,dtype=np.float64));hn+=len(v)
 rec=dict(material=m,native=4096,source_SHA=sha(SOURCE/f"mat_{m:03}.npy"),paired_color_SHA=paired,geometry_B=len(packet),geometry_SHA=sha(fp),profile_B=len(pb),profile_SHA=sha(dest/"actual_shared_profile.zst"),actual_control_count=sum(len(p) for p in paths),actual_paths=len(paths),ridge_threshold=thr,band_area_fraction=float(band.mean()),total_slope_energy=total,band_slope_energy_fraction=bandeng/max(total,1e-20),total_slope_hp_energy=hptotal,band_hp_sigma2_energy_fraction=hpband/max(hptotal,1e-20),train_paths=trainpaths,heldout_paths=len(hold),train_cross_sections=cnt,heldout_cross_sections=hn,heldout_zero_error=bb,heldout_shared_profile_error=ee,heldout_explained=1-ee/max(bb,1e-20),actual_profile=profile.tolist(),graph=stats,parts=parts,seconds=time.perf_counter()-t,scope="Paid extracted open paths only; near branch/short/loop gaps are not solved and require actual residual. Native physical slope and band contribution diagnostic, not a complete normal or nine-field codec, rate theorem, or quality gate. Whole-image CPU stage, no Mip/Halo/production claim.")
 dump(dest/"actual_seam_capacity_receipt.json",rec);print(json.dumps(rec),flush=True)
def main():
 manifest=json.loads(MAN.read_text())
 chosen={5:"brick_large_01",202:"pavement_cobblestone_01"}
 old={"5":2505495,"202":1046719}
 prereg=dict(source=chosen,source_manifest_SHA=sha(MAN),old_closed_unique_B=old,logical_texels=67108864,scene_rate_reference_B=[209715,419430],method="Source-only physical signed slopes GL->image, 2x AREA detector, Gaussian sigma2 first, positive slope divergence then original Sato multiscale sigma2,4 and Otsu threshold, skeletonize and original pixel_graph degree2 + Dijkstra, paths >=16 coarse samples, approxPolyDP 1.5 native px, quarter native px serialization. Fixed ±16 native band, original OpenCV native EDT and native slope energy incl sigma2 HP. Paired author colors overlay only. Actual shared profile 17 knots train whole odd paths, whole even holdout. No parameter scan, no candidate evaluator. Geometry sourcefree paid packet and actual profile. Stop if poor true seam alignment or insufficent material contribution.",versions={"skimage":skimage.__version__,"scipy":scipy.__version__,"cv2":cv2.__version__},source_scope="Both full native mat5/202 share their raw normal with respective aliases. Source aliases compared separately. No source hidden in decoder.")
 dump(OUT/"fixed_preregister.json",prereg)
 for m,name in chosen.items():
  a=np.load(SOURCE/f"mat_{m:03}.npy",mmap_mode="r");assert a.shape==(4096,4096,9)
  alias={5:87,202:203}[m];b=np.load(SOURCE/f"mat_{alias:03}.npy",mmap_mode="r")
  count=0;maximum=0.
  for y in range(0,S,256):
   v=np.abs(a[y:y+256,:,3:5]-b[y:y+256,:,3:5]);count+=int(np.count_nonzero(v));maximum=max(maximum,float(v.max()))
  dump(OUT/f"mat{m}_alias_source.json",dict(material=m,alias=alias,actual_native_XY_nonzero=count,max=maximum,source_alias_SHA=sha(SOURCE/f"mat_{alias:03}.npy")))
  run(m,a,next(e for e in manifest["actual_entries"] if e["author_base_stem"]==name))
if __name__=="__main__":main()
