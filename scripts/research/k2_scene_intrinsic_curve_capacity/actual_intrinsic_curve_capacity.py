"""Actual source-only physical capacity check of paid-mask intrinsic curve coordinates.
No decoder candidate, no independent evaluator or hidden truth.
"""
from pathlib import Path
import sys,os,json,math,hashlib,time,ctypes
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
import numpy as np,cv2,zstandard as zstd
import scipy
from scipy.ndimage import distance_transform_edt,gaussian_filter1d
from scipy.sparse.csgraph import connected_components,dijkstra
from skimage.graph import pixel_graph
from skimage.morphology import medial_axis
from PIL import features
R=Path(r'D:\oegproc');A=R/'artifacts/tmp_probes/k2_scene_adaptive_ironwork_20261229';V=R/'artifacts/tmp_probes/k2_scene_specialized_compiler_20261229/actual_adaptive_alpha_transfer/group110';S=R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source';W=R/'artifacts/tmp_probes/k2_scene_intrinsic_curve_capacity_20261230'
sys.path.insert(0,str(A));from independent_ironwork_receiver import Bitonal,encode_j2k,decode_j2k,cod_info,sha
T=512;G=64;MINLEN=12;SIGMA=1.5;WIDTH=256;RATIO=20;Z=zstd.ZstdCompressor(level=12);cv2.setNumThreads(2)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def dump(p,q):p.write_text(json.dumps(q,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def wrap(a,x,y,N):
 xx=np.arange(x-G,x+T+G)%N;yy=np.arange(y-G,y+T+G)%N
 return np.asarray(a[np.ix_(yy,xx)])
def paths(k):
 gr,nodes=pixel_graph(k,connectivity=2);dg=np.diff(gr.indptr)
 keep=(dg<=2);idx=np.flatnonzero(keep);g=gr[idx][:,idx];nc,labs=connected_components(g,directed=False)
 side=k.shape[1];rows,cols=np.divmod(nodes[idx],side)
 pid=np.full(k.shape,-1,np.int32);arc=np.zeros(k.shape,np.int32);tx=np.zeros(k.shape,np.float32);ty=np.zeros(k.shape,np.float32);cnt=0;bad=0;allpaths=0
 for i in range(nc):
  v=np.flatnonzero(labs==i);h=g[v][:,v];deg=np.diff(h.indptr);ends=np.flatnonzero(deg==1);allpaths+=1
  if len(v)<MINLEN or len(ends)!=2:bad+=len(v);continue
  start=int(ends[np.argmin(nodes[idx[v[ends]]])]);di=dijkstra(h,directed=False,indices=start);order=v[np.argsort(di,kind='stable')];pys=rows[order];pxs=cols[order]
  dx=np.gradient(gaussian_filter1d(pxs.astype(np.float32),SIGMA,mode='nearest'));dy=np.gradient(gaussian_filter1d(pys.astype(np.float32),SIGMA,mode='nearest'));norm=np.maximum(np.hypot(dx,dy),1e-6)
  # Explicitly exclude endpoints/branch neighborhoods; never invent the tangent.
  mid=slice(2,-2);sy,sx=pys[mid],pxs[mid];pid[sy,sx]=cnt;arc[sy,sx]=np.arange(len(pys))[mid];tx[sy,sx]=dx[mid]/norm[mid];ty[sy,sx]=dy[mid]/norm[mid];cnt+=1
 return pid,arc,tx,ty,dict(skeleton_pixels=int(k.sum()),raw_branch_pixels=int((dg>2).sum()),actual_simple_paths=cnt,all_nonbranch_components=allpaths,rejected_short_or_loop_skeleton_pixels=bad)
def quant(x):return np.rint(np.clip(x*.5+.5,0,1)*255).astype('u1')
def dequant(x):return x.astype('f4')*(2/255)-1
def pack(a):
 if not len(a):return np.empty((0,0,2),np.uint8)
 # Same source sample count, deterministic row-width, neutral padding charged.
 h=math.ceil(len(a)/WIDTH);r=np.full((h,WIDTH,2),128,np.uint8);r.reshape(-1,2)[:len(a)]=a;return r
def codec(a):
 if not len(a):return dict(zstd=0,j2k=0,decoded=a)
 zz=Z.compress(a.tobytes());im=pack(a)
 # Pillow/OpenJPEG small h may choose unsupported resolutions; pad to fixed min 32 rows for each arm.
 if im.shape[0]<32:im=np.pad(im,((0,32-im.shape[0]),(0,0),(0,0)),constant_values=128)
 b=encode_j2k(im,RATIO);assert cod_info(b)=={'mct':0,'transform':0};q=decode_j2k(b,*im.shape[:2]).reshape(-1,2)[:len(a)]
 return dict(zstd=len(zz),j2k=len(b),decoded=q)
def tile(src,m,k,x,y,N):
 paid=m[G:G+T,G:G+T]>0;a=src[y:y+T,x:x+T];orig=a[...,3:5];ss=a[...,8]>=.5
 ys,xs=np.nonzero(paid);num=len(ys)
 if not num:return None
 pid,arc,tx,ty,st=paths(k);_d,inds=distance_transform_edt(~k,return_indices=True);cy=inds[0,ys+G,xs+G];cx=inds[1,ys+G,xs+G];pp=pid[cy,cx];tan=np.stack([tx[cy,cx],ty[cy,cx]],-1);ok=(pp>=0)&(_d[ys+G,xs+G]<=G-2)&(np.linalg.norm(tan,axis=1)>.99);valid=np.flatnonzero(ok);bad=np.flatnonzero(~ok)
 ar=arc[cy,cx];d=(xs+G-cx)*(-tan[:,1])+(ys+G-cy)*tan[:,0];order=valid[np.lexsort((valid,d[valid],ar[valid],pp[valid]))] if len(valid) else valid;permutation=np.concatenate([order,bad]);assert np.array_equal(np.sort(permutation),np.arange(num))
 n=orig[ys,xs].copy();q0=quant(n);rot=n.copy();# Canonical XY to orthonormal local UV basis, not world-space TBN conversion.
 rot[valid,0]=(n[valid]*tan[valid]).sum(1);rot[valid,1]=-n[valid,0]*tan[valid,1]+n[valid,1]*tan[valid,0]
 qr=quant(rot);back=dequant(qr);back[valid,0]=back[valid,0].copy()*tan[valid,0]-back[valid,1].copy()*tan[valid,1];# use original unmodified rotated quantized terms for second component
 bq=dequant(qr);back[valid,1]=bq[valid,0]*tan[valid,1]+bq[valid,1]*tan[valid,0]
 native=codec(q0);ordered=codec(q0[permutation]);intrinsic=codec(qr[permutation]);dec0=dequant(native['decoded']);dec1=np.empty_like(dec0);dec1[permutation]=dequant(ordered['decoded']);tmp=np.empty_like(dec0);tmp[permutation]=dequant(intrinsic['decoded']);dec2=tmp.copy();dec2[valid,0]=tmp[valid,0]*tan[valid,0]-tmp[valid,1]*tan[valid,1];dec2[valid,1]=tmp[valid,0]*tan[valid,1]+tmp[valid,1]*tan[valid,0]
 # same paid binary support, no evaluator; compare actual lossless quantized entropy and ratio-fixed original numerical J2K capacity.
 err=lambda v:float(np.sum((v-n)**2,dtype=np.float64))
 vn=n[valid];vr=rot[valid];pair=(np.diff(pp[order])==0)&(np.diff(ar[order])<=1) if len(order)>1 else np.zeros(0,bool)
 dif0=float(np.sum(np.diff(n[order],axis=0)[pair]**2,dtype=np.float64));difr=float(np.sum(np.diff(rot[order],axis=0)[pair]**2,dtype=np.float64))
 return st|dict(origin=[x,y],source_paid_support=num,actual_valid_intrinsic=len(valid),actual_exception_native=len(bad),source_visible_pixels=int(ss.sum()),source_visible_omitted_by_paid_shape=int((ss&~paid).sum()),source_paid_shape_extra=int((paid&~ss).sum()),source_valid_sites=int(pair.sum()),source_local_adjacency_XY_energy=dif0,source_local_adjacency_rotated_energy=difr,source_quant_rotation_roundtrip_SSE=err(back),source_quant_native_SSE=err(dequant(q0)),actual_native_order_Zstd_B=native['zstd'],actual_intrinsic_order_Zstd_B=ordered['zstd'],actual_rotated_intrinsic_Zstd_B=intrinsic['zstd'],actual_native_order_J2K_B=native['j2k'],actual_intrinsic_order_J2K_B=ordered['j2k'],actual_rotated_intrinsic_J2K_B=intrinsic['j2k'],actual_native_order_J2K_source_SSE=err(dec0),actual_intrinsic_order_J2K_source_SSE=err(dec1),actual_rotated_intrinsic_J2K_source_SSE=err(dec2),actual_extra_index_B=0,locality='Paid mask/skeleton periodic64 guard; true stable permutation exact; all short/branch/loop/unsupported sites stored unrotated in native order, never dropped')
def main():
 W.mkdir(exist_ok=False);assert features.version('jpg_2000')=='2.5.4'
 old=A/'paid_group';rp=json.loads((A/'actual_ironwork_packet_receipt.json').read_text('utf8'));print('iron source packet role keys',rp.keys(),flush=True)
 mask=Bitonal(old/'exact_mask.oegirbt');sk=Bitonal(old/'exact_skeleton.oegirbt');r=json.loads((V/'decode_receipt.json').read_text('utf8'));assert sha(V/'group110.oegatx')==r['actual_packet_SHA'] and sha(V/'native_u8.npy')==r['actual_native_npy_SHA'];iv=np.load(V/'native_u8.npy',mmap_mode='r')[:,:,8]>=128
 pr=dict(source=[15,110],source_natives={str(mi):dict(path=str(S/f'mat_{mi:03}.npy'),SHA=sha(S/f'mat_{mi:03}.npy')) for mi in [15,110]},paid_geometry=dict(iron_exact_mask_B=(old/'exact_mask.oegirbt').stat().st_size,iron_exact_mask_SHA=sha(old/'exact_mask.oegirbt'),iron_exact_skeleton_B=(old/'exact_skeleton.oegirbt').stat().st_size,iron_exact_skeleton_SHA=sha(old/'exact_skeleton.oegirbt'),ivy_actual_alpha_package_B=(V/'group110.oegatx').stat().st_size,ivy_actual_alpha_package_SHA=sha(V/'group110.oegatx'),ivy_paid_native_SHA=r['actual_native_npy_SHA']),protocol='All actual 512 core tiles, periodic64 guard, paid binary mask fixed; source direction basis defined by skimage pixel_graph and scipy degree<=2 components, endpoints stable Dijkstra arc-length with original Euclidean edge weights, Gaussian path tangent and source signed perpendicular ordering; skip branch short and loop paths, deterministic exact permutation; same samples raw uint8 and actual original OpenJPEG ratio20/Zstd12, no free per-site index. Diagnostic only no actual new texture packet or final visual gate.',block=T,guard=G,minlen=MINLEN,sigma=SIGMA,width=WIDTH,fixed_original_j2k_ratio=RATIO,versions={'scipy':scipy.__version__,'opencv':cv2.__version__,'openjpeg':features.version('jpg_2000')})
 dump(W/'preregister.json',pr);print('PREREG',sha(W/'preregister.json'),flush=True)
 results=[]
 for mi in (15,110):
  s=np.load(S/f'mat_{mi:03}.npy',mmap_mode='r');N=s.shape[0];assert s.shape==(N,N,9)
  rows=[];t=time.perf_counter()
  for y in range(0,N,T):
   for x in range(0,N,T):
    if mi==15:m=mask.cut((x-G,y-G,x+T+G,y+T+G));k=sk.cut((x-G,y-G,x+T+G,y+T+G))
    else:m=wrap(iv,x,y,N);k=medial_axis(m,rng=199)
    if not m[G:G+T,G:G+T].any():continue
    rr=tile(s,m,k,x,y,N)
    if rr:rows.append(rr)
   print('CAPACITY',mi,y+T,len(rows),flush=True)
  totals={k:sum(r[k] for r in rows) for k in rows[0] if type(rows[0][k]) in (int,float) and k!='actual_extra_index_B'};results.append(dict(material=mi,native=N,rows=rows,totals=totals,seconds=time.perf_counter()-t));dump(W/f'actual_mat{mi}_capacity.json',results[-1]);print('TOTAL',mi,totals,flush=True)
 dump(W/'actual_curve_capacity_summary.json',dict(status='ACTUAL_SOURCE_ONLY_INTRINSIC_CURVE_CAPACITY',preregister_SHA=sha(W/'preregister.json'),rows=results,scope='Same actual source visible paid support only; necessary capacity diagnostic, no product Mip/BC/random access/perceptual acceptance. Branch exceptions paid in stream; geometry is actual paid, no source input into ordering. No hidden path indices. Source data never exported.'))
if __name__=='__main__':main()
