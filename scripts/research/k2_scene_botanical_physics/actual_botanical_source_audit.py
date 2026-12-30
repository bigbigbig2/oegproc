"""Actual Buxus paid shape-instance source anatomy audit.
Mature original Sato Hessian ridge, OpenCV native affine sampling,
SciPy cubic least squares and physical NX/NY curvature. No independent views."""
from pathlib import Path
import os,sys,ctypes,json,hashlib,time,struct
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
import numpy as np,cv2,zstandard as zstd
from scipy.ndimage import gaussian_filter
from skimage.filters import sato
from skimage.morphology import skeletonize
from PIL import Image
R=Path(r'D:\oegproc');T=R/'artifacts/tmp_probes';W=T/'k2_scene_botanical_physics_20261230';C=T/'k2_conditional_event_information_20261229';A=C/'actual_watershed_alpha_shape_instances/full_shape_instance_alpha.oegwsh'
S=T/'k2_heterogeneous_scene_compiler_20261230/full147_native_export/source/mat_207.npy'
sys.path.insert(0,str(C));from actual_joint_shape_instance_pbr import alpha_layout
cv2.setNumThreads(2)
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def J(p):return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),'utf8')
def affine(q):
 x,y,w,h,a,sh=map(int,q);w0=max(2,round(w/2));h0=max(2,round(h/2));ang=np.pi*a/256;c,s=np.cos(ang),np.sin(ang);sx=w/2/w0;sy=h/2/h0
 M=np.array([[c*sx,-s*sy,x/2-(w0-1)*.5*c*sx+(h0-1)*.5*s*sy],[s*sx,c*sy,y/2-(w0-1)*.5*s*sx-(h0-1)*.5*c*sy]],np.float32)
 return w0,h0,M
def local(src,q,codes):
 w,h,M=affine(q);c=np.array([[0,0,1],[w-1,0,1],[0,h-1,1],[w-1,h-1,1]])@M.T
 lo=np.maximum(np.floor(c.min(0)-3).astype(int),0);hi=np.minimum(np.ceil(c.max(0)+4).astype(int),[4096,4096]);x0,y0=lo;x1,y1=hi;mm=M.copy();mm[:,2]-=[x0,y0]
 if x1<=x0 or y1<=y0:return None
 z=np.array(src[y0:y1,x0:x1],np.float32);x=cv2.warpAffine(z,mm,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT)
 shape=cv2.resize(codes[int(q[5])],(w,h),interpolation=cv2.INTER_NEAREST)>0
 valid=shape&(x[...,8]>=.5)
 # Only shared interior true and paid shape, not spurious alpha edges.
 valid=cv2.erode(valid.astype('u1'),np.ones((5,5),'u1')).astype(bool)
 return x,valid,shape,M
def ratio(x,y):return float(x/max(y,1e-12))
def stats(id,q,x,valid):
 h,w=valid.shape
 if valid.sum()<100:return None
 xx,yy=np.meshgrid(np.arange(w,dtype='f4'),np.arange(h,dtype='f4'))
 xnorm=(xx-(w-1)/2)/(w/2);ynorm=(yy-(h-1)/2)/(h/2)
 # Original true signed NX/NY. For invariant ridge magnitude use normalized slope
 # vector and its spatial Jacobian; vector reflection convention does not change norm.
 n=x[...,3:5];nz=np.sqrt(np.maximum(1e-6,1-np.square(n).sum(-1)));slope=n/np.maximum(nz[...,None],.1)
 smooth=gaussian_filter(slope,(1.,1.,0.),mode='nearest')
 dy=np.stack([cv2.Sobel(smooth[...,j],cv2.CV_32F,0,1,ksize=3)/8 for j in (0,1)],-1)
 dx=np.stack([cv2.Sobel(smooth[...,j],cv2.CV_32F,1,0,ksize=3)/8 for j in (0,1)],-1)
 across=np.linalg.norm(dy,axis=-1);along=np.linalg.norm(dx,axis=-1)
 curv=np.sqrt(across**2+along**2)
 # Original Sato tube/ridge operator in native pixels, no artificial leaf venation.
 ridge=sato(curv,sigmas=(1,2),black_ridges=False)
 mid=valid&(np.abs(ynorm)<.25)&(np.abs(xnorm)<.8)
 side=valid&(np.abs(ynorm)>.25)&(np.abs(ynorm)<.5)&(np.abs(xnorm)<.8)
 if mid.sum()<40 or side.sum()<40:return None
 midmean=float(ridge[mid].mean());sidemean=float(ridge[side].mean())
 # Genuine prospective midrib shape: detect ridge only on alternating native
 # longitudinal columns, cubic fit; evaluate on held-out other columns and
 # compare with two equal-width lateral offsets (not optimized controls).
 X=[];Y=[]
 for col in range(2,w-2,2):
  rows=np.flatnonzero(mid[:,col])
  if len(rows):
   j=rows[int(np.argmax(ridge[rows,col]))];X.append(float(xnorm[j,col]));Y.append(float(ynorm[j,col]))
 if len(X)<8:return None
 coeff=np.polynomial.polynomial.polyfit(X,Y,3)
 ctr=np.polynomial.polynomial.polyval(xnorm,coeff);dist=(ynorm-ctr)*(h/2)
 hold=(xx.astype('i4')%2==1)&valid&(np.abs(xnorm)<.8)
 pulse=(np.abs(dist)<=1.5)&hold;left=(np.abs(dist+h*.21)<=1.5)&hold;right=(np.abs(dist-h*.21)<=1.5)&hold
 if min(pulse.sum(),left.sum(),right.sum())<10:return None
 ctrl=.5*(float(ridge[left].mean())+float(ridge[right].mean()));midrib=ratio(float(ridge[pulse].mean()),ctrl)
 # Test if a low-dimensional physical midrib shape actually predicts unseen
 # signed normal deviations beyond per-leaf mean and broad blade plane.
 train=valid&(xx.astype('i4')%2==0)&(np.abs(xnorm)<.8);test=hold
 # Fit one full-field geometry-informed pulse (derivative of width2-native
 # Gaussian), alongside broad blade gradient basis. No hand-authored texture.
 g=np.exp(-.5*(dist/2.)**2);features0=np.stack([np.ones_like(xx),xnorm,ynorm],-1)
 features1=np.concatenate([features0,((dist/2)*g)[...,None],g[...,None]],-1)
 b0=np.linalg.lstsq(features0[train],n[train],rcond=1e-4)[0];b1=np.linalg.lstsq(features1[train],n[train],rcond=1e-4)[0]
 e0=float(((features0[test]@b0-n[test])**2).sum());e1=float(((features1[test]@b1-n[test])**2).sum());tot=float(((n[test]-n[train].mean(0))**2).sum())
 # Source-only cross-field anatomical signal: ridge with luminance darkening/brightening.
 rgb=x[...,:3];lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);luma=lin@np.array([.2126,.7152,.0722],np.float32)
 contrast=float(luma[pulse].mean()-.5*(luma[left].mean()+luma[right].mean()))
 # Actual off-midrib skeleton branch mass is diagnostic, not an authored vein graph.
 rv=ridge[valid];th=float(np.quantile(rv,.85));sk=skeletonize((ridge>=th)&valid);cnt=cv2.filter2D(sk.astype('u1'),cv2.CV_16U,np.ones((3,3),'u1'))-sk
 branch=int(np.count_nonzero(sk&(cnt>=3)))
 return dict(instance=id,w=w,h=h,shape=int(q[5]),valid_pixels=int(valid.sum()),midband_ridge_ratio=ratio(midmean,sidemean),midrib_heldout_ridge_ratio=midrib,holdout_ridge_energy_fraction=ratio(float(ridge[pulse].sum()),float(ridge[hold].sum())),holdout_midrib_area_fraction=ratio(int(pulse.sum()),int(hold.sum())),across_along_slope_derivative_ratio=ratio(float(across[mid].mean()),float(along[mid].mean())),curve_coeff=coeff.tolist(),curve_center_spread=float(np.std(ctr[mid])),luma_midrib_minus_sides=contrast,source_heldout_plane_normal_SSE=e0,source_heldout_midrib_normal_SSE=e1,source_heldout_centered_normal_energy=tot,source_heldout_midrib_additional_gain=1-e1/max(e0,1e-12),actual_ridge_skeleton_pixels=int(sk.sum()),actual_ridge_branchpoints=branch)
def main():
 assert sha(A)=='a081ecd9948ebafa79bb32a158da5b2a2a4766a060720d2f5641c0526461ecb4'
 p=J(T/'k2_heterogeneous_scene_compiler_20261230/full147_native_export/actual_all254_native_pair_routes.json');r=p['rows'][207]['source_reference'];assert sha(S)==r['file_sha256']
 src=np.load(S,mmap_mode='r');assert src.shape==(4096,4096,9) and src.dtype==np.float32
 _,_,cut,factor,codes,poses,um=alpha_layout(A.read_bytes());assert len(poses)==2766 and cut==.5
 elig=[i for i,q in enumerate(poses) if q[2]>=80 and q[3]>=40 and q[2]>=1.2*q[3]]
 reg=dict(exact_paid_shape_SHA=sha(A),actual_shape_B=A.stat().st_size,actual_source_SHA=sha(S),actual_full_shape_count=len(poses),actual_fixed_eligible_instances=len(elig),eligible_definition='native oriented box length>=40,width>=20, aspect>=1.2. Shared actual paid shape and source native alpha true intersection, erode2 native pixels, no viewer inputs. Source-only physical slope with Nz denominator floor .1, invariant spatial Jacobian, original Sato native sigmas1,2; alternating columns detect cubic midrib, heldout other columns central-vs-two equal width lateral control. Source full shape positions not inferred as actual isolated leaves. No new quality threshold.')
 dump(W/'preregistered_botanical_source.json',reg);rows=[];cover=np.zeros((4096,4096),np.uint8);start=time.perf_counter()
 for j,i in enumerate(elig):
  q=poses[i];res=local(src,q,codes)
  if res is None:continue
  x,v,sh,M=res;s=stats(i,q,x,v)
  if s is None:continue
  rows.append(s)
  # Actual overlap-safe visible coverage in source coordinates; no source-free claim.
  h,w=v.shape;c=np.array([[0,0,1],[w-1,0,1],[0,h-1,1],[w-1,h-1,1]])@M.T
  lo=np.maximum(np.floor(c.min(0)-2).astype(int),0);hi=np.minimum(np.ceil(c.max(0)+3).astype(int),[4096,4096]);x0,y0=lo;x1,y1=hi
  mm=M.copy();mm[:,2]-=[x0,y0]
  u=cv2.warpAffine(v.astype('u1'),mm,(x1-x0,y1-y0),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);np.maximum(cover[y0:y1,x0:x1],u,out=cover[y0:y1,x0:x1])
  if (j+1)%200==0:print('BOTANICAL',j+1,len(elig),len(rows),flush=True)
 actual_src_alpha=int(np.count_nonzero(src[...,8]>=.5));coverage=int(np.count_nonzero(cover&(src[...,8]>=.5)))
 keys=['midband_ridge_ratio','midrib_heldout_ridge_ratio','across_along_slope_derivative_ratio','source_heldout_midrib_additional_gain','luma_midrib_minus_sides','actual_ridge_skeleton_pixels','actual_ridge_branchpoints']
 a={k:np.quantile([x[k] for x in rows],[.1,.25,.5,.75,.9]).tolist() for k in keys};e0=sum(r['source_heldout_plane_normal_SSE'] for r in rows);e1=sum(r['source_heldout_midrib_normal_SSE'] for r in rows)
 # Actual descriptor bytes (fixed Q8 polynomial center/derivative coeff not an
 # actual optical packet); count source anatomy only if candidate is warranted.
 # Three actual sampled curve positions plus per-leaf amplitude and branch count.
 q=np.array([[np.polynomial.polynomial.polyval(x,r['curve_coeff']) for x in (-.75,0,.75)] for r in rows]);q=np.rint(np.clip(q,-1,1)*127).astype('i1');raw=q.tobytes();z=zstd.ZstdCompressor(level=7).compress(raw)
 out=dict(preregister_SHA=sha(W/'preregistered_botanical_source.json'),actual_eligible_count=len(elig),actual_scored_instances=len(rows),actual_source_visible_pixels=actual_src_alpha,actual_union_native_source_interior_pixels=coverage,actual_union_source_visible_fraction=coverage/actual_src_alpha,actual_stats_quantiles=a,actual_aggregate_heldout_plane_SSE=e0,actual_aggregate_heldout_midrib_SSE=e1,actual_aggregate_midrib_gain=1-e1/e0,actual_fraction_positive_midrib_normal_gain=float(np.mean([r['source_heldout_midrib_additional_gain']>0 for r in rows])),actual_curve_center_q8_three_samples_B=len(z),scope='Actual curve descriptor compressed only (3 offsets/qualified instance), no decoder optical claim, no ordering/index/gain/base fields included. True source shape union coverage measured; sources outside qualifier not free. No biological model quality or topology correctness claim.',rows=rows,seconds=time.perf_counter()-start)
 dump(W/'actual_botanical_source_audit.json',out);print('ACTUAL_BOTANICAL',json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main()
