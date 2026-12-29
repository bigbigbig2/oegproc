from pathlib import Path
import sys,json,time,gc
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import medial_axis
from PIL import Image
from source_regions import ROOT,W,R,LEDGER,sha,write_json
from oegproc.gltf_io import UniversalGltfScene
from oegproc import paths
sc=UniversalGltfScene(paths.BISTRO_GLTF_PATH)
files={i:sc.base_dir/sc.gltf['images'][i]['uri'] for i in (79,81)}
normal=np.asarray(Image.open(files[79]).convert('RGBA'));aux=np.asarray(Image.open(files[81]).convert('RGBA'))[:,:,3]
assert normal.shape[:2]==aux.shape==(4096,4096)
# Raw DDNA canonical signed XY form verified from original eval_strip_sg2mr_f32; normal scale1 source, no color-space conversion.
s=cv2.resize(normal[:,:,:2],(2048,2048),interpolation=cv2.INTER_AREA).astype(np.float32)/127.5-1
a=cv2.resize(aux,(2048,2048),interpolation=cv2.INTER_AREA)>127;del normal,aux
# Source only actual visible mask; direct mature medial-axis+EDT and normalized curvature profiles.
t=time.perf_counter();skel,D=medial_axis(a,return_distance=True,rng=199);skel&=a
_,inds=distance_transform_edt(~skel,return_indices=True);iy,ix=inds;yy,xx=np.nonzero(a);cy=iy[yy,xx];cx=ix[yy,xx];rad=np.maximum(D[cy,cx],1.);dx=(xx-cx)/rad;dy=(yy-cy)/rad
native=s[yy,xx];extent=np.sqrt(dx*dx+dy*dy);e=np.stack([dx,-dy],axis=-1).astype(np.float32);e/=np.maximum(1,np.linalg.norm(e,axis=-1,keepdims=True))
def rel(p,n):return 1-float(np.sum((p-n)**2,dtype=np.float64)/np.sum(n*n,dtype=np.float64))
def c(a,b):
 a=a-a.mean(0);b=b-b.mean(0);d=np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0);return ((a*b).sum(0)/np.maximum(d,1e-12)).tolist()
# Compare fixed outward physical GL orientation, source raw-y alternative (diagnostic only), and one scalar gauge.
rows=[]
for name,p in [('outward_GL',e),('outward_raw_Y',e*np.array([1,-1])),('inward_GL',-e),('inward_raw_Y',e*np.array([-1,1]))]:
 gain=float(np.sum(p*native,dtype=np.float64)/max(1e-12,np.sum(p*p,dtype=np.float64)));dot=np.sum(p*native,axis=1)/(np.maximum(np.linalg.norm(p,axis=1)*np.linalg.norm(native,axis=1),1e-6));sel=(np.linalg.norm(p,axis=1)>.25)&(np.linalg.norm(native,axis=1)>.15)
 rows.append(dict(orientation=name,fixed_cylinder_source_xy_explained=rel(p,native),source_fit_scalar_gain=gain,scaled_source_xy_explained=rel(p*gain,native),signed_xy_correlation=c(p,native),direction_dot_median=float(np.median(dot[sel])) if sel.any() else None,qualified_direction_count=int(sel.sum())))
# Quantify actual repeated/symmetric alpha structure geometrically via image phase relation, not claimed codec.
# Exact source bounding extent: only metal ornament foreground, identify broad horizontal rows support via occupied row projections.
count=a.sum(1);ys=np.flatnonzero(count>4);groups=np.split(ys,np.flatnonzero(np.diff(ys)>1)+1);bands=[]
for g in groups:
 if len(g)<16:continue
 y0,y1=int(g[0]),int(g[-1])+1;q=a[y0:y1];xx0=np.flatnonzero(q.any(0));x0,x1=int(xx0[0]),int(xx0[-1])+1;p=q[:,x0:x1];flip=p[:,::-1];iou=float((p&flip).sum()/max(1,(p|flip).sum()));ac=np.fft.irfft(np.abs(np.fft.rfft(p.astype(np.float32),axis=1))**2,n=p.shape[1],axis=1).sum(0);ac=ac/max(ac[0],1e-12);lo=max(10,p.shape[1]//10);hi=p.shape[1]//2
 j=int(np.argmax(ac[lo:hi])+lo) if hi>lo else 0;bands.append(dict(bbox=[x0,y0,x1-x0,y1-y0],horizontal_mirror_source_iou=iou,best_nontrivial_x_shift=j,periodic_overlap_fraction=float(ac[j]) if j else None,visible_texels=int(p.sum())))
write_json(R/'window_actual_medial_geometry.json',dict(source_slots={i:dict(path=str(p),sha=sha(p)) for i,p in files.items()},analysis_shape=[2048,2048],source_visible=int(a.sum()),actual_skeleton_count=int(skel.sum()),native_xy_energy=float(np.mean(np.sum(native*native,axis=-1))),source_cross_section_radius_quantile=np.quantile(rad,[.05,.25,.5,.75,.95]).tolist(),actual_source_cylinder_direction_diagnostics=rows,source_actual_mirror_period_bands=bands,actual_seconds=time.perf_counter()-t,scope='Visible source alpha only; original skimage medial_axis + SciPy EDT, one simple convex cylinder geometric diagnostic. Source raw normals are actual; orientation alternatives diagnostic, not parameter scan. No final reconstruction or source-free code.'))
print('WINDOW GEOMETRY',rows,bands,flush=True)
