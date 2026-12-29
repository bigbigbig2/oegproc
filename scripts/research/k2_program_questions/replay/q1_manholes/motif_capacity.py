from pathlib import Path
import sys,json
import numpy as np,cv2
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_joint_source_motifs_20261229/mat199'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import canonical_source,restrict_cpu
import audit
restrict_cpu();cv2.setNumThreads(2)
_,_,s=canonical_source(199);h,w=s['nx'].shape;x,y,_=audit.slope(s);active=np.load(W/'actual_active.npy');alpha=s['aux'];m=active&(alpha>.45)
g=json.loads((W/'motif_source_geometry.json').read_text());cx,cy=g['center_xy'];sign=g['source_normal_y_sign'];y=y*sign
yy,xx=np.mgrid[:h,:w].astype(np.float32);dx=xx-cx;dy=yy-cy;rad=np.hypot(dx,dy);co=dx/np.maximum(rad,1);si=dy/np.maximum(rad,1);rb=np.floor(rad+.5).astype(np.int32);M=int(rb.max()+1)
# actual phase-distance coincidence strength; normalized local source signed-slope evidence.
phase=[];projs=[];near=[]
for f in g['actual_grid_families']:
 a=np.deg2rad(f['fitted_angle_deg']);cs=np.cos(a);sn=np.sin(a);p=f['actual_source_period'];z=(dx*cs+dy*sn-f['phase'])/p;u=((z+.5)%1.-.5)*p;phase.append((z%1.).astype(np.float32));near.append(np.abs(u)<6)
 projs.append(np.abs(x*cs+y*sn))
num=cv2.blur((np.minimum(projs[0],2)*near[0]+np.minimum(projs[1],2)*near[1]).astype(np.float32),(49,49))
den=cv2.blur((near[0].astype(np.float32)+near[1]).astype(np.float32),(49,49));e=num/np.maximum(.02,den)
area=rad<515
q=np.rint(np.clip(e/.65,0,1)*255).astype(np.uint8);q[~area]=0
otsu,_=cv2.threshold(q[area].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
mask=((q>otsu)&area).astype(np.uint8);mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(55,55)));mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
ct,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);ct=max(ct,key=cv2.contourArea);poly=cv2.approxPolyDP(ct,5,True);region=np.zeros((h,w),np.uint8);cv2.fillPoly(region,[poly],1);reg=region.astype(bool)&area
# Source audit of radial and lattice phase conditional fields, no evaluation.
rv=x*co+y*si;tv=-x*si+y*co
lin=lambda a:np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
fields=np.concatenate([np.stack([rv,tv],-1),lin(s['albedo']),s['metal'][:,:,None]],axis=-1).astype(np.float32)
def radial_model():
 c=np.bincount(rb[m],minlength=M);p=[]
 for j in range(6):
  t=np.bincount(rb[m],weights=fields[:,:,j][m],minlength=M);v=t/np.maximum(c,1);p.append(v)
 return np.stack(p,-1).astype(np.float32)[rb]
base=radial_model();orig=np.stack([x,y],2)
def xy(a):return np.stack([a[:,:,0]*co-a[:,:,1]*si,a[:,:,0]*si+a[:,:,1]*co],-1)
pred0=xy(base);res=orig-pred0
# Unit-cell conditional actual source mean of vector slope residual in fixed global tangent coordinates, and source color/metal residual.
F=np.concatenate([res,fields[:,:,2:]-base[:,:,2:]],axis=2)
B=80;iy=np.floor(phase[1]*B).astype(np.int32)%B;ix=np.floor(phase[0]*B).astype(np.int32)%B;ids=iy*B+ix
valid=reg&m;cnt=np.bincount(ids[valid],minlength=B*B);cell=np.stack([np.bincount(ids[valid],weights=F[:,:,k][valid],minlength=B*B)/np.maximum(cnt,1) for k in range(6)],-1).astype(np.float32).reshape(B,B,6)
add=cell[iy,ix]*reg[:,:,None];pred=pred0+add[:,:,:2];cm_res=F[:,:,2:]-add[:,:,2:]
def cap(src,err,sel):return 1-float(np.sum(err[sel]*err[sel])/max(1e-20,np.sum(src[sel]*src[sel])))
# Physical shape contribution in actual source valid visible region. Color & metal after subtract mean.
e0=cap(orig,orig-pred0,m);e1=cap(orig,orig-pred,m);eg=cap(orig,orig-pred,valid);ring=m&(rad>515)&(rad<650);er=cap(orig,orig-pred0,ring)
cm=fields[:,:,2:];mean=cm[m].mean(0);o=cm-mean
ev=1-np.sum(cm_res[m]**2,axis=0)/np.maximum(1e-12,np.sum(o[m]**2,axis=0))
C=cm_res[m][::4];sd=np.sqrt(np.mean(C*C,axis=0));C0=C/np.maximum(sd,1e-7);u,sv,v=np.linalg.svd(C0,full_matrices=False);vfrac=(sv**2/np.sum(sv**2)).tolist()
# source-only low frequency of joint source weathering after common geometry
f=cm_res/np.maximum(sd,1e-7);validf=m.astype(np.float32);rates=[]
for N in (128,256,384):
 z=cv2.resize(f*validf[:,:,None],(N,N),interpolation=cv2.INTER_AREA);a=cv2.resize(validf,(N,N),interpolation=cv2.INTER_AREA);z/=np.maximum(a[:,:,None],1e-7);rec=cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR);rates.append(dict(grid=N,normalized_residual_variance_capture=float(1-np.sum((f-rec)[m]**2)/np.sum(f[m]**2))))
report=dict(source_grid_shape_area=int(reg.sum()),source_visible_grid_px=int(valid.sum()),actual_source_support_threshold=int(otsu),actual_source_support_polygon=poly.reshape(-1,2).tolist(),actual_source_radial_normal_energy_fraction=e0,actual_source_ring_only_normal_energy_fraction=er,actual_source_joint_radial_lattice_normal_energy_fraction=e1,actual_source_lattice_visible_normal_energy_fraction=eg,actual_source_RGB_linear_metal_variance_capture=ev.tolist(),source_weathering_normalized_pca_variance_fractions=vfrac,source_weathering_low_frequency_capacity=rates,source_cell_occupied_bins=int((cnt>0).sum()),source_cell_shared_periodic_bins=B*B,source_scope='Oracle source-only coordinate fitting and joint mean; no paid candidate or visual claim.')
(W/'source_motif_capacity.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
# display mask and source geometry only
out=np.stack([np.clip(mag if False else np.hypot(x,y)/2,0,1)]*3,-1);out[reg,1]=np.clip(out[reg,1]+.45,0,1)
cv2.imwrite(str(W/'source_actual_lattice_support.png'),np.rint(cv2.resize(out,(768,768))[:,:,::-1]*255).astype(np.uint8))
