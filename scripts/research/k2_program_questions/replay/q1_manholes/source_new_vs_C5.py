from pathlib import Path
import sys,json
import numpy as np,cv2
from scipy.ndimage import gaussian_filter1d
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_joint_source_motifs_20261229/mat199'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'scripts/research/k2_shape_group')]
from common import canonical_source,restrict_cpu
import audit,shape_group as old
restrict_cpu();cv2.setNumThreads(2)
_,_,s=canonical_source(199);h,w=s['nx'].shape;x,y,_=audit.slope(s);active=np.load(W/'actual_active.npy');m=active&(s['aux']>.45)
g=json.loads((W/'motif_source_geometry.json').read_text());d=json.loads((W/'source_motif_capacity.json').read_text());cx,cy=g['center_xy'];sign=g['source_normal_y_sign'];y=y*sign
yy,xx=np.mgrid[:h,:w].astype(np.float32);dx=xx-cx;dy=yy-cy;rad=np.hypot(dx,dy);co=dx/np.maximum(rad,1);si=dy/np.maximum(rad,1);rb=np.floor(rad+.5).astype(np.int32);M=int(rb.max()+1);theta=(np.arctan2(dy,dx)%(2*np.pi)).astype(np.float32)
src=np.stack([x,y],2);radvec=np.stack([x*co+y*si,-x*si+y*co],2)
def xy(a):return np.stack([a[:,:,0]*co-a[:,:,1]*si,a[:,:,0]*si+a[:,:,1]*co],-1)
def ecap(pred,sel):
 a=src[sel];b=pred[sel];return float(1-np.sum((a-b)**2)/max(1e-20,np.sum(a*a)))
# Original C5 actual source-independent decoded candidate, source-only comparison for new mechanism scope; no evaluator.
# Keep generated decoder JXL cache in isolated directory by overriding old W.
ow=W/'old_C5_decode';ow.mkdir(exist_ok=True);old.W=ow;p=ROOT/'artifacts/tmp_probes/k2_directional_20261228/mat199_shape_group.oeggrp';o=old.parse(p.read_bytes(),'audit_');r=old.decode_region(o,(0,0,w,h));ox,oy,_=audit.slope(r);oldpred=np.stack([ox,oy*sign],2)
print('OLD C5 actual source slope captures',ecap(oldpred,m),flush=True)
# Physically aligned source radial signed profiles, fit per-angle source radial displacement and strength independently per known source ring group.
ANG=128;RR=720;pol=cv2.warpPolar(radvec,(RR,ANG*8),(float(cx),float(cy)),RR,cv2.WARP_POLAR_LINEAR|cv2.INTER_LINEAR)
pol=pol.reshape(ANG,8,RR,2).mean(1)
mapping=np.zeros((h,w,2),np.float32);rows=[]
for lo,hi in ((519,550),(568,608),(611,639)):
 rr=np.arange(lo,hi,dtype=np.float32);ss=pol[:,lo:hi,:];ref=ss.mean(0);shifts=np.zeros(ANG,np.float32);gain=np.ones(ANG,np.float32)
 # Actual source only alignment: amplitudes and shift shared across all native radial samples in each angular sector.
 for k in range(2):
  for i in range(ANG):
   a=ss[i];best=None
   for shift in np.arange(-6,6.01,.5):
    z=np.stack([np.interp(rr-shift,rr,ref[:,j],left=0,right=0) for j in range(2)],1);t=float(np.clip(np.sum(a*z)/max(1e-8,np.sum(z*z)),0,3));err=float(np.mean((a-t*z)**2))
    if best is None or err<best[0]:best=(err,shift,t)
   shifts[i]=best[1];gain[i]=best[2]
  if k==0:
   z=[]
   for i in range(ANG):
    if gain[i]>.15:z.append(np.stack([np.interp(rr+shifts[i],rr,ss[i,:,j],left=0,right=0) for j in range(2)],1)/gain[i])
   ref=np.mean(z,axis=0).astype(np.float32)
 # angle-space source gain/displacements with finite wrap, linearly sampled.
 a=(theta/(2*np.pi)*ANG-.5).astype(np.float32);ix=np.floor(a).astype(np.int32);t=a-ix;gg=gain[ix%ANG]*(1-t)+gain[(ix+1)%ANG]*t;sh=shifts[ix%ANG]*(1-t)+shifts[(ix+1)%ANG]*t
 # Actual radial evaluation with width guards to avoid overlap.
 q=(rad>=lo-6)&(rad<=hi+5);r0=rad[q]-sh[q];v=np.stack([np.interp(r0,rr,ref[:,j],left=0,right=0) for j in range(2)],-1)*gg[q,None];mapping[q]+=v.astype(np.float32)
 rows.append(dict(source_radial_group=[lo,hi],actual_shift_q=np.quantile(shifts,[0,.1,.5,.9,1]).tolist(),actual_gain_q=np.quantile(gain,[0,.1,.5,.9,1]).tolist(),actual_reference_profile_energy=float(np.sum(ref*ref))))
pred0=xy(mapping);ring=m&(rad>515)&(rad<650)
print('RADIAL WARP ring',ecap(pred0,ring),'total',ecap(pred0,m),flush=True)
# Source true non-radial local grid support. Compute shared periodic source motif and actual per-cell local amplitude from source physical vector slope projections.
reg=np.zeros((h,w),np.uint8);cv2.fillPoly(reg,[np.asarray(d['actual_source_support_polygon'],np.int32)],1);reg=reg.astype(bool)&(rad<515);valid=reg&m
B=80;coords=[]
for f in g['actual_grid_families']:
 a=np.deg2rad(f['fitted_angle_deg']);coords.append(((dx*np.cos(a)+dy*np.sin(a)-f['phase'])/f['actual_source_period']).astype(np.float32))
ix=np.floor((coords[0]%1)*B).astype(np.int32)%B;iy=np.floor((coords[1]%1)*B).astype(np.int32)%B;ids=iy*B+ix;R=src-pred0;n=np.bincount(ids[valid],minlength=B*B);mot=np.stack([np.bincount(ids[valid],weights=R[:,:,j][valid],minlength=B*B)/np.maximum(n,1) for j in range(2)],-1).astype(np.float32).reshape(B,B,2)
base=mot[iy,ix]
# Fixed sample lattice local source condition over actual full grid zone. 32x32 source pixels, source least-squares amplitude controlling same shared geometry, not new per-cell dense texture.
A=base*R;num=cv2.blur((A.sum(2)*valid).astype(np.float32),(63,63));den=cv2.blur(((base*base).sum(2)*valid).astype(np.float32),(63,63));gain=np.clip(num/np.maximum(den,1e-7),0,3)
# source gain coarse grid 64x64 over entire 2K, actual source grid sample (32px).
G=cv2.resize(gain,(64,64),interpolation=cv2.INTER_AREA);out=cv2.resize(G,(w,h),interpolation=cv2.INTER_LINEAR)
pred=pred0+base*out[:,:,None]*(rad<515)[:,:,None]
# Here actual source zero source support lies outside measured condition grid; no fixed radial gate.
ring_warp=ecap(pred0,ring);new=ecap(pred,m);newgrid=ecap(pred,valid)
rep=dict(actual_old_C5_B=p.stat().st_size,actual_old_C5_source_normal_fraction=ecap(oldpred,m),actual_old_C5_ring_fraction=ecap(oldpred,ring),actual_old_C5_grid_fraction=ecap(oldpred,valid),new_angular_warp_source_ring_fraction=ring_warp,new_angular_warp_source_total_fraction=ecap(pred0,m),new_radial_and_spatial_grid_source_total_fraction=new,new_grid_source_fraction=newgrid,source_ring_rows=rows,source_grid_gain_q=np.quantile(out[valid],[0,.1,.5,.9,1]).tolist(),source_grid_actual_condition_resolution=[64,64],scope='Source-only diagnostic of new angular registration and non-radial condition versus actual old C5; not paid candidate, no visual result.')
(W/'source_new_vs_C5.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
