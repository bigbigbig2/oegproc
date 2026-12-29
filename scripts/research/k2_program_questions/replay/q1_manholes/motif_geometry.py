from pathlib import Path
import sys,json,math
import numpy as np,cv2
from scipy.signal import find_peaks
from scipy.optimize import minimize
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_joint_source_motifs_20261229/mat199'
sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief')]
from common import canonical_source,restrict_cpu
import audit
restrict_cpu();cv2.setNumThreads(2)
_,_,s=canonical_source(199);h,w=s['nx'].shape;x,y,_=audit.slope(s);active=np.load(W/'actual_active.npy');alpha=s['aux'];lum=s['albedo'].mean(2)
ct,_=cv2.findContours((alpha>.98).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);q=max(ct,key=cv2.contourArea);ell=cv2.fitEllipse(q);cx,cy=ell[0];rr=(ell[1][0]+ell[1][1])/4
yy,xx=np.mgrid[:h,:w].astype(np.float32);dx=xx-cx;dy=yy-cy;rad=np.sqrt(dx*dx+dy*dy);co=dx/np.maximum(rad,1);si=dy/np.maximum(rad,1)
mag=np.hypot(x,y)
# Source independent physical radial profile; sign from actual normal convention.
rb=np.floor(rad).astype(int);M=rb.max()+1
def prof(a,mask):
 n=np.bincount(rb[mask],minlength=M);tot=np.bincount(rb[mask],weights=a[mask],minlength=M);return tot/np.maximum(n,1)
profiles={}
for sign in (-1,1):
 rv=x*co+sign*y*si;t=-x*si+sign*y*co;v=prof(rv,active);g=prof(np.abs(rv),active)
 score=float(np.sum(v[450:700]**2))
 peaks,pr=find_peaks(g,prominence=.05,distance=4);profiles[str(sign)]=dict(score=score,peaks=[(int(k),float(g[k])) for k in peaks if 450<k<720])
 print('rad',sign,score,profiles[str(sign)]['peaks'],flush=True)
sign=max((-1,1),key=lambda z:profiles[str(z)]['score']);sy=y*sign
# Source actual line orientations from full source native tangent slope magnitude.
inner=rad<(.82*rr);edge=((mag>.24)&inner).astype(np.uint8)*255
lines=cv2.HoughLines(edge,1,np.pi/180,155)
if lines is None:raise RuntimeError('no grid')
theta=np.array([float(v[0][1]) for v in lines]);rho=np.array([float(v[0][0]) for v in lines]);print('hough theta',np.unique(np.round(np.rad2deg(theta)),return_counts=True),flush=True)
# Center source line phase analysis in central circle; initial angles strongest actual Hough lines in respective quadrant.
rows=[]
for i,a in enumerate((np.pi/4,3*np.pi/4)):
 dif=np.abs((theta-a+np.pi/2)%np.pi-np.pi/2);hist=np.bincount(np.rint(np.rad2deg(theta[dif<.25])).astype(int),minlength=181);th0=float(np.argmax(hist))*np.pi/180
 # exact source projection on angle, signed physical coupled slope. Exclude high tangential slopes from orthogonal family by weighting.
 m=inner&(mag>.10);X=dx[m][::2].astype(np.float64);Y=dy[m][::2].astype(np.float64);SX=x[m][::2].astype(np.float64);SY=sy[m][::2].astype(np.float64)
 def strength(t,p):
  cs=np.cos(t);sn=np.sin(t);z=(X*cs+Y*sn);p0=np.abs(SX*cs+SY*sn);pp=np.abs(-SX*sn+SY*cs);wt=np.clip(p0-.5*pp,0.,2.0);return abs(np.sum(wt*np.exp(2j*np.pi*z/p)))/max(1e-8,np.sum(wt))
 # Hough actual source rho spacings; search only source physical phase to identify periodic geometry, no output quality optimization.
 vals=[(strength(th0,p),p) for p in range(35,150,2)];v,p=max(vals)
 opt=minimize(lambda q:-strength(*q),(th0,p),method='Nelder-Mead',options={'maxiter':60,'xatol':.0001,'fatol':.00001})
 th,period=opt.x;cs=np.cos(th);sn=np.sin(th);z=X*cs+Y*sn;p0=np.abs(SX*cs+SY*sn);pp=np.abs(-SX*sn+SY*cs);wt=np.clip(p0-.5*pp,0.,2.0);phase=float(np.angle(np.sum(wt*np.exp(2j*np.pi*z/period)))/(2*np.pi)*period)
 rows.append(dict(actual_hough_angle_deg=float(np.rad2deg(th0)),fitted_angle_deg=float(np.rad2deg(th)),actual_source_period=float(period),phase=phase,source_phase_strength=float(-opt.fun),source_samples=len(X),initial_peak_score=v))
 print('GRID',rows[-1],flush=True)
data=dict(actual_alpha_fit_ellipse=ell,center_xy=[cx,cy],alpha_core_radius=rr,source_normal_y_sign=sign,radial=profiles,actual_grid_families=rows,actual_source_scope='Source geometry/physical projection only, no visual evaluator.')
(W/'motif_source_geometry.json').write_text(json.dumps(data,indent=2))
