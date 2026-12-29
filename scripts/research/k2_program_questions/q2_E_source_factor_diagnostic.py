"""Anonymous source-only E physical factor audit, independent of true program labels."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import restrict_cpu,write_json,sha
restrict_cpu();cv2.setNumThreads(2)
P=ROOT/'artifacts/tmp_probes/k2_authentic_holdout_20261229/observations/sample_E_2048.npz'
assert sha(P)=='4d212cc2e7f9b51eaf6e66682e28b8d8a7b252cb2ed1407be683360a0650c4c2'
O=ROOT/'artifacts/tmp_probes/k2_three_questions_20261229/E_source_factor_diagnostic_corrected';O.mkdir(exist_ok=False)
with np.load(P) as z:a={k:z[k] for k in z.files}
N=a['ao'].shape[0];assert N==2048
M=a['ao']<.6;pad=64
mp=np.pad(M.astype('u1'),pad,mode='wrap')
sd=cv2.distanceTransform(1-mp,cv2.DIST_L2,5)-cv2.distanceTransform(mp,cv2.DIST_L2,5)
sd=sd[pad:-pad,pad:-pad];gx=cv2.Sobel(sd,cv2.CV_32F,1,0,ksize=3)*.125;gy=cv2.Sobel(sd,cv2.CV_32F,0,1,ksize=3)*.125
g=np.hypot(gx,gy);gx/=np.maximum(g,1e-6);gy/=np.maximum(g,1e-6)
nx=a['nx'];ny=a['ny'];z=np.sqrt(np.maximum(.025,1-nx*nx-ny*ny));sx=np.clip(nx/z,-4,4);sy=np.clip(ny/z,-4,4)
rgb=a['albedo'];lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);lum=lin@np.array([.2126,.7152,.0722],np.float32)
proj=[sx*gx+sy*gy,sx*gx-sy*gy]
edges=np.arange(-40,42,2,dtype=np.float32);idx=np.clip(np.searchsorted(edges,sd,side='right')-1,0,len(edges)-2)
prof=[];pred=[]
for k in range(len(edges)-1):
    m=(idx==k);v=g[m]>.1
    if not m.any():
        prof.append(dict(bin=[float(edges[k]),float(edges[k+1])],texels=0,valid=False,mean_albedo_linear=[0.,0.,0.],mean_ao=None,source_mean_slope_boundary_xy=0.,source_mean_slope_boundary_x_yflipped=0.,source_slope_rms=None));continue
    rr=dict(bin=[float(edges[k]),float(edges[k+1])],texels=int(m.sum()),mean_albedo_linear=[float(x) for x in np.mean(lin[m],axis=0)],mean_ao=float(a['ao'][m].mean()),source_mean_slope_boundary_xy=float(proj[0][m][v].mean()) if v.any() else 0.,source_mean_slope_boundary_x_yflipped=float(proj[1][m][v].mean()) if v.any() else 0.,source_slope_rms=float(np.sqrt(np.mean((sx[m]**2+sy[m]**2)))))
    prof.append(rr)
for sign,key in [(1,'source_mean_slope_boundary_xy'),(-1,'source_mean_slope_boundary_x_yflipped')]:
    mean=np.array([x[key] for x in prof],np.float32)[idx];px=mean*gx;py=sign*mean*gy
    local=(abs(sd)<24)
    pred.append(dict(y_sign=sign,whole_slope_energy_explained=float(1-(np.sum((sx-px)**2+(sy-py)**2)/(np.sum(sx**2+sy**2)+1e-12))),boundary24_slope_energy_explained=float(1-(np.sum(((sx-px)**2+(sy-py)**2)[local])/(np.sum((sx**2+sy**2)[local])+1e-12)))))
base=np.array([x['mean_albedo_linear'] for x in prof],np.float32)[idx];delta=lin-base;ld=delta@np.array([.2126,.7152,.0722],np.float32)
bound=abs(sd)<24;interior=(sd>24);lags=[]
for L in (1,2,4,8,16,32,64):
    v=[]
    for axis in (1,0):
        m=interior&np.roll(interior,L,axis=axis)
        x=ld[m];y=np.roll(ld,L,axis=axis)[m]
        v.append(float(np.corrcoef(x,y)[0,1]))
    lags.append(dict(lag=L,inside_albedo_residual_x=v[0],inside_albedo_residual_y=v[1]))
out=dict(status='ACTUAL_ANONYMOUS_SOURCE_FACTOR_DIAGNOSTIC_NOT_ENCODER',source_observation_sha=sha(P),actual_AO_low_geometry_fraction=float(M.mean()),actual_native_distance_bins=prof,actual_source_physical_slope_projected_geometry=pred,actual_whole_linear_RGB_variance_explained_by_signed_AO_distance=float(1-np.sum(delta*delta)/(np.sum((lin-lin.mean((0,1)))**2)+1e-12)),actual_near_boundary_24px_coverage=float(bound.mean()),actual_interior_grain_support=float(interior.mean()),actual_interior_grain_lag_correlations=lags,scope='Source-only actual original canonical PBR and OpenCV periodic-padded signed distance; both y orientations listed, no truth program or evaluation score. Conditional means are not a codec and do not prove visual pass.')
write_json(O/'actual_source_factor_diagnostic.json',out)
print('ACTUAL E SOURCE',out['actual_AO_low_geometry_fraction'],out['actual_whole_linear_RGB_variance_explained_by_signed_AO_distance'],pred,flush=True)
print('GRAIN',lags,flush=True)
