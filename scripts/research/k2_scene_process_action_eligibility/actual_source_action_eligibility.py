"""Real source-only trowel/tool-action eligibility, not a codec or visual test."""
import os,ctypes,hashlib,json,time
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
from pathlib import Path
import cv2,numpy as np
from scipy.stats import spearmanr
R=Path("D:/oegproc")
W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
S=R/"artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source"
P=W/"actual_action_source_preregister.json"
T=256; H=32; B=16
cv2.setNumThreads(2)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def mean(a):
    if a.ndim==2:return a.reshape(T//B,B,T//B,B).mean((1,3))
    return a.reshape(T//B,B,T//B,B,a.shape[-1]).mean((1,3))
def sf(x,y):
    if np.std(x)<1e-10 or np.std(y)<1e-10:return None
    return float(spearmanr(x,y).statistic)
def tile(a,y,x):
    h,w=a.shape[:2]; iy=(np.arange(y-H,y+T+H)%h);ix=(np.arange(x-H,x+T+H)%w)
    v=np.asarray(a[np.ix_(iy,ix)]);nx=v[...,3];ny=v[...,4]
    nz=np.sqrt(np.maximum(1-nx*nx-ny*ny,0));den=np.maximum(nz,.1)
    slopes=np.stack([-nx/den,ny/den],axis=-1)
    low=cv2.GaussianBlur(slopes,(0,0),2)
    hp=(slopes-low)[H:H+T,H:H+T]; lp=low[H:H+T,H:H+T]
    co=mean(np.stack([hp[...,0]**2,hp[...,1]**2,hp[...,0]*hp[...,1]],-1))
    e=co[...,0]+co[...,1]; safe=np.maximum(e,1e-10)
    anis=np.hypot(co[...,0]-co[...,1],2*co[...,2])/safe
    c=v[H:H+T,H:H+T]
    rgb=np.where(c[...,:3]<=.04045,c[...,:3]/12.92,((c[...,:3]+.055)/1.055)**2.4)
    lum=rgb@np.array([.2126,.7152,.0722],np.float32)
    return np.stack([np.log(safe),np.log(np.maximum(mean(np.sum(lp*lp,axis=-1)),1e-10)),anis,(co[...,0]-co[...,1])/safe,2*co[...,2]/safe,mean(c[...,6]),mean(lum),mean(c[...,5]),mean(c[...,8])],-1)
def heldout(x,y,train):
    tr=x[train]; te=x[~train]; a=y[train]; b=y[~train]
    base=float(np.mean((b-a.mean())**2));var=float(np.var(y))
    if var<1e-12 or base<1e-14:return {"source_variance":var,"heldout_gain":None}
    mu=tr.mean(0);std=np.maximum(tr.std(0),1e-8)
    fit=np.linalg.lstsq(np.column_stack([np.ones(len(tr)),(tr-mu)/std]),a,rcond=1e-7)[0]
    pred=np.column_stack([np.ones(len(te)),(te-mu)/std])@fit
    err=float(np.mean((b-pred)**2))
    return {"source_variance":var,"train_mean_heldout_MSE":base,"fitted_heldout_MSE":err,"heldout_gain":1-err/base}
def contours(field,high):
    q=float(np.quantile(field,.75 if high else .25))
    mask=((field>=q) if high else (field<=q)).astype(np.uint8)*255
    cs,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    lengths=[len(c) for c in cs];points=sum(lengths);fits=[];border=0;eligible=0;errors=0
    for c in cs:
      v=c[:,0,:].astype(np.float32);n=len(v)
      if np.any(v[:,0]==0) or np.any(v[:,1]==0) or np.any(v[:,0]==field.shape[1]-1) or np.any(v[:,1]==field.shape[0]-1):border+=n;continue
      if n<12:continue
      eligible+=1
      try:
       (cx,cy),(dx,dy),theta=cv2.fitEllipse(np.ascontiguousarray(v[::2].reshape(-1,1,2)))
       if min(dx,dy)<1e-6 or not np.all(np.isfinite([cx,cy,dx,dy,theta])):continue
       uv=v[1::2]-[cx,cy]; t=np.deg2rad(theta);u=uv[:,0]*np.cos(t)+uv[:,1]*np.sin(t);s=-uv[:,0]*np.sin(t)+uv[:,1]*np.cos(t)
       err=np.abs(np.sqrt((2*u/dx)**2+(2*s/dy)**2)-1)
       fits.append((n,float(np.median(err)),float(np.quantile(err,.9))))
      except cv2.error:errors+=1;continue
    top=sorted(fits,reverse=True)[:32]
    return {"source_level":q,"contour_count":len(cs),"total_boundary_points":points,"border_boundary_points":border,"eligible_fit_nonborder_count":eligible,"opencv_fit_errors":errors,"ellipse_fit_nonborder_count":len(fits),"top32_boundary_points":sum(v[0] for v in top),"top32_fraction_of_all_boundary_points":sum(v[0] for v in top)/max(points,1),"top32_holdout_radial_median_weighted":float(np.average([v[1] for v in top],weights=[v[0] for v in top])) if top else None,"top32_holdout_radial_p90_weighted":float(np.average([v[2] for v in top],weights=[v[0] for v in top])) if top else None}
def main():
    protocol=json.loads(P.read_text("utf-8")); rows=[]
    for q in protocol["mats"]:
      start=time.perf_counter();i=q["material"];p=S/f"mat_{i:03}.npy";h=sha(p);assert h==q["expected_source_SHA"]
      a=np.load(p,mmap_mode="r");height,width=a.shape[:2];assert list(a.shape)==q["native_shape"] and height%T==0 and width%T==0
      fields=np.zeros((height//B,width//B,9),np.float64)
      train=np.zeros(fields.shape[:2],bool)
      for y in range(0,height,T):
       for x in range(0,width,T):
        z=tile(a,y,x);target=np.s_[y//B:(y+T)//B,x//B:(x+T)//B];fields[target]=z;train[target]=(y//T+x//T)%2==0
      f=fields.reshape(-1,fields.shape[-1]);tr=train.ravel();assert q["alpha_mode"]=="OPAQUE" and np.all(np.isfinite(f))
      e=f[:,0];rough=f[:,5];lum=f[:,6];ao=f[:,7]
      envelope=cv2.GaussianBlur(fields[...,0],(0,0),1)
      row={**q,"actual_source_SHA":h,"actual_native_tiles":int(height//T*width//T),"source_16_block_count":int(len(f)),"source_roughness_variance":float(np.var(rough)),"source_slope_energy_roughness_spearman":sf(e,rough),"source_slope_energy_color_spearman":sf(e,lum),"source_slope_energy_AO_spearman":sf(e,ao),"source_slope_energy_low_slope_spearman":sf(e,f[:,1]),"source_rough_heldout_from_physical_slope":heldout(f[:,:5],rough,tr),"source_luminance_heldout_from_physical_slope":heldout(f[:,:5],lum,tr),"source_AO_heldout_from_physical_slope":heldout(f[:,:5],ao,tr),"source_coherence_median":float(np.median(f[:,2])),"source_coherence_p90":float(np.quantile(f[:,2],.9)),"source_envelope_low_contours":contours(envelope,False),"source_envelope_high_contours":contours(envelope,True),"seconds":time.perf_counter()-start}
      rows.append(row);print(i,row["name"],"rough correlation",row["source_slope_energy_roughness_spearman"],"heldout rough",row["source_rough_heldout_from_physical_slope"].get("heldout_gain"),"ellipse fractions",row["source_envelope_low_contours"]["top32_fraction_of_all_boundary_points"],row["source_envelope_high_contours"]["top32_fraction_of_all_boundary_points"],flush=True)
    result={"status":"SOURCE_ONLY_ACTION_PROCESS_ELIGIBILITY_ACTUAL","scope":"Actual canonical native physical source. No reconstruction, packet, compression, visual test, or acceptance; ellipse fit is a restricted diagnostic, not a universal curve lower bound. Atlas, tile wrapping and unknown tool histories remain caveats.","protocol_SHA":sha(P),"material_count":len(rows),"actual_old_group_total_B":sum(r["old_full_group_B"] for r in rows),"actual_current_exclusive_total_B":sum(r["current_exclusive_B"] for r in rows),"rows":rows}
    (W/"actual_source_action_eligibility.json").write_text(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
if __name__=="__main__":main()
