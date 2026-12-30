"""Source-only stationarity diagnostic of actual top10 direct paid normal groups; no synthesis."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1")
import ctypes,json,hashlib,time
from pathlib import Path
import cv2,numpy as np
from scipy import fft
ROOT=Path(r"D:\oegproc")
F=ROOT/"scripts/research/k2_scene_budget_frontier/actual_scene_paid_field_frontier_receipt.json"
I=ROOT/"artifacts/gate_reports/k2_intrinsic_relief_20261228/C35_source_variants/actual_source_slot_inventory.json"
S=ROOT/"artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source"
OUT=ROOT/"artifacts/tmp_probes/k2_scene_normal_stochastic_eligibility_20261230"
G=32;T=256;cv2.setNumThreads(2)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
def js(p,q):
 m=(p+q)/2
 return float(.5*np.sum(p*np.log2(np.maximum(p,1e-20)/np.maximum(m,1e-20)))+.5*np.sum(q*np.log2(np.maximum(q,1e-20)/np.maximum(m,1e-20))))
def corr(a,b):
 a=np.array(a);b=np.array(b)
 if a.std()<1e-14 or b.std()<1e-14:return None
 return float(np.corrcoef(a,b)[0,1])
def qs(x):return list(map(float,np.quantile(x,[.1,.5,.9])))
def blockmean(a):
 return a.reshape(16,16,16,16).mean((1,3)).ravel()
fx,fy=np.meshgrid(fft.fftfreq(T),fft.fftfreq(T));rad=np.hypot(fx,fy);ang=np.mod(np.arctan2(fy,fx),np.pi)
binr=np.digitize(rad,[1/32,1/16,1/8,1/4]);bina=np.minimum((ang/np.pi*8).astype("i4"),7);bins=(binr*8+bina).ravel()
win=np.outer(np.hanning(T),np.hanning(T)).astype("f4")
def core(x):return x[G:G+T,G:G+T]
def tile(a,y,x,wrap):
 h,w=a.shape[:2];yy=np.arange(y-G,y+T+G);xx=np.arange(x-G,x+T+G)
 yy=yy%h if wrap else np.clip(yy,0,h-1);xx=xx%w if wrap else np.clip(xx,0,w-1)
 a=np.asarray(a[np.ix_(yy,xx)])
 nx=a[:,:,3];ny=a[:,:,4];nz=np.sqrt(np.maximum(1-nx*nx-ny*ny,0))
 floor=np.maximum(nz,.1)
 p=np.stack([-nx/floor,ny/floor],-1)
 lo=cv2.GaussianBlur(p,(0,0),8);r=core(p-lo);h2=core(p-cv2.GaussianBlur(p,(0,0),2));low=core(lo)
 rsq=np.sum(r*r,axis=-1);hsq=np.sum(h2*h2,axis=-1);energy=float(np.mean(rsq));hp2=float(np.mean(hsq))
 pv=core(p);pvar=float(np.mean(np.sum(pv*pv,axis=-1)));lowvar=float(np.mean(np.sum(low*low,axis=-1)))
 eig=np.linalg.eigvalsh(np.cov(r.reshape(-1,2).T,bias=True));anis=float((eig[-1]-eig[0])/max(eig.sum(),1e-20))
 cov=np.cov(r.reshape(-1,2).T,bias=True);cov/=max(np.trace(cov),1e-20)
 z=r-r.mean((0,1));f=fft.fft2(z*win[:,:,None],axes=(0,1),workers=2);power=np.sum(np.abs(f)**2,axis=-1);power[0,0]=0
 sp=np.bincount(bins,weights=power.ravel(),minlength=40);sp/=max(sp.sum(),1e-20)
 v=power.ravel();n=max(1,len(v)//100);peak=float(np.partition(v,-n)[-n:].sum()/max(v.sum(),1e-20))
 v=rsq.ravel();n=len(v)//10;top=float(np.partition(v,-n)[-n:].sum()/max(v.sum(),1e-20))
 magnitude=np.sqrt(rsq/max(energy,1e-20));q=np.quantile(magnitude,[.5,.9,.99]);kurt=float(np.mean(rsq*rsq)/max(energy*energy,1e-20))
 # Phase-sensitive low support: actual source low slope magnitude and color gradient measured
 # against local 16px hp energy, not using any decoder-free conditioning as claimed performance.
 c=a[:,:,:3];c=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);lum=c@np.array([.2126,.7152,.0722],"f4")
 l=cv2.GaussianBlur(lum,(0,0),8);gy,gx=np.gradient(l);color=core(gx*gx+gy*gy)
 support=np.sum(low*low,axis=-1)
 return dict(rms=float(np.sqrt(energy)),hp2_rms=float(np.sqrt(hp2)),energy=energy,hp2_energy=hp2,total_slope_energy=pvar,low_energy=lowvar,anisotropy=anis,cov=cov.ravel(),spectrum=sp,peak=peak,top10pixel_energy=top,normalized_amp_q=q,kurtosis=kurt,nz_floor_fraction=float(np.mean(core(nz)<.1))),blockmean(rsq),blockmean(support),blockmean(color)
def main():
 f=json.loads(F.read_text());inv={x["im_id"]:x for x in json.loads(I.read_text())["rows"]};top=f["remaining_physical_field_concentration"]["normal_XY"]["top10_groups"];gs={x["group"] for x in top}
 slots=[]
 for r in f["actual_per_unique_blob_field_ledger"]:
  if set(r["group_owners"])<=gs and "normal_XY" in r["field_cost_B"] and r["slot"] is not None:
   assert len(r["group_owners"])==1
   sid=r["slot"];sr=inv[sid];assert sr["role"]=="ddna"
   mi=min(sr["referencing_materials"]);assert r["slot_layout"]["native_wh"]==sr["native_hw"][::-1]
   slots.append(dict(slot=sid,group=r["group_owners"][0],actual_paid_normal_B=r["field_cost_B"]["normal_XY"],actual_blob_SHA=r["SHA"],source_raw_SHA=sr["source_file_sha"],uri=sr["uri"],source_native_hw=sr["native_hw"],representative=mi,aliases=sr["referencing_materials"]))
 slots.sort(key=lambda v:-v["actual_paid_normal_B"]);assert len(slots)==13 and sum(x["actual_paid_normal_B"] for x in slots)==903704
 plan=dict(status="ACTUAL_FIXED_SOURCE_ONLY_TOP10_NORMAL_GROUPS",frontier_SHA=sha(F),inventory_SHA=sha(I),selected=slots,trial="All native 256 tiles with 32 halo, original GL normal XY-> image physical slope (-nx/nz,+ny/nz), Nz floor .1 as prior C38. True sigma8 low and sigma2 high. Opaque tiling raw slot wrap; object atlas clamp. Residual spectral 5 radial x8 axial angle bins, Hann, normalized, also top1% spectral bin energy, local vector covariance. Whole-tile checkerboard train vs heldout JS distance, normalized amplitude and spatial concentration. Correlations low slope and representative color gradient vs local 16^2 residual energy. No physical/visual acceptance threshold, no phase swap/render/code.",actual_scene_B=f["actual_pack"]["B"],target_0025_B=f["target_0025_B"])
 dump(OUT/"fixed_preregister.json",plan)
 results=[]
 for row in slots:
  st=time.perf_counter();mi=row["representative"];path=S/f"mat_{mi:03}.npy";m=json.loads((S/f"mat_{mi:03}.json").read_text())
  assert m["actual_source_slots"][str(row["slot"])]==row["source_raw_SHA"] and sha(path)==m["file_sha256"]
  a=np.load(path,mmap_mode="r");h,w=a.shape[:2];assert [h,w]==row["source_native_hw"]
  wrap=row["uri"].startswith("textures/shared/tiling/")
  vals=[];train=[];ener=[];low=[];color=[]
  for y in range(0,h,T):
   for x in range(0,w,T):
    v,e,l,c=tile(a,y,x,wrap);vals.append(v);train.append((y//T+x//T)%2==0);ener.extend(e);low.extend(l);color.extend(c)
  train=np.array(train);sp=np.array([v["spectrum"] for v in vals]);cv=np.array([v["cov"] for v in vals]);base=sp[train].mean(0);base/=max(base.sum(),1e-20);test=sp[~train].mean(0);test/=max(test.sum(),1e-20)
  rms=np.array([v["rms"] for v in vals]);en=np.square(rms);topn=max(1,int(np.ceil(len(en)*.1)));amp=qs(rms)
  result=row|dict(actual_source_native_SHA=m["file_sha256"],tile_count=len(vals),holdout_tiles=int((~train).sum()),source_policy="periodic shared texture" if wrap else "nonperiodic atlas, complete rectangle, not actual UV support",residual_sigma8_rms_p10_p50_p90=amp,amplitude_p90_p10_ratio=amp[-1]/max(amp[0],1e-20),hp2_rms_p10_p50_p90=qs([v["hp2_rms"] for v in vals]),residual_sigma8_energy_fraction_total_slope=float(sum(v["energy"] for v in vals)/max(sum(v["total_slope_energy"] for v in vals),1e-20)),hp2_energy_fraction_total_slope=float(sum(v["hp2_energy"] for v in vals)/max(sum(v["total_slope_energy"] for v in vals),1e-20)),top10pct_tile_energy_fraction=float(np.partition(en,-topn)[-topn:].sum()/max(en.sum(),1e-20)),within_tile_top10pct_pixel_energy_p10_p50_p90=qs([v["top10pixel_energy"] for v in vals]),normalized_magnitude_q50_q90_q99_across_tile_p10_p50_p90=np.quantile(np.array([v["normalized_amp_q"] for v in vals]),[.1,.5,.9],axis=0).tolist(),residual_kurtosis_p10_p50_p90=qs([v["kurtosis"] for v in vals]),anisotropy_p10_p50_p90=qs([v["anisotropy"] for v in vals]),spectral_top1pct_bin_fraction_p10_p50_p90=qs([v["peak"] for v in vals]),spectral_heldout_JSD_p10_p50_p90=qs([js(v,base) for v in sp[~train]]),spectral_train_holdout_mean_JSD=js(base,test),covariance_heldout_Frobenius_p10_p50_p90=qs(np.linalg.norm(cv[~train]-cv[train].mean(0),axis=1)),low_slope_energy_local16_hp8_corr=corr(ener,low),representative_color_gradient_local16_hp8_corr=corr(ener,color),nz_clamped_fraction=float(np.mean([v["nz_floor_fraction"] for v in vals])),seconds=time.perf_counter()-st)
  results.append(result);dump(OUT/f"slot{row['slot']}_receipt.json",result)
  print(row["slot"],row["group"],row["actual_paid_normal_B"],"amp",result["amplitude_p90_p10_ratio"],"top10",result["top10pct_tile_energy_fraction"],"JS",result["spectral_heldout_JSD_p10_p50_p90"],"peak",result["spectral_top1pct_bin_fraction_p10_p50_p90"],"lowcorr",result["low_slope_energy_local16_hp8_corr"],flush=True)
 dump(OUT/"actual_top10_source_stationarity_receipt.json",dict(status="ACTUAL_COMPLETE_TOP10_GROUPS_13_UNIQUE_NORMAL_SLOTS",prereg_SHA=sha(OUT/"fixed_preregister.json"),source_rows=results,actual_fee_B=sum(r["actual_paid_normal_B"] for r in results),actual_optimistic_scene_after_all_13_normals_zero_B=plan["actual_scene_B"]-903704,actual_optimistic_remaining_gap_0025_B=plan["actual_scene_B"]-903704-plan["target_0025_B"],scope="Statistics only; necessary but not sufficient for visual stochastic replaceability. No exact author phase retained/replaced, no allocation assumptions, no actual code or visual result."))
if __name__=="__main__":main()
