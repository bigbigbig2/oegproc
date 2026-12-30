"""Fixed full native source oracle outputs; no independent camera/Judge information."""
import os,sys,json,time,gc,subprocess,hashlib
from pathlib import Path
import numpy as np,torch as t
from actual_cross_field_capacity import R,W,P,TILE,load_original,model_new,sha,dump
from oegproc.bc_tail import gpu_lock
# Resource control only: adaptive batch plus real physical GPU memory. The fixed
# native owner geometry, model and conversion remain unchanged.
class ResourcePaused(RuntimeError):pass
def physical_free_mib():
 out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),text=True)
 return int(out.strip().splitlines()[0])
def wait_headroom(initial=False):
 target=1280 if initial else 1024
 for _ in range(6):
  if not initial:t.cuda.empty_cache()
  physical=physical_free_mib()
  if initial:
   if physical>=target:return physical
  else:
   free,total=t.cuda.mem_get_info()
   if free>=1024*1024**2 and physical>=target:return physical
  time.sleep(2)
 raise ResourcePaused(f'Actual physical/CUDA external reserve below {target} MiB; yield GPU to user')
Q=W/"actual_cross_field_oracle_optics_preregister.json";CORE=128;HALO=64
def prep(a,y,x,d):
 h,w=a.shape[:2];iy=np.arange(y-HALO,y+CORE+HALO)%h;ix=np.arange(x-HALO,x+CORE+HALO)%w
 s=np.asarray(a[np.ix_(iy,ix)]).copy();assert s.shape==(TILE,TILE,9)
 s[...,:3]=np.where(s[...,:3]<=.04045,s[...,:3]/12.92,((s[...,:3]+.055)/1.055)**2.4)
 s[...,:3]=s[...,:3]*2-1;s[...,5:]=s[...,5:]*2-1
 idx=[3,4] if d==0 else [0,1,2];v=np.zeros((TILE,TILE,11),np.float32);v[...,:9]=s;v[...,idx]=0;v[...,9+d]=1
 return v
def convert(p,d):
 a=p.detach().float().cpu().numpy().transpose(0,2,3,1)[:,HALO:HALO+CORE,HALO:HALO+CORE].copy()
 if d==0:
  a=np.clip(a,-1,1);mag=np.linalg.norm(a,axis=-1,keepdims=True);a=a/np.maximum(mag,1)
 else:
  a=np.clip((a+1)*.5,0,1);a=np.where(a<=.0031308,12.92*a,1.055*np.power(a,1/2.4)-.055)
 assert np.all(np.isfinite(a));return a.astype(np.float32)
def main():
 pr=json.loads(Q.read_text());rec=json.loads((W/"actual_cross_field_training_complete.json").read_text());assert rec["protocol_SHA"]==sha(P)
 ck=W/"paired_final_weights.pt";assert sha(ck)==rec["actual_model_SHA"]["paired"]
 outdir=W/"actual_frozen_source_oracle_native";outdir.mkdir(exist_ok=True);records=[]
 t.cuda.set_per_process_memory_fraction(.52,0)
 with gpu_lock("oegproc-cross-field-oracle-full-native-20261230",timeout_sec=60):
  first_free=wait_headroom(initial=True)
  m=model_new(load_original());m.load_state_dict(t.load(ck,map_location="cuda",weights_only=True));m.eval()
  with t.no_grad():
   for row in pr["source_rows"]:
    i=row["material"];p=Path(row["source_path"]);assert sha(p)==row["source_file_SHA"]
    a=np.load(p,mmap_mode="r");h,w=a.shape[:2];assert list(a.shape)==row["native_shape"] and h%CORE==0 and w%CORE==0
    coords=[(y,x) for y in range(0,h,CORE) for x in range(0,w,CORE)]
    for d,kind in enumerate(["normal_only","RGB_only"]):
     start=time.perf_counter();idx=[3,4] if d==0 else [0,1,2];other=[j for j in range(9) if j not in idx];dest=outdir/f"mat_{i:03}_{kind}_oracle_f32.npy";rr=dest.with_suffix(".json")
     if rr.exists():
      v=json.loads(rr.read_text());assert v["actual_file_SHA"]==sha(dest);records.append(v);continue
     # Only fully flushed, hash-verified native owner prefix is considered done.
     cp=dest.with_name(dest.stem+'_progress.json');prefix=hashlib.sha256();done=0;batches={};start_batch=1 if first_free<3000 else 4;batch=start_batch
     if cp.exists():
      prior=json.loads(cp.read_text());assert prior['protocol_SHA']==sha(Q) and prior['actual_model_SHA']==rec['actual_model_SHA']['paired'] and prior['actual_source_SHA']==row['source_file_SHA'] and prior['actual_native_shape']==list(a.shape)
      done=prior['completed_owner_cores'];assert 0<=done<=len(coords);batches=prior.get('actual_batch_counts',{})
      out=np.lib.format.open_memmap(dest,mode='r+');assert out.shape==a.shape and out.dtype==np.float32
      for yy,xx in coords[:done]:prefix.update(np.asarray(out[yy:yy+CORE,xx:xx+CORE]).tobytes())
      assert prefix.hexdigest()==prior['actual_owner_prefix_SHA']
      print(json.dumps({'event':'RESUME_VERIFIED_NATIVE_OWNER_PREFIX','material':i,'kind':kind,'done':done,'total':len(coords)}),flush=True)
     else:
      if dest.exists():
       keep=dest.with_name(dest.stem+'_unverified_before_checkpoint_'+str(int(time.time()))+'.npy');assert not keep.exists();dest.rename(keep)
      out=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float32,shape=a.shape)
     def checkpoint():
      out.flush();dump(cp,{'status':'PARTIAL_NATIVE_OWNER_PREFIX_NOT_CANDIDATE','protocol_SHA':sha(Q),'actual_model_SHA':rec['actual_model_SHA']['paired'],'actual_source_SHA':row['source_file_SHA'],'actual_native_shape':list(a.shape),'completed_owner_cores':done,'total_owner_cores':len(coords),'actual_owner_prefix_SHA':prefix.hexdigest(),'actual_batch_counts':batches})
     try:
      while done<len(coords):
       if done%16==0:
        physical=wait_headroom()
        if physical<1800:batch=1
       cs=coords[done:done+batch];v=np.stack([prep(a,y,x,d) for y,x in cs]);x=t.from_numpy(v).permute(0,3,1,2).to("cuda")
       try:
        with t.autocast("cuda",enabled=False):y=m(x)[:,idx]
        q=convert(y,d)
       except t.OutOfMemoryError:
        del v,x;t.cuda.empty_cache();gc.collect()
        if batch==1:raise ResourcePaused('OOM at one native tile; yield GPU')
        batch=1;continue
       for (yy,xx),pred in zip(cs,q):
        new=np.asarray(a[yy:yy+CORE,xx:xx+CORE]).copy();new[...,idx]=pred;out[yy:yy+CORE,xx:xx+CORE]=new;prefix.update(new.tobytes())
       done+=len(cs);batches[str(len(cs))]=batches.get(str(len(cs)),0)+1;del v,x,y,q
       if done%64==0 or done==len(coords):
        checkpoint();print(json.dumps({'event':'NATIVE_OWNER_PREFIX_CHECKPOINT','material':i,'kind':kind,'done':done,'total':len(coords),'batch':batch,'physical_free_MiB':physical_free_mib()}),flush=True)
     except (ResourcePaused,KeyboardInterrupt):
      checkpoint();raise
     out.flush();del out
     # Read all source-untouched channel values from independent native mmap.
     b=np.load(dest,mmap_mode="r");untouched=0.0;err_sum=0.0;count=0
     for y in range(0,h,CORE):
      for x in range(0,w,CORE):
       s=np.asarray(a[y:y+CORE,x:x+CORE]);o=np.asarray(b[y:y+CORE,x:x+CORE])
       untouched=max(untouched,float(np.max(np.abs(s[...,other]-o[...,other]))));err_sum+=float(np.sum(np.abs(s[...,idx]-o[...,idx])));count+=s[...,idx].size
     assert untouched==0
     v={"status":"ACTUAL_FULL_NATIVE_CONDITIONAL_SOURCE_ORACLE","material":i,"kind":kind,"actual_native_path":str(dest),"actual_file_SHA":sha(dest),"actual_source_SHA":row["source_file_SHA"],"actual_native_shape":list(a.shape),"actual_model_SHA":rec["actual_model_SHA"]["paired"],"actual_original_untouched_field_max":untouched,"actual_predicted_field_indices":idx,"actual_native_unique_128_core_count":len(coords),"actual_owner_prefix_SHA":prefix.hexdigest(),"actual_batch_counts":batches,"actual_full_source_target_MAE_diagnostic":err_sum/count,"scope":pr["scope"],"actual_file_B":dest.stat().st_size,"seconds":time.perf_counter()-start}
     dump(rr,v);records.append(v);print(json.dumps(v),flush=True)
  del m;gc.collect();t.cuda.empty_cache()
 dump(W/"actual_cross_field_oracle_frozen_native_manifest.json",{"status":"ACTUAL_3_SOURCE_6_FULL_NATIVE_ORACLE_FROZEN","scope":pr["scope"],"protocol_SHA":sha(Q),"training_protocol_SHA":sha(P),"actual_model_SHA":rec["actual_model_SHA"]["paired"],"rows":records})
if __name__=="__main__":
 try:main()
 except ResourcePaused as e:
  dump(W/'actual_oracle_resource_pause.json',{'status':'PAUSED_FOR_USER_GPU_HEADROOM','detail':str(e),'time_unix':time.time()});print(str(e),flush=True)
  sys.exit(75)
