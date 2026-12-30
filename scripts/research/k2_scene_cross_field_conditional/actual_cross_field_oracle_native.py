"""Fixed full native source oracle outputs; no independent camera/Judge information."""
import os,sys,json,time,gc,subprocess,hashlib
from pathlib import Path
import numpy as np,torch as t
from actual_cross_field_capacity import R,W,P,TILE,load_original,model_new,sha,dump
from cross_field_integrity import (require,ResourcePaused,physical_free_mib,wait_gpu_headroom,configure_gpu_cap,read_json,verify_file,canonical_sha,bound_protocol,completed_training_receipt,is_legacy,LEGACY_NATIVE_MANIFEST_SHA,LEGACY_OPTICS_PROTOCOL_SHA)
from oegproc.bc_tail import gpu_lock
def wait_headroom(initial=False):return wait_gpu_headroom(t,initial=initial,initial_mib=1280)
Q=W/"actual_cross_field_oracle_optics_preregister.json";CORE=128;HALO=64
def prep(a,y,x,d):
 h,w=a.shape[:2];iy=np.arange(y-HALO,y+CORE+HALO)%h;ix=np.arange(x-HALO,x+CORE+HALO)%w
 s=np.asarray(a[np.ix_(iy,ix)]).copy();require(s.shape==(TILE,TILE,9) and np.isfinite(s).all(),"Native source context shape/nonfinite mismatch")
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
 require(np.all(np.isfinite(a)),"Nonfinite native prediction");return a.astype(np.float32)
def verify_native_row(v,row,dest,kind,model_sha,expected_binding=None):
 idx=[3,4]if kind=="normal_only"else[0,1,2]
 require(v.get("status")=="ACTUAL_FULL_NATIVE_CONDITIONAL_SOURCE_ORACLE" and v.get("material")==row["material"] and v.get("kind")==kind,"Native receipt material/field identity mismatch")
 require(v.get("actual_source_SHA")==row["source_file_SHA"] and v.get("actual_model_SHA")==model_sha and v.get("actual_native_shape")==row["native_shape"],"Native receipt source/model/shape mismatch")
 require(v.get("actual_predicted_field_indices")==idx and v.get("actual_original_untouched_field_max")==0,"Native receipt target/other-field identity mismatch")
 require(Path(v.get("actual_native_path","")).resolve()==dest.resolve(),"Native receipt output path mismatch")
 require(v.get("actual_native_unique_128_core_count")==row["native_shape"][0]*row["native_shape"][1]//(CORE*CORE),"Native owner count mismatch")
 if expected_binding is not None:require(v.get("evaluation_binding")==expected_binding and v.get("evaluation_binding_SHA")==canonical_sha(expected_binding),"Native receipt protocol/code/runtime binding mismatch")
 verify_file(dest,v.get("actual_file_SHA"),v.get("actual_file_B"));a=np.load(dest,mmap_mode="r");require(a.dtype==np.float32 and list(a.shape)==row["native_shape"],"Native artifact dtype/shape mismatch")
 return a

def verify_legacy_native():
 require(is_legacy(W,R),"Historical verification is limited to the exact old work root")
 pr=read_json(Q,LEGACY_OPTICS_PROTOCOL_SHA);rec,base=completed_training_receipt(W,R,verify_source_files=False)
 manifest=read_json(W/"actual_cross_field_oracle_frozen_native_manifest.json",LEGACY_NATIVE_MANIFEST_SHA)
 require(manifest.get("protocol_SHA")==LEGACY_OPTICS_PROTOCOL_SHA and manifest.get("training_protocol_SHA")==base["protocol_SHA"] and manifest.get("actual_model_SHA")==rec["actual_model_SHA"]["paired"] and len(manifest["rows"])==6,"Historical native manifest identity mismatch")
 outdir=W/"actual_frozen_source_oracle_native";rs=[]
 for row in pr["source_rows"]:
  p=Path(row["source_path"]);verify_file(p,row["source_file_SHA"]);source=np.load(p,mmap_mode="r");require(source.dtype==np.float32 and list(source.shape)==row["native_shape"],"Historical native source shape/type mismatch")
  for kind in ("normal_only","RGB_only"):
   dest=outdir/f"mat_{row['material']:03}_{kind}_oracle_f32.npy";rr=read_json(dest.with_suffix(".json"));frozen=[r for r in manifest["rows"]if r["material"]==row["material"]and r["kind"]==kind]
   require(len(frozen)==1 and frozen[0]==rr,"Historical row differs from pinned complete manifest")
   a=verify_native_row(rr,row,dest,kind,rec["actual_model_SHA"]["paired"]);others=[i for i in range(9)if i not in rr["actual_predicted_field_indices"]]
   for y in range(0,a.shape[0],CORE):
    for x in range(0,a.shape[1],CORE):
     v=a[y:y+CORE,x:x+CORE];require(np.isfinite(v).all() and np.array_equal(v[...,others],source[y:y+CORE,x:x+CORE,others]),"Historical actual source-free untouched fields changed")
   rs.append({"material":row["material"],"kind":kind,"actual_file_SHA":rr["actual_file_SHA"],"untouched_fields_exact":True})
 print(json.dumps({"status":"HISTORICAL_NATIVE_ORACLE_ACTUAL_FILES_AND_SOURCE_FIELDS_VERIFIED_NOT_NEW_INFERENCE","manifest_SHA":LEGACY_NATIVE_MANIFEST_SHA,"rows":rs},indent=2))

def main():
 if sys.argv[1:]==["--verify-legacy-complete"]:verify_legacy_native();return
 require(not sys.argv[1:],"Unknown native oracle arguments")
 require(W.is_relative_to((R/"artifacts/tmp_probes").resolve()),"New native run root must stay within repo artifact scratch")
 require(not is_legacy(W,R),"Historical native oracle is frozen; use --verify-legacy-complete, not new inference")
 qsha=os.environ.get("OEGPROC_CROSS_FIELD_OPTICS_PROTOCOL_SHA");require(isinstance(qsha,str)and len(qsha)==64,"Fresh native oracle requires externally preregistered optics SHA")
 pr=read_json(Q,qsha);rec,base=completed_training_receipt(W,R,verify_source_files=False)
 p_rows={r["material"]:r for r in bound_protocol(W,R)[0]["mat_rows"]};require(len(pr["source_rows"])==3 and len(set(r["material"]for r in pr["source_rows"]))==3,"Optics sources must be three unique bound materials")
 for row in pr["source_rows"]:
  require(all(row[k]==p_rows[row["material"]][k]for k in ("source_path","source_file_SHA","native_shape","source_alpha_mode","source_alpha_cutoff")),"Optics source identity differs from training protocol")
 ck=W/"paired_final_weights.pt";verify_file(ck,rec["actual_model_SHA"]["paired"],rec["actual_model_bytes"]["paired"])
 outdir=W/"actual_frozen_source_oracle_native";outdir.mkdir(exist_ok=True);records=[]
 with gpu_lock("oegproc-cross-field-oracle-full-native-v2",timeout_sec=60):
  cap=configure_gpu_cap(t,minimum_extra_mib=256);print(json.dumps({"event":"ACTUAL_GPU_CAP",**cap}),flush=True);first_free=wait_headroom()
  m=model_new(load_original());m.load_state_dict(t.load(ck,map_location="cuda",weights_only=True),strict=True);m.eval()
  with t.no_grad():
   for row in pr["source_rows"]:
    i=row["material"];p=Path(row["source_path"]);verify_file(p,row["source_file_SHA"])
    a=np.load(p,mmap_mode="r");h,w=a.shape[:2];require(a.dtype==np.float32 and list(a.shape)==row["native_shape"] and h%CORE==0 and w%CORE==0,"Native source shape/type/owner mismatch")
    coords=[(y,x) for y in range(0,h,CORE) for x in range(0,w,CORE)]
    for d,kind in enumerate(["normal_only","RGB_only"]):
     start=time.perf_counter();idx=[3,4] if d==0 else [0,1,2];other=[j for j in range(9) if j not in idx];dest=outdir/f"mat_{i:03}_{kind}_oracle_f32.npy";rr=dest.with_suffix(".json")
     binding={"schema":"OEGPROC_NATIVE_ORACLE_BINDING_V2","source_binding":base,"training_receipt_SHA":sha(W/"actual_cross_field_training_complete.json"),"model_SHA":rec["actual_model_SHA"]["paired"],"optics_protocol_SHA":qsha,"source_row_SHA":canonical_sha(row),"material":i,"kind":kind,"core":CORE,"halo":HALO,"native_shape":list(a.shape),"code_SHA":sha(Path(__file__)),"integrity_SHA":sha(Path(__file__).with_name("cross_field_integrity.py")),"runtime":{"torch":str(t.__version__),"cuda":t.version.cuda,"matmul_precision":t.get_float32_matmul_precision(),"autocast":False,"tf32_cudnn":t.backends.cudnn.allow_tf32,"gpu":t.cuda.get_device_name(0)}}
     if rr.exists():
      v=read_json(rr);verify_native_row(v,row,dest,kind,rec["actual_model_SHA"]["paired"],binding);records.append(v);continue
     # Only fully flushed, hash-verified native owner prefix is considered done.
     cp=dest.with_name(dest.stem+'_progress.json');prefix=hashlib.sha256();done=0;batches={};start_batch=1 if first_free<3000 else 4;batch=start_batch
     if cp.exists():
      prior=read_json(cp);require(prior.get('evaluation_binding')==binding and prior.get('evaluation_binding_SHA')==canonical_sha(binding),"Native partial source/model/protocol/code/runtime binding mismatch")
      done=prior.get('completed_owner_cores');require(type(done) is int and 0<=done<=len(coords) and prior.get('total_owner_cores')==len(coords),"Native partial owner count mismatch");batches=prior.get('actual_batch_counts',{})
      require(all(k in ('1','2','3','4') and type(v) is int and v>=0 for k,v in batches.items()) and sum(int(k)*v for k,v in batches.items())==done,"Native partial batch tally mismatch")
      out=np.lib.format.open_memmap(dest,mode='r+');require(out.shape==a.shape and out.dtype==np.float32,"Native partial shape/type mismatch")
      for yy,xx in coords[:done]:
       v=np.asarray(out[yy:yy+CORE,xx:xx+CORE]);require(np.isfinite(v).all()and np.array_equal(v[...,other],a[yy:yy+CORE,xx:xx+CORE,other]),"Native partial untouched source fields changed");prefix.update(v.tobytes())
      require(prefix.hexdigest()==prior['actual_owner_prefix_SHA'],"Native partial owner prefix SHA mismatch")
      print(json.dumps({'event':'RESUME_VERIFIED_NATIVE_OWNER_PREFIX','material':i,'kind':kind,'done':done,'total':len(coords)}),flush=True)
     else:
      if dest.exists():
       keep=dest.with_name(dest.stem+'_unverified_before_checkpoint_'+str(int(time.time()))+'.npy');require(not keep.exists(),"Native partial retention collision");dest.rename(keep)
      out=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float32,shape=a.shape)
     def checkpoint():
      out.flush();dump(cp,{'status':'PARTIAL_NATIVE_OWNER_PREFIX_NOT_CANDIDATE','evaluation_binding':binding,'evaluation_binding_SHA':canonical_sha(binding),'protocol_SHA':sha(Q),'actual_model_SHA':rec['actual_model_SHA']['paired'],'actual_source_SHA':row['source_file_SHA'],'actual_native_shape':list(a.shape),'completed_owner_cores':done,'total_owner_cores':len(coords),'actual_owner_prefix_SHA':prefix.hexdigest(),'actual_batch_counts':batches})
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
       require(np.isfinite(o).all(),"Nonfinite actual native reconstructed fields");untouched=max(untouched,float(np.max(np.abs(s[...,other]-o[...,other]))));err_sum+=float(np.sum(np.abs(s[...,idx]-o[...,idx])));count+=s[...,idx].size
     require(untouched==0,"Actual native untouched fields changed")
     v={"status":"ACTUAL_FULL_NATIVE_CONDITIONAL_SOURCE_ORACLE","evaluation_binding":binding,"evaluation_binding_SHA":canonical_sha(binding),"material":i,"kind":kind,"actual_native_path":str(dest),"actual_file_SHA":sha(dest),"actual_source_SHA":row["source_file_SHA"],"actual_native_shape":list(a.shape),"actual_model_SHA":rec["actual_model_SHA"]["paired"],"actual_original_untouched_field_max":untouched,"actual_predicted_field_indices":idx,"actual_native_unique_128_core_count":len(coords),"actual_owner_prefix_SHA":prefix.hexdigest(),"actual_batch_counts":batches,"actual_full_source_target_MAE_diagnostic":err_sum/count,"scope":pr["scope"],"actual_file_B":dest.stat().st_size,"seconds":time.perf_counter()-start}
     dump(rr,v);verify_native_row(read_json(rr),row,dest,kind,rec["actual_model_SHA"]["paired"],binding);records.append(v);print(json.dumps(v),flush=True)
  del m;gc.collect();t.cuda.empty_cache()
 require(len(records)==6 and len({(r["material"],r["kind"]) for r in records})==6,"Incomplete native oracle coverage")
 manifest_path=W/"actual_cross_field_oracle_frozen_native_manifest.json";manifest={"schema":"OEGPROC_NATIVE_ORACLE_MANIFEST_V2","status":"ACTUAL_3_SOURCE_6_FULL_NATIVE_ORACLE_FROZEN","scope":pr["scope"],"protocol_SHA":sha(Q),"training_protocol_SHA":sha(P),"actual_model_SHA":rec["actual_model_SHA"]["paired"],"rows":records}
 if manifest_path.exists():require(read_json(manifest_path)==manifest,"Existing native completion manifest cannot be silently re-signed")
 else:dump(manifest_path,manifest)
if __name__=="__main__":
 try:main()
 except ResourcePaused as e:
  dump(W/'actual_oracle_resource_pause.json',{'status':'PAUSED_FOR_USER_GPU_HEADROOM','detail':str(e),'time_unix':time.time()});print(str(e),flush=True)
  sys.exit(75)
