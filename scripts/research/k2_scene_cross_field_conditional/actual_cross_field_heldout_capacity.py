"""Actual held-out source information capacity. Actual lossless residual frames, model/anchor oracle separate."""
import os,sys,json,struct,hashlib,zlib,time,gc,subprocess
from pathlib import Path
import numpy as np,torch as t,zstandard as z
from actual_cross_field_capacity import R,W,P,TILE,Sources,load_original,model_new,to_gpu,sha,dump
from oegproc.bc_tail import gpu_lock
# Resource-only physical headroom guard, matching the preregistered 1 GiB.
class ResourcePaused(RuntimeError):pass
def physical_free_mib():
 out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),text=True)
 return int(out.strip().splitlines()[0])
def wait_headroom(initial=False):
 target=1536 if initial else 1024
 for _ in range(6):
  if not initial:t.cuda.empty_cache()
  physical=physical_free_mib()
  if initial:
   if physical>=target:return physical
  else:
   free,total=t.cuda.mem_get_info()
   if free>=1024*1024**2 and physical>=target:return physical
  time.sleep(2)
 raise ResourcePaused(f'Actual physical/CUDA external reserve below {target} MiB; yield GPU')
H=struct.Struct("<8sI32s");E=struct.Struct("<HHHBBIIII")
MAG=b"OEGCFO01"
LABELS=["direct_Q8","paired_prediction_residual","deranged_trained_residual","paired_model_deranged_residual"]
def actual_source_q8(s,i,c,d):
 y,x=c;v=np.asarray(s.arr[i][y:y+TILE,x:x+TILE])
 if d==0:v=(v[...,3:5]+1)*.5
 else:v=v[...,:3]
 return np.rint(np.clip(v,0,1)*255).astype(np.uint8)
def pred_q8(p,d):
 a=p.detach().float().cpu().numpy().transpose(0,2,3,1)
 if d==0:
  a=np.clip(a,-1,1);mag=np.linalg.norm(a,axis=-1,keepdims=True);a=a/np.maximum(mag,1);a=(a+1)*.5
 else:
  a=np.clip((a+1)*.5,0,1);a=np.where(a<=.0031308,12.92*a,1.055*np.power(a,1/2.4)-.055)
 return np.rint(np.clip(a,0,1)*255).astype(np.uint8)
class Stream:
 def __init__(self,p,n,protocol,sources,resume_records):
  self.p=p;self.n=n;self.count=0;self.total=H.size;self.comp=z.ZstdCompressor(level=9,write_checksum=True,write_content_size=True);self.dec=z.ZstdDecompressor();self.decoded=hashlib.sha256();self.reconstructed=hashlib.sha256()
  old_exists=p.exists();assert old_exists or not resume_records
  # Keep the prior stream in place until its complete prefix is verified and
  # the prospective resumed stream is fully flushed. A stopped prefix copy
  # never destroys the only previously validated checkpoint.
  temp=p.with_name(p.stem+'_resume_build_'+str(time.time_ns())+p.suffix) if old_exists else p
  self.fp=temp.open("xb");self.fp.write(H.pack(MAG,n,bytes.fromhex(protocol)))
  if resume_records:
   with p.open('rb') as f:
    assert H.unpack(f.read(H.size))==(MAG,n,bytes.fromhex(protocol))
    for mi,c,d in resume_records:
     head=f.read(E.size);mi2,y,x,d2,mode,ul,cl,crc,target_crc=E.unpack(head);assert (mi2,(y,x),d2)==(mi,c,d) and mode in (0,1)
     data=f.read(cl);raw=self.dec.decompress(data,max_output_size=ul) if mode else data;assert len(raw)==ul and zlib.crc32(raw)==crc
     target=actual_source_q8(sources,mi,c,d).tobytes();assert zlib.crc32(target)==target_crc
     self.decoded.update(raw);self.reconstructed.update(target);self.fp.write(head);self.fp.write(data);self.count+=1;self.total+=len(head)+len(data)
   self.flush()
  if old_exists:
   self.flush();self.fp.close();backup=p.with_name(p.stem+'_interrupted_'+str(time.time_ns())+p.suffix);p.rename(backup)
   try:temp.rename(p)
   except BaseException:
    if not p.exists():backup.rename(p)
    raise
   self.fp=p.open('ab')
 def flush(self):self.fp.flush();os.fsync(self.fp.fileno())
 def write(self,mi,c,d,target,pred):
  y,x=c;raw=target if pred is None else np.subtract(target,pred,dtype=np.uint8)
  b=raw.tobytes(); cb=self.comp.compress(b); mode=int(len(cb)<len(b)); pay=cb if mode else b
  data=self.dec.decompress(pay,max_output_size=len(b)) if mode else pay
  assert data==b
  restored=np.frombuffer(data,np.uint8).reshape(target.shape)
  if pred is not None:restored=np.add(pred,restored,dtype=np.uint8)
  assert np.array_equal(restored,target)
  self.decoded.update(data);self.reconstructed.update(restored.tobytes())
  head=E.pack(mi,y,x,d,mode,len(b),len(pay),zlib.crc32(data),zlib.crc32(target.tobytes()))
  self.fp.write(head);self.fp.write(pay);self.count+=1;self.total+=len(head)+len(pay);return len(head)+len(pay)
 def finalize(self):
  self.flush();self.fp.close();assert self.count==self.n and self.total==self.p.stat().st_size
  return {"B":self.total,"SHA":sha(self.p),"count":self.count,"actual_decoded_residual_SHA":self.decoded.hexdigest(),"actual_reconstructed_exact_Q8_target_SHA":self.reconstructed.hexdigest()}
def independent_stream_verify(path):
 h=hashlib.sha256();count=0;seen=set();bytes_total=0;dec=z.ZstdDecompressor()
 with path.open("rb") as f:
  mag,n,prot=H.unpack(f.read(H.size));assert mag==MAG and n<=30000;bytes_total=H.size
  for j in range(n):
   mi,y,x,d,mode,ul,cl,crc,target_crc=E.unpack(f.read(E.size));assert (mi,y,x,d) not in seen and d in (0,1) and mode in (0,1) and ul==TILE*TILE*(2 if d==0 else 3) and 0<cl<=ul
   seen.add((mi,y,x,d));b=f.read(cl);raw=dec.decompress(b,max_output_size=ul) if mode else b
   assert len(raw)==ul and zlib.crc32(raw)==crc;h.update(raw);count+=1;bytes_total+=E.size+cl
  assert not f.read(1) and bytes_total==path.stat().st_size
 return {"checked_records":count,"actual_independent_decoded_residual_SHA":h.hexdigest(),"actual_stream_B":bytes_total,"protocol_SHA":prot.hex()}
def main():
 receipt=json.loads((W/"actual_cross_field_training_complete.json").read_text());assert receipt["protocol_SHA"]==sha(P)
 sources=Sources();klass=load_original();n=2*sum(map(len,sources.held.values()));assert n==1152
 t.cuda.set_per_process_memory_fraction(.52,0)
 rows=[];start=time.perf_counter();sums={k:0 for k in LABELS};streams={};resume_records=[];partial=W/"actual_heldout_partial.json";completed=set()
 if partial.exists():
  prior=json.loads(partial.read_text());assert prior["protocol_SHA"]==sha(P) and prior["model_SHA"]==receipt["actual_model_SHA"]
  rows=prior["rows"]
  for r in rows:
   i=r["material"];d=0 if r["direction"]=="predict_normal" else 1;assert (i,d) not in completed;completed.add((i,d));resume_records.extend((i,c,d) for c in sources.held[i])
   for k,v in r["actual_stream_record_bytes"].items():sums[k]+=v
  assert [(i,d) for i in sources.ids for d in range(2)][:len(rows)]==[(r["material"],0 if r["direction"]=="predict_normal" else 1) for r in rows]
  print(json.dumps({"event":"RESUME_COMPLETED_SOURCE_ROWS","rows":len(rows),"records":len(resume_records)}),flush=True)
 with gpu_lock("oegproc-cross-field-heldout-source-20261230",timeout_sec=60):
  physical=wait_headroom(initial=True);models={}
  for arm in ("paired","deranged"):
   path=W/(arm+"_final_weights.pt");assert sha(path)==receipt["actual_model_SHA"][arm]
   m=model_new(klass);m.load_state_dict(t.load(path,map_location="cuda",weights_only=True));m.eval();models[arm]=m
  for label in LABELS:
   streams[label]=Stream(W/(label+"_actual_heldout.oegcfo"),n,sha(P),sources,resume_records)
   assert streams[label].total==H.size+sums[label]
  try:
   with t.no_grad():
    for i in sources.ids:
     for d in range(2):
      if (i,d) in completed:continue
      totals={k:0 for k in LABELS};err={k:0.0 for k in LABELS[1:]};active_err={k:0.0 for k in LABELS[1:]};points=0;active=0;ix=[3,4] if d==0 else [0,1,2]
      for j,c in enumerate(sources.held[i]):
       if j%12==0:physical=wait_headroom()
       pair=sources.sample(i,j,d,"held","paired");shift=sources.sample(i,j,d,"held","deranged")
       x,y,mask=to_gpu([pair,shift])
       try:
        if physical<1800:raise t.OutOfMemoryError("Resource-only single native tile microbatch")
        with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
         a=models["paired"](x)[:,ix];b=models["deranged"](x[1:2])[:,ix]
        pp=pred_q8(a,d);pm=pred_q8(b,d)[0];del a,b
       except t.OutOfMemoryError:
        t.cuda.empty_cache()
        with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
         aa=models["paired"](x[0:1])[:,ix]
        p0=pred_q8(aa,d)[0];del aa
        with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
         aa=models["paired"](x[1:2])[:,ix]
        p1=pred_q8(aa,d)[0];del aa
        with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
         bb=models["deranged"](x[1:2])[:,ix]
        pm=pred_q8(bb,d)[0];del bb
        pp=np.stack([p0,p1])
       target=actual_source_q8(sources,i,c,d);m=pair[2].astype(bool);points+=target.size;active+=int(m.sum())*len(ix)
       pred={"direct_Q8":None,"paired_prediction_residual":pp[0],"deranged_trained_residual":pm,"paired_model_deranged_residual":pp[1]}
       for label,v in pred.items():
        tot=streams[label].write(i,c,d,target,v);totals[label]+=tot;sums[label]+=tot
        if v is not None:
         e=np.abs(target.astype(np.int16)-v.astype(np.int16));err[label]+=float(e.sum());active_err[label]+=float(e[m].sum())
       del x,y,mask,pp,pm
      row={"material":i,"direction":"predict_normal" if d==0 else "predict_RGB","native_heldout_tiles":len(sources.held[i]),"target_Q8_values":points,"active_Q8_values":active,"actual_stream_record_bytes":totals,"target_Q8_MAE_diagnostic":{k:v/points for k,v in err.items()},"active_target_Q8_MAE_diagnostic":{k:v/max(active,1) for k,v in active_err.items()},"paired_net_record_gain_vs_direct":1-totals[LABELS[1]]/totals[LABELS[0]],"paired_record_gain_vs_deranged_trained":1-totals[LABELS[1]]/totals[LABELS[2]],"paired_record_gain_vs_paired_swapped":1-totals[LABELS[1]]/totals[LABELS[3]]}
      for stream in streams.values():stream.flush()
      rows.append(row);print(json.dumps(row),flush=True)
      dump(partial,{"status":"HELDOUT_IN_PROGRESS","protocol_SHA":sha(P),"model_SHA":receipt["actual_model_SHA"],"rows":rows,"seconds":time.perf_counter()-start})
   results={}
   for label,s in streams.items():results[label]=s.finalize()
  finally:
   for s in streams.values():
    if not s.fp.closed:s.fp.close()
   del models;gc.collect();t.cuda.empty_cache()
 for label,s in streams.items():
  v=json.loads(subprocess.check_output([sys.executable,"-B",__file__,"--verify",str(s.p)]));assert v["actual_independent_decoded_residual_SHA"]==results[label]["actual_decoded_residual_SHA"];results[label]["independent_parser"]=v
 assert len(set(r["actual_reconstructed_exact_Q8_target_SHA"] for r in results.values()))==1
 scope=json.loads(P.read_text())
 out={"status":"ACTUAL_REAL_SOURCE_CROSS_FIELD_CONDITIONAL_ORACLE","scope":scope["scope"],"actual_protocol_SHA":sha(P),"actual_training_receipt_SHA":sha(W/"actual_cross_field_training_complete.json"),"actual_mat_count":len(sources.ids),"actual_old_cohort_B":scope["actual_old_cohort_B"],"actual_current_cohort_exclusive_B":scope["actual_current_cohort_exclusive_B"],"actual_heldout_tiles":n//2,"actual_target_field_records":n,"actual_source_exact_anchor_free_diagnostic":True,"actual_oracle_shared_model_file_bytes":receipt["actual_model_bytes"],"actual_streams":results,"actual_rows":rows,"actual_full_elapsed_seconds":time.perf_counter()-start}
 dump(W/"actual_cross_field_heldout_capacity.json",out);print(json.dumps({k:v for k,v in out.items() if k!="actual_rows"},indent=2),flush=True)
if __name__=="__main__":
 if len(sys.argv)==3 and sys.argv[1]=="--verify":print(json.dumps(independent_stream_verify(Path(sys.argv[2]))))
 else:
  try:main()
  except ResourcePaused as e:
   dump(W/'actual_heldout_resource_pause.json',{'status':'PAUSED_FOR_USER_GPU_HEADROOM','detail':str(e),'time_unix':time.time()});print(str(e),flush=True);sys.exit(75)
