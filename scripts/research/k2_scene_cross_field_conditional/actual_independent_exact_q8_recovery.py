"""Independent exact Q8 reconstruction from frozen OEGCFO01 scientific oracle.

No encoder/Stream/sample/target function imports. The only source values supplied
to a reconstruction are its non-target original anchor planes. The format is
not a paid source-independent product: the old receipt binds external models and
source anchors. Direct Q8 is an independently parsed comparator, never a predictor.
"""
from pathlib import Path
import os,sys,ast,types,hashlib,json,time,struct,zlib,ctypes,subprocess,contextlib,collections
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
import numpy as np
import torch as t
import zstandard as z
R=Path(__file__).resolve().parents[3]
W=R/"artifacts/tmp_probes/k2_scene_cross_field_conditional_20261230"
P=W/"actual_cross_field_preregister.json"; TR=W/"actual_cross_field_training_complete.json"; RC=W/"actual_cross_field_heldout_capacity.json"
P_SHA="c18e909192e98fd9ffab74f0149b84c0efe25fce0632c883c7d64f30ce392b47"
TR_SHA="172f2987ec52f7c1def1984e6aaa93d6837477be1c7001ccf049601a98a37442"
RC_SHA="00bea898b543c9ef14eae88ebdd11013d02392cce1987a2c4ae9f8f75f21351b"
MODEL_SHA={"paired":"ca27ace037e5f23e4c34b63d7659d45288d3d1d4af34dcaf1a9f698bb7205103","deranged":"4f7c5dc49a4279e2a0d9b73e3e8f1367ebe2b438b0668751508c40a5973055a0"}
LABELS=("direct_Q8","paired_prediction_residual","deranged_trained_residual","paired_model_deranged_residual")
H=struct.Struct("<8sI32s"); E=struct.Struct("<HHHBBIIII"); TILE=256; RESERVE=1024**3; SEED=291230
def require(ok,why):
 if not ok:raise ValueError(why)
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def content(p,expected):
 require(sha(p)==expected,"Untrusted frozen identity "+str(p))
 return json.loads(p.read_text("utf8"))
def exact(fp,n):
 b=fp.read(n);require(len(b)==n,"Truncated record");return b
def persist(p,v):
 require(not p.exists(),"Refuse overwrite prior receipt "+str(p))
 with p.open("x",encoding="utf8",newline="\n") as f:json.dump(v,f,indent=2,allow_nan=False);f.write("\n")
def load_model_class(pr):
 original=W/"original_nafnet"
 for n,h in pr["original_source_SHA"].items():require(sha(original/n)==h,"Original source changed: "+n)
 for name in ("basicsr","basicsr.models","basicsr.models.archs"):
  mod=types.ModuleType(name);mod.__path__=[];sys.modules[name]=mod
 name="basicsr.models.archs.arch_util"; a=types.ModuleType(name);au=original/"basicsr/models/archs/arch_util.py"
 wanted={"LayerNormFunction","LayerNorm2d"};tree=ast.parse(au.read_text("utf8"));nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in wanted];require({n.name for n in nodes}==wanted,"Original LayerNorm classes")
 a.__dict__.update(torch=t,nn=t.nn);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(au),"exec"),a.__dict__);sys.modules[name]=a
 for part in ("local_arch","NAFNet_arch"):
  name="basicsr.models.archs."+part;m=types.ModuleType(name);sys.modules[name]=m
  p=original/("basicsr/models/archs/"+part+".py");exec(compile(p.read_text("utf8"),str(p),"exec"),m.__dict__)
 return sys.modules["basicsr.models.archs.NAFNet_arch"].NAFNet
class Anchors:
 def __init__(self,pr):
  self.arr={};self.held={};self.identity=[]
  for row in pr["mat_rows"]:
   mi=row["material"];p=Path(row["source_path"]);require(mi not in self.arr and sha(p)==row["source_file_SHA"],"Source identity")
   a=np.load(p,mmap_mode="r");require(a.dtype==np.float32 and list(a.shape)==row["native_shape"] and a.shape[2]==9,"Source native shape")
   h,w=a.shape[:2];require(h%TILE==w%TILE==0,"Native tiles");self.arr[mi]=a
   self.held[mi]=[(y,x)for y in range(0,h,TILE)for x in range(0,w,TILE)if ((x//TILE)+2*(y//TILE))%4==0]
   self.identity.append({"material":mi,"source_SHA":row["source_file_SHA"],"bytes":p.stat().st_size,"shape":list(a.shape)})
  require(len(self.arr)==16 and sum(map(len,self.held.values()))==576,"Frozen source cohort")
 def records(self):
  for mi,coords in self.held.items():
   for d in (0,1):
    for j,(y,x) in enumerate(coords):yield mi,y,x,d,j
 def anchor(self,mi,d,j,shift):
  coords=self.held[mi];y,x=coords[(j+13)%len(coords)] if shift else coords[j]
  if shift:require((y,x)!=coords[j],"Mismatch is not distinct")
  # Directly slice only non-target planes; do not copy/read the target plane for prediction.
  a=self.arr[mi]; src=np.zeros((TILE,TILE,11),np.float32)
  if d==0:
   rgb=np.asarray(a[y:y+TILE,x:x+TILE,:3]).copy()
   rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
   src[...,:3]=rgb*2-1
  else:
   src[...,3:5]=a[y:y+TILE,x:x+TILE,3:5]
  src[...,5:9]=np.asarray(a[y:y+TILE,x:x+TILE,5:9]).copy()*2-1
  src[...,9+d]=1
  require(np.isfinite(src).all(),"Nonfinite anchor")
  return src
class Reader:
 def __init__(self,label,receipt):
  self.label=label;self.r=receipt;self.p=W/(label+"_actual_heldout.oegcfo")
  require(self.p.stat().st_size==receipt["B"] and sha(self.p)==receipt["SHA"],"Frozen actual stream identity "+label)
  self.fp=self.p.open("rb");mg,n,protocol=H.unpack(exact(self.fp,H.size));require(mg==b"OEGCFO01" and n==receipt["count"]==1152 and protocol.hex()==P_SHA,"Fixed stream header")
  self.n=n;self.count=0;self.residual=hashlib.sha256();self.target=hashlib.sha256();self.dec=z.ZstdDecompressor()
  self.bad_crc=0;self.bad_reference=0;self.bad_values=0;self.bad_rows=collections.Counter();self.first_failure=None
 def read(self,key):
  mi,y,x,d,j=key; hdr=E.unpack(exact(self.fp,E.size)); im,yy,xx,dd,mode,ul,cl,crc,target_crc=hdr
  channels=2 if d==0 else 3
  require((im,yy,xx,dd)==(mi,y,x,d),"Frozen expected record ordering "+self.label)
  require(mode in (0,1) and ul==TILE*TILE*channels and 0<cl<=ul,"Exact record extent")
  require(mode==1 or cl==ul,"Raw record length")
  compressed=exact(self.fp,cl);raw=self.dec.decompress(compressed,max_output_size=ul) if mode else compressed
  require(len(raw)==ul and zlib.crc32(raw)==crc,"Residual CRC invalid "+self.label)
  self.residual.update(raw);self.count+=1
  return np.frombuffer(raw,np.uint8).reshape(TILE,TILE,channels),target_crc
 def verify(self,restored,target_crc,key,reference=None):
  b=restored.tobytes();actual_crc=zlib.crc32(b);self.target.update(b)
  fail=actual_crc!=target_crc
  diff=0 if reference is None else int(np.count_nonzero(restored!=reference))
  if fail:self.bad_crc+=1
  if diff:self.bad_reference+=1;self.bad_values+=diff
  if fail or diff:
   mi,_,_,d,_=key;self.bad_rows[(mi,d)]+=1
   if self.first_failure is None:self.first_failure={"material":mi,"direction":d,"record_index":self.count-1,"expected_crc32":target_crc,"observed_crc32":actual_crc,"differing_Q8_values":diff}
  return fail or bool(diff)
 def finish(self):
  require(self.count==self.n and not self.fp.read(1) and self.fp.tell()==self.p.stat().st_size,"Incomplete or trailing stream")
  residual=self.residual.hexdigest();target=self.target.hexdigest()
  require(residual==self.r["actual_decoded_residual_SHA"],"Frozen residual hash mismatch "+self.label)
  return {"actual_stream_B":self.p.stat().st_size,"actual_stream_SHA":self.r["SHA"],"records":self.count,"actual_residual_SHA":residual,"reconstructed_target_SHA":target,"expected_target_SHA":self.r["actual_reconstructed_exact_Q8_target_SHA"],"target_sha_equal":target==self.r["actual_reconstructed_exact_Q8_target_SHA"],"target_crc_failures":self.bad_crc,"postdecode_direct_comparator_record_failures":self.bad_reference,"postdecode_direct_comparator_differing_values":self.bad_values,"failures_by_material_direction":[{"material":mi,"direction":d,"records":n}for (mi,d),n in sorted(self.bad_rows.items())],"first_failure_no_coordinates":self.first_failure}
def to_codes(p,d):
 a=p.detach().float().cpu().numpy().transpose(0,2,3,1)
 if d==0:
  a=np.clip(a,-1,1);mag=np.linalg.norm(a,axis=-1,keepdims=True);a=a/np.maximum(mag,1);a=(a+1)*.5
 else:
  a=np.clip((a+1)*.5,0,1);a=np.where(a<=.0031308,12.92*a,1.055*np.power(a,1/2.4)-.055)
 return np.rint(np.clip(a,0,1)*255).astype(np.uint8)
def physical_free():
 # Physical free may differ from cuda runtime. Require both; no user apps stopped.
 out=subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),text=True)
 return int(out.strip().splitlines()[0])*1024**2
def headroom(extra=0,max_wait=120):
 for _ in range(max_wait//2+1):
  cf=int(t.cuda.mem_get_info()[0]);pf=physical_free()
  if min(cf,pf)>=RESERVE+extra:return {"cuda_free_B":cf,"physical_free_B":pf}
  t.cuda.empty_cache();time.sleep(2)
 raise RuntimeError("GPU reserve blocked: cannot preserve 1GiB physical and CUDA free")
def main():
 start=time.perf_counter();pr=content(P,P_SHA);train=content(TR,TR_SHA);rc=content(RC,RC_SHA)
 require(train["protocol_SHA"]==P_SHA and rc["actual_protocol_SHA"]==P_SHA and rc["actual_training_receipt_SHA"]==TR_SHA and train["actual_model_SHA"]==MODEL_SHA,"Frozen external identity context")
 require(z.__version__=="0.26.0" and z.ZSTD_VERSION==(1,6,0),"Qualified Zstd")
 if os.name=="nt":ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 t.set_num_threads(2);t.set_float32_matmul_precision("high");t.backends.cudnn.benchmark=False
 a=Anchors(pr);cls=load_model_class(pr);models={}
 for name,h in MODEL_SHA.items():
  p=W/(name+"_final_weights.pt");require(p.stat().st_size==train["actual_model_bytes"][name] and sha(p)==h,"Frozen model input")
 # One fixed direct/reference + three predictions, with the original two/one
 # tensor batch shape. No alternate numeric precision, batching or CRC fitting.
 sys.path.insert(0,str(R/"src"));from oegproc.bc_tail import gpu_lock
 readings=[];results={};readers={};done=0;failure=None
 with contextlib.ExitStack() as stack:
  for lab in LABELS:
   v=Reader(lab,rc["actual_streams"][lab]);stack.callback(v.fp.close);readers[lab]=v
  try:
   with gpu_lock("oegproc-cross-field-independent-complete-recovery-20261230",timeout_sec=120):
    first=headroom(extra=1400*1024**2);readings.append(first)
    # Cap this process at the smaller fixed original limit and presently free
    # memory minus the reserved 1GiB. The original models are loaded as-is.
    total=t.cuda.mem_get_info()[1];t.cuda.set_per_process_memory_fraction(min(.52,(min(first.values())-RESERVE)/total),0)
    for name in ("paired","deranged"):
     t.manual_seed(SEED);t.cuda.manual_seed_all(SEED)
     m=cls(img_channel=11,width=32,middle_blk_num=12,enc_blk_nums=[2,2,4,8],dec_blk_nums=[2,2,2,2]).to("cuda")
     m.load_state_dict(t.load(W/(name+"_final_weights.pt"),map_location="cuda",weights_only=True));m.eval();models[name]=m
    bf16=t.cuda.is_bf16_supported();require(bf16,"Original qualified BF16 unavailable")
    with t.no_grad():
     for key in a.records():
      mi,y,x,d,j=key;ix=[3,4] if d==0 else [0,1,2]
      if done%12==0:readings.append(headroom(extra=256*1024**2))
      batch=np.stack([a.anchor(mi,d,j,False),a.anchor(mi,d,j,True)])
      xgpu=t.from_numpy(batch).permute(0,3,1,2).to("cuda")
      with t.autocast("cuda",dtype=t.bfloat16,enabled=bf16):
       pp=to_codes(models["paired"](xgpu)[:,ix],d);pm=to_codes(models["deranged"](xgpu[1:2])[:,ix],d)[0]
      del xgpu,batch
      # Direct stream is parsed independently; never supplies prediction.
      direct,dc=readers[LABELS[0]].read(key);readers[LABELS[0]].verify(direct,dc,key)
      for lab,pred in zip(LABELS[1:],(pp[0],pm,pp[1])):
       residual,tc=readers[lab].read(key)
       restored=np.add(pred,residual,dtype=np.uint8)
       readers[lab].verify(restored,tc,key,direct)
      done+=1
      if done%48==0:print(json.dumps({"independent_recovery_records_per_stream":done,"target_crc_failures":{k:v.bad_crc for k,v in readers.items()},"actual_cuda_max_allocated_B":t.cuda.max_memory_allocated()}),flush=True)
    results={lab:v.finish() for lab,v in readers.items()}
    models.clear();t.cuda.empty_cache()
  except (RuntimeError,ValueError,struct.error,z.ZstdError) as exc:
   failure={"type":type(exc).__name__,"message":str(exc),"complete_records_per_stream":done}
   models.clear();t.cuda.empty_cache()
  finally:
   rows_partial={lab:{"records":v.count,"target_crc_failures":v.bad_crc,"postdecode_direct_comparator_differing_values":v.bad_values} for lab,v in readers.items()}
 ok=failure is None and len(results)==4 and all(v["target_sha_equal"] and not v["target_crc_failures"] and not v["postdecode_direct_comparator_record_failures"]for v in results.values())
 out={"status":"ACTUAL_INDEPENDENT_ALL_FOUR_EXACT_Q8_RESTORATION" if ok else "INDEPENDENT_EXACT_Q8_RESTORATION_NOT_VERIFIED","scope":"Independent OEGCFO01 exact target recovery with external frozen original anchor fields and entire original trained weights. Old format is not source-independent product. Explicit original BF16 batch2/1; no CRC-selected numerical or batch alternative. Direct target stream compared after reconstruction only. No independent visual inputs, no target source-plane read in predictor, no source pixel or recovered arrays saved.","actual_protocol_SHA":P_SHA,"actual_frozen_training_receipt_SHA":TR_SHA,"actual_frozen_heldout_receipt_SHA":RC_SHA,"actual_original_source_SHA":pr["original_source_SHA"],"actual_model_SHA":MODEL_SHA,"actual_model_B":train["actual_model_bytes"],"actual_source_identities":a.identity,"actual_records_per_stream_completed":done,"actual_total_records_completed":sum(x["records"]for x in rows_partial.values()),"actual_results":results,"partial_counts":rows_partial,"execution_failure":failure,"actual_gpu_reserve_required_B":RESERVE,"min_sampled_free_cuda_B":min([x["cuda_free_B"]for x in readings],default=None),"min_sampled_free_physical_B":min([x["physical_free_B"]for x in readings],default=None),"runtime":{"torch":t.__version__,"numpy":np.__version__,"cuda":t.version.cuda,"cudnn":t.backends.cudnn.version(),"zstd":z.__version__,"exact_frozen_batch":"paired 2, deranged 1; BF16"},"elapsed_seconds":time.perf_counter()-start}
 path=Path(__file__).parent/"actual_independent_exact_q8_recovery_receipt.json";persist(path,out)
 print(json.dumps({"receipt":str(path),"SHA":sha(path),"status":out["status"],"records":done,"actual_results":results,"execution_failure":failure}),flush=True)
 if not ok:raise RuntimeError("Independent exact target restoration is not verified; preserve the receipt")
if __name__=="__main__":main()