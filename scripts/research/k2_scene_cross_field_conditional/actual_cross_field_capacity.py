"""Actual source-only cross-field information oracle. Original NAFNet, not production codec."""
from pathlib import Path
import os,sys,ast,types,hashlib,json,time,math,ctypes,struct,zlib,gc,traceback,re
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
import numpy as np, torch as t, zstandard as z
import torch.nn.functional as F
from cross_field_integrity import (require,IntegrityError,ResourcePaused,atomic_json,sha_file,canonical_sha,read_json,verify_file,bound_protocol,source_binding,verify_original_sources,MODEL_CONFIG,OPT_CONFIG,expected_schedule_sha,is_legacy,legacy_root,legacy_training_receipt,bound_artifact_receipt,completed_training_receipt,wait_gpu_headroom,configure_gpu_cap)
R=Path("D:/oegproc"); W=Path(os.environ.get("OEGPROC_CROSS_FIELD_RUN_ROOT",str(legacy_root(R)))).resolve(); P=W/"actual_cross_field_preregister.json"
ORIG=W/"original_nafnet"; TILE=256; STEPS=1800; BATCH=2; SEED=291230
t.set_num_threads(2); t.set_float32_matmul_precision("high"); t.backends.cudnn.benchmark=False
if os.name=="nt":ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
sys.path.insert(0,str(R/"src"))
from oegproc.bc_tail import gpu_lock
sha=sha_file
dump=atomic_json
def load_original():
 d,_=bound_protocol(W,R);verify_original_sources(W,d)
 for name in ["basicsr","basicsr.models","basicsr.models.archs"]:
  mod=types.ModuleType(name);mod.__path__=[];sys.modules[name]=mod
 au=ORIG/"basicsr/models/archs/arch_util.py";a=types.ModuleType("basicsr.models.archs.arch_util");tree=ast.parse(au.read_text("utf8"))
 names={"LayerNormFunction","LayerNorm2d"};nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names];require({n.name for n in nodes}==names,"Original LayerNorm classes not exactly found")
 a.__dict__.update(torch=t,nn=t.nn);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(au),"exec"),a.__dict__);sys.modules[a.__name__]=a
 la=ORIG/"basicsr/models/archs/local_arch.py";lm=types.ModuleType("basicsr.models.archs.local_arch");exec(compile(la.read_text("utf8"),str(la),"exec"),lm.__dict__);sys.modules[lm.__name__]=lm
 na=ORIG/"basicsr/models/archs/NAFNet_arch.py";nm=types.ModuleType("basicsr.models.archs.NAFNet_arch");sys.modules[nm.__name__]=nm
 exec(compile(na.read_text("utf8"),str(na),"exec"),nm.__dict__)
 return nm.NAFNet
class Sources:
 def __init__(self):
  d,_=bound_protocol(W,R);self.rows=d["mat_rows"];self.ids=[];self.arr={};self.info={};self.train={};self.held={}
  for v in self.rows:
   i=v["material"];p=Path(v["source_path"]);verify_file(p,v["source_file_SHA"])
   a=np.load(p,mmap_mode="r");require(list(a.shape)==v["native_shape"] and a.dtype==np.float32,"Actual native source shape/type mismatch")
   self.ids.append(i);self.arr[i]=a;self.info[i]=v;h,w=a.shape[:2]
   self.train[i]=[(y,x) for y in range(0,h,TILE) for x in range(0,w,TILE) if ((x//TILE)+2*(y//TILE))%4!=0]
   self.held[i]=[(y,x) for y in range(0,h,TILE) for x in range(0,w,TILE) if ((x//TILE)+2*(y//TILE))%4==0]
  require(sum(len(v) for v in self.held.values())==576 and sum(len(v) for v in self.train.values())==1728,"Frozen source train/held split changed")
 def read_tile(self,i,c):
  y,x=c;a=np.asarray(self.arr[i][y:y+TILE,x:x+TILE]).copy();require(a.shape==(TILE,TILE,9) and np.isfinite(a).all(),"Invalid actual source tile")
  # Full native source physically canonical signed GL XY; convert sRGB to linear only as normalization.
  a[...,:3]=np.where(a[...,:3]<=.04045,a[...,:3]/12.92,((a[...,:3]+.055)/1.055)**2.4)
  a[...,:3]=a[...,:3]*2-1;a[...,5:]=a[...,5:]*2-1
  return a
 def sample(self,i,j,direction,split,arm):
  coords=self.train[i] if split=="train" else self.held[i];c=coords[j];target=self.read_tile(i,c)
  if arm=="paired":cond=target.copy()
  else:
   c2=coords[(j+13)%len(coords)];require(c2!=c,"Same-material deranged condition equals target tile");cond=self.read_tile(i,c2)
  ix=[3,4] if direction==0 else [0,1,2]
  inp=np.zeros((TILE,TILE,11),np.float32);inp[...,:9]=cond;inp[...,ix]=0;inp[...,9+direction]=1
  realmask=target[...,8]>=2*self.info[i]["source_alpha_cutoff"]-1 if self.info[i]["source_alpha_mode"]=="MASK" else np.ones((TILE,TILE),bool)
  return inp,target[...,ix].copy(),realmask.astype(np.float32),c
def to_gpu(batch):
 x=t.from_numpy(np.stack([a[0] for a in batch])).permute(0,3,1,2).to("cuda")
 y=t.from_numpy(np.stack([a[1] for a in batch])).permute(0,3,1,2).to("cuda")
 m=t.from_numpy(np.stack([a[2] for a in batch]))[:,None].to("cuda");return x,y,m
def model_new(klass):
 t.manual_seed(SEED);t.cuda.manual_seed_all(SEED)
 return klass(img_channel=11,width=32,middle_blk_num=12,enc_blk_nums=[2,2,4,8],dec_blk_nums=[2,2,2,2]).to("cuda")
def estimate(model,sources,arm,step):
 model.eval(); vals=[]
 with t.no_grad():
  for i in sources.ids:
   for d in range(2):
    j=(i+d*5)%len(sources.held[i]);x,y,m=to_gpu([sources.sample(i,j,d,"held",arm)]);ix=[3,4] if d==0 else [0,1,2]
    with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):p=model(x)[:,ix]
    mask_count=float(m.sum().item());v=float((((p.float()-y).abs()*m).sum()/(m.sum()*len(ix)).clamp_min(1)).item()) if mask_count else None
    if v is not None:vals.append((d,v))
 model.train()
 return {"step":step,"normal_L1":float(np.mean([v for d,v in vals if d==0])),"linear_rgb_L1":float(np.mean([v for d,v in vals if d==1]))}
def plan_samples(sources):
 rng=np.random.default_rng(SEED);result=[]
 for step in range(STEPS):
  d=step%2;ids=rng.choice(sources.ids,size=BATCH,replace=True)
  result.append((d,[(int(i),int(rng.integers(len(sources.train[int(i)])))) for i in ids]))
 return result
def initial_state_sha(model):
 h=hashlib.sha256()
 for name,v in sorted(model.state_dict().items()):
  q=v.detach().cpu().contiguous();h.update(json.dumps([name,list(q.shape),str(q.dtype)],separators=(",",":")).encode("utf8"));h.update(q.numpy().tobytes())
 return h.hexdigest()

def make_training_binding(arm,schedule,initial_sha,base):
 return {"schema":"OEGPROC_CROSS_FIELD_TRAINING_BINDING_V2","arm":arm,"source_binding":base,"schedule_SHA":canonical_sha(schedule),"steps":STEPS,"model_config":MODEL_CONFIG,"optimizer_config":OPT_CONFIG,"initial_state_SHA":initial_sha,"training_source_SHA":sha(Path(__file__)),"integrity_source_SHA":sha(Path(__file__).with_name("cross_field_integrity.py")),"physical_resource_reserve_mib":1024,"runtime":{"torch":str(t.__version__),"cuda":t.version.cuda,"numpy":np.__version__,"zstandard":z.__version__,"bf16":bool(t.cuda.is_bf16_supported()),"gpu_name":t.cuda.get_device_name(0),"gpu_capability":list(t.cuda.get_device_capability(0)),"matmul_precision":t.get_float32_matmul_precision()}}

def save_bound_artifact(path,payload,arm,binding,step):
 receipt=path.with_suffix(".json")
 if path.exists() or receipt.exists():
  return bound_artifact_receipt(receipt,path,binding,arm,step)
 tmp=path.with_name(path.name+".tmp");require(not tmp.exists(),"Interrupted artifact save retained: verify or use a fresh run; never silently overwrite")
 t.save(payload,tmp)
 with tmp.open("rb+") as f:f.flush();os.fsync(f.fileno())
 h=sha(tmp);size=tmp.stat().st_size;tmp.replace(path)
 d={"schema":"OEGPROC_CROSS_FIELD_ARTIFACT_V2","file":path.name,"file_SHA":h,"file_B":size,"arm":arm,"completed_steps":step,"binding":binding,"binding_SHA":canonical_sha(binding)}
 dump(receipt,d);return bound_artifact_receipt(receipt,path,binding,arm,step)

def checkpoint(model,opt,sched,step,arm,binding):
 require(type(step) is int and 0<=step<=STEPS,"Invalid actual checkpoint completed step")
 path=W/f"{arm}_checkpoint_{step:06d}.pt";payload={"model":model.state_dict(),"opt":opt.state_dict(),"scheduler":sched.state_dict(),"rng_cpu":t.get_rng_state(),"rng_cuda":t.cuda.get_rng_state(),"step":step,"arm":arm,"binding":binding}
 receipt=save_bound_artifact(path,payload,arm,binding,step)
 pointer={"schema":"OEGPROC_CROSS_FIELD_CHECKPOINT_POINTER_V2","arm":arm,"completed_steps":step,"file":path.name,"receipt_file":path.with_suffix(".json").name,"receipt_SHA":sha(path.with_suffix(".json")),"binding_SHA":canonical_sha(binding)}
 dump(W/(arm+"_latest_pointer.json"),pointer)

def load_checkpoint(model,opt,sched,arm,binding):
 pointer=W/(arm+"_latest_pointer.json")
 if not pointer.exists():
  require(not (W/(arm+"_latest_checkpoint.pt")).exists(),"Unbound historical checkpoint cannot be resumed")
  require(not list(W.glob(f"{arm}_checkpoint_*.pt")),"Orphan checkpoint without validated pointer; preserve evidence, no silent restart")
  return 0
 d=read_json(pointer);step=d.get("completed_steps")
 require(d.get("schema")=="OEGPROC_CROSS_FIELD_CHECKPOINT_POINTER_V2" and d.get("arm")==arm and d.get("binding_SHA")==canonical_sha(binding) and type(step) is int and 0<=step<=STEPS,"Checkpoint pointer source/arm/config/step mismatch")
 path=W/f"{arm}_checkpoint_{step:06d}.pt";rp=path.with_suffix(".json")
 require(d.get("file")==path.name and d.get("receipt_file")==rp.name,"Checkpoint path identity mismatch")
 verify_file(rp,d.get("receipt_SHA"));bound_artifact_receipt(rp,path,binding,arm,step)
 state=t.load(path,map_location="cuda",weights_only=True)
 require(state.get("arm")==arm and state.get("step")==step and state.get("binding")==binding,"Checkpoint payload identity mismatch")
 model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["opt"]);sched.load_state_dict(state["scheduler"]);require(sched.last_epoch==step,"Scheduler actual completed step mismatch")
 t.set_rng_state(state["rng_cpu"].cpu());t.cuda.set_rng_state(state["rng_cuda"].cpu());del state
 return step

def wait_headroom():return wait_gpu_headroom(t)

def train(klass,sources,schedule,arm,base):
 model=model_new(klass);params=sum(v.numel() for v in model.parameters());require(params==29164331,"Original full model parameter count changed")
 binding=make_training_binding(arm,schedule,initial_state_sha(model),base)
 final=W/(arm+"_final_weights.pt")
 if final.exists() or final.with_suffix(".json").exists():
  r=bound_artifact_receipt(final.with_suffix(".json"),final,binding,arm,STEPS);print(json.dumps({"event":"EXISTING_BOUND_COMPLETE_MODEL_REUSE","arm":arm,"SHA":r["file_SHA"],"B":r["file_B"]}),flush=True);del model;gc.collect();t.cuda.empty_cache();return binding,r
 opt=t.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=3e-5)
 buf=[];t0=time.perf_counter();micro=BATCH;start=load_checkpoint(model,opt,sched,arm,binding);completed=start
 print(json.dumps({"arm":arm,"event":"TRAIN_START","parameters":params,"start_step":start,"binding_SHA":canonical_sha(binding),"gpu_free_B":t.cuda.mem_get_info()[0]}),flush=True)
 try:
  for step,(direction,targets) in enumerate(schedule[start:],start=start):
   if step%10==0:wait_headroom()
   a=[sources.sample(i,j,direction,"train",arm) for i,j in targets];ix=[3,4] if direction==0 else [0,1,2]
   while True:
    opt.zero_grad(set_to_none=True);total=0
    try:
     for k in range(0,BATCH,micro):
      x,y,m=to_gpu(a[k:k+micro])
      with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
       pred=model(x)[:,ix];numer=((pred.float()-y).abs()*m).sum((1,2,3));den=(m.sum((1,2,3))*len(ix)).clamp_min(1);loss=(numer/den).sum()/BATCH
      require(bool(t.isfinite(loss)),"Nonfinite actual training loss");loss.backward();total+=float(loss.detach().item());del x,y,m,pred,loss,numer,den
     break
    except t.OutOfMemoryError as e:
     opt.zero_grad(set_to_none=True);t.cuda.empty_cache();gc.collect()
     if micro==1:raise ResourcePaused("OOM at one native source tile; yield GPU") from e
     micro=1;print(json.dumps({"arm":arm,"event":"GPU_MICRO_REDUCED","step":step}),flush=True)
   opt.step();sched.step();completed=step+1;buf.append(total)
   if completed%50==0:
    row={"arm":arm,"event":"TRAIN_PROGRESS","step":completed,"total_steps":STEPS,"actual_train_L1_last50":float(np.mean(buf[-50:])),"seconds_this_run":time.perf_counter()-t0,"gpu_max_allocated_B":t.cuda.max_memory_allocated(),"gpu_free_B":t.cuda.mem_get_info()[0],"microbatch":micro,"binding_SHA":canonical_sha(binding)}
    print(json.dumps(row),flush=True)
    with (W/(arm+"_progress.jsonl")).open("a",encoding="utf8") as f:f.write(json.dumps(row)+"\n")
   if completed%300==0:
    v=estimate(model,sources,arm,completed);v.update(arm=arm,event="FROZEN_SOURCE_VALIDATION",binding_SHA=canonical_sha(binding));print(json.dumps(v),flush=True)
    with (W/(arm+"_progress.jsonl")).open("a",encoding="utf8")as f:f.write(json.dumps(v)+"\n")
    checkpoint(model,opt,sched,completed,arm,binding)
 except (ResourcePaused,KeyboardInterrupt):
  opt.zero_grad(set_to_none=True);checkpoint(model,opt,sched,completed,arm,binding);raise
 require(completed==STEPS and sched.last_epoch==STEPS,"Training did not execute all frozen steps")
 r=save_bound_artifact(final,{k:v.detach().cpu()for k,v in model.state_dict().items()},arm,binding,completed)
 print(json.dumps({"arm":arm,"event":"TRAIN_COMPLETE","steps":completed,"actual_shared_weight_file_B":r["file_B"],"SHA":r["file_SHA"],"seconds_this_run":time.perf_counter()-t0,"binding_SHA":r["binding_SHA"]}),flush=True)
 del model,opt,sched;gc.collect();t.cuda.empty_cache();return binding,r

def main():
 if sys.argv[1:]==["--verify-legacy"]:
  d,base=legacy_training_receipt(W,R,verify_source_files=True);print(json.dumps({"status":"HISTORICAL_6996ce4_WEIGHT_AND_SOURCE_IDENTITY_VERIFIED_NOT_NEW_TRAINING","source_binding":base,"actual_model_SHA":d["actual_model_SHA"],"actual_model_bytes":d["actual_model_bytes"]},indent=2));return
 require(not sys.argv[1:],"Unknown training arguments")
 require(W.is_relative_to((R/"artifacts/tmp_probes").resolve()),"New research run root must stay within repo artifact scratch")
 require(not is_legacy(W,R),"Historical 6996ce4 training is frozen. Use --verify-legacy; any new experiment needs separately preregistered OEGPROC_CROSS_FIELD_RUN_ROOT and PROTOCOL_SHA.")
 base=source_binding(W,R,verify_source_files=False);sources=Sources();klass=load_original();schedule=plan_samples(sources);require(len(schedule)==STEPS and canonical_sha(schedule)==expected_schedule_sha(bound_protocol(W,R)[0]),"Actual schedule differs from independently derived frozen schedule")
 if (W/"actual_cross_field_training_complete.json").exists():
  completed_training_receipt(W,R,verify_source_files=False);print("Bound V2 training already complete; no rerun");return
 arm_bindings={};receipts={}
 with gpu_lock("oegproc-cross-field-source-information-v2",timeout_sec=30):
  print(json.dumps({"event":"ACTUAL_GPU_CAP",**configure_gpu_cap(t,minimum_extra_mib=512)}),flush=True);wait_headroom()
  for arm in ("paired","deranged"):
   b,r=train(klass,sources,schedule,arm,base);arm_bindings[arm]=b;receipts[arm]=r
  out={"schema":"OEGPROC_COMPLETED_CROSS_FIELD_TRAINING_V2","status":"ACTUAL_BOTH_SOURCE_ORACLE_TRAINING_ARMS_COMPLETE_NOT_PRODUCT","source_binding":base,"protocol_SHA":base["protocol_SHA"],"arm_bindings":arm_bindings,"binding_SHA":canonical_sha(arm_bindings),"actual_model_bytes":{a:r["file_B"]for a,r in receipts.items()},"actual_model_SHA":{a:r["file_SHA"]for a,r in receipts.items()},"actual_final_receipt_SHA":{a:sha(W/(a+"_final_weights.json"))for a in receipts},"steps_per_arm":STEPS,"heldout_tiles":sum(map(len,sources.held.values()))}
  dump(W/"actual_cross_field_training_complete.json",out);completed_training_receipt(W,R,verify_source_files=False)
if __name__=="__main__":
 try:main()
 except ResourcePaused as e:
  print(str(e),flush=True);sys.exit(75)
