"""Actual source-only cross-field information oracle. Original NAFNet, not production codec."""
from pathlib import Path
import os,sys,ast,types,hashlib,json,time,math,ctypes,struct,zlib,gc,traceback
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
import numpy as np, torch as t, zstandard as z
import torch.nn.functional as F
R=Path("D:/oegproc"); W=R/"artifacts/tmp_probes/k2_scene_cross_field_conditional_20261230"; P=W/"actual_cross_field_preregister.json"
ORIG=W/"original_nafnet"; TILE=256; STEPS=1800; BATCH=2; SEED=291230
t.set_num_threads(2); t.set_float32_matmul_precision("high"); t.backends.cudnn.benchmark=False
if os.name=="nt":ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
sys.path.insert(0,str(R/"src"))
from oegproc.bc_tail import gpu_lock
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(p,x):
 tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n");tmp.replace(p)
def load_original():
 d=json.loads(P.read_text("utf8"))
 for n,h in d["original_source_SHA"].items():assert sha(ORIG/n)==h
 for name in ["basicsr","basicsr.models","basicsr.models.archs"]:
  mod=types.ModuleType(name);mod.__path__=[];sys.modules[name]=mod
 au=ORIG/"basicsr/models/archs/arch_util.py";a=types.ModuleType("basicsr.models.archs.arch_util");tree=ast.parse(au.read_text("utf8"))
 names={"LayerNormFunction","LayerNorm2d"};nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names];assert {n.name for n in nodes}==names
 a.__dict__.update(torch=t,nn=t.nn);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(au),"exec"),a.__dict__);sys.modules[a.__name__]=a
 la=ORIG/"basicsr/models/archs/local_arch.py";lm=types.ModuleType("basicsr.models.archs.local_arch");exec(compile(la.read_text("utf8"),str(la),"exec"),lm.__dict__);sys.modules[lm.__name__]=lm
 na=ORIG/"basicsr/models/archs/NAFNet_arch.py";nm=types.ModuleType("basicsr.models.archs.NAFNet_arch");sys.modules[nm.__name__]=nm
 exec(compile(na.read_text("utf8"),str(na),"exec"),nm.__dict__)
 return nm.NAFNet
class Sources:
 def __init__(self):
  d=json.loads(P.read_text());self.rows=d["mat_rows"];self.ids=[];self.arr={};self.info={};self.train={};self.held={}
  for v in self.rows:
   i=v["material"];p=Path(v["source_path"]);assert sha(p)==v["source_file_SHA"]
   a=np.load(p,mmap_mode="r");assert list(a.shape)==v["native_shape"] and a.dtype==np.float32
   self.ids.append(i);self.arr[i]=a;self.info[i]=v;h,w=a.shape[:2]
   self.train[i]=[(y,x) for y in range(0,h,TILE) for x in range(0,w,TILE) if ((x//TILE)+2*(y//TILE))%4!=0]
   self.held[i]=[(y,x) for y in range(0,h,TILE) for x in range(0,w,TILE) if ((x//TILE)+2*(y//TILE))%4==0]
  assert sum(len(v) for v in self.held.values())==576
 def read_tile(self,i,c):
  y,x=c;a=np.asarray(self.arr[i][y:y+TILE,x:x+TILE]).copy();assert a.shape==(TILE,TILE,9) and np.isfinite(a).all()
  # Full native source physically canonical signed GL XY; convert sRGB to linear only as normalization.
  a[...,:3]=np.where(a[...,:3]<=.04045,a[...,:3]/12.92,((a[...,:3]+.055)/1.055)**2.4)
  a[...,:3]=a[...,:3]*2-1;a[...,5:]=a[...,5:]*2-1
  return a
 def sample(self,i,j,direction,split,arm):
  coords=self.train[i] if split=="train" else self.held[i];c=coords[j];target=self.read_tile(i,c)
  if arm=="paired":cond=target.copy()
  else:
   c2=coords[(j+13)%len(coords)];assert c2!=c;cond=self.read_tile(i,c2)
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
def checkpoint(model,opt,sched,step,arm):
 path=W/(arm+"_latest_checkpoint.pt");tmp=path.with_suffix(".tmp")
 t.save({"model":model.state_dict(),"opt":opt.state_dict(),"scheduler":sched.state_dict(),"step":step,"arm":arm},tmp);tmp.replace(path)
def wait_headroom():
 for k in range(60):
  free,total=t.cuda.mem_get_info()
  if free>=900*1024**2:return
  t.cuda.empty_cache();time.sleep(2)
 raise RuntimeError("GPU live external free memory stayed below protected 900 MiB for 120 seconds")
def train(klass,sources,schedule,arm):
 model=model_new(klass);params=sum(v.numel() for v in model.parameters());opt=t.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=3e-5)
 buf=[];t0=time.perf_counter();micro=BATCH;start=0;cp=W/(arm+"_latest_checkpoint.pt")
 if cp.exists():
  state=t.load(cp,map_location="cuda",weights_only=True);assert state["arm"]==arm;model.load_state_dict(state["model"]);opt.load_state_dict(state["opt"]);sched.load_state_dict(state["scheduler"]);start=state["step"];del state
 print(json.dumps({"arm":arm,"event":"TRAIN_START","parameters":params,"start_step":start,"original_config":"SIDD width32 2/2/4/8 +12 +2/2/2/2, 11 channels","gpu_free_B":t.cuda.mem_get_info()[0]}),flush=True)
 for step,(direction,targets) in enumerate(schedule[start:],start=start):
  if step%25==0:wait_headroom()
  a=[sources.sample(i,j,direction,"train",arm) for i,j in targets]; ix=[3,4] if direction==0 else [0,1,2]
  while True:
   opt.zero_grad(set_to_none=True);total=0;failed=False
   try:
    for k in range(0,BATCH,micro):
     x,y,m=to_gpu(a[k:k+micro])
     with t.autocast("cuda",dtype=t.bfloat16,enabled=t.cuda.is_bf16_supported()):
      pred=model(x)[:,ix]
      # Per source tile normalized equally; actual effective batch unchanged.
      numer=((pred.float()-y).abs()*m).sum((1,2,3));den=(m.sum((1,2,3))*len(ix)).clamp_min(1)
      loss=(numer/den).sum()/BATCH
     if not t.isfinite(loss):raise ValueError("Nonfinite actual training loss")
     loss.backward();total+=float(loss.detach().item());del x,y,m,pred,loss,numer,den
    break
   except t.OutOfMemoryError:
    failed=True;opt.zero_grad(set_to_none=True);t.cuda.empty_cache();gc.collect()
    if micro==1:raise
    micro=1;print(json.dumps({"arm":arm,"event":"GPU_MICRO_REDUCED","step":step}),flush=True)
   if not failed:break
  opt.step();sched.step();buf.append(total)
  if (step+1)%50==0:
   row={"arm":arm,"event":"TRAIN_PROGRESS","step":step+1,"total_steps":STEPS,"actual_train_L1_last50":float(np.mean(buf[-50:])),"seconds_this_run":time.perf_counter()-t0,"gpu_max_allocated_B":t.cuda.max_memory_allocated(),"gpu_free_B":t.cuda.mem_get_info()[0],"microbatch":micro}
   print(json.dumps(row),flush=True)
   with (W/(arm+"_progress.jsonl")).open("a",encoding="utf8") as f:f.write(json.dumps(row)+"\n")
  if (step+1)%300==0:
   v=estimate(model,sources,arm,step+1);v.update(arm=arm,event="FROZEN_SOURCE_VALIDATION")
   print(json.dumps(v),flush=True)
   with (W/(arm+"_progress.jsonl")).open("a",encoding="utf8") as f:f.write(json.dumps(v)+"\n")
   checkpoint(model,opt,sched,step+1,arm)
 path=W/(arm+"_final_weights.pt");t.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)
 print(json.dumps({"arm":arm,"event":"TRAIN_COMPLETE","steps":STEPS,"actual_shared_weight_file_B":path.stat().st_size,"SHA":sha(path),"seconds_this_run":time.perf_counter()-t0}),flush=True)
 del model,opt,sched;gc.collect();t.cuda.empty_cache()
def main():
 sources=Sources();klass=load_original();schedule=plan_samples(sources)
 t.cuda.set_per_process_memory_fraction(.52,0)
 with gpu_lock("oegproc-cross-field-source-information-20261230",timeout_sec=30):
  wait_headroom()
  for arm in ("paired","deranged"):
   p=W/(arm+"_final_weights.pt")
   if not p.exists():train(klass,sources,schedule,arm)
   else:print(json.dumps({"event":"EXISTING_COMPLETE_MODEL_REUSE","arm":arm,"SHA":sha(p),"B":p.stat().st_size}),flush=True)
  dump(W/"actual_cross_field_training_complete.json",{"status":"ACTUAL_BOTH_SOURCE_ORACLE_TRAINING_ARMS_COMPLETE","scope":"Two shared source-oracle models, no independent visual/paid model candidate","protocol_SHA":sha(P),"actual_model_bytes":{a:(W/(a+"_final_weights.pt")).stat().st_size for a in ("paired","deranged")},"actual_model_SHA":{a:sha(W/(a+"_final_weights.pt")) for a in ("paired","deranged")},"steps_per_arm":STEPS,"heldout_tiles":sum(map(len,sources.held.values()))})
if __name__=="__main__":main()
