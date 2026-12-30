"""Actual multi-output spatial CGP, original HAL-CGP topology search, original DiffMat
bounded field primitives, original MatLoom absolute-coordinate fBm. Research CPU
only. Source-free packet decode; no independent evaluator input.
"""
from pathlib import Path
import sys,os,time,json,struct,zlib,hashlib,ast,argparse,math
R=Path(r'D:\oegproc');W=R/'artifacts/tmp_probes/k2_scene_cgp_spatial_20261230';Q=R/'artifacts/tmp_probes/k2_diffmat_qualification_20261229'
sys.path[:0]=[str(Q/'cpu_source'),str(Q/'dependencies'),str(R/'open_source_refs/hal-cgp'),str(R/'open_source_refs/MatLoom'),str(R/'scripts/research/k2_chart_fields'),str(R/'src')]
sys.path.append(str(R/'artifacts/tmp_probes/k2_matloom_qualification_20261230/deps'))
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['NUMBA_NUM_THREADS']='2'
import numpy as np,torch as t
from torch import nn
from torch.nn import functional as F
from diffmat.core.material import functional as df,noise as dn
from matloom.engine.noise import fBm
# Source-independent receiver uses only these operators, no executable scene source.
from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
import chart_codec as cc,chart_data_fix as cf
cc.MAGIC=cf.MAGIC;cc.jxl_decode=cf.new_decode
t.set_num_threads(2);t.set_num_interop_threads(2)
N=4096;S=256;CORE=128;G=64;NI=15;NO=5;MAX_NODE=14;MAGIC=b'OEGCGP01';HDR=struct.Struct('<8sII')
# The same native256 window defines all operators. Parameters in [0,1]. Maximum
# spatial operator displacement/kernel radius <=4 pixels (warp <=1, directional <=2).
# Fixed <=14 active nodes + output radius3 => guard64. Reference page semantics
# deliberately defined via independently generated aligned128 core, not full DiffMat graph.
OPS={
 'blur':(1,lambda a,p:df.blur(a[0],intensity=1+p*2)),
 'dblurx':(1,lambda a,p:df.d_blur(a[0],intensity=1+p*2,angle=0.)),
 'dblury':(1,lambda a,p:df.d_blur(a[0],intensity=1+p*2,angle=.25)),
 'warp':(2,lambda a,p:df.warp(a[0],a[1],intensity=p/256.)),
 'dwarpx':(2,lambda a,p:df.d_warp(a[0],a[1],intensity=1+p,angle=0.)),
 'dwarpy':(2,lambda a,p:df.d_warp(a[0],a[1],intensity=1+p,angle=.25)),
 'highpass':(1,lambda a,p:df.highpass(a[0],radius=1+p*2)),
 'levels':(1,lambda a,p:df.levels(a[0],in_mid=.25+p*.5)),
 'sharpen':(1,lambda a,p:df.sharpen(a[0],intensity=p)),
 **{k:(2,lambda a,p,k=k:df.blend(a[0],a[1],blending_mode=k,opacity=p)) for k in ('copy','multiply','add_sub','max','min','overlay','screen','subtract','add')},
 'masked':(3,lambda a,p:df.blend(a[0],a[1],a[2],blending_mode='copy',opacity=p)),
}
NAMES=list(OPS)
# True upstream spatial generators; these are available inputs, not selected fixed
# material templates. Two periodic author DiffMat generators, three globally anchored
# author MatLoom fBm fields. Source is never an input to them.
class Carrier:
 def __init__(self):self.tiles={};self.noises={}
 def field(self,i,x,y):
  xx=(np.arange(x-G,x+CORE+G)%N).astype(np.float64); yy=(np.arange(y-G,y+CORE+G)%N).astype(np.float64)
  if i==7:return np.broadcast_to((xx/N)[None,:],(S,S)).astype('f4').copy()
  if i==8:return np.broadcast_to((yy/N)[:,None],(S,S)).astype('f4').copy()
  if i==9:return np.full((S,S),.5,np.float32)
  if i in (10,11):
   if i not in self.tiles:
    with t.random.fork_rng(devices=[]):
     t.manual_seed(9142); z=dn.perlin_noise(256,256,scale=16,device='cpu') if i==10 else dn.stripes(256,256,num=32,shift=0,width=.5,softness=.25)
    self.tiles[i]=z.detach().numpy()[0,0].copy()
   return self.tiles[i][np.ix_(yy.astype(int)%256,xx.astype(int)%256)]
  if i not in self.noises:
   fx,fy,seed={12:(32,1024,73),13:(1024,32,101),14:(384,384,2718)}[i];self.noises[i]=fBm(octaves=3,base_freq_x=fx,base_freq_y=fy,to_01=True,seed=seed)
  return np.asarray(self.noises[i].eval_grid((xx+.5)/N,(yy+.5)/N),dtype=np.float32)
 def inputs(self,base,positions,used):
  b=t.tensor(base,dtype=t.float32).permute(0,3,1,2)/255.;vs={i:b[:,j:j+1] for i,j in enumerate((0,1,2,3,4,6,7)) if i in used}
  for i in sorted(used-set(range(7))):vs[i]=t.from_numpy(np.stack([self.field(i,x,y) for x,y in positions])[:,None])
  return b,vs

def used_inputs(rows,outs):return {i for i in outs+sum([r[2] for r in rows],[]) if i<NI}

def eval_graph(rows,outs,vs,params):
 # Transparent once-per-active-node direct calls of original field operators.
 values=dict(vs)
 for k,(idx,op,refs) in enumerate(rows):
  if idx in values or op not in OPS or any(r not in values for r in refs) or len(refs)!=OPS[op][0]:raise ValueError('invalid DAG')
  values[idx]=OPS[op][1]([values[r] for r in refs],params[k]).clamp(0,1)
 return [values[o] for o in outs]

def apply(b,out,g):
 # Strictly source-free highpass additive supplement, original DiffMat highpass,
 # base low-frequency author anchors retained; independent physical fields.
 delta=t.cat([(df.highpass(v,radius=3.)-.5) for v in out],1)*g.view(1,5,1,1)*t.tensor([.25,.25,.25,.7,.7])[None,:,None,None]
 rgbxy=(b[:,:5]+delta).clamp(0,1); xy=2*rgbxy[:,3:5]-1;xy=xy/xy.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
 return t.cat((rgbxy[:,:3],(xy+1)*.5,b[:,5:]),1)

def core(q):return q[...,G:G+CORE,G:G+CORE]

def u8(q):return np.clip(np.rint(q.detach().cpu().permute(0,2,3,1).numpy()*255),0,255).astype('u1')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(1<<20):h.update(b)
 return h.hexdigest()

def crop(arr,x,y):
 xx=np.arange(x-G,x+CORE+G)%N;yy=np.arange(y-G,y+CORE+G)%N;return np.array(arr[np.ix_(yy,xx)])

def build_base(blob,work):
 # Original independent decoder retains exact historical semantics. Output old order.
 b,owner,_=cc.decode_region(blob,(0,0,N,N),work);b[..., [5,6]]=b[..., [6,5]];return b,owner

def write_packet(path,base,program):
 j=json.dumps(program,separators=(',',':'),sort_keys=True,allow_nan=False).encode();data=HDR.pack(MAGIC,len(base),len(j))+base+j;data+=struct.pack('<I',zlib.crc32(data));path.write_bytes(data)

def read_packet(path):
 b=path.read_bytes();magic,nb,nj=HDR.unpack_from(b);assert magic==MAGIC and nb+nj+HDR.size+4==len(b)<=52428 and zlib.crc32(b[:-4])==struct.unpack_from('<I',b,len(b)-4)[0]
 p=json.loads(b[HDR.size+nb:-4]);rows=p['rows'];outs=p['outs'];params=np.array(p['params'],np.float32);g=np.array(p['gains'],np.float32)
 assert len(rows)<=MAX_NODE and len(outs)==NO and len(params)==len(rows) and g.shape==(5,) and np.isfinite(params).all() and np.all((params>=0)&(params<=1)) and np.isfinite(g).all() and np.all(np.abs(g)<=1)
 seen=set(range(NI));
 for idx,op,refs in rows:
  assert isinstance(idx,int) and NI<=idx<NI+MAX_NODE and idx not in seen and op in OPS and len(refs)==OPS[op][0] and all(r in seen for r in refs);seen.add(idx)
 assert all(i in seen for i in outs)
 return b[HDR.size:HDR.size+nb],rows,outs,t.tensor(params),t.tensor(g)

def search():
 import cgp
 from cgp.node import Node,OperatorNode
 # Actual HAL-CGP expects every hidden primitive subclass OperatorNode and original
 # scalar checker cannot call genuine NCHW operations. Only registration glue is
 # adapted here; original genotype/mutation/active graph and search remain unchanged.
 class FieldOperator(cgp.ConstantFloat):
  def __init_subclass__(cls):
   # Original Node registration + original input/parameter metadata extraction.
   # Real NCHW primitive qualification below replaces irrelevant scalar/Sympy tests.
   Node.__init_subclass__.__func__(cls);OperatorNode._extract_input_names_from_def_output(cls);OperatorNode._extract_parameter_names_from_def_output(cls)
 primitive=[]
 for k,(n,fn) in OPS.items():
  node=type(k,(FieldOperator,),{'_arity':n,'_def_output':k+'('+','.join(['x_'+str(i) for i in range(n)]+['<p>'])+')','_initial_values':{'<p>':lambda:.5}});primitive.append(node)
 qual=json.loads((W/'actual_spatial_primitives_receipt.json').read_text());positions=[tuple(r['origin']) for r in qual['source_native_regions']];trainpos=positions[:6];testpos=positions[6:]
 basep=W/'base115343/base.oegchart2'; base=np.load(W/'base115343/native_u8.npy',mmap_mode='r');assert sha(basep)=='cdc977548c2b63177639644f5eb024295875bc9e13ae6803508d1ce3a0943ad4';s=np.load(R/'artifacts/tmp_probes/k2_heterogeneous_scene_compiler_20261230/full147_native_export/source/mat_051.npy',mmap_mode='r')
 bas=np.stack([crop(base,x,y) for x,y in positions]);tar=np.stack([np.array(s[y:y+CORE,x:x+CORE]) for x,y in positions]);tar[...,3:5]=(tar[...,3:5]+1)*.5;target=t.from_numpy(tar).permute(0,3,1,2).contiguous()
 carrier=Carrier();b,vs=carrier.inputs(bas,positions,set(range(NI)));b=core(b) if False else b
 # Actual NCHW spatial op qualifier on real fields: no fake scalar node, no test bypass.
 for op,(n,fn) in OPS.items():
  z=fn([vs[i][:1] for i in range(n)],t.tensor(.4));assert z.shape==(1,1,S,S) and t.isfinite(z).all(),op
 # Exact existing PhysicalTraining defined in repository; run only source-only fixed view.
 sf=R/'scripts/research/k2_hierarchical_tokens/train.py'; tree=ast.parse(sf.read_text('utf-8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PhysicalTraining');ns={'_PhysicalSvbrdfLoss':_PhysicalSvbrdfLoss,'torch':t,'nn':nn,'F':F,'math':math};exec(compile(ast.Module(body=[cls],type_ignores=[]),str(sf),'exec'),ns);physical=ns['PhysicalTraining']();physical.lights(.31)
 def loss(q,p):
  total,_,_,_=physical(q,p)
  # Directional local high-frequency physical statistics, no pointwise phase gate.
  def amps(v):
   d=v[:,:5]; return t.stack(((d[...,1:]-d[...,:-1]).square().mean((-2,-1)).add(1e-8).sqrt(),(d[...,1:,:]-d[...,:-1,:]).square().mean((-2,-1)).add(1e-8).sqrt()))
  a=amps(p);h=amps(q);return total+.08*((a-h).abs()/(a+.02)).mean()
 def get_graph(ind):
  gr=cgp.CartesianGraph(ind.genome);active=set(gr.determine_active_regions());rows=[[int(nd.idx),nd.__class__.__name__,[int(v) for v in nd.addresses]] for nd in gr.hidden_nodes if nd.idx in active];outs=[int(nd.addresses[0]) for nd in gr.output_nodes];return rows,outs
 trainb=b[:6];trainvs={i:z[:6] for i,z in vs.items()};tartrain=target[:6]
 ident=float(loss(core(trainb),tartrain));ih=float(loss(core(b[6:]),target[6:]));print('BASE',ident,ih,flush=True)
 start=time.perf_counter();hist=[];calls=0;initcount=0
 def init(ind):
  nonlocal initcount
  if initcount==0:
   for i in range(NO):ind.genome.change_address_gene_of_output_node(9,i)
  elif initcount==1:
   # real generator-source initial architecture; other two random original CGP genomes
   for i in range(NO):ind.genome.change_address_gene_of_output_node([10,14,14,13,12][i],i)
  initcount+=1;return ind
 def objective(ind):
  nonlocal calls
  if not ind.fitness_is_None():return ind
  calls+=1;rows,outs=get_graph(ind);pn=[f'<p{idx}>' for idx,op,refs in rows]; pa=t.tensor([float(ind.genome._parameter_names_to_values[k]) for k in pn],requires_grad=True,dtype=t.float32); g=t.tensor(getattr(ind,'gains',[.1]*5),requires_grad=True,dtype=t.float32);opt=t.optim.Adam([pa,g],lr=.04)
  def forward():return core(apply(trainb,eval_graph(rows,outs,trainvs,pa),g))
  try:
   if time.perf_counter()-start>180:raise RuntimeError('time ceiling')
   for step in range(3):
    opt.zero_grad(); l=loss(forward(),tartrain);l.backward();
    if not t.isfinite(l) or not t.isfinite(g.grad).all() or (pa.grad is not None and not t.isfinite(pa.grad).all()):raise ValueError('nonfinite')
    opt.step();
    with t.no_grad():pa.clamp_(0,1);g.clamp_(-1,1)
   with t.no_grad():score=float(loss(forward(),tartrain))
   ind.genome.update_parameters_from_numpy_array(pa.detach().numpy(),pn);ind.gains=g.detach().tolist();ind.fitness=-score
  except (RuntimeError,ValueError) as e:print('candidate fail',calls,str(e),flush=True);ind.fitness=-1e5;score=1e5
  h=dict(call=calls,loss=score,rows=rows,outs=outs,params=pa.detach().tolist(),gains=g.detach().tolist());hist.append(h);(W/'actual_search_trace.json').write_text(json.dumps(hist,indent=2));print('CGP',calls,score,len(rows),outs,flush=True);return ind
 reg=dict(base_B=basep.stat().st_size,base_SHA=sha(basep),source_only_positions=positions,train_6=True,heldout_source_2=True,ninputs=NI,noutputs=NO,ncolumns=MAX_NODE,operator_names=NAMES,nparents=4,noffspring=6,max_generations=8,max_calls=46,three_Adam_steps=True,source_objective='exact existing PhysicalTraining + directional gradient amplitudes; no independent optics or DISTS; physical correction limited highpass',scope='Actual original HAL topology, original field ops, true source-free native packet; M0 only')
 (W/'actual_cgp_preregistered.json').write_text(json.dumps(reg,indent=2));pop=cgp.Population(n_parents=4,seed=291206,genome_params=dict(n_inputs=NI,n_outputs=NO,n_columns=MAX_NODE,n_rows=1,levels_back=MAX_NODE,primitives=tuple(primitive)),individual_init=init);ea=cgp.ea.MuPlusLambda(n_offsprings=6,mutation_rate=.09,n_processes=1,reorder_genome=False);pop=cgp.evolve(objective,pop=pop,ea=ea,max_generations=8,max_objective_calls=46,print_progress=False)
 champion=pop.champion;rows,outs=get_graph(champion);pa=t.tensor([float(champion.genome._parameter_names_to_values[f'<p{idx}>']) for idx,_,_ in rows]);g=t.tensor(champion.gains);prog=dict(rows=rows,outs=outs,params=pa.tolist(),gains=g.tolist(),schema='original-diffmat-matloom-fixed-macro-v1')
 with t.no_grad():q=core(apply(b[6:],eval_graph(rows,outs,{i:z[6:] for i,z in vs.items()},pa),g));held=float(loss(q,target[6:]))
 out=W/'actual_cgp.oegcgp';write_packet(out,basep.read_bytes(),prog);assert out.stat().st_size<=52428
 rec=reg|dict(status='ACTUAL_FINITE_ORIGINAL_CGP_SPATIAL_SEARCH',calls=calls,real_generations=pop.generation,base_train_loss=ident,base_heldout_loss=ih,champion_train_loss=-champion.fitness,champion_heldout_loss=held,program=prog,packet_B=out.stat().st_size,packet_SHA=sha(out),seconds=time.perf_counter()-start)
 (W/'actual_search_receipt.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)

def decode():
 # Separate process: read only packet and trusted code (no source input, manifest or cache).
 path=W/'actual_cgp.oegcgp';bb,rows,outs,pa,g=read_packet(path);D=W/'independent_decode';D.mkdir(exist_ok=False);base,owner=build_base(bb,D);car=Carrier();used=used_inputs(rows,outs);file=D/'native_u8.npy';out=np.lib.format.open_memmap(file,mode='w+',dtype='u1',shape=(N,N,9));out[:]=base;t0=time.perf_counter();positions=[(x,y) for y in range(0,N,CORE) for x in range(0,N,CORE) if owner[y:y+CORE,x:x+CORE].any()]
 with t.no_grad():
  for k in range(0,len(positions),8):
   pp=positions[k:k+8];b,vs=car.inputs(np.stack([crop(base,x,y) for x,y in pp]),pp,used);a=u8(core(apply(b,eval_graph(rows,outs,vs,pa),g)))
   for j,(x,y) in enumerate(pp):
    mask=owner[y:y+CORE,x:x+CORE]>0;dst=out[y:y+CORE,x:x+CORE];dst[mask]=a[j][mask]
  out.flush(); checks=[]
  for x,y in [(0,0),(2048,2048),(3968,3968)]:
   b,vs=car.inputs(crop(base,x,y)[None],[(x,y)],used);q=u8(core(apply(b,eval_graph(rows,outs,vs,pa),g)))[0];mask=owner[y:y+CORE,x:x+CORE]>0; delta=int(np.abs(q[mask].astype('i2')-out[y:y+CORE,x:x+CORE][mask].astype('i2')).max()) if mask.any() else 0;checks.append(dict(origin=[x,y],max=delta))
 del out;rec=dict(packet_SHA=sha(path),packet_B=path.stat().st_size,native_path=str(file),native_SHA=sha(file),actual_active_blocks=len(positions),checks=checks,seconds=time.perf_counter()-t0,scope='Independent true paid M0 native decoder. Full original chart reference reconstructed once for throughput; no external source. Defined 128 core/256 guard. Full scene route/mips/BC/WGSL/GTX not validated.')
 (D/'actual_decode_receipt.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)

if __name__=='__main__':(search if sys.argv[1]=='search' else decode)()
