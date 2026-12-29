"""Actual anonymous source-only closed-library original graph inference.
No truth read. Actual GLSL original shader bodies, original normal map Sobel.
Native final decode uses original Material Maker CLI with full author graph.
"""
from pathlib import Path
import sys,os,json,re,time,math,struct,zlib,hashlib,subprocess,gc
import numpy as np
from scipy import fft,optimize
from PIL import Image
ROOT=Path(r'D:\oegproc')
BASE=ROOT/'artifacts/tmp_probes/k2_blind_program_20261229'
W=BASE/'encoder';W.mkdir(exist_ok=True)
OBS=BASE/'observations'
LIB=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
GLDEP=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C43_bark_local_glsl/deps'
MM=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
MM_EXE=MM/'portable/material_maker_1_8_windows/material_maker.exe'
NORMAL=MM/'author/addons/material_maker/nodes/normal_map2.mmg'
sys.path[:0]=[str(GLDEP),str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_intrinsic_relief'),str(MM/'exr_reader')]
from common import sha,write_json,restrict_cpu,save_ab
from material_graph_author_workflow import export
from material_graph_packet import graph_refs,idle
from oegproc.bc_tail import gpu_lock
import moderngl,zstandard as zstd,OpenEXR
restrict_cpu()
IDS=(2077,2079,2080,2087)
N=2048
KEYS=('albedo','nx','ny','rough','metal','ao','aux')
SPEC={
2077:dict(discrete={'rows':list(range(4,41,2)),'across':list(range(1,13)),'headers':list(range(7))},stage=('rows','across'),cont=('relief','mortar','depth','offset','irregular','edges','damage','surface','shades','smears','weather','accent1','accent2')),
2079:dict(discrete={'panels':list(range(9)),'bolts':list(range(13)),'pattern':list(range(4)),'stripes':list(range(1,17))},stage=('size','panels'),cont=('relief','chips','size','flake','cracks','scratch','primer','rust','stains','blister','dents','peel','brush','gloss','fade','dirt')),
2080:dict(discrete={'threads':list(range(32,257,16)),'weave':list(range(6)),'pattern':list(range(4)),'stripes':list(range(1,9))},stage=('threads','weave'),cont=('relief','open','twist','slub','crook','fuzz','pills','wavy','wrinkle','wear','shades','fleck','sheen')),
2087:dict(discrete={'layout':list(range(5))},stage=('layout','size'),cont=('relief','size','crackw','crackd','cross','wander','vary','flaky','fibre','marks','peel','knots','lichen','moss','dark','wet','shades'))}
def graph(i):
 p=LIB/f'author_graph_{i}.ptex'
 d=json.loads(p.read_bytes());assert not graph_refs(d)
 n=next(n for n in d['nodes'] if n.get('type')=='shader' and len(n['shader_model'].get('instance',''))>1000)
 assert n['seed_locked'];return p,d,n
def points(seed,side):
 rng=np.random.default_rng(seed);step=N//side
 yy,xx=np.indices((side,side));p=np.stack([xx*step,yy*step],axis=-1).reshape(-1,2)+rng.integers(0,step,size=(side*side,2))
 return p.astype('i4')
def load_obs(tag):
 p=OBS/f'sample_{tag}.npz'
 with np.load(p) as d:
  assert set(d.files)==set(KEYS)
  a={k:np.asarray(d[k],np.float32) for k in KEYS}
 for k in KEYS:assert a[k].shape==((N,N,3) if k=='albedo' else (N,N)) and np.isfinite(a[k]).all()
 return p,a
def target(a,pts):
 x,y=pts.T;return np.column_stack([a['albedo'][y,x],a['nx'][y,x],a['ny'][y,x],a['rough'][y,x],a['metal'][y,x],a['aux'][y,x]]).astype('f4')
def shader(d,n,i):
 sm=n['shader_model'];p=n['parameters'];u={f'p_{k}':float(v) for k,v in p.items()};u['p_seed']=float(n['seed_int'])/4294967296
 subs={'name':'author','seed':'p_seed',**{k:'p_'+k for k in p}}
 core=re.sub(r'\$\(([^)]+)\)',lambda m:subs[m.group(1)],sm['global']+'\n'+sm['instance']);assert '$' not in core and 'texture(' not in core and 'imageLoad' not in core
 normalnode=next(x for x in d['nodes'] if x.get('type')=='normal_map2');assert normalnode['parameters']['param2']==0 and normalnode['parameters']['strength']==1
 orig='\n'.join(next(x for x in json.loads(NORMAL.read_bytes())['nodes'] if x['name']=='edge_detect_1')['shader_model']['instance'])
 orig=orig.replace('$name','author').replace('$algo','0').replace('$in','sample_author_height');assert '$' not in orig
 # Original locked material seed and physical shader: evaluate exact native texel centers and author's buffered Sobel at 1 native pixel offsets.
 s="""#version 430
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Coords { ivec2 coords[]; };
layout(std430,binding=1) writeonly buffer Heights { float heights[]; };
layout(std430,binding=2) writeonly buffer Center { vec4 center[]; };
uniform int count;
const float PI=3.14159265359;
const float TAU=2.0*PI;
"""+'\n'.join('uniform float '+k+';' for k in u)+'\n'+core+"""
void main(){
 uint j=gl_GlobalInvocationID.x; if(j>=uint(count)*9u)return;
 uint sampleid=j/9u; uint k=j%9u;
 ivec2 ip=coords[sampleid]+ivec2(int(k%3u)-1,int(k/3u)-1);
 ip=(ip%2048+2048)%2048;
 vec2 uv=(vec2(ip)+0.5)/2048.0;
 vec4 m;vec4 v=author_core(uv,m);
 heights[j]=v.x*p_relief*0.16;
 if(k==4u){
  vec3 x=1.055*pow(vec3(0.5+0.5*v.z),vec3(1.0/2.4))-0.055;
  center[2u*sampleid]=vec4(floor(clamp(x,0.,1.)*255.)/255.,v.y);
  center[2u*sampleid+1u]=vec4("""+('v.w' if i==2079 else '0.')+""",1.,0.,0.);
 }
}
"""
 nn="""#version 430
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Coords { ivec2 coords[]; };
layout(std430,binding=1) readonly buffer Heights { float heights[]; };
layout(std430,binding=2) readonly buffer Center { vec4 center[]; };
layout(std430,binding=3) writeonly buffer Results { vec4 outbuf[]; };
uniform int count;
uint current_id;
float sample_author_height(vec2 uv){
 ivec2 k=ivec2(floor(uv*2048.0))-coords[current_id]+ivec2(1);
 return heights[current_id*9u+uint(k.y*3+k.x)];
}
"""+orig+"""
void main(){
 uint j=gl_GlobalInvocationID.x; if(j>=uint(count))return;
 current_id=j;
 vec2 uv=(vec2(coords[j])+0.5)/2048.0;
 vec3 nn=nm_author(uv,1.0,2048.0);
 vec3 encoded=nn*vec3(-1.,1.,-1.)+vec3(1.,0.,1.);
 vec3 q=floor(clamp(encoded,0.,1.)*255.)/127.5-1.;
 q=normalize(q);q.y=-q.y;
 outbuf[2*j]=vec4(center[2*j].rgb,q.x);
 outbuf[2*j+1]=vec4(q.y,center[2*j].a,center[2*j+1].xy);
}
"""
 # verify original exact output expressions; material controls remain white/default.
 assert sm['outputs'][2]['rgb']=='vec3(1.055*pow((0.5+0.5*$(name_uv)_v.z), 1.0/2.4)-0.055)'
 assert sm['outputs'][4]['f']=='$(name_uv)_v.x*$(relief)*0.16'
 assert sm['outputs'][1]['f']=='$(name_uv)_v.y' and sm['outputs'][3]['f']=='$(name_uv)_v.w'
 (W/f'candidate_{i}_actual_author.glsl').write_text(s,'utf8',newline='\n')
 (W/f'candidate_{i}_actual_author_sobel.glsl').write_text(nn,'utf8',newline='\n')
 return s,nn,u
class GPU:
 def __init__(self,i,ctx):
  self.i=i;self.path,self.d,self.n=graph(i);self.default=dict(self.n['parameters'])
  s,nn,u=shader(self.d,self.n,i);self.ctx=ctx;self.shader=ctx.compute_shader(s);self.normal=ctx.compute_shader(nn);self.u=u
  self.buf=None;self.dst=None;self.npts=0
  self.bounds={v['name']:(float(v['min']),float(v['max'])) for v in self.n['shader_model']['parameters'] if v['type']=='float'}
  self.bounds.update({v['name']:(0.,float(len(v['values'])-1)) for v in self.n['shader_model']['parameters'] if v['type']=='enum'})
  self.count=0
 def samples(self,p):
  if self.buf:self.buf.release();self.dst.release();self.hbuf.release();self.cbuf.release()
  self.npts=len(p);self.buf=self.ctx.buffer(np.ascontiguousarray(p).tobytes());self.hbuf=self.ctx.buffer(reserve=36*len(p));self.cbuf=self.ctx.buffer(reserve=32*len(p));self.dst=self.ctx.buffer(reserve=32*len(p))
  self.shader['count'].value=len(p);self.normal['count'].value=len(p)
 def run(self,p):
  self.buf.bind_to_storage_buffer(0);self.hbuf.bind_to_storage_buffer(1);self.cbuf.bind_to_storage_buffer(2);self.dst.bind_to_storage_buffer(3)
  for k,v in self.u.items():
   if k in self.shader:self.shader[k].value=p.get(k[2:],v)
  self.shader.run(group_x=math.ceil(self.npts*9/64));self.ctx.memory_barrier();self.normal.run(group_x=math.ceil(self.npts/64));self.ctx.memory_barrier()
  self.count+=1
  return np.frombuffer(self.dst.read(),dtype='f4').reshape(self.npts,8).copy()
 def close(self):
  if self.buf:self.buf.release();self.dst.release();self.hbuf.release();self.cbuf.release()
  self.shader.release();self.normal.release()
def fval(t,q):
 # Source-domain only, equalized physical severity; no DISTS/visual Judge.
 delta=(q-t)*np.array([1,1,1,.9,.9,1,1,1],np.float32)
 aligned=float(np.mean(delta**2))
 # Statistics compare actual full source sample distributions; not a substitute for aligned real output.
 dist=float(np.mean((np.quantile(t,[.1,.5,.9],axis=0)-np.quantile(q,[.1,.5,.9],axis=0))**2))
 return .85*aligned+.15*dist
def structural(g,t):
 p=g.default.copy();sp=SPEC[g.i];a,b=sp['stage'];vals={}
 for k in (a,b):
  if k in sp['discrete']:vals[k]=sp['discrete'][k]
  else:
   lo,hi=g.bounds[k];vals[k]=list(np.linspace(lo,hi,17))
 best=(float('inf'),p)
 for va in vals[a]:
  for vb in vals[b]:
   q=dict(p,**{a:float(va),b:float(vb)});v=fval(t,g.run(q))
   if v<best[0]:best=v,q
 return best
def fit(g,source,tag,initial=None,cpu=False):
 # Broad actual original structure enumeration on a small deterministic stratified source set,
 # then coordinate discrete scan, actual bounded SciPy Powell optimisation, repeated on larger samples.
 start=time.perf_counter();stage=[]
 side0=8 if cpu else 16;g.samples(points(31927,side0));t=target(source,points(31927,side0));base=fval(t,g.run(g.default))
 if initial is None:best,p=structural(g,t)
 else:p=initial.copy();best=fval(t,g.run(p))
 stage.append(dict(stage='structural',objective=best,params=p.copy(),default_score=base))
 spec=SPEC[g.i];p=p.copy()
 for k,values in spec['discrete'].items():
  if k in spec['stage']:continue
  for v in values:
   q=dict(p,**{k:float(v)});s=fval(t,g.run(q))
   if s<best:best,p=s,q
 stage.append(dict(stage='remaining_discrete_scan',objective=best,params=p.copy()))
 # Complete continuous source-only coordinate search using mature scipy minimize_scalar.
 # Include all candidate continuous controls, with actual bounded search, two source-resolution phases.
 for side,cycles in (((8,2),(16,1)) if cpu else ((24,2),(36,2))):
  pts=points(7103+side,side);g.samples(pts);t=target(source,pts);best=fval(t,g.run(p))
  for c in range(cycles):
   for k in spec['cont']:
    lo,hi=g.bounds[k]
    # Global 1D coarse scan then actual bounded local refinement, retaining incumbent.
    xs=np.unique(np.r_[np.linspace(lo,hi,7 if cpu else 9),p[k]])
    vals=[]
    for x in xs:
     q=dict(p,**{k:float(x)});vals.append(fval(t,g.run(q)))
    j=int(np.argmin(vals))
    if float(vals[j])<best:best,p=float(vals[j]),dict(p,**{k:float(xs[j])})
    if j>0 or j<len(xs)-1:
     l=float(xs[max(0,j-1)]);r=float(xs[min(len(xs)-1,j+1)])
     if r>l:
      def one(v):return fval(t,g.run(dict(p,**{k:float(v)})))
      z=optimize.minimize_scalar(one,bounds=(l,r),method='bounded',options={'maxiter':(9 if cpu else 14),'xatol':max(1e-5,(hi-lo)*.0005)})
      if float(z.fun)<best:best,p=float(z.fun),dict(p,**{k:float(z.x)})
   # Revisit all discrete controls after adjusted continuous values; actual fixed program may have coupled structure.
   for k,values in spec['discrete'].items():
    for x in values:
     q=dict(p,**{k:float(x)});v=fval(t,g.run(q))
     if v<best:best,p=v,q
   stage.append(dict(stage=f'coordinate_{side}_{c}',objective=best,params=p.copy()))
 # Joint bounded Powell, kept only if held objective improves over same source sample.
 pts=points(31091,16 if cpu else 36);g.samples(pts);t=target(source,pts)
 co=list(spec['cont']);x0=np.array([p[k] for k in co]);bounds=[g.bounds[k] for k in co];initial=fval(t,g.run(p))
 def obj(x):return fval(t,g.run(dict(p,**{k:float(v) for k,v in zip(co,x)})))
 rs=optimize.minimize(obj,x0,bounds=bounds,method='Powell',options={'maxiter':(2 if cpu else 3),'maxfev':(140 if cpu else 350),'xtol':.001,'ftol':1e-5})
 if float(rs.fun)<initial:p=dict(p,**{k:float(v) for k,v in zip(co,rs.x)})
 # Independent encoder selection sample (not truth/visual evaluation data).
 pts=points(73126,32 if cpu else 52);g.samples(pts);tt=target(source,pts);qq=g.run(p);score=fval(tt,qq)
 out=dict(candidate_id=g.i,params=p,actual_selection_objective=score,seconds=time.perf_counter()-start,actual_gpu_evaluations=g.count,source_fit_steps=stage,actual_graph_source_sha=sha(g.path),actual_encoder_selection_points=len(pts))
 print('FIT',tag,g.i,score,out['seconds'],p,flush=True)
 return out
def infer(tag):
 path,a=load_obs(tag);out=W/tag;out.mkdir(exist_ok=True)
 assert not (out/'frozen_choice.json').exists()
 cpu=os.environ.get('OEG_BLIND_CPU')=='1'
 if cpu:
  assert os.environ['GALLIUM_DRIVER']=='llvmpipe' and os.environ['LIBGL_ALWAYS_SOFTWARE']=='1'
  assert Path(os.environ['GLCONTEXT_WIN_LIBGL']).resolve()==(W/'mesa_cpu/opengl32.dll').resolve()
  from contextlib import nullcontext
  lock=nullcontext()
 else:
  assert idle()[0], 'GPU not idle'
  lock=gpu_lock('oegproc-blind-original-program-inference',timeout_sec=20)
 with lock:
  ctx=moderngl.create_standalone_context(require=430)
  if cpu:assert 'llvmpipe' in ctx.info['GL_RENDERER'].lower()
  backend=dict(renderer=ctx.info['GL_RENDERER'],version=ctx.info['GL_VERSION'],cpu_software=cpu)
  print('BACKEND',backend,flush=True);rows=[]
  if cpu:
   # Bounded actual coarse retrieval, one or two plausible families receive full source-domain optimization.
   retrieval=[]
   for i in IDS:
    t0=time.perf_counter();g=GPU(i,ctx)
    try:
     pts=points(31927,8);g.samples(pts);t=target(a,pts);v,p=structural(g,t)
     # Revisit remaining discrete before ranking, using actual candidate shader.
     for k,vs in SPEC[i]['discrete'].items():
      if k in SPEC[i]['stage']:continue
      for x in vs:
       pp=dict(p,**{k:float(x)});z=fval(t,g.run(pp))
       if z<v:v,p=z,pp
     pts=points(73126,16);g.samples(pts);tt=target(a,pts);v=fval(tt,g.run(p))
     retrieval.append(dict(candidate_id=i,score=v,params=p,seconds=time.perf_counter()-t0,evaluations=g.count))
     print('RETRIEVAL',tag,i,v,retrieval[-1]['seconds'],flush=True)
    finally:g.close()
   write_json(out/'actual_coarse_retrieval.json',dict(actual_all_families=retrieval,backend=backend,scope='Complete original shader evaluations; deterministic source-only candidate retrieval.'))
   retrieval.sort(key=lambda v:v['score'])
   # Fixed compute allocation: most plausible candidate plus the second iff coarse score within 50%.
   selected=[retrieval[0]]
   if retrieval[1]['score']<=retrieval[0]['score']*1.5:selected.append(retrieval[1])
   for rr in selected:
    g=GPU(rr['candidate_id'],ctx)
    try:r=fit(g,a,tag,initial=rr['params'],cpu=True);rows.append(r);write_json(out/f"fit_{rr['candidate_id']}.json",r)
    finally:g.close()
  else:
   for i in IDS:
    g=GPU(i,ctx)
    try:r=fit(g,a,tag);rows.append(r);write_json(out/f'fit_{i}.json',r)
    finally:g.close()
  ctx.release()
 best=min(rows,key=lambda x:x['actual_selection_objective']);p,d,n=graph(best['candidate_id'])
 for k,v in best['params'].items():n['parameters'][k]=float(v)
 # Preserve original full source graph and exact author source. Native source decode independent.
 graphbytes=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode('utf8');b=struct.pack('<8sHHI',b'OEGBLIND',N,best['candidate_id'],len(graphbytes))+zstd.ZstdCompressor(level=12).compress(graphbytes);b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
 f=out/'frozen_candidate.oegblind';f.write_bytes(b)
 rec=dict(anonymous_sample=tag,source_observation_sha=sha(path),selection=best,actual_execution_backend=backend,all_candidates=[dict(candidate_id=x['candidate_id'],score=x['actual_selection_objective'],seconds=x['seconds']) for x in rows],actual_packet_B=len(b),actual_bpp=len(b)*8/N**2,actual_packet_sha=sha(f),actual_original_graph_raw_B=len(graphbytes),runtime_dependency_B=sum(x.stat().st_size for x in (MM_EXE,MM_EXE.parent/'override.cfg',MM_EXE.parent/'c35_wait_device.gd')),runtime_scope='Original complete author CLI reference only; not bounded GPU or product certificate.',blind_scope='Four public candidate graph topologies, hidden sample program and params; locked public author seed retained, no arbitrary graph synthesis. Input anonymous PBR only; no source/ground truth program access.')
 write_json(out/'frozen_choice.json',rec);print('FROZEN',tag,rec['actual_packet_B'],best['candidate_id'],best['actual_selection_objective'],flush=True)
def decode(tag):
 out=W/tag;f=out/'frozen_candidate.oegblind';b=f.read_bytes();magic,n,i,rawlen=struct.unpack_from('<8sHHI',b);assert magic==b'OEGBLIND' and n==N and zlib.crc32(b[:-4])&0xffffffff==struct.unpack_from('<I',b,len(b)-4)[0]
 g=zstd.ZstdDecompressor().decompress(b[16:-4],max_output_size=rawlen);assert len(g)==rawlen
 d=json.loads(g);assert not graph_refs(d)
 pg=out/'decode_from_packet.ptex';pg.write_bytes(g);raw=out/'independent_original_native'
 if os.environ.get('OEG_BLIND_CPU_VK')=='1':
  # Explicit single CPU Vulkan ICD; no GPU lock bypass. Driver choice verified by original Godot log.
  icd=Path(os.environ['VK_DRIVER_FILES']).resolve()
  assert icd.name in ('vk_swiftshader_icd.json','lvp_icd.x86_64.json','lvp_icd.json') and icd.is_file()
  assert Path(os.environ['VK_ICD_FILENAMES']).resolve()==icd
  raw.mkdir(exist_ok=False);cmd=[str(MM_EXE),'--rendering-driver','vulkan','--rendering-method','forward_plus','--export-material','--target','Blender','--size',str(N),'-o',str(raw),str(pg)]
  t=time.perf_counter()
  with (raw/'cpu_original_cli.log').open('wb') as log:
   z=subprocess.run(cmd,cwd=MM_EXE.parent,stdout=log,stderr=subprocess.STDOUT,timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
  log=(raw/'cpu_original_cli.log').read_text('utf8',errors='replace')
  assert 'Using Device' in log and any(k in log.lower() for k in ('swiftshader','llvmpipe','lavapipe')) and 'nvidia geforce' not in log,log[:3000]
  r=dict(return_code=z.returncode,seconds=time.perf_counter()-t,command=cmd,cpu_icd=str(icd),cpu_icd_sha=sha(icd),log_sha=sha(raw/'cpu_original_cli.log'),actual_cpu_device_log=log[:1000],files=[dict(filename=x.name,actual_bytes=x.stat().st_size,sha=sha(x)) for x in raw.iterdir() if x.is_file()])
 else:r=export(pg,raw,N)
 assert r['return_code']==0
 def png(s):
  p=next(raw.glob('*_'+s+'.png'));return np.asarray(Image.open(p),np.float32)/255.
 def scalar(s,default):
  q=list(raw.glob('*_'+s+'.exr'))
  if not q:return np.full((N,N),default,np.float32)
  return np.clip(OpenEXR.File(str(q[0]),separate_channels=True).channels()['R'].pixels.astype('f4'),0,1)
 albedo=png('albedo');normal=png('normal')[:,:,:3]*2-1;normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1e-8)
 a={'albedo':albedo[:,:,:3],'nx':normal[:,:,0],'ny':-normal[:,:,1],'rough':scalar('rough',1),'metal':scalar('metal',float(d['nodes'][0]['parameters']['metallic'])),'ao':scalar('occlusion',1),'aux':albedo[:,:,3] if albedo.shape[2]==4 else np.ones((N,N),np.float32)}
 assert all(v.shape[:2]==(N,N) for v in a.values());np.savez(out/'independent_native_nine.npz',**a)
 write_json(out/'decode_receipt.json',dict(actual_packet_sha=sha(f),actual_graph_from_packet_sha=sha(pg),native_output_sha=sha(out/'independent_native_nine.npz'),actual_original_full_cli=r,source_free=True,actual_9_channels=list(a),runtime_scope='Full original author native decoder; no product local/BC/Mip claim.'))
 print('DECODED',tag,sha(out/'independent_native_nine.npz'),flush=True)
def evaluate(tag):
 out=W/tag;path,a=load_obs(tag)
 native=out/'independent_native_nine.npz'
 if not native.exists():native=out/'cpu_port_native_nine.npz'
 with np.load(native) as z:q={k:z[k] for k in KEYS}
 metrics={}
 for k in KEYS:
  d=a[k].astype('f4')-q[k].astype('f4');metrics[k]=dict(MAE=float(np.mean(abs(d))),RMSE=float(np.sqrt(np.mean(d*d))))
 ab=save_ab(a,q,out/'visual')
 write_json(out/'independent_visual_receipt.json',dict(actual_source_and_decoded_native_shapes=[N,N],actual_source_sha=sha(path),actual_decoded_sha=sha(native),actual_decoder_file=str(native),diagnostic_channel_error=metrics,actual_native_AB=ab,scope='Source-independent full original graph output. Pixel error diagnostic, no visual product judgement.'))
 print('EVAL',tag,metrics,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['infer','decode','evaluate']);p.add_argument('tag',choices=['A','B','C']);x=p.parse_args();globals()[x.mode](x.tag)
