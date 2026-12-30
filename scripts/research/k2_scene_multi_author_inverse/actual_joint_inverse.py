"""Actual paired vs single observation shared multi-output spatial program inversion.
Original HAL-CGP genome/evolution and DiffMat spatial ops; actual MatLoom absolute fBm.
Original paid geometry and small physical-domain source fields, original SG2MR binding.
Offline research: full native raw reconstruction, not product runtime certification.
"""
from actual_shared_structure import *
import sys,ast,math,argparse
sys.path.insert(0,str(R/'scripts/research/k2_scene_cgp_spatial'))
import actual_cgp_spatial as old
import torch as t
from torch.nn import functional as F
from diffmat.core.material import functional as df
from matloom.engine.noise import fBm
import cgp
from cgp.node import Node,OperatorNode
S=2048;CORE=128;G=64;N=CORE+2*G;NI=13;NO=5;NC=12
OPS=old.OPS
ID=['brick_large_03','brick_small_03']
OBS=[(i,v) for i in range(2) for v in ('a','b')]
TRAIN=[(128,128),(768,128),(1408,384),(384,896),(1152,1024),(1664,1408)]
HOLD=[(384,384),(1280,768),(128,1664),(1664,128)]
MAGIC=b'OEGMAIV1';HDR=struct.Struct('<8sIII')
def bsha(x):return hashlib.sha256(x).hexdigest()
def jbytes(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def raw_native(q):
 ans={}
 for k in ('ddna','diff'):
  r=q[k];assert sha(r['path'])==r['source_file_SHA']
  with Image.open(r['path']) as i:a=np.asarray(i.convert('RGBA').resize((S,S),Image.Resampling.BOX)).copy()
  ans[k]=a
 return ans
def j2(a,B):
 h,w,c=a.shape;out=io.BytesIO();Image.fromarray(a[...,0] if c==1 else a).save(out,format='JPEG2000',no_jp2=True,irreversible=True,num_resolutions=6,quality_mode='rates',quality_layers=[h*w*c/B],mct=int(c==3));return out.getvalue()
def dj(p,c):
 with Image.open(io.BytesIO(p)) as i:
  assert i.format=='JPEG2000' and i.mode==('L' if c==1 else 'RGB');x=np.asarray(i).copy()
 return x[...,None] if c==1 else x
def resize(a,n):return cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA if a.shape[0]>n else cv2.INTER_LINEAR)
def source_controls(arm,src):
 blobs={};meta={}
 for i,k in enumerate(ID):
  geo=(W/f'{k}_{arm}.oegmast').read_bytes();blobs[f'geometry{i}']=geo
  a=src[(i,'a')]['ddna'][...,:2];b=src[(i,'b')]['ddna'][...,:2]
  # Real paired direction source (sign not inferred from DX name); single uses a.
  z=(a.astype('f4')+b.astype('f4'))*.5 if arm=='paired' else a.astype('f4')
  n=resize(z,256);n=np.rint(n).astype('u1')
  for j in range(2):blobs[f'normal{i}_{j}']=j2(n[...,j:j+1],3072)
  for v in ('a','b'):
   a=src[(i,v)];rgb=resize(a['diff'][...,:3],128);blobs[f'color{i}_{v}']=j2(rgb,2048)
   h=np.bincount(a['ddna'][...,3].ravel(),minlength=256);mode=int(h.argmax())
   meta[f'gloss{i}_{v}']=mode;meta[f'gloss_mode_fraction{i}_{v}']=float(h[mode]/(S*S))
 return blobs,meta
def physical_controls(blobs):
 ctx={}
 for i in range(2):
  m=decode_geometry(blobs[f'geometry{i}']);d=cv2.distanceTransform((m>0).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE);e=cv2.distanceTransform((m==0).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  # Paid shape and signed distance evaluated once at native; no source map access.
  mask=resize(m.astype('f4')/255,S);sd=resize(np.clip(d-e,-8,8)/16+.5,S);din=resize(np.clip(d,0,8)/8,S)
  nx=resize(dj(blobs[f'normal{i}_0'],1)[...,0],S).astype('f4')/255;ny=resize(dj(blobs[f'normal{i}_1'],1)[...,0],S).astype('f4')/255
  for v in ('a','b'):
   rgb=resize(dj(blobs[f'color{i}_{v}'],3),S).astype('f4')/255.
   ctx[(i,v)]=[mask,sd,din,nx,ny,*[rgb[...,j] for j in range(3)]]
 return ctx
def idx(x):return np.arange(x-G,x+CORE+G)%S
def field_crop(arr,x,y):return np.asarray(arr[np.ix_(idx(y),idx(x))],np.float32)
# Independent deterministic absolute coordinates, family/variant seeds are fixed schema.
def noise_field(i,v,j,x,y):
 fx,fy,seed={8:(32,32,132),9:(128,128,816),10:(512,512,1228),11:(128,768,223),12:(768,128,821)}[j]
 seed+=i*104729 +(0 if v=='a' else 2161)
 return np.asarray(fBm(octaves=3,base_freq_x=fx,base_freq_y=fy,to_01=True,seed=seed).eval_grid((idx(x)+.5)/S,(idx(y)+.5)/S),np.float32)
def inputs(ctx,pairs,used=set(range(NI))):
 vals={}
 for j in sorted(used):
  if j<8:z=np.stack([field_crop(ctx[(i,v)][j],x,y) for i,v,x,y in pairs])
  else:z=np.stack([noise_field(i,v,j,x,y) for i,v,x,y in pairs])
  vals[j]=t.from_numpy(z[:,None])
 # Base raw RGB and XY from actual paid controls.
 base=t.from_numpy(np.stack([np.stack([field_crop(ctx[(i,v)][j],x,y) for j in (5,6,7,3,4)]) for i,v,x,y in pairs]))
 return base,vals
def rows_graph(ind):
 g=cgp.CartesianGraph(ind.genome);active=set(g.determine_active_regions())
 return [[int(nd.idx),nd.__class__.__name__,[int(v) for v in nd.addresses]] for nd in g.hidden_nodes if nd.idx in active],[int(nd.addresses[0]) for nd in g.output_nodes]
def eval_nodes(rows,outs,inputs,params):
 a=dict(inputs)
 for k,(i,name,ref) in enumerate(rows):
  assert i not in a and name in OPS and len(ref)==OPS[name][0] and all(r in a for r in ref)
  a[i]=OPS[name][1]([a[r] for r in ref],params[k]).clamp(0,1)
 return [a[o] for o in outs]
def render(base,vals,rows,outs,pa,g,observ):
 z=eval_nodes(rows,outs,vals,pa);v=t.cat(z,1)
 # Per-output source-anchored low-frequency controls preserved, nonlinear graph creates
 # structural and microstructure corrections. Separate source observation branch gains.
 # Normal may vary independent XY rather than an artificially integrable one-height surface.
 h=t.cat([(df.highpass(z1,radius=3.)-.5) for z1 in z],1)
 gains=g[observ].view(-1,NO,1,1)
 q=(base+h*gains*t.tensor([.3,.3,.3,1.,1.])[None,:,None,None]).clamp(0,1)
 n=2*q[:,3:]-1;n=n/n.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
 return t.cat([q[:,:3],(n+1)*.5],1)
def core(q):return q[...,G:G+CORE,G:G+CORE]
def source_target(src,pairs):
 a=[]
 for i,v,x,y in pairs:
  r=src[(i,v)];a.append(np.concatenate([r['diff'][y:y+CORE,x:x+CORE,:3],r['ddna'][y:y+CORE,x:x+CORE,:2]],axis=-1))
 return t.from_numpy(np.stack(a)).permute(0,3,1,2).float()/255.
def obsid(pairs):return t.tensor([OBS.index((i,v)) for i,v,_,_ in pairs],dtype=t.long)
def loss(q,s):
 # Raw observations of authored RGB / signed normal domains. Do not invent b's PBR.
 # Lowpass positional structure + local gradient RMS and mean, no source pixel hard gate.
 q=q.clone();s=s.clone()
 q[:,3:]=q[:,3:]*2-1;s[:,3:]=s[:,3:]*2-1
 l=0.
 for k in (4,16):
  l+=F.l1_loss(F.avg_pool2d(q,k),F.avg_pool2d(s,k))
  a=(F.avg_pool2d(q.square(),k)-F.avg_pool2d(q,k).square()).clamp_min(1e-7).sqrt()
  b=(F.avg_pool2d(s.square(),k)-F.avg_pool2d(s,k).square()).clamp_min(1e-7).sqrt()
  l+=.7*F.l1_loss(a,b)
 for dim in (2,3):
  x=t.diff(q,dim=dim).square().mean(dim=(2,3)).add(1e-7).sqrt()
  y=t.diff(s,dim=dim).square().mean(dim=(2,3)).add(1e-7).sqrt()
  l+=.5*F.l1_loss(x,y)
 return l
def search_arm(arm,ctx,src,blobs,meta,bind):
 train=[(i,v,x,y) for i,v in OBS if arm=='paired' or v=='a' for x,y in TRAIN]
 hold=[(i,v,x,y) for i,v in OBS for x,y in HOLD]
 base,vs=inputs(ctx,train);target=source_target(src,train);oi=obsid(train)
 hb,hv=inputs(ctx,hold);ht=source_target(src,hold);ho=obsid(hold)
 class FieldOperator(cgp.ConstantFloat):
  def __init_subclass__(cls):
   Node.__init_subclass__.__func__(cls);OperatorNode._extract_input_names_from_def_output(cls);OperatorNode._extract_parameter_names_from_def_output(cls)
 primitive=[]
 for name,(n,fn) in OPS.items():
  # unique class names per arm because original CGP Node registry is global.
  node=type(arm+'_'+name,(FieldOperator,),{'_arity':n,'_def_output':name+'('+','.join(['x_'+str(i) for i in range(n)]+['<p>'])+')','_initial_values':{'<p>':lambda:.5}});primitive.append(node)
 calls=0;initcount=0;hist=[];start=time.perf_counter()
 def get(ind):
  rows,outs=rows_graph(ind);return [[i,n[len(arm)+1:],ref] for i,n,ref in rows],outs
 def init(ind):
  nonlocal initcount
  if initcount==0:
   for j,o in enumerate((5,6,7,3,4)):ind.genome.change_address_gene_of_output_node(o,j)
  elif initcount==1:
   for j,o in enumerate((8,8,10,11,12)):ind.genome.change_address_gene_of_output_node(o,j)
  initcount+=1;return ind
 def obj(ind):
  nonlocal calls
  if not ind.fitness_is_None():return ind
  calls+=1;rows,outs=get(ind);pn=[f'<p{idx}>' for idx,op,refs in rows];pa=t.tensor([float(ind.genome._parameter_names_to_values[k]) for k in pn],requires_grad=True,dtype=t.float32);g=t.tensor(getattr(ind,'gains',[[.1]*5 for _ in OBS]),dtype=t.float32,requires_grad=True)
  opt=t.optim.Adam([pa,g],lr=.04)
  try:
   for _ in range(3):
    opt.zero_grad();l=loss(core(render(base,vs,rows,outs,pa,g,oi)),target);l.backward()
    if not t.isfinite(l) or not t.isfinite(g.grad).all() or (pa.grad is not None and not t.isfinite(pa.grad).all()):raise ValueError('nonfinite')
    opt.step()
    with t.no_grad():pa.clamp_(0,1);g.clamp_(-1,1)
   with t.no_grad():l=float(loss(core(render(base,vs,rows,outs,pa,g,oi)),target))
   ind.genome.update_parameters_from_numpy_array(pa.detach().numpy(),pn);ind.gains=g.detach().tolist();ind.fitness=-l
  except (ValueError,RuntimeError) as e:
   l=1e5;ind.fitness=-l;print('candidate fail',arm,calls,str(e),flush=True)
  hist.append(dict(call=calls,raw_source_loss=l,rows=rows,outs=outs,params=pa.detach().tolist(),gains=g.detach().tolist()));dump(W/f'{arm}_trace.json',hist)
  print('JOINT_GRAPH',arm,calls,l,len(rows),flush=True);return ind
 # Register no fake scalar functions; genuine original NCHW ops direct one per active DAG.
 pop=cgp.Population(n_parents=4,seed=291203,genome_params=dict(n_inputs=NI,n_outputs=NO,n_columns=NC,n_rows=1,levels_back=NC,primitives=tuple(primitive)),individual_init=init)
 ea=cgp.ea.MuPlusLambda(n_offsprings=4,mutation_rate=.10,n_processes=1,reorder_genome=False)
 pop=cgp.evolve(obj,pop=pop,ea=ea,max_generations=5,max_objective_calls=24,print_progress=False)
 c=pop.champion;rows,outs=get(c);pa=t.tensor([float(c.genome._parameter_names_to_values[f'<p{idx}>']) for idx,_,_ in rows]);g=t.tensor(c.gains)
 with t.no_grad():
  pred=core(render(hb,hv,rows,outs,pa,g,ho));d={}
  for k,o in enumerate(OBS):
   s= [j for j,p in enumerate(hold) if p[:2]==o];d[str(o)]={'base':float(loss(core(hb)[s],ht[s])),'graph':float(loss(pred[s],ht[s]))}
 prog=dict(schema='actual-author-pair-spatial-v1',arm=arm,rows=rows,outs=outs,params=pa.tolist(),gains=g.tolist(),scalar_gloss=meta,materials=[[61,86],[62,204]],slots=[[191,193],[195,197]],native_side=S,source_observation_branch=['a','b'])
 path=W/f'{arm}.oegmaiv';write_packet(path,blobs,prog,bind)
 receipt=dict(arm=arm,calls=calls,generation=pop.generation,program=prog,heldout_source_raw_by_observation=d,bytes=path.stat().st_size,sha256=sha(path),controls={k:len(v) for k,v in blobs.items()},seconds=time.perf_counter()-start,scope='Actual original shared multi-output spatial DAG, native raw source-only train/holdout, no independent eval, true full packet includes both b colors and original scene binding.')
 dump(W/f'{arm}_receipt.json',receipt);print('ARM_COMPLETE',receipt,flush=True)
def write_packet(path,blobs,prog,bind):
 # All blob bytes, explicit lengths and actual CRC, paid source/scene binding.
 m=dict(program=prog,components={k:[len(v),bsha(v)] for k,v in blobs.items()},binding_SHA=bsha(bind));x=jbytes(m);raw=HDR.pack(MAGIC,len(x),len(bind),sum(len(z) for z in blobs.values()))+x+bind+b''.join(blobs[k] for k in sorted(blobs));path.write_bytes(raw+struct.pack('<I',zlib.crc32(raw)))
def read_packet(path):
 raw=path.read_bytes();mg,n,nb,nc=HDR.unpack_from(raw);assert mg==MAGIC and HDR.size+n+nb+nc+4==len(raw)<=104857 and zlib.crc32(raw[:-4])==struct.unpack('<I',raw[-4:])[0]
 m=json.loads(raw[HDR.size:HDR.size+n]);pos=HDR.size+n;bind=raw[pos:pos+nb];pos+=nb;assert bsha(bind)==m['binding_SHA'];blobs={}
 for k,(n,h) in m['components'].items():
  z=raw[pos:pos+n];pos+=n;assert bsha(z)==h;blobs[k]=z
 assert pos==len(raw)-4
 return blobs,m['program'],bind
def search():
 # Actual original paid binding contains real 254 scene metadata, separately counted once.
 sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
 b=Bundle(T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc');bind=b.blob(b.metadata['binding_sha'])
 entries={x['author_base_stem']:x for x in J(M)['actual_entries']};src={(i,v):raw_native(entries[k]['actual_pair_raw_srcs'][v]) for i,k in enumerate(ID) for v in ('a','b')}
 reg=dict(source_geometry_preregister_SHA=sha(W/'preregistered_geometry.json'),source_manifest_SHA=sha(M),geometry_receipt_SHA=sha(W/'actual_geometry_qualification.json'),actual_train_native_origins=TRAIN,actual_source_holdout_native_origins=HOLD,source_observations=OBS,single_observations=['a'],paired_observations=['a','b'],actual_shared_source_binding_B=len(bind),actual_shared_source_binding_SHA=bsha(bind),raw_fields='RGB and original signed normal XY, no invented B rough/metal',operations=list(OPS),shared_nodes=NC,outputs=NO,parents=4,offspring=4,generations=5,max_calls=24,adam_steps=3,seed=291203,scope='Fixed one single and one multi-observation graph search, complete native both active source groups; b is source-only supervision. Pay all actual geometry, color, shared normal controls, original binding and graph parameters. Runtime source code/CPU dependencies separately accounted and not certified.')
 dump(W/'preregistered_joint_inverse.json',reg)
 for arm in ('single','paired'):
  if (W/f'{arm}_receipt.json').exists():continue
  blobs,meta=source_controls(arm,src);ctx=physical_controls(blobs);search_arm(arm,ctx,src,blobs,meta,bind);del ctx;gc.collect() if 'gc' in globals() else None
def decode(arm):
 # New process, only paid program+actual original runtime. No source DDS reads.
 blobs,p,bind=read_packet(W/f'{arm}.oegmaiv');ctx=physical_controls(blobs)
 sys.path.insert(0,str(T/'k2_scene_heterogeneous_basis_20261229/cohort_min_150000_max_300000/frozen_receiver'));from basis_decoder import ns
 mats={m['mat_index']:m for m in ns['decode_bistro_material_bindings_independent'](bind)};outdir=W/f'decode_{arm}';outdir.mkdir(exist_ok=False)
 rows=p['rows'];outs=p['outs'];pa=t.tensor(p['params']);g=t.tensor(p['gains']);used={j for j in outs+sum([x[2] for x in rows],[]) if j<NI}
 native=[]
 for i in range(2):
  # Only active a scene materials; b source-only not encoded as fake physical material.
  pairs=[(i,'a',x,y) for y in range(0,S,CORE) for x in range(0,S,CORE)];a=np.empty((S,S,5),np.uint8)
  with t.no_grad():
   for k in range(0,len(pairs),8):
    q=pairs[k:k+8];b,vs=inputs(ctx,q,used);z=core(render(b,vs,rows,outs,pa,g,obsid(q))).permute(0,2,3,1).numpy();z=np.rint(np.clip(z,0,1)*255).astype('u1')
    for j,(_,_,x,y) in enumerate(q):a[y:y+CORE,x:x+CORE]=z[j]
  # Original raw slot fields and exact existing canonical binding logic for all aliases.
  nm,bc=p['slots'][i];d={nm:{'nx':a[...,3],'ny':a[...,4],'gloss':np.full((S,S),p['scalar_gloss'][f'gloss{i}_a'],np.uint8)},bc:{'diff':a[...,:3]}}
  for mi in p['materials'][i]:
   m=mats[mi];assert m['slots']=={'bc':bc,'nm':nm}
   dest=outdir/f'mat_{mi:03d}_native_u8.npy';out=np.lib.format.open_memmap(dest,mode='w+',dtype='u1',shape=(S,S,9));h=hashlib.sha256()
   for y in range(0,S,256):
    z=ns['_eval_bistro_crop_maps'](m,d,y,0,256,S,apply_metal_deadzone=True,apply_f0_ringing_guard=True)
    f=np.concatenate((z['albedo'],.5*np.stack([z['nx'],z['ny']],-1)+.5,np.stack([z['ao'],z['rough'],z['metal'],z['aux']],-1)),axis=-1)
    f=np.rint(np.clip(f,0,1)*255).astype('u1');out[y:y+256]=f;h.update(f.tobytes())
   out.flush();del out;native.append(dict(material=mi,path=str(dest),file_sha256=sha(dest),native_SHA=h.hexdigest(),shape=[S,S,9]))
  for x,y in ((0,0),(1024,1024),(1920,1920)):
   q=[(i,'a',x,y)];b,v=inputs(ctx,q,used)
   with t.no_grad():z=np.rint(core(render(b,v,rows,outs,pa,g,obsid(q)))[0].permute(1,2,0).numpy()*255).astype('u1')
   assert np.array_equal(z,a[y:y+CORE,x:x+CORE])
  print('DECODE_FAMILY',arm,i,native[-2:],flush=True)
 dump(outdir/'actual_native_receipt.json',dict(packet_SHA=sha(W/f'{arm}.oegmaiv'),packet_B=(W/f'{arm}.oegmaiv').stat().st_size,actual_native=native,scope='Actual original paid geometry/controls/graph and original SG2MR; three raw local core replays exactly match full native; full small geometry fields are decoded once, product Halo/GPU/BC/Mip not certified.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['search','decode']);p.add_argument('--arm',choices=['single','paired']);a=p.parse_args();search() if a.mode=='search' else decode(a.arm)
