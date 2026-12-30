"""Whole-response causal multi-observation graph: actual paid geometry main normal
branch + original DiffMat normal blending and shared spatial CGP, with actual
original PhysicalTraining on all active canonical aliases. Source-only."""
from actual_joint_inverse import *
import actual_joint_inverse as JI
import gc
from torch import nn
from oegproc.codec.gate2_ab_fitter import _PhysicalSvbrdfLoss
# Extract actual source objective, same original repository code.
phy=R/'scripts/research/k2_hierarchical_tokens/train.py';tree=ast.parse(phy.read_text('utf-8'));cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='PhysicalTraining')
scope=dict(_PhysicalSvbrdfLoss=_PhysicalSvbrdfLoss,torch=t,nn=nn,F=F,math=math);exec(compile(ast.Module(body=[cls],type_ignores=[]),str(phy),'exec'),scope)
physical=scope['PhysicalTraining']();physical.lights(0.)
NGAIN=9
def xyz(xy):
 n=2*xy-1;n=n/n.square().sum(1,keepdim=True).clamp_min(1.).sqrt()
 z=(1-n.square().sum(1,keepdim=True)).clamp_min(1e-8).sqrt();return t.cat(((n+1)*.5,(z+1)*.5),1)
def full_response(base,vals,rows,outs,pa,g,observ):
 z=eval_nodes(rows,outs,vals,pa);p=g[observ].view(-1,NGAIN,1,1)
 # Full geometry is a required main branch, not highpass residual only.
 # Original source signs measured on actual raw XY versus signed EDT; inverse
 # distance + dx execution convention aligns both axes to the paid original raw fields.
 h=df.blend(z[0],vals[1],vals[0],opacity=p[:,0:1])
 relief=df.normal(1-h,normal_format='dx',intensity=8*p[:,1:2])
 n0=xyz(base[:,3:5])
 n1=df.normal_blend(relief,n0,vals[0],opacity=p[:,2:3])
 detail=df.normal(z[2],normal_format='dx',intensity=6*p[:,3:4])
 n2=df.normal_combine(n1,detail,mode='whiteout')
 # Explicit independent signed direction branch, not forced integrable height.
 n3=df.normal_blend(xyz(t.cat(z[3:5],1)),n2,vals[0],opacity=p[:,4:5])
 # Authored dirt/tint is full layer mixture; no fixed highpass-only output.
 tint=p[:,6:9].expand(-1,-1,N,N)
 rgb=df.blend(tint,base[:,:3],z[1],opacity=p[:,5:6])
 return t.cat([rgb,n3[:,:2]],1).clamp(0,1)
def srgb_to_lin(a):return t.where(a<=.04045,a/12.92,((a+.055)/1.055).clamp_min(0)**2.4)
def lin_to_srgb(a):return t.where(a<=.0031308,a*12.92,1.055*a.clamp_min(1e-9)**(1/2.4)-.055)
# Mechanical differentiable translation of actual legacy_ddna.specgloss_to_metalrough
# and original SG2MR evaluator for this fixed known OPAQUE DDNA no-MR/no-AO path.
# Forward parity is measured against actual canonical native source with exact raw input.
def physical_adapter(x,m,gloss):
 assert m['workflow']=='ddna' and m['alpha_mode']=='OPAQUE' and set(m['slots'])=={'bc','nm'}
 df3=t.tensor(m['diffuse_factor'][:3])[None,:,None,None];sf3=t.tensor(m['specular_factor'][:3])[None,:,None,None]
 d=srgb_to_lin(x[:,:3])*df3;s=sf3.expand_as(d);dielec=.04;w=t.tensor([.3,.59,.11])[None,:,None,None];sp=s.amax(1,keepdim=True);oms=(1-sp).clamp(0,1);db=(d*w).sum(1,keepdim=True);sb=(s*w).sum(1,keepdim=True);b=db*oms/(1-dielec)+sb-2*dielec;c=dielec-sb
 me=((-b+(b*b-4*dielec*c).clamp_min(1e-12).sqrt())/(2*dielec)).clamp(0,1)
 om=1-me;bd=d*oms/(1-dielec)/om.clamp_min(1e-6);bs=(s-dielec*om)/me.clamp_min(1e-6);bcol=(bs*me.square()+bd*(1-me.square())).clamp(0,1);rgb=lin_to_srgb(bcol).clamp(0,1)
 me=t.where(me<.02,0.,me);me=t.where((db>=.004)&(sp<.048),0.,me)
 xy=((x[:,3:5]*2-1)*m['normal_scale']).clamp(-.98,.98)*.5+.5
 one=t.ones_like(x[:,:1]);rough=one*min(1.,max(.04,1-gloss/255*m['glossiness_factor']))
 return t.cat((rgb,xy,one,rough,me,one),1)
def actual_truth(pairs,mats):
 # All active actual authored canonical PBR source arrays, source-only.
 root=T/'k2_heterogeneous_scene_compiler_20261230/full147_native_export/source'
 ids=[[61,86],[62,204]];out={};pr={}
 for i,v,x,y in pairs:
  if v=='a':
   for mi in ids[i]:
    if mi not in pr:pr[mi]=np.load(root/f'mat_{mi:03d}.npy',mmap_mode='r')
 for i in range(2):
  js=[j for j,p in enumerate(pairs) if p[0]==i and p[1]=='a']
  for mi in ids[i]:
   a=np.stack([np.array(pr[mi][pairs[j][3]:pairs[j][3]+CORE,pairs[j][2]:pairs[j][2]+CORE]) for j in js]);a[...,3:5]=.5+.5*a[...,3:5];out[mi]=(js,t.from_numpy(a).permute(0,3,1,2))
 return out
def objective(q,target,pairs,truth,mats,meta):
 # Physical primary active a all real canonical aliases; b raw-only auxiliary, no invented nine fields.
 vals=[]
 for mi,(js,p) in truth.items():
  i=pairs[js[0]][0];a=physical_adapter(q[js],mats[mi],meta[f'gloss{i}_a']);v,_,_,_=physical(a,p);vals.append(v)
 total=t.stack(vals).mean()
 bs=[j for j,k in enumerate(pairs) if k[1]=='b']
 if bs:total+=.25*loss(q[bs],target[bs])
 return total
def fit(arm,ctx,src,blobs,meta,bind,mats):
 train=[(i,v,x,y) for i,v in OBS if arm=='paired' or v=='a' for x,y in TRAIN]
 hold=[(i,v,x,y) for i,v in OBS for x,y in HOLD]
 base,vs=inputs(ctx,train);tar=source_target(src,train);oi=obsid(train);truth=actual_truth(train,mats)
 hb,hv=inputs(ctx,hold);ht=source_target(src,hold);ho=obsid(hold);htruth=actual_truth(hold,mats)
 # Actual exact active raw-source mapping against independently retained original source,
 # only gloss mode may differ; all actual supplied physical values must match numerically.
 parity={}
 for mi,(js,p) in truth.items():
  i=train[js[0]][0];a=physical_adapter(tar[js],mats[mi],meta[f'gloss{i}_a'])
  d=(a-p).abs();parity[str(mi)]=dict(max_by_field=d.amax((0,2,3)).tolist(),mean_by_field=d.mean((0,2,3)).tolist())
  assert float(d[:,:6].max())<.0001 and float(d[:,7:].max())<.0001,('SG2MR parity',mi,parity[str(mi)])
 print('ACTUAL_PHYSICAL_PARITY',arm,parity,flush=True)
 class FieldOperator(cgp.ConstantFloat):
  def __init_subclass__(cls):
   Node.__init_subclass__.__func__(cls);OperatorNode._extract_input_names_from_def_output(cls);OperatorNode._extract_parameter_names_from_def_output(cls)
 primitive=[]
 for name,(n,fun) in OPS.items():
  prefix=arm+'full_';node=type(prefix+name,(FieldOperator,),{'_arity':n,'_def_output':name+'('+','.join(['x_'+str(i) for i in range(n)]+['<p>'])+')','_initial_values':{'<p>':lambda:.5}});primitive.append(node)
 calls=0;initcount=0;hist=[];start=time.perf_counter()
 def get(ind):
  r,o=rows_graph(ind);return [[i,n[len(arm+'full_'):],k] for i,n,k in r],o
 def init(ind):
  nonlocal initcount
  # Actual structural main branch as seed plus genuine random original graph seeds.
  if initcount<2:
   for j,o in enumerate((1,0,10,3,4) if initcount==0 else (2,8,12,11,9)):ind.genome.change_address_gene_of_output_node(o,j)
  initcount+=1;return ind
 def obj(ind):
  nonlocal calls
  if not ind.fitness_is_None():return ind
  calls+=1;r,o=get(ind);pn=[f'<p{idx}>' for idx,op,refs in r];pa=t.tensor([float(ind.genome._parameter_names_to_values[k]) for k in pn],requires_grad=True,dtype=t.float32);g=t.tensor(getattr(ind,'gains',[[.2,.5,.7,.1,.1,.1,.5,.4,.3] for _ in OBS]),dtype=t.float32,requires_grad=True)
  opt=t.optim.Adam([pa,g],lr=.04)
  try:
   for k in range(3):
    opt.zero_grad();l=objective(core(full_response(base,vs,r,o,pa,g,oi)),tar,train,truth,mats,meta);l.backward()
    if not t.isfinite(l) or not t.isfinite(g.grad).all() or (pa.grad is not None and not t.isfinite(pa.grad).all()):raise ValueError('nonfinite')
    opt.step()
    with t.no_grad():pa.clamp_(0,1);g.clamp_(0,1)
   with t.no_grad():l=float(objective(core(full_response(base,vs,r,o,pa,g,oi)),tar,train,truth,mats,meta))
   ind.genome.update_parameters_from_numpy_array(pa.detach().numpy(),pn);ind.gains=g.detach().tolist();ind.fitness=-l
  except (RuntimeError,ValueError) as e:l=1e5;ind.fitness=-l;print('FULL_GRAPH_FAILED',arm,calls,str(e),flush=True)
  hist.append(dict(call=calls,actual_source_objective=l,rows=r,outs=o,params=pa.detach().tolist(),gains=g.detach().tolist()));dump(W/f'{arm}_full_trace.json',hist);print('FULL_GRAPH',arm,calls,l,len(r),flush=True);return ind
 pop=cgp.Population(n_parents=4,seed=291203,genome_params=dict(n_inputs=NI,n_outputs=NO,n_columns=NC,n_rows=1,levels_back=NC,primitives=tuple(primitive)),individual_init=init)
 ea=cgp.ea.MuPlusLambda(n_offsprings=4,mutation_rate=.10,n_processes=1,reorder_genome=False)
 pop=cgp.evolve(obj,pop=pop,ea=ea,max_generations=5,max_objective_calls=24,print_progress=False)
 c=pop.champion;r,o=get(c);pa=t.tensor([float(c.genome._parameter_names_to_values[f'<p{idx}>']) for idx,_,_ in r]);g=t.tensor(c.gains)
 with t.no_grad():
  pred=core(full_response(hb,hv,r,o,pa,g,ho));d={}
  for mi,(js,p) in htruth.items():
   i=hold[js[0]][0];bb=physical_adapter(core(hb)[js],mats[mi],meta[f'gloss{i}_a']);cc=physical_adapter(pred[js],mats[mi],meta[f'gloss{i}_a']);x,_,_,_=physical(bb,p);y,_,_,_=physical(cc,p);d[str(mi)]=dict(base=float(x),full=float(y))
  for i,v in OBS:
   js=[j for j,k in enumerate(hold) if k[:2]==(i,v)];d[str((i,v))]=dict(raw_base=float(loss(core(hb)[js],ht[js])),raw_full=float(loss(pred[js],ht[js])))
 prog=dict(schema='actual-author-pair-full-response-v2',arm=arm,rows=r,outs=o,params=pa.tolist(),gains=g.tolist(),scalar_gloss=meta,materials=[[61,86],[62,204]],slots=[[191,193],[195,197]],native_side=S,source_observation_branch=['a','b'])
 path=W/f'{arm}_full.oegmaiv';write_packet(path,blobs,prog,bind)
 rec=dict(arm=arm,calls=calls,generation=pop.generation,program=prog,heldout_source_only_physical=d,actual_physical_adapter_parity=parity,bytes=path.stat().st_size,sha256=sha(path),controls={k:len(v) for k,v in blobs.items()},seconds=time.perf_counter()-start,scope='Full response actual paid shape/normal blending and original physical source objective, no independent eval.')
 dump(W/f'{arm}_full_receipt.json',rec);print('FULL_ARM_COMPLETE',rec,flush=True)
def run():
 sys.path.insert(0,str(R/'scripts/research/k2_scene_bundle_replay'));from bundle import Bundle
 b=Bundle(T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc');bind=b.blob(b.metadata['binding_sha'])
 sys.path.insert(0,str(T/'k2_scene_heterogeneous_basis_20261229/cohort_min_150000_max_300000/frozen_receiver'));from basis_decoder import ns
 mats={m['mat_index']:m for m in ns['decode_bistro_material_bindings_independent'](bind)}
 entries={x['author_base_stem']:x for x in J(M)['actual_entries']};src={(i,v):raw_native(entries[k]['actual_pair_raw_srcs'][v]) for i,k in enumerate(ID) for v in ('a','b')}
 dump(W/'preregistered_full_response.json',dict(previous_geometry_receipt_SHA=sha(W/'actual_geometry_qualification.json'),previous_joint_inverse_protocol_SHA=sha(W/'preregistered_joint_inverse.json'),physical_training_source_SHA=sha(phy),original_source_pair_manifest_SHA=sha(M),actual_fixed_two_arms=['single','paired'],source_train=TRAIN,source_holdout=HOLD,source_binding_SHA=bsha(bind),actual_target='Original PhysicalTraining all4 active source canonical aliases, auxiliary raw b no fake fields; full structure normal branch mandatory per original DiffMat normal/normal_blend/normal_combine, independent direction and full color mask blend; identical old actual source controls and original graph mutation; no highpass-only residual, no new density/weights',fixed_calls=24))
 for arm in ('single','paired'):
  if (W/f'{arm}_full_receipt.json').exists():continue
  blobs,oldprog,oldbind=read_packet(W/f'{arm}.oegmaiv');assert oldbind==bind
  ctx=physical_controls(blobs);fit(arm,ctx,src,blobs,oldprog['scalar_gloss'],bind,mats);del ctx;gc.collect()
if __name__=='__main__':run()
