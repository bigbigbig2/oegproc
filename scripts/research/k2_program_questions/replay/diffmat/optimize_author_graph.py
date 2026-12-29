from pathlib import Path
import sys,os,json,time,hashlib
W=Path(__file__).resolve().parent;ROOT=Path(r'D:\oegproc');sys.path[:0]=[str(W/'cpu_source'),str(W/'dependencies')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import torch as th
th.set_num_threads(2);th.set_num_interop_threads(2)
import numpy as np
from PIL import Image
from diffmat import MaterialGraphTranslator as MGT,config_logger
from diffmat.core.material import Renderer
config_logger('none')
p=ROOT/'open_source_refs/diffmat/test/sbs/match_v1/technical_fabric_scales.sbs';r=W/'author_graph_optimization';r.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export(arm,out):
 for k,m in zip(Renderer.CHANNELS,out):
  a=m.detach().cpu().numpy()[0].transpose(1,2,0);np.save(r/f'{arm}_{k}.npy',a);u=np.rint(a.clip(0,1)*255).astype(np.uint8);Image.fromarray(u[:,:,0] if u.shape[-1]==1 else u[:,:,:3]).save(r/f'{arm}_{k}.png')
def per_loss(out,target):return [float((a-b).square().mean()) for a,b in zip(out,target)]
t=time.perf_counter();tr=MGT(p,8,external_noise=False);g=tr.translate(seed=9,normal_format='gl',gen_external_input=False,device='cpu');g.compile();compile_s=time.perf_counter()-t
g.train()
# Default author graph is truth issuer. No input image or target changes after this point.
with th.no_grad():
 t=time.perf_counter();target=tuple(v.detach().clone() for v in g.evaluate_maps());target_seconds=time.perf_counter()-t
export('target',target)
truth_cfg=g.get_parameters_as_config(filter_exposed=1,constant=True)
(r/'truth_author_exposed.json').write_text(json.dumps(truth_cfg,indent=2),'utf8')
# Predeclared deterministic meaningful physical parameter offsets; only optimizer sees initial and target maps.
init={'exposed':{k:{'value':v,'normalize':True} for k,v in {'color':[.27,.09,.25],'roughness':.45,'normal_orientation_variation':.80,'normal_intensity':.35}.items()}}
g.set_parameters_from_config(init)
(r/'initial_perturbation.json').write_text(json.dumps(init,indent=2),'utf8')
for p_ in list(g.parameters(filter_exposed=0)):p_.requires_grad_(False)
params=list(g.parameters(filter_exposed=1));assert sum(p_.numel() for p_ in params)==14
optim=th.optim.Adam(params,lr=.025)
history=[]
with th.no_grad():initial=tuple(v.detach().clone() for v in g.evaluate_maps())
export('initial',initial)
print('INITIAL',per_loss(initial,target),flush=True)
for it in range(8):
 optim.zero_grad();t=time.perf_counter();out=g.evaluate_maps();fwd=time.perf_counter()-t
 losses=[(a-b).square().mean() for a,b in zip(out,target)];loss=sum(losses)/len(losses)
 t=time.perf_counter();loss.backward();bwd=time.perf_counter()-t;grads=[p_.grad.detach().abs().max().item() if p_.grad is not None else None for p_ in params]
 optim.step()
 with th.no_grad():
  for p_ in params:p_.clamp_(0,1)
 row=dict(step=it+1,loss=loss.item(),per_map={k:v.item() for k,v in zip(Renderer.CHANNELS,losses)},fwd_seconds=fwd,bwd_seconds=bwd,exposed_grad_max=grads)
 history.append(row);print('STEP',row,flush=True)
 (r/'history.json').write_text(json.dumps(history,indent=2),'utf8')
with th.no_grad():final=tuple(v.detach().clone() for v in g.evaluate_maps())
export('optimized',final)
(r/'optimized_exposed.json').write_text(json.dumps(g.get_parameters_as_config(filter_exposed=1,constant=True),indent=2),'utf8')
initial_loss=per_loss(initial,target);final_loss=per_loss(final,target)
report=dict(status='ACTUAL_AUTHOR_40_NODE_MULTI_OUTPUT_CPU_REFINEMENT',author_example=str(p),author_sha=sha(p),graph_native_author_default_size=4096,qualification_evaluation_size=256,author_nodes=len(g.nodes),all_continuous_parameters=165,optimized_exposed=14,actual_compile_calls=1,actual_evaluate_calls=11,actual_backward_calls=8,compile_seconds=compile_s,target_seconds=target_seconds,initial_loss=dict(zip(Renderer.CHANNELS,initial_loss)),final_loss=dict(zip(Renderer.CHANNELS,final_loss)),initial_total=sum(initial_loss)/5,final_total=sum(final_loss)/5,fractional_loss_reduction=1-sum(final_loss)/sum(initial_loss),history=history,scope='Full authentic source author graph, supported outputs RGB(A)/normal(A)/roughness/metallic/opacity only; AO and height not supported. Fixed topology, controlled author truth, aligned map MSE used as encoder objective only, NOT quality threshold. No native 4K runtime, no GPU, no codec claim. 14D central finite difference would need 28+1 forward calls per gradient; not measured benchmark. Gradients need same graph compile only once. No other external graph inputs, no learned proxy. Step budget fixed 8.')
(r/'summary.json').write_text(json.dumps(report,indent=2),'utf8');print('FINAL',report['initial_total'],report['final_total'],report['fractional_loss_reduction'],flush=True)
