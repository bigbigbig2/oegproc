from pathlib import Path
import sys,os,json,time,traceback,hashlib
W=Path(__file__).resolve().parent;ROOT=Path(r'D:\oegproc');sys.path[:0]=[str(W/'cpu_source'),str(W/'dependencies')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import torch as th
th.set_num_threads(2);th.set_num_interop_threads(2)
import numpy as np
from diffmat import MaterialGraphTranslator as MGT,config_logger
from diffmat.core.material import Renderer
config_logger('none')
p=ROOT/'open_source_refs/diffmat/test/sbs/match_v1/technical_fabric_scales.sbs'
t=time.perf_counter();tr=MGT(p,8,external_noise=False);g=tr.translate(seed=9,normal_format='gl',gen_external_input=False,device='cpu');g.compile();print('COMPILED',time.perf_counter()-t,len(g.nodes),flush=True)
g.train();print('EXPOSED',g.get_parameters_as_config(filter_exposed=1,constant=True),flush=True)
print('EXPOSED TENSOR',g.get_parameters_as_tensor(filter_exposed=1),flush=True)
t=time.perf_counter();target=g.evaluate_maps();print('FORWARD',time.perf_counter()-t,[(k,v.shape,v.min().item(),v.max().item(),v.requires_grad) for k,v in zip(Renderer.CHANNELS,target)],flush=True)
loss=sum(m.square().mean() for m in target);t=time.perf_counter();loss.backward();print('BACKWARD',time.perf_counter()-t,'PARAMS',sum(p.numel() for p in g.parameters()),'EXPOSED',sum(p.numel() for p in g.parameters(filter_exposed=1)),flush=True)
