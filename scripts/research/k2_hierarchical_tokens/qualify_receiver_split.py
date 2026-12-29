"""Single exact mechanical PULSE page renderer split qualification, not material quality."""
from pathlib import Path
import json,time
import numpy as np
import torch
from torch import nn
from train import W,load_receiver,sha,dump
from packet import Packet
from encode_native import one_page,one_page_reference
torch.set_num_threads(2)
root=W/'receiver_local_qualification'
pfile=root/'actual_stress_tokens.oeght';prior=W/'cpu_author_qualification.oeghtprior'
out=root/'actual_receiver_split.json';assert not out.exists()
p=Packet(pfile,expected_model_sha=sha(prior));r=load_receiver(prior,'cpu')
def profile(fn):
    macs={}
    def hook(key,module):
        def cb(m,a,b):macs[key]={'shape':list(b.shape),'MACs':int(b.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1])}
        return cb
    h=[m.register_forward_hook(hook(k,m)) for k,m in r.named_modules() if isinstance(m,nn.Conv2d)]
    fn(r,p,0,0,'cpu',192)
    for hh in h:hh.remove()
    return macs
ref_prof=profile(one_page_reference);new_prof=profile(one_page)
coords=[(0,0),(256,0),(0,256),(768,0),(0,768),(512,512)]
refs=[];splits=[];oldtime=[];newtime=[]
diff=lambda a,b:int(np.abs(a.astype(np.int16)-b.astype(np.int16)).max())
for x,y in coords:
    t=time.perf_counter();a,_=one_page_reference(r,p,x,y,'cpu',192);oldtime.append(time.perf_counter()-t)
    t=time.perf_counter();b,_=one_page(r,p,x,y,'cpu',192);newtime.append(time.perf_counter()-t)
    refs.append(a);splits.append(b)
a,b,c,d,e,f=splits
checks={'all_reference_page_max_codes':[diff(a,b) for a,b in zip(refs,splits)],'neighbor_x':diff(a[:,256:],b[:,:32]),'neighbor_y':diff(a[256:,:],c[:32,:]),'wrap_x':diff(d[:,256:],a[:,:32]),'wrap_y':diff(e[256:,:],a[:32,:])}
oldmac=sum(x['MACs'] for x in ref_prof.values());newmac=sum(x['MACs'] for x in new_prof.values())
rec={'scope':'Mechanical original Decoder.forward split; identical actual source-independent real initial shared archive and paid stress packet. 24x24 paid latent body, crop 18x18 before original AdaLN renderer, output only 288x288. Engineering correctness only; CPU not target GPU and not material visual quality.', 'same_prior_sha':sha(prior),'same_packet_sha':sha(pfile),'all_nine_local_checks':checks,'reference_MACs':oldmac,'split_MACs':newmac,'actual_MAC_delta_fraction':1-newmac/oldmac,'reference_CPU_seconds':oldtime,'split_CPU_seconds':newtime,'reference_CPU_P50_s':float(np.median(oldtime)),'split_CPU_P50_s':float(np.median(newtime)),'actual_reference_conv_prof':ref_prof,'actual_split_conv_prof':new_prof}
dump(out,rec);print(json.dumps({k:v for k,v in rec.items() if k not in ('actual_reference_conv_prof','actual_split_conv_prof')}),flush=True)
assert max(checks['all_reference_page_max_codes'])==0 and all(v==0 for k,v in checks.items() if k!='all_reference_page_max_codes')
