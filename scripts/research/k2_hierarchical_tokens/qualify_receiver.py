"""Engineering qualification only: real serialized receiver and local token stream, no quality inference."""
from pathlib import Path
import json,time,sys
import numpy as np
import torch
from torch import nn
from train import ROOT,W,load_receiver,sha,RATES,dump
from packet import write_packet,Packet
from encode_native import one_page_reference as one_page
torch.set_num_threads(2)
OUT=W/'receiver_local_qualification';assert not OUT.exists();OUT.mkdir()
prior=W/'cpu_author_qualification.oeghtprior';assert prior.is_file()
rng=np.random.default_rng(2901)
# Stress real all-code ranges, high-entropy legal records rather than pretending material reconstruction.
ci=rng.integers(0,1024,(32,32),dtype=np.uint16)
fi=rng.integers(0,256,(64,64),dtype=np.uint8)
mask=rng.random(fi.shape)<.75
base=np.rint([.45,.4,.38,.5,.5,.95,.4,.2,1.]*np.ones(9)*255).astype(np.uint8)
const=np.zeros(9,dtype=bool);const[8]=True
path=OUT/'actual_stress_tokens.oeght'
ledger=write_packet(path,ci,fi,mask,base,const,sha(prior));p=Packet(path,expected_model_sha=sha(prior))
r=load_receiver(prior,'cpu')
profile={}
def hook(name,module):
    def fn(m,a,b):
        count=b.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1]
        profile[name]={'actual_output_shape':list(b.shape),'MACs':int(count)}
    return fn
hooks=[m.register_forward_hook(hook(k,m)) for k,m in r.named_modules() if isinstance(m,nn.Conv2d)]
with torch.inference_mode():
    a,rs=one_page(r,p,0,0,'cpu',192)
for h in hooks:h.remove()
coords=[(0,0),(256,0),(0,256),(768,0),(0,768),(512,512)]
frames=[];times=[];reads=[]
for x,y in coords:
    t=time.monotonic()
    f,s=one_page(r,p,x,y,'cpu',192)
    times.append(time.monotonic()-t);frames.append(f);reads.append(s)
a2,b,c,d,e,f=frames
diff=lambda l,r:int(np.abs(l.astype(np.int16)-r.astype(np.int16)).max())
checks={'repeat':diff(a,a2),'neighbor_x':diff(a[:,256:],b[:,:32]),'neighbor_y':diff(a[256:,:],c[:32,:]),'wrap_x':diff(d[:,256:],a[:,:32]),'wrap_y':diff(e[256:,:],a[:32,:])}
report={'scope':'True original PULSE-S local receiver with real serialized initial untrained shared weights and high-entropy stress indices; no source material visual claim. Actual complete source-free random access operator and exact local overlap qualification; CPU only, not GTX1650Ti or product BC/Mip performance.', 'prior_B':prior.stat().st_size,'prior_sha':sha(prior),'packet_B':path.stat().st_size,'packet_sha':sha(path),'all_nine_overlap_max_codes':checks,'actual_local_cpu_seconds':times,'cpu_P50_s':float(np.median(times)),'actual_reader_stats':reads,'actual_conv_MACs_in_384_domain':sum(v['MACs'] for v in profile.values()),'actual_conv_profile':profile}
dump(OUT/'actual_receiver_local.json',report)
print(json.dumps({k:v for k,v in report.items() if k not in ('actual_conv_profile','actual_reader_stats')}),flush=True)
