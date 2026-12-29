"""Actual native materials -> paid hierarchical packets -> independent local receiver. No Judge inputs."""
from pathlib import Path
import argparse,contextlib,json,math,time,sys
import numpy as np
import torch
from torch.nn import functional as F
from train import ROOT,W,Model,load_receiver,sha,source_base,current_gpu,active_funsim,dump,RATES
from packet import write_packet,Packet
from oegproc.bc_tail import gpu_lock
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import canonical_source

def canonical_u8(m):
    return np.rint(np.clip(np.concatenate((m['albedo'],(.5*np.stack((m['nx'],m['ny']),-1)+.5),np.stack((m['ao'],m['rough'],m['metal'],m['aux']),-1)),axis=-1),0,1)*255).astype(np.uint8)
def maps_from_u8(x):
    y=x.astype(np.float32)/255
    nx=y[:,:,3]*2-1;ny=y[:,:,4]*2-1
    n=np.maximum(np.sqrt(nx*nx+ny*ny),1)
    return dict(albedo=y[:,:,:3],nx=nx/n,ny=ny/n,ao=y[:,:,5],rough=y[:,:,6],metal=y[:,:,7],aux=y[:,:,8])
def padded(a,x,y):
    h,w=a.shape[:2]
    return a[np.ix_(np.arange(y-64,y+320)%h,np.arange(x-64,x+320)%w,np.arange(9))]
def source_headers(a):
    return np.rint(a.mean((0,1))).astype(np.uint8),(a.min((0,1))==a.max((0,1)))
@torch.inference_mode()
def encode_tokens(model,a,device):
    h,w=a.shape[:2];assert h%256==w%256==0
    base,const=source_headers(a);bb=torch.from_numpy(base.copy()).reshape(1,9,1,1).to(device).float()/255.
    ci=np.zeros((h//32,w//32),np.uint16);fi=np.zeros((h//16,w//16),np.uint8);mag=np.zeros(fi.shape,np.float32)
    t=time.monotonic()
    for y in range(0,h,256):
        for x in range(0,w,256):
            f=torch.from_numpy(padded(a,x,y).copy()).to(device).permute(2,0,1).unsqueeze(0).float()/255.
            z=model.encode_latent(f,bb)
            ca,cc,_=model.qc(F.avg_pool2d(z,2,2));up=model.expand(ca)
            r=z-up;fb,ff,_=model.qf(r)
            ci[y//32:y//32+8,x//32:x//32+8]=cc[0,2:10,2:10].cpu().numpy().astype(np.uint16)
            fi[y//16:y//16+16,x//16:x//16+16]=ff[0,4:20,4:20].cpu().numpy().astype(np.uint8)
            mag[y//16:y//16+16,x//16:x//16+16]=r.square().sum(1)[0,4:20,4:20].cpu().numpy()
        print('SOURCE_ONLY_ENCODE_ROW',y+256,h,flush=True)
    return ci,fi,mag,base,const,time.monotonic()-t
def choose_mask(mag,rate):
    h,w=mag.shape;out=np.zeros_like(mag,dtype=bool)
    for y in range(0,h,16):
        for x in range(0,w,16):
            src=mag[y:y+16,x:x+16].ravel();m=np.zeros(256,bool)
            if rate:m[np.argsort(-src,kind='stable')[:rate]]=True
            out[y:y+16,x:x+16]=m.reshape(16,16)
    return out
def paid_qp(p,legacy_rate=None):
    if p.qp_index is None:
        assert legacy_rate is not None, 'legacy format-only stress stream has no model-mode claim'
        return RATES.index(legacy_rate)
    if legacy_rate is not None:assert p.qp_index==RATES.index(legacy_rate)
    return p.qp_index
@torch.inference_mode()
def one_page_reference(r,p,x,y,device,rate=None):
    ci,fi,m=p.page_tokens(x,y)
    b=torch.from_numpy(p.base.copy()).view(1,9,1,1).float().to(device)/255
    c=torch.from_numpy(p.constant.copy()).view(1,9,1,1).to(device)
    out=r(torch.from_numpy(ci.astype(np.int64))[None].to(device),torch.from_numpy(fi.astype(np.int64))[None].to(device),torch.from_numpy(m.astype(np.float32))[None].to(device),b,c,paid_qp(p,rate))
    assert tuple(out.shape)==(1,9,384,384) and torch.isfinite(out).all()
    img=(out[0,:,48:336,48:336].permute(1,2,0)*255).round().clamp(0,255).to(torch.uint8).cpu().numpy()
    return img,dict(p.last_page_stats)
@torch.inference_mode()
def one_page(r,p,x,y,device,rate=None):
    ci,fi,m=p.page_tokens(x,y)
    b=torch.from_numpy(p.base.copy()).view(1,9,1,1).float().to(device)/255
    c=torch.from_numpy(p.constant.copy()).view(1,9,1,1).to(device)
    out=r.page_forward(torch.from_numpy(ci.astype(np.int64))[None].to(device),torch.from_numpy(fi.astype(np.int64))[None].to(device),torch.from_numpy(m.astype(np.float32))[None].to(device),b,c,paid_qp(p,rate))
    assert tuple(out.shape)==(1,9,288,288) and torch.isfinite(out).all()
    img=(out[0].permute(1,2,0)*255).round().clamp(0,255).to(torch.uint8).cpu().numpy()
    return img,dict(p.last_page_stats)
@torch.inference_mode()
def decode_native(packet_path,prior,out,rate,device):
    p=Packet(packet_path,expected_model_sha=sha(prior));assert p.qp_index==RATES.index(rate);r=load_receiver(prior,device)
    arr=np.empty((p.height,p.width,9),np.uint8)
    stats=[];t=time.monotonic()
    for y in range(0,p.height,256):
        for x in range(0,p.width,256):
            a,s=one_page(r,p,x,y,device);arr[y:y+256,x:x+256]=a[16:272,16:272]
            stats.append(s)
        print('ACTUAL_INDEPENDENT_DECODE_ROW',y+256,p.height,flush=True)
    seconds=time.monotonic()-t
    # Independent local pages with repeated, wrap, and both-direction neighbor self agreement.
    a,_=one_page(r,p,0,0,device);a2,_=one_page(r,p,0,0,device)
    x,_=one_page(r,p,256,0,device);y,_=one_page(r,p,0,256,device)
    xb,_=one_page(r,p,p.width-256,0,device);yb,_=one_page(r,p,0,p.height-256,device)
    diff=lambda l,r:int(np.abs(l.astype(np.int16)-r.astype(np.int16)).max())
    checks={'repeat_max_code':diff(a,a2),'neighbor_x_max_code':diff(a[:,256:],x[:,:32]),'neighbor_y_max_code':diff(a[256:,:],y[:32,:]),'wrap_x_max_code':diff(xb[:,256:],a[:,:32]),'wrap_y_max_code':diff(yb[256:,:],a[:32,:])}
    np.savez(out,**maps_from_u8(arr))
    return {'actual_native_reconstruction_sha':sha(out),'native_hw9':list(arr.shape),'actual_decoder_seconds':seconds,'actual_independent_page_checks':checks,'actual_page_count':len(stats),'actual_example_page_stats':stats[0],'actual_max_page_stats_numeric':{k:max(v[k] for v in stats) for k in stats[0] if isinstance(stats[0][k],(int,float))}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--mi',required=True,type=int);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--rates',nargs='+',type=int,default=[64,192]);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    assert set(a.rates)<=set(RATES) and a.mi in (5,87,202,203,105,106,215,15,40,207,8)
    out=a.out.resolve();assert out.is_relative_to(W.resolve()) and not out.exists();out.mkdir(parents=True)
    torch.set_num_threads(4)
    lock=contextlib.nullcontext()
    if a.device=='cuda':
        gpu=current_gpu();assert gpu[1]<88 and gpu[4]>=2300; torch.cuda.set_per_process_memory_fraction(min(.70,(gpu[4]-1024.)/gpu[3]))
        lock=gpu_lock('oegproc-k2-hierarchical-tokens-native',timeout_sec=2)
    with lock:
        model=Model();ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']);step=ck['step'];del ck
        model=model.to(a.device).eval()
        _,_,m=canonical_source(a.mi)
        src=canonical_u8(m);del m
        ci,fi,mag,base,const,dt=encode_tokens(model,src,a.device)
        source_digest=__import__('hashlib').sha256(memoryview(src)).hexdigest();del src,model
        if a.device=='cuda':torch.cuda.empty_cache()
        receipt={'material_index':a.mi,'actual_source_HWC':list((ci.shape[0]*32,ci.shape[1]*32,9)),'actual_source_canonical_u8_sha':source_digest,'checkpoint_sha':sha(a.checkpoint),'checkpoint_step':step,'shared_prior_sha':sha(a.prior),'shared_prior_B':a.prior.stat().st_size,'actual_encode_seconds':dt,'fully_paid_private_packets':[],'scope':'Actual native nine-channel research Pre-BC. No Mip or product certification. Source-derived base and constants and all offset/CRC paid. No per-material weights. Whole texture offline encoding; source-independent bounded random access decoder.'}
        for rate in a.rates:
            d=out/f'rate_{rate:03d}';d.mkdir()
            mask=choose_mask(mag,rate);path=d/'candidate.oeght'
            ledger=write_packet(path,ci,fi,mask,base,const,sha(a.prior),qp_index=RATES.index(rate))
            dec=decode_native(path,a.prior,d/'candidate_native.npz',rate,a.device)
            record={'fine_active_per_256':rate,'real_bytes':path.stat().st_size,'bpp':8*path.stat().st_size/(ci.size*1024),'source_private_packet_sha':sha(path),'actual_packet_ledger':ledger,**dec}
            dump(d/'actual_decode_receipt.json',record);receipt['fully_paid_private_packets'].append(record);print('ACTUAL_NATIVE_PAID',a.mi,rate,path.stat().st_size,record['bpp'],dec['actual_independent_page_checks'],flush=True)
        dump(out/'actual_native_receipt.json',receipt)
if __name__=='__main__':main()
