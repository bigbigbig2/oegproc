"""Interim actual paid author-held-out MatSynth native512 source diagnostic, not target proof."""
from pathlib import Path
import argparse,json,time,hashlib,sys
import numpy as np
import torch
from train import ROOT,W,Model,read_cache,sha,dump
from encode_native import encode_tokens,choose_mask,decode_native,maps_from_u8
from packet import write_packet
from common import save_ab
import psutil
NAMES=('1986_damaged_painted_brick_wall','st_bark_019','th_rusty_metal_sheet','1638_coconut_palm_tree_v3')
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    assert not a.out.exists() and a.out.resolve().is_relative_to(W.resolve())
    assert psutil.virtual_memory().available>3*2**30 and psutil.cpu_percent(.4)<80,'user resource headroom unavailable'
    torch.set_num_threads(2);model=Model();ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);step=ck['step'];del ck;model.eval()
    arr,_,dev,m=read_cache();a.out.mkdir();rows=[]
    for name in NAMES:
        rr=[r for r in m['rows'] if r['name']==name and r['tag']=='q0' and r['partition']=='dev'];assert len(rr)==1
        row=rr[0];assert row['i'] in dev
        raw=np.asarray(arr[row['i']]);assert hashlib.sha256(raw.tobytes()).hexdigest()==row['raw_sha256']
        d=a.out/name;d.mkdir()
        ci,fi,mag,base,con,dt=encode_tokens(model,raw,'cpu')
        mask=choose_mask(mag,64);packet=d/'candidate.oeght';ledger=write_packet(packet,ci,fi,mask,base,con,sha(a.prior),qp_index=1)
        rec=decode_native(packet,a.prior,d/'candidate_native.npz',64,'cpu')
        with np.load(d/'candidate_native.npz',allow_pickle=False) as z:cand={k:z[k] for k in z.files}
        visual=save_ab(maps_from_u8(raw),cand,d/'visual')
        rows.append({'actual_source_name':name,'material_author_partition':'dev_only_never_training','actual_native_source_row':row['i'],'actual_source_sha':row['raw_sha256'],'actual_source_tag':row['tag'],'actual_paid_B':packet.stat().st_size,'actual_paid_bpp':8*packet.stat().st_size/(512*512),'actual_packet_sha':sha(packet),'actual_encode_seconds':dt,'actual_decode':rec,'actual_visual_paths':visual})
        print('DEVELOPMENT_PAID_NATIVE',name,packet.stat().st_size,rows[-1]['actual_paid_bpp'],flush=True)
    dump(a.out/'actual_interim_dev.json',{'scope':'Four actual independently held-out development MatSynth native source q0 crops. Full complete512 nine-channel real paid packet, source-free local decode, same-view source/candidate optical rendering. Not full original Bistro scenes, not production or independent user visual acceptance. No evaluation metrics used for training. This is a checkpoint-progress diagnostic only.','checkpoint_step':step,'checkpoint_sha':sha(a.checkpoint),'shared_prior_B':a.prior.stat().st_size,'shared_prior_sha':sha(a.prior),'rows':rows})
if __name__=='__main__':main()
