"""Actual fixed-codec source-only controls; preserve and independently replay completed work."""
from pathlib import Path
import argparse,json,gc,hashlib,sys
import numpy as np
import torch
from train import W,sha,current_gpu,dump
from encode_native import canonical_source,canonical_u8,decode_native
from oegproc.bc_tail import gpu_lock
import source_optimize

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--materials',type=int,nargs='+',choices=(5,215),default=[215,5]);a=p.parse_args()
    assert len(set(a.materials))==len(a.materials)
    prior=a.prior.resolve();ph=sha(prior)
    for mi in a.materials:
        d=W/'eval'/str(mi);r=json.loads((d/'actual_native_receipt.json').read_bytes());assert r['shared_prior_sha']==ph
        src=d/'source_control_input.npy'
        if not src.exists():
            _,_,m=canonical_source(mi);x=canonical_u8(m);assert hashlib.sha256(memoryview(x)).hexdigest()==r['actual_source_canonical_u8_sha'];np.save(src,x);del x,m;gc.collect()
        x=np.load(src,mmap_mode='r',allow_pickle=False);assert hashlib.sha256(memoryview(x)).hexdigest()==r['actual_source_canonical_u8_sha'];del x
        out=d/'sourceopt_rate064';receipt=out/'actual_source_optimization_receipt.json';inp=d/'rate_064'/'candidate.oeght'
        if not receipt.exists():
            old=sys.argv
            try:
                sys.argv=['source_optimize.py','--prior',str(prior),'--packet',str(inp),'--source',str(src),'--out',str(out),'--sweeps','2','--batch','2','--device','cuda']+(['--resume'] if out.exists() else [])
                source_optimize.main()
            finally:sys.argv=old
        if not receipt.exists():print('CONTROL_PAUSED',mi,flush=True);return
        q=json.loads(receipt.read_bytes());packet=out/'candidate_source_optimized.oeght';assert q['initial_packet_sha']==sha(inp) and q['actual_shared_prior_sha']==ph and q['actual_new_packet_ledger']['packet_sha256']==sha(packet)
        cold=d/'sourceopt_independent';rfile=cold/'canonical_decode_receipt.json'
        if rfile.exists():
            z=json.loads(rfile.read_bytes());assert z['packet_sha']==sha(packet) and z['actual_native_reconstruction_sha']==sha(cold/'candidate_native.npz');continue
        assert not cold.exists(),'preserve unfinished independent output'
        with gpu_lock('oegproc-k2-ht-source-control-canonical',timeout_sec=2):
            gpu=current_gpu();assert gpu[1]<88 and gpu[4]>2300
            torch.cuda.set_per_process_memory_fraction(min(.70,(gpu[4]-1024.)/gpu[3]));cold.mkdir()
            rec=decode_native(packet,prior,cold/'candidate_native.npz',64,'cuda')
            dump(rfile,{'packet_sha':sha(packet),'packet_B':packet.stat().st_size,**rec,'scope':'Actual same canonical single-page decoder used for all native candidates, independently parsed from frozen shared prior + optimized paid package. Batched offline evaluator native output preserved separately (possible f32 last-code differences). Not a visual/BC/product gate.'})
            print('SOURCE_CONTROL_CANONICAL',mi,rec['actual_independent_page_checks'],flush=True)

if __name__=='__main__':main()
