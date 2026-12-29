"""Fixed actual authored-mesh visual qualification, not full production acceptance."""
from pathlib import Path
import argparse,json,sys
from prepare_bistro_eval import BASE,EVAL,prepare,render,score,new_run,sha

CASES={'5_64':(5,64),'5_opt':(5,'opt'),'215_64':(215,64),'215_opt':(215,'opt'),'15_192':(15,192),'207_192':(207,192)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--cases',nargs='+',choices=tuple(CASES),default=list(CASES));a=p.parse_args()
    assert len(set(a.cases))==len(a.cases);prior=a.prior.resolve();ph=sha(prior)
    sys.path.insert(0,str(BASE/'deps'));import psutil
    for label in a.cases:
        assert psutil.virtual_memory().available>4*2**30,'system memory headroom required for real source and CPU render'
        mi,rate=CASES[label];d=EVAL/str(mi);top=json.loads((d/'actual_native_receipt.json').read_bytes());assert top['shared_prior_sha']==ph
        if rate=='opt':
            candidate=d/'sourceopt_independent'/'candidate_native.npz';packet=d/'sourceopt_rate064'/'candidate_source_optimized.oeght';r=json.loads((candidate.parent/'canonical_decode_receipt.json').read_bytes());assert r['packet_sha']==sha(packet) and r['actual_native_reconstruction_sha']==sha(candidate)
        else:
            q=d/f'rate_{rate:03d}';candidate=q/'candidate_native.npz';packet=q/'candidate.oeght';r=json.loads((q/'actual_decode_receipt.json').read_bytes());assert r['source_private_packet_sha']==sha(packet) and r['actual_native_reconstruction_sha']==sha(candidate)
        _,_,w=new_run(mi,4,candidate)
        if not (w/'prepare_receipt.json').is_file():prepare(mi,4,candidate)
        if not (w/'render_receipt.json').is_file():render(mi,4,candidate)
        if not (w/'independent_eval_receipt.json').is_file():score(mi,4,[packet],[prior],candidate)
        f=w/'independent_eval_receipt.json';print('ACTUAL_MESH_CASE',label,f,sha(f),flush=True)

if __name__=='__main__':main()
