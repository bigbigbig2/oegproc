"""Sequential actual native representative evaluation from one frozen trained model.
Starts no research GUI. Actual optics is separately explicit in prepare_bistro_eval.
"""
from pathlib import Path
import argparse,json,sys,time
from encode_native import main as encode_one
from train import W,sha
REPRESENTATIVES=(5,202,105,215,15,207,8)
ALIASES=(87,203,106,40)
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--materials',nargs='+',type=int,default=list(REPRESENTATIVES));p.add_argument('--rates',nargs='+',type=int,default=[64,192]);a=p.parse_args()
    assert set(a.materials)<=set(REPRESENTATIVES+ALIASES) and len(set(a.materials))==len(a.materials)
    assert set(a.rates)<={0,64,192}
    prior=a.prior.resolve();ck=a.checkpoint.resolve();ph=sha(prior);ch=sha(ck)
    root=W/'eval';root.mkdir(exist_ok=True)
    for mi in a.materials:
        out=root/str(mi)
        r=out/'actual_native_receipt.json'
        if r.exists():
            d=json.loads(r.read_text('utf8'))
            assert d['shared_prior_sha']==ph and d['checkpoint_sha']==ch
            assert set(a.rates)<={x['fine_active_per_256'] for x in d['fully_paid_private_packets']}
            print('EXISTING_VERIFIED_NATIVE',mi,flush=True);continue
        assert not out.exists(),('preserve incomplete original directory; choose explicit continuation',out)
        old=sys.argv
        try:
            sys.argv=['encode_native.py','--mi',str(mi),'--checkpoint',str(ck),'--prior',str(prior),'--out',str(out),'--device',a.device,'--rates',*map(str,a.rates)]
            encode_one()
        finally:sys.argv=old
        print('ACTUAL_COMPLETE_REPRESENTATIVE',mi,flush=True)
if __name__=='__main__':main()
