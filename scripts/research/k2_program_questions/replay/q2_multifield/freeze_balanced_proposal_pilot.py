"""Freeze matched and complete-source-swapped arms before any pilot training.
All 26 original train roots and first actual successful predeclared seed per root.
This freezes a scientific adaptation pilot, not an acceptance or product target.
"""
import argparse,hashlib,json,random
from pathlib import Path
from prepare_common_label_training_sample import sha,dump
SEEDS=[42,73,101,2718,31415,4096,8191,65537]
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--token-audit',type=Path,required=True);a=p.parse_args()
    assert not a.out.exists();data=a.data.resolve();idxpath=data/'actual_train_only_prepared_index.json';ix=json.loads(idxpath.read_text('utf8'));aud=json.loads(a.token_audit.read_text('utf8'))
    assert ix['status']=='ACTUAL_TRAIN_ONLY_SOURCE_INPUTS' and ix['frozen_split_sha']=='ec86a6ffef685115571e8207cd62e4326dca69572d4999a1fbba7054a139933b'
    assert aud['actual_prepared_index_sha']==sha(idxpath) and aud['all_complete_code_recovered'] and aud['actual_sample_count']==len(ix['actual_records'])
    roots={r['root']:r for r in ix['actual_records'] if r['seed'] is None};assert len(roots)==26
    variants={};failed={(r['root'],r['seed']) for r in ix['actual_failed_variant_receipts']}
    for root in sorted(roots):
        success={r['seed']:r for r in ix['actual_records'] if r['root']==root and r['seed'] is not None}
        for seed in SEEDS:
            if seed in success:variants[root]=success[seed];break
            assert (root,seed) in failed,f'earlier fixed seed not finished: {root}/{seed}'
        assert root in variants or all((root,seed) in failed for seed in SEEDS)
    chosen=list(roots.values())+list(variants.values());rows={r['name']:r for r in chosen};assert len(rows)==len(chosen)
    audrows={r['name']:r for r in aud['samples']};assert all(audrows[r['name']]['sample_sha']==r['sample_sha'] and audrows[r['name']]['complete_code_recovered'] for r in chosen)
    swaps={}
    for group in (roots,variants):
        names=sorted(group);assert len(names)>1
        for i,n in enumerate(names):
            target=group[n]['name'];source=group[names[(i+len(names)//2)%len(names)]]['name'];assert rows[target]['root']!=rows[source]['root'];swaps[target]=source
    order=sorted(rows);random.Random(20261230).shuffle(order)
    assert set(swaps)==set(rows)==set(swaps.values())
    frozen={name:{**rows[name],'tokens':audrows[name]} for name in order}
    plan={'status':'FROZEN_MATCHED_VS_SWAPPED_SOURCE_ACTUAL_TRAIN_PILOT','actual_data_path':str(data),'actual_train_index_sha':sha(idxpath),'actual_token_audit_sha':sha(a.token_audit),'frozen_root_split_sha':ix['frozen_split_sha'],'actual_root_count':len(roots),'actual_variant_root_count':len(variants),'actual_training_examples_per_arm':len(order),'fixed_seed':20261230,'exact_optimizer_order':order,'source_swaps':swaps,'samples':frozen,'learning_rate':1e-4,'lora_r':8,'lora_alpha':16,'epochs_this_comparison':1,'training_targets':'All 26 exact root code labels and first legitimate successful fixed original author parameter variant per root; explicit failed roots retained. No heldout fields or T01/Bistro.', 'scope':'Matched condition vs fixed root-deranged entire source image+numeric prompt. Same complete code targets, aggregate source observations, model, initialization, optimizer, update count. Compare independent native decoded visual and actual bytes against frozen base model; not training loss or syntax alone.'}
    dump(a.out,plan);print(json.dumps({k:v for k,v in plan.items() if k not in ('samples','source_swaps','exact_optimizer_order')},indent=2))
if __name__=='__main__':main()
