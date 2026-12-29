"""Official actual canonical IR52 collator qualification and immutable paired plan.
No model weights, GPU or heldout inputs. Reuse original full multimodal source.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from prepare_common_label_training_sample import sha,dump
RAW_PLAN_SHA='3a44f08333af6e3913d6d6a7b0d7bc8bd4c70189a7de5815fbed3640faeb8896'
PREP_SHA='56e38ab75e0939db8a1aa12091380d0e75477f8631e1bf7569773b07a3e8fa8a'
MATCHER_SHA='4e01a2b7525a67143257a515a1724edcd42727595363ff5bc6084c14d9f1c43a'
def main():
    p=argparse.ArgumentParser()
    for k in ('original','data','matcher','deps','model','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();assert not a.out.exists() and sha(a.original)==RAW_PLAN_SHA and sha(a.data/'actual_counted_preparation_receipt.json')==PREP_SHA and sha(a.matcher)==MATCHER_SHA
    old=json.loads(a.original.read_bytes());prep=json.loads((a.data/'actual_counted_preparation_receipt.json').read_bytes());matcher=json.loads(a.matcher.read_bytes())
    assert prep['actual_count']==52 and prep['actual_target_tokens']==50092 and len(matcher['rows'])==52 and all(y['accepted'] for r in matcher['rows'] for xs in r['results'].values() for y in xs) and all(not y['accepted'] for y in matcher['negative_controls'].values())
    data=a.data.resolve();source=Path(prep['actual_source_root']).resolve();assert source==Path(old['actual_data_path']).resolve()
    sys.path.insert(0,str(a.deps.resolve()))
    import psutil,torch
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    from PIL import Image
    from transformers import AutoProcessor
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    proc=AutoProcessor.from_pretrained(str(a.model.resolve()),local_files_only=True)
    collator=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    rows={r['name']:r for r in prep['rows']};assert set(rows)==set(old['samples'])==set(old['exact_optimizer_order'])
    def get(name):
        r=rows[name];s=(data/r['sample_json']).resolve();assert s.is_relative_to(data) and sha(s)==r['sample_sha'];q=json.loads(s.read_bytes());assert q['actual_source_label_sha']==r['label_sha'] and q['actual_source_native_sha']==r['source_native_sha'] and q['actual_original_label_sha']==old['samples'][name]['code_sha'];return q
    t0=time.monotonic();samples={}
    for name in old['exact_optimizer_order']:
        target=get(name);records={}
        for arm,srcn in [('matched',name),('swapped',old['source_swaps'][name])]:
            s=get(srcn);imgs=[]
            for im in s['images']:
                f=Path(im['path']).resolve();assert f.is_relative_to(source) and sha(f)==im['sha256']
                with Image.open(f) as x:imgs.append(x.copy())
            batch=collator([{'images':imgs,'prompt':s['prompt'],'completion':target['completion']}])
            l=batch['labels'];active=l[0][l[0]!=-100];orig=target['completion'][0]['content'][0]['text']
            assert active.numel()==rows[name]['complete_target_tokens'] and proc.tokenizer.decode(active.tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()==orig.strip()
            assert active.tolist()[-2:]==[151645,198]
            records[arm]={'total_tokens':int(batch['input_ids'].shape[-1]),'complete_target_tokens':int(active.numel()),'actual_target_token_ids_sha':hashlib.sha256(active.contiguous().numpy().tobytes()).hexdigest(),'actual_source':srcn,'actual_source_sha':s['actual_source_native_sha'],'image_grid':batch['image_grid_thw'].tolist()}
            del batch,l,active,imgs
        assert records['matched']['actual_target_token_ids_sha']==records['swapped']['actual_target_token_ids_sha']
        r=rows[name];samples[name]={'name':name,'root':r['root'],'seed':r['seed'],'code_sha':r['label_sha'],'original_source_code_sha':r['original_code_sha'],'native_sha':r['source_native_sha'],'sample_sha':r['sample_sha'],'sample_json':r['sample_json'],'actual_counts':r['counts'],'actual_canonical_packet_sha':r['canonical_packet_sha'],'tokens':records['matched'],'actual_swapped_tokens':records['swapped']}
        print('ACTUAL_COUNTED_COLLATOR',name,records['matched']['total_tokens'],records['swapped']['total_tokens'],records['matched']['complete_target_tokens'],flush=True)
    out={'status':'FROZEN_MATCHED_VS_SWAPPED_COUNTED_IR52_PILOT','actual_data_path':str(data),'actual_source_image_root':str(source),'actual_preparation_receipt_sha':PREP_SHA,'actual_matcher_receipt_sha':MATCHER_SHA,'actual_original_plan_sha':RAW_PLAN_SHA,'actual_original_plan_path':str(a.original.resolve()),'actual_matcher_receipt_path':str(a.matcher.resolve()),'actual_root_count':26,'actual_training_examples_per_arm':52,'frozen_root_split_sha':old['frozen_root_split_sha'],'fixed_seed':old['fixed_seed'],'exact_optimizer_order':old['exact_optimizer_order'],'source_swaps':old['source_swaps'],'samples':samples,'learning_rate':old['learning_rate'],'lora_r':old['lora_r'],'lora_alpha':old['lora_alpha'],'epochs_this_comparison':1,'loss_mode':'official_gpu_checkpointed_frozen_head_CE_after_actual_parity','training_targets':'Full original canonical counted semantic text with same complete EOS. No image resizing change, arbitrary feature labels or truncation. Original fixed source-only matched vs all-source-swapped compare; no prior raw adapter initialization.','actual_total_target_tokens':sum(r['tokens']['complete_target_tokens'] for r in samples.values()),'actual_matched_total_input_tokens':sum(r['tokens']['total_tokens'] for r in samples.values()),'actual_swapped_total_input_tokens':sum(r['actual_swapped_tokens']['total_tokens'] for r in samples.values()),'actual_max_input_tokens':max(max(r['tokens']['total_tokens'],r['actual_swapped_tokens']['total_tokens']) for r in samples.values()),'actual_elapsed_cpu_s':time.monotonic()-t0,'scope':'Actual 104 official collator complete labels/inputs, root-disjoint identical target-ID comparison on only actual training roots. Separate source-only structured inference after independent raw entrance stop. Do not use heldout label or evaluator feedback for training. No model/optimizer or quality claim.'}
    assert out['actual_total_target_tokens']==50092
    dump(a.out,out);print(json.dumps({k:v for k,v in out.items() if k not in ('samples','exact_optimizer_order','source_swaps')},indent=2));print('ACTUAL_COUNTED_PLAN_SHA',sha(a.out))
if __name__=='__main__':main()

