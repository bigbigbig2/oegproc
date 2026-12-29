"""Actual official CPU processor/TRL preprocessing on a frozen train-only corpus.
No model loaded, no heldout examples read, no truncated targets or padding fake
examples. Measure per-example token budgets before choosing a resource-feasible
complete-label pilot. Full source images and code remain unchanged.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from prepare_common_label_training_sample import sha,dump

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--deps',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert not a.out.exists();os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTORCH_NVML_BASED_CUDA_CHECK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    sys.path.insert(0,str(a.deps.resolve()))
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    torch.set_num_threads(2)
    data=a.data.resolve();idxpath=data/'actual_train_only_prepared_index.json';idx=json.loads(idxpath.read_text('utf8'))
    assert idx['status']=='ACTUAL_TRAIN_ONLY_SOURCE_INPUTS' and idx['frozen_split_sha']=='ec86a6ffef685115571e8207cd62e4326dca69572d4999a1fbba7054a139933b' and idx['actual_train_root_count']==26
    proc=AutoProcessor.from_pretrained(str(a.model.resolve()),local_files_only=True);collator=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    rows=[];t=time.monotonic()
    for rec in idx['actual_records']:
        sp=(data/rec['sample_json']).resolve();assert sp.is_relative_to(data) and sha(sp)==rec['sample_sha']
        s=json.loads(sp.read_text('utf8'));code=s['completion'][0]['content'][0]['text'];assert hashlib.sha256(code.encode('utf8')).hexdigest()==rec['code_sha']==s['actual_source_label_sha']
        images=[]
        for im in s['images']:
            path=Path(im['path']).resolve();assert path.is_relative_to(data) and sha(path)==im['sha256']
            with Image.open(path) as img:assert img.mode=='RGB';images.append(img.copy())
        batch=collator([{'images':images,'prompt':s['prompt'],'completion':s['completion']}]);assert all(getattr(v,'device',None) is None or v.device.type=='cpu' for v in batch.values())
        ll=batch['labels'][0];mask=ll!=-100;active=ll[mask];first=int(mask.nonzero()[0].item());assert bool(mask[first:].all()) and not bool(mask[:first].any())
        text=proc.tokenizer.decode(active.tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False);assert text.strip()==code.strip()
        row={'name':rec['name'],'root':rec['root'],'seed':rec['seed'],'sample_sha':rec['sample_sha'],'native_sha':rec['native_sha'],'code_sha':rec['code_sha'],'native_program_bytes':rec['source_label_bytes'],'total_tokens':int(ll.numel()),'complete_target_tokens':int(active.numel()),'masked_prompt_tokens':first,'image_grid':batch['image_grid_thw'].tolist(),'complete_code_recovered':True}
        rows.append(row);print(row['name'],row['total_tokens'],row['complete_target_tokens'],flush=True)
    result={'status':'ACTUAL_FULL_TRAIN_ONLY_TOKEN_BUDGET_CPU','actual_prepared_index_sha':sha(idxpath),'actual_sample_count':len(rows),'all_complete_code_recovered':True,'min_total_tokens':min(x['total_tokens'] for x in rows),'max_total_tokens':max(x['total_tokens'] for x in rows),'actual_elapsed_s':time.monotonic()-t,'samples':rows,'scope':'Official actual CPU Qwen processor and TRL completion-only collator, no training, truncation, GPU or holdout data.'}
    dump(a.out,result);print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
if __name__=='__main__':main()
