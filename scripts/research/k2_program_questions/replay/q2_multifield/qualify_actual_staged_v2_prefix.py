"""Actual official Qwen3VL processor staged-v2 prefix qualification, real train-only data.
No model weights, GPU, holdout or source/target alteration.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
H=lambda b:hashlib.sha256(b).hexdigest()
V2_SHA='dd5590dd8b1d253912d4c59afdd6fd8bad1a5f227c5b639a50286c3d89ee93fa'
PLAN_SHA='3df5a4c213980855986c6f074b542dd8073b0f264bfd351e849a46d7fcea1106'
def main():
    p=argparse.ArgumentParser()
    for k in ('plan','staged','deps','model','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();assert not a.out.exists() and H(a.plan.read_bytes())==PLAN_SHA
    f=a.staged/'staged_counted/staged_inference.py';assert H(f.read_bytes())==V2_SHA
    assert H((a.model/'tokenizer.json').read_bytes())=='a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'
    assert H((a.model/'tokenizer_config.json').read_bytes())=='c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'
    sys.path.insert(0,str(a.deps.resolve()));sys.path.insert(0,str(f.resolve().parent))
    import staged_inference as v,torch,psutil
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    from PIL import Image
    from transformers import AutoProcessor
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    proc=AutoProcessor.from_pretrained(str(a.model.resolve()),local_files_only=True);coll=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    plan=json.loads(a.plan.read_bytes());root=Path(plan['actual_data_path'])
    # Real minimum-size and maximum-context source pair, independent actual
    # complete training records, not arbitrary demo or hidden holdout.
    names=['stucco_plaster','cracked_concrete_00042'];results=[]
    for name in names:
        r=plan['samples'][name];f=root/r['sample_json'];assert H(f.read_bytes())==r['sample_sha'];s=json.loads(f.read_bytes());img=[]
        for q in s['images']:
            fp=Path(q['path']);assert H(fp.read_bytes())==q['sha256']
            with Image.open(fp) as im:img.append(im.copy())
        target=s['completion'][0]['content'][0]['text'];lines=target.splitlines();assert len(lines)==2
        count=json.loads(lines[0]);n,e,params=json.loads(lines[1]);assert count==[len(n),len(e),len(params)]
        txt=[lines[0],v.J(n).decode(),v.J(e).decode(),v.J(params).decode()]
        prefixes=['',txt[0]+'\n[',txt[0]+'\n['+txt[1]+',',txt[0]+'\n['+txt[1]+','+txt[2]+',']
        assert prefixes[-1]+txt[3]+']'==target
        base=v.original_source_prompt(proc,s['prompt'],img);train=coll([{'images':img,'prompt':s['prompt'],'completion':s['completion']}])
        masked=int((train['labels'][0]==-100).sum());expected=train['input_ids'][0,:masked].tolist();firstinv=None;out=[]
        for stage,prefix in zip(('count','nodes','edges','params'),prefixes):
            inputs=proc(text=[base+prefix],images=img,return_tensors='pt',add_special_tokens=False);ident=v.actual_multimodal_identity(inputs,base+prefix,proc,img,torch);inv=v.image_invariants(ident)
            if firstinv is None:
                firstinv=inv;assert inputs['input_ids'][0].tolist()==expected and masked==r['tokens']['total_tokens']-r['tokens']['complete_target_tokens']
            else:assert firstinv==inv
            out.append({'stage':stage,'actual_prefix_sha':H(prefix.encode()),'actual_identity':ident,'same_original_physical_source':True})
        results.append({'actual_name':name,'actual_target_sha':H(target.encode()),'actual_original_collator_masked_count':masked,'actual_initial_prefill_equals_training_masked_row':True,'actual_stage_results':out})
        print('ACTUAL_PREFIX_IDENTITY',name,masked,[x['actual_identity']['input_token_count'] for x in out],flush=True)
    receipt={'status':'ACTUAL_PUBLIC_TRAIN_ONLY_V2_PREFIX_QUALIFICATION','actual_staged_source_sha':V2_SHA,'actual_samples':len(results),'actual_correct_full_prefixes':sum(len(r['actual_stage_results']) for r in results),'rows':results,'scope':'Actual complete original Qwen3VL official processing and fresh tokenizer of known real training labels before future blind source generation. No model, hidden truth, GPU or material quality/scene inference. Original stage image/pad/grid identity and full text decode exact.'}
    a.out.write_text(json.dumps(receipt,indent=2),encoding='utf8');print('ACTUAL_V2_PREFIX_QUALIFIED',receipt['actual_correct_full_prefixes'],H(a.out.read_bytes()))
if __name__=='__main__':main()

