"""Probe the actual official TRL VLM collator on a full, real procedural label.

CPU only; no model weights loaded or training. Fails closed on source receipt,
image mismatch, truncation or lost executable completion.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('--sample',type=Path,required=True);a.add_argument('--deps',type=Path,required=True);a.add_argument('--model',type=Path,required=True);a.add_argument('--metadata',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.path.insert(0,str(p.deps.resolve()))
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    sample=json.loads(p.sample.read_text('utf8'));meta=json.loads(p.metadata.read_text('utf8'))
    assert meta['actual_commit_sha']=='89644892e4d85e24eaac8bacfd4f463576704203' and meta['license']=='apache-2.0'
    for f in meta['files']:
        if f['name'] in ('model.safetensors','.gitattributes'):continue
        data=(p.model/f['name']).read_bytes()
        assert len(data)==f['size'] and hashlib.sha1(('blob '+str(len(data))+chr(0)).encode()+data).hexdigest()==f['blob_id']
    code=sample['completion'][0]['content'][0]['text']
    assert hashlib.sha256(code.encode('utf8')).hexdigest()==sample['actual_source_label_sha']
    images=[]
    for im in sample['images']:
        path=Path(im['path']);assert sha(path)==im['sha256']
        with Image.open(path) as img:
            assert img.mode=='RGB'
            images.append(img.copy())
    proc=AutoProcessor.from_pretrained(str(p.model.resolve()),local_files_only=True)
    collator=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    batch=collator([{'images':images,'prompt':sample['prompt'],'completion':sample['completion']}])
    assert all(getattr(v,'device',None) is None or v.device.type=='cpu' for v in batch.values())
    supervised=batch['labels'][0];active=supervised[supervised!=-100]
    decoded=proc.tokenizer.decode(active.tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
    match=decoded.strip()==code.strip()
    # Exact executable target text must survive original prompt-completion
    # masking and tokenization (ignoring only surrounding whitespace).
    r={'status':'ACTUAL_OFFICIAL_VLM_COLLATOR_CPU_ONLY',
       'model_revision':meta['actual_commit_sha'],'sample_sha':sha(p.sample),
       'source_label_sha':sample['actual_source_label_sha'],'source_native_sha':sample['actual_source_native_sha'],
       # On actual local Torch2.14.1 Windows an explicit runtime CUDA
       # availability query under the -1 mask raised an access violation.
       # This CPU-only processor proof needs no CUDA runtime query at all.
       'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'all_actual_batch_tensors_cpu':True,'explicit_cuda_availability_query':False,
       'model_weights_loaded':False,'untruncated_total_tokens':int(batch['input_ids'].shape[-1]),
       'supervised_completion_tokens':int(active.numel()),'masked_prompt_tokens':int((supervised==-100).sum()),
       'actual_tensor_shapes':{k:list(v.shape) for k,v in batch.items() if hasattr(v,'shape')},
       'actual_image_grid_thw':batch['image_grid_thw'].tolist() if 'image_grid_thw' in batch else None,
       'actual_full_executable_label_recovered':match,
       'decoded_completion_trimmed_sha':hashlib.sha256(decoded.strip().encode('utf8')).hexdigest(),
       'expected_completion_trimmed_sha':hashlib.sha256(code.strip().encode('utf8')).hexdigest(),
       'scope':'Real complete program and annotated native physical source. Official actual processor and TRL collator. No GPU model, no train, no inverse or product quality assertion.'}
    assert not p.out.exists()
    p.out.write_bytes((json.dumps(r,indent=2)+'\n').encode('utf8'))
    print(json.dumps(r,indent=2))
    assert match,'actual official collator failed to preserve complete executable label'
if __name__=='__main__':main()
