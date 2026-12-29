"""Actual one complete offline Qwen3-VL-2B QLoRA resource qualification.

This is *not* a generalization experiment or per-material runtime model. The
real complete original VLMaterial code label is supervised from its own true
native physical bake. Reuse official HF model, PEFT and TRL collator and Torch
AdamW; no image decoder, label truncation, target graph execution or new loss.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha

REV='89644892e4d85e24eaac8bacfd4f463576704203'
WEIGHT_SHA='7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'
SAMPLE_SHA='90b0eeff840cad577a35cf58945fea40965e0966fc6cb889b3d7d8ed71db5a7f'
CODE_SHA='fbf2f4524ca6c99a1f0b04b71b2152cd51e9c671a1b7588e7fdb8d76e8772b7f'
NATIVE_SHA='846e38077ee2f0596b35894348d897d3d3d0fb6736fe86ab70296f2aa4a9b8b5'
def load(p):return json.loads(p.read_text('utf8'))
def dump(p,x):p.write_bytes((json.dumps(x,indent=2,ensure_ascii=False)+'\n').encode('utf8'))
def verified(full_model=True):
    root=BASE;model=root/'qwen3vl2b_official_bf16';deps=root/'qwen2b_qlora_deps'
    meta=load(root/'qwen2b_official_model_download_receipt.json')
    assert meta['revision']==REV and meta['license']=='apache-2.0'
    # The original weight is 4.25GB. Parent checks admission metadata/size;
    # actual worker always checks the full artifact SHA once before loading.
    # Do not read the same four GB twice per call or repeatedly on admission.
    seen_model=False
    for f in meta['files']:
        p=model/f['name'];assert p.stat().st_size==f['bytes']
        if f['name']=='model.safetensors':
            assert f['sha256']==WEIGHT_SHA;seen_model=True
            if full_model:assert sha(p)==WEIGHT_SHA
        else:assert sha(p)==f['sha256']
    assert seen_model
    sample=root/'qwen2b_technical_sample_embossed_copper_compact/training_sample.json';assert sha(sample)==SAMPLE_SHA
    rec=load(root/'qwen2b_actual_collator_compact_receipt.json');assert rec['sample_sha']==SAMPLE_SHA and rec['actual_full_executable_label_recovered'] and rec['untruncated_total_tokens']==2213 and rec['supervised_completion_tokens']==1248
    return model,deps,sample

def worker(out):
    adm=load(out/'admission.json');model_dir,deps,sample_path=verified()
    # The actual Windows CUDA runtime query under CUDA_VISIBLE_DEVICES=-1
    # crashed previously. This worker intentionally uses only GPU0, with
    # explicit user-resource lock and NVML-based discovery mode.
    sys.path.insert(0,str(deps))
    import torch
    from PIL import Image
    import bitsandbytes as bnb
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,TaskType
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    t0=time.monotonic();torch.set_num_threads(3);torch.manual_seed(20261229)
    def mark(stage,**extra):
        values={'stage':stage,'elapsed_s':time.monotonic()-t0,**extra}
        if torch.cuda.is_initialized():
            values.update(allocated_MiB=torch.cuda.memory_allocated()/2**20,reserved_MiB=torch.cuda.memory_reserved()/2**20,
                          peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        with (out/'actual_training_stages.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(values)+'\n')
        print(json.dumps(values),flush=True)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='13.0'
    props=torch.cuda.get_device_properties(0);total=props.total_memory
    assert props.major==12 and props.minor==0
    budget=adm['actual_own_allocator_budget_MiB']*2**20
    torch.cuda.set_per_process_memory_fraction(min(.95,budget/total),device=0)
    torch.cuda.reset_peak_memory_stats()
    mark('ACTUAL_CUDA_READY',device=props.name,actual_torch=torch.__version__,total_MiB=total/2**20,allocator_budget_MiB=budget/2**20,bnb_version=bnb.__version__)
    sample=load(sample_path);assert sample['actual_source_label_sha']==CODE_SHA and sample['actual_source_native_sha']==NATIVE_SHA
    images=[]
    for x in sample['images']:
        p=Path(x['path']);assert sha(p)==x['sha256']
        with Image.open(p) as im:images.append(im.copy())
    proc=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
    collator=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    batch=collator([{'images':images,'prompt':sample['prompt'],'completion':sample['completion']}])
    labels=batch['labels'];active=labels[0]!=-100;first=int(active.nonzero()[0].item())
    assert labels.shape==(1,2213) and int(active.sum().item())==1248
    assert first==965 and not bool(active[:first].any()) and bool(active[first:].all())
    decoded=proc.tokenizer.decode(labels[0][active].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False)
    assert decoded.strip()==sample['completion'][0]['content'][0]['text'].strip()
    # Official Qwen logits_to_keep computes LM head on selected final hidden
    # states; all 2213 input tokens and attention remain intact. For a contiguous
    # masked prefix, retain preceding final prompt logit + every supervised
    # token, and slice labels identically. The original HF causal shift and CE
    # then see identical *all* nonignored targets. No completion token removed.
    keep=int(active.sum().item())+1;assert keep==1249
    expected=labels[0,1:][labels[0,1:]!=-100]
    sliced=labels[:,-keep:]
    assert torch.equal(expected,sliced[0,1:][sliced[0,1:]!=-100])
    mark('ACTUAL_FULL_COMPLETION_COLLATOR',input_tokens=2213,supervised_tokens=1248,retained_lm_logits_positions=keep)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir),local_files_only=True,quantization_config=q,
          device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    mark('ACTUAL_BASE_NF4_LOADED')
    qnames=[name for name,module in base.named_modules() if isinstance(module,bnb.nn.Linear4bit)]
    assert qnames and all('visual' not in n for n in qnames)
    base.config.use_cache=False;base.config.text_config.use_cache=False
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    # Original checkpoint vision and tied embeddings are frozen BF16 source
    # weights, not trainable adapters. Keep PEFT FP32 norms, restore only the
    # original stored BF16 dtype of the frozen unquantized visual/embedding
    # weights; no learned parameter is changed or trained in the vision tower.
    assert not any(p.requires_grad for p in base.visual.parameters())
    base.visual.to(dtype=torch.bfloat16)
    emb=base.get_input_embeddings();assert not emb.weight.requires_grad
    emb.to(dtype=torch.bfloat16)
    if base.lm_head.weight is not emb.weight:
        assert not base.lm_head.weight.requires_grad;base.lm_head.to(dtype=torch.bfloat16)
    target=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',task_type=TaskType.CAUSAL_LM,target_modules=target))
    params=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    assert params and all('language_model' in n and 'lora_' in n for n,_ in params)
    assert not any(p.requires_grad for p in base.visual.parameters())
    total_trainable=sum(p.numel() for _,p in params)
    def parameter_sha():
        h=hashlib.sha256()
        for n,p in params:h.update(n.encode());h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
        return h.hexdigest()
    initial=parameter_sha();model.train();optimizer=torch.optim.AdamW([p for _,p in params],lr=1e-4,weight_decay=0.)
    # Only the predeclared actual OOM continuation uses host official CE.
    cpu_loss=bool(adm.get('cpu_loss_exact_offload',False))
    if cpu_loss:torch.cuda.empty_cache()
    mark('ACTUAL_TEXT_LORA_READY',quantized_linear_modules=len(qnames),trainable_parameters=total_trainable,
         initial_parameter_sha=initial,vision_frozen=True)
    # All source inputs from official real CPU collator move once to GPU.
    batch['labels']=sliced;batch={k:v.to('cuda:0') if hasattr(v,'to') else v for k,v in batch.items()}
    if cpu_loss:
        # Actual attempt1's 724 MiB allocation is full-vocabulary FP32 CE.
        # Keep the exact HF Qwen logits and all target tokens; the identical
        # official ForCausalLMLoss is evaluated on CPU via PyTorch autograd's
        # differentiable device copy. No approximation or label truncation.
        from transformers.loss.loss_utils import ForCausalLMLoss
        assert base.loss_function is ForCausalLMLoss
        labels_gpu=batch.pop('labels')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=model(**batch,logits_to_keep=keep,use_cache=False)
        assert outputs.logits.shape==(1,keep,base.config.text_config.vocab_size)
        host_logits=outputs.logits.to('cpu');host_labels=labels_gpu.to('cpu')
        loss=base.loss_function(logits=host_logits,labels=host_labels,vocab_size=base.config.text_config.vocab_size)
        assert loss.device.type=='cpu' and loss.requires_grad
        del host_logits,host_labels,labels_gpu
    else:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=model(**batch,logits_to_keep=keep,use_cache=False)
        loss=outputs.loss
    assert torch.isfinite(loss).item() and outputs.logits.shape==(1,keep,base.config.text_config.vocab_size)
    value=float(loss.detach().cpu());del outputs
    if cpu_loss:torch.cuda.empty_cache()
    mark('ACTUAL_FULL_NATIVE_LABEL_FORWARD',loss=value,cpu_loss_exact_offload=cpu_loss,loss_delta_from_actual_gpu_forward=abs(value-0.5779448747634888) if cpu_loss else None)
    loss.backward()
    grads=[p.grad for _,p in params if p.grad is not None]
    assert grads and all(torch.isfinite(g).all().item() for g in grads)
    nonzero=sum(int(torch.count_nonzero(g).item()>0) for g in grads)
    assert nonzero>0
    grad_norm=float(torch.sqrt(sum(g.detach().float().square().sum() for g in grads)).cpu())
    mark('ACTUAL_FULL_NATIVE_LABEL_BACKWARD',gradient_nonzero_tensors=nonzero,gradient_norm=grad_norm)
    optimizer.step();torch.cuda.synchronize();after=parameter_sha();assert after!=initial
    mark('ACTUAL_ONE_OPTIMIZER_STEP',updated_parameter_sha=after)
    result={'status':'ACTUAL_ONE_FULL_NATIVE_SOURCE_PROGRAM_QLORA_STEP','loss':value,'gradient_norm':grad_norm,'nonzero_gradient_tensors':nonzero,
            'actual_trainable_parameter_count':total_trainable,'actual_quantized_linear_modules':len(qnames),'before_sha':initial,'after_sha':after,
            'official_model_revision':REV,'actual_model_weight_sha':WEIGHT_SHA,'source_label_sha':CODE_SHA,'actual_source_native_sha':NATIVE_SHA,
            'cpu_loss_exact_offload':cpu_loss,'complete_input_tokens':2213,'supervised_completion_tokens':1248,'actual_logits_positions':keep,'all_target_tokens_retained':True,
            'peak_gpu_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_gpu_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
            'elapsed_s':time.monotonic()-t0,'scope':'One authentic complete source→program example hardware/algorithm-chain step; no learned generalization, no runtime weight or product claim. No adapter shipped.'}
    dump(out/'actual_qlora_one_step_receipt.json',result)
    print(json.dumps(result,indent=2),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--cpu-loss',action='store_true',help='One actual OOM continuation, exact original HF CE on host; same supervised tokens');p=a.parse_args();out=p.out.resolve()
    assert out.is_relative_to(BASE.resolve()) and not out.exists()
    verified()
    if p.cpu_loss:
        prior=BASE/'qwen2b_actual_one_step_attempt1';r=load(prior/'run_complete.json');logged=(prior/'actual_worker.log').read_text('utf8')
        assert r['actual_child_exit_code']==1 and not r['actual_step_receipt_exists'] and 'Tried to allocate 724.00 MiB' in logged and 'ACTUAL_FULL_NATIVE_LABEL_FORWARD' in logged
    with gpu_lock('oegproc-qwen2b-qlora-step-qualification',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20
        # User explicitly allows shared spare GPU. A full real 2B QLoRA step
        # has a nontrivial memory footprint; require actual current headroom.
        assert before[2]>=5100 and before[0]<92 and ram>=(6800 if p.cpu_loss else 5800),'actual user memory/compute headroom insufficient'
        budget=before[2]-640
        out.mkdir();dump(out/'admission.json',{'actual_gpu_before':before,'actual_host_available_MiB':ram,'actual_own_allocator_budget_MiB':budget,'cpu_loss_exact_offload':p.cpu_loss,
                    'actual_prior_oom_log_sha':sha(BASE/'qwen2b_actual_one_step_attempt1/actual_worker.log') if p.cpu_loss else None,
                    'actual_model_sha':WEIGHT_SHA,'sample_sha':SAMPLE_SHA,'scope':'One real offline 2B native source label step, exact full program; existing user GPU priority, no runtime/product weights.'})
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTORCH_NVML_BASED_CUDA_CHECK='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
        for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY'):env.pop(k,None)
        child=None;t=time.monotonic()
        with (out/'actual_worker.log').open('wb') as log,(out/'resource.jsonl').open('a',encoding='utf8') as gl:
            try:
                child=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-B','-u',__file__,'--worker',str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('ACTUAL_2B_QLORA_WORKER',child.pid,'allocator_budget_MiB',budget,flush=True)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20
                    gl.write(json.dumps({'elapsed_s':time.monotonic()-t,'actual_gpu':q,'host_available_MiB':ram})+'\n');gl.flush()
                    if q[2]<512 or ram<1200:raise RuntimeError('pause own worker for actual user memory pressure')
                    if time.monotonic()-t>900:raise RuntimeError('bounded one-step technical qualification time')
                    time.sleep(3)
                dump(out/'run_complete.json',{'actual_child_exit_code':child.returncode,'actual_elapsed_s':time.monotonic()-t,'actual_step_receipt_exists':(out/'actual_qlora_one_step_receipt.json').is_file(),'gpu_before_worker_release':gpu()})
                print('ACTUAL_2B_QLORA_EXIT',child.returncode,flush=True)
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()
