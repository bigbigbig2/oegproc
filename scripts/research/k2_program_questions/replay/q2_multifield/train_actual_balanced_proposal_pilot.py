"""Actual source-to-complete-program QLoRA pilot on the frozen authentic corpus.
Same mature working one-step chain, same original official host CE, no bespoke
loss/decoder/truncated label. Matched vs whole-input swapped control. Training
uses no heldout inputs/labels, only source-sample paths in frozen plan. Adapter
and optimizer checkpoints are research sender artifacts, not runtime packages.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha
from qualify_qwen2b_qlora_one_step import REV,WEIGHT_SHA,verified,load,dump

def read_plan(path):
    data=load(path);assert data['status']=='FROZEN_MATCHED_VS_SWAPPED_SOURCE_ACTUAL_TRAIN_PILOT' and data['actual_root_count']==26
    root=Path(data['actual_data_path']).resolve();assert root.is_relative_to(BASE.resolve())
    assert sha(root/'actual_train_only_prepared_index.json')==data['actual_train_index_sha']
    ix=load(root/'actual_train_only_prepared_index.json');assert ix['status']=='ACTUAL_TRAIN_ONLY_SOURCE_INPUTS' and ix['frozen_split_sha']==data['frozen_root_split_sha']
    recs={r['name']:r for r in ix['actual_records']};samples=data['samples'];order=data['exact_optimizer_order'];swaps=data['source_swaps'];assert set(order)==set(samples)==set(swaps)==set(swaps.values()) and len(order)==len(set(order))
    assert set(samples).issubset(recs) and len(samples)==data['actual_training_examples_per_arm']
    for name,r in samples.items():
        assert recs[name]['sample_sha']==r['sample_sha'] and recs[name]['code_sha']==r['code_sha'] and r['root']!=samples[swaps[name]]['root']
        f=(root/r['sample_json']).resolve();assert f.is_relative_to(root) and sha(f)==r['sample_sha']
    assert data['epochs_this_comparison']==1 and data['lora_r']==8 and data['lora_alpha']==16 and data['learning_rate']==1e-4
    return data,root

def worker(out):
    adm=load(out/'admission.json');planpath=Path(adm['plan']);assert sha(planpath)==adm['plan_sha'];plan,root=read_plan(planpath)
    model_dir,deps,_=verified();sys.path.insert(0,str(deps))
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from transformers.loss.loss_utils import ForCausalLMLoss
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,TaskType,set_peft_model_state_dict
    from safetensors.torch import load_file
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    # This is our own worker only. Respect existing user CPU work while using
    # spare GPU: lower process scheduler priority, not any user process.
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(3);torch.manual_seed(plan['fixed_seed']);torch.cuda.manual_seed_all(plan['fixed_seed'])
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='13.0'
    props=torch.cuda.get_device_properties(0);assert (props.major,props.minor)==(12,0)
    torch.cuda.set_per_process_memory_fraction(min(.95,adm['budget_MiB']*2**20/props.total_memory),device=0)
    proc=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
    collator=DataCollatorForVisionLanguageModeling(processor=proc,max_length=None,completion_only_loss=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir),local_files_only=True,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    import bitsandbytes as bnb
    qnames=[n for n,m in base.named_modules() if isinstance(m,bnb.nn.Linear4bit)];assert len(qnames)==196 and all('language_model' in n and 'visual' not in n for n in qnames)
    base.config.use_cache=False;base.config.text_config.use_cache=False
    assert base.loss_function is ForCausalLMLoss
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    assert not any(p.requires_grad for p in base.visual.parameters());base.visual.to(dtype=torch.bfloat16)
    emb=base.get_input_embeddings();assert not emb.weight.requires_grad;emb.to(dtype=torch.bfloat16)
    if base.lm_head.weight is not emb.weight:assert not base.lm_head.weight.requires_grad;base.lm_head.to(dtype=torch.bfloat16)
    target=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',task_type=TaskType.CAUSAL_LM,target_modules=target))
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad];assert sum(p.numel() for _,p in params)==8716288 and all('language_model' in n and 'lora_' in n for n,_ in params)
    def param_sha():
        h=hashlib.sha256()
        for n,p in params:h.update(n.encode());h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
        return h.hexdigest()
    initial=param_sha();optimizer=torch.optim.AdamW([p for _,p in params],lr=plan['learning_rate'],weight_decay=0.)
    start_index=0
    if adm.get('resume_checkpoint'):
        cp=Path(adm['resume_checkpoint']).resolve();assert cp.is_relative_to(BASE.resolve());c=load(cp/'receipt.json')
        assert c['plan_sha']==adm['plan_sha'] and c['arm']==adm['arm'] and c['initial_parameter_sha']==initial
        for f in c['files']:assert sha(cp/f['name'])==f['sha256']
        set_peft_model_state_dict(model,load_file(str(cp/'adapter_model.safetensors')),adapter_name='default');assert param_sha()==c['parameter_sha']
        state=torch.load(cp/'optimizer_rng.pt',map_location='cpu',weights_only=True);optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'])
        start_index=c['steps_completed'];assert 0<start_index<len(plan['exact_optimizer_order'])
    model.train();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t0=time.monotonic();last=start_index
    print('ACTUAL_PILOT_READY',adm['arm'],start_index,initial,flush=True)
    row_by_name=plan['samples']
    def get(name):
        r=row_by_name[name];path=(root/r['sample_json']).resolve();assert path.is_relative_to(root) and sha(path)==r['sample_sha']
        s=load(path);assert s['actual_source_label_sha']==r['code_sha'] and s['actual_source_native_sha']==r['native_sha'];return s
    def checkpoint(completed,reason):
        nonlocal last
        if completed<=last:return
        cp=out/f'checkpoint_{completed:04d}';assert not cp.exists();cp.mkdir()
        model.save_pretrained(str(cp),safe_serialization=True)
        torch.save({'optimizer':optimizer.state_dict(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state()},cp/'optimizer_rng.pt')
        files=[{'name':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(cp.iterdir()) if p.is_file()]
        r={'plan_sha':adm['plan_sha'],'arm':adm['arm'],'steps_completed':completed,'initial_parameter_sha':initial,'parameter_sha':param_sha(),'files':files,'reason':reason};dump(cp/'receipt.json',r);last=completed
        print('ACTUAL_PILOT_CHECKPOINT',completed,r['parameter_sha'],flush=True)
    total=len(plan['exact_optimizer_order']);completed=start_index
    # Measured actual matched pause at step5: full host CE estimated5972MiB
    # plus user margin exceeded6072MiB available. For BOTH arms step5 onward
    # use the identical original HF ForCausalLMLoss in token chunks, retaining
    # the same full causal shifted labels and same global active-item divisor.
    # Torch's official non-reentrant checkpoint recomputes CE fragments rather
    # than saving all FP32 vocabulary matrices simultaneously. No label or
    # context truncation, no new loss, no changed optimizer order.
    chunk_size=256
    def exact_shift(labels):return torch.nn.functional.pad(labels,(0,1),value=-100)[...,1:].contiguous()
    def original_ce_chunks(logits,shift,denominator):
        vocab=base.config.text_config.vocab_size
        assert logits.shape[:2]==shift.shape and logits.shape[-1]==vocab and denominator>0
        def ce(x,target):return base.loss_function(logits=x,labels=target,shift_labels=target,vocab_size=vocab,num_items_in_batch=denominator)
        parts=[]
        for start in range(0,shift.shape[-1],chunk_size):
            stop=min(start+chunk_size,shift.shape[-1]);parts.append(torch_checkpoint(ce,logits[:,start:stop,:],shift[:,start:stop],use_reentrant=False,preserve_rng_state=False))
        return torch.stack(parts).sum()
    def certify_real_loss_gradients(logits,shift):
        # Diagnostic on 512 real logits from the SAME upcoming complete
        # source label, not fake model/data, not an extra optimizer update.
        # Compare exact official stock loss/gradient and chunked official loss.
        n=min(512,shift.shape[-1]);target=shift[:,:n].contiguous();den=int((target!=-100).sum())
        a=logits[:,:n,:].detach().clone().requires_grad_();vocab=base.config.text_config.vocab_size
        ref=base.loss_function(logits=a,labels=target,shift_labels=target,vocab_size=vocab,num_items_in_batch=den);g0=torch.autograd.grad(ref,a)[0].detach()
        test=original_ce_chunks(a,target,den);g1=torch.autograd.grad(test,a)[0].detach()
        difference=(g0.float()-g1.float()).abs();receipt={'actual_real_token_rows':n,'actual_active_targets':den,'original_loss':float(ref.detach()),'chunked_original_loss':float(test.detach()),'absolute_loss_delta':float((ref-test).detach().abs()),'gradient_max_abs':float(difference.max()),'gradient_mean_abs':float(difference.mean()),'gradient_equal_codes':bool(torch.equal(g0,g1)),'scope':'Same actual native-label real logits subset. Original full HF loss/gradient vs chunked original HF loss/gradient, no additional model update, not a material-quality test.'}
        torch.testing.assert_close(test,ref,rtol=1e-5,atol=1e-6);torch.testing.assert_close(g1,g0,rtol=1e-3,atol=1e-5)
        dump(out/'actual_real_original_ce_chunk_parity.json',receipt);print('ACTUAL_REAL_CE_PARITY',json.dumps(receipt),flush=True)
    for i in range(start_index,total):
        q=gpu();ram=psutil.virtual_memory().available/2**20
        # User GPU takes priority. Before a new full step, existing free+our
        # unused reserved memory must still cover realistic current peak.
        own_reserved=torch.cuda.memory_reserved()/2**20
        if q[2]<768 or ram<2200 or q[2]+own_reserved<4300:
            checkpoint(completed,'actual user resource pressure before new step');dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'actual current memory headroom','gpu':q,'host_MiB':ram});return
        name=plan['exact_optimizer_order'][i];source=name if adm['arm']=='matched' else plan['source_swaps'][name]
        tar=get(name);src=get(source);imgs=[]
        for im in src['images']:
            ip=Path(im['path']).resolve();assert ip.is_relative_to(root) and sha(ip)==im['sha256']
            with Image.open(ip) as img:imgs.append(img.copy())
        batch=collator([{'images':imgs,'prompt':src['prompt'],'completion':tar['completion']}])
        ll=batch.pop('labels');keep=int((ll[0]!=-100).sum().item())+1;first=int((ll[0]!=-100).nonzero()[0].item());assert first>=1 and bool((ll[0,first:]!=-100).all())
        assert keep-1==row_by_name[name]['tokens']['complete_target_tokens']
        assert proc.tokenizer.decode(ll[0,first:].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()==tar['completion'][0]['content'][0]['text'].strip()
        labels=ll[:,-keep:].contiguous();assert labels.shape==(1,keep)
        token_ids_sha=hashlib.sha256(ll[0,first:].contiguous().numpy().tobytes()).hexdigest()
        # Exact official CE on host may need BF16 logits plus FP32 loss/log-
        # softmax and gradient matrices. Reserve a conservative 14 bytes per
        # actual kept vocabulary element and 1536 MiB user/other process margin.
        # This is an admission estimate, not a measured peak; never truncate.
        chunked=i>=4
        if chunked and torch.get_num_threads()!=2:torch.set_num_threads(2)
        vocab=base.config.text_config.vocab_size
        # BF16 full logits + gradient + possible additional BF16 buffer; at
        # most one original official 256-row FP32 CE working fragment.
        host_ce_estimate_MiB=(keep*vocab*6+min(keep,chunk_size)*vocab*14)/2**20 if chunked else keep*vocab*14/2**20
        current_host=psutil.virtual_memory().available/2**20
        if current_host<host_ce_estimate_MiB+1536:
            checkpoint(completed,'actual host memory before complete next source label')
            dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'insufficient measured host spare for entire original CE next label','next_target':name,'actual_next_target_tokens':keep-1,'estimated_host_CE_temporary_MiB':host_ce_estimate_MiB,'actual_host_available_MiB':current_host});return
        batch={k:v.to('cuda:0') if hasattr(v,'to') else v for k,v in batch.items()};total_tokens=batch['input_ids'].shape[-1]
        optimizer.zero_grad(set_to_none=True);st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs=model(**batch,logits_to_keep=keep,use_cache=False)
        assert outputs.logits.shape==(1,keep,base.config.text_config.vocab_size)
        logits=outputs.logits.to('cpu')
        if chunked:
            shift=exact_shift(labels);assert int((shift!=-100).sum())==keep-1
            if i==4:certify_real_loss_gradients(logits,shift)
            loss=original_ce_chunks(logits,shift,keep-1)
        else:loss=base.loss_function(logits=logits,labels=labels,vocab_size=base.config.text_config.vocab_size)
        assert loss.requires_grad and torch.isfinite(loss).item()
        value=float(loss.detach());del outputs,logits;torch.cuda.empty_cache();loss.backward()
        grads=[p.grad for _,p in params if p.grad is not None];assert grads and all(torch.isfinite(g).all().item() for g in grads)
        nnonzero=sum(int(torch.count_nonzero(g).item()>0) for g in grads);assert nnonzero>0
        norm=float(torch.sqrt(sum(g.detach().float().square().sum() for g in grads)).cpu());optimizer.step();torch.cuda.synchronize();completed=i+1
        row={'step':completed,'target':name,'source':source,'input_tokens':total_tokens,'complete_target_tokens':keep-1,'actual_target_token_ids_sha':token_ids_sha,'actual_loss_mode':'stock_HF_CPU_CE_checkpointed_256_token_chunks' if chunked else 'stock_HF_CPU_CE_full','estimated_host_CE_temporary_MiB':host_ce_estimate_MiB,'actual_host_available_before_MiB':current_host,'actual_torch_host_threads':torch.get_num_threads(),'loss':value,'nonzero_gradient_tensors':nnonzero,'gradient_norm':norm,'step_elapsed_s':time.monotonic()-st,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20}
        with (out/'actual_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True);del batch,ll,labels,loss,grads;optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        if completed%13==0 or completed==total:checkpoint(completed,'fixed progress checkpoint')
    final=param_sha();assert completed==total and final!=initial
    dump(out/'actual_pilot_training_receipt.json',{'status':'ACTUAL_COMPLETE_ONE_EPOCH_FULL_SOURCE_PROGRAM_ADAPTATION','arm':adm['arm'],'actual_steps_completed':total,'actual_start_step':start_index,'actual_initial_parameter_sha':initial,'actual_final_parameter_sha':final,'elapsed_s_this_process':time.monotonic()-t0,'final_checkpoint':str(out/f'checkpoint_{total:04d}'),'actual_plan_sha':adm['plan_sha'],'scope':'Offline sender pilot, no visual evaluation/scene savings or product weights. Original full-code official CE: steps1-4 original full host loss; step5+ identical denominator and shifted targets via original 256-token CE plus official checkpoint. No truncation.'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--arm',choices=('matched','swapped'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume-checkpoint',type=Path);a=p.parse_args()
    out=a.out.resolve();assert out.is_relative_to(BASE.resolve()) and not out.exists();plan,root=read_plan(a.plan.resolve());verified(False)
    with gpu_lock('oegproc-qwen2b-balanced-real-pilot',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;assert before[2]>=5100 and before[0]<92 and ram>=6800,'actual current spare GPU/host memory insufficient'
        out.mkdir();dump(out/'admission.json',{'plan':str(a.plan.resolve()),'plan_sha':sha(a.plan.resolve()),'arm':a.arm,'gpu_before':before,'host_before_MiB':ram,'budget_MiB':before[2]-640,'model_sha':WEIGHT_SHA,'resume_checkpoint':str(a.resume_checkpoint.resolve()) if a.resume_checkpoint else None})
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTORCH_NVML_BASED_CUDA_CHECK='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
        for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY'):env.pop(k,None)
        child=None;t=time.monotonic()
        with (out/'worker.log').open('wb') as l,(out/'resource.jsonl').open('a',encoding='utf8') as f:
            try:
                child=subprocess.Popen([sys.executable,'-X','utf8','-X','faulthandler','-B','-u',__file__,'--worker',str(out)],env=env,stdout=l,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('ACTUAL_BALANCED_PILOT',a.arm,child.pid,flush=True)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20;f.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');f.flush()
                    if q[2]<512 or ram<1200:raise RuntimeError('release own worker for actual resource pressure; last checkpoint preserved')
                    if time.monotonic()-t>5400:raise RuntimeError('bounded actual pilot process; last checkpoint preserved')
                    time.sleep(4)
                dump(out/'run_complete.json',{'actual_exit_code':child.returncode,'actual_elapsed_s':time.monotonic()-t,'completed_receipt_exists':(out/'actual_pilot_training_receipt.json').is_file(),'paused_receipt_exists':(out/'paused.json').is_file()});print('ACTUAL_BALANCED_PILOT_EXIT',child.returncode,flush=True)
                if child.returncode!=0:raise RuntimeError('actual pilot worker failed; prior checkpoints preserved')
                if not (out/'actual_pilot_training_receipt.json').is_file():
                    assert (out/'paused.json').is_file(),'missing actual final or pause receipt'
                    print('ACTUAL_PILOT_PAUSED_NOT_COMPLETE',flush=True)
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()
