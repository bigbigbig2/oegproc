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
from dag52_training_input import (DAG_STATUS,DAG_ARMS,DAG_COLLATOR_SHA,read_dag_plan,get_dag_target,get_dag_source,mode as dag_mode,source_for as dag_source_for)

def read_plan(path,dag_collator_path=None,dag_collator_sha=None):
    data=load(path)
    if data['status']==DAG_STATUS:
        assert dag_collator_path and dag_collator_sha
        return read_dag_plan(path,dag_collator_path,dag_collator_sha,BASE,read_plan)
    assert dag_collator_path is None and dag_collator_sha is None
    if data['status']=='FROZEN_MATCHED_VS_SWAPPED_COUNTED_IR52_PILOT':
        return read_counted_plan(data)
    assert data['status']=='FROZEN_MATCHED_VS_SWAPPED_SOURCE_ACTUAL_TRAIN_PILOT' and data['actual_root_count']==26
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

def read_counted_plan(data):
    # The actual original plan, paid input preparation, official matcher and
    # exact original source paths are independently hash-linked, no truth.
    root=Path(data['actual_data_path']).resolve();src=Path(data['actual_source_image_root']).resolve()
    assert root.is_relative_to(BASE.resolve()) and src.is_relative_to(BASE.resolve())
    original=Path(data['actual_original_plan_path']).resolve();assert original.is_relative_to(BASE.resolve()) and sha(original)==data['actual_original_plan_sha']=='3a44f08333af6e3913d6d6a7b0d7bc8bd4c70189a7de5815fbed3640faeb8896'
    old,original_root=read_plan(original);assert src==original_root
    ip=root/'actual_counted_preparation_receipt.json';assert sha(ip)==data['actual_preparation_receipt_sha']=='56e38ab75e0939db8a1aa12091380d0e75477f8631e1bf7569773b07a3e8fa8a'
    ir=load(ip);mr=Path(data['actual_matcher_receipt_path']).resolve();assert mr.is_relative_to(BASE.resolve()) and sha(mr)==data['actual_matcher_receipt_sha']=='4e01a2b7525a67143257a515a1724edcd42727595363ff5bc6084c14d9f1c43a'
    assert ir['actual_count']==52 and ir['actual_target_tokens']==data['actual_total_target_tokens']==50092
    assert data['loss_mode']=='official_gpu_checkpointed_frozen_head_CE_after_actual_parity'
    for k in ('actual_root_count','actual_training_examples_per_arm','fixed_seed','exact_optimizer_order','source_swaps','frozen_root_split_sha','learning_rate','lora_r','lora_alpha','epochs_this_comparison'):assert data[k]==old[k]
    irs={r['name']:r for r in ir['rows']};assert set(irs)==set(old['samples'])==set(data['samples'])
    for name,r in data['samples'].items():
        q=irs[name];o=old['samples'][name];assert r['root']==o['root'] and r['seed']==o['seed'] and r['original_source_code_sha']==o['code_sha'] and r['native_sha']==o['native_sha']==q['source_native_sha']
        assert r['code_sha']==q['label_sha'] and r['sample_sha']==q['sample_sha'] and r['sample_json']==q['sample_json'] and r['actual_canonical_packet_sha']==q['canonical_packet_sha']
        assert r['tokens']['complete_target_tokens']==q['complete_target_tokens']==r['actual_swapped_tokens']['complete_target_tokens'] and r['tokens']['actual_target_token_ids_sha']==r['actual_swapped_tokens']['actual_target_token_ids_sha']
        f=(root/r['sample_json']).resolve();assert f.is_relative_to(root) and sha(f)==r['sample_sha']
    return data,root

# The measured first-full anchor, not a synthetic GPU budget. The matched
# anchor is applicable to the same full-source execution mode (not compact).
FULL_ANCHOR_SHA='204f06acea70870278c1702773f5739ed8f616889d3fe0bc5f5b0cc20acd2731'
FULL_PARITY_SHA='d42ddb8e49d6a72889674dee73ff08832dd833d24a94bf57fe2d611d8691c673'
FULL_CP_SHA='a2ddd92b6d4e633e456501490a6afcfaf623c351be49c89b52f3fa404db07b8a'
FULL_ADMISSION_SHA='1b38e766f40e4e09294acd9cd0dc6b3ca7dbde232cf9de54cb7bfa65385ba3d4'
INITIAL_LORA_SHA='b22e44ecbabe0bd715e301c8aa375e5c1d8cf6387210f1e3155bfec3cfd5c98f'

def full_resource_history(anchor,logs,resume,plan,arm,plan_sha,collator_sha):
    import math
    assert plan['status']==DAG_STATUS and dag_mode(arm)=='full'
    order=plan['exact_optimizer_order'];history=[];seen=set()
    def admission(path):
        path=Path(path).resolve();assert path.is_relative_to(BASE.resolve()) and path.name=='actual_steps.jsonl'
        a=load(path.parent/'admission.json')
        assert a['plan_sha']==plan_sha and a['actual_dag_collator_receipt_sha']==collator_sha and a['model_sha']==WEIGHT_SHA and a['arm'] in DAG_ARMS and dag_mode(a['arm'])=='full'
        return path,a
    def cp_validate(cp,arm):
        cp=Path(cp).resolve();assert cp.is_relative_to(BASE.resolve())
        c=load(cp/'receipt.json');assert c['plan_sha']==plan_sha and c['actual_dag_collator_receipt_sha']==collator_sha and c['arm']==arm and c['initial_parameter_sha']==INITIAL_LORA_SHA
        assert cp.name==f"checkpoint_{c['steps_completed']:04d}" and 1<=c['steps_completed']<=52 and c['parameter_sha']!=INITIAL_LORA_SHA
        return cp,c
    def visit(path,upto=None,trail=()):
        path,a=admission(path);assert path not in trail
        # A finished worker only; never use mutable, currently-running logs.
        assert (path.parent/'run_complete.json').is_file()
        prior=a.get('resume_checkpoint');start=0
        if prior:
            cp,c=cp_validate(prior,a['arm']);start=c['steps_completed']
            pp,pa=admission(cp.parent/'actual_steps.jsonl');assert pa['arm']==a['arm']
            visit(pp,start,trail+(path,))
        else:
            parity=load(path.parent/'actual_complete_original_vs_bounded_GPU_CE_parity.json')
            pr=plan['_actual_dag_tokens'][a['arm']][order[0]]
            assert parity['technical_numerical_parity_supported'] is True and parity['all_actual_trainable_gradient_tensors']==392
            assert parity['actual_target']==order[0] and parity['actual_source']==pr['actual_source'] and parity['actual_complete_target_ids_sha']==pr['actual_target_token_ids_sha'] and parity['complete_active_targets']==pr['complete_target_tokens']
            # Independent first-run admission must have the actual guarded scope.
            assert a['max_steps_this_run']==1 and a.get('full_first_qualification') and a['full_first_qualification']['reference_log_sha']=='f97790ab42e5a0f00573903f12601d2c57ea9ae6e60cc23cdfe9d15017dce961'
            cp_validate(path.parent/'checkpoint_0001',a['arm'])
        rows=list(map(json.loads,path.read_text('utf8').splitlines()))
        assert [r['step'] for r in rows]==list(range(start+1,start+1+len(rows)))
        if upto is not None:
            assert start<upto<=start+len(rows)
            rows=[r for r in rows if r['step']<=upto]
        for r in rows:
            name=order[r['step']-1];pr=plan['_actual_dag_tokens'][a['arm']][name]
            assert r['target']==name and r['source']==pr['actual_source'] and r['actual_source_sha']==pr['actual_source_sha'] and r['actual_dag_collator_receipt_sha']==collator_sha
            assert r['input_tokens']==pr['total_tokens'] and r['complete_target_tokens']==pr['complete_target_tokens'] and r['actual_target_token_ids_sha']==pr['actual_target_token_ids_sha'] and r['actual_image_grid_thw']==pr['actual_image_grid_thw']
            assert r['actual_loss_mode']=='stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks'
            assert math.isfinite(r['peak_allocated_MiB']) and math.isfinite(r['peak_reserved_MiB']) and 0<r['peak_allocated_MiB']<=r['peak_reserved_MiB']<=a['budget_MiB']+1
            key=(str(path),r['step'])
            if key not in seen:
                history.append(dict(r,actual_source_arm=a['arm']));seen.add(key)
    anchor,aa=admission(anchor);assert aa['arm']=='matched_full' and sha(anchor)==FULL_ANCHOR_SHA
    assert sha(anchor.parent/'admission.json')==FULL_ADMISSION_SHA and sha(anchor.parent/'actual_complete_original_vs_bounded_GPU_CE_parity.json')==FULL_PARITY_SHA and sha(anchor.parent/'checkpoint_0001'/'receipt.json')==FULL_CP_SHA
    visit(anchor,1)
    for log in logs:visit(log)
    if resume:
        cp,c=cp_validate(resume,arm);visit(cp.parent/'actual_steps.jsonl',c['steps_completed'])
    assert history
    return history

def full_dynamic_estimate(row,history):
    # Empirical slopes are not upper bounds: original .8MiB/token plus the
    # measured full-minus-compact increment 406.29/3072 MiB per visual patch.
    # Reserved allocator peaks are used, and a conservative nearest reference
    # envelope adds BOTH positive increments (may double count). One cannot
    # extrapolate a compact peak, waive allocator cap, or certify quality.
    grid=lambda r:sum(t*h*w for t,h,w in r['actual_image_grid_thw'])
    n=row['total_tokens'];v=grid(row)
    def near(r):return .8*abs(n-r['input_tokens'])+(406.29/3072)*abs(v-grid(r))
    closest=sorted(history,key=near)[:min(3,len(history))]
    required=max(r['peak_reserved_MiB']+.8*max(0,n-r['input_tokens'])+(406.29/3072)*max(0,v-grid(r)) for r in closest)+128+640
    return required,len(closest)

def compact_peers(specs,plan,plan_sha,collator_sha):
    import math
    paths={sha(Path(x).resolve()):Path(x).resolve() for x in specs}
    assert set(paths)=={'f97790ab42e5a0f00573903f12601d2c57ea9ae6e60cc23cdfe9d15017dce961','742cc1aab7bab87ac243b3f3e7d755b56fbab18a90aef5a303af9b343fd1893d'}
    first=paths['f97790ab42e5a0f00573903f12601d2c57ea9ae6e60cc23cdfe9d15017dce961']
    rest=paths['742cc1aab7bab87ac243b3f3e7d755b56fbab18a90aef5a303af9b343fd1893d']
    assert sha(first.parent/'checkpoint_0001'/'receipt.json')=='c58f3710b1e9399dada22e69c2e0bbb9cc6cbc693abcb2d59157e272c83e6709'
    assert sha(first.parent/'actual_complete_original_vs_bounded_GPU_CE_parity.json')=='7445402672ea5206f4cc72c0fa61da614e54b0f558caa21d23e1a5c72298a47f'
    assert sha(rest.parent/'admission.json')=='999ce42b89c557da44d19a7a4513faac5b9005c19d0ff631d63c82e5566fa8e5'
    assert sha(rest.parent/'checkpoint_0052'/'receipt.json')=='e37704cf33e1a3d5876d76acd423030bc1711341a2f8883477439316f0c9222a'
    assert sha(rest.parent/'actual_dag_completed_arm_receipt.json')=='de9837d7cfef81d45c1b5afbaf040b9f91aaf33097b6de63e594d4f1d5d726c7'
    assert Path(load(rest.parent/'admission.json')['resume_checkpoint']).resolve()==first.parent/'checkpoint_0001'
    peers={};order=plan['exact_optimizer_order']
    for path,expected in ((first,[1]),(rest,list(range(2,53)))):
        assert path.is_relative_to(BASE.resolve()) and (path.parent/'run_complete.json').is_file()
        a=load(path.parent/'admission.json');assert a['arm']=='matched_compact' and a['model_sha']==WEIGHT_SHA and a['plan_sha']==plan_sha and a['actual_dag_collator_receipt_sha']==collator_sha
        rows=list(map(json.loads,path.read_text('utf8').splitlines()));assert [r['step'] for r in rows]==expected
        for r in rows:
            name=order[r['step']-1];pr=plan['_actual_dag_tokens']['matched_compact'][name]
            assert r['target']==name and r['source']==pr['actual_source'] and r['actual_source_sha']==pr['actual_source_sha'] and r['actual_target_token_ids_sha']==pr['actual_target_token_ids_sha'] and r['actual_dag_collator_receipt_sha']==collator_sha
            assert r['input_tokens']==pr['total_tokens'] and r['complete_target_tokens']==pr['complete_target_tokens'] and r['actual_image_grid_thw']==pr['actual_image_grid_thw'] and r['actual_loss_mode']=='stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks'
            assert math.isfinite(r['peak_reserved_MiB']) and 0<r['peak_allocated_MiB']<=r['peak_reserved_MiB']<=a['budget_MiB']+1
            peers[name]=r
    assert set(peers)==set(order)
    return peers

def paired_estimate(name,row,history,peers,lower=False):
    grid=lambda r:sum(t*h*w for t,h,w in r['actual_image_grid_thw'])
    c=peers[name];dn=row['total_tokens']-c['input_tokens'];dg=grid(row)-grid(c)
    result=[]
    # All measured same-target differences. Context/patch extrapolation
    # only on positive extra-view difference; no double 128MiB.
    for r in history:
        q=peers[r['target']]
        extra=.8*max(0,dn-(r['input_tokens']-q['input_tokens']))+(406.29/3072)*max(0,dg-(grid(r)-grid(q)))
        a=c['peak_allocated_MiB']+max(0,r['peak_allocated_MiB']-q['peak_allocated_MiB'])+128+extra
        b=c['peak_reserved_MiB']+max(0,r['peak_reserved_MiB']-q['peak_reserved_MiB'])+extra
        result.append((.8*abs(dn-(r['input_tokens']-q['input_tokens']))+(406.29/3072)*abs(dg-(grid(r)-grid(q))),max(a,b)))
    if lower:
        # This is an empirically plausible floor for a single protected
        # qualification, not a certified upper or theoretical lower bound.
        nearest=sorted(result,key=lambda x:x[0])[:min(3,len(result))]
        return min(x[1] for x in nearest)+640,len(nearest)
    nearest=sorted(result,key=lambda x:x[0])[:min(5,len(result))]
    return max(x[1] for x in nearest)+640,len(nearest)

def marker_for(plan_sha,arm,name):
    return BASE/'actual_full_resource_attempt_registry'/plan_sha/arm/(hashlib.sha256(name.encode()).hexdigest()+'.json')

def measured_minimum_full_resource(history):
    # A real prior full execution (including its allocator reserve), not
    # the unverified estimate for the next target. This is an admission
    # floor for a single protected attempt, not a prediction of success.
    assert history
    return min(max(r['peak_reserved_MiB'],r['peak_allocated_MiB']+128) for r in history)+640

def can_probe(name,arm,plan_sha,history,effective,host,actual_free,allowed):
    return (allowed and not any(r['target']==name and r.get('actual_source_arm',arm)==arm for r in history) and not marker_for(plan_sha,arm,name).exists() and host>=4200 and actual_free>=768 and effective>=measured_minimum_full_resource(history))

def quiet_gpu():
    readings=[]
    for i in range(3):
        if i:time.sleep(2.5)
        readings.append(gpu())
    return readings,all(q[0]<92 and q[2]>=768 for q in readings[1:])

def worker(out):
    adm=load(out/'admission.json');planpath=Path(adm['plan']);assert sha(planpath)==adm['plan_sha'];plan,root=read_plan(planpath,adm.get('actual_dag_collator_receipt'),adm.get('actual_dag_collator_receipt_sha'))
    model_dir,deps,_=verified();sys.path.insert(0,str(deps))
    dag=plan['status']==DAG_STATUS
    counted=dag or plan['status']=='FROZEN_MATCHED_VS_SWAPPED_COUNTED_IR52_PILOT'
    source_image_root=Path(plan['_actual_dag_compact_image_root']).resolve() if dag else (Path(plan['actual_source_image_root']).resolve() if counted else root)
    def expected_row(name,arm):
        return plan['_actual_dag_tokens'][arm][name] if dag else plan['samples'][name]['tokens' if arm=='matched' else 'actual_swapped_tokens']
    if counted:from official_gpu_frozen_head_ce import actual_full_model_parity,loss_from_actual_hidden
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
    if counted:
        from peft_final_bf16_prepare import prepare_exact_final_bf16
        base,prep_receipt=prepare_exact_final_bf16(base);dump(out/'actual_exact_final_BF16_peft_preparation_receipt.json',prep_receipt);print('ACTUAL_FINAL_BF16_PREP',json.dumps(prep_receipt),flush=True)
    else:base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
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
    initial=param_sha()
    if counted:assert initial=='b22e44ecbabe0bd715e301c8aa375e5c1d8cf6387210f1e3155bfec3cfd5c98f','same original frozen pilot LoRA initial weights must match'
    optimizer=torch.optim.AdamW([p for _,p in params],lr=plan['learning_rate'],weight_decay=0.)
    start_index=0
    if adm.get('resume_checkpoint'):
        cp=Path(adm['resume_checkpoint']).resolve();assert cp.is_relative_to(BASE.resolve());c=load(cp/'receipt.json')
        assert c['plan_sha']==adm['plan_sha'] and c['arm']==adm['arm'] and c['initial_parameter_sha']==initial
        if dag:assert c['actual_dag_collator_receipt_sha']==adm['actual_dag_collator_receipt_sha']
        for f in c['files']:assert sha(cp/f['name'])==f['sha256']
        set_peft_model_state_dict(model,load_file(str(cp/'adapter_model.safetensors')),adapter_name='default');assert param_sha()==c['parameter_sha']
        state=torch.load(cp/'optimizer_rng.pt',map_location='cpu',weights_only=True);optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state(state['rng_cuda'])
        start_index=c['steps_completed'];assert 0<start_index<len(plan['exact_optimizer_order'])
    model.train();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t0=time.monotonic();last=start_index
    print('ACTUAL_PILOT_READY',adm['arm'],start_index,initial,flush=True)
    row_by_name=plan['samples']
    actual_peak_history=[]
    dynamic_full=adm.get('full_dynamic_anchor')
    peer_specs=adm.get('compact_peer_logs',[])
    peers=compact_peers(peer_specs,plan,adm['plan_sha'],adm['actual_dag_collator_receipt_sha']) if peer_specs else None
    if dynamic_full:
        assert dag and dag_mode(adm['arm'])=='full' and adm['resume_checkpoint']
        actual_peak_history=full_resource_history(dynamic_full,adm['resource_reference_logs'],adm['resume_checkpoint'],plan,adm['arm'],adm['plan_sha'],adm['actual_dag_collator_receipt_sha'])
        dump(out/'actual_full_dynamic_resource_receipt.json',{'anchor_path':dynamic_full,'actual_anchor_sha':sha(Path(dynamic_full)),'actual_measured_records':len(actual_peak_history),'actual_logs':[{'path':f,'sha256':sha(Path(f))} for f in adm['resource_reference_logs']],'scope':'Measured same full mode reference only; dynamic context+grid estimate, not guarantee or quality decision.'})
    if adm.get('resource_reference_logs') and not dynamic_full:
        assert counted
        # Same fixed architecture/optimizer/head and already measured real
        # original sources, only execution resource data. No loss, quality
        # score or candidate outcome enters the training model or data.
        for f in adm['resource_reference_logs']:
            fp=Path(f).resolve();assert fp.is_relative_to(BASE.resolve()) and fp.name=='actual_steps.jsonl'
            ra=load(fp.parent/'admission.json');assert ra['plan_sha']==adm['plan_sha'] and ra['arm'] in (DAG_ARMS if dag else ('matched','swapped'))
            if dag:assert ra['actual_dag_collator_receipt_sha']==adm['actual_dag_collator_receipt_sha'] and dag_mode(ra['arm'])==dag_mode(adm['arm']), 'Do not extrapolate compact vision memory to full-image arm'
            for line in fp.read_text('utf8').splitlines():
                rr=json.loads(line);nm=plan['exact_optimizer_order'][rr['step']-1];pr=expected_row(nm,ra['arm'])
                assert rr['target']==nm and rr['input_tokens']==pr['total_tokens'] and rr['actual_target_token_ids_sha']==pr['actual_target_token_ids_sha'] and rr['actual_loss_mode']=='stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks'
                resource_row={'input_tokens':rr['input_tokens'],'peak_allocated_MiB':rr['peak_allocated_MiB']}
                if dag:
                    assert rr['actual_image_grid_thw']==pr['actual_image_grid_thw'] and rr['source']==pr['actual_source'] and rr['actual_source_sha']==pr['actual_source_sha']
                    resource_row['actual_image_grid_thw']=rr['actual_image_grid_thw']
                actual_peak_history.append(resource_row)
        dump(out/'actual_resource_reference_receipt.json',{'logs':[{'path':f,'sha256':sha(Path(f))} for f in adm['resource_reference_logs']],'actual_measured_records':len(actual_peak_history),'scope':'Only actual context length and measured original same-model GPU peak for execution admission. No training/output/evaluation change.'})
    if counted and adm.get('resume_checkpoint') and not dynamic_full:
        prior=Path(adm['resume_checkpoint']).resolve().parent/'actual_steps.jsonl'
        for line in prior.read_text('utf8').splitlines():
            rr=json.loads(line)
            if rr['step']<=start_index:
                nm=plan['exact_optimizer_order'][rr['step']-1];pr=expected_row(nm,adm['arm'])
                assert rr['target']==nm and rr['input_tokens']==pr['total_tokens'] and rr['actual_target_token_ids_sha']==pr['actual_target_token_ids_sha']
                if dag:assert rr['actual_image_grid_thw']==pr['actual_image_grid_thw'] and rr['source']==pr['actual_source'] and rr['actual_source_sha']==pr['actual_source_sha']
                actual_peak_history.append(rr)
    def measured_required_gpu(name):
        # Physical resource estimate, NEVER a quality gate. Original 4300
        # uniform requirement was overly restrictive after validated bounded
        # GPU head. Use only actual peak allocations from valid completed
        # same-arm full native records and actual official next input length.
        # Keep 640MiB user margin +128MiB actual allocator variation guard.
        # The extra full native observations have never established an actual GPU peak.
        # 5100 MiB first-full/reference-grid fallback is an admission estimate, not measured success.
        if peers is not None:return paired_estimate(name,expected_row(name,adm['arm']),actual_peak_history,peers)
        if dynamic_full:return full_dynamic_estimate(expected_row(name,adm['arm']),actual_peak_history)
        if not counted or not actual_peak_history:return (5100.0 if dag and dag_mode(adm['arm'])=='full' else 4300.0),0
        rr=expected_row(name,adm['arm']);n=rr['total_tokens']
        upper=[r['input_tokens'] for r in actual_peak_history if r['input_tokens']>=n]
        nearest=min(upper) if upper else max(r['input_tokens'] for r in actual_peak_history)
        bound=max(n+128,nearest) if upper else nearest
        comparable=[r for r in actual_peak_history if r['input_tokens']<=bound];assert comparable
        peak=max(r['peak_allocated_MiB'] for r in comparable)
        if not upper:peak+=max(0,n-nearest)*.8
        required=max(3500.,peak+128+640)
        if dag and dag_mode(adm['arm'])=='full':
            # Do not use a measured smaller visual grid as proof of larger-grid admission.
            def visual_grid_volume(gr):return sum(t*h*w for t,h,w in gr)
            next_grid=visual_grid_volume(rr['actual_image_grid_thw'])
            if not any(visual_grid_volume(r['actual_image_grid_thw'])>=next_grid and r['input_tokens']>=n for r in actual_peak_history):required=max(required,5100.0)
        return required,len(comparable)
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
        r={'plan_sha':adm['plan_sha'],'arm':adm['arm'],'steps_completed':completed,'initial_parameter_sha':initial,'parameter_sha':param_sha(),'files':files,'reason':reason}
        if dag:r['actual_dag_collator_receipt_sha']=adm['actual_dag_collator_receipt_sha']
        dump(cp/'receipt.json',r);last=completed
        print('ACTUAL_PILOT_CHECKPOINT',completed,r['parameter_sha'],flush=True)
    total=len(plan['exact_optimizer_order']);completed=start_index
    run_limit=adm.get('max_steps_this_run');assert run_limit is None or (dag and type(run_limit)==int and run_limit>=1)
    stop_after=total if run_limit is None else min(total,start_index+run_limit)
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
        name=plan['exact_optimizer_order'][i];source=dag_source_for(plan,adm['arm'],name) if dag else (name if adm['arm']=='matched' else plan['source_swaps'][name])
        required_gpu,history_n=measured_required_gpu(name)
        risky=None
        if peers is not None and marker_for(adm['plan_sha'],adm['arm'],name).exists():
            checkpoint(completed,'prior exact unmeasured resource attempt exists; no automatic repeat')
            dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'prior resource attempt marker; inspect evidence, no repeated target','actual_next_target':name,'attempt_marker':str(marker_for(adm['plan_sha'],adm['arm'],name))});return
        quiet=True;readings=None;probe_floor=None
        if peers is not None and (q[2]<768 or q[2]+own_reserved<required_gpu):
            # Do not use a stale own-compute NVML utilization to deny work.
            # Only pressure/uncertain steps need the idle resample, not normal batches.
            torch.cuda.synchronize();torch.cuda.empty_cache()
            readings,quiet=quiet_gpu();q=readings[-1];ram=psutil.virtual_memory().available/2**20;own_reserved=torch.cuda.memory_reserved()/2**20
            probe_floor,_=paired_estimate(name,expected_row(name,adm['arm']),actual_peak_history,peers,lower=True)
            if quiet and q[2]+own_reserved<required_gpu and can_probe(name,adm['arm'],adm['plan_sha'],actual_peak_history,q[2]+own_reserved,ram,q[2],adm.get('allow_unmeasured_resource_qualification')):
                checkpoint(completed,'before exact unmeasured resource qualification')
                cp=out/f'checkpoint_{completed:04d}' if (out/f'checkpoint_{completed:04d}'/'receipt.json').exists() else Path(adm['resume_checkpoint'])
                assert load(cp/'receipt.json')['steps_completed']==completed
                path=marker_for(adm['plan_sha'],adm['arm'],name);path.parent.mkdir(parents=True,exist_ok=True)
                risky={'status':'ACTUAL_UNMEASURED_RESOURCE_ATTEMPT_STARTED','arm':adm['arm'],'target':name,'step':i+1,'actual_source':source,'plan_sha':adm['plan_sha'],'collator_sha':adm['actual_dag_collator_receipt_sha'],'actual_checkpoint':str(cp),'checkpoint_receipt_sha':sha(cp/'receipt.json'),'estimated_free_required_MiB':required_gpu,'estimated_protected_probe_floor_MiB':probe_floor,'actual_prior_minimum_full_resource_MiB':measured_minimum_full_resource(actual_peak_history),'gpu_observations':readings,'actual_effective_GPU_MiB':q[2]+own_reserved,'allocator_cap_MiB':adm['budget_MiB'],'out':str(out),'attempt_marker':str(path)}
                with path.open('x',encoding='utf8') as f:f.write(json.dumps(risky))
                dump(out/'actual_resource_attempt_pending.json',risky)
        if not quiet or q[2]<768 or ram<2200 or (q[2]+own_reserved<required_gpu and risky is None):
            checkpoint(completed,'actual user resource pressure before new step');dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'actual current memory headroom','gpu':q,'host_MiB':ram,'actual_next_target':name,'actual_own_reserved_MiB':own_reserved,'estimated_next_effective_GPU_required_MiB':required_gpu,'estimated_protected_probe_floor_MiB':probe_floor,'actual_gpu_resample':readings,'actual_gpu_quiet':quiet,'actual_comparable_measured_records':history_n});return
        if peers is not None:
            dump(out/'actual_full_current_step.json',{'target':name,'arm':adm['arm'],'step':i+1,'plan_sha':adm['plan_sha'],'source':source,'out':str(out)})
        if dag:
            completion=get_dag_target(root,plan,name);src=get_dag_source(root,plan,source,adm['arm'])
        else:
            tar=get(name);src=get(source);completion=tar['completion']
        imgs=[]
        for im in src['images']:
            ip=Path(im['path']).resolve();allowed=ip.is_relative_to(root/source/'native') if dag and 'raw_RGB_sha256' in im else ip.is_relative_to(source_image_root);assert allowed and sha(ip)==im['sha256']
            with Image.open(ip) as img:
                if dag and 'raw_RGB_sha256' in im:assert img.mode=='RGB' and img.size==(512,512) and hashlib.sha256(img.tobytes()).hexdigest()==im['raw_RGB_sha256']
                imgs.append(img.copy())
        batch=collator([{'images':imgs,'prompt':src['prompt'],'completion':completion}])
        ll=batch.pop('labels');keep=int((ll[0]!=-100).sum().item())+1;first=int((ll[0]!=-100).nonzero()[0].item());assert first>=1 and bool((ll[0,first:]!=-100).all())
        assert keep-1==(expected_row(name,adm['arm'])['complete_target_tokens'] if dag else row_by_name[name]['tokens']['complete_target_tokens'])
        assert proc.tokenizer.decode(ll[0,first:].tolist(),skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()==completion[0]['content'][0]['text'].strip()
        labels=ll[:,-keep:].contiguous();assert labels.shape==(1,keep)
        token_ids_sha=hashlib.sha256(json.dumps(ll[0,first:].tolist(),separators=(',',':')).encode()).hexdigest() if dag else hashlib.sha256(ll[0,first:].contiguous().numpy().tobytes()).hexdigest()
        if counted:
            rr=expected_row(name,adm['arm'])
            assert token_ids_sha==rr['actual_target_token_ids_sha'] and batch['input_ids'].shape[-1]==rr['total_tokens'] and source==rr['actual_source']
            if dag:
                assert len(imgs)==rr['actual_image_count'] and [list(im.size) for im in imgs]==rr['actual_image_dimensions'] and batch['image_grid_thw'].tolist()==rr['actual_image_grid_thw']
                assert ll[0,first:].tolist()==proc.tokenizer.encode(completion[0]['content'][0]['text']+'<|im_end|>\n',add_special_tokens=False)
        # Exact official CE on host may need BF16 logits plus FP32 loss/log-
        # softmax and gradient matrices. Reserve a conservative 14 bytes per
        # actual kept vocabulary element and 1536 MiB user/other process margin.
        # This is an admission estimate, not a measured peak; never truncate.
        chunked=i>=4 and not counted
        if chunked and torch.get_num_threads()!=2:torch.set_num_threads(2)
        vocab=base.config.text_config.vocab_size
        # BF16 full logits + gradient + possible additional BF16 buffer; at
        # most one original official 256-row FP32 CE working fragment.
        host_ce_estimate_MiB=(keep*vocab*6+min(keep,chunk_size)*vocab*14)/2**20 if chunked else keep*vocab*14/2**20
        if counted and i>0:host_ce_estimate_MiB=0 # no host vocab tensors after actual complete parity
        current_host=psutil.virtual_memory().available/2**20
        if current_host<host_ce_estimate_MiB+1536:
            checkpoint(completed,'actual host memory before complete next source label')
            dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'insufficient measured host spare for entire original CE next label','next_target':name,'actual_next_target_tokens':keep-1,'estimated_host_CE_temporary_MiB':host_ce_estimate_MiB,'actual_host_available_MiB':current_host});return
        batch={k:v.to('cuda:0') if hasattr(v,'to') else v for k,v in batch.items()};total_tokens=batch['input_ids'].shape[-1]
        optimizer.zero_grad(set_to_none=True);st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        if counted:
            # Compare the original actual FULL first source/target training
            # record including all adapter gradients, not random tensors.
            # Alternate loss's computed gradient is the planned first step;
            # stock reference never updates optimizer or weights.
            if i==0:
                loss,parity=actual_full_model_parity(base,model,batch,labels,keep,params,optimizer,torch)
                parity.update({'actual_target':name,'actual_source':source,'actual_complete_target_ids_sha':token_ids_sha})
                dump(out/'actual_complete_original_vs_bounded_GPU_CE_parity.json',parity);print('ACTUAL_FULL_ORIGINAL_GPU_HEAD_PARITY',json.dumps(parity),flush=True)
                assert parity['technical_numerical_parity_supported'], 'actual full gradient parity not supported; no optimizer update'
            else:
                loss,_headinfo=loss_from_actual_hidden(base,model,batch,labels,keep,torch)
                assert loss.requires_grad and torch.isfinite(loss).item();loss.backward()
            assert base.lm_head.weight.grad is None;value=float(loss.detach())
        else:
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
        row={'step':completed,'target':name,'source':source,'input_tokens':total_tokens,'complete_target_tokens':keep-1,'actual_target_token_ids_sha':token_ids_sha,'actual_loss_mode':'stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks' if counted else ('stock_HF_CPU_CE_checkpointed_256_token_chunks' if chunked else 'stock_HF_CPU_CE_full'),'estimated_host_CE_temporary_MiB':host_ce_estimate_MiB,'actual_host_available_before_MiB':current_host,'actual_torch_host_threads':torch.get_num_threads(),'estimated_next_effective_GPU_required_MiB':required_gpu,'actual_required_estimate_measured_history_count':history_n,'actual_effective_GPU_before_MiB':q[2]+own_reserved,'loss':value,'nonzero_gradient_tensors':nnonzero,'gradient_norm':norm,'step_elapsed_s':time.monotonic()-st,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20}
        if dag:row.update(actual_source_sha=rr['actual_source_sha'],actual_image_grid_thw=rr['actual_image_grid_thw'],actual_image_count=rr['actual_image_count'],actual_dag_collator_receipt_sha=adm['actual_dag_collator_receipt_sha'])
        with (out/'actual_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True);del batch,ll,labels,loss,grads;optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        if peers is not None:(out/'actual_full_current_step.json').unlink()
        if counted:actual_peak_history.append(dict(row,actual_source_arm=adm['arm']))
        if risky is not None:
            checkpoint(completed,'actual successful resource qualification; preserve exact optimizer state')
            dump(out/f'actual_resource_probe_{completed:04d}_success.json',dict(risky,status='ACTUAL_COMPLETE_RESOURCE_STEP',actual_row=row));(out/'actual_resource_attempt_pending.json').unlink()
        if completed%13==0 or completed==total:checkpoint(completed,'fixed progress checkpoint')
        if completed==stop_after and completed<total:
            checkpoint(completed,'explicit bounded DAG arm actual qualification');dump(out/'paused.json',{'actual_completed_steps':completed,'reason':'explicit max steps this run, genuine completed optimizer updates and actual resource qualification preserved'});return
    final=param_sha();assert completed==total and final!=initial
    if dag:dump(out/'actual_dag_completed_arm_receipt.json',{'status':'ACTUAL_COMPLETE_FROZEN_DAG52_ARM','arm':adm['arm'],'actual_steps_completed':total,'actual_plan_sha':adm['plan_sha'],'actual_dag_collator_receipt_sha':adm['actual_dag_collator_receipt_sha'],'actual_initial_parameter_sha':initial,'actual_final_parameter_sha':final,'scope':'Same52 DAG teacher-forced complete targets, actual source mapping, original counted official training chain unchanged. No blind/visual/product claims.'})
    dump(out/'actual_pilot_training_receipt.json',{'status':'ACTUAL_COMPLETE_ONE_EPOCH_FULL_SOURCE_PROGRAM_ADAPTATION','arm':adm['arm'],'actual_steps_completed':total,'actual_start_step':start_index,'actual_initial_parameter_sha':initial,'actual_final_parameter_sha':final,'elapsed_s_this_process':time.monotonic()-t0,'final_checkpoint':str(out/f'checkpoint_{total:04d}'),'actual_plan_sha':adm['plan_sha'],'scope':('Offline sender counted canonical IR pilot, original full shifted HF CE in original frozen head GPU chunks after actual first full model numerical parity. No truncation, visual or product claim.' if counted else 'Offline sender pilot, no visual evaluation/scene savings or product weights. Original full-code official CE: steps1-4 original full host loss; step5+ identical denominator and shifted targets via original 256-token CE plus official checkpoint. No truncation.')})

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--arm',choices=('matched','swapped')+DAG_ARMS,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume-checkpoint',type=Path);p.add_argument('--resource-reference-log',type=Path,action='append',default=[]);p.add_argument('--dag-collator-receipt',type=Path);p.add_argument('--dag-collator-sha');p.add_argument('--max-steps-this-run',type=int);p.add_argument('--full-dynamic-anchor',type=Path);p.add_argument('--compact-peer-log',type=Path,action='append',default=[]);p.add_argument('--allow-unmeasured-resource-qualification',action='store_true');a=p.parse_args()
    out=a.out.resolve();assert out.is_relative_to(BASE.resolve()) and not out.exists();plan,root=read_plan(a.plan.resolve(),a.dag_collator_receipt,a.dag_collator_sha);dag=plan['status']==DAG_STATUS;assert a.arm in (DAG_ARMS if dag else ('matched','swapped'));assert a.max_steps_this_run is None or (dag and a.max_steps_this_run>=1);verified(False)
    with gpu_lock('oegproc-qwen2b-balanced-real-pilot',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;counted=dag or plan['status']=='FROZEN_MATCHED_VS_SWAPPED_COUNTED_IR52_PILOT'
        initial_gpu_admission=5100 if dag and dag_mode(a.arm)=='full' else (4300 if counted else 5100)
        assert not a.compact_peer_log or a.full_dynamic_anchor is not None
        assert not a.allow_unmeasured_resource_qualification or a.compact_peer_log
        if a.full_dynamic_anchor is not None:
            assert dag and dag_mode(a.arm)=='full' and a.resume_checkpoint is not None
            h=full_resource_history(a.full_dynamic_anchor,a.resource_reference_log,a.resume_checkpoint,plan,a.arm,sha(a.plan.resolve()),a.dag_collator_sha)
            step=load(a.resume_checkpoint/'receipt.json')['steps_completed'];assert 1<=step<52
            next_row=plan['_actual_dag_tokens'][a.arm][plan['exact_optimizer_order'][step]]
            name=plan['exact_optimizer_order'][step]
            peers=compact_peers(a.compact_peer_log,plan,sha(a.plan.resolve()),a.dag_collator_sha) if a.compact_peer_log else None
            initial_gpu_admission,_=paired_estimate(name,next_row,h,peers) if peers else full_dynamic_estimate(next_row,h)
            # NVML can still report our own previous process's utilization.
            if before[0]>=92 or before[2]<initial_gpu_admission:
                readings,quiet=quiet_gpu();before=readings[-1];ram=psutil.virtual_memory().available/2**20
                assert quiet,'persistent GPU utilization or actual free-memory pressure after idle resample'
                if peers and before[2]<initial_gpu_admission:
                    floor,_=paired_estimate(name,next_row,h,peers,lower=True)
                    if can_probe(name,a.arm,sha(a.plan.resolve()),h,before[2],ram,before[2],a.allow_unmeasured_resource_qualification):
                        initial_gpu_admission=measured_minimum_full_resource(h)
        assert before[2]>=initial_gpu_admission and before[0]<92 and ram>=(4200 if counted else 6800),'actual current spare GPU/host memory insufficient'
        out.mkdir();dump(out/'admission.json',{'plan':str(a.plan.resolve()),'plan_sha':sha(a.plan.resolve()),'arm':a.arm,'gpu_before':before,'host_before_MiB':ram,'budget_MiB':before[2]-640,'model_sha':WEIGHT_SHA,'resume_checkpoint':str(a.resume_checkpoint.resolve()) if a.resume_checkpoint else None,'resource_reference_logs':[str(p.resolve()) for p in a.resource_reference_log],'actual_dag_collator_receipt':str(a.dag_collator_receipt.resolve()) if dag else None,'actual_dag_collator_receipt_sha':a.dag_collator_sha if dag else None,'initial_GPU_admission_estimate_MiB':initial_gpu_admission,'max_steps_this_run':a.max_steps_this_run,'full_dynamic_anchor':str(a.full_dynamic_anchor.resolve()) if a.full_dynamic_anchor else None,'compact_peer_logs':[str(x.resolve()) for x in a.compact_peer_log],'allow_unmeasured_resource_qualification':a.allow_unmeasured_resource_qualification})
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
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        out=Path(sys.argv[2])
        try:worker(out)
        except BaseException as e:
            pending=out/'actual_resource_attempt_pending.json'
            if pending.is_file():
                import torch
                dump(out/'actual_resource_attempt_failed.json',dict(load(pending),status='ACTUAL_QUALIFICATION_OOM' if isinstance(e,torch.cuda.OutOfMemoryError) else 'ACTUAL_QUALIFICATION_WORKER_FAILURE',error_type=type(e).__name__,error=str(e)))
            elif (out/'actual_full_current_step.json').is_file():
                import torch
                if isinstance(e,torch.cuda.OutOfMemoryError):
                    r=load(out/'actual_full_current_step.json');path=marker_for(r['plan_sha'],r['arm'],r['target']);path.parent.mkdir(parents=True,exist_ok=True)
                    r.update(status='ACTUAL_UNEXPECTED_FULL_OOM_NO_AUTOMATIC_REPEAT',error_type=type(e).__name__,error=str(e))
                    if not path.exists():
                        with path.open('x',encoding='utf8') as f:f.write(json.dumps(r))
                    dump(out/'actual_resource_attempt_failed.json',r)
            raise
    else:main()
