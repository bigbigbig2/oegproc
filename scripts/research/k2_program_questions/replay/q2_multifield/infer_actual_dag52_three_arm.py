"""Actual source-only output-connected DAG staged three-arm blind inference.
No dataset/training access other than frozen plan and checkpoint receipts.
Official original Qwen NF4 base + PEFT switches, original XGrammar CPU-dispatch.
Primary independently frozen sources T11..T14; no source truth.
"""
import argparse,contextlib,hashlib,io,json,os,subprocess,sys,time,zipfile
from pathlib import Path
from dag_anonymous_source import INPUT_SHA,IDS,read_anonymous,h
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha
from qualify_qwen2b_qlora_one_step import WEIGHT_SHA,verified,load,dump
from dag52_training_input import DAG_PLAN_SHA,DAG_COLLATOR_SHA,verify_collator_metadata,DAG_ARMS
PLAN_SHA=DAG_PLAN_SHA
STAGE_ZIP_SHA='08ef8bdae2a88ce4101d6605451ca0488b4d201da6089ef381caaf5f8f4603f2'
STAGE_SRC_SHA='0b554b944fc32b937e3fcd3b923f5ea1ca8c1e9b69a4d8255caee348fef09906'
ACTUAL_MATCHER_SHA='5e532506decabe430b5c72194a31e1b700315d835c687d7ed80d586b15dc070d'
ACTUAL_GLOBAL_CONTROL_SHA='e72ccd12c6eb793ed976153cc24716b292f3c93a7a54c421e98a079a41d7e8e2'
INIT='b22e44ecbabe0bd715e301c8aa375e5c1d8cf6387210f1e3155bfec3cfd5c98f'
ARMS=DAG_ARMS
PAIRS=[f'{x}:{a}' for x in IDS for a in ARMS]
ALLPAIRS=PAIRS
def checked_plan(path,collator):
    assert sha(path)==PLAN_SHA and sha(collator)==DAG_COLLATOR_SHA
    plan=load(path);plan['_actual_dag_tokens']=verify_collator_metadata(plan,load(collator))
    return plan
def verify_sources(directory):
    directory=directory.resolve();assert directory.is_relative_to(BASE.resolve())
    for case in IDS:assert sha(directory/f'{case}_ANONYMOUS_dual_full_inputs_verified.zip')==INPUT_SHA[case]
def verify_stage(staged,matcher_path,matcher_sha,prefix_path,prefix_sha):
    assert staged.is_relative_to(BASE.resolve()) and sha(staged.parent/'OEGPROC_Output_Connected_DAG_Staged_HF_Prepared.zip')==STAGE_ZIP_SHA
    assert sha(staged/'output_connected/dag_staged_inference.py')==STAGE_SRC_SHA
    assert sha(matcher_path)==matcher_sha==ACTUAL_MATCHER_SHA and sha(prefix_path)==prefix_sha
    assert sha(matcher_path.parent/'actual_compact_global_controls_receipt.json')==ACTUAL_GLOBAL_CONTROL_SHA
    m=load(matcher_path);assert m['status']=='ACTUAL_OFFICIAL_CONNECTED_DAG_MATCHER'
    stages=[v for x in m['rows'] for v in x['stages']]
    assert len(m['rows'])==52 and len(stages)==928 and all(len(v['results'])==2 and all(y['accepted'] for y in v['results']) for v in stages)
    assert all('effective_compact_grammar_sha' in v for v in stages)
    assert m['negative_controls'] and all(not v['accepted'] for v in m['negative_controls'].values())
    # Prefix receipt is actual prior local source-only qualification; exact SHA
    # admitted explicitly as it is not available at source preparation.
    pr=load(prefix_path);assert pr['status']=='ACTUAL_DAG_TRAIN_ONLY_PREFIX_QUALIFICATION' and pr['plan_sha']==PLAN_SHA and pr['collator_sha']==DAG_COLLATOR_SHA and pr['stage_source_sha']==STAGE_SRC_SHA and len(pr['rows'])>=8 and set(v['mode'] for v in pr['rows'])=={'compact','full'} and all(v['actual_expanded_text_equal'] and v['image_identity_equal_first'] for v in pr['rows'])
def verify_cp(ck,arm,plan):
    ck=ck.resolve();assert ck.is_relative_to(BASE.resolve())
    r=load(ck/'receipt.json');out=load(ck.parent/'actual_pilot_training_receipt.json')
    dag_receipt=load(ck.parent/'actual_dag_completed_arm_receipt.json');assert dag_receipt['status']=='ACTUAL_COMPLETE_FROZEN_DAG52_ARM' and dag_receipt['actual_dag_collator_receipt_sha']==r['actual_dag_collator_receipt_sha']==DAG_COLLATOR_SHA and dag_receipt['actual_plan_sha']==PLAN_SHA and dag_receipt['arm']==arm and dag_receipt['actual_steps_completed']==52 and dag_receipt['actual_final_parameter_sha']==r['parameter_sha']
    assert r['plan_sha']==out['actual_plan_sha']==PLAN_SHA and r['arm']==out['arm']==arm and r['steps_completed']==out['actual_steps_completed']==52 and r['initial_parameter_sha']==out['actual_initial_parameter_sha']==INIT and r['parameter_sha']==out['actual_final_parameter_sha']
    assert all(sha(ck/f['name'])==f['sha256'] and (ck/f['name']).stat().st_size==f['bytes'] for f in r['files'])
    # Link every real resumed segment by actual saved checkpoint SHA, reject
    # duplicates, verify all exact official source/target tokens.
    runs=[];rows=[];p=ck.parent;limit=52
    while True:
        ad=load(p/'admission.json');assert ad['plan_sha']==PLAN_SHA and ad['arm']==arm and ad['actual_dag_collator_receipt_sha']==DAG_COLLATOR_SHA and p.is_relative_to(BASE.resolve())
        runs.append(str(p));rr=[json.loads(x) for x in (p/'actual_steps.jsonl').read_text('utf8').splitlines() if x];rows.extend(x for x in rr if x['step']<=limit)
        if not ad.get('resume_checkpoint'):break
        prev=Path(ad['resume_checkpoint']).resolve();c=load(prev/'receipt.json');assert c['plan_sha']==PLAN_SHA and c['arm']==arm and c['initial_parameter_sha']==INIT
        assert all(sha(prev/f['name'])==f['sha256'] for f in c['files'])
        limit=c['steps_completed'];p=prev.parent
    rows.sort(key=lambda x:x['step']);assert [x['step'] for x in rows]==list(range(1,53))
    for rr,name in zip(rows,plan['exact_optimizer_order']):
        exp=plan['_actual_dag_tokens'][arm][name];assert rr['actual_source_sha']==exp['actual_source_sha'] and rr['actual_image_grid_thw']==exp['actual_image_grid_thw'] and rr['actual_image_count']==exp['actual_image_count'] and rr['actual_dag_collator_receipt_sha']==DAG_COLLATOR_SHA;assert rr['target']==name and rr['source']==exp['actual_source'] and rr['actual_target_token_ids_sha']==exp['actual_target_token_ids_sha'] and rr['complete_target_tokens']==exp['complete_target_tokens'] and rr['input_tokens']==exp['total_tokens'] and rr['nonzero_gradient_tensors']>0 and rr['gradient_norm']>0
        assert rr['actual_loss_mode']=='stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks'
    assert sum(x['complete_target_tokens'] for x in rows)==46448 and sum(x['input_tokens'] for x in rows)==(103249 if arm=='matched_compact' else 147056)
    actual_verified={'actual_steps':len(rows),'actual_complete_targets':46448,'actual_total_inputs':sum(x['input_tokens'] for x in rows),'actual_training_runs':runs,'actual_rows_sha':h(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()),'actual_parameter_sha':r['parameter_sha']}
    return r,actual_verified
def worker(out):
    adm=load(out/'admission.json');planpath=Path(adm['plan']);verify_sources(Path(adm['source']))
    plan=checked_plan(planpath,Path(adm['collator']));cps={a:verify_cp(Path(adm['checkpoints'][a]),a,plan)[0] for a in ARMS}
    staged=Path(adm['staged']).resolve();depsroot=Path(adm['research_deps_root']).resolve();assert staged.is_relative_to(BASE.resolve()) and depsroot.is_relative_to(BASE.resolve());verify_stage(staged,Path(adm['matcher']),adm['matcher_sha'],Path(adm['prefix']),adm['prefix_sha'])
    model_dir,deps,_=verified();sys.path.insert(0,str(deps));sys.path.insert(0,str(depsroot/'xgrammar_deps'));sys.path.insert(0,str(depsroot/'xgrammar_tvmffi_016'))
    # Actual official v0.1.16 DLL imported in correct process-local directory.
    import ctypes
    dll=depsroot/'xgrammar_tvmffi_016/tvm_ffi/lib';dllhandle=os.add_dll_directory(str(dll));tvm=ctypes.WinDLL(str(dll/'tvm_ffi.dll'))
    sys.path.insert(0,str(staged/'output_connected'));assert sha(staged/'output_connected/dag_staged_inference.py')==STAGE_SRC_SHA
    import torch,xgrammar as xgr,importlib.metadata as md
    assert md.version('xgrammar')=='0.2.9' and md.version('apache-tvm-ffi')=='0.1.16'
    from dag_staged_inference import run_staged_source_only
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2);torch.manual_seed(plan['fixed_seed'])
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='13.0';props=torch.cuda.get_device_properties(0);assert (props.major,props.minor)==(12,0)
    torch.cuda.set_per_process_memory_fraction(min(.95,adm['budget_MiB']*2**20/props.total_memory),device=0)
    proc=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir),local_files_only=True,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(base,str(adm['checkpoints'][ARMS[0]]),adapter_name=ARMS[0],is_trainable=False)
    for arm in ARMS[1:]:model.load_adapter(str(adm['checkpoints'][arm]),adapter_name=arm,is_trainable=False)
    assert set(model.peft_config)==set(ARMS)
    # Original trainer hashes name + contiguous FP32 values under adapter 'default'.
    # Normalize *only* this PEFT namespace for the three independently loaded adapters.
    for a in ARMS:
        hh=hashlib.sha256();num=0
        for n,p in model.named_parameters():
            if f'.{a}.' in n and 'lora_' in n:
                canonical=n.replace(f'.{a}.','.default.');hh.update(canonical.encode());hh.update(p.detach().cpu().float().contiguous().numpy().tobytes());num+=p.numel()
        assert num==8716288 and hh.hexdigest()==cps[a]['parameter_sha'],'actual active adapter storage differs from trained receipt'
    model.eval();model.requires_grad_(False);base.config.use_cache=True;base.config.text_config.use_cache=True
    layers=[x for x in model.modules() if isinstance(x,LoraLayer)];assert len(layers)==196
    dump(out/'actual_model_loaded.json',{'model_weight_sha':WEIGHT_SHA,'actual_adapters':{a:cps[a]['parameter_sha'] for a in ARMS},'initial_parameter_sha':INIT,'actual_model_allocated_MiB':torch.cuda.memory_allocated()/2**20,'schema_is_research_only':True})
    results=[]
    full_identity_by_case={};active=None;imgs=None
    for pair in adm['pairs']:
        case,arm=pair.split(':');assert pair in ALLPAIRS
        q=gpu();ram=psutil.virtual_memory().available/2**20
        if q[2]<768 or ram<1800:dump(out/'paused.json',{'actual_unstarted_pair':pair,'gpu':q,'host_MiB':ram});return
        mode='compact' if arm=='matched_compact' else 'full'
        key=(case,mode)
        if key!=active:
            with zipfile.ZipFile(Path(adm['source'])/f'{case}_ANONYMOUS_dual_full_inputs_verified.zip') as z:
                prompt,imbytes,obs,src_receipt=read_anonymous(z,case,mode)
            imgs=[]
            for b in imbytes:
                with Image.open(io.BytesIO(b)) as im:assert im.mode=='RGB';imgs.append(im.copy())
            text=proc.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True);inp=proc(text=[text],images=imgs,return_tensors='pt',add_special_tokens=False)
            input_sha=h(json.dumps(inp['input_ids'][0].tolist(),ensure_ascii=False,separators=(',',':')).encode());pixel_sha=h(inp['pixel_values'].contiguous().view(torch.uint8).numpy().tobytes());del inp;active=key
        if mode=='full':
            ident=(input_sha,pixel_sha,obs,tuple(h(x) for x in imbytes))
            assert case not in full_identity_by_case or full_identity_by_case[case]==ident
            full_identity_by_case[case]=ident
        d=out/arm/case
        model.set_adapter(arm);model.requires_grad_(False);assert model.active_adapter in (arm,[arm]);ctx=contextlib.nullcontext()
        with ctx:
            assert all(not x.disable_adapters and x.active_adapters==[arm] for x in layers)
            route={'lora_layers':len(layers),'all_lora_disabled':False,'active_adapters':[arm]}
            assert not any(p.requires_grad for p in model.parameters())
            context={'anonymous_id':case,'arm':arm,'source_mode':mode,'actual_adapter_route':route,'actual_adapter_parameter_sha':cps[arm]['parameter_sha'],'actual_model_weight_sha':WEIGHT_SHA,'actual_plan_sha':PLAN_SHA,'actual_source_archive_sha':INPUT_SHA[case],'source_observation_sha':obs,'actual_source_image_sha':[h(x) for x in imbytes],'actual_initial_input_token_ids_sha':input_sha,'actual_initial_pixel_values_sha':pixel_sha,'actual_source_receipt':src_receipt}
            def resources(stage,tokens):
                qq=gpu();return qq[2]>=640 and psutil.virtual_memory().available/2**20>=1800
            torch.cuda.empty_cache();result=run_staged_source_only(model,proc,prompt,imgs,d,arm_context=context,resource_check=resources,device='cuda:0')
        stage0=d/'count/actual_stage_input.json'
        if stage0.is_file():
            assert load(stage0)['actual_prefill_token_ids_sha']==input_sha
            mm=load(d/'count/actual_multimodal_input_identity.json')['actual_identity']['processor_input_tensor_identity']['pixel_values'];assert mm['sha256']==pixel_sha,'actual native processor pixel bytes differ'
        results.append({'pair':pair,'status':result['status'],'actual_total_generated_tokens':result['actual_total_generated_tokens'],'actual_completed_stage_count':result['actual_completed_stage_count'],'actual_packet_sha':result.get('actual_packet_sha'),'actual_packet_B':result.get('actual_packet_B'),'actual_receipt_sha':sha(d/'actual_staged_proposal_receipt.json')})
        dump(out/'actual_frozen_progress.json',{'actual_results':results,'scope':'Actual first graph decisions frozen immediately. No evaluator outcomes used.'});print('ACTUAL_STAGED_FIRST_DECISION',json.dumps(results[-1]),flush=True);torch.cuda.empty_cache()
        if result['status']=='PAUSED_RESOURCE':dump(out/'paused.json',{'actual_paused_pair':pair,'previous_results':len(results)});return
        # Engine/infrastructure exceptions before an actual returned token,
        # or explicit allocation failure, must NOT become scientific
        # evidence that the learned representation cannot be generated.
        if result['status']=='FAILED_CLOSED_EXCEPTION' and (not result['actual_total_generated_tokens'] or any(x in str(result['failure']).lower() for x in ('outofmemory','out of memory','dll load','triton not found'))):
            dump(out/'actual_technical_inference_blocker.json',{'actual_pair':pair,'actual_result':results[-1],'failure':result['failure'],'scope':'Mechanical/infrastructure blocker, not a material proposal quality failure; no remaining case repetition.'});return
    dump(out/'actual_assigned_pairs_complete.json',{'actual_results':results,'scope':'Actual first DAG staged outputs. Source-only, no independent validation/visual claim.'})
def main():
    a=argparse.ArgumentParser()
    for k in ('source','plan','collator','matched-compact','matched-full','root-swapped-full','staged','out','matcher','prefix'):a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--matcher-sha',required=True);a.add_argument('--prefix-sha',required=True)
    a.add_argument('--pairs',nargs='+',choices=ALLPAIRS,default=PAIRS);p=a.parse_args();o=p.out.resolve()
    assert o.is_relative_to(BASE.resolve()) and not o.exists() and len(set(p.pairs))==len(p.pairs)
    start=PAIRS.index(p.pairs[0]);assert p.pairs==PAIRS[start:start+len(p.pairs)],'fixed case-major order; only explicit contiguous segment allowed'
    verify_sources(p.source);plan=checked_plan(p.plan,p.collator)
    checkpoints={a:str(getattr(p,a).resolve()) for a in ARMS}
    verified_cp={a:verify_cp(Path(checkpoints[a]),a,plan)[1] for a in ARMS}
    verified(False);staged=p.staged.resolve();verify_stage(staged,p.matcher,p.matcher_sha,p.prefix,p.prefix_sha)
    with gpu_lock('oegproc-dag52-three-arm-inference',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;assert before[2]>=3400 and before[0]<92 and ram>=3600,'actual resource admission'
        o.mkdir();dump(o/'admission.json',{'source':str(p.source.resolve()),'plan':str(p.plan.resolve()),'collator':str(p.collator.resolve()),'checkpoints':checkpoints,'staged':str(staged),'research_deps_root':str(staged.parent),'pairs':p.pairs,'matcher':str(p.matcher.resolve()),'matcher_sha':p.matcher_sha,'prefix':str(p.prefix.resolve()),'prefix_sha':p.prefix_sha,'actual_complete_training_by_arm':verified_cp,'gpu_before':before,'budget_MiB':before[2]-640,'host_before_MiB':ram,'scope':'Fixed primary T11..T14; compact vs both identical full observations. Actual first DAG proposals, no truth, no retries/repaired code.'})
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTORCH_NVML_BASED_CUDA_CHECK='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TVM_FFI_DISABLE_TORCH_C_DLPACK='1');env['PATH']=str(staged.parent/'xgrammar_tvmffi_016/tvm_ffi/lib')+os.pathsep+env['PATH']
        for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY'):env.pop(k,None)
        child=None;t=time.monotonic()
        with (o/'worker.log').open('wb') as l,(o/'resource.jsonl').open('a',encoding='utf8') as f:
            try:
                child=subprocess.Popen([sys.executable,'-X','utf8','-B','-u',__file__,'--worker',str(o)],env=env,stdout=l,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);print('ACTUAL_COUNTED_THREE_ARM_INFERENCE',child.pid,flush=True)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20;f.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');f.flush()
                    if q[2]<512 or ram<1200:raise RuntimeError('release own worker for actual resource pressure; frozen outputs retained')
                    if time.monotonic()-t>10800:raise RuntimeError('bounded research process; previous frozen outputs retained')
                    time.sleep(4)
                complete=(o/'actual_assigned_pairs_complete.json').is_file();pause=(o/'paused.json').is_file();stop=False
                technical=(o/'actual_technical_inference_blocker.json').is_file()
                dump(o/'run_complete.json',{'actual_exit_code':child.returncode,'actual_elapsed_s':time.monotonic()-t,'actual_complete_receipt_exists':complete,'actual_paused_receipt_exists':pause,'actual_scientific_stop':stop,'actual_technical_inference_blocker':technical});assert child.returncode==0 and (complete or pause or stop or technical)
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()

