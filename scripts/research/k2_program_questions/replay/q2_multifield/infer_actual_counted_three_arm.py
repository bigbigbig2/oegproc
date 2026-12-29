"""Actual source-only counted semantic staged three-arm blind inference.
No dataset/training access other than frozen plan and checkpoint receipts.
Official original Qwen NF4 base + PEFT switches, original XGrammar CPU-dispatch.
Primary independently frozen sources T05..T10 (not attempted by raw Python).
"""
import argparse,contextlib,hashlib,io,json,os,subprocess,sys,time,zipfile
from pathlib import Path
from infer_actual_anonymous_proposal_pilot import INPUT_SHA,IDS,read_anonymous,h
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha
from qualify_qwen2b_qlora_one_step import WEIGHT_SHA,verified,load,dump
from prepare_counted_canonical_ir52_inputs import INSTRUCTION
PLAN_SHA='3df5a4c213980855986c6f074b542dd8073b0f264bfd351e849a46d7fcea1106'
STAGE_ZIP_SHA='8354f3ca32d66399e62973d3b6f13209f251e996f5a42aab8702fc516f7b9393'
STAGE_SRC_SHA='dd5590dd8b1d253912d4c59afdd6fd8bad1a5f227c5b639a50286c3d89ee93fa'
V2_PREFIX_SHA='921f12145221814c4629a06694af5a242bcca4e13754fdadb7ad37e7951ea9c0'
INIT='b22e44ecbabe0bd715e301c8aa375e5c1d8cf6387210f1e3155bfec3cfd5c98f'
ARMS=('base','matched','swapped')
PRIMARY=IDS[3:]
PAIRS=[f'{x}:{a}' for x in PRIMARY for a in ARMS]
ALLPAIRS=[f'{x}:{a}' for x in IDS for a in ARMS]
FIRST=PAIRS[:9]
def verify_cp(ck,arm,plan):
    ck=ck.resolve();assert ck.is_relative_to(BASE.resolve())
    r=load(ck/'receipt.json');out=load(ck.parent/'actual_pilot_training_receipt.json')
    assert r['plan_sha']==out['actual_plan_sha']==PLAN_SHA and r['arm']==out['arm']==arm and r['steps_completed']==out['actual_steps_completed']==52 and r['initial_parameter_sha']==out['actual_initial_parameter_sha']==INIT and r['parameter_sha']==out['actual_final_parameter_sha']
    assert all(sha(ck/f['name'])==f['sha256'] and (ck/f['name']).stat().st_size==f['bytes'] for f in r['files'])
    # Link every real resumed segment by actual saved checkpoint SHA, reject
    # duplicates, verify all exact official source/target tokens.
    runs=[];rows=[];p=ck.parent;limit=52
    while True:
        ad=load(p/'admission.json');assert ad['plan_sha']==PLAN_SHA and ad['arm']==arm and p.is_relative_to(BASE.resolve())
        runs.append(str(p));rr=[json.loads(x) for x in (p/'actual_steps.jsonl').read_text('utf8').splitlines() if x];rows.extend(x for x in rr if x['step']<=limit)
        if not ad.get('resume_checkpoint'):break
        prev=Path(ad['resume_checkpoint']).resolve();c=load(prev/'receipt.json');assert c['plan_sha']==PLAN_SHA and c['arm']==arm and c['initial_parameter_sha']==INIT
        assert all(sha(prev/f['name'])==f['sha256'] for f in c['files'])
        limit=c['steps_completed'];p=prev.parent
    rows.sort(key=lambda x:x['step']);assert [x['step'] for x in rows]==list(range(1,53))
    for rr,name in zip(rows,plan['exact_optimizer_order']):
        exp=plan['samples'][name]['tokens' if arm=='matched' else 'actual_swapped_tokens'];assert rr['target']==name and rr['source']==exp['actual_source'] and rr['actual_target_token_ids_sha']==exp['actual_target_token_ids_sha'] and rr['complete_target_tokens']==exp['complete_target_tokens'] and rr['input_tokens']==exp['total_tokens'] and rr['nonzero_gradient_tensors']>0 and rr['gradient_norm']>0
        assert rr['actual_loss_mode']=='stock_HF_GPU_CE_checkpointed_original_frozen_head_64_token_chunks'
    assert sum(x['complete_target_tokens'] for x in rows)==50092 and sum(x['input_tokens'] for x in rows)==103253
    actual_verified={'actual_steps':len(rows),'actual_complete_targets':50092,'actual_total_inputs':103253,'actual_training_runs':runs,'actual_rows_sha':h(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()),'actual_parameter_sha':r['parameter_sha']}
    return r,actual_verified
def worker(out):
    adm=load(out/'admission.json');planpath=Path(adm['plan']);assert sha(planpath)==PLAN_SHA and sha(Path(adm['source']))==INPUT_SHA
    plan=load(planpath);m,_=verify_cp(Path(adm['matched']),'matched',plan);s,_=verify_cp(Path(adm['swapped']),'swapped',plan)
    staged=Path(adm['staged']).resolve();depsroot=Path(adm['research_deps_root']).resolve();assert staged.is_relative_to(BASE.resolve()) and depsroot.is_relative_to(BASE.resolve());assert sha(staged.parent/'OEGPROC_Staged_Inference_Official_HF_v2_Prepared.zip')==STAGE_ZIP_SHA
    model_dir,deps,_=verified();sys.path.insert(0,str(deps));sys.path.insert(0,str(depsroot/'xgrammar_deps'));sys.path.insert(0,str(depsroot/'xgrammar_tvmffi_016'))
    # Actual official v0.1.16 DLL imported in correct process-local directory.
    import ctypes
    dll=depsroot/'xgrammar_tvmffi_016/tvm_ffi/lib';dllhandle=os.add_dll_directory(str(dll));tvm=ctypes.WinDLL(str(dll/'tvm_ffi.dll'))
    sys.path.insert(0,str(staged/'staged_counted'));assert sha(staged/'staged_counted/staged_inference.py')==STAGE_SRC_SHA and sha(staged/'staged_counted/actual_local_prefix_qualification.json')==V2_PREFIX_SHA
    import torch,xgrammar as xgr,importlib.metadata as md
    assert md.version('xgrammar')=='0.2.9' and md.version('apache-tvm-ffi')=='0.1.16'
    from staged_inference import run_staged_source_only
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
    model=PeftModel.from_pretrained(base,str(adm['matched']),adapter_name='matched',is_trainable=False);model.load_adapter(str(adm['swapped']),adapter_name='swapped',is_trainable=False)
    assert set(model.peft_config)=={'matched','swapped'};model.eval();model.requires_grad_(False);base.config.use_cache=True;base.config.text_config.use_cache=True
    layers=[x for x in model.modules() if isinstance(x,LoraLayer)];assert len(layers)==196
    dump(out/'actual_model_loaded.json',{'model_weight_sha':WEIGHT_SHA,'actual_adapters':{'matched':m['parameter_sha'],'swapped':s['parameter_sha']},'initial_parameter_sha':INIT,'actual_model_allocated_MiB':torch.cuda.memory_allocated()/2**20,'schema_is_research_only':True})
    results=[]
    with zipfile.ZipFile(adm['source']) as z:
        active=None;imgs=None
        for pair in adm['pairs']:
            case,arm=pair.split(':');assert pair in ALLPAIRS
            q=gpu();ram=psutil.virtual_memory().available/2**20
            if q[2]<768 or ram<1800:dump(out/'paused.json',{'actual_unstarted_pair':pair,'gpu':q,'host_MiB':ram});return
            if case!=active:
                prompt,imbytes,obs=read_anonymous(z,case);imgs=[]
                for b in imbytes:
                    with Image.open(io.BytesIO(b)) as im:assert im.mode=='RGB';imgs.append(im.copy())
                src=prompt[0]['content'][-1]['text'];i=src.find('Native512x512,');assert i>=0;prompt[0]['content'][-1]['text']=INSTRUCTION+src[i:]
                text=proc.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True);inp=proc(text=[text],images=imgs,return_tensors='pt',add_special_tokens=False)
                input_sha=h(json.dumps(inp['input_ids'][0].tolist(),ensure_ascii=False,separators=(',',':')).encode());pixel_sha=h(inp['pixel_values'].float().contiguous().numpy().tobytes());del inp;active=case
            d=out/arm/case
            if arm=='base':ctx=model.disable_adapter()
            else:model.set_adapter(arm);model.requires_grad_(False);assert model.active_adapter in (arm,[arm]);ctx=contextlib.nullcontext()
            with ctx:
                if arm=='base':assert all(x.disable_adapters for x in layers)
                else:assert all(not x.disable_adapters and x.active_adapters==[arm] for x in layers)
                route={'lora_layers':len(layers),'all_lora_disabled':arm=='base','active_adapters':[] if arm=='base' else [arm]}
                assert not any(p.requires_grad for p in model.parameters())
                context={'anonymous_id':case,'arm':arm,'actual_adapter_route':route,'actual_adapter_parameter_sha':None if arm=='base' else (m if arm=='matched' else s)['parameter_sha'],'actual_model_weight_sha':WEIGHT_SHA,'actual_plan_sha':PLAN_SHA,'actual_source_archive_sha':INPUT_SHA,'source_observation_sha':obs,'actual_source_image_sha':[h(x) for x in imbytes],'actual_initial_input_token_ids_sha':input_sha,'actual_initial_pixel_values_sha':pixel_sha}
                def resources(stage,tokens):
                    qq=gpu();return qq[2]>=640 and psutil.virtual_memory().available/2**20>=1800
                torch.cuda.empty_cache();result=run_staged_source_only(model,proc,prompt,imgs,d,arm_context=context,resource_check=resources,device='cuda:0')
            stage0=d/'count/actual_stage_input.json'
            if stage0.is_file():assert load(stage0)['actual_prefill_token_ids_sha']==input_sha
            results.append({'pair':pair,'status':result['status'],'actual_total_generated_tokens':result['actual_total_generated_tokens'],'actual_completed_stage_count':result['actual_completed_stage_count'],'actual_packet_sha':result.get('actual_packet_sha'),'actual_packet_B':result.get('actual_packet_B'),'actual_receipt_sha':sha(d/'actual_staged_proposal_receipt.json')})
            dump(out/'actual_frozen_progress.json',{'actual_results':results,'scope':'Actual first graph decisions frozen immediately. No evaluator outcomes used.'});print('ACTUAL_STAGED_FIRST_DECISION',json.dumps(results[-1]),flush=True);torch.cuda.empty_cache()
            if result['status']=='PAUSED_RESOURCE':dump(out/'paused.json',{'actual_paused_pair':pair,'previous_results':len(results)});return
            # Engine/infrastructure exceptions before an actual returned token,
            # or explicit allocation failure, must NOT become scientific
            # evidence that the learned representation cannot be generated.
            if result['status']=='FAILED_CLOSED_EXCEPTION' and (not result['actual_total_generated_tokens'] or any(x in str(result['failure']).lower() for x in ('outofmemory','out of memory','dll load','triton not found'))):
                dump(out/'actual_technical_inference_blocker.json',{'actual_pair':pair,'actual_result':results[-1],'failure':result['failure'],'scope':'Mechanical/infrastructure blocker, not a material proposal quality failure; no remaining case repetition.'});return
            if adm['pairs'][:9]==FIRST and len(results)==9 and not any(x['status']=='ACTUAL_COMPLETE_GRAPH_FROZEN_UNVALIDATED_PHYSICS' for x in results):
                dump(out/'actual_first3_structural_entrance_stop.json',{'status':'ACTUAL_FIRST3_ALL9_NO_COMPLETE_TYPED_GRAPH','actual_results':results,'scope':'Fixed T05..T07 primary source-first actual first proposals, all arms no valid paid complete graph. Later primary sources not run; no quality impossibility claim.'});return
    dump(out/'actual_assigned_pairs_complete.json',{'actual_results':results,'scope':'Actual first counted staged outputs. Source-only, no independent validation/visual claim.'})
def main():
    a=argparse.ArgumentParser()
    for k in ('source','plan','matched','swapped','staged','out'):a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--pairs',nargs='+',choices=ALLPAIRS,default=PAIRS);p=a.parse_args();o=p.out.resolve();assert o.is_relative_to(BASE.resolve()) and not o.exists() and sha(p.source)==INPUT_SHA and sha(p.plan)==PLAN_SHA and len(set(p.pairs))==len(p.pairs)
    plan=load(p.plan);m,ma=verify_cp(p.matched,'matched',plan);s,sa=verify_cp(p.swapped,'swapped',plan);assert m['initial_parameter_sha']==s['initial_parameter_sha'];verified(False);staged=p.staged.resolve();assert staged.is_relative_to(BASE.resolve()) and sha(staged.parent/'OEGPROC_Staged_Inference_Official_HF_v2_Prepared.zip')==STAGE_ZIP_SHA
    assert sha(staged/'staged_counted/actual_local_prefix_qualification.json')==V2_PREFIX_SHA and load(staged/'staged_counted/actual_local_prefix_qualification.json')['actual_correct_full_prefixes']==8
    with gpu_lock('oegproc-counted-canonical-three-arm-inference',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;assert before[2]>=3400 and before[0]<92 and ram>=3600,'actual resource admission'
        o.mkdir();dump(o/'admission.json',{'source':str(p.source.resolve()),'plan':str(p.plan.resolve()),'matched':str(p.matched.resolve()),'swapped':str(p.swapped.resolve()),'staged':str(staged),'research_deps_root':str(staged.parent),'pairs':p.pairs,'actual_matched_complete_training':ma,'actual_swapped_complete_training':sa,'gpu_before':before,'budget_MiB':before[2]-640,'host_before_MiB':ram,'scope':'Fixed primary T05..T10, T02..T04 only separately marked diagnostic. No truth. Original XGrammar staged constraints and actual first predictions; no retries/repaired code. Stop after fixed primary first3 if all nine lack complete typed graph.'})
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
                complete=(o/'actual_assigned_pairs_complete.json').is_file();pause=(o/'paused.json').is_file();stop=(o/'actual_first3_structural_entrance_stop.json').is_file()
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

