"""Efficient fair anonymous base/matched/swapped comparison with one NF4 base.
Use official PEFT adapter switching/disable (no weight merge or training); both
complete frozen 52-step adapters verified before any source-only inference.
Independent greedy per-case first output, fresh model.generate cache each call.
All exact candidate outputs frozen before independent evaluation. No truth.
"""
import argparse,contextlib,io,json,os,struct,subprocess,sys,time,zipfile,zlib
from pathlib import Path
from infer_actual_anonymous_proposal_pilot import INPUT_SHA,PLAN_SHA,IDS,read_anonymous,verify_final_checkpoint,h
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha
from qualify_qwen2b_qlora_one_step import verified,WEIGHT_SHA,load,dump
ARMS=('base','matched','swapped');PAIRS=[f'{case}:{arm}' for case in IDS for arm in ARMS]

def worker(out):
    adm=load(out/'admission.json');assert sha(Path(adm['plan']))==PLAN_SHA and sha(Path(adm['source']))==INPUT_SHA
    c1=Path(adm['matched']).resolve();c2=Path(adm['swapped']).resolve();assert c1.is_relative_to(BASE.resolve()) and c2.is_relative_to(BASE.resolve())
    m=verify_final_checkpoint(c1,'matched',52);s=verify_final_checkpoint(c2,'swapped',52);assert m['initial_parameter_sha']==s['initial_parameter_sha']==adm['initial_parameter_sha']
    mdl,deps,_=verified();sys.path.insert(0,str(deps))
    import torch,zstandard as zstd
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig,StoppingCriteria,StoppingCriteriaList
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2);torch.manual_seed(20261230)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='13.0'
    props=torch.cuda.get_device_properties(0);assert (props.major,props.minor)==(12,0)
    torch.cuda.set_per_process_memory_fraction(min(.95,adm['budget_MiB']*2**20/props.total_memory),device=0)
    proc=AutoProcessor.from_pretrained(str(mdl),local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(str(mdl),local_files_only=True,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(base,str(c1),adapter_name='matched',is_trainable=False);model.load_adapter(str(c2),adapter_name='swapped',is_trainable=False)
    assert set(model.peft_config)=={'matched','swapped'};model.eval();model.requires_grad_(False);base.config.use_cache=True;base.config.text_config.use_cache=True
    lora_layers=[x for x in model.modules() if isinstance(x,LoraLayer)];assert len(lora_layers)==196
    tok=proc.tokenizer;eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos);assert eos
    dump(out/'actual_model_loaded.json',{'model_sha':WEIGHT_SHA,'adapters':{'matched':m['parameter_sha'],'swapped':s['parameter_sha']},'identical_training_initial_parameter_sha':m['initial_parameter_sha'],'memory_allocated_MiB':torch.cuda.memory_allocated()/2**20,'scope':'One unchanged official NF4 base plus two complete fixed offline adapters. Official disable_adapter for base. No merged/material weights.'});print('ACTUAL_THREE_ARM_MODEL_LOADED',torch.cuda.memory_allocated()/2**20,flush=True)
    with zipfile.ZipFile(adm['source']) as z:
        current=None;inputs=None
        for pair in adm['pairs']:
            case,arm=pair.split(':');assert case in IDS and arm in ARMS
            q=gpu();ram=psutil.virtual_memory().available/2**20
            if q[2]<768 or ram<1800:dump(out/'paused.json',{'unstarted_pair':pair,'reason':'actual current resource headroom','gpu':q,'host_MiB':ram});return
            if current!=case:
                del inputs
                prompt,imagebytes,obs_sha=read_anonymous(z,case);imgs=[]
                for b in imagebytes:
                    with Image.open(io.BytesIO(b)) as im:assert im.mode=='RGB';imgs.append(im.copy())
                text=proc.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
                inputs=proc(text=[text],images=imgs,return_tensors='pt');inputs={k:v.to('cuda:0') for k,v in inputs.items()};current=case
            n=inputs['input_ids'].shape[-1];d=out/arm/case;d.mkdir(parents=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
            dump(d/'actual_input_receipt.json',{'anonymous_id':case,'arm':arm,'source_observation_sha':obs_sha,'source_archive_sha':INPUT_SHA,'actual_image_sha':[h(x) for x in imagebytes],'input_tokens':n,'actual_input_token_ids_sha':h(inputs['input_ids'].detach().cpu().contiguous().numpy().tobytes()),'actual_pixel_values_sha':h(inputs['pixel_values'].detach().cpu().float().contiguous().numpy().tobytes()),'actual_plan_sha':PLAN_SHA,'actual_model_weight_sha':WEIGHT_SHA,'actual_adapter_parameter_sha':None if arm=='base' else (m if arm=='matched' else s)['parameter_sha'],'scope':'Exact anonymous source-only prompt/images. No truth, labels or repair.'})
            # Official generation callback for actual progress; it NEVER stops
            # or changes a token. Persist exact generated ID chunks so a local
            # connection interruption cannot be mistaken for zero work. Only
            # returned EOS outputs are considered frozen complete proposals.
            class Progress(StoppingCriteria):
                def __init__(self):self.ids=[]
                def flush_ids(self,ids):
                    assert ids[:len(self.ids)]==self.ids;new=ids[len(self.ids):]
                    if new:
                        self.ids.extend(new)
                        with (d/'actual_generation_progress.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'actual_generated_tokens':len(self.ids),'new_ids':new,'elapsed_s':time.monotonic()-t0})+'\n')
                def __call__(self,input_ids,scores,**kwargs):
                    count=input_ids.shape[-1]-n
                    if count-len(self.ids)>=32:self.flush_ids(input_ids[0,n:].detach().cpu().tolist())
                    return torch.zeros((input_ids.shape[0],),dtype=torch.bool,device=input_ids.device)
            progress=Progress()
            if arm=='base':ctx=model.disable_adapter()
            else:model.set_adapter(arm);model.requires_grad_(False);assert model.active_adapter==arm or model.active_adapter==[arm];ctx=contextlib.nullcontext()
            assert not any(p.requires_grad for p in model.parameters())
            with ctx,torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                route={'lora_layers':len(lora_layers),'all_lora_disabled':all(layer.disable_adapters for layer in lora_layers),'active_adapters':list(lora_layers[0].active_adapters)}
                if arm=='base':assert route['all_lora_disabled']
                else:assert all(not layer.disable_adapters and list(layer.active_adapters)==[arm] for layer in lora_layers)
                output=model.generate(**inputs,do_sample=False,max_new_tokens=4096,use_cache=True,eos_token_id=list(eos),pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([progress]))
            assert output.shape[0]==1 and torch.equal(output[0,:n],inputs['input_ids'][0]);generated=output[0,n:].cpu().tolist();assert generated;progress.flush_ids(generated);assert progress.ids==generated;ended=generated[-1] in eos
            raw=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False);(d/'raw_model_response.txt').write_bytes(raw.encode('utf8'));dump(d/'actual_generated_tokens.json',{'generated_ids':generated,'finish_reason':'eos' if ended else 'max_tokens','eos_ids':sorted(eos),'input_tokens':n,'actual_generation_seconds':time.monotonic()-t0})
            frozen=None
            if ended:
                code=raw.strip()
                if code.startswith('```python') and code.endswith('```'):code=code[9:-3].strip()
                elif code.startswith('```') and code.endswith('```'):code=code[3:-3].strip()
                data=(code+'\n').encode('utf8');(d/'candidate_unvalidated.py').write_bytes(data)
                comp=zstd.ZstdCompressor(level=19).compress(data);head=struct.pack('<8sIIII',b'OEGVL001',512,len(data),len(comp),zlib.crc32(data)&0xffffffff);assert len(head)==24;packet=head+comp;assert zstd.ZstdDecompressor().decompress(packet[24:])==data
                (d/'candidate_research_packet_unvalidated.bin').write_bytes(packet);frozen={'actual_code_sha':h(data),'actual_code_bytes':len(data),'actual_packet_sha':h(packet),'actual_packet_bytes':len(packet),'actual_native512_private_program_bpp':len(packet)*8/(512*512),'actual_header_bytes':24,'actual_zstd_payload_bytes':len(comp),'status':'ACTUAL_FROZEN_UNVALIDATED_MODEL_CANDIDATE'}
            receipt={'case':case,'arm':arm,'actual_complete_eos':ended,'actual_generated_tokens':len(generated),'actual_generation_seconds':time.monotonic()-t0,'actual_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'actual_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'actual_frozen_candidate':frozen,'actual_adapter_route':route,'scope':'One complete first returned model generation. No visual/typed execution or quality judgment.'};dump(d/'actual_proposal_receipt.json',receipt);print(json.dumps(receipt),flush=True);del output;torch.cuda.empty_cache()
    dump(out/'actual_complete_three_arm_assigned_pairs.json',{'status':'ACTUAL_ALL_ASSIGNED_ANONYMOUS_FIRST_PROPOSALS','pairs':adm['pairs'],'actual_plan_sha':PLAN_SHA,'actual_source_sha':INPUT_SHA,'scope':'All assigned pair outputs complete/explicit max-token failures, no independent evaluator access or repair.'})

def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--plan',type=Path,required=True);a.add_argument('--matched',type=Path,required=True);a.add_argument('--swapped',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--pairs',nargs='+',choices=PAIRS,default=PAIRS);p=a.parse_args();o=p.out.resolve();assert o.is_relative_to(BASE.resolve()) and not o.exists() and sha(p.source)==INPUT_SHA and sha(p.plan)==PLAN_SHA and len(p.pairs)==len(set(p.pairs))
    c1=p.matched.resolve();c2=p.swapped.resolve();assert c1.is_relative_to(BASE.resolve()) and c2.is_relative_to(BASE.resolve());m=verify_final_checkpoint(c1,'matched',52);s=verify_final_checkpoint(c2,'swapped',52);assert m['initial_parameter_sha']==s['initial_parameter_sha'];verified(False)
    with gpu_lock('oegproc-qwen2b-actual-three-arm-inference',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;assert before[2]>=4000 and before[0]<85 and ram>=5000,'actual spare resource insufficient'
        o.mkdir();dump(o/'admission.json',{'source':str(p.source.resolve()),'plan':str(p.plan.resolve()),'matched':str(c1),'swapped':str(c2),'initial_parameter_sha':m['initial_parameter_sha'],'pairs':p.pairs,'actual_model_sha':WEIGHT_SHA,'gpu_before':before,'budget_MiB':before[2]-640,'host_before_MiB':ram,'scope':'Official same base plus official two frozen PEFT adapters, no training. Fixed per-case greedy max4096, each base via official disable_adapter. No truth/repair.'})
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTORCH_NVML_BASED_CUDA_CHECK='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY'):env.pop(k,None)
        child=None;t=time.monotonic()
        with (o/'worker.log').open('wb') as l,(o/'resource.jsonl').open('a',encoding='utf8') as f:
            try:
                child=subprocess.Popen([sys.executable,'-X','utf8','-B','-u',__file__,'--worker',str(o)],env=env,stdout=l,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);print('ACTUAL_THREE_ARM_INFERENCE',child.pid,flush=True)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20;f.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');f.flush()
                    if q[2]<512 or ram<1200:raise RuntimeError('release own worker for actual resource pressure; frozen pair outputs remain')
                    if time.monotonic()-t>10800:raise RuntimeError('bounded three-arm process, frozen pair outputs remain')
                    time.sleep(4)
                complete=(o/'actual_complete_three_arm_assigned_pairs.json').is_file();paused=(o/'paused.json').is_file();dump(o/'run_complete.json',{'actual_exit_code':child.returncode,'actual_elapsed_s':time.monotonic()-t,'actual_complete_receipt_exists':complete,'actual_paused_receipt_exists':paused});print('ACTUAL_THREE_ARM_INFERENCE_EXIT',child.returncode,flush=True)
                if child.returncode!=0:raise RuntimeError('actual inference worker failed, previously frozen outputs remain')
                assert complete or paused,'no real completion or pause receipt'
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()
