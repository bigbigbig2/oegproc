"""Run the frozen 2B base or one frozen offline adapter on source-only T02..T10.
Only original processor images and text from anonymous durable public inputs;
no truth, target program, original identity or evaluator output. Freeze exact
returned bytes first. No repair, best-of-N, hidden source or product claims.
"""
import argparse,hashlib,io,json,os,struct,subprocess,sys,time,zipfile,zlib,re
from pathlib import Path
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha
from qualify_qwen2b_qlora_one_step import verified,WEIGHT_SHA,REV,load,dump

INPUT_SHA='2c1cf8c619d449dd008a43b9bf8dfa037ae54d419e90dfb0943c0fededb31a54'
IDS=[f'T{i:02d}' for i in range(2,11)]
PLAN_SHA='3a44f08333af6e3913d6d6a7b0d7bc8bd4c70189a7de5815fbed3640faeb8896'

def verify_final_checkpoint(cp,arm,nsteps):
    r=load(cp/'receipt.json');pr=load(cp.parent/'actual_pilot_training_receipt.json')
    assert r['arm']==arm and r['steps_completed']==nsteps and r['plan_sha']==PLAN_SHA
    assert pr['status']=='ACTUAL_COMPLETE_ONE_EPOCH_FULL_SOURCE_PROGRAM_ADAPTATION' and pr['arm']==arm and pr['actual_steps_completed']==nsteps and pr['actual_plan_sha']==PLAN_SHA
    assert Path(pr['final_checkpoint']).resolve()==cp and pr['actual_final_parameter_sha']==r['parameter_sha'] and pr['actual_initial_parameter_sha']==r['initial_parameter_sha']
    assert r['parameter_sha']!=r['initial_parameter_sha']
    for f in r['files']:assert sha(cp/f['name'])==f['sha256']
    return r
def h(b):return hashlib.sha256(b).hexdigest()

def read_anonymous(z,case):
    names=set(z.namelist());n=f'{case}/observation.json';assert n in names
    obj=json.loads(z.read(n));assert set(obj)=={'anonymous_id','prompt','images'} and obj['anonymous_id']==case
    assert len(obj['prompt'])==1 and obj['prompt'][0]['role']=='user'
    cc=obj['prompt'][0]['content'];assert len(cc)==len(obj['images'])+1 and all(x=={'type':'image'} for x in cc[:-1]) and cc[-1]['type']=='text'
    out=[]
    for im in obj['images']:
        assert isinstance(im,str) and re.fullmatch(r'physical_fields_(?:primary|extra)\.png',im)
        out.append(z.read(f'{case}/{im}'))
    return obj['prompt'],out,h(z.read(n))

def worker(out):
    adm=load(out/'admission.json');src=Path(adm['anonymous_zip']);assert sha(src)==INPUT_SHA and sha(Path(adm['plan']))==PLAN_SHA
    model_dir,deps,_=verified();sys.path.insert(0,str(deps))
    import torch,zstandard as zstd
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from peft import PeftModel
    torch.set_num_threads(3);torch.manual_seed(20261230)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.version.cuda=='13.0'
    props=torch.cuda.get_device_properties(0);assert (props.major,props.minor)==(12,0)
    torch.cuda.set_per_process_memory_fraction(min(.95,adm['budget_MiB']*2**20/props.total_memory),device=0)
    proc=AutoProcessor.from_pretrained(str(model_dir),local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(str(model_dir),local_files_only=True,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    model=base
    if adm['arm']!='base':
        cp=Path(adm['checkpoint']).resolve();other=Path(adm['other_checkpoint']).resolve();assert cp.is_relative_to(BASE.resolve()) and other.is_relative_to(BASE.resolve())
        r=verify_final_checkpoint(cp,adm['arm'],52);q=verify_final_checkpoint(other,'swapped' if adm['arm']=='matched' else 'matched',52);assert r['initial_parameter_sha']==q['initial_parameter_sha']==adm['initial_parameter_sha']
        model=PeftModel.from_pretrained(base,str(cp),is_trainable=False);assert not any(p.requires_grad for p in model.parameters())
    model.eval();base.config.use_cache=True;base.config.text_config.use_cache=True
    tok=proc.tokenizer;eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
    assert eos
    print('ACTUAL_ANONYMOUS_MODEL_LOADED',adm['arm'],torch.cuda.memory_allocated()/2**20,flush=True)
    with zipfile.ZipFile(src) as z:
        for case in adm['cases']:
            q=gpu();ram=psutil.virtual_memory().available/2**20
            if q[2]<768 or ram<1800:
                dump(out/'paused.json',{'case_not_started':case,'reason':'actual user resource pressure','gpu':q,'host_MiB':ram});return
            prompt,imagebytes,observation_sha=read_anonymous(z,case);imgs=[]
            for b in imagebytes:
                with Image.open(io.BytesIO(b)) as im:assert im.mode=='RGB';imgs.append(im.copy())
            text=proc.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
            inputs=proc(text=[text],images=imgs,return_tensors='pt');inputs={k:v.to('cuda:0') for k,v in inputs.items()}
            n=inputs['input_ids'].shape[-1];d=out/case;d.mkdir();torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
            dump(d/'actual_input_receipt.json',{'anonymous_id':case,'source_observation_sha':observation_sha,'source_archive_sha':INPUT_SHA,'actual_image_sha':[h(x) for x in imagebytes],'actual_input_tokens':n,'arm':adm['arm'],'actual_model_weight_sha':WEIGHT_SHA,'scope':'Source-only prompt and image(s), no hidden truth/labels.'})
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):output=model.generate(**inputs,do_sample=False,max_new_tokens=4096,use_cache=True,eos_token_id=list(eos),pad_token_id=tok.pad_token_id)
            assert output.shape[0]==1 and torch.equal(output[0,:n],inputs['input_ids'][0]);generated=output[0,n:].cpu().tolist();assert generated
            ended=generated[-1] in eos;raw=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False);(d/'raw_model_response.txt').write_bytes(raw.encode('utf8'))
            dump(d/'actual_generated_tokens.json',{'generated_ids':generated,'finish_reason':'eos' if ended else 'max_tokens','eos_ids':sorted(eos),'input_tokens':n,'actual_generation_seconds':time.monotonic()-t0})
            frozen=None
            if ended:
                code=raw.strip()
                # Canonical extraction only, never edit topology, values or actual operators.
                if code.startswith('```python') and code.endswith('```'):code=code[9:-3].strip()
                elif code.startswith('```') and code.endswith('```'):code=code[3:-3].strip()
                code=code+'\n';data=code.encode('utf8');(d/'candidate_unvalidated.py').write_bytes(data)
                comp=zstd.ZstdCompressor(level=19).compress(data);header=struct.pack('<8sIIII',b'OEGVL001',512,len(data),len(comp),zlib.crc32(data)&0xffffffff);packet=header+comp
                assert len(header)==24 and zstd.ZstdDecompressor().decompress(packet[24:])==data
                (d/'candidate_research_packet_unvalidated.bin').write_bytes(packet)
                frozen={'actual_code_sha':h(data),'actual_code_bytes':len(data),'actual_packet_sha':h(packet),'actual_packet_bytes':len(packet),'actual_native512_private_program_bpp':len(packet)*8/(512*512),'actual_header_bytes':24,'actual_zstd_payload_bytes':len(comp),'status':'ACTUAL_FROZEN_UNVALIDATED_MODEL_CANDIDATE'}
            rec={'case':case,'arm':adm['arm'],'actual_complete_eos':ended,'actual_generated_tokens':len(generated),'actual_generation_seconds':time.monotonic()-t0,'actual_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'actual_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'actual_frozen_candidate':frozen,'scope':'One frozen first real model output, no validator execution or visual pass; all codec/runtime dependency costs remain independent.'}
            dump(d/'actual_proposal_receipt.json',rec);print(json.dumps(rec),flush=True);del inputs,output;torch.cuda.empty_cache()
    dump(out/'actual_complete_source_only_proposal_receipt.json',{'status':'ACTUAL_ALL_ASSIGNED_ANONYMOUS_FIRST_PROPOSALS','arm':adm['arm'],'assigned_cases':adm['cases'],'source_archive_sha':INPUT_SHA,'scope':'No evaluator/target access or repair.'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--anonymous',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--arm',choices=('base','matched','swapped'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--other-checkpoint',type=Path);p.add_argument('--cases',nargs='+',choices=IDS,default=IDS);a=p.parse_args()
    o=a.out.resolve();assert o.is_relative_to(BASE.resolve()) and not o.exists() and sha(a.anonymous)==INPUT_SHA and len(a.cases)==len(set(a.cases)) and sha(a.plan.resolve())==PLAN_SHA;verified(False)
    plan=load(a.plan.resolve());assert plan['actual_training_examples_per_arm']==52 and plan['epochs_this_comparison']==1
    completed=0;initial=None
    if a.arm=='base':assert a.checkpoint is None and a.other_checkpoint is None
    else:
        cp=a.checkpoint.resolve();other=a.other_checkpoint.resolve();assert cp.is_relative_to(BASE.resolve()) and other.is_relative_to(BASE.resolve())
        r=verify_final_checkpoint(cp,a.arm,52);q=verify_final_checkpoint(other,'swapped' if a.arm=='matched' else 'matched',52);assert r['initial_parameter_sha']==q['initial_parameter_sha']
        completed=52;initial=r['initial_parameter_sha']
    with gpu_lock('oegproc-qwen2b-actual-anonymous-inference',timeout_sec=2):
        before=gpu();ram=psutil.virtual_memory().available/2**20;# Actual NF4 base loaded 2063.7 MiB in hardware qualification;
        # inference omits LoRA training preparation and gradient buffers. First
        # fixed T02 may qualify actual generation under 3200 free with the
        # strict free-minus-640 allocator cap. No sequence truncation on OOM.
        assert before[2]>=(3200 if a.arm=='base' else 3500) and before[0]<85 and ram>=5000,'actual spare resource insufficient'
        o.mkdir();dump(o/'admission.json',{'anonymous_zip':str(a.anonymous.resolve()),'plan':str(a.plan.resolve()),'plan_sha':PLAN_SHA,'arm':a.arm,'cases':a.cases,'actual_model_sha':WEIGHT_SHA,'checkpoint':str(a.checkpoint.resolve()) if a.checkpoint else None,'other_checkpoint':str(a.other_checkpoint.resolve()) if a.other_checkpoint else None,'initial_parameter_sha':initial,'steps_completed':completed,'gpu_before':before,'budget_MiB':before[2]-640,'host_before_MiB':ram})
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',PYTORCH_NVML_BASED_CUDA_CHECK='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
        for k in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY'):env.pop(k,None)
        child=None;t=time.monotonic()
        with (o/'worker.log').open('wb') as l,(o/'resource.jsonl').open('a',encoding='utf8') as f:
            try:
                child=subprocess.Popen([sys.executable,'-X','utf8','-B','-u',__file__,'--worker',str(o)],env=env,stdout=l,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('ACTUAL_ANONYMOUS_INFERENCE',child.pid,a.arm,flush=True)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20;f.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');f.flush()
                    if q[2]<512 or ram<1200:raise RuntimeError('release only own worker for actual resource pressure; completed proposals preserved')
                    if time.monotonic()-t>7200:raise RuntimeError('bounded actual inference process; frozen completed candidates preserved')
                    time.sleep(4)
                dump(o/'run_complete.json',{'actual_exit_code':child.returncode,'actual_elapsed_s':time.monotonic()-t,'complete_receipt_exists':(o/'actual_complete_source_only_proposal_receipt.json').is_file()});print('ACTUAL_ANONYMOUS_INFERENCE_EXIT',child.returncode,flush=True)
                if child.returncode!=0:raise RuntimeError('actual inference failed; previously frozen candidates preserved')
                if not (o/'actual_complete_source_only_proposal_receipt.json').is_file():
                    assert (o/'paused.json').is_file(),'missing actual complete or pause receipt'
                    print('ACTUAL_ANONYMOUS_INFERENCE_PAUSED_NOT_COMPLETE',flush=True)
            finally:
                if child and child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()
