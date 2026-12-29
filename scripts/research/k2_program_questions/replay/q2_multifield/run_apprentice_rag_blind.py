"""Use exact original Material Apprentice RAG and Generator with local model I/O.

No paid services, hidden truth, inferred author identity, or retrieved graph
code passed to the compiler. Compile using the existing bounded original DSL.
"""
import argparse,base64,importlib.util,json,os,socket,subprocess,sys,time,types
from pathlib import Path
from run_local_apprentice_blind import BASE,gpu,gpu_lock,psutil,sha,get_local

COMMITMENT='c004618b89a5aa295ea821976ac40a86f762358d6d4c0493a54f2085ad438625'
MODEL_SHA='66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a'
MM_SHA='256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331'
ADAPTER_SHA='419b61386812af02fafb457f0335b8463199312c699e560adc30d47ea35e09a3'
CORPUS_SHA='bd93811ce1c2ff90ad306eb46c6a6e76ba63e32940097a7e667cf3a0f571ab9e'
INTEGRATION_SHA='b1d14324b0165a11a0924eaefde0d77445c7b953322a0e2fd3522a0a6e8745b7'
MORPH_SHA='619e6eac43c8fb1e6aeefc18408b9899a5fa3941eb39f3b28957433fcdbb9acb'
def load(p):return json.loads(p.read_text('utf8'))
def txt(p,s):p.write_bytes(s.encode('utf8'))
def dump(p,x):txt(p,json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sources():
    root=BASE/'material_apprentice_public_rag_corpus';integration=BASE/'material_apprentice_public_integration'
    ad=BASE/'material_apprentice_local_adapter';ob=BASE/'blind_T01_observed'
    assert sha(BASE/'Material_Apprentice_original_RAG_corpus.zip')==CORPUS_SHA
    assert sha(BASE/'Material_Apprentice_original_integration_source.zip')==INTEGRATION_SHA
    assert sha(ad/'local_two_stage_apprentice.py')==ADAPTER_SHA and sha(ob/'source_only_morphology.json')==MORPH_SHA
    for directory in (root,integration):
        for f,r in load(directory/'SHA256_manifest.json').items():
            p=directory/f
            assert p.resolve().is_relative_to(directory.resolve()) and p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
    assert sha(root/'source/core/rag.py')==sha(integration/'core/rag.py')
    assert sha(root/'source/assets/generator_context.txt')==sha(integration/'assets/generator_context.txt')
    assert sha(ad/'source/assets/compiler_context.txt')==sha(integration/'assets/compiler_context.txt')
    source=load(ob/'source_only_observation_receipt.json')
    assert source['sealed_truth_commitment_sha']==COMMITMENT and sha(ob/'anonymous_T01_source_fields_preview.png')==source['actual_preview_sha']
    return root/'source',integration,ad,ob

def worker(out):
    corpus,integration,ad,ob=sources();p=Path(load(out/'admission.json')['baseline'])
    assert load(p/'admission.json')['source_commitment']==COMMITMENT
    base=load(p/'admission.json')['source_only_description']
    morph=load(ob/'source_only_morphology.json');assert morph['source_commitment']==COMMITMENT
    preview=(ob/'anonymous_T01_source_fields_preview.png').resolve()
    adapter=module('official_adapted_dsl',ad/'local_two_stage_apprentice.py')
    target='Anonymous reddish-brown fine horizontally directional fibrous dielectric surface with a coating'
    facts={'slope_std_y_over_x':morph['slope_std_y_over_x'],
           'luminance_row_over_column_energy_at_sigma_1_4_16':[morph['scale_sigma_pixels'][s]['directional_gradients']['linear_luma']['row_over_column'] for s in ('1.0','4.0','16.0')],
           'luminance_gradient_degrees_from_column':[morph['scale_sigma_pixels'][s]['directional_gradients']['linear_luma']['gradient_axis_deg_from_column'] for s in ('1.0','4.0','16.0')],
           'coat':morph['coat']['mean'],'coat_roughness':morph['coat_roughness']['mean']}
    source_description=(target+'. '+base+' Additional measured SOURCE-ONLY directional facts: '+json.dumps(facts,separators=(',',':'))+
        '. References are construction guidance, not source material. Preserve the horizontal spatial appearance and measured independent coat and specular fields along with color, roughness and normal. Use only procedural nodes: '+', '.join(adapter.schema(ad/'source'))+'.')
    calls=[]
    class LocalLLM:
        def __init__(self,system_desc,response_format='text',model_name=None,reasoning_effort=None,api_key=None,**kw):
            assert response_format=='text' and not api_key and not kw
            self.system_desc=system_desc
            self.kind='rag' if 'select the top three' in system_desc else 'generator'
        def __call__(self,prompt,image_paths=None):
            label=f'{len(calls):02d}_{self.kind}';content=prompt
            if image_paths:
                assert self.kind=='generator' and len(image_paths)==1 and Path(image_paths[0]).resolve()==preview
                img=base64.b64encode(preview.read_bytes()).decode()
                content=[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+img}}]
            messages=[{'role':'system','content':self.system_desc},{'role':'user','content':content}]
            dump(out/(label+'_request.json'),messages)
            raw,response=adapter.request_local(18361,'local-qwen3-vl',messages,800 if self.kind=='rag' else 1600)
            dump(out/(label+'_response.json'),response)
            calls.append({'kind':self.kind,'request_sha':sha(out/(label+'_request.json')),'response_sha':sha(out/(label+'_response.json')),
                          'finish_reason':response['choices'][0]['finish_reason'],'usage':response.get('usage')})
            dump(out/'calls.json',calls)
            assert response['choices'][0]['finish_reason']=='stop','Actual model response truncated; no candidate claim'
            if self.kind=='rag':
                # Transport format normalization only; raw answer above and
                # original author sanitize/selection/lookup remain unchanged.
                s=raw.strip();fence=chr(96)*3
                if s.startswith(fence+'json') and s.endswith(fence):s=s[7:-3].strip()
                elif s.startswith(fence) and s.endswith(fence):s=s[3:-3].strip()
                txt(out/'rag_normalized_provider_response.json',s);return s
            return raw
    proxy=types.ModuleType('sceneprogllm');proxy.LLM=LocalLLM;sys.modules['sceneprogllm']=proxy
    cwd=Path.cwd()
    try:
        os.chdir(corpus)
        original_rag=module('original_material_apprentice_rag',corpus/'core/rag.py')
        rag=original_rag.RAG(str(corpus/'dataset/yt-dataset-processed'),model_name='local-qwen3-vl')
        assert len(rag.material_names)==155
        procedure_context,unused_program_context,references=rag(target)
        selected=rag.sanitize((out/'rag_normalized_provider_response.json').read_text('utf8'))
        assert len(selected)==3 and len({row['name'] for row in selected})==3
        named=[{'name':x['name'],'procedure_sha':sha(Path(rag.material_names[x['name']][0])),
                'program_sha':sha(Path(rag.material_names[x['name']][1]))} for x in selected]
        dump(out/'selected_public_references.json',named);txt(out/'retrieved_actual_procedures.txt',procedure_context)
        txt(out/'retrieved_reference_links.txt',references);assert unused_program_context
        # Actual original default generation receives only procedure_context.
        os.chdir(integration)
        original_gen=module('original_material_apprentice_generator',integration/'core/generator.py')
        generator=original_gen.Generator(model_name='local-qwen3-vl')
        procedure=generator(source_description,procedure_context,str(preview));txt(out/'refined_procedure.txt',procedure)
    finally:os.chdir(cwd)
    sc=adapter.schema(ad/'source');_,c=adapter.load_assets(ad/'source')
    grammar='Return only straight-line Python code, no imports (MaterialGraph provided), no function/loop, no arithmetic, no file IO. graph = MaterialGraph("Anonymous"); n = graph.ShaderNode...(); literals assigned to declared Input/Setting; graph.link(source.out_x,dest.in_y); permitted methods use only literal args; one Principled BSDF connected to one MaterialOutput surface. Allowed actual API:\n'+adapter.compact_doc(sc)
    messages=[{'role':'system','content':c+'\n'+grammar},{'role':'user','content':'Procedure:\n'+procedure}]
    dump(out/'compiler_request.json',messages);raw,response=adapter.request_local(18361,'local-qwen3-vl',messages,2400)
    dump(out/'compiler_response.json',response);code=adapter.clean_code(raw);txt(out/'candidate_unvalidated.py',code)
    assert response['choices'][0]['finish_reason']=='stop','Actual compiler response truncated'
    try:r=adapter.check_code(code,sc)
    except (ValueError,SyntaxError) as e:
        dump(out/'validation_error.json',{'actual_error':f'{type(e).__name__}: {e}','candidate_sha':sha(out/'candidate_unvalidated.py')});raise
    txt(out/'candidate.py',code)
    r.update(source_commitment=COMMITMENT,actual_model_sha=MODEL_SHA,author_commit=adapter.COMMIT,actual_execution=False,
             scope='Exact original RAG + Generator + self refinement; same local provider; bounded original DSL; no hidden truth or visual acceptance')
    dump(out/'frozen_candidate_receipt.json',r);print(json.dumps(r,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    previous=a.baseline.resolve();out=a.out.resolve();assert previous.is_relative_to(BASE.resolve()) and out.is_relative_to(BASE.resolve()) and not out.exists()
    assert load(previous/'admission.json')['source_commitment']==COMMITMENT and (previous/'run_complete.json').is_file()
    assert (previous/'proposal/stage1_response.json').is_file();sources()
    mdir=BASE/'local_open_program_model';mdl=mdir/'Qwen3VL-4B-Instruct-Q4_K_M.gguf';mm=mdir/'mmproj-Qwen3VL-4B-Instruct-F16.gguf';runtime=mdir/'runtime';exe=runtime/'llama-server.exe'
    assert sha(mdl)==MODEL_SHA and sha(mm)==MM_SHA
    with gpu_lock('oegproc-local-original-rag-program-proposal',timeout_sec=2):
        before=gpu();free=before[2];ram=psutil.virtual_memory().available/2**20
        assert ram>5000 and free>1200
        ngl=24 if free>=6000 else 20 if free>=4900 else 12 if free>=3800 else 6 if free>=2500 else 0
        if before[0]>90:ngl=0
        port=18361
        with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0
        env=os.environ.copy();env['PYTHONUTF8']='1'
        for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(k,None)
        srv=[str(exe),'-m',str(mdl),'--mmproj',str(mm),'--no-mmproj-offload','--host','127.0.0.1','--port',str(port),'--no-webui','--alias','local-qwen3-vl','--ctx-size','24576','--batch-size','128','--ubatch-size','64','--threads','3','--threads-batch','3','--parallel','1','--n-gpu-layers',str(ngl),'--fit','off','--cache-ram','0']
        out.mkdir()
        dump(out/'admission.json',{'source_commitment':COMMITMENT,'baseline':str(previous),'baseline_actual_stage1_sha':sha(previous/'proposal/stage1_response.json'),
             'corpus_archive_sha':CORPUS_SHA,'integration_archive_sha':INTEGRATION_SHA,'morphology_sha':MORPH_SHA,'actual_model_sha':MODEL_SHA,'actual_mm_sha':MM_SHA,
             'actual_gpu_before':before,'host_available_MiB':ram,'gpu_layers':ngl,'server_command':srv,
             'scope':'One source-only real original RAG+Generator challenger, same local Qwen model; full author corpus; no paid/remote calls.'})
        server=None;child=None;t=time.monotonic()
        with (out/'server.log').open('wb') as sl,(out/'worker.log').open('wb') as al,(out/'resource.jsonl').open('a',encoding='utf8') as gl:
            try:
                server=subprocess.Popen(srv,cwd=runtime,env=env,stdout=sl,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('ORIGINAL_RAG_LOCAL_MODEL_START',server.pid,'GPU layers',ngl,flush=True)
                while time.monotonic()-t<140:
                    if server.poll() is not None:raise RuntimeError('local model server exited')
                    try:
                        if get_local(port,'/health')[0]==200:break
                    except(OSError,TimeoutError):pass
                    time.sleep(1)
                else:raise RuntimeError('local model server not ready')
                child=subprocess.Popen([sys.executable,'-X','utf8','-B',__file__,'--worker',str(out)],cwd=BASE,env=env,stdout=al,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20
                    gl.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');gl.flush()
                    if q[2]<640 or ram<1000:raise RuntimeError('pause own inference for actual user system memory pressure')
                    if time.monotonic()-t>1800:raise RuntimeError('bounded local RAG proposal timeout')
                    time.sleep(4)
                dump(out/'run_complete.json',{'actual_elapsed_s':time.monotonic()-t,'actual_worker_exit_code':child.returncode,'actual_candidate_frozen':(out/'frozen_candidate_receipt.json').is_file(),'actual_gpu_end':gpu()})
                print('ORIGINAL_RAG_PROPOSAL_EXIT',child.returncode,flush=True)
            finally:
                for proc in (child,server):
                    if proc and proc.poll() is None:
                        proc.terminate()
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:main()
