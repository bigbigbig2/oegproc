"""Resume the actual text-only original-DSL compiler without repeating a blind image inference."""
import argparse, ast, importlib.util, json, os, socket, subprocess, sys, time
from pathlib import Path
from run_local_apprentice_blind import BASE, dump, get_local, gpu, gpu_lock, psutil, sha

MODEL_SHA='66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a'
ADAPTER_SHA='419b61386812af02fafb457f0335b8463199312c699e560adc30d47ea35e09a3'
COMMITMENT='c004618b89a5aa295ea821976ac40a86f762358d6d4c0493a54f2085ad438625'

def load(p):return json.loads(p.read_text(encoding='utf8'))
def write_text(p,s):p.write_bytes(s.encode('utf8'))
def json_write(p,x):write_text(p,json.dumps(x,indent=2,ensure_ascii=False)+'\n')

def socket_diagnostics(code, schema):
    # Report exact names from the genuine adapter schema. No code rewriting.
    variables={};errors=[]
    for statement in ast.parse(code).body:
        if isinstance(statement,ast.Assign) and len(statement.targets)==1:
            lhs=statement.targets[0];rhs=statement.value
            if isinstance(lhs,ast.Name) and isinstance(rhs,ast.Call) and isinstance(rhs.func,ast.Attribute):
                if isinstance(rhs.func.value,ast.Name) and rhs.func.value.id=='graph':variables[lhs.id]=rhs.func.attr
        if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call):
            call=statement.value
            if isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='graph' and call.func.attr=='link' and len(call.args)==2:
                for arg,role in zip(call.args,('Output','Input')):
                    if isinstance(arg,ast.Attribute) and isinstance(arg.value,ast.Name) and arg.value.id in variables:
                        kind=variables[arg.value.id];attrs=schema.get(kind,{}).get('attrs',{})
                        if attrs.get(arg.attr,{}).get('kind')!=role:
                            errors.append(f'{arg.value.id}.{arg.attr} is not a valid {role} of {kind}; actual {role} names: '+', '.join(k for k,v in attrs.items() if v['kind']==role))
    return errors

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--repair',action='store_true');p.add_argument('--rag',action='store_true',help='Resume exact already completed original RAG/refinement and compiler request');p.add_argument('--actual-response-dir',type=Path,help='Exact prior resumed RAG response directory; only valid for its single repair');a=p.parse_args()
    prior=a.previous.resolve();out=a.out.resolve()
    assert prior.is_relative_to(BASE.resolve()) and out.is_relative_to(BASE.resolve()) and not out.exists()
    prev=prior if a.rag else prior/'proposal'
    ad=BASE/'material_apprentice_local_adapter';observed=BASE/'blind_T01_observed'
    mdir=BASE/'local_open_program_model';mdl=mdir/'Qwen3VL-4B-Instruct-Q4_K_M.gguf';runtime=mdir/'runtime';exe=runtime/'llama-server.exe'
    assert sha(mdl)==MODEL_SHA and sha(ad/'local_two_stage_apprentice.py')==ADAPTER_SHA
    receipt=load(observed/'source_only_observation_receipt.json');assert receipt['sealed_truth_commitment_sha']==COMMITMENT
    adm=load(prior/'admission.json');assert adm['source_commitment']==COMMITMENT and adm['actual_model_sha']==MODEL_SHA
    assert sha(observed/'anonymous_T01_source_fields_preview.png')==receipt['actual_preview_sha']
    if a.rag:
        # Only continuation of already completed actual original RAG+Generator,
        # not a second generation or altered source. Validate actual records.
        from run_apprentice_rag_blind import CORPUS_SHA,INTEGRATION_SHA,MORPH_SHA,sources
        sources()
        assert adm['corpus_archive_sha']==CORPUS_SHA and adm['integration_archive_sha']==INTEGRATION_SHA and adm['morphology_sha']==MORPH_SHA
        first_response=prev/'02_generator_response.json';procedure_path=prev/'refined_procedure.txt'
        request_path=prev/'compiler_request.json';response_path=prev/'compiler_response.json'
        calls=load(prev/'calls.json');assert len(calls)==3 and all(x['finish_reason']=='stop' for x in calls)
    else:
        assert adm['actual_preview_sha']==receipt['actual_preview_sha']
        first_response=prev/'stage1_response.json';procedure_path=prev/'procedure.txt'
        request_path=prev/'stage2_request.json';response_path=prev/'stage2_response.json'
    if a.actual_response_dir:
        assert a.rag and a.repair
        prev_response_dir=a.actual_response_dir.resolve()
        assert prev_response_dir.is_relative_to(BASE.resolve())
        actual=load(prev_response_dir/'admission.json')
        assert actual['source_commitment']==COMMITMENT and actual['actual_model_sha']==MODEL_SHA and actual['adapter_sha']==ADAPTER_SHA
        assert actual['rag_continuation'] is True and actual['repair_reason'] is None
        assert actual['previous_actual_compiler_request_sha']==sha(request_path)
        assert actual['previous_actual_procedure_response_sha']==sha(first_response)
        assert load(prev_response_dir/'compiler_request.json')==load(request_path)
        response_path=prev_response_dir/'compiler_response.json'
        assert load(prev_response_dir/'validation_error.json')['candidate_sha']==sha(prev_response_dir/'candidate_unvalidated.py')
    else:prev_response_dir=prev
    assert first_response.is_file() and request_path.is_file()
    stage1=load(first_response);procedure=procedure_path.read_text('utf8')
    assert stage1['choices'][0]['message']['content'].replace('\r\n','\n')==procedure
    messages=load(request_path)
    assert messages[1]['content']=='Procedure:\n'+procedure
    # Official code/compiler adapter bytes and known original schema.
    spec=importlib.util.spec_from_file_location('official_adapted_apprentice',ad/'local_two_stage_apprentice.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter);sc=adapter.schema(ad/'source')
    if not a.rag:assert json.loads(json.dumps(sc))==load(prev/'original_allowed_schema.json')
    error=None
    if a.repair:
        response=load(response_path);assert response['choices'][0]['finish_reason']=='stop'
        raw=response['choices'][0]['message']['content']
        code=adapter.clean_code(raw);assert (prev_response_dir/'candidate_unvalidated.py').read_text('utf8')==code
        try:adapter.check_code(code,sc)
        except (ValueError,SyntaxError) as exc:error=f'{type(exc).__name__}: {exc}'
        else:raise RuntimeError('existing original candidate passed; must not repair')
        diagnostics=socket_diagnostics(code,sc)
        feedback='Your previous returned code failed the actual original DSL static validator: '+error+'. '+(' '.join(diagnostics))+'. Correct only the code, preserving the previously inferred physical procedure, and use the exact API and output requirements above.'
        if a.actual_response_dir and code.count('#000000FF')>=5:
            feedback+=' Your previous code also used black color literals at every ramp point despite the procedure specifying nonblack linear color/scalar values and directional structure. Correct the compiler translation of the already inferred physical procedure, including the original typed inputs and a physically valid normal path; do not introduce external textures or source data.'
        messages += [{'role':'assistant','content':raw}, {'role':'user','content':feedback}]
        print('ACTUAL_STATIC_DIAGNOSTICS',json.dumps(diagnostics),flush=True)
    else:
        assert not response_path.is_file(),'existing response; only explicitly justified repair permitted'
    with gpu_lock('oegproc-local-blind-program-compiler',timeout_sec=2):
        before=gpu();free=before[2];ram=psutil.virtual_memory().available/2**20
        assert ram>4600 and free>1200
        # The actual compiler prompt includes the full original example and typed
        # schema (~39k chars). Use larger context only for this text-only call.
        # Actual complete compiler requests measured 10253/10358 tokens plus
        # at most2400 outputs, so 16k suffices for no-repair continuation;
        # only error repair needs 24k for previous code and exact diagnostics.
        ctx=16384 if a.actual_response_dir or not a.repair else 24576
        ngl=(24 if free>=5900 else 20 if free>=4800 else 12 if free>=3600 else 6 if free>=2300 else 0) if ctx==24576 else (28 if free>=5700 else 20 if free>=4700 else 12 if free>=3500 else 6 if free>=2400 else 0)
        if before[0]>90:ngl=0
        port=18361
        with socket.socket() as probe:assert probe.connect_ex(('127.0.0.1',port))!=0
        env=os.environ.copy();env['PYTHONUTF8']='1'
        for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(k,None)
        srv=[str(exe),'-m',str(mdl),'--host','127.0.0.1','--port',str(port),'--no-webui','--alias','local-qwen3-vl','--ctx-size',str(ctx),'--batch-size','128','--ubatch-size','64','--threads','3','--threads-batch','3','--parallel','1','--n-gpu-layers',str(ngl),'--fit','off','--cache-ram','0']
        out.mkdir();json_write(out/'compiler_request.json',messages)
        json_write(out/'admission.json',{'source_commitment':COMMITMENT,'previous_actual_procedure_response_sha':sha(first_response),'previous_actual_compiler_request_sha':sha(request_path),'rag_continuation':a.rag,'adapter_sha':ADAPTER_SHA,'actual_model_sha':MODEL_SHA,'actual_GPU_before':before,'host_available_MiB':ram,'gpu_layers':ngl,'repair_reason':error,'actual_previous_compiler_response_sha':sha(response_path) if a.repair else None,'actual_compiler_feedback':feedback if a.repair else None,'server_command':srv,'scope':'Actual text-only continuation; never repeat completed image inference or introduce author truth; one exact validation correction if requested.'})
        server=None;child=None;t=time.monotonic()
        with (out/'server.log').open('wb') as sl,(out/'worker.log').open('wb') as al,(out/'resource.jsonl').open('a',encoding='utf8') as gl:
            try:
                server=subprocess.Popen(srv,cwd=runtime,env=env,stdout=sl,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('LOCAL_TEXT_MODEL_START',server.pid,'GPU layers',ngl,flush=True)
                while time.monotonic()-t<140:
                    if server.poll() is not None:raise RuntimeError('text model exited')
                    try:
                        if get_local(port,'/health')[0]==200:break
                    except (OSError,TimeoutError):pass
                    time.sleep(1)
                else:raise RuntimeError('text model server not ready')
                child=subprocess.Popen([sys.executable,'-X','utf8','-B',__file__,'--worker',str(out),str(ad)],cwd=BASE,env=env,stdout=al,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20
                    gl.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');gl.flush()
                    if q[2]<640 or ram<1000:raise RuntimeError('pause only own job: actual memory pressure')
                    if time.monotonic()-t>1800:raise RuntimeError('bounded compiler timeout')
                    time.sleep(4)
                json_write(out/'run_complete.json',{'actual_elapsed_s':time.monotonic()-t,'actual_worker_exit_code':child.returncode,'actual_candidate_frozen':(out/'frozen_candidate_receipt.json').is_file(),'gpu_end':gpu()})
                print('LOCAL_TEXT_PROPOSAL_EXIT',child.returncode,flush=True)
            finally:
                for proc in (child, server):
                    if proc and proc.poll() is None:
                        proc.terminate()
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()

def worker(out,ad):
    spec=importlib.util.spec_from_file_location('official_adapted_apprentice',ad/'local_two_stage_apprentice.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    messages=load(out/'compiler_request.json')
    raw,response=m.request_local(18361,'local-qwen3-vl',messages,2400)
    json_write(out/'compiler_response.json',response)
    assert response['choices'][0]['finish_reason']=='stop','truncated response is not a candidate'
    code=m.clean_code(raw);write_text(out/'candidate_unvalidated.py',code)
    try:r=m.check_code(code,m.schema(ad/'source'))
    except (ValueError,SyntaxError) as e:
        json_write(out/'validation_error.json',{'actual_error':f'{type(e).__name__}: {e}','candidate_sha':sha(out/'candidate_unvalidated.py')})
        raise
    write_text(out/'candidate.py',code)
    r.update(author_commit=m.COMMIT,actual_model_sha=MODEL_SHA,source_commitment=COMMITMENT,actual_execution=False,scope='Exact original adapted DSL AST acceptance, not yet evaluated or executed')
    json_write(out/'frozen_candidate_receipt.json',r);print(json.dumps(r,indent=2),flush=True)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:main()
