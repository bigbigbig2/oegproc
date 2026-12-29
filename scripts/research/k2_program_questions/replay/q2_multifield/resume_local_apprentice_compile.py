"""Resume the actual text-only original-DSL compiler without repeating a blind image inference."""
import argparse, importlib.util, json, os, socket, subprocess, sys, time
from pathlib import Path
from run_local_apprentice_blind import BASE, dump, get_local, gpu, gpu_lock, psutil, sha

MODEL_SHA='66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a'
ADAPTER_SHA='419b61386812af02fafb457f0335b8463199312c699e560adc30d47ea35e09a3'
COMMITMENT='c004618b89a5aa295ea821976ac40a86f762358d6d4c0493a54f2085ad438625'

def load(p):return json.loads(p.read_text(encoding='utf8'))
def write_text(p,s):p.write_bytes(s.encode('utf8'))
def json_write(p,x):write_text(p,json.dumps(x,indent=2,ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--repair',action='store_true');a=p.parse_args()
    prior=a.previous.resolve();out=a.out.resolve()
    assert prior.is_relative_to(BASE.resolve()) and out.is_relative_to(BASE.resolve()) and not out.exists()
    prev=prior/'proposal'
    ad=BASE/'material_apprentice_local_adapter';observed=BASE/'blind_T01_observed'
    mdir=BASE/'local_open_program_model';mdl=mdir/'Qwen3VL-4B-Instruct-Q4_K_M.gguf';runtime=mdir/'runtime';exe=runtime/'llama-server.exe'
    assert sha(mdl)==MODEL_SHA and sha(ad/'local_two_stage_apprentice.py')==ADAPTER_SHA
    receipt=load(observed/'source_only_observation_receipt.json');assert receipt['sealed_truth_commitment_sha']==COMMITMENT
    adm=load(prior/'admission.json');assert adm['source_commitment']==COMMITMENT and adm['actual_model_sha']==MODEL_SHA
    assert adm['actual_preview_sha']==receipt['actual_preview_sha']
    assert (prev/'stage1_response.json').is_file() and (prev/'stage2_request.json').is_file()
    stage1=load(prev/'stage1_response.json');procedure=(prev/'procedure.txt').read_text('utf8')
    assert stage1['choices'][0]['message']['content'].replace('\r\n','\n')==procedure
    messages=load(prev/'stage2_request.json')
    assert messages[1]['content']=='Procedure:\n'+procedure
    # Official code/compiler adapter bytes and known original schema.
    spec=importlib.util.spec_from_file_location('official_adapted_apprentice',ad/'local_two_stage_apprentice.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter);sc=adapter.schema(ad/'source')
    assert json.loads(json.dumps(sc))==load(prev/'original_allowed_schema.json')
    error=None
    if a.repair:
        raw=load(prev/'stage2_response.json')['choices'][0]['message']['content']
        code=adapter.clean_code(raw);assert (prev/'candidate_unvalidated.py').read_text('utf8')==code
        try:adapter.check_code(code,sc)
        except (ValueError,SyntaxError) as exc:error=f'{type(exc).__name__}: {exc}'
        else:raise RuntimeError('existing original candidate passed; must not repair')
        messages += [{'role':'assistant','content':raw}, {'role':'user','content':'Your previous returned code failed the actual original DSL static validator: '+error+'. Correct only the code, preserving the previously inferred physical procedure, and use the exact API and output requirements above.'}]
    else:
        assert not (prev/'stage2_response.json').is_file(),'existing response; only explicitly justified repair permitted'
    with gpu_lock('oegproc-local-blind-program-compiler',timeout_sec=2):
        before=gpu();free=before[2];ram=psutil.virtual_memory().available/2**20
        assert ram>4600 and free>1200
        # The actual compiler prompt includes the full original example and typed
        # schema (~39k chars). Use larger context only for this text-only call.
        # F16 KV for 24k tokens is ~3.4GiB total; bound GPU layers by actual free.
        ngl=24 if free>=5900 else 20 if free>=4800 else 12 if free>=3600 else 6 if free>=2300 else 0
        if before[0]>90:ngl=0
        port=18361
        with socket.socket() as probe:assert probe.connect_ex(('127.0.0.1',port))!=0
        env=os.environ.copy();env['PYTHONUTF8']='1'
        for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(k,None)
        srv=[str(exe),'-m',str(mdl),'--host','127.0.0.1','--port',str(port),'--no-webui','--alias','local-qwen3-vl','--ctx-size','24576','--batch-size','128','--ubatch-size','64','--threads','3','--threads-batch','3','--parallel','1','--n-gpu-layers',str(ngl),'--fit','off','--cache-ram','0']
        out.mkdir();json_write(out/'compiler_request.json',messages)
        json_write(out/'admission.json',{'source_commitment':COMMITMENT,'previous_stage1_sha':sha(prev/'stage1_response.json'),'previous_stage2_request_sha':sha(prev/'stage2_request.json'),'adapter_sha':ADAPTER_SHA,'actual_model_sha':MODEL_SHA,'actual_GPU_before':before,'host_available_MiB':ram,'gpu_layers':ngl,'repair_reason':error,'server_command':srv,'scope':'Actual larger text-only compiler context; never repeat image inference or introduce author truth; one exact validation correction if requested.'})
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
