"""Actual no-API local VLM proposal; only anonymous fields and verified author adapter."""
import argparse,hashlib,http.client,json,os,pathlib,socket,subprocess,sys,time
from contextlib import contextmanager
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
BASE=ROOT/'artifacts/tmp_probes/k2_multifield_proposals_20261229'
sys.path.insert(0,str(ROOT/'artifacts/tmp_probes/k2_hierarchical_tokens_20261229/deps'))
sys.path.insert(0,str(ROOT/'src'))
import psutil
from oegproc.bc_tail import gpu_lock

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n','utf8')
def gpu():
    q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],creationflags=subprocess.CREATE_NO_WINDOW,text=True,timeout=6).strip().splitlines()[0]
    return [float(v.strip()) for v in q.split(',')]
def get_local(port,path,timeout=2):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:c.request('GET',path);r=c.getresponse();return r.status,r.read()
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--ctx-size',type=int,choices=(8192,16384),default=8192);a=p.parse_args();out=a.out.resolve();assert out.is_relative_to(BASE.resolve()) and not out.exists()
    modeldir=BASE/'local_open_program_model';ad=BASE/'material_apprentice_local_adapter';ob=BASE/'blind_T01_observed';obs=json.loads((ob/'source_only_observation_receipt.json').read_text('utf8'));m=json.loads((ob/'manifest.json').read_text('utf8'))
    assert obs['sealed_truth_commitment_sha']==m['sealed_truth_commitment_sha256']=='c004618b89a5aa295ea821976ac40a86f762358d6d4c0493a54f2085ad438625'
    preview=ob/'anonymous_T01_source_fields_preview.png';assert sha(preview)==obs['actual_preview_sha'];assert sha(ad/'local_two_stage_apprentice.py')=='419b61386812af02fafb457f0335b8463199312c699e560adc30d47ea35e09a3'
    model=modeldir/'Qwen3VL-4B-Instruct-Q4_K_M.gguf';mm=modeldir/'mmproj-Qwen3VL-4B-Instruct-F16.gguf'
    assert sha(model)=='66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a' and sha(mm)=='256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331'
    assert sha(modeldir/'llama-b9000-bin-win-vulkan-x64.zip')=='6900d078dc7b7ddcb7f56a5db7eee14e82b68854dabec9f0cd12124f98c63812';runtime=modeldir/'runtime';exe=runtime/'llama-server.exe';assert exe.is_file()
    # Derive prompt solely from genuine anonymous delivered observations.
    stats={k:{'mean':[round(x,5) for x in v['mean']], 'std':[round(x,5) for x in v['std']], 'p01_p50_p99':[[round(x,5) for x in row] for row in v['p01_p50_p99']]} for k,v in obs['source_only_descriptive_statistics'].items()}
    description=('Anonymous native 1024 material, target visual equivalence of the six labeled fields. Use a real procedural program with no baked image references. Base color image is sRGB DISPLAY only; all source means below are actual LINEAR values. Normal is encoded tangent RGB [0,1], scalar maps raw no contrast remapping. The independent source uses metric plane UV[0,2]^2 and Blender original PBR bake. Distinct Principled specular, coat weight and coat roughness outputs are provided; preserve them where supported instead of treating them as albedo; metal=0, alpha=1, transmission=0, subsurface=0, sheen=0, IOR=1.5. Neutral AO absent. All numbers below are source-derived observations, not hidden author parameters. Visual structure and physical response matter more than matching every stochastic texel. Source-only statistics: '+json.dumps(stats,separators=(',',':')))
    with gpu_lock('oegproc-local-blind-program-proposal',timeout_sec=2):
        before=gpu();free=before[2];host=psutil.virtual_memory().available/2**20
        # User explicitly allows spare GPU even if FunSim runs. Bound offload by
        # actual hardware free memory (not Vulkan's optimistic WDDM budget).
        assert host>4500 and free>1200,'actual total system/headroom too low'
        ngl=28 if free>=5200 else 20 if free>=4100 else 12 if free>=3000 else 6 if free>=1900 else 4 if free>=1600 else 0
        # Actual attempt2: stage1 used 7276/8192 input tokens and was clipped
        # at 916 generated; stage2 exact 10243 input was rejected before inference.
        # Increase context solely to permit the unchanged original two-stage
        # prompts and requested 1600/2400 outputs; reserve larger f16 KV memory.
        if a.ctx_size==16384:
            ngl=28 if free>=5700 else 20 if free>=4700 else 12 if free>=3500 else 6 if free>=2400 else 0
        if before[0]>90:ngl=0
        out.mkdir();port=18361
        with socket.socket() as probe:assert probe.connect_ex(('127.0.0.1',port))!=0,'port already used'
        env=os.environ.copy()
        # Original adapter uses Python's default text encoding; Windows GBK
        # rejected the exact official UTF-8 source file before any model call.
        # Preserve exact upstream/adapter bytes; set Python UTF-8 mode only.
        env['PYTHONUTF8']='1'
        for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(k,None)
        srv=[str(exe),'-m',str(model),'--mmproj',str(mm),'--no-mmproj-offload','--host','127.0.0.1','--port',str(port),'--no-webui','--alias','local-qwen3-vl','--ctx-size',str(a.ctx_size),'--batch-size','128','--ubatch-size','64','--threads','3','--threads-batch','3','--parallel','1','--n-gpu-layers',str(ngl),'--fit','off','--cache-ram','0']
        cmd=[sys.executable,'-X','utf8','-B',str(ad/'local_two_stage_apprentice.py'),'--repo',str(ad/'source'),'--image',str(preview),'--out',str(out/'proposal'),'--port',str(port),'--model','local-qwen3-vl','--source-description',description]
        dump(out/'admission.json',{'source_zip_sha':obs['actual_input_zip_sha'],'source_commitment':obs['sealed_truth_commitment_sha'],'actual_preview_sha':sha(preview),'actual_model_sha':sha(model),'actual_projector_sha':sha(mm),'actual_server_exe_sha':sha(exe),'adapter_sha':sha(ad/'local_two_stage_apprentice.py'),'actual_GPU_before':before,'host_available_MiB':host,'gpu_layers':ngl,'model_scope':'official Apache-2 Qwen3-VL-4B-Instruct Q4_K_M / F16 projector, only offline sender, not shipped weights','server_command':srv,'source_only_description':description,'scope':'Adapted original author two-stage local prompt/typed DSL, no paid API. Frozen candidate AST accepted only, not execution/quality.'})
        t=time.monotonic();server=None;child=None
        with (out/'server.log').open('wb') as sl,(out/'adapter.log').open('wb') as al,(out/'resource.jsonl').open('a',encoding='utf8') as gl:
            try:
                server=subprocess.Popen(srv,cwd=runtime,env=env,stdout=sl,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('LOCAL_MODEL_START',server.pid,'actual_gpu_layers_requested',ngl,flush=True)
                while time.monotonic()-t<140:
                    if server.poll() is not None:raise RuntimeError('local model server exited; see actual server log')
                    try:
                        status,body=get_local(port,'/health')
                        if status==200:break
                    except (OSError,TimeoutError):pass
                    time.sleep(1)
                else:raise RuntimeError('local server did not become ready; preserve log')
                print('LOCAL_MODEL_READY',round(time.monotonic()-t,2),flush=True)
                child=subprocess.Popen(cmd,cwd=ad,env=env,stdout=al,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                while child.poll() is None:
                    q=gpu();ram=psutil.virtual_memory().available/2**20;gl.write(json.dumps({'elapsed_s':time.monotonic()-t,'gpu':q,'host_available_MiB':ram})+'\n');gl.flush()
                    if q[2]<640 or ram<1000:raise RuntimeError('pause own inference for actual user system memory headroom')
                    if time.monotonic()-t>1800:raise RuntimeError('bounded local proposal timeout')
                    time.sleep(4)
                status=child.returncode;dump(out/'run_complete.json',{'actual_elapsed_s':time.monotonic()-t,'actual_adapter_exit_code':status,'actual_candidate_frozen':(out/'proposal'/'frozen_candidate_receipt.json').is_file(),'actual_gpu_end':gpu()});print('LOCAL_PROPOSAL_EXIT',status,flush=True)
            finally:
                for process in (child,server):
                    if process and process.poll() is None:
                        process.terminate()
                        try:process.wait(timeout=10)
                        except subprocess.TimeoutExpired:process.kill();process.wait()

if __name__=='__main__':main()
