"""Qualify real, pinned upstream auto-program tools; no fake generator or import-time downloads."""
import importlib.util,platform,shutil,subprocess,sys
from common import ROOT,WORK,REPORT,setup,sha,write_json


def check_repo(name,paths):
    p=ROOT/'open_source_refs'/name
    return {'repo':str(p),'origin':subprocess.check_output(['git','remote','get-url','origin'],cwd=p,text=True).strip(),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip(),
            'source_hashes':{f:sha(p/f) for f in paths}}


def main():
    setup()
    p=ROOT/'open_source_refs/VLMaterial';dp=ROOT/'open_source_refs/DiffPPTBF'
    v=check_repo('VLMaterial',['LICENSE','environment.yml','llava_hf/inference.py','llava_hf/model.py','llava_hf/scripts/eval_sllm_p10.sh'])
    d=check_repo('diffmat',['LICENSE','environment.yml','test/test_optimizer.py','diffmat/translator/external_input.py'])
    b=check_repo('DiffPPTBF',['LICENSE','estimation1/predict.py','estimation2/jax_pptbf_launcher.py','estimation2/requirements.txt'])
    v.update(license='MIT',actual_model='LLaVA-NeXT Llama3 8B; from_pretrained(attn_implementation=flash_attention_2, torch_dtype=auto, device_map=device) and local LoRA checkpoint; native author inference calls Linux Infinigen Blender through subprocess and EEVEE display',
             author_dependency_source='environment.yml pins Linux Python3.10 Torch2.4.1 CUDA11.8; eval_sllm_p10.sh 8 CUDA workers; README links pretrained checkpoint to Google Drive, 48GB VRAM recommendation is for fine tuning, not inference',
             local_checkpoints=(p/'llava_hf/checkpoints').is_dir(),local_infinigen_blender=(p/'infinigen/blender/blender').is_file(),
             qualification='BLOCKED_ORIGINAL_RUNTIME: no checkpoint, no author Blender/Linux runtime; original 8B full 16-bit weights alone approximately 16GB before inference overhead, above local RTX5060 8151MiB. Quantized/offload or Linux build requires separate faithful port and validation; not claimed as impossible.')
    d.update(license='Adobe/MIT research license',actual_input='test/test_optimizer.py requires input SBS graph; only optimizes continuous parameters; translator ExtInputGenerator calls sbscooker and sbsrender for external noise inputs',qualification='NOT_OPEN_GRAPH_SEARCH; no local Adobe SAT path verified, no graph candidate inferred from asset. Eligible as optimizer after graph generation, not replacement for author VLMaterial.')
    b.update(actual_weights=[str(f.relative_to(dp)) for f in dp.rglob('*.h5')],actual_requirements='estimation1/predict.py Tensorflow loads complete_withoutAlpha.h5 and alpha.h5; estimation2 uses JAX/pyopencl, flax0.6.9 and NumPy1.22.2',qualification='BLOCKED_AUTHORS_PIPELINE_DEPENDENCIES_AND_WEIGHTS; cellular binary structure inference, not general PBR open graph search')
    r={'python':sys.version,'platform':platform.platform(),'local_modules':{n:bool(importlib.util.find_spec(n)) for n in ['transformers','flash_attn','peft','accelerate','taichi','bpy','jax','tensorflow','pyopencl']},
       'local_tools':{n:shutil.which(n) for n in ['blender','matlab','sbsrender','sbscooker']},
       'gpu_observed':'RTX 5060 Windows driver 8151 MiB total; later explicitly allowed by user when idle; no GPU memory claim from an A1 inference run.',
       'vlmaterial':v,'diffmat':d,'diffpptbf':b,
       'status':'QUALIFIED_SOURCE_AND_ENVIRONMENT_ONLY; NO A1 ACTUAL MATERIAL CODESTREAM OR VISUAL QUALITY RESULT',
       'next':'Use original pretrained VLMaterial in isolated author-compatible Linux environment with sufficient inference memory (or separately verified quantized/offloaded author code), generate graphs from actual diverse source PBR appearances; serialize complete executable graph/resources, native source-free decode and judge under present budget. Don’t repeat template scans or label unavailable mechanism as disproven.'}
    write_json(REPORT/'a1_qualification.json',r)
    print(v['commit'],d['commit'],b['commit']);print(r['status'])

if __name__=='__main__':main()
