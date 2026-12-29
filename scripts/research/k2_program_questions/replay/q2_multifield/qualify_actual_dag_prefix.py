"""One actual train-only source, both compact/full. No model weights or GPU."""
import argparse,io,json,sys,os,hashlib
from pathlib import Path
from qualify_qwen2b_qlora_one_step import verified,load,dump,sha,BASE
from dag52_training_input import DAG_PLAN_SHA,DAG_COLLATOR_SHA,verify_collator_metadata
STAGE_SRC_SHA='0b554b944fc32b937e3fcd3b923f5ea1ca8c1e9b69a4d8255caee348fef09906'
def main():
 a=argparse.ArgumentParser()
 for k in ('plan','collator','staged','out'):a.add_argument('--'+k,type=Path,required=True)
 x=a.parse_args();assert sha(x.plan)==DAG_PLAN_SHA and sha(x.collator)==DAG_COLLATOR_SHA
 assert sha(x.staged/'output_connected/dag_staged_inference.py')==STAGE_SRC_SHA
 model,deps,_=verified(False);sys.path.insert(0,str(deps));sys.path.insert(0,str(x.staged/'output_connected'))
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 import torch
 from PIL import Image
 from transformers import AutoProcessor
 from dag_staged_inference import actual_multimodal_identity,image_invariants,original_source_prompt
 import qualify_node_record as dag
 torch.set_num_threads(2);proc=AutoProcessor.from_pretrained(str(model),local_files_only=True);plan=load(x.plan);ct=load(x.collator);verify_collator_metadata(plan,ct)
 root=Path(plan['actual_data_path']).resolve()
 # Fixed max-image source (ties lexical); stress actual six-image prefill without selecting on model outcome.
 name=min(plan['samples'],key=lambda n:(-plan['samples'][n]['full_image_count'],n));r=plan['samples'][name]
 label=(root/r['target_relative']).read_bytes();assert hashlib.sha256(label).hexdigest()==r['code_sha'];rows=[]
 for mode in ('compact','full'):
  fp=root/r[f'source_{mode}_relative'];assert sha(fp)==r[f'source_{mode}_sha'];s=load(fp);imgs=[]
  for im in s['images']:
   path=Path(im['path']);assert sha(path)==im['sha256']
   with Image.open(path) as pic:
    assert pic.mode=='RGB'
    if 'raw_RGB_sha256' in im:assert hashlib.sha256(pic.tobytes()).hexdigest()==im['raw_RGB_sha256']
    imgs.append(pic.copy())
  base=original_source_prompt(proc,s['prompt'],imgs);prefix='';baseline=None;state=None;types=None
  for stage,b,grammar in dag.stage_iter(label):
   text=base+prefix;inp=proc(text=[text],images=imgs,return_tensors='pt',add_special_tokens=False);identity=actual_multimodal_identity(inp,text,proc,imgs,torch);now=image_invariants(identity)
   if baseline is None:baseline=now
   assert now==baseline
   rows.append(dict(mode=mode,stage=stage,actual_expanded_text_equal=True,image_identity_equal_first=now==baseline,actual_identity=identity))
   v=dag.a.strict_json(b)
   if stage=='count':state=dag.a.ConnectedState(v);prefix=b.decode()+'\n['
   elif stage=='types':types=dag.check_types(v,state.N);prefix+=b.decode()+',['
   else:
    i=len(state.nodes);dag.consume_row(state,types[i],v,types[i+1:]);prefix+=b.decode()+(',' if len(state.nodes)<state.N else ']]')
  assert prefix.encode()==label
  arm='matched_compact' if mode=='compact' else 'matched_full';cr=next(t for t in ct['rows'] if t['arm']==arm and t['target']==name);rr=next(t for t in rows if t['mode']==mode and t['stage']=='count')
  assert rr['actual_identity']['image_grid_thw']==cr['actual_image_grid_thw'] and rr['actual_identity']['input_token_count']==cr['actual_masked_prompt_tokens']
 x.out.parent.mkdir(parents=True,exist_ok=True);assert not x.out.exists()
 dump(x.out,dict(status='ACTUAL_DAG_TRAIN_ONLY_PREFIX_QUALIFICATION',plan_sha=DAG_PLAN_SHA,collator_sha=DAG_COLLATOR_SHA,stage_source_sha=STAGE_SRC_SHA,actual_train_root=name,actual_complete_prefix_checks=len(rows),rows=rows,scope='Actual official processor only, no model weights, no heldout, no GPU. Same max-image training-only record compact/full, exact stage text and source visual identities.'))
 print('ACTUAL_PREFIX_RECEIPT',sha(x.out),flush=True)
if __name__=='__main__':main()
