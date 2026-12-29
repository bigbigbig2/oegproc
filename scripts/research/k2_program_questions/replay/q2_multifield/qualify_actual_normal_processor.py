"""One frozen training-only Normal map; audit installed HF image patchify, no model/GPU.
Unknown source layout fails closed to source/tensor evidence, not a guessed inversion.
"""
import argparse,ast,hashlib,inspect,json,os,sys,textwrap
from pathlib import Path
from qualify_qwen2b_qlora_one_step import verified,load,dump,sha
from dag52_training_input import DAG_PLAN_SHA,DAG_COLLATOR_SHA,verify_collator_metadata
STAGE_SHA='0b554b944fc32b937e3fcd3b923f5ea1ca8c1e9b69a4d8255caee348fef09906'

def H(x):return hashlib.sha256(x).hexdigest()
def arguments(call):
    a=call.args
    return a[0].elts if len(a)==1 and isinstance(a[0],(ast.Tuple,ast.List)) else a

def match_layout(src):
    # Verify both original split shape and original permutation from real installed source;
    # only recognize the exact Qwen spatial/temporal patch layout, no search over permutations.
    tree=ast.parse(textwrap.dedent(src));nodes=list(ast.walk(tree))
    def norm(x):return ast.unparse(x).replace(' ','')
    wanted=['grid_t','temporal_patch_size','channel','grid_h//merge_size','merge_size','patch_size','grid_w//merge_size','merge_size','patch_size']
    shapes=[];perms=[]
    for n in nodes:
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute):continue
        arg=arguments(n);a=[norm(v) for v in arg]
        if n.func.attr in ('reshape','view'):
            a=['channel' if q in ('channels','num_channels') else q for q in a]
            if a[-9:]==wanted and (len(a)==9 or len(a)==10 and a[0] in ('batch_size','num_images','B','-1')):shapes.append((len(a),n))
        if n.func.attr in ('permute','transpose') and all(isinstance(v,ast.Constant) and isinstance(v.value,int) for v in arg):
            p=[v.value for v in arg]
            if p in ([0,3,6,4,7,2,1,5,8],[0,1,4,7,5,8,3,2,6,9]):perms.append((len(p),p,n))
    matched=[(s,p,m) for d,s in shapes for e,p,m in perms if d==e and getattr(s,'lineno',0)<=getattr(m,'lineno',0) and ast.unparse(s.func.value)==ast.unparse(m.func.value)]
    if len(matched)!=1:return None
    s,p,m=matched[0];return {'split':ast.unparse(s),'permutation':ast.unparse(m),'axis_order':p}

def main():
    a=argparse.ArgumentParser()
    for k in ('plan','collator','staged','out'):a.add_argument('--'+k,type=Path,required=True)
    x=a.parse_args();assert not x.out.exists() and sha(x.plan)==DAG_PLAN_SHA and sha(x.collator)==DAG_COLLATOR_SHA
    assert sha(x.staged/'output_connected/dag_staged_inference.py')==STAGE_SHA
    model,deps,_=verified(False);sys.path.insert(0,str(deps));sys.path.insert(0,str(x.staged/'output_connected'))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    import torch,numpy as np,transformers
    from PIL import Image
    from transformers import AutoProcessor
    from dag_staged_inference import original_source_prompt
    torch.set_num_threads(2);plan=load(x.plan);ct=load(x.collator);verify_collator_metadata(plan,ct)
    root=Path(plan['actual_data_path']).resolve();name=min((n for n,r in plan['samples'].items() if 'normal' in r['native_fields']),key=lambda n:(-plan['samples'][n]['full_image_count'],n));r=plan['samples'][name]
    fp=(root/r['source_full_relative']).resolve();assert fp.is_relative_to(root) and sha(fp)==r['source_full_sha'];s=load(fp);imgs=[]
    for im in s['images']:
        p=Path(im['path']);assert sha(p)==im['sha256']
        with Image.open(p) as pic:
            assert pic.mode=='RGB'
            if 'raw_RGB_sha256' in im:assert pic.size==(512,512) and H(pic.tobytes())==im['raw_RGB_sha256']
            imgs.append(pic.copy())
    idx=[i for i,im in enumerate(s['images']) if im.get('property')=='normal' and 'raw_RGB_sha256' in im];assert len(idx)==1;idx=idx[0]
    proc=AutoProcessor.from_pretrained(str(model),local_files_only=True);ip=proc.image_processor
    text=original_source_prompt(proc,s['prompt'],imgs);inputs=proc(text=[text],images=imgs,return_tensors='pt',add_special_tokens=False)
    grids=inputs['image_grid_thw'].tolist();pv=inputs['pixel_values'].detach().cpu().contiguous();sizes=[t*h*w for t,h,w in grids];offset=sum(sizes[:idx]);segment=pv[offset:offset+sizes[idx]].contiguous();assert sum(sizes)==pv.shape[0] and len(grids)==len(imgs)
    cr=next(t for t in ct['rows'] if t['arm']=='matched_full' and t['target']==name);assert grids==cr['actual_image_grid_thw']
    info={'scope':'Actual official processor tensor integrity only, not visual encoder or product quality. No model weights, evaluator, anonymous inputs or GPU.','actual_sample':name,'actual_image_index_zero_based':idx,'actual_source_png_sha':s['images'][idx]['sha256'],'actual_source_RGB_sha':H(imgs[idx].tobytes()),'transformers_version':transformers.__version__,'processor_class':f'{type(ip).__module__}.{type(ip).__qualname__}','image_grid_thw':grids,'pixel_values_shape':list(pv.shape),'pixel_values_dtype':str(pv.dtype),'pixel_values_sha':H(pv.numpy().tobytes()),'normal_segment_shape':list(segment.shape),'normal_segment_sha':H(segment.numpy().tobytes()),'normal_segment_offset_rows':offset,'source_text_sha':H(text.encode()),'actual_processor_attributes':{k:getattr(ip,k,None) for k in ('patch_size','temporal_patch_size','merge_size','image_mean','image_std','do_rescale','rescale_factor','do_normalize','do_resize')},'source_methods':[]}
    found=[]
    for method in ('_preprocess','preprocess','patchify'):
        f=getattr(ip,method,None)
        if f is None:continue
        try:src=inspect.getsource(f);path=Path(inspect.getsourcefile(f));loc=inspect.getsourcelines(f)[1]
        except (TypeError,OSError):continue
        match=match_layout(src);entry={'method':method,'qualname':f.__qualname__,'file_name':path.name,'file_sha':sha(path),'method_source_sha':H(src.encode()),'first_line':loc,'source_evidence_lines':[line.strip() for line in src.splitlines() if any(q in line for q in ('patches','normalize','rescale','grid_h','grid_w','reorder_images'))],'recognized_layout':match};info['source_methods'].append(entry)
        if match:found.append(match)
    info['status']='ACTUAL_PROCESSOR_TENSOR_EVIDENCE_INVERSION_UNQUALIFIED'
    if transformers.__version__=='4.57.6' and len(found)==1:
        t,h,w=grids[idx];p=int(ip.patch_size);q=int(ip.temporal_patch_size);m=int(ip.merge_size);perm=found[0]['axis_order'];shape=[t,q,3,h//m,m,p,w//m,m,p]
        if len(perm)==10:shape.insert(0,1)
        if (t,h*p,w*p)==(1,512,512) and h%m==w%m==0 and segment.shape==(t*h*w,3*q*p*p):
            inverse=[perm.index(i) for i in range(len(perm))];raw=segment.reshape([shape[i] for i in perm]).permute(inverse).contiguous().reshape(t*q,3,h*p,w*p).double()
            if ip.do_normalize:raw=raw*torch.tensor(ip.image_std,dtype=torch.float64)[None,:,None,None]+torch.tensor(ip.image_mean,dtype=torch.float64)[None,:,None,None]
            if ip.do_rescale:raw=raw/float(ip.rescale_factor)
            rec=raw.permute(0,2,3,1).numpy();src=np.asarray(imgs[idx],dtype=np.float64);err=rec-src[None];quant=np.clip(np.rint(rec),0,255).astype(np.uint8)
            def energy(v):return float((np.mean(np.diff(v,axis=0)**2)+np.mean(np.diff(v,axis=1)**2))/2)
            def gradient_error(v):return float((np.mean((np.diff(v,axis=0)-np.diff(src,axis=0))**2)+np.mean((np.diff(v,axis=1)-np.diff(src,axis=1))**2))/2)
            info.update(status='ACTUAL_PROCESSOR_INVERSE_MEASURED',actual_inverse_order=inverse,actual_inverse_shape=shape,actual_source_gradient_energy_RGB8_units_squared=energy(src),actual_frame_results=[dict(frame=i,reconstructed_RGB_sha=H(quant[i].tobytes()),RGB8_exact_fraction=float(np.mean(quant[i]==src)),raw_max_abs_code_error=float(np.max(np.abs(err[i]))),raw_mean_abs_code_error=float(np.mean(np.abs(err[i]))),reconstructed_gradient_energy_RGB8_units_squared=energy(rec[i]),gradient_residual_energy_RGB8_units_squared=gradient_error(rec[i])) for i in range(t*q)])
    x.out.parent.mkdir(parents=True,exist_ok=True);dump(x.out,info);print('ACTUAL_NORMAL_PROCESSOR_RECEIPT',sha(x.out),info['status'],flush=True)
if __name__=='__main__':main()
