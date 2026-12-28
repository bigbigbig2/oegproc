"""Full native source leaf segmentation qualification; original SAM2 AMG with real overlapping native tiles and per-tile receipts."""
from pathlib import Path
import sys,json,subprocess,time,hashlib,os
import numpy as np,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];OLD=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';W=ROOT/'artifacts/tmp_probes/k2_leaf_pose_20261228';R=ROOT/'artifacts/gate_reports/k2_leaf_pose_20261228'
sys.path[:0]=[str(OLD/'deps'),str(OLD/'sam2'),str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv')]
from common import restrict_cpu,sha,write_json
restrict_cpu();cv2.setNumThreads(2)
from oegproc.bc_tail import gpu_lock
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.utils.amg import rle_to_mask
import torch
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='dd9665a';LOCK='5439a48143d539a2119fe3ddd05e09ccdc2b199ad509194bb748b064c425c208'
def gpu_status():
    v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',');return int(v[0]),int(v[1])
def initial_idle():
    u,m=gpu_status();return u<=12 and m<2500
def main():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(b)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(b)
    ckpt=OLD/'sam2.1_hiera_tiny.pt';assert sha(ckpt)=='7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
    assert subprocess.check_output(['git','-c',f'safe.directory={(OLD/"sam2").as_posix()}','-C',str(OLD/'sam2'),'rev-parse','HEAD'],text=True).strip()=='2b90b9f5ceec907a1c18123530e92e794ad901a4'
    fp=ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds';raw=np.array(Image.open(fp).convert('RGBA'));truth=raw[:,:,3]>=128
    assert truth.shape==(4096,4096)
    if not initial_idle():
        write_json(R/'paused_gpu.json',dict(status='GPU_BUSY_BEFORE_ACQUIRE',gpu=gpu_status()));return
    base=gpu_status()[1];rows=[];model=None
    with gpu_lock('oegproc-k2-leaf-source-pose',timeout_sec=10):
        if not initial_idle():return
        torch.set_num_threads(2);model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(ckpt),device='cuda',apply_postprocessing=False)
        amg=SAM2AutomaticMaskGenerator(model,points_per_side=32,points_per_batch=32,pred_iou_thresh=.8,stability_score_thresh=.95,crop_n_layers=1,output_mode='uncompressed_rle')
        for y in range(0,4096,1024):
          for x in range(0,4096,1024):
            name=f'tile_{x}_{y}';rep=R/f'{name}.json';w=W/name;w.mkdir(exist_ok=True)
            if rep.is_file():rows.append(json.loads(rep.read_text('utf8')));continue
            if not truth[y:y+1024,x:x+1024].any():
                row=dict(core=[x,y],status='SOURCE_EMPTY',accepted=0);write_json(rep,row);rows.append(row);continue
            torch.cuda.synchronize();time.sleep(.8);u,mem=gpu_status();own=torch.cuda.memory_reserved()//1048576
            # Any unexpected external load or memory jump: release only our model and lock.
            if mem-own>base+700 or u>40:
                write_json(R/'paused_gpu.json',dict(status='YIELDED_TO_EXTERNAL_GPU_WORK',completed_cores=len(rows),gpu=[u,mem],our_reserved_MB=own,baseline_MB=base));del amg,model;torch.cuda.empty_cache();return
            x0=max(0,x-64);y0=max(0,y-64);X=min(4096,x+1024+64);Y=min(4096,y+1024+64)
            mask=truth[y0:Y,x0:X];im=raw[y0:Y,x0:X,:3].copy();im[~mask]=40
            t0=time.perf_counter()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):masks=amg.generate(im)
            torch.cuda.synchronize()
            accepted=[];blobs=[];offsets=[0];covered=np.zeros(mask.shape,bool)
            for a in masks:
                v=rle_to_mask(a['segmentation']);area=int(v.sum());inter=int((v&mask).sum());bx,by,bw,bh=map(int,a['bbox'])
                if not(64<=area<=20000 and inter/max(1,area)>=.90 and bw>=4 and bh>=4 and max(bw,bh)<=260):continue
                mx=bx+bw*.5+x0;my=by+bh*.5+y0
                # unique ownership by source position, not quality.
                if not(x<=mx<x+1024 and y<=my<y+1024):continue
                v&=mask
                yy,xx=np.nonzero(v)
                if len(xx)<64:continue
                l=int(xx.min());r=int(xx.max()+1);top=int(yy.min());bt=int(yy.max()+1);crop=v[top:bt,l:r]
                p=np.packbits(crop,axis=1).tobytes();blobs.append(p);offsets.append(offsets[-1]+len(p));covered|=v
                accepted.append([l+x0,top+y0,r-l,bt-top,area,float(a['predicted_iou']),float(a['stability_score'])])
            np.savez_compressed(w/'accepted_roi_masks.npz',records=np.asarray(accepted,np.float64).reshape(-1,7),offsets=np.array(offsets,np.uint32),bits=np.frombuffer(b''.join(blobs),np.uint8),source_rect=np.array([x0,y0,X,Y]),core=np.array([x,y]))
            write_json(w/'actual_author_raw_RLE.json',[dict(segmentation=a['segmentation'],bbox=list(map(float,a['bbox'])),predicted_iou=float(a['predicted_iou']),stability_score=float(a['stability_score'])) for a in masks])
            row=dict(status='ACTUAL_SOURCE_TILE',core=[x,y],source_rect=[x0,y0,X,Y],source_core_foreground=int(truth[y:y+1024,x:x+1024].sum()),actual_raw_masks=len(masks),accepted=len(accepted),coverage_core_fraction=float((covered[y-y0:y-y0+1024,x-x0:x-x0+1024]&truth[y:y+1024,x:x+1024]).sum()/truth[y:y+1024,x:x+1024].sum()),elapsed_seconds=time.perf_counter()-t0,peak_allocated_B=int(torch.cuda.max_memory_allocated()),actual_roi_sha256=sha(w/'accepted_roi_masks.npz'),raw_rle_sha256=sha(w/'actual_author_raw_RLE.json'))
            write_json(rep,row);rows.append(row);print(name,row['accepted'],round(row['coverage_core_fraction'],3),round(row['elapsed_seconds'],1),flush=True);write_json(R/'partial_progress.json',dict(completed_cores=len(rows),rows=rows))
        del amg,model;torch.cuda.empty_cache()
    # Source-only union coverage and boundary source footprint; all masks paid later only through explicit event records.
    union=np.zeros(truth.shape,bool)
    for row in rows:
        if row['status']!='ACTUAL_SOURCE_TILE':continue
        x,y=row['core'];q=np.load(W/f'tile_{x}_{y}'/'accepted_roi_masks.npz')
        for i,rec in enumerate(q['records']):
            l,top,w,h=map(int,rec[:4]);n=(w+7)//8;arr=q['bits'][q['offsets'][i]:q['offsets'][i+1]].reshape(h,n)
            union[top:top+h,l:l+w]|=np.unpackbits(arr,axis=1,count=w).astype(bool)
    boundary=truth&(cv2.distanceTransform(truth.astype(np.uint8),cv2.DIST_L2,5)<=16)
    result=dict(status='ACTUAL_FULL_SOURCE_SEGMENTATION_QUALIFICATION_NOT_CODEC',source_sha256=sha(fp),author_revision='2b90b9f5ceec907a1c18123530e92e794ad901a4',checkpoint_sha256=sha(ckpt),rows=rows,total_accepted=sum(r['accepted'] for r in rows),foreground_fraction=int((union&truth).sum())/int(truth.sum()),boundary_fraction=int((union&boundary).sum())/int(boundary.sum()),source_foreground=int(truth.sum()),source_boundary=int(boundary.sum()),source_decoding_not_part_of_stream=True)
    np.save(W/'source_analysis_union.npy',union);write_json(R/'segmentation_summary.json',result);print('C15_SOURCE_DONE',result['total_accepted'],result['foreground_fraction'],result['boundary_fraction'],flush=True)
if __name__=='__main__':main()
