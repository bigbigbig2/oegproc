"""Original SAM2.1 Hiera Tiny automatic segmentation on highest-occupancy native atlas tile; encoder evidence only. No trained state ships."""
import sys,time,os,json,subprocess,hashlib
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--crop-layers',type=int,choices=[0,1],default=0);args=parser.parse_args();suffix='' if args.crop_layers==0 else '_multiscale'
from pathlib import Path
import numpy as np,cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_coherent_instances_20261228';R=ROOT/'artifacts/gate_reports/k2_coherent_instances_20261228'
sys.path[:0]=[str(W/'deps'),str(W/'sam2'),str(ROOT/'src'),str(ROOT/'scripts/research/k2_upv')]
from common import restrict_cpu,sha,write_json
restrict_cpu();cv2.setNumThreads(2)
from oegproc.bc_tail import gpu_lock
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.utils.amg import rle_to_mask
import torch
P=ROOT/'datasets/bistro/objects/natural/bushes/buxus/buxus_diff.dds';raw=np.array(Image.open(P).convert('RGBA'));N=raw.shape[0];assert raw.shape==(4096,4096,4)
alpha=raw[:,:,3]>=128; tiles=[(int(alpha[y:y+1024,x:x+1024].sum()),x,y) for y in range(0,N,1024) for x in range(0,N,1024)]
# Select highest occupied actual native crop, no hand-positioned prompts. Use author default AMG density/thresholds.
_,x,y=max(tiles); src=raw[y:y+1024,x:x+1024,:3].copy(); truth=alpha[y:y+1024,x:x+1024].copy(); src[~truth]=40
Image.fromarray(src).save(R/'sam2_source_tile.png');ckpt=W/'sam2.1_hiera_tiny.pt'; assert sha(ckpt)=='7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
# Check device availability before entering lock, do not steal from other user tasks.
def idle():
 p=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(','); return int(p[0])<=12 and int(p[1])<2500
if not idle():raise SystemExit('GPU busy; do not occupy.')
torch.set_num_threads(2)
t0=time.perf_counter()
with gpu_lock('oegproc-k2-sam2-instance',timeout_sec=10):
 if not idle():raise SystemExit('GPU is busy after acquiring lock')
 model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(ckpt),device='cuda',apply_postprocessing=False)
 # SAM2.1 author implementation, no custom predictor; smaller batch limits memory, not algorithmic resolution.
 amg=SAM2AutomaticMaskGenerator(model,points_per_side=32,points_per_batch=32,pred_iou_thresh=.8,stability_score_thresh=.95,crop_n_layers=args.crop_layers,output_mode='uncompressed_rle')
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): masks=amg.generate(src)
 peak=torch.cuda.max_memory_allocated();del amg,model;torch.cuda.empty_cache()
print('SAM2 raw masks',len(masks),'time',time.perf_counter()-t0,flush=True)
covered=np.zeros(truth.shape,bool); leafcov=np.zeros(truth.shape,bool); rows=[]; accepted=[]
for a in masks:
 m=rle_to_mask(a['segmentation']); assert m.shape==truth.shape
 inter=int((m&truth).sum()); area=int(m.sum()); prec=inter/max(area,1); xx,yy,ww,hh=map(int,a['bbox'])
 # Leaf-scale source witness: area range based on actual source image microscopic leaves, broad cluster masks reported separately.
 is_leaf=64<=area<=20_000 and prec>=.90 and ww>=4 and hh>=4 and max(ww,hh)<=260
 if prec>=.90:covered|=m
 if is_leaf:leafcov|=m; accepted.append(m)
 rows.append(dict(bbox=[xx,yy,ww,hh],actual_area=area,source_foreground_fraction=prec,predicted_iou=float(a['predicted_iou']),stability=float(a['stability_score']),leaf_scale_candidate=is_leaf))
vis=src.copy();vis[truth&~leafcov]=(210,40,60); vis[leafcov&~truth]=(40,100,220); Image.fromarray(vis).save(R/('sam2_leaf_coverage_overlay'+suffix+'.png'))
# Store actual model output and accepted encoder masks for independent reuse fitting if useful. No source mask ships to decoder.
write_json(W/('sam2_raw_rle'+suffix+'.json'),[dict(segmentation=a['segmentation'],bbox=list(map(float,a['bbox'])),predicted_iou=float(a['predicted_iou']),stability_score=float(a['stability_score'])) for a in masks]);
if accepted:np.savez_compressed(W/('sam2_accepted_masks'+suffix+'.npz'),masks=np.packbits(np.stack(accepted),axis=2),offset=np.array([x,y]),shape=np.array(truth.shape))
report=dict(status='ACTUAL_SAM2_MASK_WITNESS_NOT_COMPRESSED_CANDIDATE',sam2_commit='2b90b9f5ceec907a1c18123530e92e794ad901a4',checkpoint_sha256=sha(ckpt),checkpoint_bytes=ckpt.stat().st_size,device=torch.__version__,crop_n_layers=args.crop_layers,crop_origin=[x,y],crop_resolution=[1024,1024],native_foreground=int(truth.sum()),masks=len(masks),accepted_leaf_scale=len(accepted),all_precise_union_foreground_fraction=int((covered&truth).sum())/int(truth.sum()),leaf_candidate_union_foreground_fraction=int((leafcov&truth).sum())/int(truth.sum()),leaf_false_pixel_fraction=int((leafcov&~truth).sum())/(int(leafcov.sum()) or 1),gpu_peak_B=int(peak),elapsed_s=time.perf_counter()-t0,raw_rows=rows,note='Model output is encoder analysis only; source alpha used for mask precision measurement, never provided to decoder. No claimed compression, visual verdict, or scene-level acceptance.')
write_json(R/('sam2_witness'+suffix+'.json'),report);print({k:v for k,v in report.items() if k not in ('raw_rows','note')},flush=True)