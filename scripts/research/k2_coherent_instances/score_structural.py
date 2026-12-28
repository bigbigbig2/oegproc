"""One V2 scoped visual review and original DISTS; additional local stem self-consistency evidence."""
from pathlib import Path
import sys,json,hashlib
from PIL import Image,ImageDraw
import numpy as np
from sprite_structural import ROOT,W,R,V2,Q,composite,sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'))
from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu()
r=json.loads((Q/'summary.json').read_text('utf-8'));v1=json.loads((R/'summary.json').read_text('utf-8'));records=[]
with dists_evaluator(device='cpu',cpu_threads=2) as model:
 for name in ('ordinary','grazing82'):
  a=Q/f'{name}_original_display.png';b=Q/f'{name}_reconstruction_display.png'
  with Image.open(a) as im1,Image.open(b) as im2:rec=model.compare(im1,im2,view=name,display_scale='Whole matched 1024x1024 from native 4096x4096 visible MASK alphaCutoff=.5 over same gray background')
  rec.update(reference=str(a),reconstruction=str(b),reference_sha256=sha(a),reconstruction_sha256=sha(b));records.append(rec);print(name,rec['score'],flush=True)
review={'verdict':'VISIBLE_DEGRADATION','scope':'V2 clearly recovers the long bare-branch topology and removes most spurious leaf clumps seen in V1. The original stem still has fine taper, small terminal leaf details and surface relief that remain weak or flat in the reconstructed stroke. Dense foliage gross tone and broad silhouette remain recognizable, but individual source leaves in coherent stem-attached groups still become smaller repetitive/randomized leaf fragments; grazing highlights and gaps visibly differ. The observed mismatch is semantic/physical appearance, not rejection merely due exact phase. This is one scoped assistant observation of matched full views, not human-certified near-lossless quality.','evidence':[str(Q/'ordinary_AB_display.png'),str(Q/'grazing82_AB_display.png')]};r['dists_quality']=assess_quality(dists_measurements=records,visual_review=review)
r['v1_dists_comparison']={name:{'v1':a['score'],'v2':b['score'],'delta_v2_minus_v1':b['score']-a['score']} for name,a,b in zip(('ordinary','grazing82'),v1['dists_quality']['primary_perceptual_metric']['measurements'],records)}
# Actual additional local page containing author stem strokes, compare to same reconstruction only.
f=V2/'mat207_structural_v2.oegsprite';rect=(1744,960,2032,1248);local,info=composite(f.read_bytes(),rect);a,b,c,d=rect;full=np.load(V2/'decoded.npy',mmap_mode='r')[b:d,a:c];delta=np.abs(local.astype(np.int16)-full.astype(np.int16));info.update(rect=list(rect),exact=bool((delta==0).all()),max_code_delta=int(delta.max()),alpha_mismatch_pixels=int((delta[:,:,9]>0).sum()),local_sha256=hashlib.sha256(local.tobytes()).hexdigest(),full_crop_sha256=hashlib.sha256(full.tobytes()).hexdigest());r['local_stem_page_self_consistency']=info
# Real native bare-stem crop, original / V1 / V2, same size and same display rendering.
x,y,w,h=r['ledger']['author_stem_trace']['stem_bbox'];box=(x,y,x+w,y+h)
for view in ('ordinary','grazing82'):
 paths=[R/f'{view}_original_native.png',R/f'{view}_reconstruction_native.png',Q/f'{view}_reconstruction_native.png'];sheet=Image.new('RGB',(3*w,1000+24),(40,40,40));draw=ImageDraw.Draw(sheet)
 for i,(lab,p) in enumerate(zip(('SOURCE','V1','V2'),paths)):
  with Image.open(p) as im: crop=im.crop(box).resize((w,h//2),Image.Resampling.LANCZOS);sheet.paste(crop,(i*w,24));draw.text((i*w+8,4),lab,fill='white')
 sheet.save(Q/f'{view}_bare_stem_source_v1_v2.png')
r['stem_compare_paths']=[str(Q/f'{view}_bare_stem_source_v1_v2.png') for view in ('ordinary','grazing82')];r['alpha_AB_path']=str(Q/'alpha_AB_display.png');r['actual_native_image_paths']=[str(x) for x in sorted(Q.glob('*_native.png'))];r['image_sha256']=[dict(path=str(x),sha256=sha(x)) for x in sorted(Q.glob('*.png'))];r['actual_source_code']=[dict(path=str(p),sha256=sha(p)) for p in (Path(__file__),Path(__file__).with_name('sprite_structural.py'))];r['decision']='One authorized structural combination tested under actual packet budget; coherent bare-stem topology recovered with strong scoped improvement, sparse leaf grouping/normal facets still noticeably different. Real research signal only; no near-lossless/product certification or additional sweep.'
write_json(Q/'summary.json',r);print('V2 DISTS',r['v1_dists_comparison'],'stem local proof',info,flush=True)