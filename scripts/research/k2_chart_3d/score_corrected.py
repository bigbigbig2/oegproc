"""C10 corrected physical scalar packet against unchanged source/C6 real Cycles frames."""
from pathlib import Path
import sys,json,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'));from common import sha,write_json,restrict_cpu
sys.path.insert(0,str(ROOT/'src'));from oegproc.judge.dists_metric import dists_evaluator
from oegproc.judge.visual_quality import assess_quality
restrict_cpu();BASE=ROOT/'artifacts/gate_reports/k2_chart_3d_20261228'
with dists_evaluator(device='cpu',cpu_threads=2) as metric:
 for mi in (215,8):
  R=BASE/f'mat{mi}_scalar';OLD=BASE/f'mat{mi}';inp=json.loads((R/'inputs.json').read_text('utf-8'));old=json.loads((OLD/'summary.json').read_text('utf-8'));reports={}
  for mid in ([20] if mi==8 else [485,486]):
   rd=R if mi==8 else R/f'mesh{mid}';od=OLD if mi==8 else OLD/f'mesh{mid}';prior=old if mi==8 else old['meshes'][str(mid)];rows=[];deltas=[];ref=inp['references'][str(mid)];newconfig=json.loads((rd/'render_config.json').read_text('utf-8'));oldconfig=json.loads((od/'render_config.json').read_text('utf-8'));views=oldconfig['camera_views'];detail=od/'render_config_detail.json'
   if detail.is_file():views={**views,**json.loads(detail.read_text('utf-8'))['camera_views']}
   assert newconfig['camera_views']==views;assert all(newconfig[k]==oldconfig[k] for k in ('blender','device','engine','samples','denoise','seed','resolution','threads','view_transform','lights','geometry'))
   for name,prev in zip(('ordinary','challenge','detail'),prior['dists_quality']['primary_perceptual_metric']['measurements']):
    a=od/f'{name}_source.png';b=od/f'{name}_reconstruction.png';c=rd/f'{name}_reconstruction.png';assert sha(a)==ref['source_images'][name] and sha(b)==ref['c6_images'][name];out=rd/f'{name}_source_C6_C10_AB.png'
    with Image.open(a) as x,Image.open(b) as y,Image.open(c) as z:
     assert x.size==y.size==z.size==(768,768);q=metric.compare(x,z,view=name,display_scale='Unchanged source C6 native768 CPU Cycles render; exact same source mesh/TBN/camera/lights/settings; actual C10 packet, no resize')
     sheet=Image.new('RGB',(2304,794),(18,20,24));dr=ImageDraw.Draw(sheet)
     for k,(lab,im) in enumerate([('Original source (same SHA)',x),('C6 prior contaminated grouping',y),('C10 corrected actual packet',z)]):dr.text((768*k+10,7),lab,fill='white');sheet.paste(im,(768*k,26))
     sheet.save(out);diff=int(np.count_nonzero(np.any(np.array(y)!=np.array(z),axis=-1)))
    q.update(reference=str(a),reconstruction=str(c),comparison=str(out),reference_sha256=sha(a),reconstruction_sha256=sha(c));rows.append(q);deltas.append(dict(view=name,C6=prev['score'],C10=q['score'],delta=q['score']-prev['score'],C6_C10_render_changed_pixels=diff));print(mi,mid,name,deltas[-1],flush=True)
   review=dict(verdict='VISIBLE_DEGRADATION',scope=('C10 fixes genuine physical roughness/AO/Aux channel contamination, but genuine layout resolution was reduced to fit budget; actual wall metal hammered microtexture and narrow authored etched structure still absent, broad smooth highlight remains visibly different at ordinary and close-up.' if mid==485 else 'C10 real full standing lamp at normal viewing retains silhouette and large color/metal structure; true upper framing still reveals missing rough surface and author etched details. No near-lossless certificate.' if mid==486 else 'C10 corrected physical input semantics, normal whole-asset view still aesthetically fairly close; fixed crest close-up visibly loses authored carved microstructure, granular weathering and groove highlight detail. Cannot declare near-lossless independent of viewing distance.'),evidence=[str(rd/f'{n}_source_C6_C10_AB.png') for n in ('ordinary','challenge','detail')]);reports[str(mid)]=dict(render_config=newconfig,dists_quality=assess_quality(dists_measurements=rows,visual_review=review),c6_c10_dists=deltas,images={p.name:sha(p) for p in rd.glob('*.png')})
  write_json(R/'summary.json',dict(inputs=inp,meshes=reports,source_code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('prepare_corrected.py','render_corrected.py',Path(__file__).name)},scope='Same C6 original source asset and camera images; all actual fixed packet, physical channel contamination corrected, density changed only to fit budget. No new microtexture mechanism or product certification.'))
