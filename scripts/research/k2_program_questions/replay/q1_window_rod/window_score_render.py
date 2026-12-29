from pathlib import Path
import json
from PIL import Image,ImageDraw
from window_rod import W,R,sha,write_json
from oegproc.judge.dists_metric import dists_evaluator
rows=[]
with dists_evaluator(device='cpu',cpu_threads=2) as ev:
 for mi in (15,40):
  d=R/f'mat{mi}_mesh_render'
  for k in ('ordinary','detail','challenge'):
   a=d/f'{k}_source.png';b=d/f'{k}_reconstruction.png';x=Image.open(a).convert('RGB');y=Image.open(b).convert('RGB');out=d/f'{k}_source_paid_program_AB.png';im=Image.new('RGB',(1536,805),(16,16,16));dr=ImageDraw.Draw(im);dr.text((10,10),'Original source | 768 x 768',fill='white');dr.text((778,10),'Reconstruction | shared actual packet 104,216 B / 0.04969 bpp',fill='white');im.paste(x,(0,37));im.paste(y,(768,37));im.save(out)
   q=ev.compare(x,y,view=f'Actual Bistro MASK mat{mi} {k}',display_scale='same fixed whole 768x768 source real geometry and light')
   rows.append(dict(material=mi,view=k,source=str(a),source_sha=sha(a),reconstruction=str(b),reconstruction_sha=sha(b),AB=str(out),AB_sha=sha(out),DISTS=q));print(mi,k,q['score'],flush=True)
meta=json.loads((R/'actual_packet.json').read_text());dec=json.loads((R/'actual_independent_decode.json').read_text());dd=json.loads((R/'actual_dds_to_canonical.json').read_text())
write_json(R/'actual_visual_decision.json',dict(status='STRONG_PHYSICAL_ROD_PROGRAM_POSITIVE_HUMAN_REVIEW_PENDING_NEAR_JUNCTION_DETAILS_REMAIN',actual_packet_B=meta['actual_bytes'],actual_group_bpp=meta['actual_bpp'],actual_source_closed_group_B=755886,conditional_savings_B=755886-meta['actual_bytes'],scene_accepted_savings_B=0,source_alias_materials=[15,40],actual_packet_sha=meta['actual_packet_sha'],actual_sections_B=meta['actual_sections_B'],source_raw_to_canonical=dd,actual_normal_source_explained=dec['source_visible_native_normal_xy_energy_explained'],actual_alpha_source_iou=dec['source_visible_alpha_iou'],actual_fresh_local=dec['actual_fresh_local'],actual_views=rows,visual_review='Both actual source MASK geometry groups retain distinctive shape and most cylindrical optical highlight movement. mat15 focal rods retain authored grid, curls and connectors; thin edge grain, welded studs now irregular instead of authored crisp geometry. mat40 focal circular decoration center source rosette lobes and collar geometry materially simplified, noticeable at close; overall silhouette and regular rod reflections remain. Ordinary views show very similar appearance. Preserve as strong scoped user-review candidate, not near-lossless pass, no automatic threshold. No further parameter/codec tuning.',runtime_scope='CPU actual 5 independent 288 pages including repeat, full bounded group read104216B plus whole packed skeleton and residual grid, image geometry guard201 => 690x690 local working field and actual global compressed shape data, no measured product transient/mip/halo/GTX1650ti/WGSL/BC certificate. Not a ready runtime. Shape and derived skeleton both actual paid.'))
