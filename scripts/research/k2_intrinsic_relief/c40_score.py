"""C40 original DISTS auxiliary no numeric gate; actual native pairs and five actual views."""
import json
import codec as cc
from common import sha,write_json,restrict_cpu
from score_views import pair,sheet
from material_graph_packet import idle
from oegproc.judge.dists_metric import dists_evaluator
restrict_cpu();R=cc.R/'C40_real_cell_bank/mat122';m=R/'mesh_render';view=json.loads((m/'inputs.json').read_text('utf8'))
rows={};ok,idle_samples=idle();dev='cuda' if ok else 'cpu';print('C40_IDLE_RECEIPT',ok,idle_samples,flush=True)
with dists_evaluator(device=dev,cpu_threads=2) as model:
 for tag in ('template','bank'):
  r=R/tag;s=json.loads((r/'summary.json').read_text('utf8'));out=[]
  for v in ('ordinary','grazing82'):
   q=pair(model,r/f'{v}_original_display.png',r/f'{v}_reconstruction_display.png',v,'Actual full-native 2048² source and decoded PBR rendered, equal 1024² viewing scale, intact native files')
   out.append(dict(q,scope='flat'))
   print('C40_FLAT',tag,v,q['score'],dev,flush=True)
  for v in view['views']:
   q=pair(model,m/f'{v}_source.png',m/f'{v}_{tag}.png',v,'Actual same C31 original authored mesh270, frozen source-only views and original CPU Cycles 768²')
   print('C40_REAL_VIEW',tag,v,q['score'],dev,flush=True);out.append(dict(q,scope='actual authored real mesh'))
  rows[tag]=dict(ledger=s['ledger'],dists=out)
for v in view['views']:
 sheet([m/f'{v}_source.png',m/f'{v}_template.png',m/f'{v}_bank.png'],['Original actual source',f"Actual template {rows['template']['ledger']['actual_B']:,} B",f"Actual bank {rows['bank']['ledger']['actual_B']:,} B"],m/f'{v}_actual_cell_bank_AB3.png')
 sheet([m/f'{v}_source.png',m/f'{v}_bank.png'],['Original actual source',f"Actual bank {rows['bank']['ledger']['actual_B']:,} B"],m/f'{v}_actual_cell_bank_AB.png')
write_json(R/'actual_quality_diagnostic.json',dict(status='ACTUAL_COMPLETE_SOURCE_CELL_BANK_NO_CERTIFICATION',arms=rows,gpu_idle_samples=idle_samples,device=dev,scope='Actual source-native and real source mesh visual comparison; DISTS auxiliary, no numeric threshold.'))
