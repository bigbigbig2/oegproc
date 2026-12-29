"""Actual public developer source + static module packet qualification only.
No native renderer, no holdout private, no claim of original wrapper parity.
"""
import pathlib,json
import compose_modules as co
import run_candidate as n
BASE=pathlib.Path(__file__).parent.parent
CORPUS=n.ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
O=pathlib.Path(__file__).parent/'provisional_static_donors_20261229';O.mkdir(exist_ok=False)
progress=BASE/'development/actual_progress.json';r=json.loads(progress.read_bytes());rows=[];eligible=[]
for x in r['records']:
 if x['status']!='ACTUAL_COMPLETE_NATIVE_9_FIELDS':continue
 i=int(x['id']);name=x['sample'];graph=CORPUS/f'author_graph_{i}.ptex';obs=BASE/'development'/'observations'/f'{name}.npz';met=BASE/'development'/'metadata'/f'{name}.json';meta=json.loads(met.read_bytes())
 q=dict(id=i,author=x['author'],graph_sha=n.sha(graph),observed_native_npz_sha=n.sha(obs),metadata_sha=n.sha(met))
 try:
  assert n.sha(graph)==meta['original_source_sha']
  mapping={f:dict(graph=str(graph),field=f) for f in co.FIELD}
  g,rec=co.compose(mapping,256);raw=n.canon(g);p=O/f'{i}_static_module.ptex';p.write_bytes(raw)
  packet=p.with_suffix('.oegcan');n.pack(raw,256,packet);w,b,gg=n.unpack(packet);assert w==256 and b==raw and gg==g
  q.update(status='STATIC_ACCEPTED_NOT_NATIVE_PARITY',paid_packet_bytes=packet.stat().st_size,paid_packet_sha=n.sha(packet),actual_static_graph_sha=n.sha(p),module_outputs=rec['donors'][0]['outputs'],metadata=rec)
  eligible.append(i)
 except Exception as e:q.update(status='STATIC_EXCLUDED',error=repr(e))
 rows.append(q);print(i,q['status'],q.get('paid_packet_bytes'),q.get('error'),flush=True)
report=dict(scope='PROVISIONAL static qualification only; no original wrapper native parity, not final eligibility per registered study; real source developer native observations already exist. No renderer launch',source_progress_sha=n.sha(progress),eligible_original_ids=eligible,actual_static_candidates=rows)
n.save(O/'provisional_static_eligible.json',report)
