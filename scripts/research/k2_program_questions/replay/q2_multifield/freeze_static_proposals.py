"""Freeze provisional W/M static graph packets; does not launch any renderer."""
import pathlib,json
import compose_modules as c
import run_candidate as n
B=pathlib.Path(__file__).parent.parent;P=B/'provisional_static_proposals_20261229';O=pathlib.Path(__file__).parent/'provisional_frozen_graph_programs_20261229';O.mkdir(exist_ok=False)
r=json.loads((P/'frozen_source_only_proposals.json').read_bytes());rows=[]
for q in r['proposals']:
 p=P/f"{q['sample']}_{q['arm']}_assignment.json";assert n.sha(p)==q['assignment_sha'];mapping=json.loads(p.read_bytes())
 for N in ([512,2048] if q['sample'].startswith(('H01_','H02_')) else [512]):
  name=f"{q['sample'].split('_')[0]}_{q['arm']}_{N}";o=O/name;o.mkdir();row=dict(sample=q['sample'],arm=q['arm'],native_resolution=N,source_only_assignment_sha=n.sha(p),actual_observation_sha=q['actual_observation_sha'],unique_paid_donors=q['unique_paid_donors'],assignment_original_ids=q['assignment_original_ids'])
  try:
   g,receipt=c.compose(mapping,N);raw=n.canon(g);ptex=o/'candidate.ptex';ptex.write_bytes(raw)
   packet=o/'candidate.oegcan';n.pack(raw,N,packet);w,b,gg=n.unpack(packet);assert w==N and b==raw and gg==g
   receipt.update(scope='PROVISIONAL STATIC PROGRAM ONLY; no native donor parity, execution, or visual result. Actual all graph payload charged.',actual_graph_sha=n.sha(ptex),actual_packet_sha=n.sha(packet),actual_packet_bytes=packet.stat().st_size,actual_bpp=8*packet.stat().st_size/N**2,exact_roundtrip=True)
   n.save(o/'composition.json',receipt);row.update(status='STATIC_FROZEN_NOT_NATIVE_ELIGIBLE',actual_packet_bytes=packet.stat().st_size,actual_bpp=receipt['actual_bpp'],actual_packet_sha=n.sha(packet),actual_graph_sha=n.sha(ptex),composition_sha=n.sha(o/'composition.json'))
  except Exception as e:row.update(status='STATIC_FAILED',error=repr(e))
  rows.append(row);print(name,row['status'],row.get('actual_packet_bytes'),row.get('error'),flush=True)
n.save(O/'actual_static_program_inventory.json',dict(scope='Provisional W/M source-only static packet inventory; not registered final eligibility or actual native quality. No renderer invoked.',source_only_proposal_sha=n.sha(P/'frozen_source_only_proposals.json'),rows=rows))
