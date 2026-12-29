"""Actual generated graph semantic topology diagnostics *after all 18 first outputs freeze*.
No heldout truth, no evaluator scoring, no modification, no arbitrary pixel gate.
"""
import argparse,collections,graphlib,hashlib,json,struct,zlib
from pathlib import Path
import zstandard as zs
H=lambda b:hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--schema',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
 stop=json.loads((a.run/'run_complete.json').read_bytes());assert stop['actual_exit_code']==0 and stop['actual_complete_receipt_exists']
 r=json.loads((a.run/'actual_assigned_pairs_complete.json').read_bytes())['actual_results'];assert len(r)==18
 sb=a.schema.read_bytes();assert len(sb)==2509 and H(sb)=='eea14233a936af433a37429554083d215722a1213229f05fb73b7a36a2561832'
 schema=json.loads(zs.ZstdDecompressor().decompress(sb[24:]));types=schema['types'];paths=schema['paths'];ns=schema['original_node_schema'];rows=[]
 for rec in r:
  if rec['status']!='ACTUAL_COMPLETE_GRAPH_FROZEN_UNVALIDATED_PHYSICS':continue
  case,arm=rec['pair'].split(':');d=a.run/arm/case;b=(d/'candidate_research_packet_unvalidated.bin').read_bytes();g=(d/'candidate_canonical_numeric.json').read_bytes();assert H(b)==rec['actual_packet_sha'] and len(b)==rec['actual_packet_B'] and zs.ZstdDecompressor().decompress(b[24:])==g
  m,n,rl,cl,crc=struct.unpack('<8sIIII',b[:24]);assert m==b'OEGIR001' and n==512 and rl==len(g) and cl==len(b)-24 and crc==zlib.crc32(g)&0xffffffff
  N,E,P=json.loads(g);k=[types[t] for t,name in N];dep={i:set() for i in range(len(N))}
  for u,us,v,vs in E:dep[v].add(u)
  try:list(graphlib.TopologicalSorter(dep).static_order());cycle=False
  except graphlib.CycleError:cycle=True
  outs=[i for i,t in enumerate(k) if t=='ShaderNodeOutputMaterial'];bsdfs=[i for i,t in enumerate(k) if t=='ShaderNodeBsdfPrincipled']
  incoming=collections.Counter((v,vs) for u,us,v,vs in E);duplicates=sum(n-1 for n in incoming.values() if n>1)
  reached=set();front=list(outs)
  while front:
   i=front.pop()
   if i not in reached:reached.add(i);front.extend(dep[i]-reached)
  output_links=[]
  for u,us,v,vs in E:
   if v in outs:
    port=ns[k[v]]['input'][vs];name=port.get('name') or port.get('identifier') or str(vs)
    output_links.append({'source_type':k[u],'source':u,'destination':v,'destination_socket_index':vs,'destination_socket_name':name})
  param_repeat=collections.Counter((i,op,pa) for i,op,pa,value in P)
  linked_bsdf=[{'node':v,'source_type':k[u],'socket_index':vs,'socket_name':ns[k[v]]['input'][vs].get('name') or str(vs)} for u,us,v,vs in E if v in bsdfs]
  rows.append({'case':case,'arm':arm,'packet_B':len(b),'packet_sha':H(b),'node_count':len(N),'edge_count':len(E),'param_count':len(P),'types':k,'output_count':len(outs),'principled_count':len(bsdfs),'cycle':cycle,'duplicate_destination_bindings':duplicates,'unreachable_nodes':len(N)-len(reached),'self_links':sum(u==v for u,us,v,vs in E),'repeated_parameter_assignments':sum(n-1 for n in param_repeat.values() if n>1),'output_incoming':output_links,'principled_input_links':linked_bsdf,'scope':'Graph structure diagnostics only. Actual Blender dynamic port/enum/closure effects and independent output/native rendering not established. Cross-category socket coercion not treated as invalid.'})
 assert len(rows)==12
 summary={}
 for arm in ('matched','swapped'):
  q=[x for x in rows if x['arm']==arm];summary[arm]={'actual_graph_count':len(q),'with_cycle':sum(x['cycle'] for x in q),'with_duplicate_destination':sum(x['duplicate_destination_bindings']>0 for x in q),'with_any_unreachable':sum(x['unreachable_nodes']>0 for x in q),'with_no_output':sum(x['output_count']==0 for x in q),'with_no_principled':sum(x['principled_count']==0 for x in q),'with_any_output_incoming':sum(bool(x['output_incoming']) for x in q),'total_private_B':sum(x['packet_B'] for x in q),'research_private_plus_single_schema_bpp':(sum(x['packet_B'] for x in q)+2509)*8/(len(q)*512*512)}
 o={'status':'ACTUAL_ALL18_FROZEN_GRAPH_STRUCTURE_DIAGNOSTICS','summary':summary,'rows':rows,'scope':'No heldout truth/evaluator outcome. Pure topology to explain candidate semantic risks, not product quality or a newly imposed numerical gate. Original training actual52 graph audit had no cycle/duplicate/unreachable and one output/Principled direct Surface, but no universal requirement to use one BSDF.'}
 a.out.write_text(json.dumps(o,indent=2),encoding='utf8');print(json.dumps(summary,indent=2));print('ACTUAL_STRUCTURE_DIAGNOSTIC_SHA',H(a.out.read_bytes()))
if __name__=='__main__':main()
