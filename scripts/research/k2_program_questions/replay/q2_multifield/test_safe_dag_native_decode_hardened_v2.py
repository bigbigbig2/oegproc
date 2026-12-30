"""Static regressions of hardened replay against real archived packets. No bpy, render, training or GPU."""
import collections,copy,hashlib,json,os,pathlib,zipfile
D=pathlib.Path(__file__).resolve().parent
os.environ['OEGPROC_DAG_REPLAY_IR_DIR']='intentionally_ignored_untrusted_path'
import safe_dag_native_decode_hardened_v2 as v
assert v.IR==D/'OEGPROC_Independent_Counted_IR_Evaluator_Qualification.zip'

def sha(b):return hashlib.sha256(b).hexdigest()

def verify_real(schema,packet,sender,decoded,ps,ss,ds):
 assert sha(schema)=='eea14233a936af433a37429554083d215722a1213229f05fb73b7a36a2561832'
 assert sha(packet)==ps and sha(sender)==ss and sha(decoded)==ds
 code,r=v.verify(schema,packet,sender,ps,ss,ds)
 assert code==decoded and r['unique_parameter_write'] and r['parser_version']==2
 return r

def original_root(z,sample,ps,ss,ds):
 p='output_connected/efficient_roots/'+sample+'/'
 schema=z.read('shared_schema.oegir');packet=z.read(p+'graph.oegir');sender=z.read(p+'sender.txt');decoded=z.read(p+'decoded.py')
 r=verify_real(schema,packet,sender,decoded,ps,ss,ds)
 return schema,packet,sender,decoded,r

def mutated(schema,packet,sender,conflicting):
 lines=sender.splitlines();counts=v.s.strict_load(lines[0]);types,rows=v.s.strict_load(lines[1]);graph=v.s.strict_load(v.s.raw_frame(packet,v.s.IR_MAGIC,4194304));paths=v.s.read_schema(schema)['paths']
 node,record=next((i,p) for i,row in enumerate(rows) for p in row[1] if p[0]==0 and type(p[2]) is float)
 new=copy.deepcopy(record)
 if conflicting:new[2]=record[2]+0.001
 rows[node][1].append(new);counts[2]+=1
 # Regenerate *both* source-free packet and counted sender, preserving canonical
 # ordering, valid CRC, exact lengths, node socket rules and prior values.
 params=[]
 for i,row in enumerate(rows):
  for op,path,val in row[1]:params.append([i,op,paths.index(path),val])
 graph[2]=params
 payload=v.s.original.pack(v.s.IR_MAGIC,v.s.canon(graph));text=v.s.canon(counts)+b'\n'+v.s.canon([types,rows])+b'\n'
 # The original actual transport renderer and static allowlist accept this
 # duplicate assignment and would emit both writes. No execution is attempted.
 prior_code=v.s.original.render(schema,payload);v.check_code(prior_code)
 try:v.verify(schema,payload,text,sha(payload),sha(text),sha(prior_code))
 except ValueError as e:assert str(e)=='duplicate parameter write',str(e)
 else:raise AssertionError('duplicate assignment was accepted')
 return dict(conflicting=conflicting,actual_canonical_packet_B=len(payload),actual_packet_SHA=sha(payload),rejected_as='duplicate parameter write')

def main():
 with zipfile.ZipFile(D/'OEGPROC_Independent_DAG12_scalar_reproducibility.zip') as z:assert sha(z.read('executed_source/safe_dag_native_decode.py'))=='a23aaca2e4470b6d1e687768c65d43e02787ed3f3eab012658e95dff60305968'
 with zipfile.ZipFile(D/'OEGPROC_Independent_Counted_IR_Evaluator_Qualification.zip') as z:
  assert sha(z.read('strict_counted_ir_reader.py'))=='00e774dbbd81548b73e46553238e74c207324da53e00e0cb55de131ed2cde5ea'
  assert sha(z.read('decoder_ir52.py'))=='6e63acb86c9bebd79d1ca2f24f9e5ad5089466a7e137c736ea3ec9aeabf8d010'
  assert sha(z.read('safe_vlmaterial_program_ir.py'))=='f258da979556cc5381038c93dc1f23245516b3cf295927ee3044b3d76462f353'
 with zipfile.ZipFile(D/'OEGPROC_Output_Connected_DAG_Staged_HF_Prepared.zip') as z:
  schema,packet,sender,_,a=original_root(z,'blue_bricks','932022707b95a107ae5d98cb80ae5890daa109536d3d39b6c932819a26aeb592','1fee1269dbf21b7bf1f4aef5312197a30f067a0e32b97b237ba406eec52a4f13','45407f7126242ea69348baf02e080eb822bc4a9d54593496fc1a4212686c8690')
  _,_,c_sender,_,b=original_root(z,'peppermint_candy','9391bf462f9056baaea177f6d844d4813762e7276ed025dd141d1c672ba04b33','1d90bfbfbf9aa077a016d9c737fd814f70890d086d61df0d53d3ea61ebc65523','255af9e9b8a93521f289ff71b12fc0b875caf73d37a20c11a21a2abd32b0f6af')
  _,rows=v.s.strict_load(c_sender.splitlines()[1]);calls=collections.Counter((i,p[1]) for i,row in enumerate(rows) for p in row[1] if p[0]==1);assert max(calls.values())==3
 with zipfile.ZipFile(D/'OEGPROC_DAG52_Actual_Frozen_All12_First_Decisions.zip') as z:
  p='2/matched_full/T14/';c=verify_real(z.read(p+'candidate_shared_schema.oegir'),z.read(p+'candidate_research_packet_unvalidated.bin'),z.read(p+'actual_combined_counted_text.txt'),z.read(p+'candidate_unvalidated.py'),'35fffc50b317c303509bb9f304cfd4864ce42d2f81720d4c3318f5288129c423','09c6d8cce8c50835fd9c13beb072bc62409db11e13a0f6b6360bd3b9278f6fd3','33b0dc901141c4c96be0b7d4f7c0a2d6c9d0000fc8dd04eabe98523f054f8c98')
 print(json.dumps(dict(status='HARDENED_DAG_REPLAY_5_OF_5_STATIC_REGRESSION',actual_previous_valid_packets=[dict(sample='blue_bricks',B=a['packet_bytes'],sha=a['packet_sha256']),dict(sample='peppermint_candy_repeated_legitimate_insert_calls',B=b['packet_bytes'],sha=b['packet_sha256']),dict(sample='T14_archived_constant_candidate_not_quality_pass',B=c['packet_bytes'],sha=c['packet_sha256'])],malicious_duplicate_controls=[mutated(schema,packet,sender,False),mutated(schema,packet,sender,True)],scope='Static replay only; no changes to original archives or evaluation; no bpy/render/fit/training/GPU.'),indent=2))
if __name__=='__main__':main()
