"""Hardened research replay v2; historical DAG12 results are unchanged.
Mechanical original verifier (historical source SHA-256 a23aaca2e4470b6d1e687768c65d43e02787ed3f3eab012658e95dff60305968) with sole
new parsing restriction: one op=0 parameter write per exact node/path.
Repeated op=1 collection insert calls are legitimate and remain allowed.
No visual or spatial-content gate; do not reclassify archived DAG12.
"""
from pathlib import Path
import argparse,importlib.util,sys,json,hashlib,collections,zipfile
# Default static replay is entirely backed by a fixed tracked reviewed archive.
# No caller environment variable or ignored escrow path may select its code.
IR=Path(__file__).resolve().parent/'OEGPROC_Independent_Counted_IR_Evaluator_Qualification.zip'
ARCHIVE_SHA='0a64163fa950d2cf2687eec93554429c4144ffc9f2ffe03cca7b694741631193'
MODULE_SHAS={'strict_counted_ir_reader.py':'00e774dbbd81548b73e46553238e74c207324da53e00e0cb55de131ed2cde5ea','decoder_ir52.py':'6e63acb86c9bebd79d1ca2f24f9e5ad5089466a7e137c736ea3ec9aeabf8d010','safe_vlmaterial_program_ir.py':'f258da979556cc5381038c93dc1f23245516b3cf295927ee3044b3d76462f353','safe_counted_ir_native_decode.py':'211efba9c6c31f0dc44b805a78dcf5a8dbe32fa108f7c5d03aae3884353943c9','original_bake_label.py':'1cc8bd312be30db2124d7d52cbd7bffda3fcfcc5fac63dfde25b7bd8fd7383fb'}
AUTHOR_ADAPTER_SHA='d5ec5477d3351a876fdc7ee4058564cfc7b7effb4e945338df5b5857b67564ae'
def _sha_file(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def _require(ok,msg):
 if not ok:raise ValueError(msg)
_require(_sha_file(IR)==ARCHIVE_SHA,'Unexpected tracked static IR archive')
with zipfile.ZipFile(IR) as _z:
 for _n,_h in MODULE_SHAS.items():_require(hashlib.sha256(_z.read(_n)).hexdigest()==_h,'Unexpected archived source: '+_n)
# Refuse preloaded modules from other paths; avoid an implicit external module.
for _n in ('strict_counted_ir_reader','decoder_ir52','safe_vlmaterial_program_ir'):_require(_n not in sys.modules,'Conflicting preloaded static decoder module: '+_n)
sys.path.insert(0,str(IR))
import strict_counted_ir_reader as s
# The original worker re-exports this exact static checker. Delay its bpy import
# only for pure parsing regression; command-line execution remains original.
from safe_vlmaterial_program_ir import check_code

def verify(schema_packet,packet,sender,expected_packet_sha,expected_sender_sha,expected_decoded_sha=None):
 req=s.require
 req(s.sha(packet)==expected_packet_sha.lower() and s.sha(sender)==expected_sender_sha.lower(),'frozen SHA mismatch')
 schema=s.read_schema(schema_packet)
 raw=s.raw_frame(packet,s.IR_MAGIC,4194304);graph=s.strict_load(raw);req(s.canon(graph)==raw,'noncanonical stored packet')
 lines=sender.splitlines();req(0<len(sender)<=128000 and len(lines)==2,'two bounded sender lines')
 counts=s.strict_load(lines[0]);body=s.strict_load(lines[1]);req(isinstance(counts,list) and len(counts)==3 and all(type(x)==int and x>=0 for x in counts),'count header')
 N,E,P=counts;req(2<=N<=64 and N-1<=E<=256 and P<=512,'bounded DAG')
 req(isinstance(body,list) and len(body)==2,'DAG body');types,rows=body
 req(isinstance(types,list) and isinstance(rows,list) and len(types)==len(rows)==N,'nodes count')
 T=schema['types'];paths=schema['paths'];ns=schema['original_node_schema']
 req(types[0]=='ShaderNodeOutputMaterial' and all(t in T for t in types) and types.count('ShaderNodeOutputMaterial')==1,'unique root')
 surface=next(i for i,v in enumerate(ns[types[0]]['input']) if v['name']=='Surface' and v['type']=='Shader')
 occupied=set();edges=[];params=[];parameter_writes=set()
 for i,(t,row) in enumerate(zip(types,rows)):
  req(isinstance(row,list) and len(row)==2 and all(isinstance(x,list) for x in row),'node record')
  el,pl=row;req((i==0 and len(el)==0) or (i>0 and len(el)>0),'each source connected to earlier graph')
  order=[]
  for e in el:
   req(isinstance(e,list) and len(e)==3 and all(type(x)==int for x in e),'edge typed')
   ao,d,di=e;req(0<=d<i and 0<=ao<len(ns[t]['output']) and 0<=di<len(ns[types[d]]['input']),'valid earlier socket')
   req((d,di) not in occupied,'unique destination');occupied.add((d,di));order.append((d,di))
   if (d,di)==(0,surface):req(ns[t]['output'][ao]['type']=='Shader','root actual shader type')
   edges.append([i,ao,d,di])
  req(order==sorted(order),'ascending destination slots')
  for p in pl:
   req(isinstance(p,list) and len(p)==3,'parameter record')
   op,path,val=p;req(type(op)==int and op in (0,1) and isinstance(path,str) and path in paths,'parameter vocabulary')
   s.original.validate_path(t,path,op,ns[t])
   if op==0:
    key=(i,path);req(key not in parameter_writes,'duplicate parameter write');parameter_writes.add(key)
   params.append([i,op,paths.index(path),val])
 req([N,len(edges),len(params)]==counts and (0,surface) in occupied,'exact counts/root surface')
 reverse=collections.defaultdict(list)
 for a,ao,b,bi in edges:reverse[b].append(a)
 seen=set();todo=[0]
 while todo:
  p=todo.pop()
  if p not in seen:seen.add(p);todo.extend(reverse[p])
 req(len(seen)==N,'all nodes root reachable')
 expected=[[[T.index(t),f'n{i}'] for i,t in enumerate(types)],sorted(edges,key=lambda e:(e[2],e[3])),params]
 req(raw==s.canon(expected),'independent sender canonical numeric payload mismatch')
 code=s.original.render(schema_packet,packet)
 req(expected_decoded_sha is None or s.sha(code)==expected_decoded_sha.lower(),'decoded code SHA mismatch')
 safety=check_code(code)
 return code,dict(status='EXACT_DAG_INDEPENDENT_NO_SOURCE_DECODE',packet_sha256=s.sha(packet),packet_bytes=len(packet),private_bpp=8*len(packet)/512**2,schema_sha256=s.sha(schema_packet),schema_bytes_once=len(schema_packet),canonical_graph_sha256=s.sha(raw),sender_sha256=s.sha(sender),counts=counts,decoded_code_sha256=s.sha(code),decoded_code_bytes=len(code),all_output_connected=True,acyclic=True,unique_destination=True,unique_parameter_write=True,parser_version=2,safety=safety)
if __name__=='__main__':
 # The native Blender worker is an explicit opt-in. Static replay is self-contained
 # in the reviewed archive; the author adapter/Blender/Infinigen are not.
 p=argparse.ArgumentParser(add_help=False)
 p.add_argument('--native-worker-dir',type=Path,required=True)
 p.add_argument('--author-adapter',type=Path,required=True)
 p.add_argument('--author-adapter-sha',required=True)
 a,rest=p.parse_known_args()
 adapter=a.author_adapter.resolve();worker_dir=a.native_worker_dir.resolve()
 _require(a.author_adapter_sha.lower()==AUTHOR_ADAPTER_SHA and _sha_file(adapter)==AUTHOR_ADAPTER_SHA,'Unapproved explicit original author adapter')
 worker_path=worker_dir/'safe_counted_ir_native_decode.py';label=worker_dir.parent/'original_bake_label.py'
 _require(_sha_file(worker_path)==MODULE_SHAS['safe_counted_ir_native_decode.py'] and _sha_file(label)==MODULE_SHAS['original_bake_label.py'],'Unapproved explicit native worker or original label source')
 _require('safe_counted_ir_native_decode' not in sys.modules,'Conflicting preloaded native worker')
 spec=importlib.util.spec_from_file_location('safe_counted_ir_native_decode',worker_path)
 _require(spec is not None and spec.loader is not None,'Explicit native worker loader')
 worker=importlib.util.module_from_spec(spec);sys.modules[spec.name]=worker;spec.loader.exec_module(worker)
 worker.verify=verify
 sys.argv=[sys.argv[0],*rest,'--author-adapter',str(adapter)]
 worker.main()
