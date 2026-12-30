"""Stable research A receiver: paid scene only, fixed trusted original source functions.
No scene-supplied Python or dataset/old native inputs. Source audit is Python file-open policy,
not an OS sandbox. Original packet/renderer operators unchanged. CPU reference.
"""
import argparse,ast,hashlib,io,json,os,struct,sys,time,zlib,ctypes,importlib.metadata as md
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
T=ROOT/'artifacts/tmp_probes';HT=ROOT/'scripts/research/k2_hierarchical_tokens'
GROUP_SOURCE=Path(__file__).with_name('original_group_packet_source.py')
PULSE=ROOT/'open_source_refs/GenCodec/PULSE'
BUNDLE=ROOT/'scripts/research/k2_scene_bundle_replay'
PINS={
 BUNDLE/'bundle.py':'cd237cc4a50011b2f22ab6745e8b1c0aeb0c5df57292243c4713fc5473a0e412',
 PULSE/'codec/models/activations.py':'d39d38b37b7fd792e3471e946f2f71b6a1cb807fac385be1b5d9d82acb023102',
 HT/'train.py':'983534fadf81250a0ae1b750864a7e01d3a99a2ebf0003a43f085eaf7197a8c5',
 HT/'encode_native.py':'d38500d70bc5cf9e4ec9e8476e1196fa375f346b088717ba8bf1ad448f3da74a',
 HT/'packet.py':'1150455b6eef30a755b1b47388b5894dbee32a455c5e27344ed17c70f9658ad9',
 GROUP_SOURCE:'b92e62ce449be1a448f8d4ad2e67f1a3d66022cb8851c2971b63aa5c5cfe3b57',
 PULSE/'codec/models/modules/decoder.py':'3c942ad44aebd55f7d7b3ac99d68931be9b43ce0863e53c9c2050f9438e514a8',
 PULSE/'codec/models/modules/blocks.py':'438aeb8ce2c0d0c65303a9322595e26342ac7eed2f16a25de8d5df0757583073'
}
VERS={'torch':'2.14.1+cu130','numpy':'2.5.5','zstandard':'0.26.0','scipy':'1.18.1'}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_pins():
 for p,v in PINS.items():
  if sha(p)!=v:raise RuntimeError(('trusted source drift',str(p)))
 for k,v in VERS.items():
  if md.version(k)!=v:raise RuntimeError(('dependency version mismatch',k,md.version(k),v))
def extract(p,names,ns):
 tree=ast.parse(p.read_text('utf-8-sig'));selected=[q for q in tree.body if isinstance(q,(ast.FunctionDef,ast.ClassDef)) and q.name in names]
 if {q.name for q in selected}!=set(names):raise RuntimeError(('original reviewed function set changed',p))
 exec(compile(ast.Module(body=selected,type_ignores=[]),str(p),'exec'),ns)
def main():
 a=argparse.ArgumentParser();a.add_argument('--scene',required=True,type=Path);a.add_argument('--scene-sha',required=True);a.add_argument('--material',type=int);a.add_argument('--all-except',type=int);a.add_argument('--output',required=True,type=Path);a.add_argument('--hash-only',action='store_true');o=a.parse_args()
 scene=o.scene.resolve();out=o.output.resolve();assert out.is_relative_to(T/'k2_scene_a_replay_20261230');out.mkdir(parents=True,exist_ok=True)
 if os.name=='nt':
  k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
 if sys.flags.optimize:raise RuntimeError('source codec asserts must be active')
 if sha(scene)!=o.scene_sha:raise ValueError('paid scene SHA')
 verify_pins()
 # Paths to authorized codec code/runtime and explicit paid input/output only; reject other research data.
 denied=[];allowed_roots=[out,ROOT/'.venv',PULSE,HT,BUNDLE,Path(__file__).resolve().parent]
 allowed_files=set(PINS)|{scene}
 def policy(event,args):
  if event!='open' or not args or isinstance(args[0],int) or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve()
  if not p.is_relative_to(ROOT):return
  if p in allowed_files or any(p.is_relative_to(d) for d in allowed_roots):return
  denied.append(str(p));raise PermissionError('research replay forbids non-code repository input')
 sys.addaudithook(policy)
 # Proof of actual forbidden-path denial, independent of file existence.
 try:open(ROOT/'datasets/bistro/bistro.gltf','rb')
 except PermissionError:pass
 else:raise RuntimeError('source read policy failed')
 sys.path[:0]=[str(HT),str(PULSE),str(BUNDLE)]
 import numpy as np,torch,zstandard as zstd
 from torch import nn
 from torch.nn import functional as F
 from codec.models.modules.decoder import Decoder
 import packet
 # Mechanically extract the exact original code (no trainer/data cache imports).
 ns=dict(torch=torch,nn=nn,F=F,np=np,Decoder=Decoder,zstd=zstd,struct=struct,zlib=zlib,io=io,C=64,RATES=(0,64,192))
 extract(HT/'train.py',('output_physical','decoder_module','expander','Receiver','load_receiver'),ns)
 extract(HT/'encode_native.py',('paid_qp','one_page'),ns)
 # Original source-free GroupPacket only, unchanged class; avoid importing source/training machinery.
 gm=dict(old=packet,pathlib=__import__('pathlib'),np=np,zstd=zstd,struct=struct,MAG=b'OEGHTG01',G=4,Q=64,HEADER=packet.HEADER,ENTRY=packet.ENTRY,CRC=packet.CRC,SIZE=packet.COARSE_BYTES+packet.MASK_BYTES+64,MAXRAW=16*(packet.COARSE_BYTES+packet.MASK_BYTES+64),MAXREC=1+16*(packet.COARSE_BYTES+packet.MASK_BYTES+64)+packet.CRC.size,D=zstd.ZstdDecompressor())
 extract(GROUP_SOURCE,('GroupPacket',),gm)
 from bundle import Bundle
 b=Bundle(scene)
 if (o.material is None)==(o.all_except is None):raise ValueError('choose material or all-except')
 materials=[o.material] if o.material is not None else sorted(mi for mi,q in b.routes.items() if q['decoder']=='original_group4_pulse9' and mi!=o.all_except)
 if o.all_except is not None and not o.hash_only:raise ValueError('batch hash-only')
 for mi in materials:
  replay_one(o,b,mi,scene,out,ns,gm,torch,np,denied)

def replay_one(o,b,mi,scene,out,ns,gm,torch,np,denied):
 r=b.routes[mi]
 if r['decoder']!='original_group4_pulse9':raise ValueError('not A')
 roles={v['role']:v for v in r['components']};m=roles['shared_receiver_F16'];q=roles[f'material:{mi}:oeghtg']
 prior=out/'paid_receiver.oeghtprior';group=out/f'paid_{mi}.oeghtg'
 prior.write_bytes(b.blob(m['sha256']));group.write_bytes(b.blob(q['sha256']))
 assert sha(prior)==m['sha256'] and sha(group)==q['sha256']
 torch.set_num_threads(2);start=time.perf_counter()
 rec=ns['load_receiver'](prior,'cpu');p=gm['GroupPacket'](group,sha(prior));one=ns['one_page']
 full=None if o.hash_only else np.lib.format.open_memmap(out/f'mat_{mi:03d}_native_u8.npy',mode='w+',dtype=np.uint8,shape=(p.height,p.width,9))
 digest=hashlib.sha256();cold=[];first=last=None
 for y in range(0,p.height,256):
  row=np.empty((256,p.width,9),np.uint8)
  for x in range(0,p.width,256):
   z,s=one(rec,p,x,y,'cpu');row[:,x:x+256]=z[16:272,16:272];cold.append(s['actual_cold_page_read_bytes'])
   if y==0 and x==0:first=z
   if y==0 and x==p.width-256:last=z
  digest.update(row.tobytes())
  if full is not None:full[y:y+256]=row
 if full is not None:full.flush();del full
 again,_=one(rec,p,0,0,'cpu')
 assert np.array_equal(first,again)
 wrap=int(np.abs(first[:,:32].astype(np.int16)-last[:,-32:].astype(np.int16)).max());assert wrap==0
 proof=dict(status='ACTUAL_TRUSTED_SOURCE_FREE_PAID_A_CPU_REPLAY',material=mi,scene_SHA=o.scene_sha,scene_B=scene.stat().st_size,paid_model_SHA=m['sha256'],paid_model_B=m['B'],paid_group_SHA=q['sha256'],paid_group_B=q['B'],actual_native_shape=[p.height,p.width,9],actual_native_code_SHA=digest.hexdigest(),actual_page_count=len(cold),actual_max_group_page_cold_B=max(cold),actual_same_origin_repeat_max_delta=0,actual_periodic_wrap_max_delta=wrap,actual_runtime_source_pins={str(k.relative_to(ROOT)):v for k,v in PINS.items()},actual_versions=VERS,actual_elapsed_seconds=time.perf_counter()-start,actual_source_access_negative_control_count=len(denied),source_io_policy='Python audit hook deny non-code repository input (one deliberate denial, no actual unauthorized read); paid scene only, output dir isolated. Not OS sandbox.',scope='CPU reference with original exact PULSE/GroupPacket code, F16 archive loaded F32, no source/old native arrays, no cache. Aggregate blob extraction is whole paid component, group parser bounded local read after extraction. M0 not GPU/BC/Mip product.')
 if not o.hash_only:
  f=out/f'mat_{mi:03d}_native_u8.npy';proof.update(actual_native_path=str(f),actual_native_file_SHA=sha(f))
 (out/f'mat_{mi:03d}_replay_receipt.json').write_text(json.dumps(proof,indent=2)+'\n','utf8');print(json.dumps(proof,indent=2),flush=True)
if __name__=='__main__':main()
