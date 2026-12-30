"""Trusted source-free shared physical normal 5/87 replay from paid OEGHSC, no scene code execution."""
import argparse,ctypes,hashlib,io,json,os,struct,sys,time,zlib,ast,zipfile
from pathlib import Path
from replay_a import ROOT,T,HT,PULSE,BUNDLE,sha,extract,PINS
SRC=Path(__file__).with_name('original_shared_normal_receiver_source.zip');C34=ROOT/'scripts/research/k2_intrinsic_relief/openjpeg_observation.py'
S='3af864a0adb79d6f1deba80b16611610085fa08a80afaa234bed2887746abf13'
CP='aa8df1fcf1b603e5b6f9ecc18f5a7be5073a86b2d01f81d280194e2003cc847a'
BP='cd237cc4a50011b2f22ab6745e8b1c0aeb0c5df57292243c4713fc5473a0e412'
def trusted_normal_source():
 with zipfile.ZipFile(SRC) as z:
  if z.namelist()!=['original_shared_normal_receiver.py'] or z.testzip() is not None:
   raise ValueError('Unexpected original code archive')
  raw=z.read('original_shared_normal_receiver.py')
 if hashlib.sha256(raw).hexdigest()!=S:raise ValueError('Original paid reference code SHA')
 return raw
def main():
 p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--sha',required=True);p.add_argument('--output',type=Path,required=True);o=p.parse_args()
 scene=o.scene.resolve();out=o.output.resolve();assert out.is_relative_to(T/'k2_scene_a_replay_20261230');out.mkdir(parents=True,exist_ok=True)
 assert not sys.flags.optimize and sha(scene)==o.sha and sha(C34)==CP and sha(BUNDLE/'bundle.py')==BP
 for a,b in PINS.items():
  if a!=BUNDLE/'bundle.py':assert sha(a)==b
 if os.name=='nt':
  k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
 allow=[out,ROOT/'.venv',PULSE,HT,BUNDLE,Path(__file__).parent];files=set(PINS)|{scene,SRC,C34};deny=[]
 def guard(event,args):
  if event!='open' or not args or isinstance(args[0],int) or not isinstance(args[0],(str,bytes,os.PathLike)):return
  a=Path(os.fsdecode(args[0])).resolve()
  if a.is_relative_to(ROOT) and a not in files and not any(a.is_relative_to(v) for v in allow):deny.append(str(a));raise PermissionError('source or previous data forbidden')
 sys.addaudithook(guard)
 try:open(ROOT/'datasets/bistro/bistro.gltf','rb')
 except PermissionError:pass
 else:raise RuntimeError('guard')
 sys.path[:0]=[str(HT),str(PULSE),str(BUNDLE)]
 import numpy as np,torch,zstandard as zstd
 from torch import nn
 from torch.nn import functional as F
 from codec.models.modules.decoder import Decoder
 from scipy.ndimage import gaussian_filter
 from PIL import Image,features
 import packet
 from bundle import Bundle
 torch.set_num_threads(2);assert features.version('jpg_2000')=='2.5.4'
 ns=dict(torch=torch,nn=nn,F=F,np=np,Decoder=Decoder,zstd=zstd,struct=struct,zlib=zlib,io=io,C=64,RATES=(0,64,192))
 extract(HT/'train.py',('output_physical','decoder_module','expander','Receiver','load_receiver'),ns)
 extract(HT/'encode_native.py',('paid_qp','one_page','maps_from_u8'),ns)
 j2=dict(np=np,io=io,struct=struct,Image=Image);extract(C34,('cod_info','decode'),j2)
 gm=dict(Path=Path,np=np,struct=struct,zlib=zlib,hashlib=hashlib,json=json,gaussian_filter=gaussian_filter,decode_j2k=j2['decode'],Packet=packet.Packet,load_receiver=ns['load_receiver'],one_page=ns['one_page'],maps_from_u8=ns['maps_from_u8'],P=256,T=512,N=4096,RADIUS=12,SIGMA=4.,MAGIC=b'OEGNAT01',HEADER=struct.Struct('<8sHHHHI'),ENTRY=struct.Struct('<IIffI'),G_MAGIC=b'OEGNGP01')
 names={'unpack_index','physical_normal','gaussian','NormalCarrier','GroupReceiver'}
 selected=[x for x in ast.parse(trusted_normal_source().decode('utf-8-sig')).body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
 if {x.name for x in selected}!=names:raise ValueError('Original reviewed function set changed')
 exec(compile(ast.Module(body=selected,type_ignores=[]),'trusted_original_shared_normal_receiver.py','exec'),gm)
 b=Bundle(scene);a=b.routes[5];assert a==b.routes[87] and a['decoder']=='shared_native_normal_group_direct';roles=b.components(5)
 assert set(roles)=={'group_index.oegngp','base_5.oeght','base_87.oeght','normal.oegnat','shared_prior.oeghtprior','reference_receiver.py'} and roles['reference_receiver.py']['sha256']==S
 for name,z in roles.items():
  data=b.blob(z['sha256']);assert len(data)==z['B']
  if name!='reference_receiver.py':(out/name).write_bytes(data)
 # Original trusted reference code is never executed from scene blob. All original payloads authenticated above.
 start=time.perf_counter();g=gm['GroupReceiver'](out,out/'shared_prior.oeghtprior');assert g.carrier.mode==0
 keys=('albedo','nx','ny','ao','rough','metal','aux');hs={mi:{k:hashlib.sha256() for k in keys} for mi in (5,87)}
 reads=[];first={};last={};yy0={}
 for y in range(0,4096,256):
  rows={mi:{k:np.empty((256,4096,3) if k=='albedo' else (256,4096),np.float32) for k in keys} for mi in (5,87)}
  for x in range(0,4096,256):
   # Same actual mature direct carrier shared across aliases; no other normal source.
   n=g.normal_patch(y,x,256,256)
   for mi in (5,87):
    g.a_page_reads=[];base=g.basepage(mi,x,y)[16:272,16:272];d=ns['maps_from_u8'](base);d['nx']=n[...,0];d['ny']=n[...,1]
    for k in keys:rows[mi][k][:,x:x+256]=d[k]
    if y==0 and x==0:first[mi]={k:v.copy() for k,v in d.items()}
    if y==0 and x==3840:last[mi]={k:v.copy() for k,v in d.items()}
    reads.extend(z['stats']['actual_cold_page_read_bytes'] for z in g.a_page_reads)
  for mi in (5,87):
   for k in keys:hs[mi][k].update(rows[mi][k].tobytes())
 result=[]
 for mi in (5,87):
  a1,s1=g.page(mi,0,0);a2,s2=g.page(mi,0,0);a3,s3=g.page(mi,3840,0)
  err=lambda a,b:max(float(np.max(np.abs(a[k]-b[k]))) for k in keys)
  core=lambda q:{k:v[16:272,16:272] for k,v in q.items()}
  repeat=err(a1,a2);wrap=err({k:v[:,:32] for k,v in a1.items()},{k:v[:,-32:] for k,v in a3.items()});full=max(err(core(a1),first[mi]),err(core(a3),last[mi]));assert max(repeat,wrap,full)==0
  result.append(dict(material=mi,all_field_SHA={k:hs[mi][k].hexdigest() for k in keys},actual_native_hw9=[4096,4096,9],actual_page_count=256,actual_repeat_max=repeat,actual_wrap_max=wrap,actual_local_core_vs_stream_max=full,actual_local_read_stats=[{k:v for k,v in s.items() if k!='actual_base_page_reads'} for s in (s1,s2,s3)]))
 assert result[0]['all_field_SHA']['nx']==result[1]['all_field_SHA']['nx'] and result[0]['all_field_SHA']['ny']==result[1]['all_field_SHA']['ny']
 proof=dict(status='ACTUAL_SHARED_NORMAL_5_87_PAID_COLD_CPU',scene_sha=o.sha,source_ref_sha=S,openjpeg_source_sha=CP,bundle_source_sha=BP,paid_roles={k:{'B':v['B'],'SHA':v['sha256']} for k,v in roles.items()},actual_group_total_B=sum(v['B'] for v in roles.values()),actual_private_nonshared_B=sum(v['B'] for k,v in roles.items() if k!='shared_prior.oeghtprior'),actual_native_page_count=512,actual_max_base_group_cold_page_B=max(reads),actual_seconds=time.perf_counter()-start,source_read_negative_control_count=len(deny),rows=result,scope='Independent source-free actual original GroupReceiver, original direct normal paid once shared across two aliases, CPU row stream complete all fields; only hashes saved. Source pixels/old native inaccessible; scene-supplied reference SHA verified against exact trusted local source but never executed. Group payloads extracted whole from paid scene, indexed reads inside. No GPU, Mip/BC/runtime claims.')
 (out/'actual_shared_normal_cold_replay_receipt.json').write_text(json.dumps(proof,indent=2)+'\n','utf8');print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
