"""Cold paid A anchor only; exact audited original receiver dependencies, no source reads."""
from __future__ import annotations
import argparse, ctypes, hashlib, io, json, os, struct, sys, time, zlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1')
ROOT=Path(__file__).resolve().parents[3]
T=ROOT/'artifacts/tmp_probes'
OLD=T/'k2_scene_a_replay_20261230/cold_batch_hash_only'
A=ROOT/'scripts/research/k2_scene_a_replay'
sys.path.insert(0,str(A))
import replay_a as a

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);o=p.parse_args()
 out=o.out.resolve();out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir())
 # Stable bundle reader has changed but this direct paid-component path never imports it.
 # Verify every used original receiver pin and runtime version, not the unused bundle module.
 import importlib.metadata as md
 for p,v in a.PINS.items():
  if p!=a.BUNDLE/'bundle.py':assert a.sha(p)==v,('trusted source drift',str(p))
 for k,v in a.VERS.items():assert md.version(k)==v
 if os.name=='nt':
  k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32];k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
 prior=OLD/'paid_receiver.oeghtprior';allowed={prior}
 for mi in (202,203,215):allowed.update((OLD/f'paid_{mi}.oeghtg',OLD/f'mat_{mi}_replay_receipt.json'))
 deny=[];code=[A,a.HT,a.PULSE,a.BUNDLE,ROOT/'.venv',Path(__file__).parent]
 def hook(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  x=Path(os.fsdecode(args[0])).resolve()
  if not x.is_relative_to(ROOT):return
  if x in allowed or any(x.is_relative_to(d) for d in code+[out]):return
  deny.append(str(x));raise PermissionError('paid anchor only')
 sys.addaudithook(hook)
 try:open(ROOT/'datasets/bistro/bistro.gltf','rb')
 except PermissionError:pass
 else:raise RuntimeError('source denial failed')
 sys.path[:0]=[str(a.HT),str(a.PULSE),str(a.BUNDLE)]
 import numpy as np,torch,zstandard as zstd
 from torch import nn
 from torch.nn import functional as F
 from codec.models.modules.decoder import Decoder
 import packet
 torch.set_num_threads(2)
 ns=dict(torch=torch,nn=nn,F=F,np=np,Decoder=Decoder,zstd=zstd,struct=struct,zlib=zlib,io=io,C=64,RATES=(0,64,192))
 a.extract(a.HT/'train.py',('output_physical','decoder_module','expander','Receiver','load_receiver'),ns)
 a.extract(a.HT/'encode_native.py',('paid_qp','one_page'),ns)
 gm=dict(old=packet,pathlib=__import__('pathlib'),np=np,zstd=zstd,struct=struct,MAG=b'OEGHTG01',G=4,Q=64,HEADER=packet.HEADER,ENTRY=packet.ENTRY,CRC=packet.CRC,SIZE=packet.COARSE_BYTES+packet.MASK_BYTES+64,MAXRAW=16*(packet.COARSE_BYTES+packet.MASK_BYTES+64),MAXREC=1+16*(packet.COARSE_BYTES+packet.MASK_BYTES+64)+packet.CRC.size,D=zstd.ZstdDecompressor())
 a.extract(a.GROUP_SOURCE,('GroupPacket',),gm)
 assert a.sha(prior)=='895ccc640862a7d582a7133f4c99b51e6e7d020fc8dd32543e9cc36933b13eb8'
 receiver=ns['load_receiver'](prior,'cpu');one=ns['one_page']
 for mi in (202,203,215):
  start=time.perf_counter();old=json.loads((OLD/f'mat_{mi}_replay_receipt.json').read_text('utf8'));p=OLD/f'paid_{mi}.oeghtg'
  assert a.sha(p)==old['paid_group_SHA'] and p.stat().st_size==old['paid_group_B'];q=gm['GroupPacket'](p,a.sha(prior));assert [q.height,q.width,9]==old['actual_native_shape']
  d=out/str(mi);d.mkdir();raw=d/'paid_anchor_pages.raw';dig=hashlib.sha256()
  with raw.open('wb') as f:
   for yy in range(0,q.height,256):
    row=np.empty((256,q.width,9),np.uint8)
    for xx in range(0,q.width,256):
     z,_=one(receiver,q,xx,yy,'cpu');v=np.ascontiguousarray(z[16:272,16:272]);f.write(v.tobytes());row[:,xx:xx+256]=v
    dig.update(row.tobytes())
    print('anchor',mi,yy+256,q.height,flush=True)
  assert dig.hexdigest()==old['actual_native_code_SHA']
  receipt=dict(material=mi,model_SHA=a.sha(prior),model_B=prior.stat().st_size,anchor_packet_SHA=a.sha(p),anchor_packet_B=p.stat().st_size,native_hw=[q.height,q.width],pages=old['actual_page_count'],anchor_cache_SHA=a.sha(raw),raster_SHA=dig.hexdigest(),old_replay_receipt_SHA=a.sha(OLD/f'mat_{mi}_replay_receipt.json'),actual_source_denial_count=len(deny),seconds=time.perf_counter()-start)
  (d/'anchor_receipt.json').write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
if __name__=='__main__':main()
