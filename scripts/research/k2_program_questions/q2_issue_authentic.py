# Exact actual executed source artifact SHA256 d7c5b6a22ed131341a0c48941814ffb97fdba2eb79b0e5fa321d54d39ca0dbff; rooted replay adapter only.
from pathlib import Path
import sys,os,json,copy,hashlib,struct,zlib,subprocess,time
import numpy as np
from PIL import Image
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ['OEG_Q2_AUTHENTIC_TRUTH_REPLAY']).resolve(); assert W != ROOT/'artifacts/tmp_probes/k2_authentic_holdout_20261229'
PRIVATE=W/'issuer_private';OBS=W/'observations';BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
SOURCE=Path(os.environ.get('OEG_Q2_AUTHENTIC_SOURCE',str(ROOT/'artifacts/tmp_probes/k2_authentic_holdout_20261229/issuer_private'))).resolve(); ORIGINAL=SOURCE/'actual_original_author.ptex';MM=BASE/'portable/material_maker_1_8_windows/material_maker.exe'
sys.path.insert(0,str(BASE/'exr_reader'))
import OpenEXR
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,d):assert not p.exists(),p;p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8')
def prep():
 d=read(ORIGINAL);sel=read(SOURCE/'selected_private.json');qual=SOURCE/'broadened_eligibility_prereg.json'; assert sha(ORIGINAL)==sel['actual_graph_sha']
 rec=dict(actual_unmodified_author_graph_sha=sha(ORIGINAL),actual_unmodified_author_graph_B=ORIGINAL.stat().st_size,actual_author_selection=sel,actual_public_broadened_eligibility_sha=sha(qual),actual_programs={},scope='Authentic existing public CC0 complete original stock graph. Only explicit material and normal buffer resolution changed to native 256/2048, original topology, every other authored parameter and seed preserved. Source truth hidden before actual observations.')
 for n in (256,2048):
  g=copy.deepcopy(d);exp=n.bit_length()-1;changes=[]
  for node in g['nodes']:
   if node['type'] in ('material','normal_map','normal_map2'):
    assert 'size' in node['parameters']
    old=node['parameters']['size'];node['parameters']['size']=exp
    changes.append(dict(actual_node_name=node['name'],original=old,native=exp))
  p=PRIVATE/f'truth_{n}.ptex';p.write_text(json.dumps(g,separators=(',',':'),ensure_ascii=False),'utf8')
  # Decode exact program payload from true serialized packet.
  raw=p.read_bytes();z=zstd.ZstdCompressor(level=12).compress(raw);b=struct.pack('<8sHHII',b'OEGQ2AUT',n,n,len(raw),len(z))+z;b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
  zp=PRIVATE/f'truth_{n}.oegq2aut';zp.write_bytes(b);rr=zp.read_bytes()
  assert zlib.crc32(rr[:-4])&0xffffffff==struct.unpack_from('<I',rr,len(rr)-4)[0] and zstd.ZstdDecompressor().decompress(rr[20:-4],max_output_size=len(raw))==raw
  rec['actual_programs'][str(n)]=dict(graph_sha=sha(p),actual_packet_B=len(b),actual_bpp=8*len(b)/n**2,actual_packet_sha=sha(zp),actual_program_roundtrip=True,actual_original_graph_B=len(raw),native_resolution_only_changes=changes)
 write(PRIVATE/'sealed_truth.json',rec);print('AUTHENTIC_TRUTH_SEALED',sha(PRIVATE/'sealed_truth.json'),flush=True)
 return rec
def execute(n,rec):
 p=PRIVATE/f'truth_{n}.ptex';assert sha(p)==rec['actual_programs'][str(n)]['graph_sha']
 g=read(p);mat=next(v for v in g['nodes'] if v['type']=='material')
 original_model=read(BASE/'author/addons/material_maker/nodes/material.mmg')['shader_model']
 assert all(mat['parameters'][k]==1 for k in ('normal','roughness'))
 assert all(mat['parameters']['albedo_color'][k]==1 for k in 'rgba')
 raw=PRIVATE/f'raw_{n}';raw.mkdir(exist_ok=False)
 icd=Path(os.environ['VK_DRIVER_FILES']).resolve();assert icd.name=='vk_swiftshader_icd.json' and icd.is_file() and Path(os.environ['VK_ICD_FILENAMES']).resolve()==icd
 cmd=[str(MM),'--rendering-driver','vulkan','--rendering-method','forward_plus','--export-material','--target','Blender','--size',str(n),'-o',str(raw),str(p)]
 t=time.monotonic();logpath=raw/'actual_cpu_original_cli.log'
 with logpath.open('wb') as out:
  proc=subprocess.Popen(cmd,cwd=MM.parent,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
  try:
   import psutil
   own=psutil.Process(proc.pid);a=own.cpu_affinity();own.cpu_affinity(a[:min(6,len(a))])
  except Exception:pass
  try:rc=proc.wait(timeout=480)
  except subprocess.TimeoutExpired:proc.kill();proc.wait();rc=124
 elapsed=time.monotonic()-t;log=logpath.read_text('utf8',errors='replace')
 receipt=dict(return_code=rc,actual_seconds=elapsed,command=cmd,original_exe_sha=sha(MM),cpu_icd=str(icd),cpu_icd_sha=sha(icd),cpu_driver_sha=sha(icd.parent/'vk_swiftshader.dll'),actual_cpu_device_log=log[:1000],actual_log_sha=sha(logpath),files=[dict(name=x.name,actual_B=x.stat().st_size,sha=sha(x)) for x in raw.iterdir() if x.is_file()])
 write(PRIVATE/f'cpu_cli_{n}.json',receipt)
 assert rc==0 and 'Using Device' in log and 'swiftshader' in log.lower() and 'nvidia geforce' not in log,('CPU original execution failed',n,rc)
 def png(s):
  p=list(raw.glob('*_'+s+'.png'));assert len(p)==1,p;z=np.asarray(Image.open(p[0]));assert z.shape[:2]==(n,n) and z.dtype==np.uint8;return z,p[0]
 def scalar(s,port):
  paths=list(raw.glob('*_'+s+'.exr'))
  portno=next(j for j,x in enumerate(original_model['inputs']) if x['name']==port)
  conn=any(c['to']==mat['name'] and c['to_port']==portno for c in g['connections'])
  if not paths:
   assert not conn,('Missing connected original field',s)
   default=original_model['inputs'][portno]['default'];val=mat['parameters'][default[1:]] if default.startswith('$') else float(default)
   return np.full((n,n),val,np.float32),dict(origin='actual source unconnected original default',default=default,value=val)
  assert len(paths)==1
  ch=OpenEXR.File(str(paths[0]),separate_channels=True).channels();z=ch['R'].pixels.astype(np.float32)
  assert z.shape==(n,n) and np.all(np.isfinite(z)) and -.001<=z.min() and z.max()<=1.001
  for k in ('G','B'):
   if k in ch:assert np.array_equal(ch['R'].pixels,ch[k].pixels)
  return np.clip(z,0,1),dict(origin='actual original EXR native',sha=sha(paths[0]),min=float(z.min()),max=float(z.max()))
 a,al=png('albedo');normal,npth=png('normal');v=normal[:,:,:3].astype(np.float32)/127.5-1;v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
 rough,rr=scalar('rough','roughness_tex');metal,mm=scalar('metal','metallic_tex');ao,aa=scalar('occlusion','ao_tex')
 aux=a[:,:,3].astype(np.float32)/255 if a.shape[-1]>=4 else np.ones((n,n),np.float32)
 p=OBS/f'sample_E_{n}.npz';np.savez(p,albedo=a[:,:,:3].astype(np.float32)/255,nx=v[:,:,0],ny=-v[:,:,1],rough=rough,metal=metal,ao=ao,aux=aux)
 write(PRIVATE/f'actual_field_receipt_{n}.json',dict(native_wh=[n,n],actual_source_fields={'albedo':{'sha':sha(al)},'normal':{'sha':sha(npth),'physical_y_flip':True},'rough':rr,'metal':mm,'ao':aa,'aux':{'origin':'literal author output alpha' if a.shape[-1]>=4 else 'unconnected opaque default'}},actual_source_material_preview_controls=mat['parameters'],extra_original_outputs_preserved=[x.name for x in raw.glob('*_displace.exr')],scope='Native OEG nine channels only. Original source depth export preserved separately, not one of requested material channels. Author AO_LIGHT_AFFECT control is separate from raw exported AO channel, not baked into AO physical map.'))
 write(OBS/f'sample_E_{n}_receipt.json',dict(native_wh=[n,n],actual_npz_sha=sha(p),actual_observation_B=p.stat().st_size,sealed_truth_sha=sha(PRIVATE/'sealed_truth.json'),source_semantics='Authentic original author CPU SwiftShader native output; sRGB RGB, normalized tangent XY y-flipped, literal native rough/metal/AO EXRs or author unconnected defaults, literal alpha. No program identity, parameter or topology disclosed.'))
 print('AUTHENTIC_READY',n,sha(p),elapsed,flush=True)
def main():
 PRIVATE.mkdir(exist_ok=True,parents=True);OBS.mkdir(exist_ok=True,parents=True)
 p=PRIVATE/'sealed_truth.json';rec=read(p) if p.exists() else prep()
 for n in (256,2048):execute(n,rec)
if __name__=='__main__':main()
