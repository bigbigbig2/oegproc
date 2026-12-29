"""Original Material Maker 1.8 CPU candidate executable. No search, no source/truth input."""
from pathlib import Path
import argparse,copy,hashlib,json,os,struct,subprocess,sys,time,zlib
import numpy as np
from PIL import Image
import zstandard as zstd
ROOT=Path(r'D:\oegproc')
B=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
EXE=B/'portable/material_maker_1_8_windows/material_maker.exe'
MODEL=B/'author/addons/material_maker/nodes/material.mmg'
sys.path.insert(0,str(B/'exr_reader'))
import OpenEXR
MAGIC=b'OEGCAN1\0';HEADER=struct.Struct('<8sHHII')
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n','utf8')
def canon(g):return json.dumps(g,separators=(',',':'),ensure_ascii=False).encode()
def material(g):
 m=[v for v in g['nodes'] if v['type'] in ('material','material_export')]
 assert len(m)==1,'exactly one top-level material/material_export required'
 m=m[0];stock=json.loads(MODEL.read_bytes())['shader_model']
 model=stock if m['type']=='material' else m.get('shader_model')
 assert model and isinstance(model.get('inputs'),list)
 # Qualify custom material_export only when actual original Blender required output definitions are identical.
 names=('albedo','rough','metal','normal','occlusion')
 def spec(a):
  files=a['exports']['Blender']['files'];out={}
  for f in files:
   for name in names:
    if '_'+name+'.' in f['file_name']:
     assert name not in out
     out[name]=(f['conditions'],a['outputs'][int(f['output'])],f['file_name'].split('.')[-1])
  return out
 assert spec(model)==spec(stock),'material_export uses unsupported custom Blender output semantics'
 ports={v['name']:i for i,v in enumerate(model['inputs'])}
 required=('albedo_tex','normal_tex','roughness_tex','metallic_tex','ao_tex','opacity_tex')
 assert all(k in ports for k in required)
 for key in required:
  v=model['inputs'][ports[key]];ref=next(x for x in stock['inputs'] if x['name']==key)
  assert v.get('default')==ref.get('default') and v.get('type')==ref.get('type'),('unsupported custom input semantics',key)
 con={c['to_port'] for c in g['connections'] if c['to']==m['name']}
 assert not any(ports.get(k,-999) in con for k in ('emission_tex','sss_tex')),'connected emission/SSS outside 9-channel scope'
 params=m.get('parameters',{})
 # The input contract is raw actual export, not preview shading. Reject nonunit appearance controls rather than silently bake or discard.
 assert params.get('normal',1)==1 and params.get('roughness',1)==1,'non-unit preview normal/roughness unsupported'
 assert all(params.get('albedo_color',{}).get(k,1)==1 for k in 'rgba'),'non-unit preview albedo tint unsupported'
 return m,model,ports,con
def verify_graph(g):
 assert g.get('type')=='graph' and isinstance(g.get('nodes'),list) and isinstance(g.get('connections'),list)
 def verify(x):
  if x.get('type')=='image':raise ValueError('External image node unsupported; packet cannot include unpaid source data')
  for c in x.get('nodes',[]):verify(c)
 verify(g); material(g)
 # Actual original native loader validates typed shader/ports and compiles; do not invent alternate semantics.
def adjust(g,N):
 g=copy.deepcopy(g);changed=[]
 for v in g['nodes']:
  if v['type'] in ('material','material_export','normal_map','normal_map2'):
   assert 'size' in v.get('parameters',{}),('native resolution parameter missing',v.get('name'))
   old=v['parameters']['size'];v['parameters']['size']=N.bit_length()-1
   changed.append(dict(node=v['name'],type=v['type'],old=old,new=v['parameters']['size']))
 return g,changed
def pack(raw,n,p):
 z=zstd.ZstdCompressor(level=12).compress(raw);b=HEADER.pack(MAGIC,n,n,len(raw),len(z))+z
 b+=struct.pack('<I',zlib.crc32(b)&0xffffffff);p.write_bytes(b)
def unpack(p):
 b=p.read_bytes();assert len(b)>=HEADER.size+4
 magic,w,h,rl,zl=HEADER.unpack_from(b);assert magic==MAGIC and w==h and w in (256,512,2048) and len(b)==HEADER.size+zl+4
 assert zlib.crc32(b[:-4])&0xffffffff==struct.unpack_from('<I',b,len(b)-4)[0],'packet CRC mismatch'
 raw=zstd.ZstdDecompressor().decompress(b[HEADER.size:-4],max_output_size=rl);assert len(raw)==rl
 g=json.loads(raw);verify_graph(g);return w,raw,g
def find_icd():
 env=os.environ.get('VK_DRIVER_FILES')
 if env and Path(env).name=='vk_swiftshader_icd.json' and Path(env).is_file():return Path(env).resolve()
 root=Path(r'C:\Program Files\Google\Chrome\Application')
 choices=[p for p in root.glob('*/vk_swiftshader_icd.json') if (p.parent/'vk_swiftshader.dll').is_file()]
 assert choices,'No real Chrome CPU SwiftShader Vulkan ICD available';return sorted(choices,key=lambda p:tuple(map(int,p.parent.name.split('.'))))[-1].resolve()
def compile_original(gpath,N,out):
 raw=out/'raw';raw.mkdir()
 icd=find_icd();env=os.environ.copy();env['VK_DRIVER_FILES']=env['VK_ICD_FILENAMES']=str(icd)
 cmd=[str(EXE),'--rendering-driver','vulkan','--rendering-method','forward_plus','--export-material','--target','Blender','--size',str(N),'-o',str(raw),str(gpath)]
 logp=out/'actual_cpu_native.log';t=time.monotonic()
 with logp.open('wb') as f:
  proc=subprocess.Popen(cmd,cwd=EXE.parent,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
  try:
   import psutil
   own=psutil.Process(proc.pid);a=own.cpu_affinity();own.cpu_affinity(a[:min(6,len(a))])
  except Exception:pass
  try:rc=proc.wait(timeout=240 if N<=512 else 480)
  except subprocess.TimeoutExpired:proc.kill();proc.wait();rc=124
 log=logp.read_text('utf8',errors='replace');receipt=dict(return_code=rc,actual_seconds=time.monotonic()-t,actual_command=cmd,original_exe_sha256=sha(EXE),native_stock_material_schema_sha=sha(MODEL),cpu_icd=str(icd),cpu_icd_sha256=sha(icd),cpu_driver_sha256=sha(icd.parent/'vk_swiftshader.dll'),actual_log_sha256=sha(logp),files=[dict(name=x.name,actual_bytes=x.stat().st_size,sha256=sha(x)) for x in raw.iterdir() if x.is_file()])
 save(out/'actual_native_cli_receipt.json',receipt)
 assert rc==0 and 'Using Device' in log and 'swiftshader' in log.lower() and 'nvidia geforce' not in log,'Actual original CPU export failed; inspect retained native log/receipt'
 assert 'Files succesfully exported' in log or 'Files successfully exported' in log,'Original export did not confirm completed output'
 assert not any(s in log.lower() for s in ('shader compilation failed','shader compile error','shader error:','failed to compile shader')),'Original shader compile reported error'
 return raw,receipt
def fields(g,N,raw):
 m,model,ports,con=material(g);params=m.get('parameters',{})
 def connected(k):return ports[k] in con
 def default(k):return model['inputs'][ports[k]]['default']
 def scalar(s,k):
  paths=list(raw.glob('*_'+s+'.exr'))
  if not paths:
   assert not connected(k),('Missing connected original field',k)
   d=default(k);val=params[d[1:]] if d.startswith('$') else float(d)
   val=float(val);assert 0<=val<=1
   return np.full((N,N),val,np.float32),dict(origin='original unconnected default',default=d,value=val)
  assert len(paths)==1;p=paths[0]
  ch=OpenEXR.File(str(p),separate_channels=True).channels();assert 'R' in ch
  a=ch['R'].pixels.astype(np.float32);assert a.shape==(N,N) and np.isfinite(a).all() and -.001<=a.min()<=a.max()<=1.001
  for k2 in ('G','B'):
   if k2 in ch:assert np.array_equal(ch['R'].pixels,ch[k2].pixels),'Unsupported scalar exporter RGB disagreement'
  return np.clip(a,0,1),dict(origin='actual original native EXR',sha256=sha(p),min=float(a.min()),max=float(a.max()))
 def png(s):
  paths=list(raw.glob('*_'+s+'.png'))
  assert len(paths)<=1
  if not paths:return None,None
  p=paths[0];a=np.asarray(Image.open(p));assert a.shape[:2]==(N,N) and a.dtype==np.uint8 and a.ndim==3 and a.shape[2]>=3
  return a,p
 a,ap=png('albedo');b,bp=png('normal')
 if a is None:
  assert not connected('albedo_tex') and not connected('opacity_tex'),'missing connected albedo or opacity'
  assert default('albedo_tex')=='vec3(1.0)' and default('opacity_tex')=='1.0'
  albedo=np.ones((N,N,3),np.float32);aux=np.ones((N,N),np.float32)
  alr=dict(origin='original unconnected white default');ar=dict(origin='original unconnected opacity default',value=1)
 else:
  albedo=a[:,:,:3].astype(np.float32)/255;alr=dict(origin='literal original RGB sRGB export',sha256=sha(ap))
  if a.shape[2]>=4:aux=a[:,:,3].astype(np.float32)/255;ar=dict(origin='literal original albedo alpha',sha256=sha(ap))
  else:
   assert not connected('opacity_tex') and default('opacity_tex')=='1.0','connected opacity not present in literal alpha; unsupported'
   aux=np.ones((N,N),np.float32);ar=dict(origin='original unconnected opacity default',value=1)
 if b is None:
  assert not connected('normal_tex') and default('normal_tex')=='vec3(0.5)','missing connected normal'
  nx=ny=np.zeros((N,N),np.float32);nr=dict(origin='original unconnected neutral tangent normal')
 else:
  v=b[:,:,:3].astype(np.float32)/127.5-1;norm=np.linalg.norm(v,axis=-1,keepdims=True);assert np.all(norm>1e-8)
  v/=norm;nx=v[:,:,0];ny=-v[:,:,1];nr=dict(origin='literal Blender export RGB normalized physical tangent XY, Y flipped once',sha256=sha(bp))
 rough,rr=scalar('rough','roughness_tex');metal,mr=scalar('metal','metallic_tex');ao,orr=scalar('occlusion','ao_tex')
 q=dict(albedo=albedo,nx=nx,ny=ny,rough=rough,metal=metal,ao=ao,aux=aux)
 assert all(a.dtype==np.float32 and a.shape[:2]==(N,N) and np.isfinite(a).all() for a in q.values())
 return q,dict(albedo=alr,normal=nr,rough=rr,metal=mr,ao=orr,aux=ar,material_type=m['type'],connected_fields=sorted(k for k in ports if connected(k)),preview_parameters=params,extra_original_outputs_preserved=[p.name for p in raw.iterdir() if p.name.endswith(('_displace.exr','_mask.png'))])
def main():
 p=argparse.ArgumentParser();grp=p.add_mutually_exclusive_group(required=True);grp.add_argument('--graph',type=Path);grp.add_argument('--packet',type=Path)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--resolution',type=int,choices=(256,512,2048));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 packet=a.out/'candidate.oegcan';changes=[]
 try:
  if a.graph:
   assert a.resolution is not None,'--graph requires --resolution'
   g=json.loads(a.graph.read_bytes());verify_graph(g);g,changes=adjust(g,a.resolution);raw=canon(g);pack(raw,a.resolution,packet);N,decoded,gg=unpack(packet);assert decoded==raw
  else:
   N,decoded,gg=unpack(a.packet);assert a.resolution is None or a.resolution==N
   packet.write_bytes(a.packet.read_bytes())
  gp=a.out/'decoded_program.ptex';gp.write_bytes(decoded)
  assert sha(gp)==hashlib.sha256(decoded).hexdigest()
  out,cli=compile_original(gp,N,a.out);q,r=fields(gg,N,out)
  native=a.out/'native_fields.npz';np.savez(native,**q)
  rec=dict(status='SUCCESS',native_resolution=N,source_graph_sha256=sha(a.graph) if a.graph else None,source_packet_sha256=sha(a.packet) if a.packet else None,actual_packet_bytes=packet.stat().st_size,actual_bpp=8*packet.stat().st_size/N**2,packet_sha256=sha(packet),decoded_program_sha256=sha(gp),program_roundtrip_exact=True,native_npz_sha256=sha(native),native_resolution_only_changes=changes,actual_native_cli=cli,actual_field_receipt=r,scope='Complete nine fields actual original native CPU export; shared whole original runtime not counted as product static pack; no GPU/local random access/Mip/BC certification. No external source pixels permitted.')
  save(a.out/'candidate_receipt.json',rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
 except Exception as ex:
  save(a.out/'candidate_failure.json',dict(status='FAILED',reason=repr(ex),graph=str(a.graph) if a.graph else None,packet=str(a.packet) if a.packet else None));raise
if __name__=='__main__':main()
