# Actual original executed source artifact SHA256 36664e44886f422d2f2e8d8a6613b87c427e0c562a92e6f77cc220f8c83d4c49; rooted replay adapter with explicit output and seed.
from pathlib import Path
import sys, json, hashlib, random, secrets, struct, zlib, time, subprocess, gc, os
import numpy as np
from PIL import Image
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ['OEG_Q2_TRUTH_REPLAY']).resolve(); assert W != ROOT/'artifacts/tmp_probes/k2_blind_program_20261229'
PRIVATE=W/'issuer_private'; OBS=W/'observations'
CORPUS=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
sys.path[:0]=[str(ROOT/'scripts/research/k2_intrinsic_relief'),str(ROOT/'src'),str(BASE/'exr_reader')]
from material_graph_author_workflow import export,state,idle,EXE
import OpenEXR
N=2048
LIB=[2077,2079,2080,2087]
TUNABLE={
2077:[('rows',12,24,2),('across',4,8,1),('relief',.8,2.3,.1),('mortar',.08,.20,.02),('damage',.12,.50,.04),('depth',.25,.70,.05)],
2079:[('relief',.25,.95,.05),('chips',.25,.75,.05),('rust',.2,.75,.05),('gloss',.30,.8,.05),('fade',.15,.55,.05),('flake',.2,.7,.05)],
2080:[('threads',80,176,8),('relief',.8,2.4,.1),('open',.1,.35,.05),('twist',.3,.7,.05),('fuzz',.15,.55,.05),('wear',.1,.45,.05)],
2087:[('size',.65,1.5,.05),('relief',1.5,4.6,.1),('crackw',.2,.65,.05),('cross',.3,.8,.05),('moss',.1,.60,.05),('flaky',.25,.85,.05)]}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_once(p,v):
 assert not p.exists(),p
 p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n','utf8')
def graph(i):
 p=CORPUS/f'author_graph_{i}.ptex'
 return json.loads(p.read_bytes()),sha(p)
def matnode(g):
 return next(n for n in g['nodes'] if n['type'] in ('material','material_export'))
def set_native(g):
 for n in g['nodes']:
  if n['type'] in ('material','material_export','normal_map2','fast_blur') and 'size' in n.get('parameters',{}):
   n['parameters']['size']=11
def prereg():
 seed=int(os.environ.get('OEG_Q2_TRUTH_SEED', '15369035721496310685'));r=random.Random(seed)
 family=r.sample(LIB,2); ids=family+[1099];r.shuffle(ids)
 rows=[]
 for a,i in zip(('A','B','C'),ids):
  g,h=graph(i);set_native(g)
  changes={}
  if i in LIB:
   node=next(n for n in g['nodes'] if n['type']=='shader' and len(n.get('shader_model',{}).get('instance',''))>1000)
   for k,lo,hi,step in r.sample(TUNABLE[i],4):
    options=[round(lo+j*step,6) for j in range(int(round((hi-lo)/step))+1)]
    old=node['parameters'][k];options=[v for v in options if abs(v-old)>=step*.99]
    v=r.choice(options);node['parameters'][k]=v;changes[k]={'original':old,'hidden':v}
  m=matnode(g)
  assert all(all(abs(v.get(k,1)-1)<1e-6 for k in 'rgba') for v in m['parameters'].values() if isinstance(v,dict) and v.get('type')=='Color')
  p=PRIVATE/f'sample_{a}.ptex';assert not p.exists();p.write_text(json.dumps(g,separators=(',',':'),ensure_ascii=False),'utf8')
  rows.append(dict(sample=a,original_author_id=i,in_family=i in LIB,original_graph_sha=h,source_program_sha=sha(p),hidden_changes=changes,source_path=str(p),native_wh=[N,N]))
 receipt=dict(version='Q2 blind v1',seed=seed,library=LIB,held_out=1099,private_rows=rows,scope='Two hidden in-family programs with four source physical parameter perturbations each; one independent complete original authored topology outside candidate library. No source labels or params in anonymous observations. All program parameter truth sealed before execution. No source pixel or encoder output in program selection. Native normal/output size=11.')
 write_once(PRIVATE/'preregistered_truth.json',receipt)
 print('Q2_TRUTH_PREREG_SHA',sha(PRIVATE/'preregistered_truth.json'),flush=True)
 return receipt
def pack(p,a):
 g=p.read_bytes();z=zstd.ZstdCompressor(level=12).compress(g)
 b=struct.pack('<8sHHII',b'OEGQ2REF',N,N,len(g),len(z))+z
 b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
 out=PRIVATE/f'sample_{a}.oegq2ref';assert not out.exists();out.write_bytes(b)
 # Independent container parse verifies actual source program roundtrip.
 raw=out.read_bytes();magic,h,w,ng,nz=struct.unpack_from('<8sHHII',raw)
 assert magic==b'OEGQ2REF' and h==w==N and len(raw)==20+nz+4 and struct.unpack_from('<I',raw,len(raw)-4)[0]==zlib.crc32(raw[:-4])&0xffffffff
 dec=zstd.ZstdDecompressor().decompress(raw[20:-4],max_output_size=ng)
 assert len(dec)==ng and dec==g
 return dict(actual_B=len(raw),actual_bpp=len(raw)*8/N**2,actual_packet_sha256=sha(out),actual_original_zstd_B=len(z),actual_header_crc_B=24,actual_reference_program_roundtrip=True)
def original_model(g):
 m=matnode(g)
 if 'shader_model' in m:return m,m['shader_model']
 return m,json.loads((BASE/'author/addons/material_maker/nodes/material.mmg').read_bytes())['shader_model']
def scalar(folder,a,suffix,port,g):
 paths=list(folder.glob('*_'+suffix+'.exr'))
 m,model=original_model(g);portno=next(j for j,x in enumerate(model['inputs']) if x['name']==port)
 conn=any(x['to']==m['name'] and int(x['to_port'])==portno for x in g['connections'])
 if not paths:
  assert not conn,('Missing actually connected scalar output',a,port)
  default=model['inputs'][portno]['default']
  val=m['parameters'][default[1:]] if default.startswith('$') else float(default)
  return np.full((N,N),val,np.float32),dict(origin='actual original unconnected parameter default',port=port,default=default,value=val)
 assert len(paths)==1
 chans=OpenEXR.File(str(paths[0]),separate_channels=True).channels();assert 'R' in chans
 v=np.asarray(chans['R'].pixels,dtype=np.float32);assert v.shape==(N,N) and np.all(np.isfinite(v))
 assert -.001<=v.min() and v.max()<=1.001,('Physical scalar out of range',a,port,float(v.min()),float(v.max()))
 for k in ('G','B'):
  if k in chans: assert np.array_equal(chans['R'].pixels,chans[k].pixels)
 return np.clip(v,0,1),dict(origin='actual original native EXR scalar',name=paths[0].name,sha=sha(paths[0]),port=port,raw_min=float(v.min()),raw_max=float(v.max()))
def png(folder,suffix):
 p=list(folder.glob('*_'+suffix+'.png'));assert len(p)==1,(folder,suffix,p)
 a=np.asarray(Image.open(p[0]));assert a.shape[:2]==(N,N) and a.dtype==np.uint8 and a.ndim==3 and a.shape[-1]>=3
 return a,p[0]
def obs(row):
 a=row['sample']; p=Path(row['source_path']);g=json.loads(p.read_bytes())
 folder=PRIVATE/f'raw_{a}'
 receiptfile=PRIVATE/f'cli_{a}.json'
 if receiptfile.exists():
  cli=json.loads(receiptfile.read_bytes())
 else:
  while not idle(state()):
   print('Q2 GPU occupied, waiting (no user programs touched)',flush=True);time.sleep(15)
  cli=export(p,folder,N);write_once(receiptfile,cli)
 assert cli['return_code']==0,('Actual original author CLI failed',a)
 al,alpath=png(folder,'albedo');normal,npth=png(folder,'normal')
 v=normal[:,:,:3].astype(np.float32)/127.5-1
 v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
 assert (v[:,:,2]>=-.01).all()
 rough,rr=scalar(folder,a,'rough','roughness_tex',g);metal,mm=scalar(folder,a,'metal','metallic_tex',g);ao,aa=scalar(folder,a,'occlusion','ao_tex',g)
 aux=al[:,:,3].astype(np.float32)/255 if al.shape[2]>=4 else np.ones((N,N),np.float32)
 out=OBS/f'sample_{a}.npz';assert not out.exists()
 np.savez(out,albedo=al[:,:,:3].astype(np.float32)/255,nx=np.ascontiguousarray(v[:,:,0]),ny=np.ascontiguousarray(-v[:,:,1]),rough=rough,metal=metal,ao=ao,aux=aux)
 ref=pack(p,a)
 r=dict(sample=a,private_truth=row,actual_source_program_reference=ref,actual_native_observation_sha=sha(out),native_wh=[N,N],actual_source_fields={'albedo':dict(sha=sha(alpath)), 'normal':dict(sha=sha(npth),physical_y_flip=True), 'rough':rr,'metal':mm,'ao':aa,'aux':dict(origin='literal albedo alpha' if al.shape[2]>=4 else 'opaque export default')},actual_author_cli=cli,shared_original_research_runtime_B=sum((x.stat().st_size for x in (EXE,EXE.parent/'override.cfg',EXE.parent/'c35_wait_device.gd'))))
 write_once(PRIVATE/f'truth_result_{a}.json',r)
 print('Q2_BLIND_OBSERVATION_READY',a,sha(out),out.stat().st_size,flush=True)
 gc.collect()
 return dict(id='sample_'+a,path=out.name,sha256=sha(out),actual_observation_B=out.stat().st_size,native_wh=[N,N])
def main():
 PRIVATE.mkdir(exist_ok=True,parents=True);OBS.mkdir(exist_ok=True,parents=True)
 prep=PRIVATE/'preregistered_truth.json'
 receipt=json.loads(prep.read_bytes()) if prep.exists() else prereg()
 public=[]
 for row in receipt['private_rows']:public.append(obs(row))
 write_once(OBS/'observations.json',dict(version='Q2 blind v1',observations=public,fields={'albedo':'sRGB float32 HxWx3','nx':'unit tangent x float32 HxW','ny':'unit tangent y (Blender export y flipped) float32 HxW','rough':'actual native EXR scalar or unconnected default','metal':'actual native EXR scalar or unconnected default','ao':'actual native EXR scalar or unconnected default','aux':'actual alpha float32 HxW'},sealed_preregistration_sha256=sha(prep),scope='Anonymous observations only; encoder must never inspect issuer_private until candidate freeze. Program identities, hidden params, raw exporter files and actual program truth bytes are private to issuer until frozen. No decoder access to source observations.'))
 print('Q2_ALL_READY',sha(OBS/'observations.json'),flush=True)
if __name__=='__main__': main()
