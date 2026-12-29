# Exact executed source artifact SHA256 9c6a6a2ee304d44fe7c8408e106492564e9b10dc701217af6e168940a316f6b4; path/replay seed adapter only.
from pathlib import Path
import sys,os,json,copy,hashlib,secrets,random,struct,zlib,subprocess,time
import numpy as np
from PIL import Image
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[3]
W=Path(os.environ['OEG_Q2_DAG_REPLAY']).resolve(); assert W != ROOT/'artifacts/tmp_probes/k2_blind_program_20261229/controlled_dag'
PRIVATE=W/'issuer_private';OBS=W/'observations';BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
ORIGINAL=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus/author_graph_1099.ptex'
MM=BASE/'portable/material_maker_1_8_windows/material_maker.exe'
sys.path.insert(0,str(BASE/'exr_reader'))
import OpenEXR
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
 assert not p.exists(),p;p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n','utf8')
def prep():
 src=json.loads(ORIGINAL.read_bytes());nodes={x['name']:x for x in src['nodes']}
 seed=int(os.environ.get('OEG_Q2_DAG_SEED','3829851168433430431'));r=random.Random(seed)
 truth=dict(topology=r.choice(['blend','warp','warp_blend']),rows=r.choice([4,6,8]),columns=r.choice([3,5,7]),fbm_scale=r.choice([8,16]),blend_amount=r.choice([.15,.35]),warp_amount=r.choice([.015,.04]))
 def build(exponent):
  d={k:copy.deepcopy(src[k]) for k in src if k not in ('nodes','connections')}
  d.update(label='Graph',name='Graph',longdesc='',shortdesc='',seed_int=0,parameters={})
  nd=[];conn=[]
  def add(name,pos,params=None):
   n=copy.deepcopy(nodes[name]);n['seed_int']=0;n['node_position']={'x':pos[0],'y':pos[1]}
   if params is not None:n['parameters']=params
   nd.append(n)
  def con(a,ap,b,bp):conn.append({'from':a,'from_port':ap,'to':b,'to_port':bp})
  m=copy.deepcopy(nodes['Material']['parameters']);m['size']=exponent
  add('Material',(600,0),m)
  add('bricks',(-650,-180),dict(bevel=.1,columns=truth['columns'],corner=.3,mortar=.08,pattern=0,repeat=1.0,round=.1,row_offset=.5,rows=truth['rows']))
  add('fbm2',(-650,160),dict(folds=0.,iterations=5.,noise=0.,offset=0.,persistence=.5,scale_x=truth['fbm_scale'],scale_y=truth['fbm_scale']))
  final='bricks'
  if truth['topology'] in ('warp','warp_blend'):
   add('warp',(-350,-100),dict(amount=truth['warp_amount'],eps=.065,mode=1))
   con('bricks',0,'warp',0);con('fbm2',0,'warp',1);final='warp'
  if truth['topology'] in ('blend','warp_blend'):
   add('blend2',(-100,-60),dict(amount1=truth['blend_amount'],blend_type1=0))
   con(final,0,'blend2',0);con('fbm2',0,'blend2',1);final='blend2'
  add('normal_map2',(180,-120),dict(buffer=1.,param2=0.,size=exponent,strength=1.))
  add('invert',(180,50),{})
  add('colorize',(180,220),dict(gradient={'interpolation':1,'points':[{'a':1.,'b':v,'g':v,'pos':p,'r':v} for p,v in ((0.,.15),(1.,.65))],'type':'Gradient'}))
  for b in ('normal_map2','invert','colorize'):con(final,0,b,0)
  con('normal_map2',0,'Material',4);con('invert',0,'Material',2);con('colorize',0,'Material',0)
  d['nodes']=nd;d['connections']=conn
  return d
 rec=dict(seed=seed,actual_private_truth=truth,original_stock_node_template_sha=sha(ORIGINAL),public_grammar='bricks3 rows4/6/8, cols3/5/7; fbm2 scales8/16; hidden topology blend2 or warp or blend2(warp,fbm); blend .15/.35, warp .015/.04. Original stock node records and input/port conventions, no existing whole graph topology used. Final height->normal_map2, invert rough, colorize .15/.65; unconnected actual AO1 metallic0 opacity1. All seeds0 and native resolution controls set. No inline shader, no replacement algorithm.',actual_programs={})
 for n in (256,2048):
  d=build(n.bit_length()-1);p=PRIVATE/f'truth_{n}.ptex';p.write_text(json.dumps(d,separators=(',',':'),ensure_ascii=False),'utf8')
  g=p.read_bytes();z=zstd.ZstdCompressor(level=12).compress(g);b=struct.pack('<8sHHII',b'OEGQ2DAG',n,n,len(g),len(z))+z;b+=struct.pack('<I',zlib.crc32(b)&0xffffffff)
  zpath=PRIVATE/f'truth_{n}.oegq2dag';zpath.write_bytes(b)
  assert zstd.ZstdDecompressor().decompress(zpath.read_bytes()[20:-4],max_output_size=len(g))==g
  rec['actual_programs'][str(n)]=dict(graph_sha=sha(p),actual_packet_B=len(b),actual_bpp=8*len(b)/n**2,actual_packet_sha=sha(zpath),actual_program_roundtrip=True,actual_original_graph_B=len(g))
 write(PRIVATE/'sealed_truth.json',rec);print('COMPOSITION_SEALED',sha(PRIVATE/'sealed_truth.json'),flush=True)
 return rec
def execute(n,rec):
 p=PRIVATE/f'truth_{n}.ptex';assert sha(p)==rec['actual_programs'][str(n)]['graph_sha']
 raw=PRIVATE/f'raw_{n}';raw.mkdir(exist_ok=False)
 icd=Path(os.environ['VK_DRIVER_FILES']).resolve();assert icd.name=='vk_swiftshader_icd.json' and icd.is_file() and Path(os.environ['VK_ICD_FILENAMES']).resolve()==icd
 cmd=[str(MM),'--rendering-driver','vulkan','--rendering-method','forward_plus','--export-material','--target','Blender','--size',str(n),'-o',str(raw),str(p)]
 logpath=raw/'actual_cpu_original_cli.log'
 t=time.monotonic()
 with logpath.open('wb') as out:
  proc=subprocess.Popen(cmd,cwd=MM.parent,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
  try:
   import psutil
   own=psutil.Process(proc.pid);available=own.cpu_affinity();own.cpu_affinity(available[:min(6,len(available))])
  except (ImportError,Exception):pass
  try:rc=proc.wait(timeout=480)
  except subprocess.TimeoutExpired:proc.kill();proc.wait();rc=124
 elapsed=time.monotonic()-t;log=logpath.read_text('utf8',errors='replace')
 receipt=dict(return_code=rc,actual_seconds=elapsed,command=cmd,cpu_icd=str(icd),cpu_icd_sha=sha(icd),cpu_driver_sha=sha(icd.parent/'vk_swiftshader.dll'),actual_cpu_device_log=log[:1000],actual_cli_log_sha=sha(logpath),files=[dict(name=x.name,actual_B=x.stat().st_size,sha=sha(x)) for x in raw.iterdir() if x.is_file()])
 write(PRIVATE/f'cpu_cli_{n}.json',receipt)
 assert rc==0 and 'Using Device' in log and 'swiftshader' in log.lower() and 'nvidia geforce' not in log,('CPU original execution failed',n,rc)
 def png(s):
  a=list(raw.glob('*_'+s+'.png'));assert len(a)==1,a;z=np.asarray(Image.open(a[0]));assert z.shape[:2]==(n,n) and z.dtype==np.uint8;return z
 a=png('albedo');nrm=png('normal');v=nrm[:,:,:3].astype(np.float32)/127.5-1;v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-8)
 r=list(raw.glob('*_rough.exr'));assert len(r)==1
 rr=OpenEXR.File(str(r[0]),separate_channels=True).channels()['R'].pixels.astype(np.float32)
 assert rr.shape==(n,n) and np.all(np.isfinite(rr)) and -.001<=rr.min() and rr.max()<=1.001
 assert not list(raw.glob('*_metal.exr')) and not list(raw.glob('*_occlusion.exr'))
 aux=a[:,:,3].astype(np.float32)/255 if a.shape[-1]>=4 else np.ones((n,n),np.float32);assert np.all(aux==1)
 p=OBS/f'sample_D_{n}.npz';np.savez(p,albedo=a[:,:,:3].astype(np.float32)/255,nx=v[:,:,0],ny=-v[:,:,1],rough=np.clip(rr,0,1),metal=np.zeros((n,n),np.float32),ao=np.ones((n,n),np.float32),aux=aux)
 write(OBS/f'sample_D_{n}_receipt.json',dict(native_wh=[n,n],actual_npz_sha=sha(p),actual_observation_B=p.stat().st_size,sealed_truth_sha=sha(PRIVATE/'sealed_truth.json'),source_semantics='Original author CPU SwiftShader native output; sRGB RGB, normalized tangent xy y-flipped, actual roughness EXR, author unconnected metallic0 and AO1, opacity literal alpha1. No graph/identity/parameter labels in public observation.'))
 print('COMPOSITION_READY',n,sha(p),elapsed,flush=True)
def main():
 PRIVATE.mkdir(exist_ok=True,parents=True);OBS.mkdir(exist_ok=True,parents=True)
 p=PRIVATE/'sealed_truth.json';rec=json.loads(p.read_bytes()) if p.exists() else prep()
 for n in (256,2048):execute(n,rec)
if __name__=='__main__':main()
