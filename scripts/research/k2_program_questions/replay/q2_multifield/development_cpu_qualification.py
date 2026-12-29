"""Development-only authentic Material Maker public complete graph CPU qualification; no holdout access."""
from pathlib import Path
import sys,os,json,copy,hashlib,time,subprocess,traceback,shutil,math
import numpy as np
from PIL import Image
ROOT=Path(r'D:\oegproc')
W=ROOT/'artifacts/tmp_probes/k2_multifield_proposals_20261229/development'
CORPUS=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C41_author_corpus'
BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
AUTHOR=BASE/'author/addons/material_maker/nodes'
MM=BASE/'portable/material_maker_1_8_windows/material_maker.exe'
ICD=Path(r'C:\Program Files\Google\Chrome\Application\159.0.8154.113\vk_swiftshader_icd.json')
sys.path.insert(0,str(BASE/'exr_reader'));import OpenEXR
sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
from common import restrict_cpu
restrict_cpu()
N=256;EXP=8;MAXTIME=150
ORDER=(2077,2087,2079,2080,303,331,1099,366,678,169,156,221,446,55,1023,391,545,1241)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')
M0=read(AUTHOR/'material.mmg')['shader_model']
SCHEMAS={}
def builtin(t):
 if t not in SCHEMAS:
  p=AUTHOR/f'{t}.mmg'
  try:SCHEMAS[t]=(read(p),p)
  except (FileNotFoundError,json.JSONDecodeError):SCHEMAS[t]=(None,None)
 return SCHEMAS[t]
def resolutions(node):
 """Resolution only: literal original buffer/material/export contract, explicit 'size' shader type, or source remote widget documented as image resolution."""
 t=node.get('type');p=node.get('parameters',{})
 out={}
 if not isinstance(p,dict):return out
 if t in ('material','material_export','export','buffer') and 'size' in p:
  out['size']=f'original author {t} native output/buffer resolution exponent'
 sm=node.get('shader_model')
 if isinstance(sm,dict):
  for s in sm.get('parameters',[]):
   if s.get('type')=='size' and s.get('name') in p:out[s['name']]='original embedded shader type=size (resolution exponent)'
 def widgets(v,origin):
  for x in v or []:
   if not isinstance(x,dict):continue
   name=x.get('name');short=str(x.get('shortdesc','')).strip().lower();long=str(x.get('longdesc','')).lower()
   if name in p and ('resolution' in short or ('resolution' in long and short in ('size','resolution'))):
    out[name]=origin+': '+str(x.get('longdesc') or x.get('shortdesc'))
 if t=='remote':widgets(node.get('widgets'),'original embedded remote widget')
 g,src=builtin(t) if isinstance(t,str) else (None,None)
 if g:
  for x in g.get('nodes',[]):
   if x.get('type')=='remote':widgets(x.get('widgets'),f'original {src.name} SHA {sha(src)}')
 return out
def adapt(g):
 d=copy.deepcopy(g);changes=[];retained=[]
 def visit(n,path):
  if not isinstance(n,dict):return
  p=n.get('parameters',{});r=resolutions(n)
  for k,origin in r.items():
   v=p[k]
   # Only genuine integer exponent. Keep smaller original buffers; exact output size 256.
   if isinstance(v,(int,float)) and not isinstance(v,bool) and float(v).is_integer() and 4<=v<=13:
    target=EXP if n.get('type') in ('material','material_export','export') else min(int(v),EXP)
    if v!=target:
     p[k]=float(target) if isinstance(v,float) else int(target)
     changes.append(dict(path=path,node_type=n.get('type'),parameter=k,original_value=v,actual_value=p[k],resolution_provenance=origin))
   else:retained.append(dict(path=path,parameter=k,actual_unmodified_value=v,reason='not an integer author exponent in known safe range'))
  if isinstance(p,dict):
   for k,v in p.items():
    if k not in r and isinstance(v,(int,float)) and k=='size' and 9<=v<=13 and float(v).is_integer():retained.append(dict(path=path,parameter=k,actual_unmodified_value=v,reason='no verified author resolution schema; not altered'))
  for i,c in enumerate(n.get('nodes',[])):visit(c,path+'/'+str(c.get('name',i)))
 visit(d,'root')
 return d,changes,retained
def output_pbr(g):
 found=[n for n in g.get('nodes',[]) if n.get('type') in ('material','material_export')]
 if len(found)!=1:raise ValueError(f'expected exactly one genuine original top-level material output, found {len(found)}')
 mat=found[0];sm=mat.get('shader_model',M0)
 assert isinstance(sm,dict) and 'inputs' in sm
 return mat,sm
def files_for(raw,name,suffix):
 exact=raw/f'actual_256_{name}.{suffix}'
 paths=list(raw.glob(f'*_{name}.{suffix}'))
 if exact.is_file():return exact
 if len(paths)==1:return paths[0]
 if len(paths)==0:return None
 raise ValueError(f'ambiguous original output {name}: {[p.name for p in paths]}')
def extract(d,raw,obs):
 mat,sm=output_pbr(d);params=mat.get('parameters',{});ports={v['name']:(j,v) for j,v in enumerate(sm['inputs'])}
 con={str(sm['inputs'][int(c['to_port'])]['name']):c for c in d.get('connections',[]) if c.get('to')==mat['name']}
 def inp(k):
  if k not in ports:raise ValueError(f'original author material schema lacks required port {k}')
  return ports[k][1]['default']
 def scalar(file,port):
  p=files_for(raw,file,'exr')
  if p is None:
   if port in con:raise ValueError(f'connected original field missing: {port} ({file})')
   default=inp(port)
   if default.startswith('$'):
    name=default[1:];v=params.get(name)
    if v is None:
     s=next(z for z in sm['parameters'] if z['name']==name);v=s['default']
   else:v=float(default)
   v=float(v);assert 0<=v<=1
   return np.full((N,N),v,np.float32),dict(origin='actual author unconnected input default',port=port,default=default,value=v)
  ch=OpenEXR.File(str(p),separate_channels=True).channels();key='R' if 'R' in ch else ('Y' if 'Y' in ch else None)
  if key is None:raise ValueError(f'no author scalar channel R/Y in {p.name}: {list(ch)}')
  a=ch[key].pixels.astype(np.float32)
  if a.shape!=(N,N):raise ValueError(f'native size mismatch {p.name}: {a.shape}')
  for k in ('G','B'):
   if k in ch and not np.array_equal(ch[k].pixels,ch[key].pixels):raise ValueError(f'original physical scalar contains non-equal RGB {p.name}')
  if not np.all(np.isfinite(a)) or float(a.min())<-.001 or float(a.max())>1.001:raise ValueError(f'physical scalar outside finite [0,1] {p.name}: {a.min()} {a.max()}')
  return np.clip(a,0,1),dict(origin='actual original EXR native output',port=port,name=p.name,sha=sha(p),min=float(a.min()),max=float(a.max()),numeric_clamp_only_roundoff=True)
 p=files_for(raw,'albedo','png')
 if p is None:
  if 'albedo_tex' in con or 'opacity_tex' in con:raise ValueError('connected original albedo or opacity absent')
  if inp('albedo_tex')!='vec3(1.0)' or inp('opacity_tex')!='1.0':raise ValueError('unsupported original color/opacity default; no guessed values')
  alb=np.ones((N,N,3),np.float32);aux=np.ones((N,N),np.float32)
  rc=dict(origin='actual author unconnected white RGB and opaque defaults',albedo_default=inp('albedo_tex'),opacity_default=inp('opacity_tex'))
 else:
  a=np.asarray(Image.open(p))
  if a.shape[:2]!=(N,N) or a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]<3:raise ValueError(f'actual author albedo native format unsupported {p.name}, {a.shape}/{a.dtype}')
  alb=a[:,:,:3].astype(np.float32)/255
  if a.shape[2]==4:aux=a[:,:,3].astype(np.float32)/255;alpha='actual literal exported alpha'
  elif 'opacity_tex' not in con and inp('opacity_tex')=='1.0':aux=np.ones((N,N),np.float32);alpha='actual author unconnected opaque default'
  else:raise ValueError('connected actual source opacity missing')
  rc=dict(origin='actual original PNG native output',name=p.name,sha=sha(p),alpha_origin=alpha,actual_alpha_range=[float(aux.min()),float(aux.max())])
 p=files_for(raw,'normal','png')
 if p is None:
  if 'normal_tex' in con:raise ValueError('connected original normal absent')
  # Input original default vec3(.5) transformed to same neutral XY by exact original Blender output; no new XYZ invented.
  if inp('normal_tex')!='vec3(0.5)':raise ValueError('unsupported original normal default; no guessed values')
  nx=np.zeros((N,N),np.float32);ny=nx.copy()
  rn=dict(origin='actual author unconnected neutral XY default',source_default=inp('normal_tex'),physical_y_flip=True)
 else:
  a=np.asarray(Image.open(p))
  if a.shape[:2]!=(N,N) or a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]<3:raise ValueError(f'actual author normal native format unsupported {p.name}: {a.shape}/{a.dtype}')
  v=a[:,:,:3].astype(np.float32)/127.5-1;length=np.linalg.norm(v,axis=2)
  low=int(np.count_nonzero(length<.05));zneg=int(np.count_nonzero(v[:,:,2]<-.01))
  if low:raise ValueError(f'actual connected normal contains {low} near-zero vectors, preserve raw but no guessed normal')
  if zneg:raise ValueError(f'actual connected normal contains {zneg} strictly back-facing tangent vectors; incompatible canonical positive hemisphere; preserve raw')
  v/=np.maximum(length[:,:,None],1e-8);nx=v[:,:,0];ny=-v[:,:,1]
  rn=dict(origin='actual original native tangent normal PNG',name=p.name,sha=sha(p),physical_y_flip=True,actual_rgb_vector_length_range=[float(length.min()),float(length.max())],actual_negative_z_count=zneg)
 rough,rr=scalar('rough','roughness_tex');metal,mm=scalar('metal','metallic_tex');ao,aa=scalar('occlusion','ao_tex')
 np.savez(obs,albedo=alb,nx=nx,ny=ny,rough=rough,metal=metal,ao=ao,aux=aux)
 return dict(actual_native_wh=[N,N],actual_npz_sha=sha(obs),actual_npz_B=obs.stat().st_size,actual_source_fields={'albedo':rc,'normal':rn,'rough':rr,'metal':mm,'ao':aa},actual_author_material_node=mat['name'],actual_connected_ports=sorted(con),actual_author_preview_controls=params,
  actual_other_original_files=[p.name for p in raw.iterdir() if p.is_file() and ('displace' in p.name or 'mask' in p.name or 'sss' in p.name or 'emission' in p.name)],
  field_semantics='Actual author native raw export fields, sRGB source RGB, normalized tangent XY with physical Y flip, explicit original raw author defaults only; literal alpha. Original preview multipliers and mask tint controls separately recorded, not silently baked. Native nine-field arrays use albedo RGB+Nx/Ny/rough/metal/AO/Aux. No missing connected field substituted.')
def run(row,sample):
 w=W/'programs'/sample;w.mkdir(exist_ok=True);out=w/'raw256';out.mkdir(exist_ok=True)
 original=CORPUS/f'author_graph_{row["id"]}.ptex';assert sha(original)==row['actual_graph_sha'];src=w/'actual_original_author.ptex'
 if not src.exists():shutil.copyfile(original,src)
 assert sha(src)==row['actual_graph_sha']
 metadata=w/'source_author_metadata.json';write(metadata,row)
 g=read(src);d,changes,retained=adapt(g);p=w/'actual_256.ptex';p.write_text(json.dumps(d,separators=(',',':'),ensure_ascii=False),'utf8')
 receipt=dict(sample=sample,original_id=row['id'],original_name=row['name'],original_author=row['author'],declared_license=row['declared_license'],original_source_sha=sha(src),actual_graph_sha=sha(p),original_graph_B=src.stat().st_size,actual_graph_B=p.stat().st_size,
    actual_author_response_sha=row['actual_response_sha'],actual_topology_unchanged=True,actual_original_parameters_preserved_in_original_graph=True,actual_only_resolution_changes=changes,actual_retained_unverified_size_fields=retained,
    actual_detected_external_refs=row.get('actual_detected_external_file_refs'),actual_detected_image_nodes=row.get('actual_detected_image_nodes'),actual_source_public_api=f'https://www.materialmaker.org/api/getMaterial?id={row["id"]}',actual_source_material_exports=row['actual_material_exports'])
 env=os.environ.copy();env.update(VK_DRIVER_FILES=str(ICD),VK_ICD_FILENAMES=str(ICD))
 cmd=[str(MM),'--rendering-driver','vulkan','--rendering-method','forward_plus','--export-material','--target','Blender','--size',str(N),'-o',str(out),str(p)]
 log=out/'actual_cpu_original_cli.log';t=time.perf_counter()
 try:
  with log.open('wb') as f:
   proc=subprocess.Popen(cmd,cwd=MM.parent,stdout=f,stderr=subprocess.STDOUT,env=env,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
   try:
    import psutil
    p1=psutil.Process(proc.pid);aff=p1.cpu_affinity();p1.cpu_affinity(aff[:min(4,len(aff))])
   except Exception:pass
   try:rc=proc.wait(timeout=MAXTIME)
   except subprocess.TimeoutExpired:
    # Stop only this actual isolated subprocess we launched.
    proc.kill();proc.wait();rc=124
  elapsed=time.perf_counter()-t
  ls=log.read_text('utf8',errors='replace');cpu='Using Device' in ls and 'swiftshader' in ls.lower() and 'nvidia geforce' not in ls.lower()
  receipt.update(actual_command=cmd,actual_return_code=rc,actual_seconds=elapsed,actual_cpu_swiftshader_confirmed=cpu,actual_cpu_log_sha=sha(log),actual_cpu_log_head=ls[:1800],actual_original_executable_sha=sha(MM),actual_swiftshader_icd=str(ICD),actual_swiftshader_icd_sha=sha(ICD),actual_swiftshader_driver_sha=sha(ICD.parent/'vk_swiftshader.dll'),
   actual_output_files=[dict(name=x.name,bytes=x.stat().st_size,sha=sha(x)) for x in sorted(out.iterdir()) if x.is_file()])
  if rc!=0 or not cpu:raise ValueError(f'actual source CLI failed or CPU not verified rc={rc}, swift={cpu}')
  obs=W/'observations'/f'{sample}.npz';f=extract(d,out,obs)
  receipt.update(status='ACTUAL_COMPLETE_NATIVE_9_FIELDS',actual_fields=f)
 except Exception as e:
  receipt.update(status='ACTUAL_ORIGINAL_INCOMPLETE_OR_FAILED',actual_error=str(e),actual_error_type=type(e).__name__)
  if not 'actual_seconds' in receipt:receipt['actual_seconds']=time.perf_counter()-t
  if log.is_file():receipt['actual_cpu_log_sha']=sha(log)
 write(W/'metadata'/f'{sample}.json',receipt)
 print('DEVELOPMENT_GRAPH',sample,row['id'],row['name'],receipt['status'],receipt.get('actual_seconds'),receipt.get('actual_error',''),flush=True)
 return receipt
def main():
 for p in ('programs','observations','metadata'): (W/p).mkdir(exist_ok=True,parents=True)
 assert ICD.is_file() and (ICD.parent/'vk_swiftshader.dll').is_file()
 corpus=read(CORPUS/'actual_graph_corpus_capacity.json');rows={r['id']:r for r in corpus['actual_selected_CC0_source_graphs']};assert set(rows)==set(ORDER)
 records=[]
 for i,id in enumerate(ORDER,1):
  sample=f'sample_{i:03d}';p=W/'metadata'/f'{sample}.json'
  if p.exists():
   r=read(p);assert r['original_id']==id;records.append(r);continue
  r=run(rows[id],sample);records.append(r)
  write(W/'actual_progress.json',dict(attempted=len(records),complete=sum(a['status']=='ACTUAL_COMPLETE_NATIVE_9_FIELDS' for a in records),records=[dict(sample=a['sample'],id=a['original_id'],name=a['original_name'],author=a['original_author'],status=a['status'],seconds=a.get('actual_seconds'),error=a.get('actual_error')) for a in records]))
 result=dict(actual_development_only=True,actual_attempted=len(records),actual_complete=sum(a['status']=='ACTUAL_COMPLETE_NATIVE_9_FIELDS' for a in records),
 actual_original_graph_ids=list(ORDER),actual_manifest=[dict(sample=a['sample'],id=a['original_id'],name=a['original_name'],author=a['original_author'],status=a['status'],seconds=a.get('actual_seconds'),error=a.get('actual_error'),source_sha=a['original_source_sha'],modified_sha=a['actual_graph_sha'],npz_sha=a.get('actual_fields',{}).get('actual_npz_sha')) for a in records],
 actual_cpu_icd_sha=sha(ICD),actual_cpu_swiftshader_driver_sha=sha(ICD.parent/'vk_swiftshader.dll'),actual_original_executable_sha=sha(MM),
 scope='Only C41 audited publicly available author complete development graphs; no access to any holdout. Literal original graph with explicit resolution-only adjustments and actual original CPU outputs, no training model, inferred or substitute missing fields.')
 write(W/'actual_development_manifest.json',result);print('DEVELOPMENT_COMPLETE',result['actual_complete'],result['actual_attempted'],flush=True)
if __name__=='__main__':main()
