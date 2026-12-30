"""Complete actual source-free native decode of alternate original A recipe materials.
No source/cache/observer input. Dynamic resource guard, atomic per-material checkpoints.
"""
import os,sys,ctypes,time,contextlib,json,hashlib,pathlib,gc
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
R=pathlib.Path(__file__).resolve().parents[3];T=R/'artifacts/tmp_probes';W=T/'k2_scene_source_selector_full147_20261230';D=W/'alternate_A_native';D.mkdir(exist_ok=True)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
sys.path[:0]=[str(R/'scripts/research/k2_hierarchical_tokens'),str(T/'k2_scene_specialized_compiler_20261229'),str(R/'src')]
import numpy as np,torch
from train import load_receiver,current_gpu
from encode_native import one_page
from actual_independent_entropy_supertile import GroupPacket
from oegproc.bc_tail import gpu_lock
torch.set_num_threads(2);torch.set_num_interop_threads(1)
SHA=lambda p:hashlib.file_digest(pathlib.Path(p).open('rb'),'sha256').hexdigest();J=lambda p:json.loads(pathlib.Path(p).read_text('utf-8-sig'))
C=T/'k2_heterogeneous_scene_compiler_20261230';P=T/'k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_all254_native_pair_routes.json';pair=J(P);assert SHA(P)=='e87919cb0d490ce4681c3c86a549444bb9db77396c71ead0ad30ad03e3068c73';curr={r['candidate']['recipe'] for r in pair['rows']};rows={r['material']:r for r in pair['rows']}
cat=C/'actual_complete_147_heterogeneous_scene_catalog.json';catalog=J(cat);alt=[q for q in catalog['candidate_recipes'] if q['decoder']=='original_group4_pulse9' and q['id'] not in curr];assert len(alt)==9
# Real existing A selected full outputs use the same paid model; others decode once from exact packet, no free source.
def ramfree():
 b=(ctypes.c_ulonglong*8)();b[0]=64;ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(b));return b[2]/2**20
allitems=[]
for q in alt:
 roles={a['role']:a for a in q['components']};m=roles['shared_receiver_F16'];assert SHA(m['path'])==m['sha256'] and pathlib.Path(m['path']).stat().st_size==m['B']
 for mi in q['materials']:
  z=roles[f'material:{mi}:oeghtg'];assert SHA(z['path'])==z['sha256'] and pathlib.Path(z['path']).stat().st_size==z['B'];allitems.append((q,mi,m,z))
assert len(allitems)==17
# Choose device once for each actual material; shared GPU lock ensures other OEG tasks cooperatively exclude decode.
start=time.perf_counter()
for q,mi,m,z in allitems:
 rp=D/f'mat_{mi:03d}.json';p=D/f'mat_{mi:03d}.npy'
 if rp.exists():
  a=J(rp);assert a['model_SHA']==m['sha256'] and a['packet_SHA']==z['sha256'] and SHA(p)==a['file_sha256'];continue
 gpu=current_gpu();print('A_ALT_RESOURCE',mi,gpu,ramfree(),flush=True)
 if gpu[1]>=75 or gpu[4]<2000 or ramfree()<3000:print('REAL_GPU_OR_HOST_PRESSURE_PAUSE_ALTERNATE_A',mi,flush=True);break
 with gpu_lock('oegproc-source-selector-alt-A-complete-native',timeout_sec=30):
  gpu=current_gpu();assert gpu[1]<75 and gpu[4]>=2000 and ramfree()>=3000
  torch.cuda.set_per_process_memory_fraction(min(.55,(gpu[4]-1100)/gpu[3]));receiver=load_receiver(pathlib.Path(m['path']),'cuda');pack=GroupPacket(z['path'],m['sha256']);shape=(pack.height,pack.width,9);assert list(shape)==rows[mi]['native_shape'];tmp=p.with_suffix('.tmp.npy');a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=shape);hh=hashlib.sha256();ts=time.perf_counter()
  for y in range(0,pack.height,256):
   gpu=current_gpu()
   if gpu[4]<1000 or ramfree()<1800:raise RuntimeError(('resource guard',mi,y,gpu,ramfree()))
   v=np.empty((256,pack.width,9),np.uint8)
   for x in range(0,pack.width,256):v[:,x:x+256]=one_page(receiver,pack,x,y,'cuda')[0][16:272,16:272]
   a[y:y+256]=v;hh.update(v.tobytes())
  a.flush();del a;os.replace(tmp,p);native=hh.hexdigest();rec=dict(recipe=q['id'],material=mi,path=str(p),shape=list(shape),dtype='uint8',file_B=p.stat().st_size,file_sha256=SHA(p),native_code_sha256=native,model_SHA=m['sha256'],packet_SHA=z['sha256'],device='cuda',scope='Independent original GroupPacket/one_page complete paid M0 native source-free decode, source and evaluator not accessed.',elapsed_s=time.perf_counter()-ts)
  t=rp.with_suffix('.tmp');t.write_text(json.dumps(rec,indent=2),'utf8');os.replace(t,rp);del receiver;torch.cuda.synchronize();torch.cuda.empty_cache();gc.collect();print('A_ALT_DONE',mi,rec['file_sha256'],rec['elapsed_s'],flush=True)
print('ACTUAL_ALT_A_FINISHED',len(list(D.glob('mat_*.json'))),'of17',time.perf_counter()-start,flush=True)
