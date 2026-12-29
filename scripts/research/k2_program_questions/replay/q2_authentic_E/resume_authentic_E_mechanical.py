"""Mechanical restart of frozen original script ONLY, identical candidate graph/score/order.
Valid completed CPU forwards are parsed from existing original export and exact hash checked.
Incomplete directory preserved as interrupted checkpoint; at most 42 actual attempts including prior incomplete.
"""
import pathlib,sys,json,math,hashlib,datetime,runpy,shutil
import numpy as np
from PIL import Image
import native_composition_search as n
P=pathlib.Path(__file__).parent;SCRIPT=P/'authentic_source_adaptive_search.py'
assert n.sha(SCRIPT)=='5e25d845ae055e9de3d7ee7a3e01cbadaf9c4cbb0153b933cbe59e2542c6c05c'
out=pathlib.Path(sys.argv[sys.argv.index('--out')+1]).resolve()
prior={};history=out/'source_only_search.json'
if history.exists():
 r=json.loads(history.read_text());prior={int(q['id']):q for q in r}
 shutil.copyfile(history,out/f'prior_source_only_search_{datetime.datetime.now():%Y%m%d_%H%M%S}.json')
orig=n.run_graph
attempts=len(list(out.glob('candidate_[0-9][0-9]')))+len(list(out.glob('candidate_*.interrupted_*')))
assert attempts<=42
origmkdir=pathlib.Path.mkdir
def mkdir(self,*a,**kw):
 if self.resolve()==out and self.exists():return None
 return origmkdir(self,*a,**kw)
def cached(graph,path,N):
 global attempts
 graph=json.loads(n.canon(graph))
 for a in graph['nodes']:
  if a['type'] in ('material','normal_map2'):a['parameters']['size']=int(math.log2(N))
 expected=n.canon(graph)
 if path.exists():
  gp=path/'candidate.ptex';logp=path/'actual_native.log'
  correct=gp.exists() and gp.read_bytes()==expected
  if not correct:raise RuntimeError(f'Existing candidate graph differs from frozen expected graph {path}')
  log=logp.read_text('utf8',errors='replace') if logp.exists() else ''
  # Original candidate evaluation output fields and authoritative native exporter log.
  ok='SwiftShader Device (Subzero)' in log and 'Files succesfully exported' in log
  if ok:
   try:
    fields={}
    def png(s):return np.asarray(Image.open(path/f'candidate_{s}.png'),dtype=np.float32)/255
    a=png('albedo');v=png('normal')[:,:,:3]*2-1;v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
    fields.update(albedo=a[:,:,:3],nx=v[:,:,0],ny=-v[:,:,1],aux=a[:,:,3] if a.shape[-1]>3 else np.ones((N,N),np.float32))
    for k,s,d in [('rough','rough',1),('ao','occlusion',1),('metal','metal',0)]:
     p=path/f'candidate_{s}.exr';fields[k]=np.clip(n.OpenEXR.File(str(p),separate_channels=True).channels()['R'].pixels,0,1).astype(np.float32) if p.exists() else np.full((N,N),d,np.float32)
    assert all(v.shape[:2]==(N,N) and np.isfinite(v).all() for v in fields.values())
   except Exception as ex:raise RuntimeError(f'Completed original log but unreadable cached fields {path}: {ex}')
   hashes={p.name:n.sha(p) for p in path.iterdir() if p.is_file()}
   i=int(path.name.rsplit('_',1)[-1]) if path.name.startswith('candidate_') else None
   old=prior.get(i,{}).get('native')
   if old:
    assert old['graph_sha256']==hashes['candidate.ptex'] and old['output_file_sha256']==hashes
    receipt=old
   else:
    receipt=dict(seconds=None,native_size=N,original_compiler=str(n.EXE),original_exe_sha256=n.sha(n.EXE),log_sha256=n.sha(logp),graph_sha256=n.sha(gp),output_file_sha256=hashes,scope='Recovered actually completed native files; exact prior elapsed not available')
   print('REUSE ACTUAL',path,flush=True);return fields,receipt
  i=int(path.name.rsplit('_',1)[-1]) if path.name.startswith('candidate_') else None
  old=prior.get(i,{})
  if 'error' in old:
   print('REUSE RECORDED ORIGINAL FORWARD FAILURE',path,flush=True)
   raise RuntimeError(old['error'])
  # Incomplete, not genuine successful forward. Preserve raw log/graph to append audit.
  p=path.with_name(path.name+'.interrupted_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
  path.rename(p);print('PRESERVED INCOMPLETE',p,flush=True)
 if path.name.startswith('candidate_'):
  attempts+=1
  if attempts>42:raise RuntimeError('Actual physical forward cap42 reached including previously interrupted attempts')
 return orig(graph,path,N)
pathlib.Path.mkdir=mkdir;n.run_graph=cached
sys.argv[0]=str(SCRIPT)
runpy.run_path(str(SCRIPT),run_name='__main__')
