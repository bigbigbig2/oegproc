from pathlib import Path
import sys,os,json,traceback,time,hashlib
W=Path(__file__).resolve().parent;ROOT=Path(r'D:\oegproc');sys.path[:0]=[str(W/'cpu_source'),str(W/'dependencies')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import torch as th
th.set_num_threads(2);th.set_num_interop_threads(2)
from diffmat import MaterialGraphTranslator as MGT,config_logger
from diffmat.translator.node_trans import ExternalInputNT
from diffmat.core.material import Renderer
config_logger('none')
print('IMPORT',th.__version__,flush=True)
rows=[]
for p in sorted((ROOT/'open_source_refs/diffmat/test/sbs/match_v1').glob('*.sbs')):
 t=time.perf_counter()
 try:
  tr=MGT(p,8,external_noise=False)
  nodes=tr.node_translators
  ext=[n.name for n in nodes if isinstance(n,ExternalInputNT)]
  row=dict(file=p.name,external=ext,nodes=len(nodes),classes=sorted(set(type(n).__name__ for n in nodes)),native_no_external=not ext,seconds=time.perf_counter()-t)
  if not ext: print('NATIVE_GRAPH',row,flush=True)
 except Exception as e:row=dict(file=p.name,error=type(e).__name__+': '+str(e),seconds=time.perf_counter()-t)
 rows.append(row)
(W/'graph_inventory.json').write_text(json.dumps(rows,indent=2),'utf8')
print('INVENTORY',len(rows),sum(r.get('native_no_external',False) for r in rows),flush=True)
