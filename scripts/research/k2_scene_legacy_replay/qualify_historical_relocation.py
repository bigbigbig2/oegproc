"""Cold historical family qualification in a relocated exact paid bundle."""
import argparse,ctypes,json,os,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--pack',type=Path,required=True);p.add_argument('--djxl',type=Path,required=True);p.add_argument('--deny-repository',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--materials',nargs='+',type=int,required=True);a=p.parse_args()
 os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 repo=a.deny_repository.resolve();pack=a.pack.resolve();djxl=a.djxl.resolve();root=a.work.resolve()
 if root.exists():raise ValueError('Historical scratch must be fresh')
 root.mkdir();deny=[];local=0
 def under(p,b):
  try:return os.path.commonpath((os.path.normcase(str(p)),os.path.normcase(str(b))))==os.path.normcase(str(b))
  except ValueError:return False
 def guard(event,args):
  nonlocal local
  if event=='subprocess.Popen':
   if not args or Path(args[0]).resolve()!=djxl:raise PermissionError('Only pinned djxl child allowed')
   return
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  s=Path(os.path.abspath(os.fsdecode(args[0])))
  if s==pack or s==djxl or (under(s,root) and s.suffix in ('.oegirgd','.oegirbt','.oegirpt','.j2k','.jxl','.png')):local+=1;return
  if under(s,repo/'datasets') or under(s,repo/'artifacts'):
   deny.append(str(s));raise PermissionError('Historical replay forbids original source/cache/other artifacts')
 sys.addaudithook(guard);sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'k2_scene_bundle_replay'))
 from legacy_historical import Historical,Bundle,sha_file,DJXL_SHA,DJXL_B
 import cv2,scipy;cv2.setNumThreads(2)
 b=Bundle(pack);r=Historical(b,djxl);print(json.dumps(dict(status='COLD_HISTORICAL_REPLAY_BEGIN',actual_scene_SHA=sha_file(pack),actual_scene_B=b.size,materials=a.materials,explicit_djxl_B=DJXL_B,explicit_djxl_SHA=DJXL_SHA,scipy_version=scipy.__version__)),flush=True)
 for mi in a.materials:
  w=root/f'mat{mi}';w.mkdir();out=r.run(mi,w);print(json.dumps(out),flush=True)
 if deny:raise ValueError('Unexpected source/cache read')
 print(json.dumps(dict(status='COLD_HISTORICAL_REPLAY_COMPLETE',actual_materials=len(a.materials),actual_original_source_cache_read_attempts=len(deny),actual_packet_and_explicit_runtime_opens=local,actual_code_used=sorted(r.code_used),python_optimize=sys.flags.optimize)),flush=True)
if __name__=='__main__':main()
