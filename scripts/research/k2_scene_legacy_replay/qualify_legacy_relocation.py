"""Actual relocated legacy adaptive decode. Strict source/cache read guard."""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,sys,tempfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--pack',required=True,type=Path);p.add_argument('--lerc-package',required=True,type=Path);p.add_argument('--deny-repository',required=True,type=Path);p.add_argument('--work',required=True,type=Path);p.add_argument('--materials',nargs='+',required=True,type=int);a=p.parse_args()
 os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
 if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 repo=a.deny_repository.resolve();pack=a.pack.resolve();runtime=a.lerc_package.resolve();work=a.work.resolve()
 if work.exists():raise ValueError('Cold replay scratch must be entirely new')
 work.mkdir()
 if not work.is_dir() or list(work.iterdir()):raise ValueError('Invalid fresh scratch')
 deny=[];local=0
 def under(p,b):
  try:return os.path.commonpath((os.path.normcase(str(p)),os.path.normcase(str(b))))==os.path.normcase(str(b))
  except ValueError:return False
 def guard(event,args):
  nonlocal local
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  s=Path(os.path.abspath(os.fsdecode(args[0])))
  if s==pack or under(s,runtime) or (s.parent==work and (s.name.startswith('packet_') or s.name.startswith('negative_')) and s.suffix=='.bin'):
   local+=1;return
  if under(s,repo/'datasets') or under(s,repo/'artifacts'):
   deny.append(str(s));raise PermissionError('Cold legacy replay forbids original assets/cache/artifact paths')
 sys.addaudithook(guard)
 sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'k2_scene_bundle_replay'))
 from legacy_replay import LegacyAdaptive,Bundle,sha_file,FAMILIES
 import cv2;cv2.setNumThreads(2)
 b=Bundle(pack);rx=LegacyAdaptive(b,runtime);print(json.dumps(dict(status='COLD_LEGACY_REPLAY_BEGIN',actual_scene_SHA=sha_file(pack),actual_scene_B=b.size,actual_routes=len(b.routes),runtime=rx.runtime,materials=a.materials)),flush=True)
 for mi in a.materials:
  # Isolated scratch per material; no prior decoded native output of any kind.
  # Keep the actual allowed inner filenames unique in this one fresh directory.
  q=rx.native_hash(mi,work);print(json.dumps(q),flush=True)
  for f in work.glob('*.bin'):f.unlink()
 if deny:raise ValueError('Unexpected source/cache reads')
 print(json.dumps(dict(status='COLD_LEGACY_REPLAY_COMPLETE',actual_materials=len(a.materials),actual_original_source_cache_read_attempts=len(deny),actual_allowed_packet_and_runtime_opens=local,actual_code_used=sorted(rx.code_used),python_optimize=sys.flags.optimize)),flush=True)
if __name__=='__main__':main()
