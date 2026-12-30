"""New exact trusted selected scene qualification; retain old replay algorithms/guard."""
import argparse,ctypes,json,os,sys
from pathlib import Path
R=Path("D:/oegproc")
TRUSTED="a88949a3c1e29d507b594a911c406d92b5d4b06f937364625f375115195d8fc4"
B=7122725
def main():
 p=argparse.ArgumentParser();p.add_argument("--pack",required=True,type=Path);p.add_argument("--lerc-package",required=True,type=Path);p.add_argument("--deny-repository",required=True,type=Path);p.add_argument("--work",required=True,type=Path);p.add_argument("--materials",nargs="+",required=True,type=int);a=p.parse_args()
 assert a.materials==[110,210,199]
 os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1");sys.dont_write_bytecode=True
 if os.name=="nt":ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
 repo=a.deny_repository.resolve();pack=a.pack.resolve();runtime=a.lerc_package.resolve();work=a.work.resolve()
 if work.exists():raise ValueError("Cold replay scratch must be new")
 work.mkdir();deny=[];local=0
 def under(p,b):
  try:return os.path.commonpath((os.path.normcase(str(p)),os.path.normcase(str(b))))==os.path.normcase(str(b))
  except ValueError:return False
 def guard(event,args):
  nonlocal local
  if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  s=Path(os.path.abspath(os.fsdecode(args[0])))
  if s==pack or under(s,runtime) or (s.parent==work and (s.name.startswith("packet_") or s.name.startswith("negative_")) and s.suffix==".bin"):
   local+=1;return
  if under(s,repo/"datasets") or under(s,repo/"artifacts"):
   deny.append(str(s));raise PermissionError("Cold legacy replay forbids original assets/cache/artifact paths")
 sys.addaudithook(guard)
 sys.path.insert(0,str(R/"scripts/research/k2_scene_bundle_replay"));sys.path.insert(0,str(R/"scripts/research/k2_scene_legacy_replay"));sys.path.insert(0,str(R/"scripts/research/k2_scene_fixed_dependency_audit"))
 from legacy_replay import LegacyAdaptive,Bundle,BasisReplay,require,sha_file
 from fixed_basis_dependency_guard import require_bundle_paid_basis_global_resources
 import cv2;cv2.setNumThreads(2)
 class QualifiedReallocatedLegacy(LegacyAdaptive):
  def __init__(self,b,runtime):
   # Only this newly audited exact scene is trusted; no arbitrary change of old
   # historical pinned receipt or original role/source/packet parser algorithms.
   require(b.size==B and sha_file(b.path)==TRUSTED,"Untrusted exact reallocated scene; no native codec")
   require_bundle_paid_basis_global_resources(b)
   for h in b.blobs:b.verify_blob(h)
   require(len(b.verified)==327,"Wrong full paid blob count")
   self.bundle=b;self.phys=BasisReplay(b,runtime,TRUSTED);self.runtime=self.phys.runtime
   self.code_used=set(self.phys.code_used)
 b=Bundle(pack);rx=QualifiedReallocatedLegacy(b,runtime)
 print(json.dumps(dict(status="COLD_LEGACY_REPLAY_BEGIN",actual_scene_SHA=sha_file(pack),actual_scene_B=b.size,actual_routes=len(b.routes),runtime=rx.runtime,materials=a.materials)),flush=True)
 for mi in a.materials:
  print(json.dumps(rx.native_hash(mi,work)),flush=True)
  for f in work.glob("*.bin"):f.unlink()
 if deny:raise ValueError("Unexpected source/cache reads")
 print(json.dumps(dict(status="COLD_LEGACY_REPLAY_COMPLETE",actual_materials=len(a.materials),actual_original_source_cache_read_attempts=len(deny),actual_allowed_packet_and_runtime_opens=local,actual_code_used=sorted(rx.code_used),python_optimize=sys.flags.optimize)),flush=True)
if __name__=="__main__":main()
