"""Actual relocation qualification harness. Expected native hashes are compared by caller, never here."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",required=True,type=Path)
    p.add_argument("--lerc-package",required=True,type=Path)
    p.add_argument("--expected-package-sha",required=True)
    p.add_argument("--deny-repository",required=True,type=Path)
    p.add_argument("--materials",nargs="+",type=int)
    p.add_argument("--all",action="store_true")
    p.add_argument("--exclude",nargs="+",type=int,default=[])
    p.add_argument("--page-material",type=int)
    a=p.parse_args()
    if bool(a.materials)==a.all:raise ValueError("Specify --all or --materials")
    os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",
                      CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1")
    if os.name=="nt":ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
    repo=a.deny_repository.resolve()
    packet=a.pack.resolve()
    runtime=a.lerc_package.resolve()
    deny=[];local_count=0
    def guard(event,args):
        nonlocal local_count
        if event!="open" or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        s=Path(os.path.abspath(os.fsdecode(args[0])))
        # normcase is critical on the actual Windows device.
        def under(path,base):
            try:return os.path.commonpath((os.path.normcase(str(path)),os.path.normcase(str(base))))==os.path.normcase(str(base))
            except ValueError:return False
        if s==packet or under(s,runtime):
            local_count+=1;return
        if under(s,repo/"datasets") or under(s,repo/"artifacts"):
            deny.append(str(s));raise PermissionError("Replay audit denies original assets/caches/external artifact paths")
    sys.addaudithook(guard)
    from bundle import Bundle
    from basis_replay import BasisReplay,FAMILIES,sha_file
    import numpy as np
    import cv2
    cv2.setNumThreads(2)
    b=Bundle(packet);rx=BasisReplay(b,runtime,a.expected_package_sha)
    mats=sorted(mi for mi,q in b.routes.items() if q["decoder"] in FAMILIES) if a.all else a.materials
    if a.exclude:
        if not a.all or not set(a.exclude)<=set(mats):raise ValueError("Exclude only explicitly completed basis materials")
        mats=[mi for mi in mats if mi not in a.exclude]
    print(json.dumps(dict(status="ACTUAL_RELOCATION_REPLAY_BEGIN",package_SHA=sha_file(packet),package_B=b.size,
                          recipes=len(b.metadata["recipes"]),routes=len(b.routes),groups=len(b.groups),
                          slots=len(b.slots),runtime=rx.runtime,materials=mats)),flush=True)
    for mi in mats:print(json.dumps(rx.native_hash(mi)),flush=True)
    if a.page_material is not None:
        x,s=rx.page(a.page_material,0,0);y,_=rx.page(a.page_material,0,0)
        if x.shape!=(288,288,9) or not np.array_equal(x,y):raise ValueError("Actual repeated paid page mismatch")
        print(json.dumps(dict(actual_page_material=a.page_material,actual_page_SHA=hashlib.sha256(x.tobytes()).hexdigest(),
                              actual_page_repeat_max=0,actual_page_stats=s)),flush=True)
    if deny:raise ValueError("Unexpected original source/cache reads")
    print(json.dumps(dict(status="ACTUAL_RELOCATION_REPLAY_COMPLETE",actual_materials=len(mats),
                          actual_verified_components=len(b.verified),actual_trusted_paid_code_SHA=sorted(rx.code_used),
                          actual_original_source_cache_or_external_artifact_read_attempts=len(deny),
                          actual_packet_and_explicit_runtime_opens=local_count,python_optimize=sys.flags.optimize,
                          scope="Actual M0 research-only native hash. Generic trusted codec runtime separate; no product Mip/BC/GPU/visual proof.")),flush=True)
if __name__=="__main__":main()
