"""C28 original ASTex official Windows structure stage actual native asset witness."""
from pathlib import Path
import argparse, json, hashlib, zipfile, subprocess, os, time
import numpy as np
from PIL import Image
import codec as cc,audit
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu()
W=cc.W/'C28_astex_structure';R=cc.R/'C28_astex_structure'
ZIP=cc.W/'ASTex_blt_author_win.zip';A=cc.W/'ASTex_author'
ZIP_SHA='66b97b48315e5ebe861b9d77a04f89b6208c93b8b157d6d92044cbf9c2365d4b'
REV='3c1e70cb8c916e6dc4ee29480e5888da681d0bf2';REG='fe973d5'
FILES={'Algo/BLTS/blt_synthesis.cpp':'c0607d7fc9fe80b4b41304f43c005639083df6383d55b977eb21f07e012ed0d8','Algo/BLTS/noise_filter.cpp':'0e28eada6e326bb1a5e27bdf5f7e56c5d823f5f465dc0abe3548e541eb9af4e3','Algo/BLTS/noise_kmean.cpp':'acee6d58782d77f5bbaa0a0e595992c37e031484ff47998828d8b9e60879ee0c'}
EXE=W/'official/blt_synthesis/blt_synthesis.exe';INPUT=W/'mat125_source_normal_native.png'
def setup():
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    old=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(old)
    (R/'preregistered_protocol.md').write_bytes(old)
    assert sha(ZIP)==ZIP_SHA
    assert subprocess.check_output(['git','-c',f'safe.directory={A.as_posix()}','-C',str(A),'rev-parse','HEAD'],text=True).strip()==REV
    for path,digest in FILES.items():assert sha(A/path)==digest
    if not EXE.exists():
        out=(W/'official').resolve();out.mkdir()
        with zipfile.ZipFile(ZIP) as z:
            for f in z.infolist():
                assert (out/f.filename).resolve().is_relative_to(out)
            z.extractall(out)
    write_json(R/'actual_author_provenance.json',dict(source_url='https://github.com/ASTex-ICube/ASTex',source_revision=REV,source_files=FILES,source_license_sha256=sha(A/'LICENSE.txt'),official_binary_url='https://igg.unistra.fr/People/guingo/blt_synthesis_win.zip',author_actual_ZIP_SHA256=sha(ZIP),author_actual_binary_SHA256=sha(EXE),binary_source_revision_equivalence_not_assumed=True))
def prepare():
    assert not INPUT.exists()
    scene,md,src=canonical_source(125)
    x,y=src['nx'],src['ny'];assert x.shape==y.shape==(1024,1024)
    z=np.sqrt(np.maximum(1e-8,1-x*x-y*y));l=np.sqrt(x*x+y*y+z*z)
    normal=np.stack([x/l,y/l,z/l],axis=2)
    q=np.rint(np.clip(normal*.5+.5,0,1)*255).astype(np.uint8)
    Image.fromarray(q).save(INPUT)
    write_json(R/'native_source.json',dict(material=125,full_native_shape=list(q.shape),input_sha256=sha(INPUT),original_source_data_B=241959,original_normal_slot_B=119944,actual_8bit_normal_RGB_interface=True,scope='Actual original source normal XYZ, encoder observation only; full native source, original author interface.'))
    print('C28_ACTUAL_NATIVE_SOURCE',INPUT,sha(INPUT),flush=True)
def memory(pid):
    # Actual own process and available memory; no modifying other processes.
    arg=f"$p=Get-Process -Id {pid} -ErrorAction SilentlyContinue; $s=Get-CimInstance Win32_OperatingSystem; if($p){{@{{ws=[long]$p.WorkingSet64;avail=[long]$s.FreePhysicalMemory*1024}} | ConvertTo-Json -Compress}}"
    try:
        v=subprocess.check_output(['powershell.exe','-NoProfile','-Command',arg],creationflags=subprocess.CREATE_NO_WINDOW,timeout=12)
        return json.loads(v.decode('ascii',errors='ignore'))
    except Exception:return None
def complete(path):
    if not path.is_file():return False
    try:
        with Image.open(path) as im:
            assert im.size==(1024,1024)
            im.verify()
        return True
    except Exception:return False
def launch():
    assert INPUT.is_file() and EXE.is_file()
    output=INPUT.with_name(INPUT.stem+'_Generated')
    assert not output.exists()
    log=W/'actual_original_author.log';assert not log.exists()
    start=time.perf_counter();peak=0;checks=0;reason='not_started'
    sf=output/(INPUT.stem+'_filtered_S.png');nf=output/(INPUT.stem+'_filtered_N.png')
    env=dict(os.environ,ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='2',OMP_NUM_THREADS='2')
    with log.open('wb') as stream:
        p=subprocess.Popen([str(EXE),str(INPUT),'1','2'],cwd=EXE.parent,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        print('C28_ORIGINAL_PID',p.pid,flush=True)
        try:
            while p.poll() is None:
                elapsed=time.perf_counter()-start
                if complete(sf) and complete(nf):
                    reason='ORIGINAL_FIRST_STAGE_COMPLETE_LATER_UNRELATED_STAGES_CANCELLED'
                    p.terminate();p.wait(timeout=20);break
                mem=memory(p.pid);checks+=1
                if mem:
                    peak=max(peak,mem['ws'])
                    if mem['ws']>6*1024**3 or mem['avail']<4*1024**3:
                        reason='SAFETY_MEMORY_LIMIT_OWN_PROCESS_ONLY';p.terminate();p.wait(timeout=20);break
                if elapsed>1800:
                    reason='OWN_AUTHOR_TIME_BOUND_EXPIRED';p.terminate();p.wait(timeout=20);break
                if checks%12==0:print('C28_AUTHOR_RUNNING',round(elapsed),mem,flush=True)
                time.sleep(5)
            if reason=='not_started':
                reason='ORIGINAL_EXIT_FIRST_STAGE_PRESENT' if complete(sf) and complete(nf) else 'ORIGINAL_EXIT_NO_FIRST_STAGE'
        finally:
            if p.poll() is None:p.terminate();p.wait(timeout=20)
    files=[dict(path=str(x),actual_B=x.stat().st_size,sha256=sha(x)) for x in (sf,nf) if complete(x)]
    write_json(R/'actual_author_stage.json',dict(status=reason,first_stage_images=files,original_exit=p.returncode,seconds=time.perf_counter()-start,peak_own_process_workingset_B=peak,memory_checks=checks,original_input_sha256=sha(INPUT),author_exe_sha256=sha(EXE),author_log=str(log),actual_cli=[str(EXE),str(INPUT),'1','2'],scope='Original author first independent stage only, later original pipeline not claimed.'))
    print('C28_AUTHOR_RESULT',reason,len(files),time.perf_counter()-start,peak,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','launch']);a=ap.parse_args();setup()
    (prepare if a.action=='prepare' else launch)()
