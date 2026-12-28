"""Only author native OpenCL compatibility execution under existing project GPU lock."""
from pathlib import Path
import subprocess,sys,os,time,json
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228'
P=W/'multiscale_label_map_port';E=W/'multiscale_label_env/Scripts/python.exe'
sys.path.insert(0,str(ROOT/'src'))
from oegproc.bc_tail import gpu_lock
def state():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return int(s[0]),int(s[1])
def run(args,log,timeout,checkpoint_suffix="",mat=5):
    a=state();print('GPU_EXTERNAL_BEFORE',a,flush=True)
    if a[0]>12 or a[1]>=2500:return 100
    with gpu_lock('oegproc-c23-original-label-author',timeout_sec=5):
        a=state()
        if a[0]>12 or a[1]>=2500:return 100
        with log.open('wb') as f:
            try:
                t=time.perf_counter();p=subprocess.run([str(E),str(P/'src/multiscale_extraction.py'),*args],cwd=P/'src',env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',OEG_AUTHOR_ATOMIC_CHECKPOINT=str(P/f'mat{mat}_actual_atomic{checkpoint_suffix}.npy'),OEG_AUTHOR_HSLIC_CHECKPOINT=str(P/f'mat{mat}_actual_hslic{checkpoint_suffix}.mat'),OEG_AUTHOR_MERGE_CHECKPOINT=str(P/f'mat{mat}_actual_merges{checkpoint_suffix}.json')),stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
            except subprocess.TimeoutExpired:
                f.write(b'\nOWN AUTHOR PROCESS TIME BOUND EXPIRED\n');return 124
    print('AUTHOR_EXIT',p.returncode,'seconds',time.perf_counter()-t,'log',str(log),flush=True);return p.returncode
if __name__=='__main__':
    if '--help-only' in sys.argv:sys.exit(run(['--help'],P/'author_cli_help.log',90))
    elif '--mat5-native' in sys.argv:
        inp=P/'mat5_native_albedo.png';out=P/'mat5_native_author_state.htex';assert inp.is_file() and not out.is_file()
        k=1
        while (P/f'mat5_native_attempt{k:02}.log').exists():k+=1
        sys.exit(run([str(inp),str(out),'--clustering_algorithum','NMF','--do_compression'],P/f'mat5_native_attempt{k:02}.log',600))
    elif '--mat5-native-corrected' in sys.argv:
        inp=P/'mat5_native_albedo.png';out=P/'mat5_native_author_state_corrected.htex';assert inp.is_file() and not out.is_file()
        k=1
        while (P/f'mat5_corrected_attempt{k:02}.log').exists():k+=1
        sys.exit(run([str(inp),str(out),'--clustering_algorithum','NMF','--do_compression'],P/f'mat5_corrected_attempt{k:02}.log',600,checkpoint_suffix='_corrected'))
    elif '--mat5-native-physical' in sys.argv:
        inp=P/'mat5_native_physical_observation.png';out=P/'mat5_native_author_state_physical.htex';assert inp.is_file() and not out.is_file()
        k=1
        while (P/f'mat5_physical_attempt{k:02}.log').exists():k+=1
        sys.exit(run([str(inp),str(out),'--clustering_algorithum','NMF','--do_compression'],P/f'mat5_physical_attempt{k:02}.log',600,checkpoint_suffix='_physical'))
    elif '--mat105-native-physical' in sys.argv:
        inp=P/'mat105_native_physical_observation.png';out=P/'mat105_native_author_state_physical.htex';assert inp.is_file() and not out.is_file()
        k=1
        while (P/f'mat105_physical_attempt{k:02}.log').exists():k+=1
        sys.exit(run([str(inp),str(out),'--clustering_algorithum','NMF','--do_compression'],P/f'mat105_physical_attempt{k:02}.log',600,checkpoint_suffix='_physical',mat=105))
    else:raise SystemExit('No actual source execution without explicit registered input argument')
