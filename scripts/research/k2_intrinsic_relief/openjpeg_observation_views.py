"""C34 uses exact existing real source mesh preparation/render/scoring adapter; only path and paid arm labels differ."""
from pathlib import Path
import sys,subprocess,time
p=Path(__file__).resolve().parent
mode=sys.argv.pop(sys.argv.index('--')+1) if '--' in sys.argv else sys.argv.pop(1)
names={'prepare':'prepare_effective_mean_mesh.py','render':'render_effective_mean_mesh.py','score':'score_effective_mean.py'}
s=p/names[mode];a=s.read_text('utf8')
a=a.replace('C32c_effective_wavelet','C34_openjpeg_unit_observation').replace('C32c','C34').replace('actual.oegvmw','actual.oegj2m').replace('effective_mean','openjpeg_obs').replace('actual C34 paid factor4 effective normal mean','actual C34 original OpenJPEG bounded numeric XY')
def actual_idle():
    rows=[]
    for _ in range(4):
        try:
            q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
            rows.append((int(q[0]),int(q[1]),float(q[2])));time.sleep(.5)
        except Exception:return False
    proc=subprocess.check_output(['tasklist','/FO','CSV','/NH'],text=True,errors='replace').lower()
    busy=any(k in proc for k in ('funsim','blender.exe','unity.exe','unrealeditor.exe'));print('C34_ACTUAL_GPU_IDLE',rows,busy,flush=True)
    return not busy and all(u<=25 and m<2500 and p<=35 for u,m,p in rows)
if mode=='score':a=a.replace("device='cuda' if '--cpu' not in sys.argv and idle() else 'cpu'","device='cuda' if '--cpu' not in sys.argv and actual_idle() else 'cpu'")
exec(compile(a,str(s),'exec'),{'__file__':str(s),'__name__':'__main__','actual_idle':actual_idle})
