# Exact actual research fit helper, artifact source SHA256 7575391dbf4c0acd437b9d11e1426eea214141a69d0877eaa5f256dd759ea948; only standalone path adaptation.
"""C36 actual author CLI and source-side mat197 fitting replay (no Judge/DISTS).
Source-only graph/normal fit; prior original raw author outputs remain immutable.
Run from D:/oegproc with main .venv python, use --out a new isolated replay directory.
"""
from pathlib import Path
import argparse,json,subprocess,time,sys,hashlib
import numpy as np
from scipy.optimize import minimize_scalar,brentq
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'artifacts/tmp_probes/k2_intrinsic_relief_20261228/C35_material_maker'
EXE=BASE/'portable/material_maker_1_8_windows/material_maker.exe'
AUTHOR=BASE/'public_author_graphs/2086_Neutral_Cobblestone.ptex'
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def write(p,v):
    p=Path(p);assert not p.exists();p.write_text(json.dumps(v,indent=2),'utf-8')
def save_graph(p,g):
    assert not p.exists();p.write_text(json.dumps(g,separators=(',',':'),ensure_ascii=False),'utf-8')
def source(out,mat):
    sys.path.insert(0,str(ROOT/'scripts/research/k2_upv'))
    from common import canonical_source,restrict_cpu
    restrict_cpu();_,md,a=canonical_source(mat);f=out/'canonical_source.npz';assert not f.exists();np.savez(f,**a)
    return dict(mat=mat,source_name=md['name'],slots=md['slots'],source_npz_sha256=sha(f))
def initial197(out):
    d=json.loads(AUTHOR.read_bytes());n=next(x for x in d['nodes'] if x['name']=='Cobblestone')
    changes={'layout':1,'size':1.55,'joint':.56,'jdepth':.50,'dome':.55,'smooth':.43,'chips':.65,'cracked':.16,'dirt':.25,'moss':.25,'amount':.46,'second':1}
    for k,v in changes.items():
        schema=next(x for x in n['shader_model']['parameters'] if x['name']==k);assert (schema['type']=='enum' and 0<=v<len(schema['values'])) or (schema['type']=='float' and schema['min']<=v<=schema['max']);n['parameters'][k]=v
    assert round(18/1.55)==12 and round(13/1.55)==8
    save_graph(out/'initial_source_topology_author.ptex',d)
    return dict(source_topology=[12,8],source_schema_changes=changes,original_graph_sha256=sha(AUTHOR),actual_graph_sha256=sha(out/'initial_source_topology_author.ptex'))
def geometry197(out):
    raw=out/'initial_source_topology_author.ptex';d=json.loads(raw.read_bytes());n=next(x for x in d['nodes'] if x['name']=='Cobblestone')
    src=np.load(out/'canonical_source.npz');g=np.asarray(Image.open(next((out/'initial_native2048').glob('*normal.png'))),np.float32)[:,:,:3]/127.5-1
    m=np.asarray(Image.open(next((out/'initial_native2048').glob('*mask.png'))),np.float32)[:,:,0]/255
    s0=np.sqrt(src['nx']**2+src['ny']**2)/np.maximum(np.sqrt(np.maximum(0,1-src['nx']**2-src['ny']**2)),.1)
    s1=np.sqrt(g[:,:,0]**2+g[:,:,1]**2)/np.maximum(.1,g[:,:,2])
    qv=(.1,.25,.5,.75,.9,.95);ss=np.quantile(s0,qv);tt=np.quantile(s1,qv)
    res=minimize_scalar(lambda lg:float(np.mean((np.log(ss)-np.log(tt*np.exp(lg)))**2)),bounds=(np.log(.25),np.log(4.)),method='bounded');gain=float(np.exp(res.x))
    target=.19116973876953125;actual=float(m.mean())
    def area(w):return 1-(1-2*w*8)*(1-2*w*12)
    u0=brentq(lambda w:area(w)-actual,0,.03);u1=brentq(lambda w:area(w)-target,0,.03)
    old_joint=n['parameters']['joint'];old_relief=n['parameters']['relief'];joint=float(np.clip(old_joint+(u1-u0)/.007,0,1));relief=float(np.clip(old_relief*gain,0,10))
    n['parameters']['joint']=joint;n['parameters']['relief']=relief
    graph=out/'calibrated_geometry_author.ptex';save_graph(graph,d)
    return {'source_topology':[12,8],'source_only_quantile_levels':qv,'source_slope_quantiles':ss.tolist(),'initial_author_slope_quantiles':tt.tolist(),'actual_scipy_bounded_gain':gain,'initial_joint':old_joint,'actual_author_joint_coverage':actual,'approximate_source_geometry_joint_coverage':target,'source_derived_joint_half_width_UV':u1,'author_initial_inferred_joint_half_width_UV':u0,'joint_new':joint,'relief_initial':old_relief,'relief_new':relief,'graph_sha256':sha(graph),'initial_graph_sha256':sha(raw),'source_npz_sha256':sha(out/'canonical_source.npz')}
def state():
    a=[]
    for _ in range(4):
        a.append(tuple(map(float,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(','))));time.sleep(.5)
    return a
def idle(a):
    s=subprocess.check_output(['tasklist'],text=True,errors='replace').lower()
    return all(u<=25 and m<2500 and w<=35 for u,m,w in a) and not any(x in s for x in ('funsim.exe','blender.exe','unity.exe','unrealeditor.exe'))
def export(graph,out,size):
    sys.path.insert(0,str(ROOT/'src'))
    from oegproc.bc_tail import gpu_lock
    out.mkdir(exist_ok=False);a=state();assert idle(a),a
    with gpu_lock('oegproc-c36-source-replay-author-forward',timeout_sec=5):
        b=state();assert idle(b),b
        cmd=[str(EXE),'--export-material','--target','Blender','--size',str(size),'-o',str(out),str(graph)]
        t=time.monotonic()
        with (out/'actual_cli.log').open('wb') as f:
            try:r=subprocess.run(cmd,cwd=EXE.parent,stdout=f,stderr=subprocess.STDOUT,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW);rc=r.returncode
            except subprocess.TimeoutExpired:rc=124
        elapsed=time.monotonic()-t
    return {'return_code':rc,'seconds':elapsed,'command':cmd,'gpu_before':a,'gpu_locked':b,'graph_sha256':sha(graph),'exe_sha256':sha(EXE),'override_sha256':sha(EXE.parent/'override.cfg'),'wait_device_sha256':sha(EXE.parent/'c35_wait_device.gd'),'files':[{'filename':x.name,'bytes':x.stat().st_size,'sha256':sha(x)} for x in out.iterdir() if x.is_file()]}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['source','initial197','geometry197','export']);a.add_argument('--out',type=Path,required=True);a.add_argument('--mat',type=int,default=197);a.add_argument('--graph',type=Path);a.add_argument('--size',type=int,default=2048);q=a.parse_args();out=q.out.resolve()
    if q.action!='export':out.mkdir(exist_ok=True,parents=True)
    r=source(out,q.mat) if q.action=='source' else initial197(out) if q.action=='initial197' else geometry197(out) if q.action=='geometry197' else export(q.graph.resolve(),out,q.size)
    write(out/(q.action+'_replay_receipt.json'),r);print(r,flush=True)
