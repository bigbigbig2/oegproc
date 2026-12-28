"""Full native decode of immutable original R2-MS2 actual packets with original independent parser; new evidence only."""
from pathlib import Path
import sys,json,hashlib,time,subprocess,gc
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scripts/research/k2_upv'),str(ROOT/'scripts/research/k2_r2_ms2'),str(ROOT/'scripts/research/k2_r2_ms1')]
from common import sha,restrict_cpu,write_json
restrict_cpu()
import torch
from oegproc.bc_tail import gpu_lock
from skimage_2k_rag_planar_atlas import IndependentOegms2Context
W=ROOT/'artifacts/tmp_probes/k2_r2_real_mesh_20261228';R=ROOT/'artifacts/gate_reports/k2_r2_real_mesh_20261228'
DOC='docs/research/20261228-k2-relational-and-adaptive-atlas.md';REG='d554bec';LOCK='2bb2b8f071d4c1dd2723b7576e27c37ffb0e55a98351ff7e40e86671824fdafa'
def idle():
    v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',');return int(v[0])<=12 and int(v[1])<2500
def main():
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{DOC}'],cwd=ROOT);assert hashlib.sha256(b).hexdigest()==LOCK and (ROOT/DOC).read_bytes().startswith(b)
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True);(R/'preregistered_protocol.md').write_bytes(b)
    old=json.loads((ROOT/'artifacts/gate_reports/k2_r2_ms2_20261228/final_decision.json').read_text('utf8'))
    prior=ROOT/old['shared_static_prior']['path'];assert sha(prior)==old['shared_static_prior']['sha256']
    rows=[]
    for mi in (5,202,19):
        m=next(j for j in old['materials'] if j['mat_index']==mi);work=W/f'mat{mi}';rep=R/f'mat{mi}';work.mkdir(exist_ok=True);rep.mkdir(exist_ok=True)
        p=ROOT/m['packet_path'];assert sha(p)==m['packet_sha256'];assert not (work/'actual_float32.npz').exists()
        if not idle():
            write_json(R/'gpu_pause.json',dict(status='EXTERNAL_GPU_BUSY',completed=rows,next_mat=mi));return
        st=time.perf_counter()
        with gpu_lock('oegproc-r2-existing-full-view',timeout_sec=10):
            if not idle():write_json(R/'gpu_pause.json',dict(status='EXTERNAL_GPU_BUSY_AFTER_LOCK',completed=rows,next_mat=mi));return
            dev=torch.device('cuda');ctx=IndependentOegms2Context(p.read_bytes(),prior.read_bytes(),dev);assert ctx.full_h==ctx.full_w==4096
            a,colds=ctx.decode_window_from_macroblocks(0,0,4096,4096);torch.cuda.synchronize();name=torch.cuda.get_device_name(0);peak=int(torch.cuda.max_memory_allocated());del ctx;torch.cuda.empty_cache()
        elapsed=time.perf_counter()-st;f=work/'actual_float32.npz';np.savez(f,**a)
        row=dict(material=mi,name=m['name'],actual_packet=str(p),actual_bytes=p.stat().st_size,actual_packet_sha256=sha(p),actual_static_prior_B=prior.stat().st_size,actual_prior_sha256=sha(prior),unchanged_original_decoder_sha256=sha(ROOT/'scripts/research/k2_r2_ms2/skimage_2k_rag_planar_atlas.py'),actual_full_float32=str(f),actual_full_float32_sha256=sha(f),actual_shapes={k:list(v.shape) for k,v in a.items()},actual_types={k:str(v.dtype) for k,v in a.items()},cold_bytes_per_native_macroblock_min=max(0,min(colds)),cold_bytes_per_native_macroblock_max=max(colds),gpu=name,gpu_peak_B=peak,full_original_decoder_seconds=elapsed,actual_macros=256,scope='Original immutable actual packet and pinned prior; original existing independent 288/256 decode; only real pre-BC viewing further, no product/GTX reassignment.')
        write_json(rep/'decode.json',row);rows.append(row);print('R2_NATIVE_REAL',mi,row['actual_bytes'],elapsed,flush=True);del a;gc.collect()
    write_json(R/'decode_summary.json',dict(materials=rows,total_bytes_with_once_prior=sum(j['actual_bytes'] for j in rows)+prior.stat().st_size,logical_texels=3*4096**2,no_encoding=True))
if __name__=='__main__':main()
