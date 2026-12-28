"""C28 genuine original-author-verified source structural normal, actual direct wavelet packet."""
from pathlib import Path
import json,gc,subprocess,time
import numpy as np
import codec as cc,audit,micro_relief as mr
from common import canonical_source,sha,save_ab,write_json,restrict_cpu
restrict_cpu();W=cc.W/'mat5/astex_structural';R=cc.R/'mat5/astex_structural';REG='092e5cc'
S=cc.W/'C28_astex_structure/port_mat5/structure_float32.npy';PROOF=cc.R/'C28_astex_structure/port_mat5/summary.json'
def source_structural_normal():
    assert sha(S)==json.loads(PROOF.read_text('utf8'))['actual_structure_float_sha256']
    v=np.load(S,mmap_mode='r').astype(np.float32,copy=True)
    v*=2;v-=1
    v/=np.maximum(np.sqrt(np.sum(v*v,axis=2)),1e-8)[:,:,None]
    return v
def main():
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    p=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show',f'{REG}:{audit.DOC}'],cwd=cc.ROOT)
    assert (cc.ROOT/audit.DOC).read_bytes().startswith(p)
    (R/'preregistered_protocol.md').write_bytes(p)
    assert not (R/'summary.json').exists()
    assert json.loads((cc.R/'C28_astex_structure/port_mat125/parity_review.json').read_text('utf8'))['actual_original_source_parity_reviewed']
    sc,md,src=canonical_source(5)
    v=source_structural_normal();assert v.shape==(4096,4096,3)
    sx,sy,clip=audit.slope(dict(nx=v[:,:,0],ny=v[:,:,1]))
    del v
    sourcex,sourcey,srcclip=audit.slope(src)
    es=float(np.mean(sourcex*sourcex+sourcey*sourcey,dtype=np.float64))
    e=float(np.mean(sx*sx+sy*sy,dtype=np.float64))
    err=float(np.mean((sx-sourcex)**2+(sy-sourcey)**2,dtype=np.float64))
    del sourcex,sourcey
    mx=float(sx.mean());my=float(sy.mean());sx-=mx;sy-=my
    # Projection information only; encode direct both true filtered physical slope components.
    stat,z=audit.stats(sx,sy,1);del z
    structural=dict(original_source_slope_energy=es,S_source_slope_energy=e,S_source_slope_residual_energy=err,S_source_slope_clip_fraction=clip,raw_source_clip_fraction=srcclip,S_source_integrability=stat)
    print('C28_STRUCTURAL_SOURCE',structural,flush=True)
    old=cc.W/'mat5/state_micro/inner.oegrlf';base=mr.base_parts(old.read_bytes())
    fields=cc.bands(sx)+cc.bands(sy);del sx,sy;gc.collect()
    budget=104857
    best,attempts=cc.fit(fields,False,4096,4096,(mx,my),base,budget,W);del fields;gc.collect()
    if best is None:
        write_json(R/'summary.json',dict(status='NO_ACTUAL_FINAL_REFERENCE_PACKET',source_structural=structural,actual_rate_attempts=attempts));return
    blob,ledger=best;assert len(blob)<=budget and mr.base_parts(blob)==base
    p=W/'actual.oegrlf';p.write_bytes(blob)
    d=W/'decoder';d.mkdir(exist_ok=True)
    t=time.perf_counter();out,full=cc.Decoder(p.read_bytes(),d).decode();full.update(seconds=time.perf_counter()-t,actual_full_input_B=len(blob))
    np.save(W/'reconstructed_u8.npy',out)
    control=np.load(cc.W/'mat5/state_micro/ratecontrol/reconstructed_u8.npy',mmap_mode='r')
    assert np.array_equal(out[:,:,:3],control[:,:,:3]) and np.array_equal(out[:,:,5:],control[:,:,5:])
    local=[]
    for x,y in ((2048-137,2048-121),(1024-125,1024-117),(0,0)):
        t=time.perf_counter();a,row=cc.Decoder(p.read_bytes(),d).decode((x,y,x+288,y+288))
        delta=np.abs(a.astype(np.int16)-out[y:y+288,x:x+288].astype(np.int16))
        row.update(origin=[x,y],seconds=time.perf_counter()-t,actual_full_input_B=len(blob),max_code_delta=int(delta.max()),different_codes=int(np.count_nonzero(delta)))
        assert delta.max()<=1 and np.count_nonzero(delta)<16,row
        local.append(row)
    vis=save_ab(src,cc.c.to_maps(out),R)
    ledger.update(packet=str(p),packet_sha256=sha(p),bpp=len(blob)*8/4096**2,budget=budget,exact_original_base_fields=True)
    write_json(R/'summary.json',dict(status='ACTUAL_COMPLETE_AUTHOR_STRUCTURAL_DIRECT_RESEARCH_NOT_CERTIFIED',source_actual_author_structure_sha256=sha(S),source_structural=structural,ledger=ledger,actual_rate_attempts=attempts,full=full,independent_local=local,other_seven_fields_exact=True,native_ab=vis))
    print('C28_ACTUAL_BUDGET_STRUCTURE',len(blob),ledger['bpp'],full,local,flush=True)
if __name__=='__main__':main()
