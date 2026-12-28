"""R1 A+ diagnostic: source-only high degrees of freedom, never a codec.

Fixed 80 Adam / 45 Strong-Wolfe L-BFGS / 80 post-BC Adam, raw/prepared
initializations. The encoder receives only source and UV validity. The full
unchanged evaluator is called after both candidate selections have frozen.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, math, json, time
from pathlib import Path
import sys
import numpy as np
import torch
from oegproc import paths
from oegproc.bc_tail import gpu_lock
from oegproc.codec.gate2_ab_fitter import (
    DEFAULT_GATE2_FIT_CONFIG as CFG, _PhysicalSvbrdfLoss, ExactSealedBc7Bc5Surrogate,
    _sheets288_torch_to_pages16, _pages16_torch_to_512,
    encode_macro288_sheets_through_sealed_bc, raw9_float_to_svbrdf_maps,
)
from scripts.run_gate2_p0 import LITMUS,preflight,iter_a,evaluate,fingerprint,git_identity,save,SEAM_NEIGHBORS
from scripts.verify_guardrails import verify_seals,verify_static_production_paths

def sha(a: np.ndarray)->str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def legal_field(p):
    # Standard [0,1] maps, source-independent physical normal disk projection.
    x=p.clamp(0.,1.)
    xy=x[...,3:5]*2.-1.
    xy=xy / torch.sqrt(torch.sum(xy.square(),dim=-1,keepdim=True).clamp_min(1.0))
    return torch.cat((x[...,0:3],xy*.5+.5,x[...,5:6],x[...,6:7].clamp(.03,1.),x[...,7:9]),-1)

def sheets_from_field(field, idx):
    # One globally defined dense field, only a diagnostic working variable.
    # The exact same global samples are repeated through every overlapping sheet.
    p=field.index_select(0,idx).index_select(1,idx)
    return [p[y:y+288,x:x+288] for y in (0,256) for x in (0,256)]

def fixed_solve(raw, active, device, method, tag):
    """Physical data only; no evaluator/mask from the final acceptance system."""
    x=raw.copy()
    if method=="prepared":x[...,7][x[...,7]<=CFG.dielectric_floor_u8]=0
    p=torch.tensor(x.astype(np.float32)/255.,device=device,requires_grad=True)
    idx=torch.arange(-16,528,device=device).clamp(0,511)
    phys=_PhysicalSvbrdfLoss(raw,active,floor_u8=CFG.dielectric_floor_u8,device=device)
    bc=ExactSealedBc7Bc5Surrogate(device)
    trace=[]; t0=time.perf_counter()
    opt=torch.optim.Adam([p],lr=CFG.adam_lr)
    for i in range(1,CFG.warmup_adam_iters+1):
        opt.zero_grad(set_to_none=True)
        loss,parts=phys(legal_field(p))
        if not torch.isfinite(loss):raise RuntimeError("nonfinite warmup")
        loss.backward();torch.nn.utils.clip_grad_norm_([p],CFG.grad_clip_norm)
        opt.step()
        with torch.no_grad():p.clamp_(0.,1.)
        if i in (1,20,40,60,80):trace.append({"stage":"warmup","step":i,**parts})
    del opt
    anchor=p.detach().clone()
    opt=torch.optim.LBFGS([p],lr=.5,max_iter=15,history_size=12,tolerance_grad=1e-6,
                          tolerance_change=1e-7,line_search_fn="strong_wolfe")
    best=p.detach().clone()
    with torch.no_grad():bestv=float(phys(legal_field(p))[0])
    nch=0
    def closure():
        nonlocal nch
        nch+=1;opt.zero_grad(set_to_none=True)
        loss,_=phys(legal_field(p))
        total=loss+1.e-4*(p-anchor).square().mean()
        if not torch.isfinite(total):raise RuntimeError("nonfinite L-BFGS")
        total.backward();torch.nn.utils.clip_grad_norm_([p],CFG.grad_clip_norm*2.5)
        return total
    for chunk in range(3):
        opt.step(closure)
        with torch.no_grad():
            p.clamp_(0.,1.)
            q,parts=phys(legal_field(p))
            v=float(q)
            if math.isfinite(v) and v<bestv:bestv=v;best=p.detach().clone()
            else:p.copy_(best)
            trace.append({"stage":"lbfgs","chunk":chunk+1,"closure_evals":nch,**parts,"best_loss":bestv})
    del opt,anchor
    with torch.no_grad():p.copy_(best)
    del best
    opt=torch.optim.Adam([p],lr=CFG.tail_lr)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=CFG.tail_refine_iters,eta_min=CFG.tail_lr*.1)
    cands=[]
    # Source-only true hardware ranking at fixed checkpoints, including the
    # original valid open-loop output, not a selection by independent acceptance.
    def snapshot(step):
        with torch.no_grad():
            field=legal_field(p)
            sh=sheets_from_field(field,idx)
            shnp=[q.contiguous().cpu().numpy() for q in sh]
            z,parts=phys(_pages16_torch_to_512(bc(_sheets288_torch_to_pages16(sh))))
            cands.append({"step":step,"surrogate_objective":float(z),"surrogate_parts":parts,
                          "sheets":shnp,"field_sha256":sha(field.contiguous().cpu().numpy())})
    snapshot(0)
    for step in range(1,CFG.tail_refine_iters+1):
        opt.zero_grad(set_to_none=True)
        field=legal_field(p)
        pages=_sheets288_torch_to_pages16(sheets_from_field(field,idx))
        q=_pages16_torch_to_512(bc(pages))
        loss,parts=phys(q)
        if not torch.isfinite(loss):raise RuntimeError("nonfinite tail refine")
        loss.backward();torch.nn.utils.clip_grad_norm_([p],CFG.grad_clip_norm)
        opt.step();sch.step()
        with torch.no_grad():p.clamp_(0.,1.)
        del field,pages,q,loss
        if step in CFG.candidate_checkpoints:
            trace.append({"stage":"tail","step":step,**parts});snapshot(step)
    del opt,sch,p,bc
    torch.cuda.empty_cache()
    cand_receipts=[]; best=None
    for ct in cands:
        sh=ct["sheets"]
        for a,b,(dy,dx) in SEAM_NEIGHBORS:
            if not np.array_equal(sh[a][dy:,dx:],sh[b][:288-dy,:288-dx]):
                raise RuntimeError("nonzero shared diagnostic field")
        hw=encode_macro288_sheets_through_sealed_bc(sh,tag_prefix=tag+"_"+str(ct["step"]))
        with torch.no_grad():
            l,parts=phys(torch.tensor(hw["reconstructed_512_f32"],device=device))
        row={k:v for k,v in ct.items() if k!="sheets"}
        row.update({"actual_bc_source_objective":float(l),"actual_bc_source_parts":parts,
                    "actual_bc_payload_sha256":[sha(v) for v in hw["bc_blocks"]],
                    "max_hw_sw_decode_diff":hw["max_hw_vs_sw_decode_diff"]})
        cand_receipts.append(row)
        if best is None or row["actual_bc_source_objective"]<best["row"]["actual_bc_source_objective"]:
            best={"row":row,"sheets":sh,"hw":hw}
        print(tag,method,"checkpoint",ct["step"],row["actual_bc_source_objective"],flush=True)
    assert best is not None
    return {"method":method,"trace":trace,"source_selection":cand_receipts,"selected_step":best["row"]["step"],
            "selected_physical_objective":best["row"]["actual_bc_source_objective"],"elapsed_sec":time.perf_counter()-t0,
            "sheets":best["sheets"],"hw":best["hw"]}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--tag",default="adaptive_shared_r1_20261225")
    args=ap.parse_args()
    assert args.tag.replace("_","").isalnum()
    preflight(LITMUS,False)
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    seals=verify_seals();static=verify_static_production_paths()
    if not static["passed"] or not all(v["passed"] for v in seals.values()):raise RuntimeError("guardrails failed")
    from oegproc.data.v4_fixtures import load_v4_fixture
    from oegproc.codec.gate2_ab_fitter import stitch_macro288_sheets_prebc_to_512
    out=paths.GATE_REPORTS_DIR/args.tag
    out.mkdir(exist_ok=True)
    p=out/"r1_Aplus.json"
    if p.exists():raise RuntimeError("preserve existing ledger")
    rp={"status":"incomplete","kind":"A+ source-only dense upper-capacity oracle diagnostic NOT codec or proof of impossibility",
        "start":dt.datetime.now(dt.timezone.utc).isoformat(),"git":git_identity(),"source_fingerprint":fingerprint(),
        "seals":seals,"static":static,"device":torch.cuda.get_device_name(0),
        "solver":{"warmup":80,"lbfgs":45,"tail":80,"checkpoints":[0,20,40,60,80],"init":["raw","prepared"]},"windows":{}}
    save(p,rp)
    dev=torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    try:
        with gpu_lock("adaptive-R1-Aplus"):
            for name in LITMUS:
                fx=load_v4_fixture(name)
                wr={"A":{},"Aplus":[]}
                for an,row in iter_a(fx):wr["A"][an]=row
                # Both source-only fits are fixed before any independent judgment.
                two=[fixed_solve(fx["raw_u8"],fx["active"],dev,m,"Aplus_"+name+"_"+m) for m in ("raw","prepared")]
                for fit in two:
                    row={k:v for k,v in fit.items() if k not in ("sheets","hw")}
                    raw=stitch_macro288_sheets_prebc_to_512(fit["sheets"])
                    npy=out/f"r1_{name}_{fit['method']}_selected.npy"
                    np.save(npy,raw,allow_pickle=False)
                    row["dense_diagnostic_npy"]=str(npy.relative_to(paths.REPO_ROOT))
                    row["dense_diagnostic_npy_sha256"]=hashlib.sha256(npy.read_bytes()).hexdigest()
                    row["prebc"]=evaluate(fx,raw9_float_to_svbrdf_maps(raw))
                    row["postbc"]=evaluate(fx,fit["hw"]["maps"],fit["hw"])
                    wr["Aplus"].append(row)
                    print(name,fit["method"],"step",fit["selected_step"],
                          "visual",row["postbc"]["quality"]["visual"]["verdict"],
                          "legacy_diagnostics",row["postbc"]["legacy_quality_gates_passed"],flush=True)
                rp["windows"][name]=wr;save(p,rp)
                del two
                torch.cuda.empty_cache()
        if fingerprint()!=rp["source_fingerprint"]:raise RuntimeError("source changed during R1")
        rp["status"]="recorded";rp["finished"]=dt.datetime.now(dt.timezone.utc).isoformat()
        save(p,rp);print(p,flush=True)
    except BaseException as e:
        rp["error"]=f"{type(e).__name__}: {e}";save(p,rp);raise

if __name__=="__main__":main()
