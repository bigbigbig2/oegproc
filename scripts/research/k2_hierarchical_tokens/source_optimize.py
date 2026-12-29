"""Fixed-rate source-only control for a trained shared receiver.

This is an OFFLINE encoder control, not a new model. Only continuous proxies
of transmitted discrete tokens are optimized, with the exact loaded F16
receiver codebooks frozen and the genuine author VQ standard STE. No frozen
Judge, DISTS, source asset discovery, training data, or per-material weights.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import (
    PhysicalTraining, VectorQuantize, W, RATES, load_receiver,
    output_physical, sha, current_gpu,
)
from packet import Packet, write_packet, MACRO, COARSE_STEP, FINE_STEP
from encode_native import canonical_u8, source_headers, maps_from_u8
from oegproc.bc_tail import gpu_lock

SEED = 291206
DEFAULT_SWEEPS = 2
DEFAULT_BATCH = 2
STEP_FRACTION = .30
EVAL_ANGLE = .31


class PauseForGPU(RuntimeError):
    """External compute capacity changed; do not keep running."""


class Capacity:
    def __init__(self, device, out):
        self.device=device
        self.out=out

    def check(self, stage, step):
        if (self.out/"STOP").exists():raise PauseForGPU("explicit stop marker")
        if self.device!="cuda" or step%16:return
        # Drain ONLY this process's own GPU queue before sampling. Mere
        # presence of FunSim or any other user process is not a veto.
        torch.cuda.synchronize();time.sleep(.8)
        gpu=current_gpu()
        q=dict(stage=stage,step=step,actual_gpu=gpu,
            own_allocated_B=torch.cuda.memory_allocated(),
            own_reserved_B=torch.cuda.memory_reserved(),
            own_peak_allocated_B=torch.cuda.max_memory_allocated())
        with (self.out/"actual_gpu_capacity.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(q)+"\n")
        if gpu[1]>=90 or gpu[4]<640:
            raise PauseForGPU(f"measured GPU contention or insufficient memory: {gpu}")


def save_pause(out,stage,exc,offline=None):
    # Encoder-only diagnostic state. Never interpreted as a material weight or
    # serialized into .oeght. Keep exact sparse-optimizer progress if interrupted.
    report=dict(status="PAUSED_USER_GPU_CAPACITY",stage=stage,reason=str(exc),
        offline_state_saved=offline is not None,
        scope="Offline token search continuation only; no product/visual claim.")
    if offline is not None:
        f=out/"offline_source_control_resume.pt.tmp"
        torch.save(offline,f);os.replace(f,out/"offline_source_control_resume.pt")
    (out/"source_control_paused.json").write_text(json.dumps(report,indent=2)+"\n","utf8")
    print("SOURCE_CONTROL_PAUSED",report,flush=True)


def state_sha(module):
    """Identity of actual loaded tensor values, not torch serialization metadata."""
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        v = value.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf8")); h.update(str(v.dtype).encode("ascii"))
        h.update(str(v.shape).encode("ascii")); h.update(memoryview(v))
    return h.hexdigest()


def frozen_quantizer(book):
    """The actual upstream VectorQuantize with fixed supplied codebook.

    The author's standard STE is its default non-rotation training branch.
    No EMA, K-means initialization, dead-code replacement, or learned book.
    The final projection uses the same upstream nearest search in eval mode.
    """
    book = book.detach()
    q = VectorQuantize(
        dim=book.shape[1], codebook_size=book.shape[0],
        accept_image_fmap=True, kmeans_init=False, freeze_codebook=True,
        rotation_trick=False, ema_update=False, stochastic_sample_codes=False,
        commitment_weight=0., threshold_ema_dead_code=0,
    ).to(book.device)
    with torch.no_grad():
        q.codebook = book.clone()
    q.requires_grad_(False)
    q.train()
    if not torch.equal(q.codebook, book):
        raise RuntimeError("author VQ did not load actual frozen book exactly")
    return q


def spacing_lr(book):
    # Source-independent fixed one-shot step scale from actual paid book geometry.
    b = book.detach().float().cpu()
    d = torch.cdist(b, b)
    d.fill_diagonal_(float("inf"))
    d[d <= 1e-7] = float("inf")
    nearest = d.min(dim=1).values
    valid = nearest[torch.isfinite(nearest)]
    if valid.numel() == 0:
        raise ValueError("degenerate frozen codebook: no positive nearest distance")
    median = float(valid.median())
    return STEP_FRACTION * median / math.sqrt(b.shape[1]), median


def read_complete_tokens(p):
    """The offline sender may assemble a global lattice from real paid records."""
    c = np.empty((p.height//32,p.width//32),np.uint16)
    f = np.empty((p.height//16,p.width//16),np.uint8)
    m = np.empty(f.shape,bool)
    for my in range(p.macro_rows):
        for mx in range(p.macro_cols):
            a,b,k = p.read_record(mx,my)
            c[my*8:my*8+8,mx*8:mx*8+8]=a
            f[my*16:my*16+16,mx*16:mx*16+16]=b
            m[my*16:my*16+16,mx*16:mx*16+16]=k
    return c,f,m


def source_array(path, p):
    """Explicit supplied canonical source only; no project asset lookup."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path,mmap_mode="r",allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        fields=("albedo","nx","ny","ao","rough","metal","aux")
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(fields):raise ValueError("unexpected canonical source fields")
            a=canonical_u8({k:z[k] for k in fields})
    else:
        raise ValueError("supply a canonical source .npy HWC9 u8 or .npz seven maps")
    if a.dtype!=np.uint8 or a.shape!=(p.height,p.width,9):
        raise ValueError("source format or native dimensions do not match packet")
    b,k=source_headers(a)
    if not np.array_equal(b,p.base) or not np.array_equal(k,p.constant):
        raise ValueError("source mean/exact constants do not match paid initial packet")
    return a


def page_row_ids(grid, xy, stride):
    """Shared wrapped global lattice IDs, never per-page independent variables."""
    ret=[]
    for x,y in xy:
        xx=np.arange((x-64)//stride,(x-64+384)//stride)%grid.shape[1]
        yy=np.arange((y-64)//stride,(y-64+384)//stride)%grid.shape[0]
        ret.append(grid[yy[:,None],xx[None,:]])
    return np.stack(ret)


def source_targets(a, xy, device):
    arr=np.stack([a[y:y+256,x:x+256,:] for x,y in xy])
    return torch.from_numpy(arr).to(device).permute(0,3,1,2).float()/255.


def header_tensors(p, device):
    b=torch.from_numpy(p.base.copy()).to(device).float().view(1,9,1,1)/255.
    k=torch.from_numpy(p.constant.copy()).to(device).view(1,9,1,1)
    return b,k


def batches(xy,batch):
    for i in range(0,len(xy),batch):yield xy[i:i+batch]


class GlobalProxies(nn.Module):
    """One shared lattice; sparse Adam updates only rows actually touched.

    Active fine rows only; inactive positions refer to non-trainable padding
    index zero. The private proxies are encoder work memory and never saved.
    """
    def __init__(self, ci,fi,mask,coarse_book,fine_book):
        super().__init__()
        self.coarse_ids=np.arange(ci.size,dtype=np.int64).reshape(ci.shape)
        self.fine_ids=np.zeros(mask.shape,np.int64)
        self.fine_ids[mask]=np.arange(1,int(mask.sum())+1,dtype=np.int64)
        initial_c=F.embedding(torch.from_numpy(ci.astype(np.int64).ravel()).to(coarse_book.device),coarse_book)
        self.coarse=nn.Embedding.from_pretrained(initial_c.detach().clone(),freeze=False,sparse=True)
        initial_f=F.embedding(torch.from_numpy(fi[mask].astype(np.int64)).to(fine_book.device),fine_book)
        initial_f=torch.cat([fine_book.new_zeros(1,fine_book.shape[1]),initial_f],0)
        self.fine=nn.Embedding.from_pretrained(initial_f.detach().clone(),freeze=False,sparse=True,padding_idx=0)
        self.qc=frozen_quantizer(coarse_book)
        self.qf=frozen_quantizer(fine_book)
        self.has_fine=bool(mask.any())

    def page(self, xy, device):
        ci=torch.from_numpy(page_row_ids(self.coarse_ids,xy,COARSE_STEP)).to(device)
        fi=torch.from_numpy(page_row_ids(self.fine_ids,xy,FINE_STEP)).to(device)
        a=self.coarse(ci).permute(0,3,1,2).contiguous()
        qa,ia,_=self.qc(a,freeze_codebook=True)
        m=(fi!=0)
        if self.has_fine:
            b=self.fine(fi).permute(0,3,1,2).contiguous()
            qb,ib,_=self.qf(b,freeze_codebook=True)
        else:
            qb=qa.new_zeros((len(xy),qa.shape[1],24,24))
            ib=torch.zeros_like(fi)
        if tuple(ia.shape)!=(len(xy),12,12) or tuple(ib.shape)!=(len(xy),24,24):
            raise RuntimeError("upstream VQ output indices incompatible with packet lattice")
        return qa,qb,m

    @torch.no_grad()
    def project(self, mask):
        """Actual author nearest-code indices; no hidden continuous payload."""
        self.qc.eval(); self.qf.eval()
        def project(q,weight,chunk=4096):
            out=[]
            for a in weight.split(chunk):
                _,i,_=q(a.T[None,:,None,:].contiguous(),freeze_codebook=True)
                out.append(i.reshape(-1).cpu().numpy())
            return np.concatenate(out) if out else np.empty(0,np.int64)
        c=project(self.qc,self.coarse.weight).reshape(self.coarse_ids.shape)
        f=np.zeros(mask.shape,np.uint8)
        if self.has_fine:f[mask]=project(self.qf,self.fine.weight[1:]).astype(np.uint8)
        if c.min()<0 or c.max()>1023:raise RuntimeError("coarse projection out of bounds")
        return c.astype(np.uint16),f


def forward_proxy(receiver, proxies, xy, base, constant, qp, device):
    a,b,m=proxies.page(xy,device)
    # Actual author Decoder.forward, not a reimplementation. Use the complete
    # 384 context exactly as the independent runtime reference; center 256 is
    # the owned macro and does not optimize duplicated Halo samples.
    z=receiver.expand(a)+b*m[:,None]
    y=output_physical(receiver.decoder(z,qp),base,constant)
    if y.shape!=(len(xy),9,384,384):raise RuntimeError("unexpected author decoder context shape")
    return y[...,64:320,64:320]


@torch.inference_mode()
def evaluate_paid(receiver,p,a,xy,batch,device,physical,save_native=None,capacity=None,stage="paid_eval"):
    """Independent read of actual paid packet, same fixed source-only objective."""
    base,const=header_tensors(p,device);physical.lights(EVAL_ANGLE)
    totals={};count=0;max_read=0;max_records=0;start=time.monotonic()
    native=None if save_native is None else np.empty((p.height,p.width,9),np.uint8)
    for step,chunk in enumerate(batches(xy,batch)):
        if capacity is not None:capacity.check(stage,step)
        rr=[]
        for x,y in chunk:
            rr.append(p.page_tokens(x,y))
            max_read=max(max_read,p.last_page_stats["actual_record_read_bytes"])
            max_records=max(max_records,p.last_page_stats["distinct_macro_records"])
        # All contexts originate from the actual bounded packet reader above.
        ci,fi,m=(np.stack([r[i] for r in rr]) for i in range(3))
        y=receiver.page_forward(torch.from_numpy(ci.astype(np.int64)).to(device),
            torch.from_numpy(fi.astype(np.int64)).to(device),
            torch.from_numpy(m.astype(np.float32)).to(device),base,const,p.qp_index)
        if y.shape!=(len(chunk),9,288,288) or not torch.isfinite(y).all():
            raise RuntimeError("invalid independent paid receiver output")
        yi=(y[...,16:272,16:272]*255).round().clamp(0,255).to(torch.uint8)
        true=source_targets(a,chunk,device)
        v,_,_,details=physical(yi.float()/255.,true)
        if not torch.isfinite(v):raise FloatingPointError("nonfinite source-only paid evaluation")
        for k,s in {"total":float(v),**details}.items():totals[k]=totals.get(k,0.)+float(s)*len(chunk)
        count+=len(chunk)
        if native is not None:
            yi=yi.permute(0,2,3,1).cpu().numpy()
            for j,(x0,y0) in enumerate(chunk):native[y0:y0+256,x0:x0+256]=yi[j]
    result=dict(source_objective={k:v/count for k,v in totals.items()},actual_macro_count=count,
        actual_seconds=time.monotonic()-start,reported_max_sampled_record_read_bytes=max_read,
        reported_max_sampled_distinct_records=max_records,source_light_angle=EVAL_ANGLE)
    if native is not None:
        np.savez(save_native,**maps_from_u8(native))
        result["actual_native_shape"]=list(native.shape)
        result["actual_native_reconstruction_sha"]=sha(save_native)
        # Independently reconstruct page guard/wrap as in encode_native and
        # check both central pixels against the assembled native image.
        def page(x,y):
            q,f,m=p.page_tokens(x,y)
            v=receiver.page_forward(torch.from_numpy(q.astype(np.int64))[None].to(device),
                torch.from_numpy(f.astype(np.int64))[None].to(device),
                torch.from_numpy(m.astype(np.float32))[None].to(device),base,const,p.qp_index)
            return (v[0].permute(1,2,0)*255).round().clamp(0,255).to(torch.uint8).cpu().numpy()
        a0=page(0,0);a1=page(0,0);ax=page(256,0);ay=page(0,256)
        bx=page(p.width-256,0);by=page(0,p.height-256)
        delta=lambda x,y:int(np.abs(x.astype(np.int16)-y.astype(np.int16)).max())
        result["actual_independent_page_checks"]={
            "repeat":delta(a0,a1),"neighbor_x":delta(a0[:,256:],ax[:,:32]),
            "neighbor_y":delta(a0[256:,:],ay[:32,:]),
            "wrap_x":delta(bx[:,256:],a0[:,:32]),"wrap_y":delta(by[256:,:],a0[:32,:]),
            "native_center":delta(a0[16:272,16:272],native[:256,:256])}
    return result


def optimize(args):
    prior=Path(args.prior);packet=Path(args.packet);source=Path(args.source)
    out=Path(args.out).resolve()
    if not out.is_relative_to(W.resolve()) or (out.exists() and not args.resume):
        raise ValueError("use a new isolated research output, or explicitly resume its saved control")
    if args.resume and not (out/"source_control_manifest.json").is_file():
        raise ValueError("no saved source control manifest to resume")
    if not 2<=args.sweeps<=4 or not 1<=args.batch<=4:
        raise ValueError("qualifying fixed schedule permits 2..4 sweeps and batch 1..4")
    p=Packet(packet,expected_model_sha=sha(prior))
    if p.qp_index not in (0,1,2):
        raise ValueError("must be real versioned packet with explicit paid QP")
    a=source_array(source,p);ci,fi,mask=read_complete_tokens(p)
    out.mkdir(parents=True,exist_ok=args.resume);torch.set_num_threads(3);torch.manual_seed(SEED);capacity=Capacity(args.device,out)
    base,const=header_tensors(p,args.device)
    xy=[(x,y) for y in range(0,p.height,256) for x in range(0,p.width,256)]
    physical=PhysicalTraining().to(args.device)
    receiver=load_receiver(prior,args.device).requires_grad_(False).eval()
    fixed_sha=state_sha(receiver)
    pr=GlobalProxies(ci,fi,mask,receiver.coarse_book,receiver.fine_book)
    lr_c,dist_c=spacing_lr(receiver.coarse_book)
    lr_f,dist_f=spacing_lr(receiver.fine_book)
    groups=[{"params":[pr.coarse.weight],"lr":lr_c}]
    if pr.has_fine:groups.append({"params":[pr.fine.weight],"lr":lr_f})
    opt=torch.optim.SparseAdam(groups)
    manifest=dict(status="SOURCE_ONLY_FIXED_TOKEN_OPTIMIZATION_IN_PROGRESS",
        source_path=str(source),source_file_sha=sha(source),
        initial_packet_sha=sha(packet),actual_initial_packet_B=p.size,paid_qp=p.qp_index,
        exact_active_fine_count=int(mask.sum()),actual_shared_prior_sha=sha(prior),
        actual_shared_prior_B=prior.stat().st_size,loaded_receiver_f32_tensor_sha=fixed_sha,
        planned_sweeps=args.sweeps,batch=args.batch,seed=SEED,
        lr_scale_rule="0.30 * actual median positive nearest code distance / sqrt(code_dim)",
        coarse_lr=lr_c,fine_lr=lr_f,coarse_spacing=dist_c,fine_spacing=dist_f,
        optimizer="torch.optim.SparseAdam; shared global embeddings; inactive fine padding fixed; original author's VQ STE/frozen book")
    current=out/"source_control_manifest.json"
    if args.resume:
        previous=json.loads(current.read_text("utf8"))
        if previous!=manifest:raise ValueError("resume identity or fixed schedule differs from original")
    else:current.write_text(json.dumps(manifest,indent=2)+"\n","utf8")
    initial_path=out/"initial_source_only_paid.json"
    if initial_path.is_file():
        initial=json.loads(initial_path.read_text("utf8"))
    else:
        try:initial=evaluate_paid(receiver,p,a,xy,args.batch,args.device,physical,capacity=capacity,stage="initial_paid")
        except PauseForGPU as exc:
            save_pause(out,"initial_paid",exc);return
        initial_path.write_text(json.dumps(initial,indent=2)+"\n","utf8")
    print("SOURCE_ONLY_INITIAL",initial,flush=True)
    finished=out/"offline_optimization_complete.json"
    if args.resume and finished.is_file():
        record=json.loads(finished.read_text("utf8"));new=out/"candidate_source_optimized.oeght"
        ledger=record["ledger"];history=record["history"]
        if sha(new)!=ledger["packet_sha256"] or state_sha(receiver)!=fixed_sha:
            raise RuntimeError("paused final paid state identity changed")
        q=Packet(new,expected_model_sha=sha(prior));nc,nf,nm=read_complete_tokens(q)
        if q.qp_index!=p.qp_index or not np.array_equal(nm,mask):
            raise RuntimeError("paused final paid mode/mask changed")
        del opt,pr
        try:final=evaluate_paid(receiver,q,a,xy,args.batch,args.device,physical,out/"candidate_native.npz",capacity=capacity,stage="final_paid")
        except PauseForGPU as exc:
            save_pause(out,"final_paid",exc);return
        result={**manifest,"status":"ACTUAL_PAID_FIXED_QP_SOURCE_TOKEN_OPTIMIZATION",
            "initial_source_only_paid":initial,"final_source_only_paid":final,"optimization_history":history,
            "actual_new_packet_ledger":ledger,"actual_optimized_packet_B":q.size,
            "actual_storage_delta_B":q.size-p.size,"exact_token_layout_mask_qp_held":True,
            "changed_coarse_tokens":int((nc!=ci).sum()),"changed_active_fine_tokens":int((nf[mask]!=fi[mask]).sum()),
            "shared_receiver_and_codebooks_unchanged":True,
            "scope":"Resumed independent paid final evaluation, without repeating optimization. Offline encoder pause checkpoint is not product data."}
        (out/"actual_source_optimization_receipt.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
        return
    history=[];rng=np.random.default_rng(SEED);start=time.monotonic()
    resume_file=out/"offline_source_control_resume.pt"
    resumed=None
    if args.resume and resume_file.is_file():
        resumed=torch.load(resume_file,map_location="cpu",weights_only=False)
        if resumed["manifest"]!=manifest:raise ValueError("offline pause state identity mismatch")
        with torch.no_grad():
            pr.coarse.weight.copy_(resumed["coarse_proxy"].to(args.device))
            pr.fine.weight.copy_(resumed["fine_proxy"].to(args.device))
        opt.load_state_dict(resumed["optimizer"])
        rng.bit_generator.state=resumed["rng_state"]
        history=resumed["history"]
    first_sweep=0 if resumed is None else resumed["sweep"]
    for sweep in range(first_sweep,args.sweeps):
        active_resume=resumed is not None and sweep==first_sweep
        if active_resume:
            order=[tuple(v) for v in resumed["order"]];cursor=resumed["cursor"]
            sum_loss=resumed["sum_loss"];counts=resumed["counts"];num_steps=resumed["num_steps"]
        else:
            order=[xy[i] for i in rng.permutation(len(xy))]
            cursor=0;sum_loss=0.;counts=0;num_steps=0
        angle=EVAL_ANGLE+2*math.pi*sweep/args.sweeps;physical.lights(angle)
        for j in range(cursor,len(order),args.batch):
            chunk=order[j:j+args.batch]
            try:capacity.check(f"optimization_sweep_{sweep+1}",j//args.batch)
            except PauseForGPU as exc:
                offline=dict(manifest=manifest,sweep=sweep,order=order,cursor=j,sum_loss=sum_loss,
                    counts=counts,num_steps=num_steps,history=history,rng_state=rng.bit_generator.state,
                    coarse_proxy=pr.coarse.weight.detach().cpu().clone(),
                    fine_proxy=pr.fine.weight.detach().cpu().clone(),optimizer=opt.state_dict())
                save_pause(out,"optimization",exc,offline);return
            opt.zero_grad(set_to_none=True)
            y=forward_proxy(receiver,pr,chunk,base,const,p.qp_index,args.device)
            loss,*_=physical(y,source_targets(a,chunk,args.device))
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite source-only proxy loss")
            loss.backward()
            for g in groups:
                grad=g["params"][0].grad
                if grad is None or not grad.is_sparse or not torch.isfinite(grad.coalesce().values()).all():
                    raise RuntimeError("invalid shared token STE/sparse gradient")
            opt.step()
            sum_loss+=float(loss.detach())*len(chunk);counts+=len(chunk);num_steps+=1
        history.append(dict(sweep=sweep+1,source_training_objective=sum_loss/counts,
                            actual_macro_visits=counts,optimizer_steps=num_steps,
                            fixed_source_light_angle=angle,elapsed_s=time.monotonic()-start))
        print("SOURCE_ONLY_SWEEP",history[-1],flush=True)
    if (state_sha(receiver)!=fixed_sha or any(v.grad is not None for v in receiver.parameters())
            or not torch.equal(pr.qc.codebook,receiver.coarse_book)
            or not torch.equal(pr.qf.codebook,receiver.fine_book)):
        raise RuntimeError("actual shared receiver/book changed during source optimization")
    c,f=pr.project(mask);del opt,pr,receiver
    new=out/"candidate_source_optimized.oeght"
    ledger=write_packet(new,c,f,mask,p.base,p.constant,p.model_sha,qp_index=p.qp_index)
    # Once the optimizer has completed, the actual discrete state suffices
    # for a paused independent evaluation. Preserve its identity and history.
    finished=out/"offline_optimization_complete.json"
    finished.write_text(json.dumps(dict(history=history,ledger=ledger),indent=2)+"\n","utf8")
    # Same exact paid mask, QP, shape and headers; entropy storage may change.
    q=Packet(new,expected_model_sha=sha(prior));nc,nf,nm=read_complete_tokens(q)
    if (q.qp_index!=p.qp_index or not np.array_equal(nm,mask)
            or not np.array_equal(nc,c) or not np.array_equal(nf,f)
            or not np.array_equal(q.base,p.base) or not np.array_equal(q.constant,p.constant)):
        raise RuntimeError("actual paid optimized packet does not match fixed-rate token control")
    fresh=load_receiver(prior,args.device).requires_grad_(False).eval()
    if state_sha(fresh)!=fixed_sha:raise RuntimeError("independent receiver identity mismatch")
    try:final=evaluate_paid(fresh,q,a,xy,args.batch,args.device,physical,out/"candidate_native.npz",capacity=capacity,stage="final_paid")
    except PauseForGPU as exc:
        save_pause(out,"final_paid",exc);return
    result={**manifest,"status":"ACTUAL_PAID_FIXED_QP_SOURCE_TOKEN_OPTIMIZATION",
        "initial_source_only_paid":initial,"final_source_only_paid":final,"optimization_history":history,
        "actual_new_packet_ledger":ledger,"actual_optimized_packet_B":q.size,
        "actual_storage_delta_B":q.size-p.size,"exact_token_layout_mask_qp_held":True,
        "changed_coarse_tokens":int((nc!=ci).sum()),"changed_active_fine_tokens":int((nf[mask]!=fi[mask]).sum()),
        "shared_receiver_and_codebooks_unchanged":True,
        "actual_optimization_seconds":time.monotonic()-start,
        "scope":"Source-only offline search of fixed paid tokens, actual independently parsed native outputs. No proxy/per-material weights in codec; encoder-only interruption checkpoint may be retained. Same nominal mask/QP, actual compressed bytes may differ. Not a visual/target GPU judgment."}
    (out/"actual_source_optimization_receipt.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print("SOURCE_ONLY_FINAL",result["actual_optimized_packet_B"],result["actual_storage_delta_B"],
          result["changed_coarse_tokens"],result["changed_active_fine_tokens"],final,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--prior",type=Path,required=True);ap.add_argument("--packet",type=Path,required=True)
    ap.add_argument("--source",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--sweeps",type=int,default=DEFAULT_SWEEPS)
    ap.add_argument("--batch",type=int,default=DEFAULT_BATCH)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    ap.add_argument("--resume",action="store_true",help="resume exact saved encoder-only source control")
    args=ap.parse_args();lock=contextlib.nullcontext()
    if args.device=="cuda":
        gpu=current_gpu()
        if gpu[1]>=88 or gpu[4]<2300:raise RuntimeError("GPU genuinely busy; do not start")
        lock=gpu_lock("oegproc-k2-hierarchical-tokens-source-control",timeout_sec=2)
    with lock:
        if args.device=="cuda":
            gpu=current_gpu()
            if gpu[1]>=88 or gpu[4]<2300:raise RuntimeError("GPU became busy before actual admission")
            if args.batch>2 and gpu[4]<3500:raise RuntimeError("requested batch exceeds available shared GPU capacity")
            torch.cuda.set_per_process_memory_fraction(min(.70,(gpu[4]-1024.)/gpu[3]))
        optimize(args)


if __name__=="__main__":main()
