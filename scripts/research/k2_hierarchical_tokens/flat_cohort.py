"""Independent fixed-cohort CPU flat-native visual evidence for K2-HT.

Run only after the actual shared receiver and sender packets are frozen.
The source and candidates are read-only. This is not the three-dimensional
MASK/relighting consumer, product Judge, model selector, or a quality gate.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

# Before importing numerical or model dependencies. Explicit CPU-only process.
for _k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_k]="2"
os.environ["CUDA_VISIBLE_DEVICES"]=""

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"artifacts/tmp_probes/k2_hierarchical_tokens_20261229"
DEFAULT_EVAL=BASE/"eval"
sys.path.insert(0,str(ROOT/"scripts/research/k2_upv"))
import common
from packet import Packet
from oegproc.judge.dists_metric import dists_evaluator

MATERIALS=(5,202,105,215,15,207,8)
RATES=(64,192)
QP={64:1,192:2}
FIELDS=("albedo","nx","ny","ao","rough","metal","aux")


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def readj(p):
    return json.loads(Path(p).read_text("utf8"))


def writej(p,d):
    Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n","utf8",newline="\n")


def canonical_adapter():
    # Reuse the exact source-code body of the native encoder conversion. This
    # avoids importing the training/model stack into this independent CPU
    # evaluator. The original function is not rewritten or reimplemented.
    p=Path(__file__).with_name("encode_native.py")
    tree=ast.parse(p.read_text("utf8"))
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="canonical_u8")
    ns={"np":np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),"exec"),ns)
    return ns["canonical_u8"],sha(p)


def material_dir(root,mi):
    possible=[root/str(mi),root/f"mat{mi}"]
    found=[x for x in possible if (x/"actual_native_receipt.json").is_file()]
    if len(found)!=1:raise ValueError(f"expected one unambiguous material receipt for {mi}: {found}")
    return found[0]


def inspect_candidate(d,rate,top,prior_sha,prior_B):
    """Read and independently verify actual on-disk identity before scoring."""
    r=d/f"rate_{rate:03d}";f=r/"candidate.oeght";n=r/"candidate_native.npz"
    c=readj(r/"actual_decode_receipt.json")
    records=[x for x in top["fully_paid_private_packets"] if x["fine_active_per_256"]==rate]
    if len(records)!=1 or records[0]!=c:raise ValueError("rate receipt disagrees with material receipt")
    if top["shared_prior_sha"]!=prior_sha or int(top["shared_prior_B"])!=prior_B:
        raise ValueError("wrong actual shared prior for material")
    packet_sha=sha(f);native_sha=sha(n);size=f.stat().st_size
    if packet_sha!=c["source_private_packet_sha"] or native_sha!=c["actual_native_reconstruction_sha"]:
        raise ValueError("actual candidate packet/native NPZ hash mismatch")
    if size!=int(c["real_bytes"]):raise ValueError("packet price not actual file bytes")
    pp=Packet(f,expected_model_sha=prior_sha)
    if pp.qp_index!=QP[rate] or pp.size!=size:raise ValueError("actual packet QP/size mismatch")
    h,w=pp.height,pp.width
    if list(c["native_hw9"])!=[h,w,9] or list(top["actual_source_HWC"])!=[h,w,9]:
        raise ValueError("packet, source and native decode dimensions disagree")
    bpp=8*size/(h*w)
    if not math.isclose(bpp,float(c["bpp"]),rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError("reported rate is not actual stored bytes/native area")
    l=c["actual_packet_ledger"]
    if (l["packet_sha256"]!=packet_sha or int(l["actual_bytes"])!=size
            or l["model_sha256"]!=prior_sha or list(l["native_hw"])!=[h,w]
            or l["paid_decoder_qp"]!=QP[rate]):
        raise ValueError("actual packet ledger disagrees with paid file")
    return dict(rate=rate,rate_dir=r,packet=f,native=n,packet_sha=packet_sha,
                native_sha=native_sha,actual_B=size,bpp=bpp,hw=(h,w),
                receipt_sha=sha(r/"actual_decode_receipt.json"),
                actual_page_checks=c["actual_independent_page_checks"])


def native_maps(p,hw):
    h,w=hw
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!=set(FIELDS):raise ValueError("candidate native NPZ fields are not canonical")
        maps={k:z[k] for k in FIELDS}
    for k,a in maps.items():
        shape=(h,w,3) if k=="albedo" else (h,w)
        if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f"invalid candidate native field: {k}")
        low=-1. if k in ("nx","ny") else 0.
        if float(a.min()) < low or float(a.max()) > 1.:
            raise ValueError(f"candidate canonical field outside declared physical code domain: {k}")
    return maps


def source_identity(a,top,convert,hw):
    if a["nx"].shape!=hw:raise ValueError("actual source native dimensions mismatch")
    u=convert(a)
    if u.shape!=(*hw,9) or u.dtype!=np.uint8 or not u.flags.c_contiguous:
        raise ValueError("original encoder's canonical source adapter shape changed")
    digest=hashlib.sha256(memoryview(u)).hexdigest()
    del u
    if digest!=top["actual_source_canonical_u8_sha"]:
        raise ValueError("actual canonical source bytes disagree with frozen encoder source SHA")
    return digest


def existing_complete(d,info,top,prior_sha):
    """Skip only an independently verified existing complete result."""
    out=info["rate_dir"]/"flat_eval"
    if not out.exists():return None
    f=out/"actual_flat_eval.json"
    if not f.is_file():raise ValueError(f"existing incomplete result: {out}; preserve it")
    q=readj(f)
    if (q["material"]!=d or q["actual_packet_sha"]!=info["packet_sha"]
            or q["actual_native_sha"]!=info["native_sha"]
            or q["actual_source_canonical_u8_sha"]!=top["actual_source_canonical_u8_sha"]
            or q["shared_prior_sha"]!=prior_sha or q["actual_bytes"]!=info["actual_B"]):
        raise ValueError("existing flat-evaluation identity no longer matches")
    for row in q["views"]:
        for file in row["files"].values():
            p=Path(file["path"])
            if not p.is_relative_to(out) or not p.is_file() or sha(p)!=file["sha"]:
                raise ValueError("existing flat-evaluation image missing or changed")
    return q


def one_rate(mi,info,source,source_digest,top_sha,adapter_sha,prior_sha,prior_B,ev):
    cand=native_maps(info["native"],info["hw"])
    dest=info["rate_dir"]/"flat_eval"
    # New staging directory leaves interrupted prior evidence untouched.
    stage=info["rate_dir"]/f"flat_eval.pending_{time.time_ns()}"
    stage.mkdir()
    t=time.monotonic();ab=common.save_ab(source,cand,stage);del cand;gc.collect()
    rows=[]
    for r in ab:
        x=Image.open(r["display_ref"]).convert("RGB")
        y=Image.open(r["display_rec"]).convert("RGB")
        if list(x.size)!=list(r["display_wh"]) or x.size!=y.size:
            raise RuntimeError("actual display scale differs from saved source/reconstruction")
        score=ev.compare(x,y,view=f"material{mi} flat {r['view']}",
            display_scale=f"same native GGX renders, explicit equal-size {x.width}x{x.height} display downsample (no hidden DISTS resize)")
        files={}
        for k in ("original","reconstruction","comparison","display_ref","display_rec"):
            p=Path(r[k]);files[k]=dict(path=str(dest/p.name),sha=sha(p))
        rows.append(dict(view=r["view"],native_wh=r["native_wh"],display_wh=r["display_wh"],
                         files=files,DISTS=score,visual_review="NOT_REVIEWED"))
        print("FLAT_ACTUAL",mi,info["rate"],r["view"],score["score"],flush=True)
    q=dict(status="ACTUAL_FLAT_NATIVE_VISUAL_EVIDENCE_NOT_REVIEWED",material=mi,
        rate=info["rate"],native_hw=list(info["hw"]),actual_bytes=info["actual_B"],
        actual_bpp=info["bpp"],actual_packet=str(info["packet"]),actual_packet_sha=info["packet_sha"],
        actual_native=str(info["native"]),actual_native_sha=info["native_sha"],
        actual_source_canonical_u8_sha=source_digest,original_encoder_adapter_sha=adapter_sha,
        actual_material_receipt_sha=top_sha,actual_rate_receipt_sha=info["receipt_sha"],
        shared_prior_sha=prior_sha,shared_prior_B=prior_B,actual_page_checks=info["actual_page_checks"],
        views=rows,actual_seconds=time.monotonic()-t,
        scope="Fixed true native source versus actual source-independent candidate. Original common.save_ab GGX flat renderer, normal/82-degree ordinary/grazing, equal explicit display size. DISTS auxiliary only, no acceptance cutoff. Flat does not substitute actual 3D authored MASK/UV/TBN or dynamic lighting. No model update, no source data/Judge leak, no accepted scene savings.")
    writej(stage/"actual_flat_eval.json",q)
    # Renaming within the same explicit rate directory only. Never replace an
    # existing report or delete a previous interrupted result.
    if dest.exists():raise ValueError("new flat destination appeared during analysis")
    stage.rename(dest)
    return q


def run(args):
    root=args.eval_root.resolve()
    if not root.is_relative_to(BASE.resolve()):raise ValueError("evaluation root outside research destination")
    if len(set(args.materials))!=len(args.materials):raise ValueError("duplicate material request")
    prior=args.prior.resolve();prior_sha=sha(prior);prior_B=prior.stat().st_size
    if prior_B>4*1024**2:raise ValueError("actual prior larger than declared static limit")
    common.restrict_cpu();cv2.setNumThreads(2)
    convert,adapter_sha=canonical_adapter();allrows=[]
    with dists_evaluator(device="cpu",cpu_threads=2) as ev:
        for mi in args.materials:
            d=material_dir(root,mi);topfile=d/"actual_native_receipt.json";top=readj(topfile)
            if int(top["material_index"])!=mi:raise ValueError("wrong material receipt identity")
            top_sha=sha(topfile)
            infos=[inspect_candidate(d,k,top,prior_sha,prior_B) for k in RATES]
            done={r["rate"]:existing_complete(mi,r,top,prior_sha) for r in infos}
            if all(done.values()):
                allrows.extend(done[k] for k in RATES);continue
            # One actual source load and one exact source rendering for the
            # two rates. Cache only the original renderer return arrays for
            # this exact source object; candidate rendering is unchanged.
            _,_,s=common.canonical_source(mi)
            if infos[0]["hw"]!=infos[1]["hw"]:raise ValueError("two rate dimensions disagree")
            digest=source_identity(s,top,convert,infos[0]["hw"])
            original=common.render_native;ref_cache=None
            def cached(m):
                nonlocal ref_cache
                if m is s:
                    if ref_cache is None:ref_cache=original(m)
                    return ref_cache
                return original(m)
            with patch.object(common,"render_native",cached):
                for info in infos:
                    q=done[info["rate"]]
                    if q is None:q=one_rate(mi,info,s,digest,top_sha,adapter_sha,prior_sha,prior_B,ev)
                    allrows.append(q)
            del s,ref_cache;gc.collect()
    receipt=dict(status="ACTUAL_FIXED_COHORT_FLAT_EVIDENCE_NO_QUALITY_GATE",materials=list(args.materials),
        actual_shared_prior_sha=prior_sha,actual_shared_prior_B=prior_B,
        completed_rate_cases=len(allrows),actual_rate_cases=allrows,
        actual_private_packet_bytes_by_rate={str(k):sum(q["actual_bytes"] for q in allrows if q["rate"]==k) for k in RATES},
        scope="Seven preregistered representative native materials, not every shared alias/full scene. Private bytes plus shared prior shown separately. No visual threshold, user review pending, no model selection or product qualification.")
    out=root/("flat_cohort_receipt.json" if tuple(args.materials)==MATERIALS else
              "flat_cohort_receipt_"+"_".join(map(str,args.materials))+".json")
    if out.exists():raise ValueError("cohort receipt already exists; individual reports verified")
    writej(out,receipt);print("FLAT_COHORT_DONE",out,sha(out),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--prior",required=True,type=Path)
    ap.add_argument("--eval-root",type=Path,default=DEFAULT_EVAL)
    ap.add_argument("--materials",nargs="+",type=int,choices=MATERIALS,default=list(MATERIALS))
    run(ap.parse_args())
