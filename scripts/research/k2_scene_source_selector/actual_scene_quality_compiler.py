"""Source-only portfolio optimizer for actual OEGHSC01 research scene bundles.

The historical cost-diagnostic tool is unchanged. This selector consumes ONLY
a frozen source-side score table and actual paid candidate descriptors/files.
It does not import visual observers, DISTS, frozen Judge, or private view data.
A feasible source proxy optimum is NOT a visual acceptance.
"""
from __future__ import annotations
import argparse, hashlib, json, math, runpy, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

R=Path(__file__).resolve().parents[3]
T=R/"artifacts/tmp_probes"
sys.path.insert(0,str(R/"scripts/research/k2_scene_bundle_replay"))
from bundle import Bundle, HEAD, ENTRY, require
from select_catalog import jbytes, meta, meta_bytes, unique_blobs, actual_files
sys.path.insert(0,str(R/"scripts/research/k2_scene_fixed_dependency_audit"))
from fixed_basis_dependency_guard import (REQUIRED_BASIS_GLOBAL_RESOURCE_SHA, require_catalog_anchor,
                                          require_paid_basis_global_resources, require_bundle_paid_basis_global_resources)

WRITER=T/"k2_heterogeneous_scene_compiler_20261230/actual_heterogeneous_scene_compiler.py"
WRITER_SHA="f576a32fce054e1a524b3de978da556f65fbec9ccf00d0dc2667e0a55e609985"
LEDGER=T/"k2_scene_specialized_compiler_20261229/actual_scene_specialization_source_ledger.json"
LEDGER_SHA="0265f3ac1d69c7dca05a7a3dbdab9cede04e540350f14d63f24b1bba88ebdafd"
PARENT_PROTOCOL_SHA="a79f5febf734baa56c102556828933ad43568e595cc6d5158953b93e74d56b27"
PROTOCOL_SHA="08457feb44a6d6011bcecb8d37f39b77b036768e7a3e037e77bd943a34ce3fad"
CURRENT_B=9074724

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):return json.loads(Path(p).read_text("utf-8-sig"))

def descriptor(q):return hashlib.sha256(jbytes(meta(q))).hexdigest()

def load_scene(catalog):
    require(sha(LEDGER)==LEDGER_SHA,"Wrong source-cost ledger")
    l=read(LEDGER);g={x["group_id"]:x for x in l["old_scene_groups_by_fee"]}; N=l["actual_scene_logical_texels"]
    require(len(g)==147 and N==1050988544 and sum(x["actual_logical_native_texels"] for x in g.values())==N,"Wrong actual whole-scene denominator")
    c=read(catalog); p=c.get("candidate_recipes"); bd=c.get("binding",c.get("actual_binding"))
    require(type(p) is list and bd["B"]==15241,"Actual catalog or binding absent")
    ids=set()
    for q in p:
        require(q["id"] not in ids and q["groups"] and set(q["groups"])<=set(g),"Bad candidate ID/closure")
        ids.add(q["id"])
        require(q["materials"]==sorted({m for k in q["groups"] for m in g[k]["material_ids"]}) and q["slots"]==sorted({s for k in q["groups"] for s in g[k]["slot_ids"]}),"Candidate split a shared source closure")
    require(len({m for x in g.values() for m in x["material_ids"]})==254 and len({s for x in g.values() for s in x["slot_ids"]})==329,"Wrong real inventory")
    return c,p,bd,g,N

def source_scores(table,pool,g,N):
    """Fail closed: all materials of a candidate must have lawful comparable values."""
    s=read(table); require(s.get("source_protocol_SHA")==PROTOCOL_SHA and s.get("source_definition_parent_SHA")==PARENT_PROTOCOL_SHA,"Actual full-scene source scoring protocol identity differs")
    rows=s.get("rows",[]); ix={}; source={}
    for a in rows:
        rid=a["recipe_id"]; mi=a["material_id"]; k=(rid,a["recipe_descriptor_SHA"],mi)
        require(k not in ix,"Duplicate source score")
        n=a["native_shape"];score=a["uniform_source_score"]
        require(type(n) is list and len(n)==3 and n[2]==9 and all(type(x) is int and x>0 for x in n),"Native shape missing")
        require(type(score) in (int,float) and math.isfinite(score) and score>=0,"Missing/nonfinite source score")
        require(all(type(a[key]) is str and len(a[key])==64 for key in ("source_SHA","native_SHA","recipe_descriptor_SHA")),"Missing byte identity")
        require(mi not in source or source[mi]==(a["source_SHA"],n),"Inconsistent canonical source across candidate routes")
        source[mi]=(a["source_SHA"],n);ix[k]=a
    qualified={};missing={}
    for q in pool:
        rid=q["id"]; ms=q["materials"]; d=descriptor(q); missing_rows=[m for m in ms if (rid,d,m) not in ix]
        if missing_rows:missing[rid]=missing_rows;continue
        sr=[ix[rid,d,m] for m in ms];comps=sorted({v["sha256"] for v in q["components"]})
        require(all(a["recipe_descriptor_SHA"]==d and sorted(a["component_SHA_set"])==comps for a in sr),"Score/actual paid descriptor mismatch")
        group_means={}
        for k in q["groups"]:
            x=[ix[rid,d,m] for m in g[k]["material_ids"]]
            native=[a["native_shape"][0]*a["native_shape"][1] for a in x];den=g[k]["actual_logical_native_texels"]
            require(sum(native)==den,"Logical texel allocation mismatch")
            group_means[k]=sum(v*a["uniform_source_score"] for v,a in zip(native,x))/den
        weighted=sum(group_means[k]*g[k]["actual_logical_native_texels"] for k in q["groups"])/N
        qualified[rid]={"scene_weighted_score":weighted,"group_means":group_means,"rows":sr}
    return qualified,missing

def support_quality(shard,quality,pool,g,N,score_table_SHA,catalog_SHA):
    """Optional actual visible-source sampling axis, never a visual gate.
    All competing rows of a material need identical source support positions.
    If any is absent, keep that material uniformly defined for every route.
    """
    t=read(shard)
    require(t.get("source_definition_parent_SHA")==PARENT_PROTOCOL_SHA and t.get("uniform_protocol_SHA")==PROTOCOL_SHA,"Unqualified visible-support source objective")
    require(t.get("support_protocol_SHA")=="dd46a816047e239c85e99b364ab98393b214a774615ca02718789d5d1d4fc711","Unfrozen source support protocol")
    require(t.get("score_table_SHA")==score_table_SHA and t.get("actual_catalog_SHA")==catalog_SHA,"Visible source support score table/actual catalog lineage mismatch")
    ix={}
    for r in t["rows"]:
        k=(r["recipe_id"],r["recipe_descriptor_SHA"],r["material_id"])
        require(k not in ix and type(r["support_source_score"]) in (int,float) and math.isfinite(r["support_source_score"]) and r["support_source_score"]>=0,"Invalid support score row")
        ix[k]=r
    available=defaultdict(list)
    for q in pool:
        for r in quality[q["id"]]["rows"]:available[r["material_id"]].append(r)
    use={}; missing={}
    for mi,rr in available.items():
        # With a single candidate this score cannot alter the route choice.
        if len(rr)<2:continue
        aa=[ix.get((x["recipe_id"],x["recipe_descriptor_SHA"],mi)) for x in rr]
        if not any(a is not None for a in aa):continue
        if not all(a is not None for a in aa):
            missing[mi]=[x["recipe_id"] for a,x in zip(aa,rr) if a is None];continue
        h={r["support_sample_SHA"] for r in aa};require(len(h)==1,"Candidate-dependent source support positions")
        for a,x in zip(aa,rr):require(a["source_SHA"]==x["source_SHA"] and a["native_SHA"]==x["native_SHA"],"Support score native identity mismatch")
        use[mi]=next(iter(h))
    out={}
    for q in pool:
        rr=quality[q["id"]]["rows"];d={x["material_id"]:x for x in rr};means={}
        for k in q["groups"]:
            den=g[k]["actual_logical_native_texels"];v=0.
            for mi in g[k]["material_ids"]:
                r=d[mi];a=ix.get((q["id"],r["recipe_descriptor_SHA"],mi))
                val=a["support_source_score"] if mi in use else r["uniform_source_score"]
                v+=r["native_shape"][0]*r["native_shape"][1]*val
            means[k]=v/den
        out[q["id"]]={"scene_weighted_score":sum(means[k]*g[k]["actual_logical_native_texels"] for k in q["groups"])/N,"group_means":means,"rows":rr}
    return out,{"support_protocol_SHA":t["support_protocol_SHA"],"actual_support_table_SHA":sha(shard),"support_competition_materials":sorted(use),"incomplete_support_rows_kept_uniform":missing,"scope":"Only fully comparable source-supported competing material rows replace uniform as a source preference; no independent evaluation or visual gate."}

class Portfolio:
    def __init__(self,pool,g,bd,N,quality=None,*,require_fixed_basis_globals=True):
        self.p=pool;self.g=g;self.bd=bd;self.N=N;self.quality=quality
        self.require_fixed_basis_globals=require_fixed_basis_globals
        if require_fixed_basis_globals:require_catalog_anchor(pool,g)
        self.blobs=unique_blobs(pool,bd);self.hs=sorted(self.blobs);self.nq=len(pool);self.n=self.nq+len(self.hs)
        self.hx={h:self.nq+i for i,h in enumerate(self.hs)}
        self.fixed=len(meta_bytes([],bd,True,N))+HEAD.size-1
        self.cost=np.zeros(self.n)
        for i,q in enumerate(pool):self.cost[i]=len(jbytes(meta(q)))+1
        for h in self.hs:self.cost[self.hx[h]]=self.blobs[h]["B"]+ENTRY.size
        self.base=[]
        for k in sorted(g):self.base.append(({i:1. for i,q in enumerate(pool) if k in q["groups"]},1.,1.))
        users=defaultdict(list)
        for i,q in enumerate(pool):
            for h in {b["sha256"] for b in q["components"]}:
                self.base.append(({i:1.,self.hx[h]:-1.},-np.inf,0.));users[h].append(i)
        # Both directions are needed for a quality-only objective: no unreferenced paid blobs.
        for h in self.hs:
            if h==bd["sha256"]:self.base.append(({self.hx[h]:1.},1.,1.))
            else:self.base.append(({self.hx[h]:1.,**{i:-1. for i in users[h]}},-np.inf,0.))
        if quality is not None:
            self.qobj=np.zeros(self.n)
            for i,q in enumerate(pool):self.qobj[i]=quality[q["id"]]["scene_weighted_score"]
            best={k:min(quality[q["id"]]["group_means"][k] for q in pool if k in q["groups"]) for k in g}
            self.regret=[max(quality[q["id"]]["group_means"][k]-best[k] for k in q["groups"]) for q in pool]
    def raw(self,obj,rows,cap=None,allowed=None):
        a=list(self.base)+list(rows)
        if cap is not None:a.append(({i:float(c) for i,c in enumerate(self.cost) if c},-np.inf,float(cap-self.fixed)))
        M=lil_matrix((len(a),self.n),dtype=np.float64);lb=[];ub=[]
        for j,(r,l,h) in enumerate(a):
            for i,v in r.items():M[j,i]=v
            lb.append(l);ub.append(h)
        hi=np.ones(self.n)
        if allowed is not None:
            for i in range(self.nq):
                if i not in allowed:hi[i]=0
        return milp(obj,integrality=np.ones(self.n),bounds=Bounds(np.zeros(self.n),hi),constraints=LinearConstraint(M.tocsr(),np.array(lb),np.array(ub)),options={"time_limit":90,"mip_rel_gap":0.})
    def exact(self,z,mode,cap=None):
        if not z.success:return {"status":"NO_PROVEN_OPTIMUM","mode":mode,"budget_B":cap,"solver_status":int(z.status),"message":str(z.message)}
        qs=[q for q,v in zip(self.p,z.x[:self.nq]) if v>.5]; hs=unique_blobs(qs,self.bd)
        if self.require_fixed_basis_globals:require_paid_basis_global_resources(qs)
        exact=HEAD.size+ENTRY.size*len(hs)+len(meta_bytes(qs,self.bd,True,self.N))+sum(x["B"] for x in hs.values())
        require(int(round(self.cost@z.x+self.fixed))==exact,"Exact byte identity mismatch")
        require(sum(len(q["groups"]) for q in qs)==len(self.g) and {k for q in qs for k in q["groups"]}==set(self.g),"Exact closure mismatch")
        require(set(hs)=={h for h in self.hs if z.x[self.hx[h]]>.5},"Unused blob activation")
        if cap is not None:require(exact<=cap,"Budget violation")
        out={"status":"ACTUAL_PROVEN_HIGHS_OPTIMUM","mode":mode,"budget_B":cap,"actual_B":exact,"actual_bpp":exact*8/self.N,"selected":[q["id"] for q in qs],"actual_blob_count":len(hs),"actual_binding_B":self.bd["B"],"actual_metadata_B":len(meta_bytes(qs,self.bd,True,self.N)),"actual_directory_B":ENTRY.size*len(hs),"actual_header_B":HEAD.size,"solver_message":str(z.message)}
        if self.quality is not None:
            out["weighted_source_proxy"]=sum(self.quality[q["id"]]["scene_weighted_score"] for q in qs)
            out["maximum_group_regret_proxy"]=max(self.regret[i] for i,q in enumerate(self.p) if q in qs)
        return out
    def min_cost(self):return self.exact(self.raw(self.cost,[]),"MIN_ACTUAL_BYTES")
    def source_best(self,cap,*,minimax=False):
        if minimax:
            # Exact minimax group regret via sorted real candidate regret values and
            # binary feasibility search, not a hard visual threshold.
            vals=sorted(set(self.regret));a=0;b=len(vals)-1
            while a<b:
                m=(a+b)//2;allowed={i for i,r in enumerate(self.regret) if r<=vals[m]}
                z=self.raw(self.cost,[],cap,allowed)
                if z.success:b=m
                elif z.status==2:a=m+1
                else:return {"status":"NO_PROVEN_OPTIMUM","mode":"MINIMAX_REGRET","solver_status":int(z.status),"message":str(z.message)}
            allowed={i for i,r in enumerate(self.regret) if r<=vals[a]}
        else:allowed=None
        z=self.raw(self.qobj,[],cap,allowed)
        if not z.success:return self.exact(z,"SOURCE_MEAN" if not minimax else "MINIMAX_REGRET",cap)
        opt=float(self.qobj@z.x)
        # Lexicographic tie-break only at solver numerical tolerance; never a quality gate.
        rr=({i:float(v) for i,v in enumerate(self.qobj) if v},-np.inf,opt+1e-9)
        b=self.raw(self.cost,[rr],cap,allowed)
        if not b.success:return {"status":"NO_PROVEN_OPTIMUM","mode":"LEXICOGRAPHIC_TIEBREAK","solver_status":int(b.status),"message":str(b.message)}
        return self.exact(b,"MINIMAX_REGRET_THEN_MEAN_THEN_BYTES" if minimax else "MEAN_THEN_BYTES",cap)

def emit_real(path,sel,pool,bd,g,N):
    require(sha(WRITER)==WRITER_SHA,"Actual original scene writer SHA changed")
    ns=runpy.run_path(str(WRITER),run_name="oegproc_original_scene_writer")
    qmap={q["id"]:q for q in pool};rs=[qmap[k] for k in sel["selected"]]
    require_paid_basis_global_resources(rs)
    rec=ns["emit"](path,rs,bd,g,N);require(rec["actual_B"]==sel["actual_B"] and rec["actual_group_logical_texels"]==N,"Serialized actual bytes differ from selection")
    b=Bundle(path);require(len(b.routes)==254 and len(b.groups)==147 and len(b.slots)==329,"Serialized closed-scene inventory differs")
    require_bundle_paid_basis_global_resources(b)
    for h in b.blobs:b.verify_blob(h)
    require(len(b.verified)==len(b.blobs),"Paid actual blob CRC/SHA not closed")
    for q in rs:
        require(jbytes(b.routes[q["materials"][0]])==jbytes(meta(q)),"Serialized route not equal to selected actual recipe")
    rec["verified_actual_blob_count"]=len(b.verified)
    rec["scope"]="Actual full paid M0 research serialization and parsing; independent cold native and visual review of selected routes still required, no product certification."
    return rec

def main():
    a=argparse.ArgumentParser();a.add_argument("--catalog",type=Path,required=True);a.add_argument("--score-table",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True);a.add_argument("--support-table",type=Path);a.add_argument("--emit",action="store_true");a=a.parse_args()
    c,pool,bd,g,N=load_scene(a.catalog)
    require_catalog_anchor(pool,g)
    actual=actual_files(pool,bd)
    q,missing=source_scores(a.score_table,pool,g,N)
    known=[p for p in pool if p["id"] in q]
    groups=set(k for p in known for k in p["groups"])
    out={"scope":"Source-only multi-recipe full paid portfolio; no independent final evaluator or perceptual pass. Missing source scores are not synthesized. Same-current-budget point is a diagnostic comparator, not a revised target.",
         "source_protocol_SHA":PROTOCOL_SHA,"source_table_SHA":sha(a.score_table),"catalog_SHA":sha(a.catalog),"actual_verified_unique_input_blob_count":actual,
         "actual_candidates":len(pool),"comparable_fully_scored_candidates":len(known),"missing_candidate_material_rows":missing,"missing_scored_groups":sorted(set(g)-groups),"scene_native_texels":N,"required_basis_global_resource_SHA":REQUIRED_BASIS_GLOBAL_RESOURCE_SHA}
    out["all_actual_catalog_min_bytes"]=Portfolio(pool,g,bd,N,require_fixed_basis_globals=True).min_cost()
    if groups!=set(g):
        out["status"]="MISSING_COMPARABLE_FULL_SCENE_SOURCE_COVERAGE"
    else:
        f=Portfolio(known,g,bd,N,q,require_fixed_basis_globals=True);out["actual_comparable_min_bytes"]=f.min_cost();out["solutions"]={}
        lo=f.exact(f.raw(f.cost,[]),"MIN_ACTUAL_BYTES")
        for label,cap in (("goal_0025",int(N*.025//8)),("goal_0050",int(N*.05//8)),("equal_current_actual_bytes_diagnostic",CURRENT_B)):
            if lo["status"]=="ACTUAL_PROVEN_HIGHS_OPTIMUM" and lo["actual_B"]>cap:
                out["solutions"][label]={"status":"ACTUAL_CATALOG_BUDGET_INFEASIBLE","budget_B":cap,"actual_comparable_min_B":lo["actual_B"],"actual_shortfall_B":lo["actual_B"]-cap}
                continue
            out["solutions"][label]={"mean":f.source_best(cap),"minimax":f.source_best(cap,minimax=True)}
        out["status"]="ACTUAL_SOURCE_ONLY_PORTFOLIO_OPTIMIZATION"
        cap=int(N*.05//8);out["primary_policy"]="At .050 choose exact minimum worst-group source regret, then weighted source mean, then actual bytes; use visible-support source axis where all competing rows match. No independent results used; .025 target separately assessed. No visual pass."
        primary=out["solutions"]["goal_0050"].get("minimax") if "minimax" in out["solutions"]["goal_0050"] else None
        if a.support_table:
            sq,sd=support_quality(a.support_table,q,known,g,N,sha(a.score_table),sha(a.catalog))
            out["visible_support_source_axis"]=sd
            if primary is not None:
                h=Portfolio(known,g,bd,N,sq,require_fixed_basis_globals=True)
                out["visible_support_solutions_at_0050"]={"mean":h.source_best(cap),"minimax":h.source_best(cap,minimax=True)}
                primary=out["visible_support_solutions_at_0050"]["minimax"]
        if primary is not None:out["primary_at_0050"]=primary
        if a.emit and primary is not None and primary.get("status")=="ACTUAL_PROVEN_HIGHS_OPTIMUM":
            a.output.parent.mkdir(parents=True,exist_ok=True)
            primary["actual_serialized"]=emit_real(a.output.parent/"actual_primary_source_quality_0050.oegsc",primary,known,bd,g,N)
        elif a.emit:out["primary_emission_status"]="No feasible/proven source-quality .050 candidate among actual fully scored routes; no false substitute product."
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({k:v for k,v in out.items() if k not in ("missing_candidate_material_rows","solutions")},ensure_ascii=False))
if __name__=="__main__":main()
