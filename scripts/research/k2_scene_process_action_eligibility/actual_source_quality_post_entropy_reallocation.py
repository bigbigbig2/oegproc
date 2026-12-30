"""Single real source-only portfolio reallocation with previous measured wrapper bytes."""
from pathlib import Path
import hashlib,sys,json,subprocess
import zstandard as z
R=Path("D:/oegproc")
W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
A=R/"artifacts/tmp_probes/k2_scene_incremental_source_merge_20261230"
P=W/"actual_source_quality_post_entropy_preregister.json"
sys.path.insert(0,str(R/"scripts/research/k2_scene_source_selector"))
import actual_scene_quality_compiler as c
from actual_scene_joint_entropy_diagnostic import encode,BLOCK,sha,require
def main():
    require(not (W/"actual_source_quality_post_entropy_reallocation.json").exists(),"Historical actual reallocation is frozen; no silent rerun");pr=json.loads(P.read_text("utf8"));cat=A/pr["catalog"];score=A/pr["source_scores"];support=A/pr["visible_support"]
    _,pool,bd,g,N=c.load_scene(cat);c.require_catalog_anchor(pool,g)
    n=c.actual_files(pool,bd);quality,missing=c.source_scores(score,pool,g,N)
    require(len(pool)==len(quality)==171 and not missing,"Actual source candidate coverage mismatch")
    q,sd=c.support_quality(support,quality,pool,g,N,c.sha(score),c.sha(cat))
    require(not sd["incomplete_support_rows_kept_uniform"],"Incomplete source support rows")
    f=c.Portfolio(pool,g,bd,N,q,require_fixed_basis_globals=True)
    result=f.source_best(pr["raw_intermediate_only_cap_B"],minimax=True)
    require(result["status"]=="ACTUAL_PROVEN_HIGHS_OPTIMUM","Optimizer not actual proven optimum")
    o=W/"actual_original_format_source_reallocated_171.oegsc";rec=c.emit_real(o,result,pool,bd,g,N)
    raw=o.read_bytes();require(len(raw)==result["actual_B"],"Raw selected scene measured bytes mismatch")
    chunks=[raw[i:i+BLOCK] for i in range(0,len(raw),BLOCK)];db=z.train_dictionary(65536,chunks,threads=2).as_bytes()
    w=W/"actual_wrapped_source_reallocated_171.oegjed"; wrapper=encode(raw,db,w)
    wrapper["cold_independent"]=json.loads(subprocess.check_output([sys.executable,"-B",str(Path(__file__).with_name("actual_scene_joint_entropy_diagnostic.py")),"--verify",str(w)]))
    prior=c.read(A/"actual_fixed_171_compilation/actual_source_joint_quality_selection.json")["primary_at_0050"]
    new=set(result["selected"]);old=set(prior["selected"]);pm={q["id"]:q for q in pool}
    v={"status":"ACTUAL_SINGLE_SOURCE_ONLY_POST_ENTROPY_REALLOCATION","scope":pr["scope"],"protocol_SHA":c.sha(P),"actual_catalog_SHA":c.sha(cat),"actual_source_score_SHA":c.sha(score),"actual_source_support_SHA":c.sha(support),"actual_verified_candidate_files":n,"actual_raw_reallocated_B":len(raw),"actual_raw_reallocated_SHA":sha(raw),"actual_full_group_count":len(g),"actual_material_count":254,"actual_slot_count":329,"actual_selected_verified_blob_count":rec["verified_actual_blob_count"],"actual_raw_selector":result,"actual_wrapper":wrapper,"actual_final_wrapper_bpp":wrapper["B"]*8/N,"actual_final_wrapped_remaining_0050_B":pr["actual_final_0050_B"]-wrapper["B"],"actual_final_wrapped_gap_0025_B":wrapper["B"]-pr["actual_final_0025_B"],"actual_prior_source_mean":prior["weighted_source_proxy"],"actual_prior_source_worst":prior["maximum_group_regret_proxy"],"actual_new_routes":[dict(recipe_id=r,groups=pm[r]["groups"],materials=pm[r]["materials"]) for r in sorted(new-old)],"actual_replaced_routes":[dict(recipe_id=r,groups=pm[r]["groups"],materials=pm[r]["materials"]) for r in sorted(old-new)]}
    (W/"actual_source_quality_post_entropy_reallocation.json").write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({k:v for k,v in v.items() if k!="actual_raw_selector"},indent=2,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
