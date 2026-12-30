"""Actual scene portfolio merge: exact paid current routes and new real candidates.

Never synthesize missing bytes or source scores. Historical original catalog
stays untouched; its six stale RGB routes are replaced by the actual, already
paid corrected bundle routes for active compilation only.
"""
from pathlib import Path
import argparse, hashlib,json,sys
from actual_scene_quality_compiler import R,T,sha,read,descriptor,load_scene,Portfolio
from bundle import Bundle,require
from select_catalog import jbytes,meta,actual_files
ORIG=T/"k2_heterogeneous_scene_compiler_20261230/actual_complete_147_heterogeneous_scene_catalog.json"
CURRENT=T/"k2_scene_full_independent_optics_20261230/actual_paid_source_color_repair/actual_rgb_repaired_full147_scene.oegsc"
CURRENT_SHA="2473862b3a1625edc7db308a69e3c2ed1f671de940c5dbcc289910af5c3dd86e"

def main():
    a=argparse.ArgumentParser();a.add_argument("--directory",type=Path,required=True);a.add_argument("--candidate-directory",type=Path,action="append",default=[]);a=a.parse_args()
    require(sha(CURRENT)==CURRENT_SHA,"Wrong actual frozen current scene")
    c,pool,bd,g,N=load_scene(ORIG);out=a.directory;out.mkdir(parents=True,exist_ok=True);bl=out/"current_paid_blobs";bl.mkdir(exist_ok=True)
    b=Bundle(CURRENT);require(b.metadata["binding_sha"]==bd["sha256"] and b.size==9074724,"Actual binding/current size changed")
    d={q["id"]:q for q in pool};changed=[]
    def ref(comp):
        h=comp["sha256"];p=bl/h
        if not p.is_file():p.write_bytes(b.blob(h))
        require(p.stat().st_size==comp["B"] and sha(p)==h,"Actual extracted paid blob changed")
        return dict(comp,path=str(p))
    for q in b.metadata["recipes"]:
        k=q["id"]
        if k in d and jbytes(meta(d[k]))==jbytes(q):continue
        changed.append({"id":k,"old_descriptor_SHA":descriptor(d[k]) if k in d else None,"actual_current_descriptor_SHA":hashlib.sha256(jbytes(q)).hexdigest()})
        nq=dict(q,components=[ref(x) for x in q["components"]],source_score=None,scope="Actual corrected paid current scene route; final visual acceptance not implied.")
        require(descriptor(nq)==changed[-1]["actual_current_descriptor_SHA"],"Route identity changed during extraction");d[k]=nq
    require(len(changed)==6,"Unexpected number of corrected current route descriptors")
    new=[]
    for p in a.candidate_directory:
        x=read(p);cp=x.get("candidate_recipes",x.get("actual_alternatives",[]));require(bool(cp),"New directory has no actual recipes")
        for q in cp:
            k=q["id"];require(k not in d,"Duplicate new real route ID")
            require(q.get("source_score") is None,"No injected source quality")
            d[k]=q;new.append({"id":k,"recipe_descriptor_SHA":descriptor(q),"actual_candidate_directory_SHA":sha(p)})
    merged={"binding":bd,"candidate_recipes":list(d.values()),"selected_recipe_ids":[q["id"] for q in b.metadata["recipes"]],"scope":"Current paid RGB-corrected scene routes plus source-independent actual new candidates; historical catalog unmodified. Source scores only via separate preregistered selector."}
    dst=out/"actual_merged_candidate_catalog.json";dst.write_text(json.dumps(merged,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
    _,p,bd,g,N=load_scene(dst);verified=actual_files(p,bd);z=Portfolio(p,g,bd,N).min_cost()
    receipt={"status":"ACTUAL_CURRENT_CATALOG_MERGED_COST_DIAGNOSTIC","original_SHA":sha(ORIG),"current_actual_scene_SHA":sha(CURRENT),"catalog_SHA":sha(dst),"current_descriptor_changes":changed,"new_actual_candidates":new,"actual_candidates":len(p),"verified_unique_blobs":verified,"conditional_minimum_paid_M0":z,"scope":"Cost-only exact real menu minimum; can include visually failed choices. No visual/product acceptance or theoretical lower bound."}
    (out/"actual_catalog_merge_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"actual_candidates":len(p),"verified_unique_blobs":verified,"minimum_actual_B":z.get("actual_B"),"minimum_bpp":z.get("actual_bpp"),"delta_0050":z.get("actual_B",0)-6568678,"changed_current_routes":len(changed),"new_candidates":len(new),"receipt":str(out/"actual_catalog_merge_receipt.json")},indent=2))
if __name__=="__main__":main()
