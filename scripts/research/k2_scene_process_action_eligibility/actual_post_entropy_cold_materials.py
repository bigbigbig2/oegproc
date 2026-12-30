"""Independent source-free wrapper restore, then original guarded cold material receiver."""
import json,hashlib,zlib,subprocess,sys,os
from pathlib import Path
import zstandard as z
from actual_scene_joint_entropy_diagnostic import H,I,MAG,BLOCK,sha,require,decode_verified
R=Path("D:/oegproc");W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
A=R/"artifacts/tmp_probes/k2_scene_incremental_source_merge_20261230"
TRUSTED_WRAPPER_SHA="a9590e53df4e29f977d399e53c441931ae217db45e3991ff30e62eea8616658c"
TRUSTED_WRAPPER_B=6518186
TRUSTED_RAW_SHA="a88949a3c1e29d507b594a911c406d92b5d4b06f937364625f375115195d8fc4"
TRUSTED_RAW_B=7122725
def restore(path,out):
    # A verified complete atomic file, never declare partially decoded data as a scene.
    require(not out.exists(),"Restore output must be new")
    tmp=out.with_name(out.name+".partial");require(not tmp.exists(),"Prior partial restore retained")
    with tmp.open("xb")as g:
      rec=decode_verified(path,g);g.flush();os.fsync(g.fileno())
    require(tmp.stat().st_size==rec["actual_decoded_B"]and sha(tmp.read_bytes())==rec["actual_source_SHA"],"Restored file byte identity mismatch")
    tmp.rename(out)
    return {"actual_restored_B":rec["actual_decoded_B"],"actual_restored_SHA":rec["actual_source_SHA"],"actual_wrapper_chunks":rec["actual_checked_chunks"]}
def main():
    d=json.loads((W/"actual_source_quality_post_entropy_reallocation.json").read_text("utf8"));require(d["actual_wrapper"]["SHA"]==TRUSTED_WRAPPER_SHA and d["actual_raw_reallocated_SHA"]==TRUSTED_RAW_SHA and d["actual_raw_reallocated_B"]==TRUSTED_RAW_B,"Frozen selected scene receipt identity mismatch")
    source=W/"actual_wrapped_source_reallocated_171.oegjed";require(source.stat().st_size==TRUSTED_WRAPPER_B and sha(source.read_bytes())==TRUSTED_WRAPPER_SHA,"Frozen actual outer wrapper SHA/size mismatch")
    rp=W/"actual_wrapped_reallocated_restore_trusted";rp.mkdir(exist_ok=False)
    out=rp/"scene.oegsc"
    rec=json.loads(subprocess.check_output([sys.executable,"-B",__file__,"--restore",str(source),str(out)]))
    require(rec["actual_restored_SHA"]==TRUSTED_RAW_SHA and rec["actual_restored_B"]==TRUSTED_RAW_B,"Frozen raw scene exact identity mismatch")
    rt=R/"artifacts/tmp_probes/k2_scene_shared_independent_private_20261229/bundle_replay_relocation/runtime/lerc"
    cold=Path(__file__).with_name("qualify_reallocated_adaptive.py")
    args=[sys.executable,"-B",str(cold),"--pack",str(out),"--lerc-package",str(rt),"--deny-repository",str(R),"--work",str(rp/"work"),"--materials","110","210","199"]
    env=os.environ.copy();env.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1")
    with (rp/"actual_cold_materials.jsonl").open("wb") as f:subprocess.run(args,check=True,stdout=f,env=env)
    events=[json.loads(s) for s in (rp/"actual_cold_materials.jsonl").read_text("utf8").splitlines() if s.strip().startswith("{")]
    require(events[0]["actual_scene_SHA"]==rec["actual_restored_SHA"] and events[-1]["actual_original_source_cache_read_attempts"]==0,"Cold scene identity or source/cache access violation")
    table_path=A/"actual_source_score_table_171_321_cold_color_glyph.json";require(sha(table_path.read_bytes())=="bb64d3a1765e8b65f341012fd6f2f7da3a2f56eb85ef3d36d8f0bb14142d981c","Frozen actual source score table identity mismatch");table=json.loads(table_path.read_text("utf8"));rows=[]
    for v in events[1:-1]:
      t=next(t for t in table["rows"] if t["material_id"]==v["material"] and t["recipe_id"]==v["recipe"])
      require(v["native_code_sha256"]==t["decoded_array_SHA"],"Actual cold native target SHA mismatch")
      rows.append(dict(material=v["material"],recipe=v["recipe"],actual_native_SHA=v["native_code_sha256"],expected_source_table_native_SHA=t["decoded_array_SHA"],actual_paid_packet_SHA=v["packet_SHA"],actual_packet_B=v["packet_B"],actual_page_repeat_max=v["actual_page_repeat_max"],actual_page_vs_native_interior_max=v["actual_page_vs_native_interior_max"],actual_decode_seconds=v["actual_decode_seconds"]))
    require(len(rows)==3 and [r["material"]for r in rows]==[110,210,199],"Cold material coverage mismatch")
    receipt={"status":"ACTUAL_WRAPPED_SOURCE_REALLOCATION_COLD_MATERIALS","scope":"Independent wrapper-to-original verified bytes then guarded original adaptive receiver. All three changed source material native and repeated local page zero differences, no source/cache reads. Not whole new rendered evaluation, production BC/Mip or target GPU.","actual_wrapper_SHA":d["actual_wrapper"]["SHA"],"actual_source_free_restore":rec,"actual_cold_events":events[-1],"actual_changed_cold_materials":rows}
    (W/"actual_post_entropy_reallocation_cold_materials.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(receipt,indent=2,allow_nan=False))
if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--restore":print(json.dumps(restore(Path(sys.argv[2]),Path(sys.argv[3]))))
    elif len(sys.argv)==3 and sys.argv[1]=="--verify-trusted-restore":
      source=W/"actual_wrapped_source_reallocated_171.oegjed";require(source.stat().st_size==TRUSTED_WRAPPER_B and sha(source.read_bytes())==TRUSTED_WRAPPER_SHA,"Frozen actual wrapper identity mismatch")
      rec=restore(source,Path(sys.argv[2]));require(rec["actual_restored_SHA"]==TRUSTED_RAW_SHA and rec["actual_restored_B"]==TRUSTED_RAW_B,"Frozen actual restored inner scene identity mismatch");print(json.dumps(rec))
    else:main()
