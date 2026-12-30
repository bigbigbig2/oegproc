"""Independent source-free wrapper restore, then original guarded cold material receiver."""
import json,hashlib,zlib,subprocess,sys,os
from pathlib import Path
import zstandard as z
from actual_scene_joint_entropy_diagnostic import H,I,MAG,BLOCK,sha
R=Path("D:/oegproc");W=R/"artifacts/tmp_probes/k2_scene_external_program_capacity_20261230"
A=R/"artifacts/tmp_probes/k2_scene_incremental_source_merge_20261230"
def restore(path,out):
    # This child reads only the exact paid wrapped packet, not the original raw scene or source.
    with path.open("rb") as f,out.open("xb") as g:
      magic,bs,n,ds,total,expected=H.unpack(f.read(H.size));assert magic==MAG and bs==BLOCK and 0<n<10000 and ds<=65536
      db=f.read(ds);d=z.ZstdCompressionDict(db) if ds else None;dec=z.ZstdDecompressor(dict_data=d);ix=[I.unpack(f.read(I.size)) for _ in range(n)]
      off=f.tell();hasher=hashlib.sha256();count=0
      for p,cl,ul,crc,mode in ix:
       assert p==off and mode in (0,1) and 0<ul<=BLOCK and 0<cl<=ul
       f.seek(p);b=f.read(cl);c=dec.decompress(b,max_output_size=ul) if mode else b
       assert len(c)==ul and zlib.crc32(c)==crc
       g.write(c);hasher.update(c);count+=ul;off+=cl
      assert off==path.stat().st_size and count==total and hasher.digest()==expected
    return {"actual_restored_B":count,"actual_restored_SHA":hasher.hexdigest(),"actual_wrapper_chunks":n}
def main():
    d=json.loads((W/"actual_source_quality_post_entropy_reallocation.json").read_text())
    source=W/"actual_wrapped_source_reallocated_171.oegjed";assert sha(source.read_bytes())==d["actual_wrapper"]["SHA"]
    rp=W/"actual_wrapped_reallocated_restore_trusted";rp.mkdir(exist_ok=False)
    out=rp/"scene.oegsc"
    rec=json.loads(subprocess.check_output([sys.executable,"-B",__file__,"--restore",str(source),str(out)]))
    assert rec["actual_restored_SHA"]==d["actual_raw_reallocated_SHA"]
    rt=R/"artifacts/tmp_probes/k2_scene_shared_independent_private_20261229/bundle_replay_relocation/runtime/lerc"
    cold=Path(__file__).with_name("qualify_reallocated_adaptive.py")
    args=[sys.executable,"-B","-O",str(cold),"--pack",str(out),"--lerc-package",str(rt),"--deny-repository",str(R),"--work",str(rp/"work"),"--materials","110","210","199"]
    env=os.environ.copy();env.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="-1")
    with (rp/"actual_cold_materials.jsonl").open("wb") as f:subprocess.run(args,check=True,stdout=f,env=env)
    events=[json.loads(s) for s in (rp/"actual_cold_materials.jsonl").read_text("utf8").splitlines() if s.strip().startswith("{")]
    assert events[0]["actual_scene_SHA"]==rec["actual_restored_SHA"] and events[-1]["actual_original_source_cache_read_attempts"]==0
    table=json.loads((A/"actual_source_score_table_171_321_cold_color_glyph.json").read_text());rows=[]
    for v in events[1:-1]:
      t=next(t for t in table["rows"] if t["material_id"]==v["material"] and t["recipe_id"]==v["recipe"])
      assert v["native_code_sha256"]==t["decoded_array_SHA"]
      rows.append(dict(material=v["material"],recipe=v["recipe"],actual_native_SHA=v["native_code_sha256"],expected_source_table_native_SHA=t["decoded_array_SHA"],actual_paid_packet_SHA=v["packet_SHA"],actual_packet_B=v["packet_B"],actual_page_repeat_max=v["actual_page_repeat_max"],actual_page_vs_native_interior_max=v["actual_page_vs_native_interior_max"],actual_decode_seconds=v["actual_decode_seconds"]))
    assert len(rows)==3
    receipt={"status":"ACTUAL_WRAPPED_SOURCE_REALLOCATION_COLD_MATERIALS","scope":"Independent wrapper-to-original verified bytes then guarded original adaptive receiver. All three changed source material native and repeated local page zero differences, no source/cache reads. Not whole new rendered evaluation, production BC/Mip or target GPU.","actual_wrapper_SHA":d["actual_wrapper"]["SHA"],"actual_source_free_restore":rec,"actual_cold_events":events[-1],"actual_changed_cold_materials":rows}
    (W/"actual_post_entropy_reallocation_cold_materials.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(receipt,indent=2,allow_nan=False))
if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--restore":print(json.dumps(restore(Path(sys.argv[2]),Path(sys.argv[3]))))
    else:main()
