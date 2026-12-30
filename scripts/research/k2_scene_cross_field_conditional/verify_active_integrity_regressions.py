"""Targeted optimized-mode integrity regression, not a compression experiment."""
from pathlib import Path
import ast,copy,hashlib,json,struct,sys,tempfile,shutil
from cross_field_integrity import (require,IntegrityError,sha_file,canonical_sha,read_json,atomic_json,bound_protocol,verify_original_sources,source_identity,expected_schedule_sha,legacy_root,bound_artifact_receipt,LEGACY_PROTOCOL_SHA,LEGACY_TRAINING_SHA)
R=Path(__file__).resolve().parents[3];W=legacy_root(R);S=Path(__file__).parent
sys.path.insert(0,str(R/"scripts/research/k2_scene_process_action_eligibility"));sys.path.insert(0,str(R/"scripts"))
import actual_scene_joint_entropy_diagnostic as wrapper
import actual_post_entropy_cold_materials as cold
import actual_cross_field_heldout_capacity as held
import actual_cross_field_oracle_native as native
import verify_guardrails as governance

rows=[]
def positive(name,fn):
    v=fn();rows.append({"case":name,"passed":True,"type":"positive","result":v});return v
def reject(name,fn):
    try:fn()
    except (IntegrityError,ValueError,RuntimeError,struct.error,OSError)as e:
        rows.append({"case":name,"passed":True,"type":"negative_rejected","error_type":type(e).__name__,"reason":str(e)[:240]});return
    raise RuntimeError("Incorrectly accepted bad integrity input: "+name)

def main():
    require(sys.flags.optimize>=1,"Run this integrity regression under python -O")
    active=[S/n for n in ("cross_field_integrity.py","actual_cross_field_capacity.py","actual_cross_field_heldout_capacity.py","actual_cross_field_oracle_native.py","actual_independent_exact_q8_recovery.py")]
    active += [R/"scripts/research/k2_scene_process_action_eligibility"/n for n in ("actual_scene_joint_entropy_diagnostic.py","actual_post_entropy_cold_materials.py","qualify_reallocated_adaptive.py","actual_source_quality_post_entropy_reallocation.py")]
    active += [R/"scripts/verify_guardrails.py"]
    for p in active:require(not any(isinstance(n,ast.Assert)for n in ast.walk(ast.parse(p.read_text("utf8")))),"Optimizable active integrity assertion: "+str(p))
    rows.append({"case":"active_no_optimizable_integrity_asserts","passed":True,"type":"positive","actual_scanned_paths":[p.relative_to(R).as_posix()for p in active]})
    pr,ps=bound_protocol(W,R);rc=held.load_frozen_evidence()[1]
    positive("actual_frozen_protocol_and_5_original_source_files",lambda:{"protocol_SHA":ps,"original_set_SHA":verify_original_sources(W,pr),"actual_source_identity":source_identity(pr,R,False),"actual_independently_derived_schedule_SHA":expected_schedule_sha(pr)})
    reject("wrong_frozen_protocol_sha",lambda:read_json(W/"actual_cross_field_preregister.json","0"*64))
    bad=copy.deepcopy(pr);bad["original_source_SHA"].pop("basicsr/models/archs/NAFNet_arch.py")
    reject("missing_original_arch_binding",lambda:verify_original_sources(W,bad))
    bad2=copy.deepcopy(pr);bad2["original_source_SHA"]["LICENSE"]="0"*64
    reject("wrong_original_license_sha",lambda:verify_original_sources(W,bad2))
    reject("legacy_weight_receipt_not_v2_resumable",lambda:bound_artifact_receipt(W/"actual_cross_field_training_complete.json",W/"paired_final_weights.pt",{},"paired",1800))
    with tempfile.TemporaryDirectory(dir=W,prefix="integrity_regression_")as d:
        d=Path(d);artifact=d/"actual_reference_license.bin";shutil.copyfile(W/"original_nafnet/LICENSE",artifact)
        # Real small licensed source bytes used only to exercise the exact artifact envelope.
        bind={"source_binding":{"protocol_SHA":ps,"source_set_SHA":source_identity(pr,R,False)},"arm":"paired","schedule_SHA":expected_schedule_sha(pr),"test_fixture_not_training":True}
        meta={"schema":"OEGPROC_CROSS_FIELD_ARTIFACT_V2","file":artifact.name,"file_SHA":sha_file(artifact),"file_B":artifact.stat().st_size,"arm":"paired","completed_steps":300,"binding":bind,"binding_SHA":canonical_sha(bind)}
        receipt=d/"envelope.json";atomic_json(receipt,meta)
        positive("strict_actual_artifact_envelope",lambda:{"actual_file_SHA":bound_artifact_receipt(receipt,artifact,bind,"paired",300)["file_SHA"]})
        for name,key,val in (("wrong_arm","arm","deranged"),("wrong_completed_step","completed_steps",299),("wrong_training_source_binding","binding",{"wrong":True}),("wrong_weight_sha","file_SHA","0"*64),("wrong_filename","file","unrelated.bin")):
            badm=dict(meta);badm[key]=val;atomic_json(receipt,badm);reject(name,lambda:bound_artifact_receipt(receipt,artifact,bind,"paired",300))
        atomic_json(receipt,meta);reject("wrong_requested_training_binding",lambda:bound_artifact_receipt(receipt,artifact,{"other":True},"paired",300))
        # Actual native row from the already frozen six-output manifest, with deliberately wrong identities.
        q=read_json(W/"actual_cross_field_oracle_optics_preregister.json",native.LEGACY_OPTICS_PROTOCOL_SHA);row=q["source_rows"][0];dest=W/"actual_frozen_source_oracle_native"/"mat_005_normal_only_oracle_f32.npy";nr=read_json(dest.with_suffix(".json"));model=nr["actual_model_SHA"]
        for name,key,val in (("native_old_model_identity","actual_model_SHA","0"*64),("native_old_source_identity","actual_source_SHA","0"*64),("native_wrong_direction","kind","RGB_only"),("native_wrong_protocol_code_binding","evaluation_binding",{"wrong":True})):
            badn=dict(nr);badn[key]=val;expected={"actual":"binding"}if key=="evaluation_binding"else None;reject(name,lambda:native.verify_native_row(badn,row,dest,"normal_only",model,expected))
        direct=W/"direct_Q8_actual_heldout.oegcfo";reject("actual_frozen_stream_role_swap",lambda:held.verify_frozen_residual(direct,"paired_prediction_residual",pr,rc))
        independent=S/"actual_independent_exact_q8_recovery_receipt.json";actual_independent=read_json(independent,held.INDEPENDENT_RECEIPT_SHA)
        reject("wrong_independent_complete_receipt_SHA",lambda:held.verify_complete_receipt(pr,rc,independent,"0"*64))
        # Even if a wrong JSON is freshly hashed, independently restored target and coverage must agree.
        q=d/"changed_complete_receipt.json";bad=copy.deepcopy(actual_independent);bad["actual_total_records_completed"]=4607;atomic_json(q,bad)
        reject("independent_incomplete_coverage_despite_rehash",lambda:held.verify_complete_receipt(pr,rc,q,sha_file(q)))
        bad=copy.deepcopy(actual_independent);bad["actual_results"]["direct_Q8"]["target_crc_failures"]=1;atomic_json(q,bad)
        reject("independent_failed_target_CRC_despite_rehash",lambda:held.verify_complete_receipt(pr,rc,q,sha_file(q)))
        bad=copy.deepcopy(actual_independent);bad["actual_results"]["direct_Q8"]["reconstructed_target_SHA"]="0"*64;atomic_json(q,bad)
        reject("independent_wrong_target_SHA_despite_rehash",lambda:held.verify_complete_receipt(pr,rc,q,sha_file(q)))
        # Real selected 6.518MB wrapper negative controls, no source modification.
        source=cold.W/"actual_wrapped_source_reallocated_171.oegjed";raw=source.read_bytes();require(hashlib.sha256(raw).hexdigest()==cold.TRUSTED_WRAPPER_SHA,"Frozen wrapper input changed")
        magic,bs,n,ds,total,digest=wrapper.H.unpack(raw[:wrapper.H.size]);index=wrapper.H.size+ds
        bad=bytearray(raw);bad[wrapper.H.size-1]^=1;p=d/"wrapper_valid_chunk_crc_wrong_complete_sha.oegjed";p.write_bytes(bad);reject("actual_wrapper_valid_chunks_wrong_complete_sha",lambda:wrapper.cold(p))
        bad=bytearray(raw);bad[index]^=1;p=d/"wrapper_wrong_offset.oegjed";p.write_bytes(bad);reject("actual_wrapper_corrupt_contiguous_offset",lambda:wrapper.cold(p))
        bad=bytearray(raw);bad[index+16]^=1;p=d/"wrapper_wrong_crc.oegjed";p.write_bytes(bad);reject("actual_wrapper_chunk_crc_corruption",lambda:wrapper.cold(p))
        # Unlike the old suffix check, same basename in an unrelated location is rejected.
        impostor=d/"oegproc_asset.dll";impostor.write_bytes(b"negative control only")
        expected=R/"src/oegproc/oegproc_asset.dll"
        positive("real_package_loader_resolved_file",lambda:{"actual_exact_match":governance._exact_package_file(expected,expected)})
        require(governance._exact_package_file(expected,expected),"Expected package file missing")
        require(not governance._exact_package_file(impostor,expected),"Same-basename impostor falsely accepted")
        rows.append({"case":"same_basename_external_dll_rejected","passed":True,"type":"negative_rejected"})
    out={"status":"OPTIMIZED_MODE_ACTIVE_INTEGRITY_REGRESSION_PASSED","python_optimize":sys.flags.optimize,"actual_test_count":len(rows),"rows":rows,"scope":"Targeted active identity, actual frozen source/stream/scene corruption checks; no training, no source change or product quality claim."}
    args=sys.argv[1:];require(not args or len(args)==2 and args[0]=="--receipt","Only optional --receipt is supported")
    dest=(Path(args[1])if args else W/"actual_active_integrity_optimized_regression.json").resolve();require(dest.is_relative_to(W.resolve())and dest.suffix==".json"and not dest.exists(),"Regression receipt must be a new scoped JSON; preserve prior evidence")
    atomic_json(dest,out);print(json.dumps({"status":out["status"],"actual_test_count":len(rows),"receipt_SHA":sha_file(dest),"receipt":str(dest)},indent=2))
if __name__=="__main__":main()
