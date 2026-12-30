"""Frozen OEGCFO01 scientific evidence entrypoint, not a new fixed codec.

The 6996ce4 encoder and its unbound resume implementation are preserved exactly
in its source-safe archive/Git commit. This active entrypoint refuses to encode
or resume that terminated mechanism. The legacy packet lacks native model/anchor
identities; only an externally SHA-pinned historical receipt may identify it.
Residual CRC parsing is explicitly not full target restoration. Full verification
requires the independent decoder's actual target reconstruction receipt.
"""
from pathlib import Path
import hashlib,json,struct,sys,zlib
import zstandard as z
from cross_field_integrity import (require,read_json,verify_file,legacy_root,legacy_training_receipt,bound_protocol,LEGACY_PROTOCOL_SHA,LEGACY_TRAINING_SHA,LEGACY_HELDOUT_SHA,LEGACY_MODELS)
R=Path(__file__).resolve().parents[3];W=legacy_root(R)
H=struct.Struct("<8sI32s");E=struct.Struct("<HHHBBIIII");TILE=256;N=1152
LABELS=("direct_Q8","paired_prediction_residual","deranged_trained_residual","paired_model_deranged_residual")
INDEPENDENT_RECEIPT_SHA="e7fba825f16b9924d5316f7eb890ec28fbd450f21288898f32c51f935481037e"
INDEPENDENT_DECODER_AS_RUN_SHA="2feaef7128e595a14089bb75c79175f5016202eab3509bc77fa39b7a673142ff"

def exact(fp,n):
    b=fp.read(n);require(len(b)==n,"Truncated frozen stream");return b

def expected_records(pr):
    records=[]
    for r in pr["mat_rows"]:
        h,w=r["native_shape"][:2];coords=[(y,x)for y in range(0,h,TILE)for x in range(0,w,TILE)if (x//TILE+2*(y//TILE))%4==0]
        for d in (0,1):records.extend((r["material"],y,x,d)for y,x in coords)
    require(len(records)==N and len(set(records))==N,"Frozen record order/coverage invalid");return records

def load_frozen_evidence():
    pr,_=bound_protocol(W,R);rc=read_json(W/"actual_cross_field_heldout_capacity.json",LEGACY_HELDOUT_SHA)
    require(rc.get("actual_protocol_SHA")==LEGACY_PROTOCOL_SHA and rc.get("actual_training_receipt_SHA")==LEGACY_TRAINING_SHA and rc.get("actual_target_field_records")==N and set(rc["actual_streams"])==set(LABELS),"Frozen heldout receipt identity mismatch")
    return pr,rc

def verify_frozen_residual(path,label,pr,rc):
    require(label in LABELS,"Unknown frozen stream role");meta=rc["actual_streams"][label];p=verify_file(path,meta["SHA"],meta["B"])
    expected=expected_records(pr);sha=hashlib.sha256();total=H.size;dec=z.ZstdDecompressor()
    with p.open("rb")as f:
        mag,n,protocol=H.unpack(exact(f,H.size));require(mag==b"OEGCFO01" and n==N==meta["count"] and protocol.hex()==LEGACY_PROTOCOL_SHA,"Frozen stream header invalid")
        for want in expected:
            mi,y,x,d,mode,ul,cl,crc,target_crc=E.unpack(exact(f,E.size));require((mi,y,x,d)==want,"Frozen record order/identity invalid")
            require(mode in (0,1) and ul==TILE*TILE*(2 if d==0 else 3) and 0<cl<=ul and (mode==1 or cl==ul),"Frozen record extent invalid")
            pay=exact(f,cl);raw=dec.decompress(pay,max_output_size=ul)if mode else pay
            require(len(raw)==ul and zlib.crc32(raw)==crc,"Residual CRC mismatch")
            if label=="direct_Q8":require(zlib.crc32(raw)==target_crc,"Direct target CRC mismatch")
            sha.update(raw);total+=E.size+cl
        require(not f.read(1)and total==p.stat().st_size,"Frozen stream extent/trailing bytes invalid")
    require(sha.hexdigest()==meta["actual_decoded_residual_SHA"],"Frozen residual SHA mismatch")
    return {"status":"FROZEN_EXACT_DIRECT_Q8_RECOVERY"if label=="direct_Q8"else"FROZEN_RESIDUAL_ONLY_VERIFIED_NOT_TARGET_RECONSTRUCTION","label":label,"actual_stream_B":total,"actual_stream_SHA":meta["SHA"],"actual_checked_records":N,"actual_residual_SHA":sha.hexdigest(),"actual_protocol_SHA":LEGACY_PROTOCOL_SHA}

def verify_complete_receipt(pr,rc,receipt_path,expected_receipt_sha):
    require(isinstance(expected_receipt_sha,str)and len(expected_receipt_sha)==64,"No completed independent receipt has been frozen; cannot claim target recovery")
    verify_file(Path(__file__).with_name("actual_independent_exact_q8_recovery.py"),INDEPENDENT_DECODER_AS_RUN_SHA);d=read_json(receipt_path,expected_receipt_sha)
    require(d.get("status")=="ACTUAL_INDEPENDENT_ALL_FOUR_EXACT_Q8_RESTORATION" and d.get("execution_failure")is None and d.get("actual_protocol_SHA")==LEGACY_PROTOCOL_SHA and d.get("actual_frozen_training_receipt_SHA")==LEGACY_TRAINING_SHA and d.get("actual_frozen_heldout_receipt_SHA")==LEGACY_HELDOUT_SHA,"Independent actual recovery receipt identity invalid")
    require(d.get("actual_original_source_SHA")==pr["original_source_SHA"] and d.get("actual_model_SHA")=={k:v["SHA"]for k,v in LEGACY_MODELS.items()}and d.get("actual_model_B")=={k:v["B"]for k,v in LEGACY_MODELS.items()},"Independent source/model binding invalid")
    actual_sources=d.get("actual_source_identities",[]);require(len(actual_sources)==len(pr["mat_rows"])==16,"Independent source coverage invalid")
    for got,want in zip(actual_sources,pr["mat_rows"]):
        require(got.get("material")==want["material"] and got.get("source_SHA")==want["source_file_SHA"] and got.get("shape")==want["native_shape"] and type(got.get("bytes"))is int and got["bytes"]==Path(want["source_path"]).stat().st_size and got["bytes"]>0,"Independent source identity/order invalid")
    require(d.get("actual_records_per_stream_completed")==N and d.get("actual_total_records_completed")==4*N and set(d.get("actual_results",{}))==set(LABELS),"Independent target recovery coverage incomplete")
    targets=set();streams={}
    for lab in LABELS:
        r=d["actual_results"][lab];m=rc["actual_streams"][lab]
        require(r.get("actual_stream_SHA")==m["SHA"]and r.get("actual_stream_B")==m["B"]and r.get("records")==N and r.get("actual_residual_SHA")==m["actual_decoded_residual_SHA"],"Independent actual stream identity invalid: "+lab)
        require(r.get("reconstructed_target_SHA")==r.get("expected_target_SHA")==m["actual_reconstructed_exact_Q8_target_SHA"] and r.get("target_sha_equal")is True and r.get("target_crc_failures")==0 and r.get("postdecode_direct_comparator_record_failures")==0 and r.get("postdecode_direct_comparator_differing_values")==0,"Independent complete target recovery failed: "+lab)
        actual=verify_file(W/(lab+"_actual_heldout.oegcfo"),m["SHA"],m["B"]);targets.add(r["reconstructed_target_SHA"]);streams[lab]={"SHA":m["SHA"],"B":m["B"],"actual_target_SHA":r["reconstructed_target_SHA"],"records":N}
    require(len(targets)==1,"Four actual complete recovered targets disagree")
    legacy_training_receipt(W,R,verify_source_files=False)
    return {"status":"FROZEN_ACTUAL_INDEPENDENT_COMPLETE_RECOVERY_RECEIPT_AND_STREAMS_VERIFIED","independent_receipt_SHA":expected_receipt_sha,"independent_decoder_as_run_SHA":INDEPENDENT_DECODER_AS_RUN_SHA,"actual_records":4*N,"streams":streams,"scope":"External frozen original non-target source anchors and full trained models remain prerequisites; not a source-independent production decoder. This verifies the actual independently recovered receipt and exact current stream/weight identities; does not claim a new GPU run."}

def main():
    pr,rc=load_frozen_evidence()
    if len(sys.argv)==3 and sys.argv[1]=="--verify":
        p=Path(sys.argv[2]).resolve();labels=[lab for lab in LABELS if p==(W/(lab+"_actual_heldout.oegcfo")).resolve()];require(len(labels)==1,"Only exact frozen historical stream paths may be verified")
        print(json.dumps(verify_frozen_residual(p,labels[0],pr,rc),indent=2));return
    if sys.argv[1:]==["--verify-legacy-complete"]:
        p=Path(__file__).with_name("actual_independent_exact_q8_recovery_receipt.json");print(json.dumps(verify_complete_receipt(pr,rc,p,INDEPENDENT_RECEIPT_SHA),indent=2));return
    require(False,"This fixed predictor mechanism is scientifically terminated. OEGCFO01 has no in-band model/anchor/batch identity and old unbound resume is prohibited. Use --verify-legacy-complete for actual frozen evidence. A genuinely new representation requires a distinct preregistered packet binding all model, anchor, precision and ordered records, plus true independent target recovery; no silent re-encode/re-sign legacy data.")
if __name__=="__main__":main()
