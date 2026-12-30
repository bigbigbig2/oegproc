"""Fail-closed identity and resource primitives for this isolated research.

Historical 6996ce4 receipts are immutable evidence, not V2 resumable states.
No protected production path or quantitative visual criterion is changed.
"""
from pathlib import Path
import hashlib,json,os,subprocess,time,math

class IntegrityError(RuntimeError):pass
class ResourcePaused(RuntimeError):pass

def require(condition,message):
    if not condition:raise IntegrityError(message)

def sha_file(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf8")).hexdigest()

def read_json(path,expected_sha=None):
    path=Path(path)
    require(path.is_file(),f"Missing evidence receipt: {path}")
    if expected_sha is not None:require(sha_file(path)==expected_sha,f"Receipt SHA mismatch: {path}")
    return json.loads(path.read_text(encoding="utf8"))

def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def verify_file(path,expected_sha,expected_bytes=None):
    p=Path(path);require(p.is_file(),f"Missing bound artifact: {p}")
    if expected_bytes is not None:require(type(expected_bytes) is int and p.stat().st_size==expected_bytes,f"Artifact length mismatch: {p}")
    require(isinstance(expected_sha,str) and len(expected_sha)==64 and sha_file(p)==expected_sha,f"Artifact SHA mismatch: {p}")
    return p

def under(path,root):
    p=Path(path).resolve();r=Path(root).resolve();require(p.is_relative_to(r),f"Path outside bound root: {p}");return p

LEGACY_PROTOCOL_SHA="c18e909192e98fd9ffab74f0149b84c0efe25fce0632c883c7d64f30ce392b47"
LEGACY_TRAINING_SHA="172f2987ec52f7c1def1984e6aaa93d6837477be1c7001ccf049601a98a37442"
LEGACY_HELDOUT_SHA="00bea898b543c9ef14eae88ebdd11013d02392cce1987a2c4ae9f8f75f21351b"
LEGACY_OPTICS_PROTOCOL_SHA="51b783c607efb315c97a59f0d0854e1beb2c05423e5a11d02a260a97867dd7af"
LEGACY_NATIVE_MANIFEST_SHA="24e824e3db8337affd9a7629b5e94a9f19b451c038a5e4582a9d5222f07352d9"
LEGACY_MODELS={"paired":{"B":116868117,"SHA":"ca27ace037e5f23e4c34b63d7659d45288d3d1d4af34dcaf1a9f698bb7205103"},"deranged":{"B":116869585,"SHA":"4f7c5dc49a4279e2a0d9b73e3e8f1367ebe2b438b0668751508c40a5973055a0"}}
ARMS=("paired","deranged")
MODEL_CONFIG={"architecture":"original NAFNet full SIDD width32","img_channel":11,"width":32,"enc_blk_nums":[2,2,4,8],"middle_blk_num":12,"dec_blk_nums":[2,2,2,2]}
OPT_CONFIG={"name":"AdamW","lr":3e-4,"weight_decay":1e-4,"schedule":"CosineAnnealingLR","T_max":1800,"eta_min":3e-5,"effective_batch":2,"loss":"active-source field L1","tile":256,"condition_shift":13,"seed":291230,"AMP":"BF16 if supported"}

def expected_schedule_sha(protocol):
    import numpy as np
    counts={};ids=[]
    for row in protocol["mat_rows"]:
        i=row["material"];h,w=row["native_shape"][:2];ids.append(i)
        counts[i]=sum((x+2*y)%4!=0 for y in range(h//256) for x in range(w//256))
    rng=np.random.default_rng(291230);schedule=[]
    for step in range(1800):
        picks=rng.choice(ids,size=2,replace=True);schedule.append((step%2,[(int(i),int(rng.integers(counts[int(i)])))for i in picks]))
    return canonical_sha(schedule)

def legacy_root(repo):return Path(repo)/"artifacts/tmp_probes/k2_scene_cross_field_conditional_20261230"

def is_legacy(work,repo):return Path(work).resolve()==legacy_root(repo).resolve()

def bound_protocol(work,repo):
    p=Path(work)/"actual_cross_field_preregister.json"
    expected=LEGACY_PROTOCOL_SHA if is_legacy(work,repo) else os.environ.get("OEGPROC_CROSS_FIELD_PROTOCOL_SHA")
    require(isinstance(expected,str) and len(expected)==64,"A fresh run requires an externally preregistered OEGPROC_CROSS_FIELD_PROTOCOL_SHA")
    d=read_json(p,expected);require(isinstance(d.get("mat_rows"),list) and len(d["mat_rows"])==16,"Expected 16 frozen original source rows")
    ids=[r["material"] for r in d["mat_rows"]];require(len(set(ids))==16 and all(type(i) is int for i in ids),"Source material IDs must be unique integers")
    return d,expected

def source_identity(protocol,repo,verify=False):
    rows=[]
    for row in protocol["mat_rows"]:
        p=under(row["source_path"],repo);shape=row["native_shape"]
        require(len(shape)==3 and shape[-1]==9 and all(type(x) is int and x>0 for x in shape),"Bad bound source shape")
        require(shape[0]%256==0 and shape[1]%256==0,"Source dimensions not whole native tiles")
        if verify:verify_file(p,row["source_file_SHA"])
        require(row["source_alpha_mode"] in ("OPAQUE","MASK") and 0<=row["source_alpha_cutoff"]<=1,"Unsupported alpha mode/cutoff")
        rows.append({"material":row["material"],"path":p.relative_to(Path(repo).resolve()).as_posix(),"SHA":row["source_file_SHA"],"shape":shape,"alpha_mode":row["source_alpha_mode"],"alpha_cutoff":row["source_alpha_cutoff"]})
    return canonical_sha(rows)

def verify_original_sources(work,protocol):
    root=Path(work)/"original_nafnet";manifest=protocol["original_source_SHA"]
    required={"basicsr/models/archs/NAFNet_arch.py","basicsr/models/archs/arch_util.py","basicsr/models/archs/local_arch.py","LICENSE","options/train/SIDD/NAFNet-width32.yml"}
    require(set(manifest)==required,"Original source dependency manifest changed/incomplete")
    for name,h in manifest.items():verify_file(under(root/name,root),h)
    return canonical_sha({"revision":protocol["original_source_revision"],"files":manifest})

def source_binding(work,repo,verify_source_files=False):
    pr,p_sha=bound_protocol(work,repo)
    return {"protocol_SHA":p_sha,"source_set_SHA":source_identity(pr,repo,verify_source_files),"original_source_set_SHA":verify_original_sources(work,pr)}

def bound_artifact_receipt(path,artifact,expected_binding,expected_arm,expected_steps=None):
    d=read_json(path);require(d.get("schema")=="OEGPROC_CROSS_FIELD_ARTIFACT_V2","Unbound/legacy artifact cannot be resumed or reused")
    require(d.get("binding")==expected_binding and d.get("binding_SHA")==canonical_sha(expected_binding),"Artifact source/config/schedule/code/init binding mismatch")
    require(d.get("arm")==expected_arm,"Artifact arm mismatch")
    step=d.get("completed_steps");require(type(step) is int and 0<=step<=1800,"Artifact step outside actual protocol")
    if expected_steps is not None:require(step==expected_steps,"Artifact training is not complete to required step")
    require(d.get("file")==Path(artifact).name,"Artifact filename identity mismatch")
    verify_file(artifact,d.get("file_SHA"),d.get("file_B"));return d

def legacy_training_receipt(work,repo,verify_source_files=False):
    require(is_legacy(work,repo),"Legacy weights only accepted at the immutable historical work root")
    base=source_binding(work,repo,verify_source_files);d=read_json(Path(work)/"actual_cross_field_training_complete.json",LEGACY_TRAINING_SHA)
    require(d.get("protocol_SHA")==base["protocol_SHA"] and d.get("steps_per_arm")==1800 and d.get("heldout_tiles")==576,"Legacy training receipt identity invalid")
    require(set(d["actual_model_SHA"])==set(ARMS),"Legacy model roles incomplete")
    for arm,expected in LEGACY_MODELS.items():
        require(d["actual_model_SHA"][arm]==expected["SHA"] and d["actual_model_bytes"][arm]==expected["B"],"Legacy pinned model changed")
        verify_file(Path(work)/(arm+"_final_weights.pt"),expected["SHA"],expected["B"])
    return d,base

def completed_training_receipt(work,repo,verify_source_files=False):
    if is_legacy(work,repo):return legacy_training_receipt(work,repo,verify_source_files)
    base=source_binding(work,repo,verify_source_files);d=read_json(Path(work)/"actual_cross_field_training_complete.json")
    require(d.get("schema")=="OEGPROC_COMPLETED_CROSS_FIELD_TRAINING_V2" and d.get("source_binding")==base and d.get("steps_per_arm")==1800,"Missing/mismatched completed training V2 receipt")
    require(d.get("binding_SHA")==canonical_sha(d.get("arm_bindings")),"Completed arm binding changed")
    for arm in ARMS:
        b=d["arm_bindings"][arm];require(b.get("source_binding")==base and b.get("arm")==arm and b.get("schema")=="OEGPROC_CROSS_FIELD_TRAINING_BINDING_V2","Wrong completed model source/role")
        pr,_=bound_protocol(work,repo)
        require(b.get("model_config")==MODEL_CONFIG and b.get("optimizer_config")==OPT_CONFIG and b.get("schedule_SHA")==expected_schedule_sha(pr) and b.get("steps")==1800 and b.get("physical_resource_reserve_mib")==1024,"Completed model configuration/schedule changed")
        require(b.get("training_source_SHA")==sha_file(Path(__file__).with_name("actual_cross_field_capacity.py")) and b.get("integrity_source_SHA")==sha_file(Path(__file__)),"Completed model training implementation changed; explicit new qualification required")
        require(isinstance(b.get("initial_state_SHA"),str) and len(b["initial_state_SHA"])==64,"Missing model initial-state binding")
        p=Path(work)/(arm+"_final_weights.pt");r=bound_artifact_receipt(p.with_suffix(".json"),p,b,arm,1800)
        require(r["file_SHA"]==d["actual_model_SHA"][arm] and r["file_B"]==d["actual_model_bytes"][arm],"Final weight receipt and training completion disagree")
        require(sha_file(p.with_suffix(".json"))==d["actual_final_receipt_SHA"][arm],"Final sidecar changed")
    return d,base

def physical_free_mib():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),text=True)
    lines=out.strip().splitlines();require(len(lines)==1,"Resource guard expects exactly one target GPU")
    return int(lines[0])

def wait_gpu_headroom(torch,initial=False,initial_mib=1536,attempts=6):
    # Never treat CUDA's virtualized free report alone as physical headroom.
    for _ in range(attempts):
        p=physical_free_mib()
        if initial:
            if p>=initial_mib:return p
        else:
            free,_total=torch.cuda.mem_get_info()
            if p>=1024 and free>=1024*1024**2:return p
            torch.cuda.empty_cache()
        time.sleep(2)
    raise ResourcePaused(f"Actual physical/CUDA external GPU reserve below {initial_mib if initial else 1024} MiB; yield to user")


def configure_gpu_cap(torch,minimum_extra_mib=512):
    # Caller must already hold the existing project GPU mutex. The physical
    # reserve includes external users; cap actual allocations using both views.
    wait_gpu_headroom(torch,initial=True,initial_mib=1024+minimum_extra_mib)
    free,total=torch.cuda.mem_get_info();physical=physical_free_mib()*1024**2
    available=min(int(free),physical)-1024**3
    if available<minimum_extra_mib*1024**2:raise ResourcePaused("Insufficient physical/CUDA memory beyond protected 1 GiB")
    fraction=min(.52,available/int(total));torch.cuda.set_per_process_memory_fraction(fraction,0)
    return {"actual_process_fraction_cap":fraction,"actual_initial_physical_free_B":physical,"actual_initial_cuda_free_B":int(free),"reserve_B":1024**3}
