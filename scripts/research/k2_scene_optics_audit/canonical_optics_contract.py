"""Independent canonical SG2MR research evaluation contract; no production changes."""
from pathlib import Path
import hashlib
import json


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(ref):
    p = Path(ref["path"])
    if not p.is_file() or sha(p) != ref["sha256"]:
        raise ValueError(f"Missing or changed frozen input: {p}")
    return p


def mask_node(mathop, alpha, cutoff):
    """glTF MASK rejects alpha < cutoff, not alpha <= cutoff."""
    return mathop("SUBTRACT", 1.0, mathop("LESS_THAN", alpha, float(cutoff)))


def full_axis_extents(hw):
    """OIIO 2-D mip chain, including non-square and NPOT full max-axis tail."""
    h, w = map(int, hw)
    if min(h, w) < 1:
        raise ValueError(f"Invalid native size {(h,w)}")
    while True:
        yield h, w
        if h == w == 1:
            return
        h, w = max(1, h // 2), max(1, w // 2)


def validate_stored_mips(path, texture, oiio):
    """Verify real stored subimages through 1x1, not just manifest level count."""
    p = Path(path)
    if p.stat().st_size != texture["actual_B"]:
        raise ValueError(f"Changed OIIO file size: {p}")
    expected = list(full_axis_extents(texture["actual_native_hw"]))
    if texture["actual_mip_levels"] != len(expected):
        raise ValueError(f"Manifest has partial or excess mip chain: {p}")
    inp = oiio.ImageInput.open(str(p))
    if not inp:
        raise ValueError(f"Cannot open OIIO file: {p}")
    try:
        for level, hw in enumerate(expected):
            if not inp.seek_subimage(0, level):
                raise ValueError(f"Missing mip {level}: {p}")
            s = inp.spec()
            if ((s.height, s.width) != hw or s.nchannels != 10
                    or s.format != oiio.FLOAT or s.alpha_channel != -1):
                raise ValueError(f"Unexpected physical mip {level}: {p}")
        if inp.seek_subimage(0, len(expected)):
            raise ValueError(f"Unexpected trailing mip: {p}")
    finally:
        inp.close()
    return len(expected)


def verify_inputs(config, arm, oiio):
    """Validate local evaluator-private manifests without sharing their contents.
    Actual paid native route verification precedes evaluation; no source fallback.
    The stored texture hash is inherited from the immutable, independently verified
    precompute receipt. At render time actual size+all mip levels are checked.
    """
    if arm not in ("source", "candidate"):
        raise ValueError("Expected source or candidate arm")
    gpath = checked(config["source_geometry"])
    ppath = checked(config["actual_scene_pack"])
    pmanifest = checked(config["all_native_pair"])
    ep = checked(config["common_emissive"])
    shader = checked(config["compiled_osl_shader"])
    mpath = checked(config["mips"][arm])
    geo, pair, md, e = (read(x) for x in (gpath, pmanifest, mpath, ep))
    if ppath.stat().st_size != pair["actual_scene_pack_B"] or pair["actual_scene_pack_sha256"] != config["actual_scene_pack"]["sha256"]:
        raise ValueError("Actual pack/route mismatch")
    count = pair["actual_scene_materials"]
    pairs = {r["material"]:r for r in pair["rows"]}
    table = {r["material"]:r for r in md["rows"]}
    if len(geo["materials"]) != count or set(table) != set(pairs) or len(md["rows"]) != count or len(pair["rows"]) != count:
        raise ValueError("Incomplete actual scene material routes")
    if md["actual_bank_native_texels"] != pair["actual_scene_logical_texels"] or not md["actual_native_float0_zero_delta_all"]:
        raise ValueError("Native coverage or float0 parity missing")
    if arm == "candidate" and md["actual_input_scene_pack_SHA"] != config["actual_scene_pack"]["sha256"]:
        raise ValueError("Candidate mip pack lineage mismatch")
    if arm == "candidate" and md["actual_pair_manifest_SHA"] != config["all_native_pair"]["sha256"]:
        raise ValueError("Candidate mip native manifest lineage mismatch")
    seen = {}
    for mi, row in table.items():
        refs = pairs[mi]
        if refs["source_reference"]["path"] == refs["candidate"]["path"]:
            raise ValueError("Source-fallback material is forbidden")
        ref = refs["source_reference" if arm == "source" else "candidate"]
        if arm == "candidate" and ref["scene_pack_sha256"] != config["actual_scene_pack"]["sha256"]:
            raise ValueError("Candidate native pack lineage mismatch")
        if row["actual_native_input_file_SHA"] != ref["file_sha256"] or row["actual_native_input_native_shape"] != ref["shape"] or not row["actual_TX_exact_native_float0"]:
            raise ValueError(f"Native M0 mismatch for material {mi}")
        t = row["actual_texture"]
        if t["actual_native_hw"] != ref["shape"][:2] or t["actual_channels"] != 10 or t["actual_mip_filter"] != "box":
            raise ValueError(f"Physical texture spec mismatch for material {mi}")
        path = t["path"]
        if path in seen:
            if seen[path] != t:
                raise ValueError("Inconsistent shared texture receipt")
        else:
            validate_stored_mips(path, t, oiio)
            seen[path] = t
    emit = {r["image"]:r for r in e["rows"]}
    for r in emit.values():
        t = r["actual_texture"]
        if Path(t["path"]).stat().st_size != t["actual_B"]:
            raise ValueError("Common original emissive cache changed")
    return geo, pair, table, emit, shader, {"actual_unique_physical_TX_checked":len(seen),
        "actual_all_2D_axis_mip_chains_complete":True,
        "actual_mask_cutoff_rule":"1-LESS_THAN(alpha,cutoff), glTF >= boundary"}
