"""Source, normal-bit, wrap and paid-only normalized-root qualification."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import spatial_conditions
import joint_conditions


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def qualify(args):
    from g_dataset import NativeCacheReader, reference, rss_bytes
    from field_source_scale import physical10_cpu
    import spatial_ranges
    started = time.monotonic()
    output = args.output.resolve()
    if not output.is_relative_to(spatial_conditions.ROOT / "artifacts/tmp_probes"):
        raise ValueError("Qualification output outside owned artifacts")
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(args.source_manifest.read_bytes())
    if joint_conditions.sha(args.source_manifest) != spatial_ranges.NATIVE_SHA:
        raise ValueError("Source manifest changed")
    selected_path = spatial_conditions.ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230/field_scalar_qualification_v4/frozen_inputs.json"
    if joint_conditions.sha(selected_path) != "d90ca0c38898296758755759a23de0bb126527fa6c36424145f65f51ba9108e9":
        raise ValueError("Fixed source58 selection changed")
    selected = {row["owner"]: row for row in json.loads(selected_path.read_bytes())["selection"]}
    source_materials = {row["material"]: row for row in source["materials"]}
    expected_hashes, rows, source_rows, pages = {}, [], [], []
    reader = spatial_conditions.Reader(args.manifest, verify_files=False)
    old = joint_conditions.Reader(args.normal_conditions, verify_files=False)
    try:
        for material, row in sorted(reader.materials.items()):
            if row != source_materials[material]:
                raise ValueError("Paid normalized metadata differs from source")
            height, width, unused = row["native_shape"]
            xy = np.array([[0, 0], [3, 3], [4, 4], [127, 127], [128, 128],
                           [width - 1, height - 1], [-1, -1], [-width - 13, height + 129]], np.int64)
            value = reader.query(material, xy)
            wrapped = reader.query(material, xy % [width, height])
            reordered = reader.query(material, xy[::-1])
            if not np.array_equal(value["context90"], wrapped["context90"]) or not np.array_equal(value["root10"], reordered["root10"][::-1]):
                raise ValueError("Normalized negative/wrap/reordered queries disagree")
            receipt = value["read_receipt"]
            expected_cold = receipt["cold_owner_directory_B"] + receipt["cold_manifest_B"] + receipt["cold_runtime_code_B"] + receipt["local_compressed_B"] + reader.manifest["reader_dependency"]["bytes"] + reader.manifest["ranges_bundle_bytes"]
            if expected_cold != receipt["cold_total_B"] or receipt["actual_read_entries"] > 16:
                raise ValueError("Complete cold-read ledger/bound mismatch")
            mask, native = reader.constants(material)
            expected_hashes[material] = {"root": digest(value["root10"]), "context": digest(value["context90"]),
                                         "ranges": digest(reader.ranges(material)), "constants": digest(native), "mask": digest(mask)}
            rows.append({"material": material, "owner": row["owner"], **expected_hashes[material], "read_receipt": receipt})
        owners = sorted(reader.owners if args.source_owners is None else set(args.source_owners))
        if not set(owners).issubset(reader.owners):
            raise ValueError("Qualification owner absent from packet")
        for owner in owners:
            picked = selected[owner]
            material = next(key for key, row in reader.materials.items() if row["owner"] == owner)
            tx, ty = picked["tile_xy"]
            with closing(NativeCacheReader(picked["cache"]["path"])) as native:
                tile = native.tile(tx, ty)
            yy, xx = np.mgrid[ty * 32:(ty + 1) * 32, tx * 32:(tx + 1) * 32]
            anchors = np.column_stack((xx.ravel() * 4, yy.ravel() * 4)).astype(np.int64)
            value = reader.query(material, anchors)
            original = old.query(material, anchors)
            physical = physical10_cpu(tile["values"])[..., spatial_ranges.PHYSICAL_INDICES]
            scalar = physical.reshape(32, 4, 32, 4, 7).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 7).astype(np.float64)
            limits = reader.ranges(material).astype(np.float64)
            delta = limits[1] - limits[0]
            unit = np.divide(scalar - limits[0], delta, out=np.zeros_like(scalar), where=delta != 0)
            expected_mean = np.mean(unit, axis=1, dtype=np.float64).astype(np.float32)
            scalar_equal = bool(np.array_equal(expected_mean, value["root10"][:, 3:]))
            normal_equal = bool(np.array_equal(value["root10"][:, :3].view(np.uint32), original["root10"][:, :3].view(np.uint32)))
            if not scalar_equal or not normal_equal:
                raise ValueError("Paid normalized means or exact legacy normal bits differ")
            source_rows.append({"owner": owner, "material": material, "tile_xy": picked["tile_xy"],
                                "source_block_sha256": tile["sha256"], "valid_extent": tile["valid_extent"],
                                "normalized_means_bit_exact": scalar_equal, "legacy_normal3_bit_exact": normal_equal,
                                "root_sha256": digest(value["root10"]), "source_blocks_read": 1})
        alias_roots = {}
        for row in rows:
            expected = alias_roots.setdefault(row["owner"], row["root"])
            if expected != row["root"]:
                raise ValueError("Exact-source aliases changed roots")
        for material in (10, 215):
            if material not in reader.materials:
                continue
            first = reader.bbox(material, 127, 127)
            second = reader.bbox(material, 383, 127)
            a = first["context90"].reshape(288, 288, 90)
            b = second["context90"].reshape(288, 288, 90)
            if not np.array_equal(a[:, -32:], b[:, :32]):
                raise ValueError("Independent288 intersection differs")
            yy, xx = np.mgrid[-8:40, -8:40]
            context = reader.query(material, np.column_stack((xx.ravel() * 4, yy.ravel() * 4)).astype(np.int64))
            if context["read_receipt"]["actual_read_entries"] > 9:
                raise ValueError("Canonical48x48 context exceeds9 restarted entries")
            pages.append({"material": material, "overlap_bit_exact": True, "overlap_max_abs": 0.,
                          "first": first["read_receipt"], "second": second["read_receipt"],
                          "canonical48_read": context["read_receipt"]})
        script = r'''
import sys,json,pathlib,hashlib,builtins
import numpy,zstandard
base=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base/'ranges/runtime'));sys.path.insert(0,str(base/'code'))
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','g_dataset','joint_source','field_source_scale'):
        raise RuntimeError('Unpaid/offline import denied '+name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
attempts=[]
def audit(event,args):
    if event=='open' and isinstance(args[0],str):
        path=pathlib.Path(args[0]).resolve()
        if str(path).lower().startswith('d:'+chr(92)+'oegproc') and not path.is_relative_to(base) and '.venv' not in path.parts:
            attempts.append(str(path));raise RuntimeError('Unpaid file denied')
sys.addaudithook(audit)
import spatial_conditions
r=spatial_conditions.Reader(base/'manifest.json');rows=[]
def sha(value):return hashlib.sha256(value.tobytes()).hexdigest()
for material,row in sorted(r.materials.items()):
    h,w,_=row['native_shape']
    xy=numpy.array([[0,0],[3,3],[4,4],[127,127],[128,128],[w-1,h-1],[-1,-1],[-w-13,h+129]],numpy.int64)
    query=r.query(material,xy);mask,native=r.constants(material)
    rows.append({'material':material,'root':sha(query['root10']),'context':sha(query['context90']),'ranges':sha(r.ranges(material)),'mask':sha(mask),'constants':sha(native),'cold_total_B':query['read_receipt']['cold_total_B']})
print(json.dumps({'rows':rows,'Torch_loaded':'torch' in sys.modules,'unpaid_attempts':attempts,'actual_paid_bytes':r.actual_paid_bytes}))
r.close()
'''
        process = subprocess.run([sys.executable, "-B", "-I", "-c", script, str(reader.directory)], capture_output=True, text=True, timeout=180)
        joint_conditions.write(output / "isolated_process.json", {"returncode": process.returncode, "stdout": process.stdout,
            "stderr": process.stderr, "script_sha256": hashlib.sha256(script.encode()).hexdigest()})
        if process.returncode:
            raise RuntimeError("Paid-only normalized reader failed")
        isolated = json.loads(process.stdout)
        if isolated["Torch_loaded"] or isolated["unpaid_attempts"] or isolated["actual_paid_bytes"] != reader.actual_paid_bytes:
            raise ValueError("Independent paid-only source access/fee mismatch")
        for row in isolated["rows"]:
            if any(row[key] != expected_hashes[row["material"]][key] for key in ("root", "context", "ranges", "constants", "mask")):
                raise ValueError("Paid-only normalized data differs")
        report = {"status": "NORMALIZED_CONDITIONS_SOURCE_AND_PAID_ONLY_QUALIFIED",
                  "manifest": reference(args.manifest), "materials": len(rows), "owners": len(reader.owners),
                  "actual_paid_bytes": reader.actual_paid_bytes, "source_comparisons": source_rows,
                  "queries": rows, "pages": pages, "independent_paid_only": isolated,
                  "seconds": time.monotonic() - started, "RSS_B": rss_bytes(),
                  "code": reference(__file__),
                  "scope": "Normalized-root bytes, exact old normal3, declared source and bounded independent reads; no model, fitting or quality claim"}
        joint_conditions.write(output / "qualification.json", report)
        return report
    finally:
        reader.close()
        old.close()


def main():
    work = spatial_conditions.ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=work / "spatial_conditions_v1/bundle/manifest.json")
    parser.add_argument("--source-manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--normal-conditions", type=Path, default=work / "joint_conditions_v1/bundle/manifest.json")
    parser.add_argument("--source-owners", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = qualify(args)
    print(json.dumps({"status": result["status"], "materials": result["materials"],
                      "owners": result["owners"], "seconds": result["seconds"], "RSS_B": result["RSS_B"]}))


if __name__ == "__main__":
    main()
