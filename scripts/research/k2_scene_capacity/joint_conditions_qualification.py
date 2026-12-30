"""Root10 source parity and independently paid-only reader qualification."""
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

import joint_conditions


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def qualify(manifest_path, source_manifest, output, source_owners=(10, 215)):
    from g_dataset import NativeCacheReader, reference, rss_bytes
    import joint_source

    started = time.monotonic()
    output = Path(output).resolve()
    if not output.is_relative_to(joint_conditions.ROOT / "artifacts/tmp_probes"):
        raise ValueError("Qualification output outside tmp_probes")
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(Path(source_manifest).read_bytes())
    if joint_conditions.sha(source_manifest) != joint_conditions.SOURCE_MANIFEST_SHA:
        raise ValueError("Frozen source manifest changed")
    caches = {row["owner"]: row for row in source["cache_owners"]}
    reader = joint_conditions.Reader(manifest_path)
    rows = []
    expected_hashes = {}
    source_comparisons = []
    peak_rss = rss_bytes()
    try:
        source_materials = {row["material"]: row for row in source["materials"]}
        for material, row in sorted(reader.materials.items()):
            if row != source_materials[material]:
                raise ValueError("Paid metadata differs from complete source binding")
            height, width, _ = row["native_shape"]
            xy = np.array([[0, 0], [3, 3], [4, 4], [127, 127], [128, 128],
                           [width - 1, height - 1], [-1, -1], [-width - 13, height + 129]], np.int64)
            query = reader.query(material, xy)
            wrapped = reader.query(material, xy % [width, height])
            if not np.array_equal(query["context90"], wrapped["context90"]):
                raise ValueError("Negative or wrapped context differs")
            root_hash, context_hash = digest(query["root10"]), digest(query["context90"])
            expected_hashes[material] = {"root": root_hash, "context": context_hash}
            rows.append({"material": material, "owner": row["owner"],
                         "root_sha256": root_hash, "context_sha256": context_hash,
                         "read_receipt": query["read_receipt"]})
            if row["owner"] not in source_owners:
                continue
            descriptor = caches[row["owner"]]
            roots = {}
            with closing(NativeCacheReader(descriptor["path"])) as native:
                def expected(indices):
                    rh, rw = height // 4, width // 4
                    indices = indices % [rw, rh]
                    result = []
                    for x, y in indices:
                        key = (int(x // 32), int(y // 32))
                        if key not in roots:
                            roots[key] = joint_source.root_fields(native.tile(*key)["values"])
                        result.append(roots[key][int(y % 32), int(x % 32)])
                    return np.asarray(result)
                cell = (xy % [width, height]) // 4
                true_root = expected(cell)
                true_context = np.stack([expected(cell + [dx, dy]) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1).reshape(len(xy), 90)
                if not np.array_equal(query["root10"], true_root) or not np.array_equal(query["context90"], true_context):
                    raise ValueError("Paid F32 root/context differs from original source root_fields")
                source_comparisons.append({"material": material, "owner": row["owner"],
                                           "source_cache_tiles_read": len(roots), "root_max_abs": 0., "context_max_abs": 0.})
        aliases = {}
        for row in rows:
            previous = aliases.setdefault(row["owner"], row["root_sha256"])
            if previous != row["root_sha256"]:
                raise ValueError("Exact source alias changed roots")
        pages = []
        for material in (10, 215):
            if material not in reader.materials:
                continue
            first = reader.bbox(material, 127, 127)
            second = reader.bbox(material, 383, 127)
            a = first["context90"].reshape(288, 288, 90)
            b = second["context90"].reshape(288, 288, 90)
            if not np.array_equal(a[:, -32:], b[:, :32]):
                raise ValueError("Independent288 overlap context differs")
            pages.append({"material": material, "overlap_max_abs": 0.,
                          "context_sha256": digest(first["context90"]),
                          "first_read": first["read_receipt"], "second_read": second["read_receipt"]})
        isolated_code = r'''
import sys,io,builtins,json,hashlib,importlib.util
from pathlib import Path
import numpy,zstandard
manifest=Path(sys.argv[1]).resolve();root=manifest.parent
original_import=builtins.__import__
def guard_import(name,*a,**kw):
    if name.split('.')[0] in ('torch','g_dataset','joint_source','centroid_tree','stereographic_joint'):
        raise RuntimeError('Unpaid/training module denied '+name)
    return original_import(name,*a,**kw)
builtins.__import__=guard_import
original_open=io.open;attempts=[]
def paid_only(file,*a,**kw):
    if isinstance(file,(str,Path)) and not Path(file).resolve().is_relative_to(root):
        attempts.append(str(file));raise RuntimeError('Unpaid file denied')
    return original_open(file,*a,**kw)
io.open=paid_only;builtins.open=paid_only
spec=importlib.util.spec_from_file_location('paid_joint_conditions',root/'code/joint_conditions.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=m.Reader(manifest);rows=[]
for material,row in sorted(d.materials.items()):
    h,w,_=row['native_shape']
    xy=numpy.array([[0,0],[3,3],[4,4],[127,127],[128,128],[w-1,h-1],[-1,-1],[-w-13,h+129]],'i8')
    value=d.query(material,xy)
    rows.append(dict(material=material,root=hashlib.sha256(value['root10'].tobytes()).hexdigest(),context=hashlib.sha256(value['context90'].tobytes()).hexdigest()))
print(json.dumps(dict(rows=rows,unpaid_attempts=attempts,torch_loaded='torch' in sys.modules,actual_paid_bytes=d.actual_paid_bytes)))
d.close()
'''
        process = subprocess.run([sys.executable, "-B", "-I", "-c", isolated_code, str(Path(manifest_path).resolve())],
                                 capture_output=True, text=True, check=True, timeout=180)
        isolated = json.loads(process.stdout)
        if isolated["unpaid_attempts"] or isolated["torch_loaded"] or any(
                expected_hashes[row["material"]] != {"root": row["root"], "context": row["context"]} for row in isolated["rows"]):
            raise ValueError("Isolated paid-only roots/context differ")
        peak_rss = max(peak_rss, rss_bytes())
        report = {"status": "PAID_ROOT10_SOURCE_AND_ISOLATED_READER_QUALIFIED",
                  "manifest": reference(manifest_path), "materials": len(rows), "owners": len(reader.owners),
                  "actual_paid_bytes": reader.actual_paid_bytes, "rows": rows, "source_comparisons": source_comparisons,
                  "pages": pages, "independent_paid_only": isolated, "seconds": time.monotonic() - started,
                  "sampled_peak_RSS_B": peak_rss, "code": reference(__file__),
                  "scope": "F32 root conditions and metadata qualification. No learned generation, source shape runtime access, quality, Mip or GPU claim."}
        joint_conditions.write(output / "qualification.json", report)
        return report
    finally:
        reader.close()


if __name__ == "__main__":
    work = joint_conditions.ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-source", action="store_true")
    args = parser.parse_args()
    report = qualify(args.manifest, args.source_manifest, args.output, () if args.skip_source else (10, 215))
    print(json.dumps({"status": report["status"], "seconds": report["seconds"], "materials": report["materials"]}))
