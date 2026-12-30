"""CPU-only real 10/215 qualification of direct-nine-field data/control IO."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import g_dataset as data


def coarse_values(q, indices):
    height, width, _ = q.shape
    indices = indices % [width, height]
    return q[indices[:, 1], indices[:, 0]].astype(np.float32) / np.float32(65535)


def qualify(source_manifest, output):
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = data.prepare(source_manifest, output / "data", owners=[10, 215], max_seconds=900)
    if result["status"] != "READY":
        raise RuntimeError("Qualification subset preparation did not finish")
    # Lazy source/reference dependency. Reader classes themselves never import it.
    import torch
    from model import canonical_source_to_network
    torch.set_num_threads(2)
    source_rows = {r["material"]: r for r in data.read(source_manifest)["materials"]}
    cache_rows = {r["owner"]: r for r in result["cache_owners"]}
    coarse = data.CoarseReader(result["coarse_packet"]["path"], result["coarse_packet"]["sha256"])
    rows = []
    try:
        for material in (10, 215):
            source_row = source_rows[material]
            source = np.load(source_row["path"], mmap_mode="r", allow_pickle=False)
            with torch.no_grad():
                full = canonical_source_to_network(torch.from_numpy(np.array(source, copy=True))).numpy()
            expected_q = data.area_q16(full)
            cache = data.NativeCacheReader(cache_rows[material]["path"], cache_rows[material]["sha256"])
            header = data.Container(output / "data" / f"owner_{material:03d}" / "coarse.control")
            height, width, _ = source.shape
            checked_tiles = 0
            try:
                for ty in range(math.ceil(height / 128)):
                    for tx in range(math.ceil(width / 128)):
                        actual = cache.tile(tx, ty)
                        expected = np.ascontiguousarray(full[(np.arange(128) + ty * 128) % height]
                                                        [:, (np.arange(128) + tx * 128) % width], dtype="<f4")
                        if actual["values"].tobytes() != expected.tobytes():
                            raise ValueError("Blocked/full canonical cache is not byte exact")
                        digest = hashlib.sha256(expected.tobytes()).hexdigest()
                        if digest != actual["sha256"]:
                            raise ValueError("Native cache full-reference SHA differs")
                        if actual["valid_extent"] != [min(128, height - ty * 128), min(128, width - tx * 128)]:
                            raise ValueError("Wrong native cache valid extent")
                        checked_tiles += 1
                ch, cw, _ = expected_q.shape
                for tile_id, key in enumerate(header.header["tile_entries"]):
                    ty, tx = divmod(tile_id, math.ceil(cw / 64))
                    expected = np.ascontiguousarray(expected_q[(np.arange(64) + ty * 64) % ch]
                                                    [:, (np.arange(64) + tx * 64) % cw])
                    if header.entry(key) != expected.tobytes():
                        raise ValueError("Blocked area Q16 differs from complete native reference")
            finally:
                cache.close()
                header.close()
            xy = np.array([[0, 0], [-1, -1], [width - 1, height - 1], [width, height],
                           [-width - 17, 2 * height + 3], [3, 4], [4, 3], [127, 255]], np.int64)
            actual = coarse.query(material, xy)
            phase = ((xy % [width, height]) % 4 + .5).astype(np.float32) / 4
            if not np.array_equal(actual["cell_phase"], phase):
                raise ValueError("Canonical coarse-cell phase mismatch")
            cell = (xy % [width, height]) // 4
            route = coarse.owners[material]["route"]
            if route == "CONST9":
                if not np.all(full == full[0, 0]):
                    raise ValueError("Nonconstant source was routed to CONST9")
                expected_context = np.broadcast_to(full[0, 0], (len(xy), 9, 9)).reshape(len(xy), 81)
                expected_base = np.broadcast_to(full[0, 0], (len(xy), 9))
            else:
                expected_context = np.stack([coarse_values(expected_q, cell + [dx, dy])
                                             for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1).reshape(len(xy), 81)
                lower = np.floor(phase - .5).astype(np.int64)
                frac = phase - .5 - lower.astype(np.float32)
                anchor = cell + lower
                first = coarse_values(expected_q, anchor)
                second = coarse_values(expected_q, anchor + [1, 0])
                third = coarse_values(expected_q, anchor + [0, 1])
                fourth = coarse_values(expected_q, anchor + [1, 1])
                expected_base = (first * (1 - frac[:, :1]) + second * frac[:, :1]) * (1 - frac[:, 1:])
                expected_base += (third * (1 - frac[:, :1]) + fourth * frac[:, :1]) * frac[:, 1:]
            if not np.array_equal(actual["context81"], expected_context) or not np.array_equal(actual["base9"], expected_base):
                raise ValueError("Paid coarse query differs at actual negative/wrap/native coordinates")
            first = coarse.bbox(material, -16, -16)
            read_first = first["read_receipt"]
            second = coarse.bbox(material, 240, -16)
            read_second = second["read_receipt"]
            for field, channels in (("context81", 81), ("cell_phase", 2), ("base9", 9)):
                a = first[field].reshape(288, 288, channels)[:, -32:]
                b = second[field].reshape(288, 288, channels)[:, :32]
                if not np.array_equal(a, b):
                    raise ValueError("Independent 288 requests disagree on global overlap")
            if max(read_first["actual_read_entries"], read_second["actual_read_entries"]) > 9:
                raise ValueError("Actual read directory exceeds the geometric bound")
            rows.append({"material": material, "native_shape": list(source.shape), "route": route,
                         "native_cache_tiles_all9_byte_verified": checked_tiles,
                         "all_coarse_Q16_entries_full_reference_exact": True,
                         "negative_wrap_context_phase_base_exact": True, "288_overlap_all_fields_exact": True,
                         "read_receipts": [read_first, read_second], "peak_observed_rss_B": data.guard(output)})
            del source, full, expected_q, first, second
        paid_reader = output / "paid_g_dataset.py"
        paid_reader.write_bytes(coarse.entry(coarse.header["reader_entry"]))
    finally:
        coarse.close()
    # The small NPOT area control independently sums original scalar samples.
    fixture = np.arange(7 * 13 * 9, dtype=np.float32).reshape(7, 13, 9) / np.float32(7 * 13 * 9)
    expected = np.empty((2, 4, 9), "<u2")
    for y in range(2):
        for x in range(4):
            for channel in range(9):
                total = sum(float(fixture[(4*y+dy) % 7, (4*x+dx) % 13, channel]) for dy in range(4) for dx in range(4))
                expected[y, x, channel] = math.floor(total / 16 * 65535 + .5)
    if not np.array_equal(expected, data.area_q16(fixture)):
        raise ValueError("Periodic partial-bin area/Q16 mismatch")
    isolated = r'''
import importlib.util,json,sys,builtins,io
from pathlib import Path
spec=importlib.util.spec_from_file_location('g_dataset',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
if 'torch' in sys.modules:raise RuntimeError('Reader imported Torch')
original_import=builtins.__import__
def guarded_import(name,*args,**kwargs):
    if name.split('.')[0]=='torch':raise RuntimeError('Decoder attempted Torch import')
    return original_import(name,*args,**kwargs)
builtins.__import__=guarded_import
allowed=Path(sys.argv[2]).resolve();denied=[]
original_io=io.open
def guarded_open(file,*args,**kwargs):
    if isinstance(file,(str,Path)):
        path=Path(file).resolve()
        if path.suffix=='.npy' or path.name in ('native.cache','coarse.control','source_manifest.json'):
            denied.append(str(path));raise RuntimeError('Runtime attempted offline/source read')
    return original_io(file,*args,**kwargs)
io.open=guarded_open;builtins.open=guarded_open
reader=module.CoarseReader(allowed)
r=reader.query(215,module.np.array([[-1,-1],[0,0],[4096,2048]],'i8'))
print(json.dumps(dict(torch_loaded='torch' in sys.modules,denied_attempts=denied,base9=r['base9'].tolist(),read_receipt=r['read_receipt'])))
reader.close()
'''
    independent = subprocess.run([sys.executable, "-I", "-c", isolated, str(paid_reader),
                                  result["coarse_packet"]["path"]], capture_output=True, text=True, timeout=60, check=True)
    independent_result = json.loads(independent.stdout)
    if independent_result["torch_loaded"] or independent_result["denied_attempts"]:
        raise ValueError("Independent paid reader accessed forbidden dependencies")
    if not np.array_equal(np.array(independent_result["base9"], np.float32), expected_base[[1, 0, 3]]):
        raise ValueError("Isolated source-free decoder differs from the true complete source control")
    report = {"status": "ACTUAL_CPU_REAL_SOURCE_DATA_CONTROL_QUALIFIED", "source_manifest": data.reference(source_manifest),
              "manifest": data.reference(output / "data/manifest.json"), "rows": rows,
              "independent_source_cache_torch_denial": independent_result,
              "synthetic_periodic_7x13_area_exact": True, "seconds": time.monotonic() - started,
              "coarse_packet": result["coarse_packet"], "actual_data_files_B": result["data_files_B"],
              "g_dataset": data.reference(data.__file__), "qualification_source": data.reference(__file__),
              "scope": "Actual sources10/215 only; native cache is offline input, coarse is wide-budget control. No G fitting, GPU, visual verdict or product qualification."}
    data.write(output / "qualification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = qualify(args.source_manifest, args.output)
    print(json.dumps({"status": report["status"], "seconds": report["seconds"],
                      "actual_data_files_B": report["actual_data_files_B"], "coarse_packet": report["coarse_packet"]}))
