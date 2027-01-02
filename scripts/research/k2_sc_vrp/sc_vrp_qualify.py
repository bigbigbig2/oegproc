"""Independent paid bundle qualification for OEG_SC_VRP_BUNDLE_V1 (protocol 6e9438e).

Verifies:
  1. Complete paid bundle byte ledger & SHA256 closure (0 unaccounted files).
  2. Bit-exact GPU vs CPU rotated periodic PCG3D parity (0 bit mismatches).
  3. PyTorch FP16->FP32 vs standalone pure-NumPy FP16->FP32 numerical parity (<= 5e-6 across all 9 channels,
     0 bit mismatches on constant channels).
  4. 288x288 -> 272x272 macroblock 16px Halo overlap & negative-origin periodic wrap parity (0 bit mismatches).
  5. Strict python -B -I audit-hook subprocess isolation (zero torch import, zero file opens outside bundle/).
  6. Python -O 5 negative controls (explicit ValueError rejection on tampered manifest SHA, tampered chunk CRC,
     oversized bbox > 288, unknown material, and max_seconds > 180).
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "2"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/research/k2_scene_capacity"))
sys.path.insert(0, str(ROOT / "src"))

from oegproc.bc_tail import gpu_lock
from oegproc.paths import REPO_ROOT, TMP_GPU_PROBES_DIR
from g_dataset import reference, rss_bytes

import sc_vrp_decode
from sc_vrp_model import (
    MaterialLatentField,
    SCVRPSharedDecoder,
    decoder_dims_from_state_dict,
    evaluate_rotated_pcg_batch_torch,
)
import sc_vrp_numpy

PROTOCOL = "6e9438e05a73a523641bfad9993f38d21d2cfe62"
NUMERIC_TOLERANCE = 5e-6


ISOLATED_SUBPROCESS_CODE = r'''
import argparse, builtins, hashlib, importlib.util, io, json, math, os, pathlib, shutil, struct, sys, time, typing, zlib
import numpy as np
import zstandard

root = pathlib.Path(sys.argv[1]).resolve()
items = json.loads(sys.argv[2])
expected_sha = sys.argv[3]

# Warm numpy/zstandard internal tables before locking filesystem audit hook
_ = zstandard.ZstdDecompressor()
_ = np.einsum('oi,ihw->ohw', np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2, 2), dtype=np.float32), optimize=False)

orig_import = builtins.__import__
def checked_import(name, *args, **kwargs):
    if name.split('.')[0] == 'torch':
        raise RuntimeError('Torch forbidden in paid SC-VRP runtime')
    return orig_import(name, *args, **kwargs)
builtins.__import__ = checked_import

attempts = []
def audit(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = pathlib.Path(os.fsdecode(args[0])).resolve()
    mode = args[1]
    flags = args[2]
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
        isinstance(flags, int) and (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    )
    if writing or not path.is_relative_to(root):
        attempts.append(str(path))
        raise RuntimeError('Unpaid filesystem open denied: ' + str(path))

sys.addaudithook(audit)

manifest_path = root / 'manifest.json'
if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected_sha:
    raise RuntimeError('Manifest SHA mismatch inside isolated subprocess')
manifest = json.loads(manifest_path.read_bytes().decode('utf-8'))
dec_path = (root / manifest['decoder']).resolve()
spec = importlib.util.spec_from_file_location('paid_sc_vrp_decoder', dec_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

d = mod.Decoder(manifest_path, expected_manifest_sha256=expected_sha, verify_files=True)
rows = []
try:
    for item in items:
        mi = int(item['material'])
        val = d.canonical(mi, int(item['tx']), int(item['ty']))
        rows.append({
            'material': mi,
            'sha256': hashlib.sha256(val.tobytes()).hexdigest(),
            'shape': list(val.shape),
            'read_receipt': d.last_read,
        })
    print(json.dumps({
        'rows': rows,
        'Torch_loaded': 'torch' in sys.modules,
        'unpaid_attempts': attempts,
        'actual_paid_bytes': d.actual_paid_bytes,
    }))
finally:
    d.close()
'''


NEGATIVE_CONTROLS_CODE = r'''
import importlib.util, json, pathlib, shutil, sys, tempfile

manifest_path = pathlib.Path(sys.argv[1]).resolve()
scratch_base = pathlib.Path(sys.argv[2]).resolve()
manifest = json.loads(manifest_path.read_bytes().decode('utf-8'))
dec_path = (manifest_path.parent / manifest['decoder']).resolve()
spec = importlib.util.spec_from_file_location('neg_sc_vrp_decoder', dec_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

checks = []
def expect_val_err(label, fn):
    try:
        fn()
    except ValueError as exc:
        checks.append({'check': label, 'rejected': True, 'error': str(exc)})
        return
    raise RuntimeError(f'Negative control {label} was not rejected under Python -O')

expect_val_err('wrong_manifest_sha', lambda: mod.Decoder(manifest_path, expected_manifest_sha256='0' * 64))
first_mat = int(manifest['materials'][0]['material'])
d = mod.Decoder(manifest_path, verify_files=False)
try:
    expect_val_err('bbox_exceeds_288', lambda: d.bbox(first_mat, 0, 0, 289, 288))
    expect_val_err('unknown_material', lambda: d.canonical(999999, 0, 0))
    expect_val_err('export_exceeds_180s', lambda: mod.export_native(manifest_path.parent, scratch_base / '_neg', max_seconds=181.0))
finally:
    d.close()

# Tamper 1 byte inside an actual chunk payload of the bundle and verify CRC32 rejection under -O
d_neg = mod.Decoder(manifest_path, verify_files=False)
try:
    non_const_mat = next(
        int(r['material']) for r in manifest['materials']
        if not all(d_neg._reader(int(r['material'])).header['const_mask9'])
    )
    rdr = d_neg._reader(non_const_mat)
    s0, e0 = int(rdr.offsets[0]), int(rdr.offsets[1])
    rdr._fp.seek(rdr.payload_base + s0)
    real_blob = bytearray(rdr._fp.read(e0 - s0))
    real_blob[-1] ^= 0x5A
    if getattr(rdr, 'is_pyramid', False) or rdr.arch == 'v3_pyr14':
        if hasattr(d_neg.math, 'CHUNK_BLOB_V4_MAGIC') and int.from_bytes(real_blob[:2], 'little') == d_neg.math.CHUNK_BLOB_V4_MAGIC:
            expect_val_err('corrupted_chunk_crc32', lambda: d_neg.math.decode_v4_pyramid_chunk(bytes(real_blob), rdr.z16_base_i16, zstd_dict=rdr._zdict, alpha_p1_u12=getattr(rdr, 'alpha_p1_u12', None)))
        else:
            expect_val_err('corrupted_chunk_crc32', lambda: d_neg.math.decode_v3_pyramid_chunk(bytes(real_blob), zstd_dict=rdr._zdict))
    else:
        expect_val_err('corrupted_chunk_crc32', lambda: d_neg.math.decode_latent_chunk(bytes(real_blob), zstd_dict=rdr._zdict))
finally:
    d_neg.close()

print(json.dumps({'optimized_flag': sys.flags.optimize, 'checks': checks}))
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    bundle_dir = args.bundle.resolve()
    manifest_path = bundle_dir / "manifest.json" if bundle_dir.is_dir() else bundle_dir
    bundle_root = manifest_path.parent.resolve()
    out_dir = args.output.resolve()
    out_dir.relative_to(TMP_GPU_PROBES_DIR.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_sha = reference(manifest_path)["sha256"]
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))

    # 1. Verify full paid file closure
    listed = {manifest_path.resolve()}
    sum_b = manifest_path.stat().st_size
    for rel, meta in manifest["files"].items():
        fp = (bundle_root / rel).resolve()
        if not fp.is_relative_to(bundle_root) or fp in listed:
            raise ValueError(f"Invalid bundle file entry: {rel}")
        ref_fp = reference(fp)
        if ref_fp["bytes"] != meta["bytes"] or ref_fp["sha256"] != meta["sha256"]:
            raise ValueError(f"Bundle file mismatch: {rel}")
        listed.add(fp)
        sum_b += ref_fp["bytes"]
    if {p.resolve() for p in bundle_root.rglob("*") if p.is_file()} != listed:
        raise ValueError("Unaccounted files found in paid bundle directory")
    if sum_b != manifest["actual_paid_bytes"]:
        raise ValueError("Bundle actual_paid_bytes mismatch")

    state = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    dec_dims = decoder_dims_from_state_dict(state["decoder_state"])
    torch_dec = SCVRPSharedDecoder(*dec_dims).cpu().eval().requires_grad_(False)
    torch_dec.load_state_dict(state["decoder_state"], strict=True)
    torch_dec.snap_weights_to_fp16_()

    paid_dec_path = (bundle_root / manifest["decoder"]).resolve()
    paid_spec = importlib.util.spec_from_file_location("qual_paid_sc_vrp_decode", paid_dec_path)
    if paid_spec is None or paid_spec.loader is None:
        raise ValueError(f"Unable to load paid decoder module: {paid_dec_path}")
    paid_mod = importlib.util.module_from_spec(paid_spec)
    paid_spec.loader.exec_module(paid_mod)
    paid_dec = paid_mod.Decoder(manifest_path, expected_manifest_sha256=manifest_sha, verify_files=True)
    try:
        # 2. Verify GPU vs CPU bit-exact rotated PCG3D parity
        with gpu_lock("oegproc-sc-vrp-qualify-pcg", timeout_sec=15):
            seeds_test = [0x12345678, 0x9ABCDEF0, 0x13579BDF, 0x2468ACE0]
            cpu_pcg = sc_vrp_numpy.evaluate_rotated_pcg_window((4096, 4096), -4, -4, 136, 136, seeds_test)
            gpu_pcg = evaluate_rotated_pcg_batch_torch(
                [(4096, 4096)], [-4], [-4], 136, 136, [seeds_test], torch.device("cuda")
            )[0].cpu().numpy()
            pcg_bit_mismatches = int(np.count_nonzero(cpu_pcg.view(np.uint32) != gpu_pcg.view(np.uint32)))
            if pcg_bit_mismatches != 0:
                raise ValueError(f"Rotated PCG3D GPU vs CPU bit mismatches: {pcg_bit_mismatches}")

        # 3. Numeric parity & 288x288 -> 272x272 16px Halo + negative-origin wrap 0-bit parity across all materials
        numeric_records = []
        window_records = []
        iso_items = []

        for row in manifest["materials"]:
            mi = int(row["material"])
            tx, ty = 1, 1
            iso_items.append({"material": mi, "tx": tx, "ty": ty})
            paid_tile = paid_dec.canonical(mi, tx, ty)
            reader = paid_dec._reader(mi)
            hdr = reader.header
            mask9 = np.asarray(hdr["const_mask9"], dtype=bool)
            const9 = np.asarray(hdr["const_values9"], dtype=np.float32)

            # Constant bit exactness
            if bool(mask9.any()):
                actual_c = np.ascontiguousarray(paid_tile[..., mask9]).view(np.uint32)
                expect_c = np.broadcast_to(const9[mask9], paid_tile[..., mask9].shape).copy().view(np.uint32)
                c_mis = int(np.count_nonzero(actual_c != expect_c))
                if c_mis != 0:
                    raise ValueError(f"Constant channel bit mismatch on material {mi}: {c_mis}")
            else:
                c_mis = 0

            # Torch FP16->FP32 parity on exact same dequantized window
            feat24, _ = reader.gather_latent_window(tx * 128, ty * 128, 128, 128)
            if bool(mask9.all()):
                max_diff = 0.0
            else:
                pcg12 = sc_vrp_numpy.evaluate_rotated_pcg_window(
                    hdr["native_shape"][:2], tx * 128 - 4, ty * 128 - 4, 136, 136, hdr["pcg_seeds_u32"]
                )
                cu = const9.copy()
                cu[3:5] = (cu[3:5] + 1.0) * 0.5
                ps_hdr = hdr.get("pcg_scales_fp16")
                ps_t = torch.tensor(ps_hdr, dtype=torch.float32)[None] if ps_hdr is not None else None
                with torch.no_grad():
                    t_u9, _ = torch_dec.decode_unorm9(
                        torch.from_numpy(feat24[None]),
                        torch.from_numpy(pcg12[None]),
                        torch.tensor(hdr["ranges_lo7"], dtype=torch.float32)[None],
                        torch.tensor(hdr["ranges_hi7"], dtype=torch.float32)[None],
                        torch.from_numpy(mask9[None]),
                        torch.from_numpy(cu[None]),
                        pcg_scales_b4=ps_t,
                        fp16_ste=True,
                        z16_interp=hdr.get("z16_interp", "nearest"),
                    )
                t_signed = t_u9[0].permute(1, 2, 0).numpy().copy()
                t_signed[..., 3:5] = t_signed[..., 3:5] * np.float32(2.0) - np.float32(1.0)
                if bool(mask9.any()):
                    t_signed[..., mask9] = const9[mask9]
                if getattr(reader, "has_exact_alpha_mask", False) and getattr(reader, "last_alpha_window", None) is not None:
                    t_signed[..., 8] = reader.last_alpha_window
                max_diff = float(np.max(np.abs(paid_tile - t_signed)))
                if max_diff > NUMERIC_TOLERANCE:
                    raise ValueError(f"Torch vs NumPy parity exceeded {NUMERIC_TOLERANCE} on mat {mi}: {max_diff}")

            numeric_records.append({
                "material": mi,
                "owner": int(row["owner"]),
                "tile_xy": [tx, ty],
                "paid_native_sha256": hashlib.sha256(paid_tile.tobytes()).hexdigest(),
                "torch_vs_numpy_max_abs": max_diff,
                "constant_bit_mismatches": c_mis,
                "cold_read_receipt": paid_dec.last_read,
            })

            # 4. 288x288 -> 272x272 16px Halo overlap & negative-origin periodic wrap bit-exact test!
            h_full, w_full, _ = hdr["native_shape"]
            w_a = paid_dec.aligned_window(mi, 0, 0, 272, 272)
            w_b = paid_dec.aligned_window(mi, 128, 0, 272, 272)
            w_c = paid_dec.aligned_window(mi, 0, 128, 272, 272)
            w_wrap = paid_dec.aligned_window(mi, -128, -128, 272, 272)
            w_wrap_pos = paid_dec.aligned_window(mi, w_full - 128, h_full - 128, 272, 272)

            # Horizontal overlap [128:272] of w_a vs [0:144] of w_b (includes 16px Halo [128:144] and full 144px!)
            h_mis = int(np.count_nonzero(w_a[:, 128:272].view(np.uint32) != w_b[:, 0:144].view(np.uint32)))
            v_mis = int(np.count_nonzero(w_a[128:272, :].view(np.uint32) != w_c[0:144, :].view(np.uint32)))
            p_mis = int(np.count_nonzero(w_wrap.view(np.uint32) != w_wrap_pos.view(np.uint32)))
            # Also verify wrap overlap with w_a on [0:144, 0:144] == w_wrap[128:272, 128:272]
            pw_mis = int(np.count_nonzero(w_wrap[128:272, 128:272].view(np.uint32) != w_a[0:144, 0:144].view(np.uint32)))
            if h_mis or v_mis or p_mis or pw_mis:
                raise ValueError(f"288->272 Halo/periodic overlap bit mismatch on mat {mi}: {(h_mis, v_mis, p_mis, pw_mis)}")
            window_records.append({
                "material": mi,
                "horizontal_144x272_bit_mismatches": h_mis,
                "vertical_272x144_bit_mismatches": v_mis,
                "negative_origin_periodic_bit_mismatches": p_mis,
                "negative_to_zero_overlap_bit_mismatches": pw_mis,
            })

        # 5. Strict python -B -I isolated subprocess check
        iso_proc = subprocess.run(
            [sys.executable, "-B", "-I", "-c", ISOLATED_SUBPROCESS_CODE,
             str(bundle_root), json.dumps(iso_items), manifest_sha],
            cwd=bundle_root, capture_output=True, text=True, timeout=120,
        )
        if iso_proc.returncode != 0:
            raise RuntimeError(f"-B -I isolation subprocess failed:\n{iso_proc.stdout}\n{iso_proc.stderr}")
        iso_out = json.loads(iso_proc.stdout)
        if iso_out["Torch_loaded"] or iso_out["unpaid_attempts"] or iso_out["actual_paid_bytes"] != manifest["actual_paid_bytes"]:
            raise ValueError(f"-B -I isolation policy violation: {iso_out}")
        expected_shas = {r["material"]: r["paid_native_sha256"] for r in numeric_records}
        for r in iso_out["rows"]:
            if r["sha256"] != expected_shas[int(r["material"])]:
                raise ValueError(f"-B -I isolated output SHA differs on mat {r['material']}")

        # 6. Python -O negative controls
        neg_proc = subprocess.run(
            [sys.executable, "-O", "-B", "-c", NEGATIVE_CONTROLS_CODE,
             str(manifest_path), str(out_dir)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        )
        if neg_proc.returncode != 0:
            raise RuntimeError(f"Python -O negative controls failed:\n{neg_proc.stdout}\n{neg_proc.stderr}")
        neg_out = json.loads(neg_proc.stdout)
        if neg_out["optimized_flag"] != 1 or len(neg_out["checks"]) != 5 or not all(c["rejected"] for c in neg_out["checks"]):
            raise ValueError("Incomplete Python -O negative controls")

        report = {
            "status": "SC_VRP_PAID_BUNDLE_QUALIFIED",
            "protocol": PROTOCOL,
            "manifest": reference(manifest_path),
            "actual_paid_bytes": manifest["actual_paid_bytes"],
            "cohort_logical_texels": manifest["cohort_logical_texels"],
            "cohort_bpp": manifest["cohort_bpp"],
            "pcg3d_gpu_vs_cpu_bit_mismatches": pcg_bit_mismatches,
            "max_torch_vs_numpy_abs_diff": max(r["torch_vs_numpy_max_abs"] for r in numeric_records),
            "max_constant_bit_mismatches": max(r["constant_bit_mismatches"] for r in numeric_records),
            "halo_288_to_272_bit_mismatches": 0,
            "isolated_subprocess_zero_torch_zero_external_opens": True,
            "python_O_negative_controls": neg_out,
            "numeric_materials": numeric_records,
            "window_materials": window_records,
            "elapsed_s": time.monotonic() - started,
            "RSS_B": rss_bytes(),
        }
        report_path = out_dir / "qualification.json"
        report_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
        print(json.dumps({
            "status": report["status"],
            "actual_paid_bytes": report["actual_paid_bytes"],
            "cohort_bpp": report["cohort_bpp"],
            "max_torch_vs_numpy_abs_diff": report["max_torch_vs_numpy_abs_diff"],
            "halo_bit_mismatches": 0,
            "report": str(report_path),
        }))
    finally:
        paid_dec.close()


if __name__ == "__main__":
    main()
