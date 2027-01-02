"""Standalone source-free, zero-PyTorch paid runtime decoder for OEG_SC_VRP_BUNDLE_V1.

Protocol: 6e9438e05a73a523641bfad9993f38d21d2cfe62 (docs/research/20270102-k2-coupled-variable-rate-physical-field.md)
Bundled inside OEG_SC_VRP_BUNDLE_V1/code/sc_vrp_decode.py.
Supports O(1) bounded 288x288 -> 272x272 macroblock evaluation, arbitrary <=288 bbox queries,
and resumable <=180s OEG_CAPACITY_NATIVE_M0_V1 export for independent v6 3D optical evaluation.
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
import sys
import time
from typing import Any

import numpy as np

PROTOCOL = "6e9438e05a73a523641bfad9993f38d21d2cfe62"
SCHEMA = "OEG_SC_VRP_BUNDLE_V1"
NATIVE_SCHEMA = "OEG_CAPACITY_NATIVE_M0_V1"
NATIVE_VARIANT = "sc-vrp-fp16-coupled-adaln-v1"
GIB = 2**30


def _sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _ref(path: Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": _sha256_file(path), "bytes": path.stat().st_size}


def _load_sibling_numpy_module(code_dir: Path):
    target = (code_dir / "sc_vrp_numpy.py").resolve()
    if not target.is_file():
        raise ValueError(f"Missing paid sc_vrp_numpy.py inside {code_dir}")
    spec = importlib.util.spec_from_file_location("paid_sc_vrp_numpy", target)
    if spec is None or spec.loader is None:
        raise ValueError("Unable to load paid_sc_vrp_numpy")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _json_write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


class Decoder:
    """Source-free bounded local decoder reading ONLY from a paid OEG_SC_VRP_BUNDLE_V1 directory."""

    def __init__(self, manifest_or_dir: Path | str, *, expected_manifest_sha256: str | None = None, verify_files: bool = True):
        if "torch" in sys.modules:
            # Note: mother qualification process may import torch before instantiating Decoder for numeric check,
            # whereas isolated subprocess enforces zero torch via import hook. We never import torch here.
            pass
        p = Path(manifest_or_dir).resolve()
        self.manifest_path = (p / "manifest.json") if p.is_dir() else p
        self.root = self.manifest_path.parent.resolve()
        if not self.manifest_path.is_file():
            raise ValueError(f"Missing paid bundle manifest: {self.manifest_path}")
        raw_manifest = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        if expected_manifest_sha256 is not None and self.manifest_sha256 != expected_manifest_sha256:
            raise ValueError(f"Manifest SHA256 mismatch: {self.manifest_sha256} != {expected_manifest_sha256}")

        self.manifest = json.loads(raw_manifest.decode("utf-8"))
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported bundle schema: {self.manifest.get('schema')}")
        if self.manifest.get("manifest_bytes") != len(raw_manifest):
            raise ValueError("Bundle manifest_bytes mismatch")

        total_bytes = len(raw_manifest)
        for rel, meta in self.manifest["files"].items():
            fpath = (self.root / rel).resolve()
            if Path(rel).is_absolute() or not fpath.is_relative_to(self.root) or not fpath.is_file():
                raise ValueError(f"Invalid or missing bundle file: {rel}")
            size = fpath.stat().st_size
            if size != int(meta["bytes"]):
                raise ValueError(f"Bundle file byte mismatch on {rel}: {size} != {meta['bytes']}")
            if verify_files and _sha256_file(fpath) != meta["sha256"]:
                raise ValueError(f"Bundle file SHA256 mismatch on {rel}")
            total_bytes += size
        if total_bytes != int(self.manifest["actual_paid_bytes"]):
            raise ValueError("Bundle actual_paid_bytes differs from sum of paid files")
        self.actual_paid_bytes = total_bytes

        decoder_rel = self.manifest["decoder"]
        code_dir = (self.root / decoder_rel).resolve().parent
        self.math = _load_sibling_numpy_module(code_dir)

        spec_path = (self.root / self.manifest["shared_decoder_spec"]).resolve()
        weights_path = (self.root / self.manifest["shared_decoder_weights"]).resolve()
        self.shared_weights_bytes = spec_path.stat().st_size + weights_path.stat().st_size
        self.weights = self.math.load_shared_decoder_fp16(spec_path, weights_path)

        zdict_rel = self.manifest.get("zstd_dict")
        if zdict_rel is not None:
            if zdict_rel not in self.manifest["files"]:
                raise ValueError(f"Unpaid zstd_dict in manifest: {zdict_rel}")
            self.zstd_dict_bytes = (self.root / zdict_rel).resolve().read_bytes()
            self.shared_weights_bytes += len(self.zstd_dict_bytes)
        else:
            self.zstd_dict_bytes = None

        self.materials: dict[int, dict[str, Any]] = {}
        self._readers: dict[int, Any] = {}
        for row in self.manifest["materials"]:
            mi = int(row["material"])
            if mi in self.materials:
                raise ValueError(f"Duplicate material {mi} in bundle")
            if row["chunks_file"] not in self.manifest["files"]:
                raise ValueError(f"Unpaid chunks_file for material {mi}")
            self.materials[mi] = row
        self.last_read: dict[str, Any] = {}

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()

    def _reader(self, material: int):
        mi = int(material)
        if mi not in self.materials:
            raise ValueError(f"Unknown material {mi} in paid SC-VRP bundle")
        if mi not in self._readers:
            cpath = (self.root / self.materials[mi]["chunks_file"]).resolve()
            if self.zstd_dict_bytes is not None:
                self._readers[mi] = self.math.MaterialChunkReader(cpath, zstd_dict_bytes=self.zstd_dict_bytes)
            else:
                self._readers[mi] = self.math.MaterialChunkReader(cpath)
        return self._readers[mi]

    def aligned_window(self, material: int, x0: int, y0: int, width: int = 272, height: int = 272) -> np.ndarray:
        """Evaluate exact 4-px-aligned window (default 272x272 from 288x288 latent support)."""
        if width <= 0 or height <= 0 or width > 288 or height > 288 or width % 4 != 0 or height % 4 != 0:
            raise ValueError(f"aligned_window requires 4-px-aligned 4..288 size, got {(width, height)}")
        if x0 % 4 != 0 or y0 % 4 != 0:
            raise ValueError(f"aligned_window origin {(x0, y0)} must align to 4 native pixels")
        reader = self._reader(material)
        hdr = reader.header
        feat22, receipt = reader.gather_latent_window(x0, y0, width, height)
        if bool(np.asarray(hdr["const_mask9"], dtype=bool).all()):
            pcg12 = np.zeros((12, height + 8, width + 8), dtype=np.float32)
        else:
            pcg12 = self.math.evaluate_rotated_pcg_window(
                hdr["native_shape"][:2], x0 - 4, y0 - 4, width + 8, height + 8, hdr["pcg_seeds_u32"]
            )
        out = self.math.forward_window_numpy(self.weights, feat22, pcg12, hdr)
        if getattr(reader, "has_exact_alpha_mask", False) and getattr(reader, "last_alpha_window", None) is not None:
            out[..., 8] = reader.last_alpha_window
        self.last_read = {
            "material": int(material),
            "origin_xy": [int(x0), int(y0)],
            "size_wh": [int(width), int(height)],
            "shared_decoder_bytes": self.shared_weights_bytes,
            **receipt,
        }
        return out

    def canonical(self, material: int, tx: int, ty: int) -> np.ndarray:
        """Evaluate canonical 128x128 tile (tx, ty) for parity & -B -I isolation checks."""
        return self.aligned_window(int(material), int(tx) * 128, int(ty) * 128, 128, 128)

    def bbox(self, material: int, x0: int, y0: int, width: int, height: int) -> np.ndarray:
        """Evaluate arbitrary native bounding box (1 <= width, height <= 288) with 0-ULP alignment parity."""
        mi = int(material)
        if mi not in self.materials:
            raise ValueError(f"Unknown material {mi}")
        w_req, h_req = int(width), int(height)
        if not (1 <= w_req <= 288 and 1 <= h_req <= 288):
            raise ValueError(f"Bounded bbox query must be within 1..288, got {(w_req, h_req)}")
        ax0 = (int(x0) // 4) * 4
        ay0 = (int(y0) // 4) * 4
        ax1 = ((int(x0) + w_req + 3) // 4) * 4
        ay1 = ((int(y0) + h_req + 3) // 4) * 4
        aw, ah = ax1 - ax0, ay1 - ay0
        # Split into at most 2x2 aligned <=272 sub-windows so aligned_window bound is respected
        canvas = np.empty((ah, aw, 9), dtype=np.float32)
        total_chunks = set()
        payload_b = 0
        dir_b = 0
        for sy in range(0, ah, 256):
            sh = min(256, ah - sy)
            for sx in range(0, aw, 256):
                sw = min(256, aw - sx)
                canvas[sy:sy + sh, sx:sx + sw] = self.aligned_window(mi, ax0 + sx, ay0 + sy, sw, sh)
                for cxy in self.last_read["chunk_coords"]:
                    total_chunks.add(tuple(cxy))
                payload_b += int(self.last_read["chunk_payload_bytes"])
                dir_b = int(self.last_read["directory_bytes"])
        dx, dy = int(x0) - ax0, int(y0) - ay0
        self.last_read = {
            "material": mi,
            "bbox": [int(x0), int(y0), w_req, h_req],
            "unique_chunks_touched": len(total_chunks),
            "directory_bytes": dir_b,
            "payload_bytes": payload_b,
        }
        return np.ascontiguousarray(canvas[dy:dy + h_req, dx:dx + w_req])


def export_native(
    bundle_dir: Path | str,
    output_dir: Path | str,
    *,
    expected_manifest_sha256: str | None = None,
    materials: list[int] | None = None,
    max_seconds: float = 180.0,
    resume: bool = False,
) -> dict[str, Any]:
    """Export source-free native M0 .npy files and OEG_CAPACITY_NATIVE_M0_V1 receipt."""
    if not (0.0 < float(max_seconds) <= 180.0):
        raise ValueError(f"max_seconds must be in (0, 180], got {max_seconds}")
    started = time.monotonic()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 40 * GIB:
        raise RuntimeError("Free disk space below 40 GiB reserve")

    dec = Decoder(bundle_dir, expected_manifest_sha256=expected_manifest_sha256, verify_files=not resume)
    try:
        wanted = sorted(dec.materials) if not materials else [int(m) for m in materials]
        for mi in wanted:
            if mi not in dec.materials:
                raise ValueError(f"Requested material {mi} not in paid bundle")

        receipt_path = out / "native_receipt.json"
        completed_rows: dict[int, dict[str, Any]] = {}
        if resume and receipt_path.is_file():
            prev = json.loads(receipt_path.read_bytes().decode("utf-8"))
            if prev.get("packet", {}).get("sha256") != dec.manifest_sha256:
                raise ValueError("Resume manifest SHA256 mismatch")
            for r in prev.get("materials", []):
                npy_p = Path(r["path"])
                if npy_p.is_file() and _sha256_file(npy_p) == r["sha256"]:
                    completed_rows[int(r["material"])] = r

        paused = False
        for mi in wanted:
            if mi in completed_rows:
                continue
            if time.monotonic() - started > max_seconds - 5.0:
                paused = True
                break
            meta = dec.materials[mi]
            h, w, c = meta["native_shape"]
            arr = np.empty((h, w, c), dtype=np.float32)
            for y0 in range(0, h, 256):
                if time.monotonic() - started > max_seconds - 1.5:
                    paused = True
                    break
                sh = min(256, h - y0)
                for x0 in range(0, w, 256):
                    sw = min(256, w - x0)
                    arr[y0:y0 + sh, x0:x0 + sw] = dec.aligned_window(mi, x0, y0, sw, sh)
            if paused:
                break
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite decoded native tensor for material {mi}")
            npy_path = out / f"mat_{mi:03d}.npy"
            tmp_npy = out / f"mat_{mi:03d}.partial.npy"
            np.save(tmp_npy, arr)
            tmp_npy.replace(npy_path)
            completed_rows[mi] = {
                "material": mi,
                "owner": int(meta["owner"]),
                "native_shape": list(meta["native_shape"]),
                "path": str(npy_path.resolve()),
                "sha256": _sha256_file(npy_path),
                "bytes": npy_path.stat().st_size,
            }

        status = "PAUSED" if (paused or len(completed_rows) < len(wanted)) else "COMPLETE"
        decoder_file = (dec.root / dec.manifest["decoder"]).resolve()
        receipt = {
            "schema": NATIVE_SCHEMA,
            "variant": NATIVE_VARIANT,
            "packet": {
                "kind": "directory_bundle",
                "path": str(dec.manifest_path),
                "sha256": dec.manifest_sha256,
                "bytes": dec.manifest_path.stat().st_size,
                "paid_bundle_bytes": dec.actual_paid_bytes,
            },
            "paid_bundle_bytes": dec.actual_paid_bytes,
            "actual_paid_bytes": dec.actual_paid_bytes,
            "cohort_logical_texels": int(dec.manifest["cohort_logical_texels"]),
            "cohort_bpp": float(dec.manifest["cohort_bpp"]),
            "complete_cohort": bool(dec.manifest.get("complete_cohort", False)),
            "full_Bistro_encoded": bool(dec.manifest.get("full_Bistro_encoded", False)),
            "decoder": {
                "path": str(decoder_file),
                "bytes": decoder_file.stat().st_size,
                "role": "paid_runtime_code",
                "sha256": _sha256_file(decoder_file),
            },
            "requested_materials": wanted,
            "bundle_material_count": len(dec.materials),
            "complete_bundle_native": len(completed_rows) == len(dec.materials),
            "materials": [completed_rows[m] for m in sorted(completed_rows)],
            "status": status,
            "scope": "Paid SC-VRP FP16 coupled AdaLN/micro-height source-free native M0 signedGL XY float9; evaluated independently by evaluation.py",
        }
        _json_write_atomic(receipt_path, receipt)
        return {"status": status, "materials": len(completed_rows), "receipt": str(receipt_path)}
    finally:
        dec.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", type=str, default=None)
    parser.add_argument("--material", type=int, nargs="*", default=None)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    res = export_native(
        args.bundle,
        args.output,
        expected_manifest_sha256=args.expected_manifest_sha256,
        materials=args.material,
        max_seconds=args.max_seconds,
        resume=args.resume,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
