"""Source-free NumPy reference for paid direct-G and coarse-only bundles.

Use python -B to keep frozen bundle directories immutable. The embedded coarse
reader is accepted only at its already qualified exact source SHA. No Torch,
training cache, checkpoint, source texture or observer input is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import types

import numpy as np
import zstandard as zstd

COARSE_READER_SHA = "a8b5e2579834d92984a507aa8253793047167239d6c0b2b6208d83276997bfe7"
STABLE_NOISE_SHA = "f4b884e52e0f2ea14422ecba7ce62939eff77e0226dfb4884245bf60f29edaf7"
DIRECT = "DIRECT_G_NATIVE9_V1"
CONTROL = "COARSE9_BILINEAR_CONTROL_V1"
FEATURE_ORDER = ["style64", "octave_seed_nearest_bilinear48", "octave_seed_dNativeXY48", "context81", "cell_phase2"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


RUNNING_SOURCE_SHA = sha(__file__)


def read(path):
    return json.loads(Path(path).read_bytes())


def write_atomic(path, value):
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * 2**attempt)


def state_shapes():
    result = {"mlp.first_conv.layer.weight": (128, 243, 1, 1), "mlp.first_conv.layer.bias": (128,)}
    for index in range(4):
        result[f"mlp.res_blocks.{index}.layer.weight"] = (128, 128, 1, 1)
        result[f"mlp.res_blocks.{index}.layer.bias"] = (128,)
    result.update({"mlp.last_conv.layer.weight": (9, 128, 1, 1), "mlp.last_conv.layer.bias": (9,)})
    return result


def safe_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or Path(relative).is_absolute():
        raise ValueError("Bundle path escapes its declared root")
    return path


def _coarse_reader(path):
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) != 12 or prefix[:8] != b"OEGGDS01":
            raise ValueError("Invalid paid coarse prefix")
        size, = struct.unpack("<I", prefix[8:])
        if not 0 < size <= 32 * 1024 ** 2:
            raise ValueError("Paid coarse directory outside bound")
        encoded = stream.read(size)
        if len(encoded) != size:
            raise ValueError("Truncated paid coarse directory")
        header = json.loads(encoded)
        item = header["entries"][header["reader_entry"]]
        if item["raw_bytes"] > 2 * 1024 ** 2:
            raise ValueError("Embedded reader outside source bound")
        stream.seek(12 + size + item["offset"])
        raw = zstd.ZstdDecompressor(max_window_size=2048).decompress(
            stream.read(item["length"]), max_output_size=item["raw_bytes"])
    if hashlib.sha256(raw).hexdigest() != COARSE_READER_SHA or item["sha256"] != COARSE_READER_SHA:
        raise ValueError("Only the qualified frozen coarse reader may execute")
    module = types.ModuleType("_qualified_paid_coarse_reader")
    module.__file__ = str(path.parent / "code/_embedded_coarse_reader.py")
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module.CoarseReader(path), 12 + size + item["length"]


def project_unorm(values):
    values = np.clip(values, np.float32(0), np.float32(1)).astype(np.float32)
    xy = np.float32(2) * values[:, 3:5] - np.float32(1)
    length = np.sqrt(np.sum(xy * xy, axis=1, keepdims=True, dtype=np.float32))
    xy /= np.maximum(np.float32(1), length)
    result = values.copy()
    result[:, 3:5] = xy * np.float32(.5) + np.float32(.5)
    return result


class Decoder:
    def __init__(self, bundle, expected_manifest_sha256=None, verify_files=True):
        self.root = Path(bundle).resolve()
        self.manifest_path = self.root / "manifest.json"
        if expected_manifest_sha256 is not None and sha(self.manifest_path) != expected_manifest_sha256:
            raise ValueError("Frozen G bundle manifest SHA mismatch")
        self.manifest = read(self.manifest_path)
        m = self.manifest
        if m.get("schema") != "OEG_DIRECT_G_BUNDLE_V1" or m.get("variant") not in {DIRECT, CONTROL}:
            raise ValueError("Unsupported paid G/control bundle")
        if m["files"][m["decoder"]]["sha256"] != RUNNING_SOURCE_SHA:
            raise ValueError("Running decoder differs from its actual paid source")
        if m["manifest_bytes"] != self.manifest_path.stat().st_size:
            raise ValueError("Manifest self-byte count differs")
        actual_paths = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        if actual_paths != set(m["files"]) | {"manifest.json"}:
            raise ValueError("Unlisted or missing file in frozen paid bundle, use python -B")
        self.integrity_scan_B = 0
        for relative, item in m["files"].items():
            path = safe_file(self.root, relative)
            if path.stat().st_size != item["bytes"]:
                raise ValueError("Paid file size mismatch")
            if verify_files:
                if sha(path) != item["sha256"]:
                    raise ValueError("Paid file SHA mismatch")
                self.integrity_scan_B += item["bytes"]
        self.total_B = self.manifest_path.stat().st_size + sum(x["bytes"] for x in m["files"].values())
        if self.total_B != m["actual_paid_bytes"]:
            raise ValueError("Paid bundle bytes do not reconcile")
        self.coarse, self.coarse_bootstrap_B = _coarse_reader(safe_file(self.root, m["coarse_packet"]))
        expected_materials = [{**r, "source_sha256": r["source_sha"]} for r in self.coarse.header["materials"]]
        for r in expected_materials:
            del r["source_sha"]
        if m["materials"] != expected_materials:
            raise ValueError("Bundle optical/material metadata differs from actual paid coarse directory")
        self.materials = self.coarse.materials
        self.nonconstant = sorted(o for o, item in self.coarse.owners.items() if item["route"] != "CONST9")
        self.weights, self.inputs = {}, {}
        self.noise = None
        self.model_B, self.model_array_B = 0, 0
        if m["variant"] == DIRECT:
            if m.get("feature_order") != FEATURE_ORDER or m.get("shared_model_instances") != 1:
                raise ValueError("Unsupported G input order or shared scope")
            self._model(safe_file(self.root, m["model"]))
            noise_path = safe_file(self.root, m["noise"])
            if sha(noise_path) != STABLE_NOISE_SHA:
                raise ValueError("Only the qualified stable-noise source may execute")
            spec = importlib.util.spec_from_file_location("_paid_stable_noise", noise_path)
            self.noise = importlib.util.module_from_spec(spec)
            prior = sys.dont_write_bytecode
            try:
                sys.dont_write_bytecode = True
                spec.loader.exec_module(self.noise)
            finally:
                sys.dont_write_bytecode = prior
            self.noise.verify_upstream()
        elif m.get("model") is not None:
            raise ValueError("Coarse-only control must not depend on a G model")
        self.last_read = {}

    def _model(self, path):
        if path.stat().st_size > 4 * 1024 ** 2:
            raise ValueError("Unexpectedly large common model archive")
        self.model_B = path.stat().st_size
        shapes = state_shapes()
        allowed = set(shapes) | {f"owner/{owner}/{key}" for owner in self.nonconstant for key in ("style", "matrices", "seeds")}
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != allowed:
                raise ValueError("Unexpected/missing neural weights or owner inputs")
            for key, shape in shapes.items():
                value = archive[key]
                if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid shared tensor {key}")
                self.weights[key] = value.copy()
            for owner in self.nonconstant:
                style, matrices, seeds = [archive[f"owner/{owner}/{key}"] for key in ("style", "matrices", "seeds")]
                if style.dtype != np.float32 or style.shape != (64,) or not np.isfinite(style).all():
                    raise ValueError("Invalid paid style input")
                if matrices.dtype != np.int16 or matrices.shape != (8, 2, 2) or seeds.dtype != np.uint32 or seeds.shape != (8, 3):
                    raise ValueError("Invalid paid matrix/seed input")
                b = matrices.astype(np.int64)
                if np.any(np.abs(b).sum(2) > 128) or np.any(b[:,0,0]*b[:,1,1]-b[:,0,1]*b[:,1,0] == 0):
                    raise ValueError("Paid matrices outside fixed stable-noise domain")
                self.inputs[owner] = {"style": style.copy(), "matrices": matrices.copy(), "seeds": seeds.copy()}
        self.model_array_B = sum(x.nbytes for x in self.weights.values()) + sum(
            x.nbytes for item in self.inputs.values() for x in item.values())

    def close(self):
        self.coarse.close()

    def features(self, owner, native_shape, xy, context, phase):
        height, width, _ = native_shape
        xy = xy % [width, height]
        item = self.inputs[owner]
        noise = np.empty((len(xy), 8, 3, 4), np.float32)
        for octave in range(8):
            config = np.array([[width, height, octave, 0, *item["matrices"][octave].reshape(-1).tolist()]], np.int32)
            for seed_index in range(3):
                words = self.noise.evaluate_numpy(self.noise.pack_queries(xy, int(item["seeds"][octave, seed_index])), config)
                noise[:, octave, seed_index] = words[:, [6, 7, 4, 5]].copy().view(np.float32)
        return np.concatenate([np.broadcast_to(item["style"], (len(xy), 64)),
                               noise[:, :, :, :2].reshape(len(xy), 48),
                               noise[:, :, :, 2:].reshape(len(xy), 48), context, phase], axis=1)

    def _head(self, features):
        value = features
        prefixes = ["mlp.first_conv.layer"] + [f"mlp.res_blocks.{i}.layer" for i in range(4)] + ["mlp.last_conv.layer"]
        for index, prefix in enumerate(prefixes):
            weight = self.weights[prefix + ".weight"].reshape(-1, value.shape[1])
            value = np.einsum("ni,oi->no", value, weight, optimize=False) + self.weights[prefix + ".bias"]
            if index < 5:
                np.maximum(value, np.float32(0), out=value)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite G arithmetic")
        return value

    def points(self, material, xy, native=True):
        xy = np.asarray(xy)
        if xy.dtype.kind not in "iu" or xy.ndim != 2 or xy.shape[1] != 2 or not 1 <= len(xy) <= 262144:
            raise ValueError("Expected bounded native integer point requests")
        if xy.dtype.kind == "u" and np.any(xy > np.iinfo(np.int64).max):
            raise ValueError("Global coordinates outside i64 domain")
        xy = xy.astype(np.int64, copy=False)
        item = self.materials[int(material)]
        owner = item["owner"]
        constant = self.coarse.owners[owner]["route"] == "CONST9"
        result = np.empty((len(xy), 9), np.float32)
        loaded = {}
        raw_entries = {}
        original_entry = self.coarse.entry

        def cached_entry(key):
            if key not in raw_entries:
                raw_entries[key] = original_entry(key)
            return raw_entries[key]

        self.coarse.entry = cached_entry
        try:
            for start in range(0, len(xy), 2048):
                positions = xy[start:start + 2048]
                condition = self.coarse.query(material, positions)
                loaded.update({k: self.coarse.header["entries"][k] for k in condition["read_receipt"]["entry_names"]})
                value = condition["base9"]
                if self.manifest["variant"] == DIRECT and not constant:
                    features = self.features(owner, item["native_shape"], positions, condition["context81"], condition["cell_phase"])
                    value = value + self._head(features)
                value = project_unorm(value)
                if native:
                    value[:, 3:5] = value[:, 3:5] * np.float32(2) - np.float32(1)
                result[start:start + len(value)] = value
        finally:
            self.coarse.entry = original_entry
        files = self.manifest["files"]
        code_B = sum(v["bytes"] for k, v in files.items() if v["role"] == "runtime_code_or_license")
        code_key = self.coarse.header["reader_entry"]
        local_B = sum(v["length"] for v in loaded.values())
        self.last_read = {"coarse_entry_names": list(loaded), "coarse_local_compressed_B": local_B,
                          "coarse_local_decoded_B": sum(v["raw_bytes"] for v in loaded.values()),
                          "model_archive_B": self.model_B, "model_array_resident_B": self.model_array_B,
                          "bundle_manifest_B": self.manifest["manifest_bytes"],
                          "coarse_bootstrap_B": self.coarse_bootstrap_B,
                          "cold_total_B": self.manifest["manifest_bytes"] + code_B + self.model_B + self.coarse_bootstrap_B
                          + self.coarse.prefix_B + self.coarse.header["entries"][code_key]["length"] + local_B,
                          "bundle_integrity_scan_B": self.integrity_scan_B,
                          "scope": "Actual unique coarse reads with intra-request cache. cold_total additionally budgets all paid code/license files, full model and both reference bootstrap parses; whole-file verification scan is separate."}
        return result

    def page(self, material, x, y, side=288, native=True):
        if not 1 <= side <= 288:
            raise ValueError("Page side outside288 reference domain")
        yy, xx = np.mgrid[y:y + side, x:x + side]
        result = self.points(material, np.stack([xx.ravel(), yy.ravel()], axis=1), native)
        if len(self.last_read["coarse_entry_names"]) > 9:
            raise ValueError("288 request exceeded coarse tile bound")
        return result.reshape(side, side, 9)


def export_native(bundle, output, expected_manifest_sha256=None, materials=None, max_seconds=900, resume=False):
    output = Path(output).resolve()
    bundle = Path(bundle).resolve()
    artifacts = next((p for p in bundle.parents if p.name == "artifacts"), None)
    if artifacts is None or not output.is_relative_to(artifacts):
        raise ValueError("Native research output must stay in the bundle workspace artifacts")
    relative = output.relative_to(artifacts)
    if not relative.parts or relative.parts[0] not in {"tmp_probes", "gate_reports", "scene_paks"}:
        raise ValueError("Native output outside permitted research artifacts")
    output.mkdir(parents=True, exist_ok=True)
    decoder = Decoder(bundle, expected_manifest_sha256)
    selected = sorted(decoder.materials) if materials is None else sorted(set(materials))
    if not selected or any(material not in decoder.materials for material in selected):
        raise ValueError("Unknown or empty native material selection")
    packet = {"kind": "directory_bundle", "path": str(decoder.manifest_path), "sha256": sha(decoder.manifest_path),
              "bytes": decoder.manifest["manifest_bytes"], "paid_bundle_bytes": decoder.total_B}
    receipt_path = output / "native_receipt.json"
    receipt = {"schema": "OEG_CAPACITY_NATIVE_M0_V1", "variant": decoder.manifest["variant"], "packet": packet,
               "paid_bundle_bytes": decoder.total_B, "actual_paid_bytes": decoder.total_B,
               "decoder": {"path": str(safe_file(decoder.root, decoder.manifest["decoder"])),
                           **decoder.manifest["files"][decoder.manifest["decoder"]]},
               "requested_materials": selected, "bundle_material_count": len(decoder.materials),
               "complete_bundle_native": False,
               "materials": [], "status": "IN_PROGRESS", "scope": "Paid-only native M0 signed-GL-XY float9 research, no visual/product claim"}
    if receipt_path.exists():
        old = read(receipt_path)
        if not resume or old["packet"] != packet:
            raise ValueError("Native resume identity mismatch")
        receipt["materials"] = old["materials"]
        for row in receipt["materials"]:
            path = Path(row["path"]).resolve()
            if not path.is_relative_to(output) or sha(path) != row["sha256"]:
                raise ValueError("Existing native output changed or escaped its owner directory")
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if value.dtype != np.float32 or list(value.shape) != row["native_shape"]:
                raise ValueError("Existing native output dtype/shape mismatch")
            del value
    done = {r["material"] for r in receipt["materials"]}
    deadline = time.monotonic() + min(900, max_seconds)
    try:
        for material in selected:
            if material in done:
                continue
            if time.monotonic() >= deadline:
                break
            height, width, _ = decoder.materials[material]["native_shape"]
            target = output / f"mat_{material:03d}.npy"
            partial = output / f"mat_{material:03d}.partial.npy"
            progress_path = output / f"mat_{material:03d}.progress.json"
            progress = {"packet": packet, "material": material, "next_row": 0}
            if target.exists():
                raise FileExistsError("Preserve unreceipted final native material")
            if partial.exists():
                if not resume or not progress_path.exists():
                    raise ValueError("Existing partial native requires its bound resume record")
                progress = read(progress_path)
                if progress["packet"] != packet or progress["material"] != material:
                    raise ValueError("Partial native identity mismatch")
                values = np.lib.format.open_memmap(partial, mode="r+")
                if values.dtype != np.float32 or values.shape != (height, width, 9) or not 0 <= progress["next_row"] <= height:
                    raise ValueError("Partial native extent or row checkpoint mismatch")
            else:
                if shutil.disk_usage(output).free - height * width * 9 * 4 < 40 * 1024 ** 3:
                    raise RuntimeError("Native export would cross40GiB disk reserve")
                values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(height, width, 9))
                write_atomic(progress_path, progress)
            paused = False
            for top in range(progress["next_row"], height, 16):
                if time.monotonic() >= deadline:
                    paused = True
                    break
                yy, xx = np.mgrid[top:min(height, top+16), :width]
                values[top:top+16] = decoder.points(material, np.stack([xx.ravel(), yy.ravel()], axis=1)).reshape(-1, width, 9)
                values.flush()
                progress["next_row"] = min(height, top + 16)
                write_atomic(progress_path, progress)
            values.flush()
            del values
            if paused:
                break
            partial.replace(target)
            receipt["materials"].append({"material": material, "path": str(target), "sha256": sha(target),
                                          "native_shape": [height, width, 9], "dtype": "float32",
                                          "format": "canonical RGB sRGB, signed GL XY, AO rough metal Aux"})
            write_atomic(receipt_path, receipt)
        receipt["status"] = "COMPLETE" if {r["material"] for r in receipt["materials"]} == set(selected) else "PAUSED"
        receipt["complete_bundle_native"] = {r["material"] for r in receipt["materials"]} == set(decoder.materials)
        write_atomic(receipt_path, receipt)
    finally:
        decoder.close()
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--material", type=int, nargs="*")
    parser.add_argument("--max-seconds", type=float, default=900)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    export_native(args.bundle, args.output, materials=args.material, max_seconds=args.max_seconds, resume=args.resume)
