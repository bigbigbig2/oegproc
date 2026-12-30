"""Independent paid-only NumPy shared native-leaf field native-nine decoder.

Runtime inputs are entirely inside one immutable OEG_SHARED_LEAF_FIELD_BUNDLE_V1.
Use python -B for the CLI. No training module, source cache or Torch is used.
"""
from __future__ import annotations

import argparse
import _imp
from collections import OrderedDict
from contextlib import closing
import hashlib
import importlib.util
import json
import math
import operator
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import zstandard as zstd

FEATURE_ORDER = ["style64", "octave_seed_nearest_bilinear48",
                 "octave_seed_dNativeXY48", "context90"]
STABLE_NOISE_SHA = "f4b884e52e0f2ea14422ecba7ce62939eff77e0226dfb4884245bf60f29edaf7"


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


def safe_file(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Paid file escapes its bundle")
    return path


def state_shapes():
    shapes = {"body.first_conv.layer.weight": (256, 250, 1, 1),
              "body.first_conv.layer.bias": (256,)}
    for index in range(3):
        shapes[f"body.res_blocks.{index}.layer.weight"] = (256, 256, 1, 1)
        shapes[f"body.res_blocks.{index}.layer.bias"] = (256,)
    shapes.update({"body.last_conv.layer.weight": (64, 256, 1, 1),
                   "body.last_conv.layer.bias": (64,),
                   "head.first_conv.layer.weight": (32, 160, 1, 1),
                   "head.first_conv.layer.bias": (32,),
                   "head.last_conv.layer.weight": (9, 32, 1, 1),
                   "head.last_conv.layer.bias": (9,)})
    return shapes


def normalized_materials(rows):
    result = []
    for item in rows:
        row = dict(item)
        if "source_sha" in row:
            old = row.pop("source_sha")
            if "source_sha256" in row and row["source_sha256"] != old:
                raise ValueError("Conflicting paid source identities")
            row["source_sha256"] = old
        result.append(row)
    return sorted(result, key=lambda row: row["material"])


class Decoder:
    def __init__(self, bundle, expected_manifest_sha256=None, verify_files=True):
        self.root = Path(bundle).resolve()
        self.manifest_path = self.root / "manifest.json"
        if not 0 < self.manifest_path.stat().st_size <= 32 * 2**20:
            raise ValueError("Paid manifest outside directory bound")
        if expected_manifest_sha256 is not None and sha(self.manifest_path) != expected_manifest_sha256:
            raise ValueError("Joint manifest SHA mismatch")
        self.manifest = read(self.manifest_path)
        m = self.manifest
        if m.get("schema") != "OEG_SHARED_LEAF_FIELD_BUNDLE_V1" or m.get("feature_order") != FEATURE_ORDER:
            raise ValueError("Unsupported paid joint schema or feature order")
        if (m.get("leaf_noise_order") != FEATURE_ORDER[1:3]
                or m.get("body_noise_anchor") != "global4cell_leaf0" or m.get("max_groups_per_chunk") != 256):
            raise ValueError("Unsupported native-noise order or body anchor")
        if (m.get("shared_model_instances") != 1 or m.get("shared_parameters") != 283529
                or m.get("cohort_logical_texels") != 411045888 or m.get("full_Bistro_encoded") is not False):
            raise ValueError("Paid shared-model scope differs from frozen cohort")
        self.files = m["files"]
        actual_paths = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        if actual_paths != set(self.files) | {"manifest.json"}:
            raise ValueError("Unlisted or missing paid file; use python -B")
        self.integrity_scan_B = self.manifest_path.stat().st_size
        for relative, item in self.files.items():
            path = safe_file(self.root, relative)
            if path.stat().st_size != item["bytes"]:
                raise ValueError("Paid file size mismatch")
            if verify_files:
                if sha(path) != item["sha256"]:
                    raise ValueError("Paid file SHA mismatch")
                self.integrity_scan_B += item["bytes"]
        self.total_B = self.manifest_path.stat().st_size + sum(item["bytes"] for item in self.files.values())
        if self.total_B != m["actual_paid_bytes"] or m["manifest_bytes"] != self.manifest_path.stat().st_size:
            raise ValueError("Paid actual byte ledger mismatch")
        if abs(float(m["cohort_bpp"]) - self.total_B * 8 / m["cohort_logical_texels"]) > 1e-12:
            raise ValueError("Cohort bpp does not reconcile with actual bytes")
        if self.files[m["decoder"]]["sha256"] != RUNNING_SOURCE_SHA:
            raise ValueError("Executing decoder differs from paid source")
        self.scalar = self._module("scalar")
        sentinel = object()
        _imp.acquire_lock()
        previous = sys.modules.get("field_scalar", sentinel)
        try:
            sys.modules["field_scalar"] = self.scalar
            self.math = self._module("math")
        finally:
            if previous is sentinel:
                sys.modules.pop("field_scalar", None)
            else:
                sys.modules["field_scalar"] = previous
            _imp.release_lock()
        if self.math.calibrate is not self.scalar.calibrate:
            raise ValueError("Paid math did not bind its verified scalar implementation")
        self.noise = self._module("noise", STABLE_NOISE_SHA)
        self.noise.verify_upstream()
        conditions_module = self._module("root_reader")
        constants_module = self._module("constant_reader")
        self.conditions = conditions_module.Reader(safe_file(self.root, m["conditions_manifest"]), verify_files=False)
        try:
            self._conditions_binding()
            parsed = constants_module.parse_packet(safe_file(self.root, m["constant_packet"]))
            self.constants = {}
            for row in parsed["owners"]:
                mask = np.zeros(9, dtype=bool)
                values = np.zeros(9, dtype=np.float32)
                for field in row["fields"]:
                    mask[field["channel"]] = True
                    values[field["channel"]] = field["value"]
                self.constants[row["owner"]] = (mask, values)
            if set(self.constants) != set(self.conditions.owners):
                raise ValueError("Constant owner directory differs from paid conditions")
            self.nonconstant = sorted(owner for owner, row in self.conditions.owners.items() if row["route"] != "CONST10")
            for owner, row in self.conditions.owners.items():
                if row["route"] == "CONST10" and not self.constants[owner][0].all():
                    raise ValueError("Constant root owner lacks all nine paid native constants")
            self._model(safe_file(self.root, m["model"]))
        except BaseException:
            self.conditions.close()
            raise
        self.last_read = {}

    def _module(self, key, required_sha=None):
        relative = self.manifest[key]
        path = safe_file(self.root, relative)
        item = self.files[relative]
        actual = sha(path)
        if actual != item["sha256"] or (required_sha is not None and actual != required_sha):
            raise ValueError("Unqualified or changed paid runtime source " + key)
        spec = importlib.util.spec_from_file_location("_paid_shared_leaf_" + key, path)
        module = importlib.util.module_from_spec(spec)
        prior = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = prior
        return module

    def _conditions_binding(self):
        rows = normalized_materials(self.conditions.materials.values())
        if rows != normalized_materials(self.manifest["materials"]):
            raise ValueError("Joint materials differ from actual paid conditions")
        self.materials = {row["material"]: row for row in rows}
        if len(rows) != 60 or len(self.materials) != 60 or len(self.conditions.owners) != 58:
            raise ValueError("Expected complete60/58 research cohort")
        if sum(row["native_shape"][0] * row["native_shape"][1] for row in rows) != 411045888:
            raise ValueError("Paid native extents differ from cohort denominator")
        directory = self.conditions.manifest_path.parent
        self.owner_files = set()
        for relative, item in self.conditions.manifest["files"].items():
            path = safe_file(directory, relative)
            name = path.relative_to(self.root).as_posix()
            if name not in self.files or any(self.files[name][key] != item[key] for key in ("sha256", "bytes")):
                raise ValueError("Inner conditions fee/identity differs from outer paid files")
        for row in self.conditions.owners.values():
            self.owner_files.add(safe_file(directory, row["file"]).relative_to(self.root).as_posix())

    def _model(self, path):
        if path.stat().st_size > 4 * 2**20:
            raise ValueError("Shared model archive exceeds frozen bound")
        shapes = state_shapes()
        allowed = set(shapes) | {f"owner/{owner}/{key}" for owner in self.nonconstant for key in ("style", "matrices", "seeds")}
        self.weights, self.inputs = {}, {}
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != allowed:
                raise ValueError("Unexpected/missing joint tensors or private neural weights")
            for key, shape in shapes.items():
                value = archive[key]
                if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Invalid shared joint tensor " + key)
                self.weights[key] = value.copy()
            for owner in self.nonconstant:
                style, matrices, seeds = [archive[f"owner/{owner}/{key}"] for key in ("style", "matrices", "seeds")]
                if style.dtype != np.float32 or style.shape != (64,) or not np.isfinite(style).all():
                    raise ValueError("Invalid paid style input")
                if matrices.dtype != np.int16 or matrices.shape != (8, 2, 2) or seeds.dtype != np.uint32 or seeds.shape != (8, 3):
                    raise ValueError("Invalid paid noise matrix/seed input")
                b = matrices.astype(np.int64)
                if np.any(np.abs(b).sum(2) > 128) or np.any(b[:, 0, 0] * b[:, 1, 1] - b[:, 0, 1] * b[:, 1, 0] == 0):
                    raise ValueError("Paid noise matrices outside qualified domain")
                self.inputs[owner] = {"style": style.copy(), "matrices": matrices.copy(), "seeds": seeds.copy()}
        prefixes = {"body": ["body.first_conv.layer"] + [f"body.res_blocks.{index}.layer" for index in range(3)] + ["body.last_conv.layer"],
                    "head": ["head.first_conv.layer", "head.last_conv.layer"]}
        self.layers = {name: [(self.weights[prefix + ".weight"][:, :, 0, 0], self.weights[prefix + ".bias"]) for prefix in names]
                       for name, names in prefixes.items()}
        self.model_B = path.stat().st_size
        self.model_array_B = sum(value.nbytes for value in self.weights.values()) + sum(value.nbytes for row in self.inputs.values() for value in row.values())

    def close(self):
        self.conditions.close()

    def features(self, owner, native_shape, anchors, context90):
        """Return group250 features and all sixteen shared native96 noises.

        Complete global4x4 atoms are expanded before any leaf is gathered.
        The body noise is exactly leaf0, with no leaf-phase or slot input.
        """
        height, width, _ = native_shape
        anchors = np.asarray(anchors, dtype=np.int64) % [width, height]
        if not 1 <= len(anchors) <= 256 or np.any(anchors % 4):
            raise ValueError("Expected1..256 globally anchored4x4 groups")
        item = self.inputs[owner]
        yy, xx = np.mgrid[:4, :4]
        offsets = np.stack((xx.ravel(), yy.ravel()), axis=1)
        native_xy = ((anchors[:, None] + offsets[None]) % [width, height]).reshape(-1, 2)
        noise = np.empty((len(native_xy), 8, 3, 4), np.float32)
        for octave in range(8):
            config = np.array([[width, height, octave, 0, *item["matrices"][octave].reshape(-1).tolist()]], np.int32)
            for seed_index in range(3):
                words = self.noise.evaluate_numpy(self.noise.pack_queries(native_xy, int(item["seeds"][octave, seed_index])), config)
                noise[:, octave, seed_index] = words[:, [6, 7, 4, 5]].copy().view(np.float32)
        raw = noise.reshape(len(anchors), 16, 8, 3, 4)
        leaf_noise = np.concatenate((raw[..., :2].reshape(len(anchors), 16, 48),
                                     raw[..., 2:].reshape(len(anchors), 16, 48)), axis=2)
        features = np.concatenate((np.broadcast_to(item["style"], (len(anchors), 64)),
                                   leaf_noise[:, 0], np.asarray(context90, dtype=np.float32)), axis=1)
        return features, leaf_noise

    def points(self, material, xy):
        xy = np.asarray(xy)
        if xy.dtype.kind not in "iu" or xy.ndim != 2 or xy.shape[1] != 2 or not 1 <= len(xy) <= 288**2:
            raise ValueError("Expected1..288 squared native integer point requests")
        if xy.dtype.kind == "u" and np.any(xy > np.iinfo(np.int64).max):
            raise ValueError("Coordinates exceed signed64 domain")
        row = self.materials[int(material)]
        owner = row["owner"]
        height, width, _ = row["native_shape"]
        wrapped = xy.astype(np.int64, copy=False) % [width, height]
        mask, values = self.constants[owner]
        constant = self.conditions.owners[owner]["route"] == "CONST10"
        entries = {}
        container = None
        query_count = 0
        if constant:
            result = np.broadcast_to(values, (len(xy), 9)).copy()
        else:
            cells, inverse = np.unique(wrapped // 4, axis=0, return_inverse=True)
            leaves = np.empty((len(cells), 16, 9), np.float32)
            container = self.conditions.container(owner)
            original_entry = container.entry
            raw_entries = {}

            def cached_entry(key):
                if key not in raw_entries:
                    raw_entries[key] = original_entry(key)
                return raw_entries[key]

            container.entry = cached_entry
            try:
                # A32x32 root tile plus its one-root context has at most9
                # entries. This also handles arbitrarily scattered points.
                tiles = cells // 32
                for tile in np.unique(tiles, axis=0):
                    selected = np.flatnonzero(np.all(tiles == tile, axis=1))
                    for start in range(0, len(selected), 256):
                        ids = selected[start:start + 256]
                        anchors = cells[ids] * 4
                        condition = self.conditions.query(material, anchors)
                        query_count += 1
                        features, leaf_noise = self.features(owner, row["native_shape"], anchors, condition["context90"])
                        raw, _ = self.math.forward_head(self.layers, features, leaf_noise)
                        network, _ = self.math.decode_head(raw, condition["root10"], mask, values)
                        native = self.math.network_to_native(network)
                        native[..., mask] = values[mask]
                        if not np.isfinite(native).all():
                            raise ValueError("Nonfinite paid joint reconstruction")
                        leaves[ids] = native
                entries = {key: container.header["entries"][key] for key in raw_entries}
            finally:
                container.entry = original_entry
            local = wrapped % 4
            result = leaves[inverse, local[:, 0] + 4 * local[:, 1]]
        bulk = self.owner_files | {self.manifest[key] for key in ("model", "constant_packet", "conditions_manifest")}
        code_B = sum(item["bytes"] for name, item in self.files.items() if name not in bulk)
        local_B = sum(item["length"] for item in entries.values())
        prefix_B = 0 if container is None else container.prefix_B
        self.last_read = {"root_entry_names": sorted(entries), "root_actual_entries": len(entries),
                          "root_local_compressed_B": local_B, "root_local_decoded_B": sum(item["raw_bytes"] for item in entries.values()),
                          "root_query_invocations": query_count, "max_groups_per_chunk": 256, "body_noise_anchor": "global4cell_leaf0", "model_archive_B": self.model_B,
                          "model_array_resident_B": self.model_array_B, "constant_packet_B": self.files[self.manifest["constant_packet"]]["bytes"],
                          "bundle_manifest_B": self.manifest["manifest_bytes"], "conditions_manifest_B": self.conditions.manifest_B,
                          "cold_owner_directory_B": prefix_B, "runtime_code_license_B": code_B,
                          "cold_total_B": self.manifest["manifest_bytes"] + self.conditions.manifest_B + code_B + self.model_B
                          + self.files[self.manifest["constant_packet"]]["bytes"] + prefix_B + local_B,
                          "bundle_integrity_scan_B": self.integrity_scan_B, "constant_native_bypass": constant,
                          "scope": "Unique actual root entries cached within this request; full paid shared model/constants/code cold cost. Whole-file admission integrity scan is separate."}
        return np.ascontiguousarray(result, dtype=np.float32)

    def bbox(self, material, x, y, width=288, height=288):
        x, y, width, height = map(operator.index, (x, y, width, height))
        limits = np.iinfo(np.int64)
        if not 1 <= width <= 288 or not 1 <= height <= 288:
            raise ValueError("Native bbox exceeds288 bound")
        if min(x, y) < limits.min or x + width - 1 > limits.max or y + height - 1 > limits.max:
            raise ValueError("Native bbox coordinates exceed signed64")
        ys = np.arange(height, dtype=np.int64) + np.int64(y)
        xs = np.arange(width, dtype=np.int64) + np.int64(x)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        result = self.points(material, np.stack((xx.ravel(), yy.ravel()), axis=1))
        if self.last_read["root_actual_entries"] > 16:
            raise ValueError("Native288 bbox exceeded16 independent root entries")
        return result.reshape(height, width, 9)


def export_native(bundle, output, expected_manifest_sha256=None, materials=None, max_seconds=1800, resume=False):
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
    receipt = {"schema": "OEG_CAPACITY_NATIVE_M0_V1", "variant": "SHARED_LEAF_FIELD_NATIVE9_V1", "packet": packet,
               "paid_bundle_bytes": decoder.total_B, "actual_paid_bytes": decoder.total_B,
               "cohort_logical_texels": decoder.manifest["cohort_logical_texels"],
               "cohort_bpp": decoder.manifest["cohort_bpp"], "full_Bistro_encoded": False,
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
    deadline = time.monotonic() + min(1800, max_seconds)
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
            for top in range(progress["next_row"], height, 128):
                rows = min(128, height - top)
                for left in range(0, width, 256):
                    if time.monotonic() >= deadline:
                        paused = True
                        break
                    columns = min(256, width - left)
                    values[top:top + rows, left:left + columns] = decoder.bbox(material, left, top, columns, rows)
                if paused:
                    break
                values.flush()
                progress["next_row"] = min(height, top + rows)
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
    parser.add_argument("--max-seconds", type=float, default=1800)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    export_native(args.bundle, args.output, expected_manifest_sha256=args.expected_manifest_sha256, materials=args.material, max_seconds=args.max_seconds, resume=args.resume)
