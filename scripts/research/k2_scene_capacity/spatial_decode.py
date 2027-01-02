"""Independent paid-only F64 spatial capacity decoder.

Only this bundle, NumPy, SciPy BLAS and Zstandard are runtime inputs.
Every neural evaluation is one fixed canonical block, B=1. Native results
are HWC F32 with signed GL normalXY and exact paid native constants.
"""
from __future__ import annotations

import argparse
import _imp
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import operator
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
import numpy as np

SCHEMA = "OEG_SPATIAL_COMMON_BUNDLE_V1"
NATIVE_VARIANT = "spatial-dgemm-native-signed-v1"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


RUNNING_SOURCE_SHA = sha(__file__)


def read(path):
    return json.loads(Path(path).read_bytes())


def write_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())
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
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if Path(relative).is_absolute() or not target.is_relative_to(root):
        raise ValueError("Paid file escapes its bundle")
    return target


def state_shapes():
    result = {}
    for index, (inputs, outputs) in enumerate(zip((40, 330, 170, 90), (320, 160, 80, 9))):
        prefix = f"blocks.{index}."
        result[prefix + "1.weight"] = (outputs, inputs, 5, 5)
        result[prefix + "1.bias"] = (outputs,)
        if index < 3:
            for name in ("weight", "bias", "running_mean", "running_var"):
                result[prefix + "2." + name] = (outputs,)
            result[prefix + "2.num_batches_tracked"] = ()
    return result


@contextmanager
def bound_modules(modules):
    """Bind verified package dependencies, then restore all host entries."""
    sentinel = object()
    previous = {}
    _imp.acquire_lock()
    try:
        for name, module in modules.items():
            previous[name] = sys.modules.get(name, sentinel)
            sys.modules[name] = module
        yield
    finally:
        for name, value in previous.items():
            if value is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        _imp.release_lock()


class Decoder:
    def __init__(self, bundle, expected_manifest_sha256=None, verify_files=False):
        location = Path(bundle).resolve()
        self.manifest_path = location / "manifest.json" if location.is_dir() else location
        self.root = self.manifest_path.parent
        if not 0 < self.manifest_path.stat().st_size <= 2**20:
            raise ValueError("Spatial manifest exceeds bounded metadata")
        if expected_manifest_sha256 is not None and sha(self.manifest_path) != expected_manifest_sha256:
            raise ValueError("Spatial manifest SHA mismatch")
        self.manifest = read(self.manifest_path)
        m = self.manifest
        if m.get("schema") != SCHEMA or m.get("native_variant") != NATIVE_VARIANT:
            raise ValueError("Unsupported spatial capacity schema")
        if (m.get("shared_parameters") != 2001939 or m.get("shared_model_instances") != 1
                or m.get("cohort_logical_texels") != 411045888 or m.get("full_Bistro_encoded") is not False):
            raise ValueError("Spatial common-model scope changed")
        architecture = m["architecture"]
        if architecture != {"style": 20, "noise": 10, "condition_channels": 10,
                            "conv_in": [40, 330, 170, 90], "conv_out": [320, 160, 80, 9],
                            "kernel": 5, "padding": 2, "BN_eps": 1e-5,
                            "canonical_native": 128, "latent_side": 12, "canvas_side": 192, "crop": [32, 160]}:
            raise ValueError("Spatial Conv/BN alignment metadata changed")
        self.files = m["files"]
        actual = {path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()}
        if actual != set(self.files) | {"manifest.json"}:
            raise ValueError("Missing or unbilled bundle files, use python -B")
        self.integrity_scan_B = self.manifest_path.stat().st_size
        for relative, item in self.files.items():
            path = safe_file(self.root, relative)
            if path.stat().st_size != item["bytes"]:
                raise ValueError("Paid file size mismatch")
            if verify_files:
                if sha(path) != item["sha256"]:
                    raise ValueError("Paid file SHA mismatch")
                self.integrity_scan_B += item["bytes"]
        self.actual_paid_bytes = self.manifest_path.stat().st_size + sum(item["bytes"] for item in self.files.values())
        self.total_B = self.actual_paid_bytes
        if self.actual_paid_bytes != m["actual_paid_bytes"] or self.manifest_path.stat().st_size != m["manifest_bytes"]:
            raise ValueError("Spatial byte ledger mismatch")
        if abs(8 * self.total_B / 411045888 - float(m["cohort_bpp"])) > 1e-12:
            raise ValueError("Spatial cohort rate does not reconcile")
        if self.files[m["decoder"]]["sha256"] != RUNNING_SOURCE_SHA:
            raise ValueError("Executing spatial decoder differs from paid code")
        # All imports below bind verified paid files, including the lazy
        # joint_constants import inside the paid range-reader constructor.
        modules = {}
        for name, key in (("field_scalar", "scalar"), ("joint_numpy", "joint_math"),
                          ("joint_constants", "constant_reader"), ("joint_conditions", "root_base_reader"),
                          ("stable_noise", "noise")):
            modules[name] = self._module(key)
        modules["stable_noise"].verify_upstream()
        with bound_modules(modules):
            modules["field_numpy"] = self._module("field_math")
        with bound_modules(modules):
            modules["spatial_ranges"] = self._module("range_reader")
        with bound_modules(modules):
            modules["spatial_conditions"] = self._module("root_reader")
            self.math = self._module("math")
            self.conditions = modules["spatial_conditions"].Reader(safe_file(self.root, m["conditions_manifest"]), verify_files=False)
        self.range_math = modules["spatial_ranges"]
        self.noise = modules["stable_noise"]
        if self.math.pcg3d_numpy is not self.noise.pcg3d_numpy:
            raise ValueError("Spatial runtime did not bind its paid PCG operator")
        if self.range_math.field_numpy is not modules["field_numpy"]:
            raise ValueError("Spatial range arithmetic escaped its paid module binding")
        if modules["field_numpy"].calibrate is not modules["field_scalar"].calibrate:
            raise ValueError("Physical arithmetic did not bind paid scalar solver")
        try:
            self._conditions_binding()
            self.constants = {owner: self.conditions.constants(next(row["material"] for row in self.materials.values() if row["owner"] == owner))
                              for owner in self.owners}
            self.nonconstant = sorted(owner for owner, row in self.owners.items() if row["route"] != "CONST10")
            if len(self.nonconstant) != 57 or any(not self.constants[owner][0].all() for owner in set(self.owners) - set(self.nonconstant)):
                raise ValueError("Invalid full-native constant routes")
            self._model(safe_file(self.root, m["model"]))
        except BaseException:
            self.conditions.close()
            raise
        self.last_read = {}

    def _module(self, key):
        relative = self.manifest[key]
        path = safe_file(self.root, relative)
        if sha(path) != self.files[relative]["sha256"]:
            raise ValueError("Paid module source SHA mismatch " + key)
        name = "_paid_spatial_" + self.files[relative]["sha256"][:16] + "_" + key
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        prior = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = prior
        return module

    def _conditions_binding(self):
        self.materials = {int(row["material"]): row for row in self.manifest["materials"]}
        self.owners = self.conditions.owners
        if self.materials != self.conditions.materials or len(self.materials) != 60 or len(self.owners) != 58:
            raise ValueError("Spatial material bindings differ from paid conditions")
        if sum(row["native_shape"][0] * row["native_shape"][1] for row in self.materials.values()) != 411045888:
            raise ValueError("Spatial native cohort extents changed")
        for directory, manifest in ((self.conditions.directory, self.conditions.manifest),
                                    (self.conditions.range_reader.directory, self.conditions.range_reader.manifest)):
            for relative, item in manifest["files"].items():
                name = safe_file(directory, relative).relative_to(self.root).as_posix()
                if name not in self.files or any(self.files[name][key] != item[key] for key in ("sha256", "bytes")):
                    raise ValueError("Nested paid file identity differs from top ledger")
        self.owner_files = {safe_file(self.conditions.directory, row["file"]).relative_to(self.root).as_posix() for row in self.owners.values()}
        self.shared_cold_B = self.manifest["manifest_bytes"] + sum(item["bytes"] for relative, item in self.files.items() if relative not in self.owner_files)

    def _model(self, path):
        if not 0 < path.stat().st_size <= 16 * 2**20 or sha(path) != self.files[self.manifest["model"]]["sha256"]:
            raise ValueError("Spatial model archive size or SHA mismatch")
        shapes = state_shapes()
        allowed = set(shapes) | {f"owner/{owner}/{key}" for owner in self.nonconstant for key in ("style", "seeds")}
        self.weights, self.inputs = {}, {}
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != allowed:
                raise ValueError("Missing shared state or undeclared owner neural parameters")
            for name, shape in shapes.items():
                value = archive[name]
                dtype = np.int64 if name.endswith("num_batches_tracked") else np.float32
                if value.dtype != dtype or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Malformed shared Conv/BN tensor")
                if name.endswith("running_var") and np.any(value < 0):
                    raise ValueError("Negative frozen BN variance")
                self.weights[name] = value.copy()
            for owner in self.nonconstant:
                style, seeds = archive[f"owner/{owner}/style"], archive[f"owner/{owner}/seeds"]
                if style.dtype != np.float32 or style.shape != (20,) or not np.isfinite(style).all():
                    raise ValueError("Invalid ordinary style20 input")
                if seeds.dtype != np.uint32 or seeds.shape != (10,):
                    raise ValueError("Invalid paid seed10 input")
                self.inputs[owner] = {"style": style.copy(), "seeds": seeds.copy()}
        self.layers = []
        for index in range(4):
            prefix = f"blocks.{index}."
            layer = {"weight": self.weights[prefix + "1.weight"], "bias": self.weights[prefix + "1.bias"]}
            if index < 3:
                for destination, source in (("gamma", "weight"), ("beta", "bias"), ("mean", "running_mean"), ("variance", "running_var")):
                    layer[destination] = self.weights[prefix + "2." + source]
                layer["eps"] = float(self.manifest["architecture"]["BN_eps"])
            self.layers.append(layer)
        self.model_array_B = sum(value.nbytes for value in self.weights.values()) + sum(value.nbytes for item in self.inputs.values() for value in item.values())
        self.model_B = path.stat().st_size

    def close(self):
        self.conditions.close()

    def _canonical(self, material, tx, ty):
        row = self.materials[material]
        owner = row["owner"]
        mask, native = self.constants[owner]
        if owner not in self.inputs:
            return np.broadcast_to(native, (128, 128, 9)).copy()
        prepared = self.math.prepare_inputs(self.conditions, material, tx, ty, self.inputs[owner]["seeds"])
        latent = np.concatenate((np.broadcast_to(self.inputs[owner]["style"][:, None, None], (20, 12, 12)), prepared["noise"]), axis=0)
        tanh = self.math.forward(self.layers, latent, prepared["conditions"])
        network, unused = self.range_math.decode(self.math.values_to_groups(tanh), prepared["root10"], prepared["ranges"], mask, native)
        values = self.math.groups_to_chw(network).transpose(1, 2, 0).copy()
        values[..., 3:5] = values[..., 3:5] * np.float32(2) - np.float32(1)
        values[..., mask] = native[mask]
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite paid spatial reconstruction")
        return values

    @contextmanager
    def _request(self, material):
        """Request-local root caching, including repeated canonical contexts."""
        owner = self.materials[material]["owner"]
        container = None if owner not in self.inputs else self.conditions.container(owner)
        entries, calls = {}, [0]
        old_entry = None if container is None else container.entry
        def entry(key):
            calls[0] += 1
            if key not in entries:
                entries[key] = old_entry(key)
            return entries[key]
        if container is not None:
            container.entry = entry
        started = time.monotonic()
        try:
            yield
        finally:
            if container is not None:
                container.entry = old_entry
            descriptors = [] if container is None else [container.header["entries"][key] for key in entries]
            prefix = 0 if container is None else container.prefix_B
            compressed = sum(item["length"] for item in descriptors)
            self.last_read = {"material": material, "owner": owner, "canonical_batch": 1,
                              "root_actual_entries": len(entries), "root_entry_names": sorted(entries),
                              "root_entry_accesses": calls[0], "root_local_compressed_B": compressed,
                              "root_local_decoded_B": sum(item["raw_bytes"] for item in descriptors),
                              "cold_owner_directory_B": prefix, "shared_cold_B": self.shared_cold_B,
                              "cold_total_B": self.shared_cold_B + prefix + compressed,
                              "model_archive_B": self.model_B, "model_array_B": self.model_array_B,
                              "bundle_integrity_scan_B": self.integrity_scan_B, "constant_native_bypass": container is None,
                              "seconds": time.monotonic() - started,
                              "scope": "Complete paid shared model/code/submanifests/ranges/constants plus unique request root records and owner directory. Admission scan separate."}

    def canonical(self, material, tx, ty):
        material, tx, ty = map(operator.index, (material, tx, ty))
        if material not in self.materials:
            raise ValueError("Unknown spatial material")
        height, width, unused = self.materials[material]["native_shape"]
        if self.materials[material]["owner"] in self.inputs:
            tx, ty = tx % (width // 128), ty % (height // 128)
        with self._request(material):
            value = self._canonical(material, tx, ty)
        self.last_read["canonical_blocks"] = 1
        if self.last_read["root_actual_entries"] > 9:
            raise ValueError("Canonical root context exceeded nine records")
        return value

    def bbox(self, material, x, y, width=288, height=288):
        material, x, y, width, height = map(operator.index, (material, x, y, width, height))
        if material not in self.materials or not 1 <= width <= 288 or not 1 <= height <= 288:
            raise ValueError("Unknown material or bbox outside288 bound")
        native_shape = self.materials[material]["native_shape"]
        with self._request(material):
            if self.materials[material]["owner"] not in self.inputs:
                value = np.broadcast_to(self.constants[self.materials[material]["owner"]][1], (height, width, 9)).copy()
                blocks = 0
            else:
                # Canonical coordinate reduction avoids overflowing fixed
                # machine integers for a legal signed64 negative request.
                limits = np.iinfo(np.int64)
                if min(x, y) < limits.min or max(x + width - 1, y + height - 1) > limits.max:
                    raise ValueError("Native request exceeds signed64 coordinate domain")
                value, receipt = self.math.query_window(lambda tx, ty: self._canonical(material, tx, ty).transpose(2, 0, 1),
                                                         x, y, width, height, native_shape)
                value = np.ascontiguousarray(value.transpose(1, 2, 0))
                blocks = receipt["canonical_blocks"]
        self.last_read["canonical_blocks"] = blocks
        if blocks > 16 or self.last_read["root_actual_entries"] > 36:
            raise ValueError("Spatial288 request exceeded16 blocks/36 root records")
        return value

    def query_window(self, material, x, y, width=288, height=288):
        return self.bbox(material, x, y, width, height)


def export_native(bundle, output, expected_manifest_sha256=None, materials=None, max_seconds=180, resume=False):
    """Recoverable canonical-block export, with a durable row transaction."""
    output = Path(output).resolve()
    bundle = Path(bundle).resolve()
    artifacts = next((parent for parent in (bundle, *bundle.parents) if parent.name == "artifacts"), None)
    if artifacts is None or not output.is_relative_to(artifacts) or output.relative_to(artifacts).parts[0] not in {"tmp_probes", "gate_reports", "scene_paks"}:
        raise ValueError("Native export outside permitted research artifacts")
    if not 0 < max_seconds <= 180:
        raise ValueError("Native export transaction exceeds180seconds")
    output.mkdir(parents=True, exist_ok=True)
    decoder = Decoder(bundle, expected_manifest_sha256, verify_files=False)
    selected = sorted(decoder.materials) if materials is None else sorted(set(map(operator.index, materials)))
    if not selected or any(material not in decoder.materials for material in selected):
        decoder.close()
        raise ValueError("Unknown or empty native selection")
    packet = {"kind": "directory_bundle", "path": str(decoder.manifest_path), "sha256": sha(decoder.manifest_path),
              "bytes": decoder.manifest["manifest_bytes"], "paid_bundle_bytes": decoder.total_B}
    receipt_path = output / "native_receipt.json"
    receipt = {"schema": "OEG_CAPACITY_NATIVE_M0_V1", "variant": NATIVE_VARIANT, "packet": packet,
               "paid_bundle_bytes": decoder.total_B, "actual_paid_bytes": decoder.total_B,
               "cohort_logical_texels": 411045888, "cohort_bpp": decoder.manifest["cohort_bpp"],
               "full_Bistro_encoded": False, "decoder": {"path": str(safe_file(decoder.root, decoder.manifest["decoder"])),
                    **decoder.files[decoder.manifest["decoder"]]},
               "requested_materials": selected, "bundle_material_count": 60, "materials": [],
               "complete_bundle_native": False, "status": "IN_PROGRESS",
               "scope": "Paid spatial F64 reference, native M0 signedGL XY float9; no quality/rate/product claim"}
    if receipt_path.exists():
        previous = read(receipt_path)
        if not resume or previous["packet"] != packet or previous["requested_materials"] != selected:
            decoder.close()
            raise ValueError("Native export resume identity changed")
        receipt["materials"] = previous["materials"]
        for item in receipt["materials"]:
            path = Path(item["path"]).resolve()
            if not path.is_relative_to(output) or sha(path) != item["sha256"]:
                decoder.close()
                raise ValueError("Committed native export changed")
    completed = {item["material"] for item in receipt["materials"]}
    deadline = time.monotonic() + max_seconds
    try:
        for material in selected:
            if material in completed or time.monotonic() >= deadline:
                continue
            row = decoder.materials[material]
            height, width, unused = row["native_shape"]
            target = output / f"mat_{material:03d}.npy"
            partial = output / f"mat_{material:03d}.partial.npy"
            progress_path = output / f"mat_{material:03d}.progress.json"
            if target.exists():
                if not resume or not progress_path.exists():
                    raise FileExistsError("Preserve unreceipted native material")
                saved = read(progress_path)
                candidate = saved.get("final_entry")
                if (saved.get("packet") != packet or saved.get("material") != material
                        or saved.get("next_row") != height or candidate is None
                        or candidate.get("path") != str(target) or candidate.get("sha256") != sha(target)):
                    raise ValueError("Unreceipted final native lacks its durable publication record")
                value = np.load(target, mmap_mode="r", allow_pickle=False)
                if value.dtype != np.float32 or value.shape != (height, width, 9):
                    raise ValueError("Recovered native publication shape mismatch")
                del value
                receipt["materials"].append(candidate)
                write_atomic(receipt_path, receipt)
                continue
            progress = {"packet": packet, "material": material, "next_row": 0,
                        "canonical_blocks": 0, "cold_read_sum_B": 0}
            if partial.exists():
                if not resume or not progress_path.exists():
                    raise ValueError("Partial native export lacks bound resume record")
                progress = read(progress_path)
                if progress["packet"] != packet or progress["material"] != material or progress["next_row"] % 128 and progress["next_row"] != height:
                    raise ValueError("Partial native row identity changed")
                values = np.lib.format.open_memmap(partial, mode="r+")
                if values.dtype != np.float32 or values.shape != (height, width, 9) or not 0 <= progress["next_row"] <= height:
                    raise ValueError("Partial native shape or progress changed")
            else:
                if shutil.disk_usage(output).free - height * width * 36 < 40 * 2**30:
                    raise RuntimeError("Native export would cross40GiB disk reserve")
                values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(height, width, 9))
                write_atomic(progress_path, progress)
            paused = False
            for top in range(progress["next_row"], height, 128):
                if time.monotonic() >= deadline:
                    paused = True
                    break
                row_blocks, row_reads = 0, 0
                rows = min(128, height - top)
                for left in range(0, width, 128):
                    if time.monotonic() >= deadline:
                        paused = True
                        break
                    columns = min(128, width - left)
                    values[top:top + rows, left:left + columns] = decoder.canonical(material, left // 128, top // 128)[:rows, :columns]
                    row_blocks += 1
                    row_reads += decoder.last_read["cold_total_B"]
                if paused:
                    break
                values.flush()
                with partial.open("r+b") as stream:
                    os.fsync(stream.fileno())
                progress.update(next_row=min(height, top + rows),
                                canonical_blocks=progress["canonical_blocks"] + row_blocks,
                                cold_read_sum_B=progress["cold_read_sum_B"] + row_reads)
                write_atomic(progress_path, progress)
            values.flush()
            del values
            if paused:
                break
            final_entry = {"material": material, "owner": row["owner"], "source_sha": row["source_sha"],
                "source_semantics": row["source_semantics"], "path": str(target), "sha256": sha(partial),
                "native_shape": [height, width, 9], "dtype": "float32", "format": "sRGB RGB, signedGL normalXY, AO rough metal Aux",
                "canonical_blocks": progress["canonical_blocks"], "cold_read_sum_B": progress["cold_read_sum_B"]}
            progress["final_entry"] = final_entry
            write_atomic(progress_path, progress)
            partial.replace(target)
            receipt["materials"].append(final_entry)
            write_atomic(receipt_path, receipt)
        receipt["status"] = "COMPLETE" if {item["material"] for item in receipt["materials"]} == set(selected) else "PAUSED"
        receipt["complete_bundle_native"] = {item["material"] for item in receipt["materials"]} == set(decoder.materials)
        write_atomic(receipt_path, receipt)
    finally:
        decoder.close()
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--material", type=int, nargs="*")
    parser.add_argument("--max-seconds", type=float, default=180.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    result = export_native(args.bundle, args.output, args.expected_manifest_sha256, args.material, args.max_seconds, args.resume)
    print(json.dumps({"status": result["status"], "materials": len(result["materials"])}))
