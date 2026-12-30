"""Paid, independently addressed F32 joint-root10 conditions.

Reader imports are standard library, NumPy and Zstandard only. Offline prepare
loads the original cache/container writers and the frozen source conversion.
The local Container parser/entry checks faithfully retain g_dataset semantics.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import zstandard as zstd

MAGIC = b"OEGGDS01"
ROOT = Path(__file__).resolve().parents[3]
SOURCE_MANIFEST_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
SOURCE_CODE_SHA = "f28c0fe2902b41da040f1c015ec655c2c6cb82cd5085ebafeff15e4ae6965289"
PROTOCOL = "22c324321d05490cd3c426628eb28813ca9110e0"
FIELDS = ["stereo_mean_x", "stereo_mean_y", "stereo_rms", "linear_R", "linear_G",
          "linear_B", "AO", "roughness", "metallic", "Aux"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(packed(value))
    temporary.replace(path)


class Container:
    """Original bounded generator-container parser and SHA-checked entries."""
    def __init__(self, path, expected_header_sha):
        self.path = Path(path)
        self.stream = self.path.open("rb")
        prefix = self.stream.read(12)
        if len(prefix) != 12 or prefix[:8] != MAGIC:
            raise ValueError("Invalid generator container prefix")
        size, = struct.unpack("<I", prefix[8:])
        if not 0 < size <= 32 * 2**20:
            raise ValueError("Generator directory outside bound")
        header = self.stream.read(size)
        if len(header) != size or hashlib.sha256(header).hexdigest() != expected_header_sha:
            raise ValueError("Paid owner directory SHA mismatch")
        self.header = json.loads(header)
        self.prefix_B = 12 + size
        end = 0
        for item in sorted(self.header["entries"].values(), key=lambda value: value["offset"]):
            if item["offset"] != end or item["length"] <= 0 or not 0 < item["raw_bytes"] <= 2 * 2**20:
                raise ValueError("Invalid independent entry directory")
            end += item["length"]
        if end + self.prefix_B != self.path.stat().st_size:
            raise ValueError("Unaccounted or truncated owner container")
        self.decompressor = zstd.ZstdDecompressor(max_window_size=2048)

    def close(self):
        self.stream.close()

    def entry(self, key):
        item = self.header["entries"][key]
        self.stream.seek(self.prefix_B + item["offset"])
        encoded = self.stream.read(item["length"])
        raw = self.decompressor.decompress(encoded, max_output_size=item["raw_bytes"])
        if len(raw) != item["raw_bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Independent root10 entry integrity mismatch")
        return raw


def relative_file(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or Path(name).is_absolute():
        raise ValueError("Paid file reference escapes its bundle")
    return path


class Reader:
    def __init__(self, manifest, verify_files=False):
        path = Path(manifest).resolve()
        self.manifest_path = path / "manifest.json" if path.is_dir() else path
        self.directory = self.manifest_path.parent
        body = self.manifest_path.read_bytes()
        self.manifest = json.loads(body)
        self.manifest_B = len(body)
        self.integrity_scan_B = 0
        if self.manifest["format"] != "OEG_JOINT_ROOT10_BUNDLE_V1":
            raise ValueError("Unsupported paid root10 bundle")
        if self.manifest["runtime_code"]["sha256"] != sha(__file__):
            raise ValueError("Executing reader differs from paid source identity")
        total = self.manifest_B
        for name, item in self.manifest["files"].items():
            file = relative_file(self.directory, name)
            if file.stat().st_size != item["bytes"]:
                raise ValueError("Paid file size mismatch")
            if verify_files:
                if sha(file) != item["sha256"]:
                    raise ValueError("Paid file SHA mismatch")
                self.integrity_scan_B += item["bytes"]
            total += item["bytes"]
        if total != self.manifest["actual_paid_bytes"] or self.manifest_B != self.manifest["manifest_bytes"]:
            raise ValueError("Paid bundle byte ledger mismatch")
        self.actual_paid_bytes = total
        self.materials = {row["material"]: row for row in self.manifest["materials"]}
        self.owners = {row["owner"]: row for row in self.manifest["owners"]}
        if len(self.materials) != len(self.manifest["materials"]) or len(self.owners) != len(self.manifest["owners"]):
            raise ValueError("Duplicate paid binding or owner")
        self.opened = OrderedDict()
        self.last_read = {}

    def close(self):
        for reader in self.opened.values():
            reader.close()
        self.opened.clear()

    def container(self, owner):
        if owner not in self.opened:
            item = self.owners[owner]
            reader = Container(relative_file(self.directory, item["file"]), item["header_sha256"])
            if reader.header["format"] != "joint-root10-owner-v1" or reader.header["owner"] != owner:
                reader.close()
                raise ValueError("Owner container binding mismatch")
            while len(self.opened) >= 2:
                _, old = self.opened.popitem(last=False)
                old.close()
            self.opened[owner] = reader
        self.opened.move_to_end(owner)
        return self.opened[owner]

    def query(self, material, native_xy):
        xy = np.asarray(native_xy)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.dtype.kind not in "iu" or not 1 <= len(xy) <= 288**2:
            raise ValueError("Expected1..288 squared native integer x,y coordinates")
        if xy.dtype.kind == "u" and np.any(xy > np.iinfo(np.int64).max):
            raise ValueError("Native coordinates exceed signed64 range")
        row = self.materials[int(material)]
        owner = self.owners[row["owner"]]
        container = self.container(row["owner"])
        height, width, _ = row["native_shape"]
        wrapped = xy.astype(np.int64) % [width, height]
        cell = wrapped // 4
        loaded = {}

        def load(key):
            if key not in loaded:
                if len(loaded) >= 16:
                    raise ValueError("Root request exceeds16 independent entries; split scattered queries")
                loaded[key] = container.entry(key)
            return loaded[key]

        def values(indices):
            if owner["route"] == "CONST10":
                value = np.frombuffer(load("constant"), "<f4")
                if value.shape != (10,):
                    raise ValueError("Invalid paid constant root")
                return np.broadcast_to(value, (len(indices), 10)).copy()
            rh, rw = owner["root_shape"]
            indices = indices % [rw, rh]
            columns = math.ceil(rw / 32)
            ids = (indices[:, 1] // 32) * columns + indices[:, 0] // 32
            result = np.empty((len(indices), 10), np.float32)
            for tile_id in np.unique(ids):
                tx, ty = int(tile_id % columns), int(tile_id // columns)
                value = np.frombuffer(load(f"root/{ty}/{tx}"), "<f4").reshape(32, 32, 10)
                mask = ids == tile_id
                result[mask] = value[indices[mask, 1] % 32, indices[mask, 0] % 32]
            return result

        context = np.stack([values(cell + [dx, dy]) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
        entries = container.header["entries"]
        compressed = sum(entries[key]["length"] for key in loaded)
        code_B = self.manifest["runtime_code"]["bytes"]
        self.last_read = {"entry_names": list(loaded), "actual_read_entries": len(loaded),
                          "local_compressed_B": compressed, "local_decoded_B": sum(len(raw) for raw in loaded.values()),
                          "cold_owner_directory_B": container.prefix_B, "cold_manifest_B": self.manifest_B,
                          "cold_runtime_code_B": code_B,
                          "cold_total_B": container.prefix_B + self.manifest_B + code_B + compressed,
                          "mount_integrity_scan_B": self.integrity_scan_B,
                          "entry_bound": 16, "neighbor_atom_distance_native_px": 4}
        return {"root10": context[:, 4].copy(), "context90": context.reshape(len(xy), 90),
                "cell_phase": ((wrapped % 4).astype(np.float32) + .5) / 4,
                "read_receipt": dict(self.last_read)}

    def bbox(self, material, x, y, width=288, height=288):
        if not 1 <= width <= 288 or not 1 <= height <= 288:
            raise ValueError("Native bbox exceeds288 bound")
        yy, xx = np.mgrid[y:y + height, x:x + width]
        return self.query(material, np.stack((xx.ravel(), yy.ravel()), axis=1))


def owner_description(path):
    with path.open("rb") as stream:
        prefix = stream.read(12)
        size, = struct.unpack("<I", prefix[8:])
        body = stream.read(size)
    header = json.loads(body)
    return {"header_sha256": hashlib.sha256(body).hexdigest(), "prefix_B": 12 + size,
            "route": header["route"], "root_shape": header["root_shape"],
            "entry_count": len(header["entries"]),
            "compressed_payload_B": sum(item["length"] for item in header["entries"].values()),
            "raw_entry_B": sum(item["raw_bytes"] for item in header["entries"].values())}


def build_manifest(bundle, name, source, completed, identity):
    owners = []
    files = {}
    for owner, item in sorted(completed.items()):
        relative = f"owners/owner_{owner:03d}.pak"
        owners.append({"owner": owner, "file": relative, **item["container"]})
        files[relative] = {key: item["packet"][key] for key in ("sha256", "bytes")}
    code_path = bundle / "code/joint_conditions.py"
    code = {"file": "code/joint_conditions.py", "sha256": sha(code_path), "bytes": code_path.stat().st_size}
    files[code["file"]] = {key: code[key] for key in ("sha256", "bytes")}
    materials = [row for row in source["materials"] if row["owner"] in completed]
    manifest = {"format": "OEG_JOINT_ROOT10_BUNDLE_V1", "root_fields": FIELDS,
                "materials": materials, "owners": owners, "files": files, "runtime_code": code,
                "provenance": identity, "complete_cohort": len(owners) == 58 and len(materials) == 60,
                "manifest_bytes": 0, "actual_paid_bytes": 0,
                "scope": "Paid lossless source root conditions for high-capacity research; no Mip, visual or product compression claim"}
    file_bytes = sum(item["bytes"] for item in files.values())
    for _ in range(20):
        body = packed(manifest)
        if manifest["manifest_bytes"] == len(body) and manifest["actual_paid_bytes"] == len(body) + file_bytes:
            (bundle / name).write_bytes(body)
            return manifest
        manifest["manifest_bytes"] = len(body)
        manifest["actual_paid_bytes"] = len(body) + file_bytes
    raise ValueError("Manifest byte accounting did not converge")


def prepare(manifest_path, output, owners=None, seconds=600., manifest_name="manifest.json"):
    # Offline-only dependencies are absent from every paid-reader call.
    from g_dataset import NativeCacheReader, Payload, reference, rss_bytes, writer_lock
    import joint_source

    started = time.monotonic()
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/tmp_probes") or not 0 < seconds <= 600:
        raise ValueError("Prepare output or duration outside authorized bounds")
    if Path(manifest_name).name != manifest_name:
        raise ValueError("Manifest name must be a single filename")
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / "bundle"
    for directory in (bundle / "owners", bundle / "code", output / "work"):
        directory.mkdir(parents=True, exist_ok=True)
    source = json.loads(Path(manifest_path).read_bytes())
    if sha(manifest_path) != SOURCE_MANIFEST_SHA or sha(joint_source.__file__) != SOURCE_CODE_SHA:
        raise ValueError("Frozen source manifest or conversion changed")
    identity = {"source_manifest_sha256": SOURCE_MANIFEST_SHA, "joint_source_sha256": SOURCE_CODE_SHA,
                "reader_prepare_sha256": sha(__file__), "original_container_sha256": sha(Path(joint_source.__file__).with_name("g_dataset.py")),
                "protocol_commit": PROTOCOL, "root_fields": FIELDS,
                "storage": "4x4 anchors; per128 native cache tile F32 little-endian32x32x10; Zstd3"}
    identity_path = output / "prepare_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_bytes()) != identity:
        raise ValueError("Prepare code/source/config changed across resume")
    write(identity_path, identity)
    runtime = bundle / "code/joint_conditions.py"
    if runtime.exists() and sha(runtime) != sha(__file__):
        raise ValueError("Published paid runtime code changed")
    if not runtime.exists():
        shutil.copyfile(__file__, runtime)
    descriptors = {row["owner"]: row for row in source["cache_owners"]}
    requested = sorted(descriptors if owners is None else set(owners))
    if not set(requested).issubset(descriptors):
        raise ValueError("Requested owner absent from source")
    completed_path = output / "completed_owners.json"
    completed = {int(owner): item for owner, item in json.loads(completed_path.read_bytes()).items()} if completed_path.exists() else {}
    peak_rss = rss_bytes()
    segment_source_blocks = 0

    def guard():
        nonlocal peak_rss
        resident = rss_bytes()
        peak_rss = max(peak_rss, resident)
        bytes_used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if resident > 2 * 2**30 or bytes_used > 2 * 2**30 or shutil.disk_usage(output).free < 40 * 2**30:
            raise RuntimeError("Joint conditions resource guard failed")

    with writer_lock(output):
        for owner in requested:
            guard()
            if owner in completed:
                item = completed[owner]
                path = bundle / f"owners/owner_{owner:03d}.pak"
                if path.stat().st_size != item["packet"]["bytes"] or owner_description(path) != item["container"]:
                    raise ValueError("Previously published owner changed")
                continue
            if time.monotonic() - started >= seconds:
                break
            descriptor = descriptors[owner]
            height, width, _ = descriptor["native_shape"]
            if height % 4 or width % 4:
                raise ValueError("Current frozen root protocol requires dimensions divisible by4")
            cache_path = Path(descriptor["path"])
            if cache_path.stat().st_size != descriptor["bytes"]:
                raise ValueError("Native cache container size changed")
            columns, tile_rows = math.ceil(width / 128), math.ceil(height / 128)
            journal_path = output / "work" / f"owner_{owner:03d}.json"
            journal = json.loads(journal_path.read_bytes()) if journal_path.exists() else {"entries": {}, "next_tile": 0, "route": "GRID"}
            payload = Payload(output / "work" / f"owner_{owner:03d}.payload", journal["entries"])
            if journal["entries"]:
                payload.validate_committed()
            complete = False
            with closing(NativeCacheReader(cache_path)) as native:
                if native.header["source_sha"] != descriptor["source_sha"] or native.header["native_shape"] != descriptor["native_shape"]:
                    raise ValueError("Native cache source/header binding changed")
                try:
                    for tile_id in range(journal["next_tile"], columns * tile_rows):
                        if time.monotonic() - started >= seconds:
                            break
                        tx, ty = tile_id % columns, tile_id // columns
                        tile = native.tile(tx, ty)
                        roots = joint_source.root_fields(tile["values"])
                        if roots.shape != (32, 32, 10) or roots.dtype != np.dtype("<f4"):
                            raise ValueError("Unexpected frozen root conversion output")
                        constant = columns * tile_rows == 1 and np.all(tile["values"] == tile["values"][0, 0])
                        if constant:
                            if not np.all(roots == roots[0, 0]):
                                raise ValueError("Constant native source produced nonconstant roots")
                            journal["route"] = "CONST10"
                            key, raw = "constant", roots[0, 0].tobytes()
                        else:
                            key, raw = f"root/{ty}/{tx}", roots.tobytes()
                        payload.store(key, raw, valid_extent=[math.ceil(value / 4) for value in tile["valid_extent"]],
                                      source_tile_sha256=tile["sha256"])
                        entry = payload.entries[key]
                        end = payload.stream.tell()
                        payload.stream.seek(entry["offset"])
                        encoded = payload.stream.read(entry["length"])
                        decoded = zstd.ZstdDecompressor(max_window_size=2048).decompress(encoded, max_output_size=len(raw))
                        if decoded != raw:
                            raise ValueError("New root entry Zstd roundtrip differs")
                        payload.stream.seek(end)
                        journal["next_tile"] = tile_id + 1
                        segment_source_blocks += 1
                        if (tile_id + 1) % 64 == 0:
                            payload.flush()
                            journal["entries"] = payload.entries
                            write(journal_path, journal)
                            guard()
                    payload.flush()
                    journal["entries"] = payload.entries
                    write(journal_path, journal)
                    complete = journal["next_tile"] == columns * tile_rows
                    if complete:
                        target = bundle / f"owners/owner_{owner:03d}.pak"
                        packet = payload.publish(target, {"format": "joint-root10-owner-v1", "owner": owner,
                            "native_shape": descriptor["native_shape"], "source_sha": descriptor["source_sha"],
                            "root_shape": [height // 4, width // 4], "root_fields": FIELDS,
                            "route": journal["route"], "identity": identity})
                        completed[owner] = {"packet": packet, "container": owner_description(target)}
                        write(completed_path, completed)
                finally:
                    payload.close()
            if complete:
                # Only the already-published, byte-identical temporary stream
                # is regenerated on demand; no evidence references this work file.
                payload.path.unlink()
                journal_path.unlink()
            else:
                break
        manifest = build_manifest(bundle, manifest_name, source, completed, identity)
        guard()
    selected_done = set(requested).issubset(completed)
    ledger = {"status": "COMPLETE_REQUESTED" if selected_done else "RESUMABLE_SEGMENT",
              "complete_cohort": manifest["complete_cohort"], "owners": len(completed),
              "materials": len(manifest["materials"]), "manifest": reference(bundle / manifest_name),
              "actual_paid_bytes": manifest["actual_paid_bytes"], "manifest_bytes": manifest["manifest_bytes"],
              "runtime_code_B": runtime.stat().st_size,
              "owner_directory_B": sum(item["container"]["prefix_B"] for item in completed.values()),
              "compressed_root_payload_B": sum(item["container"]["compressed_payload_B"] for item in completed.values()),
              "raw_root_entry_B": sum(item["container"]["raw_entry_B"] for item in completed.values()),
              "entry_count": sum(item["container"]["entry_count"] for item in completed.values()),
              "source_blocks_this_segment": segment_source_blocks, "seconds": time.monotonic() - started,
              "sampled_peak_RSS_B": peak_rss, "remaining_requested": sorted(set(requested) - set(completed)),
              "scope": "High-capacity paid conditions only; full caches are not runtime dependencies; no quality or final rate claim"}
    write(output / ("ledger_" + manifest_name), ledger)
    return ledger


if __name__ == "__main__":
    work = ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--output", type=Path, default=work / "joint_conditions_v1")
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--seconds", type=float, default=600.)
    parser.add_argument("--manifest-name", default="manifest.json")
    args = parser.parse_args()
    try:
        result = prepare(args.source_manifest, args.output, args.owners, args.seconds, args.manifest_name)
    except BaseException as error:
        if args.output.is_dir():
            write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(error),
                  "code_sha256": sha(__file__), "policy": "Completed packets and committed partial journals remain resumable"})
        raise
    print(json.dumps(result, indent=2))
