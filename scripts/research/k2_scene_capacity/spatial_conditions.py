"""Paid normalized scalar-root conditions with exact legacy normal bits.

StageB24c4406/4dd211a. The source-free reader inherits the original joint
container, query, wrap and bbox arithmetic. Only schema binding and the full
cold ledger are extended. Source conversion and writers are offline lazy
imports. No private evaluation, model fitting or runtime source read.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import zstandard as zstd

import joint_conditions
import spatial_ranges

FORMAT = "OEG_SPATIAL_NORMALIZED_ROOT10_BUNDLE_V1"
OWNER_FORMAT = "spatial-normalized-root10-owner-v1"
PROTOCOL = "24c4406448ee4f23d32ff64807668e1c57e5bb8c"
COLD_PROTOCOL = "4dd211a"
NORMAL_MANIFEST_SHA = "433cb86faf46812419f3ab027fbb0de49c397ecbe12c8b3971b4882d37933fb4"
RANGE_MANIFEST_SHA = "5cb9b5d4be2c91c3fadfc1708adbd5e083bd8b15ab12d79f5ee5174d1e7fda91"
FIELDS = ["stereo_mean_x", "stereo_mean_y", "stereo_rms",
          "unit_R_mean", "unit_G_mean", "unit_B_mean", "unit_AO_mean",
          "unit_roughness_mean", "unit_metallic_mean", "unit_Aux_mean"]
ROOT = Path(__file__).resolve().parents[3]


class Reader(joint_conditions.Reader):
    def __init__(self, manifest, verify_files=False):
        path = Path(manifest).resolve()
        self.manifest_path = path / "manifest.json" if path.is_dir() else path
        self.directory = self.manifest_path.parent
        body = self.manifest_path.read_bytes()
        self.manifest = json.loads(body)
        self.manifest_B = len(body)
        self.integrity_scan_B = 0
        if self.manifest["format"] != FORMAT or self.manifest["root_fields"] != FIELDS:
            raise ValueError("Unsupported normalized root schema/units")
        if self.manifest["runtime_code"]["sha256"] != joint_conditions.sha(__file__):
            raise ValueError("Executing normalized reader differs from paid source")
        if self.manifest["reader_dependency"]["sha256"] != joint_conditions.sha(joint_conditions.__file__):
            raise ValueError("Executing inherited reader differs from paid dependency")
        total = len(body)
        for name, item in self.manifest["files"].items():
            file = joint_conditions.relative_file(self.directory, name)
            if file.stat().st_size != item["bytes"]:
                raise ValueError("Paid normalized root file size mismatch")
            if verify_files:
                if joint_conditions.sha(file) != item["sha256"]:
                    raise ValueError("Paid normalized root file SHA mismatch")
                self.integrity_scan_B += item["bytes"]
            total += item["bytes"]
        if total != self.manifest["actual_paid_bytes"] or len(body) != self.manifest["manifest_bytes"]:
            raise ValueError("Normalized root complete byte ledger mismatch")
        self.actual_paid_bytes = total
        self.materials = {row["material"]: row for row in self.manifest["materials"]}
        self.owners = {row["owner"]: row for row in self.manifest["owners"]}
        if len(self.materials) != len(self.manifest["materials"]) or len(self.owners) != len(self.manifest["owners"]):
            raise ValueError("Duplicate normalized owner or binding")
        self.range_reader = spatial_ranges.Reader(self.directory / self.manifest["ranges_manifest"], verify_files=False)
        if self.range_reader.actual_paid_bytes != self.manifest["ranges_bundle_bytes"]:
            raise ValueError("Paid range sub-bundle fee differs")
        for material, row in self.materials.items():
            if self.range_reader.materials[material] != row:
                raise ValueError("Normalized roots and paid ranges have different bindings")
        self.opened = OrderedDict()
        self.last_read = {}

    def container(self, owner):
        if owner not in self.opened:
            item = self.owners[owner]
            reader = joint_conditions.Container(joint_conditions.relative_file(self.directory, item["file"]), item["header_sha256"])
            header = reader.header
            if header["format"] != OWNER_FORMAT or header["owner"] != owner or header["root_fields"] != FIELDS:
                reader.close()
                raise ValueError("Normalized owner container binding changed")
            while len(self.opened) >= 2:
                unused, old = self.opened.popitem(last=False)
                old.close()
            self.opened[owner] = reader
        self.opened.move_to_end(owner)
        return self.opened[owner]

    def query(self, material, native_xy):
        result = super().query(material, native_xy)
        receipt = result["read_receipt"]
        dependency = self.manifest["reader_dependency"]["bytes"]
        ranges_B = self.range_reader.actual_paid_bytes
        base = receipt["cold_total_B"]
        receipt.update(cold_root_reader_subtotal_B=base, cold_dependency_code_B=dependency,
                       cold_ranges_bundle_B=ranges_B,
                       cold_range_payload_B=self.range_reader.manifest["range_payload_B"],
                       cold_native_constants_payload_B=self.range_reader.manifest["constant_payload_B"],
                       cold_total_B=base + dependency + ranges_B,
                       cold_scope="Owner directory, local restarted entries, root manifest, both reader programs and complete paid range/constants sub-bundle; mount scan separate")
        self.last_read = dict(receipt)
        return result

    def ranges(self, material):
        return self.range_reader.ranges(material)

    def constants(self, material):
        return self.range_reader.constants(material)


def source_scalar_means(tile, bounds):
    """Offline source F32 physical -> u F64 -> area mean -> F32."""
    from field_source_scale import physical10_cpu
    physical = physical10_cpu(tile)
    height, width = physical.shape[:2]
    scalar = physical[..., spatial_ranges.PHYSICAL_INDICES]
    groups = scalar.reshape(height // 4, 4, width // 4, 4, 7).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 7)
    mu, unit = spatial_ranges.normalized_means(groups, bounds)
    if not np.isfinite(mu).all() or np.any((mu < 0) | (mu > 1)):
        raise ValueError("Source normalized means escaped [0,1]")
    if np.any(mu[:, bounds[0] == bounds[1]] != 0):
        raise ValueError("Constant physical range did not yield exact zero mean")
    delta = bounds[1].astype(np.float64) - bounds[0]
    rounded_physical = groups.mean(axis=1, dtype=np.float64).astype(np.float32)
    old = np.divide(rounded_physical.astype(np.float64) - bounds[0], delta,
                    out=np.zeros_like(mu, dtype=np.float64), where=delta != 0)
    stats = {"unit_mean_min7": mu.min(axis=0).tolist(), "unit_mean_max7": mu.max(axis=0).tolist(),
             "old_rounded_physical_mean_inverse_error7": np.max(np.abs(old - mu), axis=0).tolist()}
    return mu.reshape(height // 4, width // 4, 7), stats


def build_manifest(bundle, source, completed, identity):
    owners = []
    files = {}
    for owner, row in sorted(completed.items()):
        relative = f"owners/owner_{owner:03d}.pak"
        owners.append({"owner": owner, "file": relative, **row["container"]})
        files[relative] = {key: row["packet"][key] for key in ("sha256", "bytes")}
    for path in sorted((bundle / "ranges").rglob("*")):
        if path.is_file():
            files[path.relative_to(bundle).as_posix()] = spatial_ranges.file_reference(path)
    code = {"file": "code/spatial_conditions.py", **spatial_ranges.file_reference(bundle / "code/spatial_conditions.py")}
    dependency = {"file": "code/joint_conditions.py", **spatial_ranges.file_reference(bundle / "code/joint_conditions.py")}
    for item in (code, dependency):
        files[item["file"]] = {key: item[key] for key in ("bytes", "sha256")}
    range_manifest = json.loads((bundle / "ranges/manifest.json").read_bytes())
    materials = [row for row in source["materials"] if row["owner"] in completed]
    manifest = {"format": FORMAT, "root_fields": FIELDS, "materials": materials, "owners": owners,
                "files": files, "runtime_code": code, "reader_dependency": dependency,
                "ranges_manifest": "ranges/manifest.json", "ranges_bundle_bytes": range_manifest["actual_paid_bytes"],
                "provenance": identity, "complete_cohort": len(owners) == 58 and len(materials) == 60,
                "manifest_bytes": 0, "actual_paid_bytes": 0,
                "scope": "Paid source normalized conditions, exact legacy normal bits; wide-capacity research only"}
    file_bytes = sum(row["bytes"] for row in files.values())
    for unused in range(20):
        body = joint_conditions.packed(manifest)
        if manifest["manifest_bytes"] == len(body) and manifest["actual_paid_bytes"] == file_bytes + len(body):
            joint_conditions.write(bundle / "manifest.json", manifest)
            return manifest
        manifest.update(manifest_bytes=len(body), actual_paid_bytes=file_bytes + len(body))
    raise ValueError("Normalized condition manifest ledger did not stabilize")


def prepare(args):
    from g_dataset import NativeCacheReader, Payload, reference, rss_bytes, writer_lock
    import field_source_scale
    started = time.monotonic()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/tmp_probes") or not 0 < args.seconds <= 600:
        raise ValueError("Normalized prepare output/duration exceeds scope")
    output.mkdir(parents=True, exist_ok=True)
    source_path = Path(args.source_manifest).resolve()
    normal_path = Path(args.normal_conditions).resolve()
    range_path = Path(args.ranges_manifest).resolve()
    expected = {source_path: spatial_ranges.NATIVE_SHA, normal_path: NORMAL_MANIFEST_SHA, range_path: RANGE_MANIFEST_SHA}
    for path, digest in expected.items():
        if joint_conditions.sha(path) != digest:
            raise ValueError("Frozen stageB source identity changed " + str(path))
    source = json.loads(source_path.read_bytes())
    old = joint_conditions.Reader(normal_path, verify_files=False)
    paid_range = spatial_ranges.Reader(range_path)
    source_materials = {row["material"]: row for row in source["materials"]}
    if old.materials != source_materials or paid_range.materials != source_materials:
        raise ValueError("Source/normal/range cohort metadata differ")
    protocol = subprocess.check_output(["git", "show", PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    cold_protocol = subprocess.check_output(["git", "show", COLD_PROTOCOL + ":docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    names = ["spatial_conditions.py", "joint_conditions.py", "spatial_ranges.py", "field_source_scale.py", "g_physics.py", "g_dataset.py"]
    identity = {"protocol": {"commit": PROTOCOL, "sha256": hashlib.sha256(protocol).hexdigest()},
                "cold_protocol": {"commit": COLD_PROTOCOL, "sha256": hashlib.sha256(cold_protocol).hexdigest()},
                "source_manifest": reference(source_path), "normal_manifest": reference(normal_path),
                "ranges_manifest": reference(range_path),
                "code": {name: reference(Path(__file__).with_name(name)) for name in names},
                "storage": "F32 little endian32x32x10 per native128, normal3 copied bitwise, source-u F64 mean then F32 scalar7, Zstd3",
                "root_fields": FIELDS}
    identity_path = output / "prepare_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_bytes()) != identity:
        raise ValueError("Prepare identity changed across resume")
    joint_conditions.write(identity_path, identity)
    bundle = output / "bundle"
    for directory in (bundle / "owners", bundle / "code", output / "work"):
        directory.mkdir(parents=True, exist_ok=True)
    range_target = bundle / "ranges"
    if not range_target.exists():
        shutil.copytree(range_path.parent, range_target)
    if spatial_ranges.Reader(range_target).actual_paid_bytes != paid_range.actual_paid_bytes:
        raise ValueError("Copied paid range bundle changed")
    for name in ("spatial_conditions.py", "joint_conditions.py"):
        target = bundle / "code" / name
        if target.exists() and joint_conditions.sha(target) != joint_conditions.sha(Path(__file__).with_name(name)):
            raise ValueError("Published normalized runtime changed")
        if not target.exists():
            shutil.copyfile(Path(__file__).with_name(name), target)
    descriptors = {row["owner"]: row for row in source["cache_owners"]}
    requested = sorted(descriptors if args.owners is None else set(args.owners))
    if not set(requested).issubset(descriptors):
        raise ValueError("Requested source owner absent")
    completed_path = output / "completed_owners.json"
    completed = {int(key): row for key, row in json.loads(completed_path.read_bytes()).items()} if completed_path.exists() else {}
    peak_rss = rss_bytes()
    source_blocks_segment = 0

    def guard():
        nonlocal peak_rss
        resident = rss_bytes()
        peak_rss = max(peak_rss, resident)
        used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if resident > 2 * 2**30 or used > 2 * 2**30 or shutil.disk_usage(output).free < 40 * 2**30:
            raise RuntimeError("Normalized conditions CPU/disk boundary")

    try:
        with writer_lock(output):
            for owner in requested:
                guard()
                if owner in completed:
                    item = completed[owner]
                    path = bundle / f"owners/owner_{owner:03d}.pak"
                    if path.stat().st_size != item["packet"]["bytes"] or joint_conditions.owner_description(path) != item["container"]:
                        raise ValueError("Completed normalized owner changed")
                    continue
                if time.monotonic() - started >= args.seconds:
                    break
                descriptor = descriptors[owner]
                height, width, channels = descriptor["native_shape"]
                if height % 4 or width % 4 or channels != 9:
                    raise ValueError("Frozen root cohort requires native dimensions divisible by4")
                material = next(row["material"] for row in source["materials"] if row["owner"] == owner)
                bounds = paid_range.ranges(material)
                cache_path = Path(descriptor["path"])
                if cache_path.stat().st_size != descriptor["bytes"]:
                    raise ValueError("Native cache byte length changed")
                columns, tile_rows = math.ceil(width / 128), math.ceil(height / 128)
                journal_path = output / "work" / f"owner_{owner:03d}.json"
                journal = json.loads(journal_path.read_bytes()) if journal_path.exists() else {
                    "entries": {}, "next_tile": 0, "route": old.owners[owner]["route"],
                    "normal3_bit_mismatches": 0, "normalized_mean_min7": [1.] * 7,
                    "normalized_mean_max7": [0.] * 7, "old_mu_inverse_error7": [0.] * 7}
                payload = Payload(output / "work" / f"owner_{owner:03d}.payload", journal["entries"])
                if journal["entries"]:
                    payload.validate_committed()
                complete = False
                old_container = old.container(owner)
                with closing(NativeCacheReader(cache_path)) as native:
                    if native.header["source_sha"] != descriptor["source_sha"] or native.header["native_shape"] != descriptor["native_shape"]:
                        raise ValueError("Source cache header binding changed")
                    try:
                        for tile_id in range(journal["next_tile"], columns * tile_rows):
                            if time.monotonic() - started >= args.seconds:
                                break
                            tx, ty = tile_id % columns, tile_id // columns
                            tile = native.tile(tx, ty)
                            key = "constant" if journal["route"] == "CONST10" else f"root/{ty}/{tx}"
                            original_raw = old_container.entry(key)
                            original_entry = old_container.header["entries"][key]
                            if original_entry["source_tile_sha256"] != tile["sha256"]:
                                raise ValueError("Legacy normal entry belongs to a different source block")
                            normal_roots = np.frombuffer(original_raw, dtype="<f4")
                            if key == "constant":
                                normal_roots = np.broadcast_to(normal_roots.reshape(1, 1, 10), (32, 32, 10))
                            else:
                                normal_roots = normal_roots.reshape(32, 32, 10)
                            means, stats = source_scalar_means(tile["values"], bounds)
                            roots = np.empty((32, 32, 10), dtype="<f4")
                            roots[..., :3] = normal_roots[..., :3]
                            roots[..., 3:] = means
                            mismatch = int(np.count_nonzero(roots[..., :3].view(np.uint32) != normal_roots[..., :3].view(np.uint32)))
                            if mismatch:
                                raise ValueError("Legacy normal3 bits changed")
                            if key == "constant":
                                mask, unused = paid_range.constants(material)
                                if not bool(mask.all()) or not np.all(roots == roots[0, 0]):
                                    raise ValueError("CONST10 route differs from full paid native constant")
                                raw = roots[0, 0].tobytes()
                            else:
                                raw = roots.tobytes()
                            payload.store(key, raw, valid_extent=[math.ceil(v / 4) for v in tile["valid_extent"]],
                                          source_tile_sha256=tile["sha256"], normal_source_entry_sha256=original_entry["sha256"])
                            entry = payload.entries[key]
                            end = payload.stream.tell()
                            payload.stream.seek(entry["offset"])
                            encoded = payload.stream.read(entry["length"])
                            decoded = zstd.ZstdDecompressor(max_window_size=2048).decompress(encoded, max_output_size=len(raw))
                            if decoded != raw:
                                raise ValueError("New normalized entry roundtrip changed bytes")
                            payload.stream.seek(end)
                            journal["normal3_bit_mismatches"] += mismatch
                            journal["normalized_mean_min7"] = np.minimum(journal["normalized_mean_min7"], stats["unit_mean_min7"]).tolist()
                            journal["normalized_mean_max7"] = np.maximum(journal["normalized_mean_max7"], stats["unit_mean_max7"]).tolist()
                            journal["old_mu_inverse_error7"] = np.maximum(journal["old_mu_inverse_error7"], stats["old_rounded_physical_mean_inverse_error7"]).tolist()
                            journal["next_tile"] = tile_id + 1
                            source_blocks_segment += 1
                            if (tile_id + 1) % 64 == 0:
                                payload.flush()
                                journal["entries"] = payload.entries
                                joint_conditions.write(journal_path, journal)
                                guard()
                        payload.flush()
                        journal["entries"] = payload.entries
                        joint_conditions.write(journal_path, journal)
                        complete = journal["next_tile"] == columns * tile_rows
                        if complete:
                            target = bundle / f"owners/owner_{owner:03d}.pak"
                            packet = payload.publish(target, {"format": OWNER_FORMAT, "owner": owner,
                                "native_shape": descriptor["native_shape"], "source_sha": descriptor["source_sha"],
                                "root_shape": [height // 4, width // 4], "root_fields": FIELDS,
                                "route": journal["route"], "identity": identity})
                            completed[owner] = {"packet": packet, "container": joint_conditions.owner_description(target),
                                "source_blocks": journal["next_tile"], "normal3_bit_mismatches": journal["normal3_bit_mismatches"],
                                "normalized_mean_min7": journal["normalized_mean_min7"],
                                "normalized_mean_max7": journal["normalized_mean_max7"],
                                "old_mu_inverse_error7": journal["old_mu_inverse_error7"]}
                            joint_conditions.write(completed_path, completed)
                    finally:
                        payload.close()
                if complete:
                    # The published packet contains these byte-identical bytes.
                    if not payload.path.resolve().is_relative_to(output / "work"):
                        raise ValueError("Temporary payload escaped the owned work directory")
                    payload.path.unlink()
                    journal_path.unlink()
                else:
                    break
            manifest = build_manifest(bundle, source, completed, identity)
            guard()
    finally:
        old.close()
        paid_range.close()
    completed_requested = set(requested).issubset(completed)
    ledger = {"status": "COMPLETE_REQUESTED" if completed_requested else "RESUMABLE_SEGMENT",
              "complete_cohort": manifest["complete_cohort"], "owners": len(completed),
              "materials": len(manifest["materials"]), "manifest": reference(bundle / "manifest.json"),
              "actual_paid_bytes": manifest["actual_paid_bytes"], "manifest_bytes": manifest["manifest_bytes"],
              "ranges_bundle_B": manifest["ranges_bundle_bytes"],
              "runtime_reader_B": manifest["runtime_code"]["bytes"],
              "runtime_dependency_B": manifest["reader_dependency"]["bytes"],
              "owner_directory_B": sum(row["container"]["prefix_B"] for row in completed.values()),
              "compressed_root_payload_B": sum(row["container"]["compressed_payload_B"] for row in completed.values()),
              "raw_root_entry_B": sum(row["container"]["raw_entry_B"] for row in completed.values()),
              "entry_count": sum(row["container"]["entry_count"] for row in completed.values()),
              "source_blocks_this_segment": source_blocks_segment,
              "total_source_blocks": sum(row["source_blocks"] for row in completed.values()),
              "normal3_bit_mismatches": sum(row["normal3_bit_mismatches"] for row in completed.values()),
              "seconds": time.monotonic() - started, "sampled_peak_RSS_B": peak_rss,
              "remaining_requested": sorted(set(requested) - set(completed)),
              "scope": "Complete paid normalized source conditions; no model, visual, Mip, target performance or final compression claim"}
    joint_conditions.write(output / "ledger.json", ledger)
    joint_conditions.write(output / f"ledger_segment_{time.time_ns()}.json", ledger)
    return ledger


def main():
    work = ROOT / "artifacts/tmp_probes/k2_scene_capacity_20261230"
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("--source-manifest", type=Path, default=work / "g_data_full_v1/manifest.json")
    parser.add_argument("--normal-conditions", type=Path, default=work / "joint_conditions_v1/bundle/manifest.json")
    parser.add_argument("--ranges-manifest", type=Path, default=work / "spatial_ranges_qualification_v1/bundle/manifest.json")
    parser.add_argument("--output", type=Path, default=work / "spatial_conditions_v1")
    parser.add_argument("--owners", nargs="+", type=int)
    parser.add_argument("--seconds", type=float, default=600.)
    args = parser.parse_args()
    try:
        result = prepare(args)
    except BaseException as exc:
        if args.output.exists():
            joint_conditions.write(args.output / f"failure_{time.time_ns()}.json", {"error": repr(exc),
                "code_sha256": joint_conditions.sha(__file__), "policy": "Committed owner packets and partial journals preserved"})
        raise
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
