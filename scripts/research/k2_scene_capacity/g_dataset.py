"""Paid coarse9 control and offline native training containers.

Reader imports are NumPy/Zstd only. Torch and the canonical source converter
are loaded exclusively by prepare. Native cache bytes are offline input data,
never a runtime dependency or a claimed compression result.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np
import zstandard as zstd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

MAGIC = b"OEGGDS01"
STRIDE, COARSE_TILE, NATIVE_TILE = 4, 64, 128
GIB = 1024 ** 3
CONFIG = {"stride": 4, "coarse_tile": 64, "native_tile": 128,
          "canonical": "model.canonical_source_to_network CPU F32",
          "area": "F64 mean of canonical F32 4x4 periodic native samples",
          "quantization": "floor(area*65535+.5), uint16 little endian",
          "context": "cell=floor(wrapped_native_xy/4); 3x3 y-major coarse9; phase=(xy%4+.5)/4",
          "padding": "periodic to fixed tile side, explicit native/coarse valid extent",
          "zstd_level": 3, "minimum_free_B": 40 * GIB,
          "data_budget_B": 16 * GIB, "rss_limit_B": 3 * GIB}
SEMANTICS = ("alpha_mode", "alpha_cutoff", "double_sided", "transmission", "emissive_factor",
             "emissive_source_image", "extra_extensions", "binding_sha256", "group")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(packed(value) + b"\n")
    temporary.replace(path)


def checked(item):
    path = Path(item["path"])
    if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
        raise ValueError(f"Changed data reference {path}")
    return path


def rss_bytes():
    if os.name != "nt":
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "ppp", "pp", "pnp", "pnp2", "page", "peakpage")]
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    info = ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    if not info(current(), ctypes.byref(value), value.cb):
        raise OSError("Cannot measure process RSS")
    return int(value.working)


def guard(out, pending=0):
    if shutil.disk_usage(out).free - pending < CONFIG["minimum_free_B"]:
        raise RuntimeError("Data preparation disk reserve below 40 GiB")
    used = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    if used + pending > CONFIG["data_budget_B"]:
        raise RuntimeError("Data preparation exceeds 16 GiB quota")
    resident = rss_bytes()
    if resident > CONFIG["rss_limit_B"]:
        raise RuntimeError(f"Data preparation RSS exceeds 3 GiB: {resident}")
    return resident


@contextmanager
def writer_lock(out):
    with (out / "writer.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Container:
    """Explicit bounded directory with independent, hash-verified Zstd records."""
    def __init__(self, path, expected_sha256=None):
        self.path = Path(path)
        self.integrity_scan_B = 0
        if expected_sha256 is not None:
            if sha(path) != expected_sha256:
                raise ValueError("Container SHA mismatch")
            self.integrity_scan_B = self.path.stat().st_size
        self.stream = self.path.open("rb")
        prefix = self.stream.read(12)
        if len(prefix) != 12 or prefix[:8] != MAGIC:
            raise ValueError("Invalid generator data prefix")
        size, = struct.unpack("<I", prefix[8:])
        if not 0 < size <= 32 * 1024 ** 2:
            raise ValueError("Generator directory outside bound")
        header = self.stream.read(size)
        if len(header) != size:
            raise ValueError("Truncated generator directory")
        self.header = json.loads(header)
        self.prefix_B = 12 + size
        end = 0
        for item in sorted(self.header["entries"].values(), key=lambda row: row["offset"]):
            if item["offset"] != end or item["length"] <= 0 or not 0 < item["raw_bytes"] <= 2 * 1024 ** 2:
                raise ValueError("Invalid independent entry directory")
            end += item["length"]
        if end + self.prefix_B != self.path.stat().st_size:
            raise ValueError("Unaccounted or truncated container bytes")
        self.decompressor = zstd.ZstdDecompressor(max_window_size=2048)

    def close(self):
        self.stream.close()

    def entry(self, key):
        item = self.header["entries"][key]
        self.stream.seek(self.prefix_B + item["offset"])
        encoded = self.stream.read(item["length"])
        raw = self.decompressor.decompress(encoded, max_output_size=item["raw_bytes"])
        if len(raw) != item["raw_bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Independent data entry integrity mismatch")
        return raw


class Payload:
    """Append-only private payload, committed through an atomic owner journal."""
    def __init__(self, path, entries=None):
        self.path = Path(path)
        self.entries = dict(entries or {})
        self.end = sum(x["length"] for x in self.entries.values())
        self.compressor = zstd.ZstdCompressor(level=3, threads=0)
        self.stream = self.path.open("r+b" if self.path.exists() else "w+b")
        if self.path.stat().st_size < self.end:
            raise ValueError("Owner journal references absent payload bytes")
        self.stream.truncate(self.end)
        self.stream.seek(self.end)

    def store(self, key, raw, **metadata):
        if key in self.entries:
            raise ValueError("Duplicate data entry")
        encoded = self.compressor.compress(raw)
        self.entries[key] = {"offset": self.stream.tell(), "length": len(encoded),
                             "raw_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), **metadata}
        self.stream.write(encoded)

    def validate_committed(self):
        self.stream.flush()
        decoder = zstd.ZstdDecompressor(max_window_size=2048)
        for item in self.entries.values():
            self.stream.seek(item["offset"])
            raw = decoder.decompress(self.stream.read(item["length"]), max_output_size=item["raw_bytes"])
            if len(raw) != item["raw_bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Partial owner committed entry identity mismatch")
        self.stream.seek(self.end)

    def flush(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        self.stream.close()

    def publish(self, target, metadata):
        self.flush()
        header = {**metadata, "entries": self.entries}
        encoded = packed(header)
        if len(encoded) > 32 * 1024 ** 2:
            raise ValueError("Generator data directory exceeds bound")
        target = Path(target)
        temporary = target.with_name(target.name + ".partial")
        with temporary.open("wb") as output, self.path.open("rb") as source:
            output.write(MAGIC + struct.pack("<I", len(encoded)) + encoded)
            shutil.copyfileobj(source, output, length=1024 ** 2)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(target)
        return reference(target)


def _request(xy):
    xy = np.asarray(xy)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.dtype.kind not in "iu" or not 1 <= len(xy) <= 288 ** 2:
        raise ValueError("Expected 1..288 squared global integer native (x,y) points")
    if xy.dtype.kind == "u" and np.any(xy > np.iinfo(np.int64).max):
        raise ValueError("Global integer coordinates exceed signed 64-bit domain")
    return xy.astype(np.int64, copy=False)


class CoarseReader(Container):
    def __init__(self, path, expected_sha256=None):
        super().__init__(path, expected_sha256)
        if self.header["format"] != "generator-coarse9-v1" or self.header["config"] != CONFIG:
            raise ValueError("Unsupported paid coarse9 schema")
        self.materials = {x["material"]: x for x in self.header["materials"]}
        self.owners = {x["owner"]: x for x in self.header["owners"]}
        if len(self.materials) != len(self.header["materials"]):
            raise ValueError("Duplicate paid material binding")
        reader_source = self.entry(self.header["reader_entry"])
        if hashlib.sha256(reader_source).hexdigest() != self.header["identity"]["code_sha256"]:
            raise ValueError("Paid reader source identity mismatch")
        self.last_read = {}

    def query(self, material, xy):
        xy = _request(xy)
        row = self.materials[int(material)]
        owner = self.owners[row["owner"]]
        height, width, _ = row["native_shape"]
        wrapped = xy % [width, height]
        cell = wrapped // STRIDE
        phase = ((wrapped % STRIDE).astype(np.float32) + np.float32(.5)) / np.float32(STRIDE)
        loaded = {}

        def load(key):
            if key not in loaded:
                loaded[key] = self.entry(key)
            return loaded[key]

        def values(indices):
            if owner["route"] == "CONST9":
                value = np.frombuffer(load(owner["constant_entry"]), "<f4")
                if value.shape != (9,):
                    raise ValueError("Invalid paid CONST9")
                return np.broadcast_to(value, (len(indices), 9)).copy()
            ch, cw = owner["coarse_shape"]
            indices = indices % [cw, ch]
            ids = (indices[:, 1] // COARSE_TILE) * math.ceil(cw / COARSE_TILE) + indices[:, 0] // COARSE_TILE
            result = np.empty((len(indices), 9), np.float32)
            for tile_id in np.unique(ids):
                raw = load(owner["tile_entries"][int(tile_id)])
                array = np.frombuffer(raw, "<u2").reshape(COARSE_TILE, COARSE_TILE, 9)
                mask = ids == tile_id
                result[mask] = array[indices[mask, 1] % COARSE_TILE, indices[mask, 0] % COARSE_TILE].astype(np.float32) / np.float32(65535)
            return result

        context = np.stack([values(cell + [dx, dy]) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
        if owner["route"] == "CONST9":
            base = context[:, 4].copy()
        else:
            lower = np.floor(phase - np.float32(.5)).astype(np.int64)
            fraction = phase - np.float32(.5) - lower.astype(np.float32)
            indices = cell + lower
            first, second = values(indices), values(indices + [1, 0])
            third, fourth = values(indices + [0, 1]), values(indices + [1, 1])
            top = first * (1 - fraction[:, :1]) + second * fraction[:, :1]
            bottom = third * (1 - fraction[:, :1]) + fourth * fraction[:, :1]
            base = top * (1 - fraction[:, 1:]) + bottom * fraction[:, 1:]
        code_key = self.header["reader_entry"]
        entries = self.header["entries"]
        local_B = sum(entries[k]["length"] for k in loaded)
        self.last_read = {"entry_names": list(loaded), "actual_read_entries": len(loaded),
                          "local_compressed_B": local_B, "local_decoded_B": sum(len(v) for v in loaded.values()),
                          "cold_directory_B": self.prefix_B, "cold_reader_code_B": entries[code_key]["length"],
                          "cold_total_B": self.prefix_B + entries[code_key]["length"] + local_B,
                          "mount_integrity_scan_B": self.integrity_scan_B,
                          "pointwise_native_grid_support_max_px": 5.5}
        return {"context81": context.reshape(len(xy), 81), "cell_phase": phase,
                "base9": base, "read_receipt": dict(self.last_read)}

    def bbox(self, material, x, y, width=288, height=288):
        if not 1 <= width <= 288 or not 1 <= height <= 288:
            raise ValueError("Native bbox exceeds 288 bound")
        yy, xx = np.mgrid[y:y + height, x:x + width]
        result = self.query(material, np.stack([xx.ravel(), yy.ravel()], axis=1))
        if self.last_read["actual_read_entries"] > 9:
            raise ValueError("288 coarse9 request exceeded nine independent tiles")
        result["read_receipt"]["bbox_entry_bound"] = 9
        return result


class NativeCacheReader(Container):
    def __init__(self, path, expected_sha256=None):
        super().__init__(path, expected_sha256)
        if self.header["format"] != "generator-native-cache-v1":
            raise ValueError("Unsupported offline native cache")

    def tile(self, tile_x, tile_y):
        height, width, _ = self.header["native_shape"]
        if not 0 <= tile_x < math.ceil(width / NATIVE_TILE) or not 0 <= tile_y < math.ceil(height / NATIVE_TILE):
            raise ValueError("Native cache tile outside directory")
        key = f"native/{tile_y}/{tile_x}"
        raw = self.entry(key)
        item = self.header["entries"][key]
        return {"values": np.frombuffer(raw, "<f4").reshape(128, 128, 9).copy(),
                "valid_extent": item["valid_extent"], "entry": key, "sha256": item["sha256"]}

    def points(self, xy):
        xy = _request(xy)
        height, width, _ = self.header["native_shape"]
        points = xy % [width, height]
        columns = math.ceil(width / 128)
        ids = (points[:, 1] // 128) * columns + points[:, 0] // 128
        result = np.empty((len(points), 9), np.float32)
        for tile_id in np.unique(ids):
            ty, tx = divmod(int(tile_id), columns)
            values = self.tile(tx, ty)["values"]
            mask = ids == tile_id
            result[mask] = values[points[mask, 1] % 128, points[mask, 0] % 128]
        return result


def _identity(manifest):
    commit = subprocess.check_output(["git", "rev-parse", "40ef555"], cwd=ROOT, timeout=15).decode().strip()
    protocol = subprocess.check_output(["git", "show", f"{commit}:docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT, timeout=15)
    return {"source_manifest_sha256": sha(manifest), "config": CONFIG,
            "code_sha256": sha(__file__), "canonical_model_sha256": sha(HERE / "model.py"),
            "protocol_commit": commit, "protocol_sha256": hashlib.sha256(protocol).hexdigest()}


def _rows(manifest):
    result, owners, seen = [], {}, {}
    for item in sorted(read(manifest)["materials"], key=lambda x: x["material"]):
        key = (item["sha256"], tuple(item["native_shape"]))
        owner = seen.setdefault(key, item["material"])
        row = {"material": item["material"], "owner": owner, "native_shape": item["native_shape"],
               "source_sha": item["sha256"], "source_semantics": {k: item[k] for k in SEMANTICS}}
        result.append(row)
        owners.setdefault(owner, {"row": row, "source_path": item["path"]})
    if len({r["material"] for r in result}) != len(result):
        raise ValueError("Duplicate declared source material")
    return result, owners


def area_q16(canonical):
    """Explicit exact F64 sum of sixteen F32 values, then specified Q16."""
    height, width, _ = canonical.shape
    hh, ww = math.ceil(height / 4), math.ceil(width / 4)
    result = np.zeros((hh, ww, 9), np.float64)
    for dy in range(4):
        for dx in range(4):
            result += canonical[(np.arange(hh) * 4 + dy) % height][:, (np.arange(ww) * 4 + dx) % width]
    result /= 16.
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("Canonical UNORM target outside legal range")
    return np.floor(result * 65535. + .5).astype("<u2")


def _owner(owner, descriptor, out, identity, deadline, torch, convert):
    if time.monotonic() >= deadline:
        raise TimeoutError("Recoverable owner boundary reached segment deadline")
    row = descriptor["row"]
    directory = out / f"owner_{owner:03d}"
    directory.mkdir(exist_ok=True)
    receipt_path = directory / "owner.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt["identity"] != identity or receipt["source_sha"] != row["source_sha"]:
            raise ValueError("Published owner identity mismatch")
        checked(receipt["cache"])
        checked(receipt["coarse"])
        return receipt
    source_path = Path(descriptor["source_path"])
    if sha(source_path) != row["source_sha"]:
        raise ValueError("Source SHA changed before canonical preparation")
    source = np.load(source_path, mmap_mode="r", allow_pickle=False)
    if source.dtype != np.float32 or list(source.shape) != row["native_shape"]:
        raise ValueError("Native source shape/dtype mismatch")
    height, width, _ = source.shape
    ch, cw = math.ceil(height / 4), math.ceil(width / 4)
    journal = directory / "progress.json"
    state = read(journal) if journal.exists() else {"identity": identity, "source_sha": row["source_sha"],
                "next_row": 0, "entries": {}, "constant": True, "constant_values": None}
    if state["identity"] != identity or state["source_sha"] != row["source_sha"]:
        raise ValueError("Partial owner identity mismatch")
    coarse_path = directory / "coarse_work.u16"
    coarse = np.memmap(coarse_path, mode="r+" if coarse_path.exists() else "w+", dtype="<u2", shape=(ch, cw, 9))
    payload = Payload(directory / "cache.payload", state["entries"])
    if state["entries"]:
        payload.validate_committed()
    peak = rss_bytes()
    try:
        for top in range(state["next_row"], height, 128):
            if time.monotonic() >= deadline:
                raise TimeoutError("Recoverable owner row boundary reached segment deadline")
            block = np.array(source[(np.arange(128) + top) % height], dtype=np.float32, copy=True)
            with torch.no_grad():
                canonical = convert(torch.from_numpy(block)).numpy()
            if not np.isfinite(canonical).all():
                raise ValueError("Nonfinite canonical target")
            if state["constant_values"] is None:
                state["constant_values"] = canonical[0, 0].tolist()
            state["constant"] = state["constant"] and bool(np.all(canonical == np.array(state["constant_values"], np.float32)))
            for left in range(0, width, 128):
                tile = np.ascontiguousarray(canonical[:, (np.arange(128) + left) % width], dtype="<f4")
                payload.store(f"native/{top//128}/{left//128}", tile.tobytes(),
                              valid_extent=[min(128, height - top), min(128, width - left)])
            pooled = area_q16(canonical)
            rows = min(32, ch - top // 4)
            coarse[top // 4:top // 4 + rows] = pooled[:rows]
            coarse.flush()
            payload.flush()
            state.update(next_row=min(height, top + 128), entries=payload.entries)
            write(journal, state)
            peak = max(peak, guard(out, 4 * 1024 ** 2))
        cache = payload.publish(directory / "native.cache", {"format": "generator-native-cache-v1",
                    "owner": owner, "native_shape": row["native_shape"], "identity": identity,
                    "source_sha": row["source_sha"], "config": CONFIG,
                    "scope": "Offline canonical F32 training input, not client payload"})
    finally:
        payload.close()
    coarse_payload = Payload(directory / "coarse.payload")
    tile_keys = []
    try:
        for y in range(0, ch, 64):
            for x in range(0, cw, 64):
                tile = np.ascontiguousarray(coarse[(np.arange(64) + y) % ch][:, (np.arange(64) + x) % cw])
                key = f"coarse/{y//64}/{x//64}"
                coarse_payload.store(key, tile.tobytes(), valid_extent=[min(64, ch-y), min(64, cw-x)])
                tile_keys.append(key)
        coarse_ref = coarse_payload.publish(directory / "coarse.control", {"format": "generator-owner-coarse-v1",
                       "owner": owner, "native_shape": row["native_shape"], "coarse_shape": [ch, cw],
                       "identity": identity, "source_sha": row["source_sha"], "tile_entries": tile_keys})
    finally:
        coarse_payload.close()
    receipt = {"owner": owner, "identity": identity, "source_sha": row["source_sha"],
               "native_shape": row["native_shape"], "coarse_shape": [ch, cw], "cache": cache,
               "coarse": coarse_ref, "constant": state["constant"], "constant_values": state["constant_values"],
               "native_tiles": len(state["entries"]), "peak_rss_B": peak}
    write(receipt_path, receipt)
    del coarse, source
    # These duplicated write spools are explicitly regenerable private temporaries.
    # Published indexed containers and owner/journal evidence remain untouched.
    for name in ("cache.payload", "coarse.payload", "coarse_work.u16"):
        path = directory / name
        if path.resolve().parent != directory.resolve():
            raise ValueError("Private spool escaped owner directory")
        path.unlink()
    return receipt


def _coarse_packet(out, materials, owners, identity):
    target = out / "coarse9.pak"
    if target.exists():
        return reference(target)
    payload = Payload(out / "coarse_packet.payload")
    descriptors = []
    try:
        for item in owners:
            owner = item["owner"]
            if item["constant"]:
                key = f"owner/{owner}/CONST9"
                payload.store(key, np.array(item["constant_values"], "<f4").tobytes())
                descriptors.append({"owner": owner, "route": "CONST9", "constant_entry": key})
            else:
                reader = Container(checked(item["coarse"]))
                keys = []
                try:
                    for source_key in reader.header["tile_entries"]:
                        key = f"owner/{owner}/{source_key}"
                        payload.store(key, reader.entry(source_key), valid_extent=reader.header["entries"][source_key]["valid_extent"])
                        keys.append(key)
                finally:
                    reader.close()
                descriptors.append({"owner": owner, "route": "GRID9_Q16", "coarse_shape": item["coarse_shape"], "tile_entries": keys})
            guard(out)
        reader_entry = "paid_code/g_dataset.py"
        payload.store(reader_entry, Path(__file__).read_bytes())
        result = payload.publish(target, {"format": "generator-coarse9-v1", "identity": identity, "config": CONFIG,
                    "materials": materials, "owners": descriptors, "reader_entry": reader_entry,
                    "channels": ["sRGB_R", "sRGB_G", "sRGB_B", "canonical_GL_Nx_UNORM", "canonical_GL_Ny_UNORM",
                                 "AO", "roughness", "metallic", "Aux"],
                    "scope": "Paid wide-budget M0 condition and bilinear control, not compression achievement"})
    finally:
        payload.close()
    (out / "coarse_packet.payload").unlink()
    return result


def prepare(source_manifest, output, max_seconds=900, owners=None, resume=False):
    """Publish owners atomically and resume only source/config/code-identical data."""
    import torch
    from model import canonical_source_to_network
    sys.path.insert(0, str(ROOT / "src"))
    from oegproc.paths import ARTIFACTS_ROOT
    torch.set_num_threads(2)
    source_manifest, out = Path(source_manifest).resolve(), Path(output).resolve()
    relative = out.relative_to(ARTIFACTS_ROOT.resolve())
    if not relative.parts or relative.parts[0] not in {"tmp_probes", "gate_reports", "scene_paks"}:
        raise ValueError("Generator data output outside permitted artifacts")
    out.mkdir(parents=True, exist_ok=True)
    identity = _identity(source_manifest)
    rows, descriptors = _rows(source_manifest)
    selected = sorted(descriptors) if owners is None else sorted(set(owners))
    if not selected or any(owner not in descriptors for owner in selected):
        raise ValueError("Unknown canonical owner selection")
    rows = [r for r in rows if r["owner"] in selected]
    manifest_path = out / "manifest.json"
    deadline = time.monotonic() + min(900, max_seconds)
    start = time.monotonic()
    with writer_lock(out):
        if manifest_path.exists():
            previous = read(manifest_path)
            if not resume or previous["identity"] != identity or previous["requested_owners"] != selected:
                raise ValueError("Existing data requires matching explicit resume")
        state = {"format": "generator-data-v1", "status": "PREPARING", "identity": identity,
                 "materials": rows, "requested_owners": selected, "cache_owners": [],
                 "coarse_packet": None, "scope": "Offline native cache plus paid wide-budget coarse9 control"}
        write(manifest_path, state)
        done = []
        try:
            for owner in selected:
                guard(out)
                item = _owner(owner, descriptors[owner], out, identity, deadline, torch, canonical_source_to_network)
                done.append(item)
                state["cache_owners"] = [{"owner": r["owner"], **r["cache"], "source_sha": r["source_sha"],
                                           "native_shape": r["native_shape"]} for r in done]
                write(manifest_path, state)
            state["coarse_packet"] = _coarse_packet(out, rows, done, identity)
            state["status"] = "READY"
        except TimeoutError:
            state["status"] = "PAUSED_AT_OWNER_ROW_BOUNDARY"
        state["last_segment_seconds"] = time.monotonic() - start
        state["data_files_B"] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        write(manifest_path, state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owners", type=int, nargs="*")
    parser.add_argument("--max-seconds", type=float, default=900)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = prepare(args.source_manifest, args.output, args.max_seconds, args.owners, args.resume)
    print(json.dumps({"status": result["status"], "seconds": result["last_segment_seconds"],
                      "owners": len(result["cache_owners"]), "coarse_packet": result["coarse_packet"]}))
