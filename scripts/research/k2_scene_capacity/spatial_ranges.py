"""Paid physical scalar ranges and source-free normalized-unit decoding.

Protocol 8c36b9b0. Fourteen F32 values per owner are physical min/max data.
The offline builder reads only frozen manifests. Reader/decode use no source
or Torch. Existing qualified scalar and joint geometry arithmetic is reused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from field_scalar import CAP
import field_numpy

FORMAT = "OEG_SPATIAL_RANGES_V1"
PROTOCOL = "8c36b9b070f466d473b31b82762a59ce12fcc201"
SCALE_SHA = "e8b757a9035a6c5ca4435ce42c726f1018cb9d0e233721b6ca21d412c389124a"
NATIVE_SHA = "650d05fe2f74cd14aa9d4cb3aea076089164ccbfa05d11e61dbaf1839160d689"
CONSTANT_SHA = "45f36296db61488c82cd0f9512282d0fb833955be2cd546e9b9f112d7ee334e0"
FIELDS = ("linear_R", "linear_G", "linear_B", "AO", "roughness", "metallic", "Aux")
PHYSICAL_INDICES = (0, 1, 2, 6, 7, 8, 9)
EPSCLIP = 2.**-23


def file_reference(path):
    path = Path(path).resolve()
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked_bounds(bounds, dtype=np.float64):
    value = np.asarray(bounds, dtype=dtype)
    if value.shape != (2, 7) or not np.isfinite(value).all():
        raise ValueError("Expected finite min/max[2,7]")
    if np.any(value[0] < 0) or np.any(value[1] > 1) or np.any(value[1] < value[0]):
        raise ValueError("Physical bounds must be ordered within [0,1]")
    return value


def normalize(physical, bounds, dtype=np.float64):
    values = np.asarray(physical, dtype=dtype)
    limits = checked_bounds(bounds, dtype)
    if values.ndim < 1 or values.shape[-1] != 7 or not np.isfinite(values).all():
        raise ValueError("Expected finite physical[...,7]")
    if np.any(values < limits[0]) or np.any(values > limits[1]):
        raise ValueError("Source physical values lie outside their paid bounds")
    delta = limits[1] - limits[0]
    return np.divide(values - limits[0], delta, out=np.zeros_like(values), where=delta != 0)


def normalized_means(physical_groups, bounds):
    """Offline source u F64 area mean -> F32, without rounded physical mu."""
    groups = np.asarray(physical_groups)
    if groups.ndim != 3 or groups.shape[1:] != (16, 7):
        raise ValueError("Expected N16x7 physical groups")
    unit = normalize(groups, bounds, dtype=np.float64)
    return unit.mean(axis=1, dtype=np.float64).astype(np.float32), unit


def inverse_scalar_y(unit):
    """Explicit source witness for a Tanh output, never a generated field."""
    value = np.asarray(unit, dtype=np.float64)
    if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise ValueError("Source unit probabilities must lie in [0,1]")
    clipped = np.clip(value, EPSCLIP, 1 - EPSCLIP)
    logit = np.log(clipped) - np.log1p(-clipped)
    return .5 * np.arctanh(logit / CAP)


def decode(y, roots, bounds, constant_mask=None, constant_native=None):
    y = np.asarray(y, dtype=np.float32)
    roots = np.asarray(roots, dtype=np.float32)
    limits = checked_bounds(bounds, np.float32)
    if y.ndim != 3 or y.shape[1:] != (16, 9) or roots.shape != (len(y), 10):
        raise ValueError("Expected N16x9 Tanh outputs and N10 roots")
    if not np.isfinite(y).all() or np.any(np.abs(y) > 1):
        raise ValueError("Generator Tanh outputs must be finite in [-1,1]")
    delta = limits[1] - limits[0]
    constant = delta == 0
    if np.any(roots[:, 3:][:, constant] != 0):
        raise ValueError("Constant-range normalized means must be exactly zero")
    raw = y.copy()
    raw[..., 2:] = np.float32(2 * CAP) * raw[..., 2:]
    # Reuse the qualified geometry and scalar calibration. Its intermediate
    # RGB mapping is discarded because these probabilities are normalized u.
    unused, diag = field_numpy.decode_head(raw, roots)
    unit = diag["linear_scalars"]
    physical = limits[0] + delta * unit
    physical = np.where(constant[None, None], limits[0], physical)
    rgb = physical[..., :3]
    high = rgb > np.float32(.0031308)
    power = np.where(high, rgb, np.float32(1))
    rgb = np.where(high, np.float32(1.055) * power ** np.float32(1 / 2.4) - np.float32(.055), np.float32(12.92) * rgb)
    values = np.concatenate((rgb, (diag["normal_XYZ"][..., :2] + 1) * np.float32(.5), physical[..., 3:]), axis=-1)
    if constant_mask is not None:
        mask = np.asarray(constant_mask, dtype=bool)
        native = np.asarray(constant_native, dtype=np.float32).copy()
        if mask.shape != (9,) or native.shape != (9,) or not np.isfinite(native[mask]).all():
            raise ValueError("Invalid paid native constant route")
        native[3:5] = (native[3:5] + 1) * np.float32(.5)
        values = np.where(mask[None, None], native[None, None], values)
    diag.update(unit_scalars=unit, linear_scalars=physical, constant_range7=constant, range_delta7=delta)
    return values, diag


def build(scale_path, native_manifest, constants_packet, output):
    """Small paid range packet only, without preparing any spatial roots."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Use a new range bundle directory")
    refs = [file_reference(path) for path in (scale_path, native_manifest, constants_packet)]
    if [row["sha256"] for row in refs] != [SCALE_SHA, NATIVE_SHA, CONSTANT_SHA]:
        raise ValueError("Frozen range source identity changed")
    scale = json.loads(Path(scale_path).read_bytes())
    source = json.loads(Path(native_manifest).read_bytes())
    if len(scale["owners"]) != 58 or len(source["materials"]) != 60:
        raise ValueError("Incomplete range cohort")
    output.mkdir(parents=True)
    directory = output / "runtime"
    directory.mkdir()
    owners, payload = [], []
    for owner in sorted(map(int, scale["owners"])):
        row = scale["owners"][str(owner)]
        bounds = np.asarray([row["min10"], row["max10"]], dtype=np.float32)[:, PHYSICAL_INDICES].copy()
        checked_bounds(bounds)
        members = [item for item in source["materials"] if item["owner"] == owner]
        if not members or any(item["source_sha"] != row["source_sha"] or item["native_shape"] != row["native_shape"] for item in members):
            raise ValueError("Range owner/source binding mismatch")
        owners.append({"owner": owner, "offset_B": len(payload) * 56,
                       "source_sha": row["source_sha"], "native_shape": row["native_shape"]})
        payload.append(bounds.astype("<f4").tobytes())
    (output / "ranges.bin").write_bytes(b"".join(payload))
    shutil.copyfile(constants_packet, output / "constants.bin")
    here = Path(__file__).parent
    for name in ("spatial_ranges.py", "field_numpy.py", "field_scalar.py", "joint_numpy.py", "joint_constants.py"):
        shutil.copyfile(here / name, directory / name)
    for name in ("LICENSE.txt", "manifest.json", "bisect.c"):
        shutil.copyfile(here / "upstream/scipy_bisect" / name, directory / ("scipy_bisect_" + name))
    files = {path.relative_to(output).as_posix(): file_reference(path) for path in sorted(output.rglob("*")) if path.is_file()}
    body = {"format": FORMAT, "protocol_commit": PROTOCOL, "fields": list(FIELDS),
            "owners": owners, "materials": source["materials"],
            "provenance": {"source_scale_sha256": refs[0]["sha256"], "native_manifest_sha256": refs[1]["sha256"]},
            "files": files, "range_payload_B": 58 * 56, "constant_payload_B": refs[2]["bytes"],
            "runtime_code": files["runtime/spatial_ranges.py"],
            "runtime_dependency": "NumPy and Python standard runtime, no Torch/source/cache/checkpoint",
            "manifest_B": 0, "actual_paid_bytes": 0}
    for unused in range(10):
        data = (json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
        size = len(data)
        total = size + sum(item["bytes"] for item in files.values())
        if body["manifest_B"] == size and body["actual_paid_bytes"] == total:
            (output / "manifest.json").write_bytes(data)
            return body
        body.update(manifest_B=size, actual_paid_bytes=total)
    raise RuntimeError("Paid range ledger did not stabilize")


class Reader:
    def __init__(self, manifest, verify_files=True):
        path = Path(manifest).resolve()
        self.path = path / "manifest.json" if path.is_dir() else path
        self.directory = self.path.parent
        data = self.path.read_bytes()
        self.manifest = json.loads(data)
        if self.manifest["format"] != FORMAT or self.manifest["fields"] != list(FIELDS):
            raise ValueError("Unknown physical range packet")
        total = len(data)
        for name, item in self.manifest["files"].items():
            file = (self.directory / name).resolve()
            if not file.is_relative_to(self.directory) or file.stat().st_size != item["bytes"]:
                raise ValueError("Paid range file path/size mismatch")
            if verify_files and file_reference(file) != item:
                raise ValueError("Paid range file SHA mismatch")
            total += item["bytes"]
        if total != self.manifest["actual_paid_bytes"] or len(data) != self.manifest["manifest_B"]:
            raise ValueError("Paid range byte ledger mismatch")
        if file_reference(__file__) != self.manifest["runtime_code"]:
            raise ValueError("Executing range reader differs from paid code")
        self.materials = {row["material"]: row for row in self.manifest["materials"]}
        self.owners = {row["owner"]: row for row in self.manifest["owners"]}
        if len(self.materials) != 60 or len(self.owners) != 58:
            raise ValueError("Paid range cohort incomplete or duplicated")
        self.payload = (self.directory / "ranges.bin").read_bytes()
        if len(self.payload) != 58 * 56:
            raise ValueError("Invalid physical range payload")
        from joint_constants import parse_packet
        self.constant_rows = {row["owner"]: row for row in parse_packet(self.directory / "constants.bin")["owners"]}
        self.actual_paid_bytes = total

    def ranges(self, material):
        owner = self.owners[self.materials[int(material)]["owner"]]
        bounds = np.frombuffer(self.payload, dtype="<f4", count=14, offset=owner["offset_B"]).reshape(2, 7).copy()
        return checked_bounds(bounds, np.float32)

    def constants(self, material):
        owner = self.materials[int(material)]["owner"]
        mask, native = np.zeros(9, bool), np.zeros(9, np.float32)
        for field in self.constant_rows[owner]["fields"]:
            mask[field["channel"]] = True
            native[field["channel"]] = field["value"]
        return mask, native

    def close(self):
        pass
