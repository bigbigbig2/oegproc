"""Native nine-field Q16 lossless Modular JPEG XL capacity control.

This research control has whole-field cold reads and contains M0 only. It is
not a production codec or a target-rate compression result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from oegproc.paths import TMP_GPU_PROBES_DIR

WORK = TMP_GPU_PROBES_DIR / "k2_scene_capacity_20261230"
OUTPUT = WORK / "baseline"
BIN = (TMP_GPU_PROBES_DIR / "k2_perceptual_20261226/conventional/vendor/libjxl"
       / "extracted/x64-windows-static/bin")
CJXL = BIN / "cjxl.exe"
DJXL = BIN / "djxl.exe"
CODEC_SHA = {
    "cjxl": "20b49ec4a017e0ad02f44606aed488dc5f98a996ff3cbbd23ab8032fae748d97",
    "djxl": "81795e834bad0c17db5d707fde1f72520834b36788ea46b54269f3469bc85a5c",
}
PROTOCOL = "beb4a71"
TEMP_LIMIT = 250 * 1024**2
RESERVE = 40 * 1024**3
OUTPUT_LIMIT = 16 * 1024**3
CONFIG = {
    "schema": "OEG_Q16_MODULAR_CONTROL_V1",
    "protocol_commit": PROTOCOL,
    "quantization": "clip UNORM, floor(float64(value)*65535+0.5); signed XY maps (x+1)/2",
    "channels": ["sRGB_R", "sRGB_G", "sRGB_B", "GL_Nx_signed",
                 "GL_Ny_signed", "AO", "roughness", "metallic", "Aux"],
    "encoder_options": ["--distance=0", "--modular=1", "--effort=7", "--num_threads=2"],
    "decoder_options": ["--bits_per_sample=16", "--num_threads=2"],
    "native_resolution": True,
    "mip_scope": "M0 only; complete product Mip/BC/Halo/GPU and bounded random access unqualified",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    path = Path(path).resolve()
    if not path.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Baseline output must remain inside its own artifact directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(packed(data))
    partial.replace(path)


def run(command, timeout):
    started = time.monotonic()
    result = subprocess.run([str(value) for value in command], capture_output=True,
                            text=True, timeout=timeout, check=True)
    return {"command": [str(value) for value in command],
            "seconds": time.monotonic() - started,
            "stdout": result.stdout, "stderr": result.stderr}


def codec_identity(timeout):
    result = {}
    for name, path in (("cjxl", CJXL), ("djxl", DJXL)):
        digest = sha(path)
        if digest != CODEC_SHA[name]:
            raise ValueError(f"Changed original codec executable {path}")
        info = run([path, "--version"], timeout)
        version = info["stdout"] + info["stderr"]
        if "v0.13.0" not in version:
            raise ValueError(f"Unexpected codec version {version}")
        result[name] = {"path": str(path), "sha256": digest, "version": version.strip()}
    return result


def resources(extra_bytes=0):
    if shutil.disk_usage(OUTPUT).free < RESERVE + extra_bytes:
        raise RuntimeError("Disk reserve would fall below 40 GiB")
    total = sum(path.stat().st_size for path in OUTPUT.rglob("*") if path.is_file())
    if total + extra_bytes > OUTPUT_LIMIT:
        raise RuntimeError("Baseline output would exceed the 16 GiB research budget")


def quantize(source, channel):
    value = np.asarray(source[:, :, channel], dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite canonical source")
    if channel in (3, 4):
        value = (value + 1.0) * 0.5
    return np.floor(np.clip(value, 0, 1) * 65535.0 + 0.5).astype(np.uint16)


def png16(path, shape):
    with Path(path).open("rb") as stream:
        header = stream.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes((16, 0)):
        raise ValueError("Decoder output must be a 16-bit grayscale PNG")
    width, height = struct.unpack(">II", header[16:24])
    if (height, width) != tuple(shape):
        raise ValueError("Decoder changed native dimensions")
    with Image.open(path) as image:
        return np.asarray(image).astype(np.uint16)


def field_decode(jxl, destination, shape, timeout):
    info = run([DJXL, jxl, destination, *CONFIG["decoder_options"]], timeout)
    return png16(destination, shape), info


def validate_field(record, directory, identity):
    packet = directory / record["file"]
    if record["identity"] != identity or sha(packet) != record["sha256"]:
        raise ValueError(f"Changed completed field or encode identity {packet}")
    if packet.stat().st_size != record["bytes"] or record["max_lsb_error"] != 0:
        raise ValueError(f"Invalid completed field receipt {packet}")


def encode_field(source, item, channel, directory, identity, timeout):
    receipt_path = directory / f"field_{channel:02d}.json"
    if receipt_path.exists():
        record = read(receipt_path)
        validate_field(record, directory, identity)
        return record
    q16 = quantize(source, channel)
    temporary_raw_bound = 2 * (q16.nbytes + q16.shape[0] + 1048576)
    if temporary_raw_bound > TEMP_LIMIT:
        raise RuntimeError("Two full-native PNGs exceed the 250 MiB scratch limit")
    resources(temporary_raw_bound)
    input_png = directory / f"temporary_input_{channel:02d}.png"
    decoded_png = directory / f"temporary_decoded_{channel:02d}.png"
    packet = directory / f"lossless_{channel:02d}.jxl"
    Image.fromarray(q16).save(input_png, compress_level=1)
    encoded = run([CJXL, input_png, packet, *CONFIG["encoder_options"]], timeout)
    decoded, decode_info = field_decode(packet, decoded_png, q16.shape, timeout)
    error = np.abs(decoded.astype(np.int32) - q16.astype(np.int32))
    if np.any(error):
        raise ValueError(f"Q16 channel {channel} changed by {int(error.max())} LSB")
    temporary = [{"file": path.name, "bytes": path.stat().st_size,
                  "sha256": sha(path)} for path in (input_png, decoded_png)]
    record = {"identity": identity, "channel": channel,
              "semantic": CONFIG["channels"][channel], "file": packet.name,
              "sha256": sha(packet), "bytes": packet.stat().st_size,
              "q16_sha256": hashlib.sha256(q16.astype("<u2").tobytes()).hexdigest(),
              "native_shape": list(q16.shape), "max_lsb_error": 0,
              "encode": encoded, "decode": decode_info,
              "temporary_pngs": temporary, "temporary_cleanup": "VERIFIED_REGENERABLE_ONLY",
              "temporary_bytes": sum(row["bytes"] for row in temporary)}
    write(receipt_path, record)
    # Only these exact scratch files, after successful full-native equality.
    input_png.unlink()
    decoded_png.unlink()
    print(json.dumps({"material": item["material"], "channel": channel,
                      "packet_B": record["bytes"], "max_lsb_error": 0,
                      "seconds": encoded["seconds"] + decode_info["seconds"]}), flush=True)
    return record


def export_native(directory, timeout):
    header = read(directory / "material.json")
    shape = tuple(header["native_shape"])
    destination = OUTPUT / "native" / f"mat_{header['material']:03d}.npy"
    destination.parent.mkdir(exist_ok=True)
    resources(int(np.prod(shape)) * 4)
    result = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=shape)
    for field in header["fields"]:
        packet = directory / field["file"]
        if sha(packet) != field["sha256"]:
            raise ValueError("Changed paid packet")
        temporary = directory / f"temporary_export_{field['channel']:02d}.png"
        decoded, _ = field_decode(packet, temporary, shape[:2], timeout)
        if hashlib.sha256(decoded.astype("<u2").tobytes()).hexdigest() != field["q16_sha256"]:
            raise ValueError("Independent decode does not match paid Q16 identity")
        value = decoded.astype(np.float32) / np.float32(65535)
        if field["channel"] in (3, 4):
            value = value * np.float32(2) - np.float32(1)
        result[:, :, field["channel"]] = value
        scratch = {"file": temporary.name, "bytes": temporary.stat().st_size, "sha256": sha(temporary)}
        write(directory / f"export_cleanup_{field['channel']:02d}.json", scratch)
        temporary.unlink()
    result.flush()
    del result
    record = {"path": str(destination), "sha256": sha(destination),
              "bytes": destination.stat().st_size, "native_shape": list(shape),
              "source_free": True, "normal_projection": "none; exact signed Q16 inverse"}
    write(directory / "native_export.json", record)
    return record


def cohort_directory(manifest_sha, code_sha, codecs):
    rows = []
    for path in sorted(OUTPUT.glob("mat_*/material.json")):
        header = read(path)
        if header["source_manifest_sha256"] != manifest_sha or header["encoder_source_sha256"] != code_sha:
            raise ValueError("Cohort contains incompatible completed material headers")
        packets = sum(field["bytes"] for field in header["fields"])
        rows.append({"material": header["material"], "group": header["group"],
                     "header": str(path.relative_to(OUTPUT)).replace("\\", "/"),
                     "header_sha256": sha(path), "header_B": path.stat().st_size,
                     "field_packets_B": packets,
                     "logical_texels": int(np.prod(header["native_shape"][:2]))})
    data = {"schema": CONFIG["schema"], "source_manifest_sha256": manifest_sha,
            "config": CONFIG, "codecs": codecs, "materials": rows,
            "paid_shared_source": {"file": "decoder_source.py", "sha256": code_sha},
            "quality_status": "Q16_LOSSLESS_CONTROL_NOT_VISUALLY_REVIEWED",
            "production_status": "NOT_CERTIFIED_M0_WHOLE_FIELD_READS"}
    directory = OUTPUT / "cohort.json"
    write(directory, data)
    total = sum(row["header_B"] + row["field_packets_B"] for row in rows)
    total += directory.stat().st_size + (OUTPUT / "decoder_source.py").stat().st_size
    texels = sum(row["logical_texels"] for row in rows)
    ledger = {"actual_paid_B": total, "logical_texels": texels,
              "bpp": 8 * total / texels if texels else None,
              "cohort_directory_B": directory.stat().st_size,
              "cohort_directory_sha256": sha(directory),
              "paid_source_B": (OUTPUT / "decoder_source.py").stat().st_size,
              "material_headers_and_packets_B": total - directory.stat().st_size - (OUTPUT / "decoder_source.py").stat().st_size,
              "included_materials": [row["material"] for row in rows],
              "full_cohort": len(rows) == 60, "mips_included": False,
              "scope": "Wide-budget Q16 control; no final-rate or product achievement. Evidence and exports excluded from paid payload."}
    write(OUTPUT / "ledger.json", ledger)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=WORK / "source_manifest.json")
    parser.add_argument("--materials", type=int, nargs="+", default=[10, 215])
    parser.add_argument("--all", action="store_true", help="Explicitly select the full cohort")
    parser.add_argument("--export", action="store_true", help="Explicitly materialize source-free float32 native NPY files")
    parser.add_argument("--decode-only", action="store_true", help="Use paid headers and JXL only; requires --export")
    parser.add_argument("--timeout-sec", type=int, default=300)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    codecs = codec_identity(args.timeout_sec)
    if args.decode_only:
        if not args.export or args.all:
            parser.error("--decode-only requires --export and explicit --materials")
        for material in args.materials:
            print(json.dumps(export_native(OUTPUT / f"mat_{material:03d}", args.timeout_sec)), flush=True)
        return
    frozen = subprocess.check_output(["git", "show", f"{PROTOCOL}:docs/research/20261230-k2-scene-capacity.md"], cwd=ROOT)
    manifest = read(args.manifest)
    manifest_sha = sha(args.manifest)
    code_sha = sha(__file__)
    paid_source = OUTPUT / "decoder_source.py"
    if paid_source.exists() and sha(paid_source) != code_sha:
        raise ValueError("Paid source changed; preserve existing evidence before a new version")
    paid_source.write_bytes(Path(__file__).read_bytes())
    identity = {"source_manifest_sha256": manifest_sha, "encoder_source_sha256": code_sha,
                "config_sha256": hashlib.sha256(packed(CONFIG)).hexdigest(),
                "codec_sha256": CODEC_SHA, "protocol_sha256": hashlib.sha256(frozen).hexdigest()}
    selected = {item["material"]: item for item in manifest["materials"]}
    materials = sorted(selected) if args.all else args.materials
    for material in materials:
        item = selected[material]
        source_path = Path(item["path"])
        if sha(source_path) != item["sha256"]:
            raise ValueError(f"Frozen source SHA mismatch {source_path}")
        source = np.load(source_path, mmap_mode="r")
        if list(source.shape) != item["native_shape"] or source.dtype != np.float32:
            raise ValueError("Frozen native shape/type mismatch")
        directory = OUTPUT / f"mat_{material:03d}"
        directory.mkdir(exist_ok=True)
        field_identity = dict(identity, source_sha256=item["sha256"])
        fields = [encode_field(source, item, channel, directory, field_identity, args.timeout_sec)
                  for channel in range(9)]
        header = dict(identity, material=material, group=item["group"],
                      native_shape=item["native_shape"], source_sha256=item["sha256"],
                      binding={key: item[key] for key in ("binding_sha256", "alpha_mode",
                               "alpha_cutoff", "double_sided", "transmission",
                               "emissive_factor", "emissive_source_image", "extra_extensions")},
                      fields=[{key: field[key] for key in ("channel", "semantic", "file",
                              "sha256", "bytes", "q16_sha256")} for field in fields])
        write(directory / "material.json", header)
        del source
        if args.export:
            export_native(directory, args.timeout_sec)
        ledger = cohort_directory(manifest_sha, code_sha, codecs)
        print(json.dumps(ledger), flush=True)
    write(OUTPUT / "last_run.json", {"identity": identity, "materials": materials,
          "seconds": time.monotonic() - started, "native_export_requested": args.export,
          "disk_free_B": shutil.disk_usage(OUTPUT).free})


if __name__ == "__main__":
    main()
