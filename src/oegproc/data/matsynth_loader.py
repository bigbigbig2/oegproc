"""Zero-Leakage MatSynth SVBRDF Tar Loader (`oegproc.data.matsynth_loader`).

Enforces two non-negotiable physical & governance invariants on every crop:
  1. DirectX -> OpenGL Tangent-Normal Handedness Conversion:
     MatSynth `.normal_dx.png` stores DirectX (`+X` right, `+Y` down) normals;
     this loader flips the Green channel in exact `uint8` domain (`G_gl = 255 - G_dx`)
     so all 9-channel `(H, W, 9)` uint8 tensors and float32 SVBRDF dicts conform to
     glTF 2.0 / OpenGL right-handed `+Y`-up MikkTSpace (`Judge V3` & `v4_fixtures`).
  2. Benchmark Blacklist Firewall:
     Every tar entry prefix, `meta.json['name']`, and optional raw image SHA-256 is
     checked against `assert_not_blacklisted` before returning a single pixel.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from oegproc import paths
from oegproc.data.blacklist import assert_not_blacklisted

MATSYNTH_TAGS: Tuple[str, ...] = ("global", "q0", "q1", "q2", "q3")
MATSYNTH_EXTS: Tuple[str, ...] = (
    "basecolor.png",
    "normal_dx.png",
    "ao.png",
    "roughness.png",
    "metallic.png",
    "opacity.png",
    "meta.json",
)


@dataclass(frozen=True)
class MatSynthCropRecord:
    """Metadata index entry for one 512x512 SVBRDF crop inside a read-only MatSynth `.tar`."""

    split: str
    tar_name: str
    tar_path: Path
    prefix: str
    material_name: str
    tag: str


def convert_directx_normal_u8_to_opengl(
    normal_dx_u8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flip DirectX (`+Y`-down) `uint8` normal map into OpenGL (`+Y`-up) `uint8` & unit `float32`.

    Returns `(nx_gl_u8, ny_gl_u8, nx_f32, ny_f32)` where `ny_gl_u8 == 255 - normal_dx_u8[..., 1]`
    and `(nx_f32, ny_f32)` belong to a unit-normalized 3D tangent normal `(nx, ny, nz > 0)`.
    """
    arr = np.asarray(normal_dx_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 2:
        raise ValueError(f"Expected DirectX normal array of shape (H, W, >=2) uint8, got {arr.shape}")

    nx_u8 = np.ascontiguousarray(arr[..., 0], dtype=np.uint8)
    ny_gl_u8 = np.ascontiguousarray((255 - arr[..., 1].astype(np.int32)).astype(np.uint8))

    nx_raw = (nx_u8.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    ny_raw = (ny_gl_u8.astype(np.float32) / np.float32(255.0)) * np.float32(2.0) - np.float32(1.0)
    nz_raw = np.sqrt(np.maximum(np.float32(1.0) - nx_raw * nx_raw - ny_raw * ny_raw, np.float32(1e-6)))
    inv_len = np.float32(1.0) / np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)

    nx_f32 = np.clip(nx_raw * inv_len, -0.98, 0.98).astype(np.float32)
    ny_f32 = np.clip(ny_raw * inv_len, -0.98, 0.98).astype(np.float32)
    return nx_u8, ny_gl_u8, nx_f32, ny_f32


def get_split_tar_paths(split: str, *, dataset_dir: Optional[Path] = None) -> List[Path]:
    """Return sorted `.tar` paths for `split in {'train', 'test'}`."""
    if dataset_dir is not None:
        base = Path(dataset_dir)
    elif split == "train":
        base = paths.MATSYNTH_TRAIN_DIR
    elif split == "test":
        base = paths.MATSYNTH_TEST_DIR
    else:
        raise ValueError(f"Unknown MatSynth split {split!r}; expected 'train' or 'test'")

    tars = sorted(base.glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"No MatSynth .tar files found in {base}")
    return tars


def scan_matsynth_split(
    split: str,
    *,
    dataset_dir: Optional[Path] = None,
    enforce_blacklist: bool = True,
) -> List[MatSynthCropRecord]:
    """Scan all `.meta.json` headers in `split`, verifying schema completeness and zero benchmark leakage."""
    tars = get_split_tar_paths(split, dataset_dir=dataset_dir)
    records: List[MatSynthCropRecord] = []

    for tp in tars:
        with tarfile.open(tp, mode="r") as tf:
            member_names = {m.name for m in tf.getmembers() if m.isfile()}
            meta_members = sorted(n for n in member_names if n.endswith(".meta.json"))
            for mn in meta_members:
                prefix = mn[: -len(".meta.json")]
                for req_ext in MATSYNTH_EXTS:
                    full_entry = f"{prefix}.{req_ext}"
                    if full_entry not in member_names:
                        raise ValueError(f"Incomplete MatSynth crop {prefix!r} in {tp.name}: missing {full_entry}")

                f_obj = tf.extractfile(mn)
                if f_obj is None:
                    raise ValueError(f"Unable to read {mn} from {tp.name}")
                meta = json.loads(f_obj.read().decode("utf-8"))
                mat_name = str(meta["name"])
                tag = str(meta.get("tag", ""))

                if enforce_blacklist:
                    assert_not_blacklisted(prefix)
                    assert_not_blacklisted(mat_name)

                records.append(
                    MatSynthCropRecord(
                        split=split,
                        tar_name=tp.name,
                        tar_path=tp,
                        prefix=prefix,
                        material_name=mat_name,
                        tag=tag,
                    )
                )
    return records


def _decode_png_bytes(png_bytes: bytes, expected_mode: str) -> np.ndarray:
    with Image.open(io.BytesIO(png_bytes)) as im:
        if im.mode != expected_mode:
            im = im.convert(expected_mode)
        return np.asarray(im, dtype=np.uint8)


def unpack_matsynth_crop_bytes(
    *,
    meta_bytes: bytes,
    basecolor_png: bytes,
    normal_dx_png: bytes,
    ao_png: bytes,
    roughness_png: bytes,
    metallic_png: bytes,
    opacity_png: bytes,
    prefix: str = "",
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Decode one MatSynth 9-channel crop from raw PNG bytes with mandatory blacklist & DX->GL normal flip."""
    meta = json.loads(meta_bytes.decode("utf-8"))
    mat_name = str(meta["name"])
    if prefix:
        assert_not_blacklisted(prefix)
    assert_not_blacklisted(mat_name)

    if verify_hashes:
        for blob in (basecolor_png, normal_dx_png, ao_png, roughness_png, metallic_png, opacity_png):
            assert_not_blacklisted(mat_name, sha256_hex=hashlib.sha256(blob).hexdigest())

    alb_u8 = _decode_png_bytes(basecolor_png, "RGB")
    nrm_dx_u8 = _decode_png_bytes(normal_dx_png, "RGB")
    ao_u8 = _decode_png_bytes(ao_png, "L")
    rgh_u8 = _decode_png_bytes(roughness_png, "L")
    met_u8 = _decode_png_bytes(metallic_png, "L")
    aux_u8 = _decode_png_bytes(opacity_png, "L")

    H, W = alb_u8.shape[:2]
    for arr in (nrm_dx_u8, ao_u8, rgh_u8, met_u8, aux_u8):
        if arr.shape[:2] != (H, W):
            raise ValueError(f"Mismatched channel resolution in MatSynth crop {mat_name!r}: {arr.shape} vs {(H, W)}")

    nx_u8, ny_gl_u8, nx_f32, ny_f32 = convert_directx_normal_u8_to_opengl(nrm_dx_u8)

    raw_u8 = np.empty((H, W, 9), dtype=np.uint8)
    raw_u8[..., 0:3] = alb_u8
    raw_u8[..., 3] = nx_u8
    raw_u8[..., 4] = ny_gl_u8
    raw_u8[..., 5] = ao_u8
    raw_u8[..., 6] = rgh_u8
    raw_u8[..., 7] = met_u8
    raw_u8[..., 8] = aux_u8

    maps_f32 = {
        "albedo": (alb_u8.astype(np.float32) / np.float32(255.0)),
        "nx": nx_f32,
        "ny": ny_f32,
        "ao": (ao_u8.astype(np.float32) / np.float32(255.0)),
        "rough": np.clip(rgh_u8.astype(np.float32) / np.float32(255.0), 0.03, 1.0),
        "metal": (met_u8.astype(np.float32) / np.float32(255.0)),
        "aux": (aux_u8.astype(np.float32) / np.float32(255.0)),
    }

    return {
        "material_name": mat_name,
        "tag": str(meta.get("tag", "")),
        "prefix": prefix,
        "raw_u8": raw_u8,
        "maps": maps_f32,
    }


def load_matsynth_crop(
    tar_path: Path,
    prefix: str,
    *,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Load a single crop `prefix` (e.g. `'00000_global'`) from `tar_path`."""
    assert_not_blacklisted(prefix)
    with tarfile.open(tar_path, mode="r") as tf:
        blobs: Dict[str, bytes] = {}
        for ext in MATSYNTH_EXTS:
            member_name = f"{prefix}.{ext}"
            f_obj = tf.extractfile(member_name)
            if f_obj is None:
                raise KeyError(f"Missing {member_name!r} in {tar_path}")
            blobs[ext] = f_obj.read()

    return unpack_matsynth_crop_bytes(
        meta_bytes=blobs["meta.json"],
        basecolor_png=blobs["basecolor.png"],
        normal_dx_png=blobs["normal_dx.png"],
        ao_png=blobs["ao.png"],
        roughness_png=blobs["roughness.png"],
        metallic_png=blobs["metallic.png"],
        opacity_png=blobs["opacity.png"],
        prefix=prefix,
        verify_hashes=verify_hashes,
    )


def iter_matsynth_crops(
    split: str = "train",
    *,
    tags: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    dataset_dir: Optional[Path] = None,
    verify_hashes: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream decoded OpenGL-normal 9-channel MatSynth crops sequentially from `.tar` archives."""
    allowed_tags = set(tags) if tags is not None else None
    tars = get_split_tar_paths(split, dataset_dir=dataset_dir)
    yielded = 0

    for tp in tars:
        with tarfile.open(tp, mode="r") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            prefixes = sorted(n[: -len(".meta.json")] for n in members if n.endswith(".meta.json"))
            for pfx in prefixes:
                meta_bytes = tf.extractfile(members[f"{pfx}.meta.json"]).read()  # type: ignore[union-attr]
                meta_preview = json.loads(meta_bytes.decode("utf-8"))
                if allowed_tags is not None and str(meta_preview.get("tag", "")) not in allowed_tags:
                    continue
                item = unpack_matsynth_crop_bytes(
                    meta_bytes=meta_bytes,
                    basecolor_png=tf.extractfile(members[f"{pfx}.basecolor.png"]).read(),  # type: ignore[union-attr]
                    normal_dx_png=tf.extractfile(members[f"{pfx}.normal_dx.png"]).read(),  # type: ignore[union-attr]
                    ao_png=tf.extractfile(members[f"{pfx}.ao.png"]).read(),  # type: ignore[union-attr]
                    roughness_png=tf.extractfile(members[f"{pfx}.roughness.png"]).read(),  # type: ignore[union-attr]
                    metallic_png=tf.extractfile(members[f"{pfx}.metallic.png"]).read(),  # type: ignore[union-attr]
                    opacity_png=tf.extractfile(members[f"{pfx}.opacity.png"]).read(),  # type: ignore[union-attr]
                    prefix=pfx,
                    verify_hashes=verify_hashes,
                )
                item["split"] = split
                item["tar_name"] = tp.name
                yield item
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
