"""Benchmark Zero-Leakage Firewall & Asset Blacklist (`oegproc.data.blacklist`).

Blocks all evaluation benchmark materials, 3D meshes, obfuscated aliases, and
raw file hashes across:
  - `V4` 9 Poly Haven blind SVBRDF/prop sources (`benchmarks/v4_sources.json`)
  - `V4` 16 frozen 512x512 windows & `R0` 3 complex industrial props (`benchmarks/v4_inputs.json`)
  - `Khronos 5` official 2K GLB evaluation scenes (`DamagedHelmet`, `Lantern`,
    `ToyCar`, `AntiqueCamera`, `ABeautifulGame`)
  - `Zeux / Amazon Lumberyard Bistro` 145-material full scene (`bistro`)
"""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import FrozenSet, Optional, Set, Tuple, Union

from oegproc import paths

# Canonical compacted (lowercase alphanumeric-only) stems for all 18 benchmark assets/scenes
BANNED_COMPACT_STEMS: Tuple[str, ...] = (
    # V4 9 Poly Haven blind sources
    "denimfabric",
    "quatrefoiljacquardfabric",
    "quatrefoiljacquard",
    "finegrainedwood",
    "brownleather",
    "mudcrackeddry03",
    "mudcrackeddry",
    "rockpittedmossy",
    "rustypaintedmetal",
    "wetfloorsign01",
    "wetfloorsign",
    "canrusted",
    # R0 3 Poly Haven industrial props
    "olddrillpress",
    "retromultimeter",
    "vintageradiotransceiver",
    # Khronos 5 official 2K scenes
    "damagedhelmet",
    "khronoslantern",
    "lantern",
    "toycar",
    "antiquecamera",
    "abeautifulgame",
    # Zeux / Lumberyard Bistro 145-material scene
    "zeuxbistro",
    "lumberyardbistro",
    "amazonbistro",
    "bistro",
)

# Verified non-PolyHaven MatSynth catalog items (CGBookcase #002, ShareTextures #021)
# carrying distinct third-party vendor prefix and 3-digit serial number.
_THIRD_PARTY_CATALOG_EXEMPTION_RE = re.compile(
    r"^(?:acg|cgbc|st|tc|ms|js)_brown_leather_\d{3}(?:_(?:global|q[0-3]))?$"
)
_POLYHAVEN_OR_BENCH_HINT_RE = re.compile(
    r"(?:polyhaven|texturehaven|(?:^|[/_\\.-])(?:ph|th)[_-]|v4_fixtures|khronos|bistro)",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=1)
def load_benchmark_hashes() -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """Return `(sha256_set, md5_set)` of all frozen benchmark files in `benchmarks/*.json`."""
    sha_set: Set[str] = set()
    md5_set: Set[str] = set()

    if paths.V4_SOURCES_JSON.is_file():
        src_obj = json.loads(paths.V4_SOURCES_JSON.read_text("utf-8"))
        for files_map in src_obj.values():
            if isinstance(files_map, dict):
                for meta in files_map.values():
                    if isinstance(meta, dict):
                        if "sha256" in meta:
                            sha_set.add(str(meta["sha256"]).lower())
                        if "md5" in meta:
                            md5_set.add(str(meta["md5"]).lower())

    if paths.V4_INPUTS_JSON.is_file():
        inp_obj = json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))
        for meta in inp_obj.values():
            if isinstance(meta, dict) and "fixture_sha256" in meta:
                sha_set.add(str(meta["fixture_sha256"]).lower())

    return frozenset(sha_set), frozenset(md5_set)


def _strip_known_map_and_ext_suffixes(leaf: str) -> str:
    s = leaf.strip().lower()
    # Strip known file extensions (including compound tar entry suffixes like `.basecolor.png`)
    for ext in (
        ".meta.json",
        ".basecolor.png",
        ".normal_dx.png",
        ".nor_gl.png",
        ".nor_gl.jpg",
        ".roughness.png",
        ".metallic.png",
        ".opacity.png",
        ".ao.png",
        ".arm.png",
        ".arm.jpg",
        ".diff.jpg",
        ".diffuse.jpg",
        ".oprc.pak",
        ".npz",
        ".glb",
        ".gltf",
        ".bin",
        ".png",
        ".jpg",
        ".jpeg",
        ".exr",
        ".tif",
        ".tiff",
        ".webp",
    ):
        if s.endswith(ext):
            s = s[: -len(ext)]
            break
    return s


def is_blacklisted(
    name_or_path: Union[str, Path],
    *,
    sha256_hex: Optional[str] = None,
    md5_hex: Optional[str] = None,
) -> bool:
    """Return `True` if `name_or_path` or its content digest belongs to any benchmark test set."""
    sha_set, md5_set = load_benchmark_hashes()
    if sha256_hex and sha256_hex.strip().lower() in sha_set:
        return True
    if md5_hex and md5_hex.strip().lower() in md5_set:
        return True

    raw_str = str(name_or_path).strip()
    if not raw_str:
        return False

    norm_slashes = raw_str.replace("\\", "/")
    leaf = norm_slashes.rsplit("/", 1)[-1]
    base_id = _strip_known_map_and_ext_suffixes(leaf)

    # Permit verified third-party numbered MatSynth catalog assets (e.g. `cgbc_brown_leather_002`)
    # strictly when no Poly Haven / TextureHaven / benchmark path hint is present.
    if _THIRD_PARTY_CATALOG_EXEMPTION_RE.match(base_id) and not _POLYHAVEN_OR_BENCH_HINT_RE.search(norm_slashes):
        return False

    compact_full = re.sub(r"[^a-z0-9]+", "", norm_slashes.lower())
    compact_base = re.sub(r"[^a-z0-9]+", "", base_id.lower())

    for banned in BANNED_COMPACT_STEMS:
        if banned in compact_base or banned in compact_full:
            return True

    return False


def assert_not_blacklisted(
    name_or_path: Union[str, Path],
    *,
    sha256_hex: Optional[str] = None,
    md5_hex: Optional[str] = None,
) -> None:
    """Raise `ValueError` immediately if `name_or_path` or its digest matches the benchmark blacklist."""
    if is_blacklisted(name_or_path, sha256_hex=sha256_hex, md5_hex=md5_hex):
        raise ValueError(
            f"Benchmark leakage firewall blocked blacklisted asset: {name_or_path!r} "
            f"(sha256={sha256_hex}, md5={md5_hex})"
        )
