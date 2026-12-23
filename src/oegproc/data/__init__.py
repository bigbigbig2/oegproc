"""Zero-Leakage Data Loaders & Benchmark Blacklist Firewall (`oegproc.data`)."""
from __future__ import annotations

from oegproc.data.blacklist import (
    BANNED_COMPACT_STEMS,
    assert_not_blacklisted,
    is_blacklisted,
    load_benchmark_hashes,
)
from oegproc.data.matsynth_loader import (
    MATSYNTH_EXTS,
    MATSYNTH_TAGS,
    MatSynthCropRecord,
    convert_directx_normal_u8_to_opengl,
    get_split_tar_paths,
    iter_matsynth_crops,
    load_matsynth_crop,
    scan_matsynth_split,
    unpack_matsynth_crop_bytes,
)
from oegproc.data.v4_fixtures import (
    LITMUS_4_FIXTURES,
    list_v4_fixture_names,
    load_v4_fixture,
    load_v4_inputs_manifest,
    raw9_u8_to_svbrdf_maps,
)

__all__ = [
    "BANNED_COMPACT_STEMS",
    "LITMUS_4_FIXTURES",
    "MATSYNTH_EXTS",
    "MATSYNTH_TAGS",
    "MatSynthCropRecord",
    "assert_not_blacklisted",
    "convert_directx_normal_u8_to_opengl",
    "get_split_tar_paths",
    "is_blacklisted",
    "iter_matsynth_crops",
    "list_v4_fixture_names",
    "load_benchmark_hashes",
    "load_matsynth_crop",
    "load_v4_fixture",
    "load_v4_inputs_manifest",
    "raw9_u8_to_svbrdf_maps",
    "scan_matsynth_split",
    "unpack_matsynth_crop_bytes",
]
