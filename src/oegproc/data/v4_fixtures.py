"""Read-Only Frozen V4 Evaluation Fixture Loader (`oegproc.data.v4_fixtures`)."""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from oegproc import paths

LITMUS_4_FIXTURES: Tuple[str, ...] = (
    "denim_fabric",
    "mud_cracked_dry_03",
    "WetFloorSign_01_0",
    "old_drill_press_0",
)


@functools.lru_cache(maxsize=1)
def load_v4_inputs_manifest() -> Dict[str, Dict[str, Any]]:
    """Load `benchmarks/v4_inputs.json` containing frozen SHA-256 seals and topology metadata."""
    if not paths.V4_INPUTS_JSON.is_file():
        raise FileNotFoundError(f"Missing V4 inputs manifest: {paths.V4_INPUTS_JSON}")
    return json.loads(paths.V4_INPUTS_JSON.read_text("utf-8"))


def list_v4_fixture_names() -> List[str]:
    """Return canonical list of all 16 frozen 512x512 V4 benchmark window names."""
    return list(load_v4_inputs_manifest().keys())


def raw9_u8_to_svbrdf_maps(raw_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert `(H, W, 9)` uint8 tensor into `Judge V3` float32 SVBRDF map dictionary."""
    arr = np.asarray(raw_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 9:
        raise ValueError(f"Expected (H, W, 9) uint8 tensor, got {arr.shape}")
    f = arr.astype(np.float32) / np.float32(255.0)
    return {
        "albedo": np.clip(f[..., 0:3], 0.0, 1.0),
        "nx": np.clip(f[..., 3] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ny": np.clip(f[..., 4] * np.float32(2.0) - np.float32(1.0), -0.98, 0.98),
        "ao": np.clip(f[..., 5], 0.0, 1.0),
        "rough": np.clip(f[..., 6], 0.03, 1.0),
        "metal": np.clip(f[..., 7], 0.0, 1.0),
        "aux": np.clip(f[..., 8], 0.0, 1.0),
    }


def load_v4_fixture(name: str, *, verify_sha256: bool = True) -> Dict[str, Any]:
    """Load one frozen `512x512` `.npz` evaluation window from `datasets/v4_fixtures/v4/`."""
    manifest = load_v4_inputs_manifest()
    if name not in manifest:
        raise KeyError(f"Unknown V4 fixture {name!r}; valid names: {sorted(manifest)}")
    meta = manifest[name]
    npz_path: Path = paths.V4_FIXTURES_DIR / f"{name}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing frozen V4 fixture file: {npz_path}")

    raw_bytes = npz_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if verify_sha256 and actual_sha != meta["fixture_sha256"]:
        raise ValueError(
            f"SHA-256 seal mismatch on {npz_path}: got {actual_sha}, expected {meta['fixture_sha256']}"
        )

    with np.load(npz_path, allow_pickle=False) as z:
        raw_u8 = z["raw"].copy()
        active = z["active"].astype(bool).copy()
        pairs = z["pairs"].astype(np.float32).copy()
        mirror = z["mirror"].astype(np.float32).copy()
        geom_bytes = z["geometry"].tobytes()

    return {
        "name": name,
        "sha256": actual_sha,
        "metadata": dict(meta),
        "raw_u8": raw_u8,
        "maps": raw9_u8_to_svbrdf_maps(raw_u8),
        "active": active,
        "pairs": pairs,
        "mirror": mirror,
        "geometry_bytes": geom_bytes,
    }
