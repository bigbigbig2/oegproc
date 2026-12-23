"""Centralized filesystem & hardware lock paths for OEG-PROC v4.

Keeps large checkpoints, static bundles, compiled scene archives, and scratch
probe workspaces strictly out-of-tree on `E:\\oegproc_v4_artifacts` while mounting
read-only evaluation fixtures via zero-copy NTFS junctions under `data_fixtures/`.
Zero PyTorch import at module load time.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Final, Tuple

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SRC_ROOT: Final[Path] = REPO_ROOT / "src"
CSRC_DIR: Final[Path] = REPO_ROOT / "csrc"
RUNTIME_WGSL_DIR: Final[Path] = REPO_ROOT / "runtime_wgsl"
PROBES_DIR: Final[Path] = REPO_ROOT / "probes"
BENCHMARKS_DIR: Final[Path] = REPO_ROOT / "benchmarks"

V4_SOURCES_JSON: Final[Path] = BENCHMARKS_DIR / "v4_sources.json"
V4_INPUTS_JSON: Final[Path] = BENCHMARKS_DIR / "v4_inputs.json"
BC_TAIL_BASELINE_JSON: Final[Path] = BENCHMARKS_DIR / "bc_tail_hardware_baseline.json"

DATA_FIXTURES_DIR: Final[Path] = Path(
    os.environ.get("OEGPROC_FIXTURES_ROOT", str(REPO_ROOT / "data_fixtures"))
)
V4_FIXTURES_DIR: Final[Path] = DATA_FIXTURES_DIR / "v4"
R0_FIXTURES_DIR: Final[Path] = DATA_FIXTURES_DIR / "r0"

ARTIFACTS_ROOT: Final[Path] = Path(
    os.environ.get("OEGPROC_ARTIFACTS_ROOT", r"E:\oegproc_v4_artifacts")
)
PRIOR_CHECKPOINTS_DIR: Final[Path] = ARTIFACTS_ROOT / "prior_checkpoints"
STATIC_BUNDLES_DIR: Final[Path] = ARTIFACTS_ROOT / "static_bundles"
GATE_REPORTS_DIR: Final[Path] = ARTIFACTS_ROOT / "gate_reports"
SCENE_PAKS_DIR: Final[Path] = ARTIFACTS_ROOT / "scene_paks"
TMP_GPU_PROBES_DIR: Final[Path] = ARTIFACTS_ROOT / "tmp_gpu_probes"

MATSYNTH_CACHE_ROOT: Final[Path] = Path(
    os.environ.get("OEGPROC_MATSYNTH_ROOT", r"E:\oegproc_v22_backup\data_cache")
)
MATSYNTH_TRAIN_DIR: Final[Path] = MATSYNTH_CACHE_ROOT / "shards_train"
MATSYNTH_TEST_DIR: Final[Path] = MATSYNTH_CACHE_ROOT / "shards_test"

KHRONOS5_GLB_PATHS: Final[Dict[str, Path]] = {
    "DamagedHelmet": Path(r"E:\oegproc_v22_backup\khronos_eval\DamagedHelmet.glb"),
    "Lantern": Path(r"E:\oegproc_v22_backup\khronos_eval\Lantern.glb"),
    "ToyCar": Path(r"E:\oegproc_v22_backup\khronos_eval\ToyCar.glb"),
    "AntiqueCamera": Path(r"E:\oegproc_v22_backup\khronos_eval\AntiqueCamera.glb"),
    "ABeautifulGame": Path(r"D:\models\abeautifulgame_source_and_3tier_glbs\ABeautifulGame_source.glb"),
}
BISTRO_GLTF_PATH: Final[Path] = Path(r"D:\models\niagara_bistro-master\bistro.gltf")

GPU_LOCK_PATH: Final[Path] = Path.home() / ".eengine" / "gpu-lock.json"


def ensure_artifacts_dirs() -> Tuple[Path, ...]:
    """Create out-of-tree artifact subdirectories on E: if missing."""
    dirs = (
        PRIOR_CHECKPOINTS_DIR,
        STATIC_BUNDLES_DIR,
        GATE_REPORTS_DIR,
        SCENE_PAKS_DIR,
        TMP_GPU_PROBES_DIR,
    )
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs
