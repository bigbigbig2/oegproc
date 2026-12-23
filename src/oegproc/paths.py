"""Unified single-root filesystem & hardware lock paths for OEG-PROC v4.

All code, virtual environment (`.venv/`), read-only locked datasets (`datasets/`),
and writable evaluation/training outputs (`artifacts/`) reside cohesively under
a single self-contained project root (`REPO_ROOT`, e.g. `E:\\oegproc_v4`) with
zero cross-drive path scatter and zero PyTorch import at module load time.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Final, Tuple

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SRC_ROOT: Final[Path] = REPO_ROOT / "src"
CSRC_DIR: Final[Path] = REPO_ROOT / "csrc"
DOCS_DIR: Final[Path] = REPO_ROOT / "docs"
SCRIPTS_DIR: Final[Path] = REPO_ROOT / "scripts"
TESTS_DIR: Final[Path] = REPO_ROOT / "tests"
RUNTIME_WGSL_DIR: Final[Path] = REPO_ROOT / "runtime_wgsl"
PROBES_DIR: Final[Path] = REPO_ROOT / "probes"
BENCHMARKS_DIR: Final[Path] = REPO_ROOT / "benchmarks"

VENV_DIR: Final[Path] = REPO_ROOT / ".venv"
VENV_PYTHON: Final[Path] = VENV_DIR / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python"
)

V4_SOURCES_JSON: Final[Path] = BENCHMARKS_DIR / "v4_sources.json"
V4_INPUTS_JSON: Final[Path] = BENCHMARKS_DIR / "v4_inputs.json"
BC_TAIL_BASELINE_JSON: Final[Path] = BENCHMARKS_DIR / "bc_tail_hardware_baseline.json"

DATASETS_ROOT: Final[Path] = Path(
    os.environ.get("OEGPROC_DATASETS_ROOT", str(REPO_ROOT / "datasets"))
)
DATA_FIXTURES_DIR: Final[Path] = DATASETS_ROOT / "v4_fixtures"
V4_FIXTURES_DIR: Final[Path] = DATA_FIXTURES_DIR / "v4"
R0_FIXTURES_DIR: Final[Path] = DATA_FIXTURES_DIR / "r0"

MATSYNTH_TRAIN_DIR: Final[Path] = DATASETS_ROOT / "matsynth_train"
MATSYNTH_TEST_DIR: Final[Path] = DATASETS_ROOT / "matsynth_test"

KHRONOS5_DIR: Final[Path] = DATASETS_ROOT / "khronos5"
KHRONOS5_GLB_PATHS: Final[Dict[str, Path]] = {
    "DamagedHelmet": KHRONOS5_DIR / "DamagedHelmet.glb",
    "Lantern": KHRONOS5_DIR / "Lantern.glb",
    "ToyCar": KHRONOS5_DIR / "ToyCar.glb",
    "AntiqueCamera": KHRONOS5_DIR / "AntiqueCamera.glb",
    "ABeautifulGame": KHRONOS5_DIR / "ABeautifulGame_source.glb",
}

BISTRO_DIR: Final[Path] = DATASETS_ROOT / "bistro"
BISTRO_GLTF_PATH: Final[Path] = BISTRO_DIR / "bistro.gltf"

ARTIFACTS_ROOT: Final[Path] = Path(
    os.environ.get("OEGPROC_ARTIFACTS_ROOT", str(REPO_ROOT / "artifacts"))
)
PRIOR_CHECKPOINTS_DIR: Final[Path] = ARTIFACTS_ROOT / "prior_checkpoints"
STATIC_BUNDLES_DIR: Final[Path] = ARTIFACTS_ROOT / "static_bundles"
GATE_REPORTS_DIR: Final[Path] = ARTIFACTS_ROOT / "gate_reports"
SCENE_PAKS_DIR: Final[Path] = ARTIFACTS_ROOT / "scene_paks"
TMP_GPU_PROBES_DIR: Final[Path] = ARTIFACTS_ROOT / "tmp_probes"

GPU_LOCK_PATH: Final[Path] = Path.home() / ".eengine" / "gpu-lock.json"


def ensure_artifacts_dirs() -> Tuple[Path, ...]:
    """Create local artifact subdirectories under `REPO_ROOT / 'artifacts'` if missing."""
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
