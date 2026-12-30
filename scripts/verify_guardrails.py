"""Read-only environment, ABI and recursive static guardrails for foundation and Stage 2+."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from oegproc import paths
from scripts.check_algorithm_sources import check_sources


EXPECTED_JUDGE_SHA256 = "2d759fd55ead6bdb50af867b1ce1b1906a044b202320ce0b84ffe7d78df40cb3"
EXPECTED_BC_TAIL_SHA256 = "557eaab53ed5fc0c1f5176a90bb02e74d907d3cfdef68a3c40e7a19484fd93ae"

BANNED_PRODUCTION_TOKENS = (
    # Sealed Judge / evaluation fixture backdoors
    "judge_v3",
    "evaluate_svbrdf_judge_v3",
    "extract_phase_lock_mask",
    "load_v4_fixture",
    "datasets/",
    "datasets\\",
    "benchmarks/",
    # Permanently retired pixel-domain block DCT residual streams
    "op7f",
    "op7r",
    # Forbidden cross-repository / legacy archive coupling
    "eengine - 副本",
    "d:/code/eengine",
    "d:\\code\\eengine",
    "oegproc_legacy_archive",
    # Benchmark & test asset literal name branching
    "damagedhelmet",
    "antiquecamera",
    "abeautifulgame",
    "wetfloorsign",
    "denim_fabric",
    "quatrefoil_jacquard",
    "fine_grained_wood",
    "brown_leather",
    "mud_cracked_dry",
    "rock_pitted_mossy",
    "rusty_painted_metal",
    "can_rusted",
    "old_drill_press",
    "retro_multimeter",
    "vintage_radio",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def production_source_files(root: Path | None = None) -> list[Path]:
    """Recursively enumerate all production Python, C/C++20 and WGSL sources.

    Excludes only `oegproc/paths.py`, `oegproc/judge/` and `oegproc/data/` (which
    own dataset manifests and sealed evaluation modules). Newly added Stage 2+
    files under `src/oegproc/prior/`, `src/oegproc/codec/`, `csrc/` and
    `runtime_wgsl/` are automatically covered.
    """
    base = (root or paths.REPO_ROOT).resolve()
    collected: list[Path] = []

    pkg_dir = base / "src" / "oegproc"
    if pkg_dir.is_dir():
        for path in pkg_dir.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            rel_parts = path.relative_to(pkg_dir).parts
            if rel_parts == ("paths.py",) or rel_parts[0] in ("judge", "data"):
                continue
            collected.append(path)

    csrc_dir = base / "csrc"
    if csrc_dir.is_dir():
        for path in csrc_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in (".c", ".cpp", ".cc", ".h", ".hpp"):
                collected.append(path)

    wgsl_dir = base / "runtime_wgsl"
    if wgsl_dir.is_dir():
        for path in wgsl_dir.rglob("*.wgsl"):
            if path.is_file():
                collected.append(path)

    return sorted(collected)


def verify_seals() -> dict:
    judge = paths.SRC_ROOT / "oegproc" / "judge" / "judge_v3.py"
    bc_tail = paths.RUNTIME_WGSL_DIR / "bc7_bc5_multimode_tail.wgsl"
    judge_sha = _sha256(judge)
    bc_sha = _sha256(bc_tail)
    return {
        "judge_v3": {"bytes": judge.stat().st_size, "sha256": judge_sha,
                     "passed": judge_sha == EXPECTED_JUDGE_SHA256},
        "bc_tail": {"bytes": bc_tail.stat().st_size, "sha256": bc_sha,
                    "passed": bc_sha == EXPECTED_BC_TAIL_SHA256},
    }


def _exact_package_file(value, expected: Path) -> bool:
    """Do not accept an unrelated DLL just because its basename is correct."""
    if not isinstance(value, (str, os.PathLike)) or not value:
        return False
    try:
        actual = Path(value)
        return actual.is_file() and expected.is_file() and actual.resolve() == expected.resolve()
    except (OSError, ValueError, TypeError):
        return False


def verify_production_paths() -> dict:
    library = paths.SRC_ROOT / "oegproc" / "oegproc_asset.dll"
    kernel = paths.SRC_ROOT / "oegproc" / "oegproc_kernel.dll"
    expected_library = paths.REPO_ROOT / "src" / "oegproc" / "oegproc_asset.dll"
    expected_kernel = paths.REPO_ROOT / "src" / "oegproc" / "oegproc_kernel.dll"
    loader = __import__("oegproc.asset", fromlist=["asset_library_path"]).asset_library_path()
    return {
        "asset_library": str(library),
        "kernel_library": str(kernel),
        "exists": library.is_file() and kernel.is_file(),
        "package_owned": _exact_package_file(library, expected_library) and _exact_package_file(kernel, expected_kernel),
        "loader_path": str(loader),
        "loader_owned": _exact_package_file(loader, expected_library),
    }


def verify_python_isolation() -> dict:
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR) as directory:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        code = (
            "import json; from oegproc import paths; "
            "from oegproc.asset import asset_library_path; "
            "print(json.dumps({'root': str(paths.REPO_ROOT), 'library': str(asset_library_path())}))"
        )
        proc = subprocess.run(
            [str(paths.VENV_PYTHON), "-B", "-c", code],
            cwd=directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    payload = json.loads(proc.stdout)
    return {
        "passed": payload.get("root") == str(paths.REPO_ROOT) and _exact_package_file(payload.get("library"), paths.REPO_ROOT / "src" / "oegproc" / "oegproc_asset.dll"),
        "stdout": proc.stdout.strip(),
    }


def verify_static_production_paths(root: Path | None = None) -> dict:
    base = (root or paths.REPO_ROOT).resolve()
    files = production_source_files(base)
    violations = []
    for path in files:
        text = path.read_text("utf-8")
        low = text.lower()
        for token in BANNED_PRODUCTION_TOKENS:
            if token in low:
                violations.append(f"{path.relative_to(base).as_posix()}: {token}")
    return {
        "passed": bool(files) and not violations,
        "scanned_count": len(files),
        "violations": violations,
    }


def verify_guardrails() -> dict:
    errors, pending = check_sources(paths.REPO_ROOT, strict=False)
    seals = verify_seals()
    production = verify_production_paths()
    isolation = verify_python_isolation()
    static = verify_static_production_paths()
    passed = (
        not errors
        and all(item["passed"] for item in seals.values())
        and production["exists"]
        and production["package_owned"]
        and production["loader_owned"]
        and isolation["passed"]
        and static["passed"]
    )
    return {
        "passed": passed,
        "source_errors": errors,
        "pending_algorithm_reviews": pending,
        "seals": seals,
        "production": production,
        "python_isolation": isolation,
        "static_production_paths": static,
    }


if __name__ == "__main__":
    report = verify_guardrails()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)
