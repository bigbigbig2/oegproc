"""Read-only environment, ABI and static guardrails for the foundation stages."""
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
PRODUCTION_FILES = (
    paths.SRC_ROOT / "oegproc" / "asset.py",
    paths.SRC_ROOT / "oegproc" / "gltf_io.py",
    paths.SRC_ROOT / "oegproc" / "geometry" / "compiler.py",
    paths.SRC_ROOT / "oegproc" / "geometry" / "decoder.py",
    paths.SRC_ROOT / "oegproc" / "legacy_ddna.py",
    paths.SRC_ROOT / "oegproc" / "uv" / "partition.py",
    paths.SRC_ROOT / "oegproc" / "uv" / "seam_surface.py",
)
BANNED_PRODUCTION_TOKENS = ("judge_v3", "load_v4_fixture", "datasets/", "datasets\\", "benchmarks/")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_seals() -> dict:
    judge = paths.SRC_ROOT / "oegproc" / "judge" / "judge_v3.py"
    bc_tail = paths.RUNTIME_WGSL_DIR / "bc7_bc5_multimode_tail.wgsl"
    return {
        "judge_v3": {"bytes": judge.stat().st_size, "sha256": _sha256(judge),
                     "passed": _sha256(judge) == EXPECTED_JUDGE_SHA256},
        "bc_tail": {"bytes": bc_tail.stat().st_size, "sha256": _sha256(bc_tail),
                    "passed": _sha256(bc_tail) == EXPECTED_BC_TAIL_SHA256},
    }


def verify_production_paths() -> dict:
    library = paths.SRC_ROOT / "oegproc" / "oegproc_asset.dll"
    resolved = paths.REPO_ROOT / "src" / "oegproc" / "oegproc_asset.dll"
    return {
        "asset_library": str(library),
        "exists": library.is_file(),
        "package_owned": library.resolve() == resolved.resolve() if library.exists() else False,
        "loader_path": str(__import__("oegproc.asset", fromlist=["asset_library_path"]).asset_library_path()),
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
        "passed": payload.get("root") == str(paths.REPO_ROOT) and payload.get("library", "").endswith("oegproc_asset.dll"),
        "stdout": proc.stdout.strip(),
    }


def verify_static_production_paths() -> dict:
    violations = []
    for path in PRODUCTION_FILES:
        text = path.read_text("utf-8")
        low = text.lower()
        for token in BANNED_PRODUCTION_TOKENS:
            if token in low:
                violations.append(f"{path.relative_to(paths.REPO_ROOT).as_posix()}: {token}")
    return {"passed": not violations, "violations": violations}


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
