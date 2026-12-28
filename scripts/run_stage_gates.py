"""Inspect local evidence or explicitly run one or more foundation suites."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

if __package__:
    from .check_algorithm_sources import check_sources
else:
    from check_algorithm_sources import check_sources

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from oegproc import paths

STAGE_SUITES: Dict[str, List[str]] = {
    "step1": [
        "tests/test_step1_workspace_and_fixtures.py",
    ],
    "step2": [
        "tests/test_step2_c99_safety_and_fuzz.py",
        "tests/test_step2_geometry_and_uv_physics.py",
        "tests/test_asset_pipeline.py",
    ],
    "step3": [
        "tests/test_step3_judge_and_diagnostics.py",
    ],
    "step4": [
        "tests/test_step4_webgpu_bc_and_data.py",
    ],
    "step5": [
        "tests/test_step5_abi_and_env_isolation.py",
        "tests/test_governance.py",
    ],
}

STAGE_ORDER: Tuple[str, ...] = ("step1", "step2", "step3", "step4", "step5")


LEDGERS = {
    "step3": "step3_judge_calibration_ledger.json",
    "step4": "step4_webgpu_and_data_ledger.json",
}


def _git_head_info() -> Dict[str, object]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(paths.REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(paths.REPO_ROOT), "status", "-s"],
            text=True,
            timeout=10,
        ).strip()
        return {"head_sha": sha, "dirty_files": len(status.splitlines()) if status else 0}
    except Exception as exc:
        return {"head_sha": "unknown", "error": str(exc)}


def _sha256_file(p: Path) -> str:
    if not p.is_file():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _inputs(stage: str) -> dict[str, str]:
    # Hash the files actually on disk, including uncommitted changes.
    # This binds dataset manifests, not the contents of every local training archive.
    root = paths.REPO_ROOT
    files = {root / name for name in STAGE_SUITES[stage]}
    files.update(root / name for name in (
        "pyproject.toml", "setup.py", "scripts/run_stage_gates.py", "scripts/check_algorithm_sources.py",
        "third_party/algorithms.toml", "CMakeLists.txt",
    ))
    for folder in ("src", "csrc", "benchmarks", "runtime_wgsl", "probes", "third_party/src"):
        files.update(p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    if stage != "step1":
        files.add(root / "tests/native/mikk_parity.cpp")
        from oegproc.asset import asset_library_path
        files.add(asset_library_path())
    if stage == "step5":
        files.add(root / "scripts/verify_guardrails.py")
        files.update(root.glob("*.md"))
        files.update((root / "docs").glob("*.md"))
    return {p.relative_to(root).as_posix(): _sha256_file(p) for p in sorted(files)}


def _certificate_path(stage: str) -> Path:
    return paths.GATE_REPORTS_DIR / f"{stage}_certificate.json"


def _write_certificate(stage: str, data: dict) -> None:
    dest = _certificate_path(stage)
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def evidence_status(stage: str) -> str:
    source = _certificate_path(stage)
    if not source.is_file():
        return "MISSING"
    try:
        data = json.loads(source.read_text("utf-8"))
    except (ValueError, OSError):
        return "INVALID JSON"
    if not isinstance(data, dict) or data.get("stage") != stage:
        return "INVALID stage"
    if data.get("status") != "PASS":
        return f"UNVERIFIED ({data.get('status')})"
    if "inputs" not in data:
        return "HISTORICAL PASS (no input fingerprint)"
    if data.get("suites") != STAGE_SUITES[stage] or data["inputs"] != _inputs(stage):
        return "STALE inputs"
    if "missing" in data["inputs"].values():
        return "MISSING input"
    if data.get("python_version") != platform.python_version() or data.get("python_executable") != str(paths.VENV_PYTHON):
        return "STALE Python"
    if data.get("c99_kernel_dll_sha256") != _sha256_file(paths.SRC_ROOT / "oegproc/oegproc_kernel.dll"):
        return "STALE kernel"
    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("tests_total"), int):
        return "INVALID metrics"
    if metrics["tests_total"] <= 0 or metrics["tests_total"] != metrics.get("tests_passed"):
        return "INVALID counts"
    if any(metrics.get(field) != 0 for field in ("exit_code", "errors", "failures", "skipped")):
        return "INVALID outcome"
    if stage in LEDGERS:
        digest = _sha256_file(paths.GATE_REPORTS_DIR / LEDGERS[stage])
        if digest == "missing" or data.get("ledger_sha256") != digest:
            return "STALE ledger"
    return "PASS"


def _required_inputs(stage: str) -> dict[str, str]:
    inputs = _inputs(stage)
    missing = [key for key, digest in inputs.items() if digest == "missing"]
    if missing:
        raise FileNotFoundError(f"Missing stage inputs: {missing}")
    return inputs


def run_single_stage(stage: str) -> Dict[str, object]:
    if stage not in STAGE_SUITES:
        raise ValueError(f"Unknown stage {stage!r}; valid stages: {STAGE_ORDER}")
    index = STAGE_ORDER.index(stage)
    if index:
        verify_prior_certificates(STAGE_ORDER[index - 1])
    inputs = _required_inputs(stage)
    paths.ensure_artifacts_dirs()
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR, prefix=stage + "_") as tmp:
        # Invalidate a previous PASS before launching a potentially interrupted rerun.
        _write_certificate(stage, {"stage": stage, "status": "INCOMPLETE"})
        return _execute(stage, inputs, Path(tmp))


def _execute(stage: str, inputs: dict[str, str], work: Path) -> Dict[str, object]:
    suite_rel_paths = STAGE_SUITES[stage]
    junit_xml = work / "junit.xml"
    env = os.environ.copy()
    env["OEGPROC_STAGE_WORK"] = str(work)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTHONPATH", None)

    cmd = [
        str(paths.VENV_PYTHON),
        "-m",
        "pytest",
        "-v",
        f"--junitxml={junit_xml}",
        *suite_rel_paths,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(paths.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)

    # Parse junit xml counts if produced
    tests_total = 0
    failures = 0
    errors = 0
    skipped = 0
    if junit_xml.is_file():
        import xml.etree.ElementTree as ET
        root = ET.parse(junit_xml).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
        for ts in suites:
            tests_total += int(ts.attrib.get("tests", 0))
            failures += int(ts.attrib.get("failures", 0))
            errors += int(ts.attrib.get("errors", 0))
            skipped += int(ts.attrib.get("skipped", 0))
        junit_xml.unlink()

    passed = proc.returncode == 0 and tests_total > 0 and failures == errors == skipped == 0
    ledger_sha256 = None
    if stage in LEDGERS:
        staged = work / LEDGERS[stage]
        if staged.is_file():
            ledger_sha256 = _sha256_file(staged)
            ledger_name = staged.name if passed else f"{stage}_failed_ledger.json"
            staged.replace(paths.GATE_REPORTS_DIR / ledger_name)
        else:
            passed = False
            print(f"Missing fresh ledger: {staged.name}")
    if inputs != _inputs(stage):
        passed = False
        print("Inputs changed during execution")
    dll_path = paths.SRC_ROOT / "oegproc" / "oegproc_kernel.dll"

    cert = {
        "stage": stage,
        "status": "PASS" if passed else "FAIL",
        "issued_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repo_root": str(paths.REPO_ROOT),
        "python_executable": str(paths.VENV_PYTHON),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_head_info(),
        "c99_kernel_dll_sha256": _sha256_file(dll_path),
        "suites": suite_rel_paths,
        "inputs": inputs,
        "ledger_sha256": ledger_sha256,
        "metrics": {
            "tests_total": tests_total,
            "tests_passed": tests_total - failures - errors - skipped,
            "failures": failures,
            "errors": errors,
            "skipped": skipped,
            "elapsed_sec": elapsed_sec,
            "exit_code": proc.returncode,
        },
        "pytest_stdout_tail": proc.stdout.splitlines()[-25:],
    }
    if proc.returncode != 0:
        cert["pytest_stderr_tail"] = proc.stderr.splitlines()[-25:]

    cert_path = _certificate_path(stage)
    _write_certificate(stage, cert)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    print(f"[GATE {stage.upper()}] status={cert['status']} tests={tests_total} elapsed={elapsed_sec}s -> {cert_path}")
    return cert


def verify_prior_certificates(up_to_stage: str) -> None:
    idx = STAGE_ORDER.index(up_to_stage)
    for prev in STAGE_ORDER[: idx + 1]:
        status = evidence_status(prev)
        if status != "PASS":
            raise RuntimeError(f"Prerequisite {prev}: {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or explicitly reproduce the historical OEG-PROC v4 foundation gates; not current visual acceptance.")
    parser.add_argument("--legacy-v4", action="store_true", help="Explicit opt-in to historical V4 checks/certificates, never a new visual verdict.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="Read local evidence without running tests")
    group.add_argument("--stage", choices=STAGE_ORDER, help="Run a single stage gate and issue its certificate.")
    group.add_argument("--up-to", choices=STAGE_ORDER, help="Run all stages sequentially from step1 up to target stage.")
    group.add_argument("--verify-up-to", choices=STAGE_ORDER, help="Verify existing PASS certificates up to target stage.")
    args = parser.parse_args()

    if args.status:
        print("Historical V4 foundation evidence (not current visual acceptance)")
        print(f"Workspace: {paths.REPO_ROOT}")
        print(f"Git: {_git_head_info()}")
        for stage in STAGE_ORDER:
            print(f"{stage}: {evidence_status(stage)}")
        errors, pending = check_sources(paths.REPO_ROOT, strict=False)
        for name in pending:
            print(f"Pending algorithm review: {name}")
        for error in errors:
            print(f"Registry error: {error}")
        return int(bool(errors))

    if not args.legacy_v4:
        parser.error("These are historical V4 checks, not current visual acceptance. Use --legacy-v4 only for explicit historical reproduction.")
    if Path(sys.executable).resolve() != paths.VENV_PYTHON.resolve():
        parser.error("Use the repository virtual environment")
    if paths.DATASETS_ROOT.resolve() != paths.REPO_ROOT / "datasets" or paths.ARTIFACTS_ROOT.resolve() != paths.REPO_ROOT / "artifacts":
        parser.error("Stage evidence requires local datasets and artifacts")
    if args.verify_up_to:
        verify_prior_certificates(args.verify_up_to)
        print(f"Verified historical V4 PASS certificates for step1..{args.verify_up_to}; no current visual/product certificate issued")
        return 0

    errors, _ = check_sources(paths.REPO_ROOT, strict=False)
    if errors:
        parser.error("\n".join(errors))
    targets = [args.stage] if args.stage else list(STAGE_ORDER[: STAGE_ORDER.index(args.up_to) + 1])
    # Do not start a cumulative run if a later suite has not been implemented.
    for stage in targets:
        _required_inputs(stage)
    for st in targets:
        cert = run_single_stage(st)
        if cert["status"] != "PASS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
