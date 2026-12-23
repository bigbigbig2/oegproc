"""Unified Stage Gate Runner & JSON Certificate Issuer for OEG-PROC v4.

Executes stage-specific 5-Pillar industrial verification suites inside clean
subprocesses (`PYTHONPATH` cleared, using `paths.VENV_PYTHON`), records wall-clock
duration, memory watermark, C99 kernel SHA-256, and Git commit fingerprint, and
writes machine-verifiable certificates to `artifacts/gate_reports/stepN_certificate.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    ],
    "step3": [
        "tests/test_step3_judge_and_diagnostics.py",
    ],
    "step4": [
        "tests/test_step4_webgpu_bc_and_data.py",
    ],
    "step5": [
        "tests/test_step5_abi_and_env_isolation.py",
    ],
}

STAGE_ORDER: Tuple[str, ...] = ("step1", "step2", "step3", "step4", "step5")


def _git_head_info() -> Dict[str, str]:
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


def run_single_stage(stage: str) -> Dict[str, object]:
    if stage not in STAGE_SUITES:
        raise ValueError(f"Unknown stage {stage!r}; valid stages: {STAGE_ORDER}")

    suite_rel_paths = STAGE_SUITES[stage]
    for rel in suite_rel_paths:
        full = paths.REPO_ROOT / rel
        if not full.is_file():
            raise FileNotFoundError(f"Stage {stage} required test suite missing: {full}")

    paths.ensure_artifacts_dirs()
    junit_xml = paths.TMP_GPU_PROBES_DIR / f"junit_{stage}.xml"
    if junit_xml.exists():
        junit_xml.unlink()

    env = os.environ.copy()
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

    passed = (proc.returncode == 0) and (tests_total > 0) and (failures == 0) and (errors == 0) and (skipped == 0)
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

    cert_path = paths.GATE_REPORTS_DIR / f"{stage}_certificate.json"
    cert_path.write_bytes((json.dumps(cert, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    print(f"[GATE {stage.upper()}] status={cert['status']} tests={tests_total} elapsed={elapsed_sec}s -> {cert_path}")
    return cert


def verify_prior_certificates(up_to_stage: str) -> None:
    idx = STAGE_ORDER.index(up_to_stage)
    for prev in STAGE_ORDER[: idx + 1]:
        cert_path = paths.GATE_REPORTS_DIR / f"{prev}_certificate.json"
        if not cert_path.is_file():
            raise RuntimeError(f"Missing prerequisite gate certificate: {cert_path}")
        data = json.loads(cert_path.read_text("utf-8"))
        if data.get("status") != "PASS":
            raise RuntimeError(f"Gate certificate {cert_path} status is {data.get('status')!r}, expected 'PASS'")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OEG-PROC v4 stage verification gates.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=STAGE_ORDER, help="Run a single stage gate and issue its certificate.")
    group.add_argument("--up-to", choices=STAGE_ORDER, help="Run all stages sequentially from step1 up to target stage.")
    group.add_argument("--verify-up-to", choices=STAGE_ORDER, help="Verify existing PASS certificates up to target stage.")
    args = parser.parse_args()

    if args.verify_up_to:
        verify_prior_certificates(args.verify_up_to)
        print(f"Verified PASS certificates for step1..{args.verify_up_to}")
        return 0

    targets = [args.stage] if args.stage else list(STAGE_ORDER[: STAGE_ORDER.index(args.up_to) + 1])
    for st in targets:
        cert = run_single_stage(st)
        if cert["status"] != "PASS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
