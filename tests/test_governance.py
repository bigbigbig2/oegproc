"""Local regressions for source provenance, evidence freshness and ledger isolation."""
from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scripts import run_stage_gates as gates
from scripts.check_algorithm_sources import check_sources


@pytest.fixture
def work(monkeypatch):
    gates.paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=gates.paths.TMP_GPU_PROBES_DIR) as directory:
        folder = Path(directory)
        monkeypatch.setattr(gates.paths, "GATE_REPORTS_DIR", folder)
        yield folder


def test_source_inventory_checks_coverage_and_parity(work):
    registry = work / "third_party/algorithms.toml"
    registry.parent.mkdir()
    implementation = work / "src/oegproc/codec/field.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_bytes(b"def sample(): return 0\n")
    record = """schema = 1
[[algorithm]]
name = "sample"
entrypoint = "sample"
runtime = "offline"
paths = ["src/oegproc/codec/field.py"]
differences = "Test control"
"""
    registry.write_bytes((record + 'status = "pending"').encode())
    assert check_sources(work, strict=False) == ([], ["sample"])
    assert check_sources(work, strict=True)[0]
    implementation.with_name("__init__.py").write_bytes(b"from .field import sample\n")
    errors, _ = check_sources(work, strict=False)
    assert errors == ["Unregistered implementation: src/oegproc/codec/__init__.py"]
    implementation.with_name("__init__.py").write_bytes(b'"""Package."""\n')
    registry.write_bytes((record + 'status = "reviewed"\npriority = "P4"').encode())
    errors, _ = check_sources(work, strict=True)
    for field in ("alternatives", "rationale", "license", "parity_test", "evidence"):
        assert any(field in error for error in errors)


def test_missing_or_historical_evidence_cannot_authorize_a_run(work, monkeypatch):
    monkeypatch.setattr(gates, "_execute", lambda *args: pytest.fail("launched suite"))
    assert gates.evidence_status("step1") == "MISSING"
    gates._write_certificate("step1", {"stage": "step1", "status": "PASS"})
    with pytest.raises(RuntimeError, match="HISTORICAL"):
        gates.run_single_stage("step2")
    gates._certificate_path("step1").write_bytes(b"{")
    assert gates.evidence_status("step1") == "INVALID JSON"


def test_issuance_and_reverification_use_same_artifacts(work, monkeypatch):
    stage = "step4"
    ledger = gates.LEDGERS[stage]

    staging = work / "staging"
    staging.mkdir()

    def run_fixture(cmd, **kwargs):
        folder = Path(kwargs["env"]["OEGPROC_STAGE_WORK"])
        assert folder == staging
        (folder / ledger).write_bytes(b'{"ok":true}')
        (folder / "junit.xml").write_bytes(b'<testsuite tests="1" failures="0" errors="0" skipped="0"/>')
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(gates.subprocess, "run", run_fixture)
    monkeypatch.setattr(gates, "_git_head_info", lambda: {"head_sha": "fixture", "dirty_files": 0})
    inputs = gates._inputs(stage)
    gates._execute(stage, inputs, staging)
    assert gates.evidence_status(stage) == "PASS"
    certificate = json.loads(gates._certificate_path(stage).read_bytes())
    assert certificate["python_version"] == platform.python_version()
    certificate["metrics"]["skipped"] = 1
    gates._write_certificate(stage, certificate)
    assert gates.evidence_status(stage) == "INVALID outcome"
    certificate["metrics"]["skipped"] = 0
    gates._write_certificate(stage, certificate)
    (work / ledger).write_bytes(b"changed")
    assert gates.evidence_status(stage) == "STALE ledger"
    monkeypatch.setattr(gates, "_inputs", lambda _: {"altered": "file"})
    assert gates.evidence_status(stage) == "STALE inputs"


def test_partial_suite_teardown_does_not_publish_ledger(work, monkeypatch):
    import test_step3_judge_and_diagnostics as judge
    import test_step4_webgpu_bc_and_data as hardware

    monkeypatch.delenv("OEGPROC_STAGE_WORK", raising=False)
    for stage, suite in (
        ("step3", judge.Step3JudgeAndDiagnosticsTest),
        ("step4", hardware.Step4WebGpuBcAndDataTest),
    ):
        ledger = work / gates.LEDGERS[stage]
        ledger.write_bytes(b"previous")
        suite.tearDownClass()
        assert ledger.read_bytes() == b"previous"


def test_known_open_loop_control_is_backed_by_historical_ledger():
    import test_step4_webgpu_bc_and_data as hardware

    source = gates.paths.GATE_REPORTS_DIR / gates.LEDGERS["step4"]
    assert source.is_file(), "Expected Step 4 control ledger"
    records = json.loads(source.read_bytes())["halo_0byte_and_post_bc_judge_v3"]
    observed = {
        key: record["post_bc_openloop_vetoes"]
        for key, record in records.items()
        if not record["post_bc_openloop_judge_v3_passed"]
    }
    assert observed == hardware.OPEN_LOOP_NEGATIVE_CONTROLS
