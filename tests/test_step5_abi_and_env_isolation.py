"""Step 5 foundation guardrails with explicit algorithm-review debt reporting."""
import json
import subprocess
import sys

from scripts.verify_guardrails import verify_guardrails


def test_step5_guardrails_pass_and_pending_reviews_are_explicit():
    report = verify_guardrails()
    assert report["passed"], json.dumps(report, indent=2, ensure_ascii=False)
    assert report["pending_algorithm_reviews"] == [
        "Legacy specular/gloss to metallic conversion",
        "UV chart partition and tangent transport",
        "BC7 and BC5 page synthesis",
    ]


def test_step5_script_uses_repository_python_and_reports_json():
    proc = subprocess.run(
        [sys.executable, "-B", "scripts/verify_guardrails.py"],
        cwd=".",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    report = json.loads(proc.stdout)
    assert report["passed"]
    assert report["production"]["package_owned"]
