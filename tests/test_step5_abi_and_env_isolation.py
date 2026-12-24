"""Step 5 foundation guardrails, recursive poison-pill traps and Zero-Torch ABI isolation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from oegproc import paths
from scripts.check_algorithm_sources import check_sources
from scripts.verify_guardrails import verify_guardrails, verify_static_production_paths


def test_step5_guardrails_pass_and_pending_reviews_are_explicit():
    report = verify_guardrails()
    assert report["passed"], json.dumps(report, indent=2, ensure_ascii=False)
    assert report["static_production_paths"]["scanned_count"] >= 20
    assert report["pending_algorithm_reviews"] == [
        "Legacy specular/gloss to metallic conversion",
        "UV chart partition and tangent transport",
        "BC7 and BC5 page synthesis",
        "FastNoiseLite OpenSimplex2S and Cellular basis",
        "ryg_rans byte-aligned four-lane entropy core",
        "MIT Gabor noise reference kernel",
        "OpenCV offline material support contour initialization",
        "msdfgen quadratic edge distance and scanline reference",
        "MatSynth conditional Haar covariance mixture",
        "S3 LEAN raw slope moments and canonical edge 32 px Halo closure",
        "Gate 2 Group A/B post-BC analysis-by-synthesis fitter",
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


def test_step5_recursive_scanner_catches_poison_pills_in_prior_codec_csrc_and_wgsl():
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR) as tmp:
        root = Path(tmp)
        (root / "src/oegproc/prior").mkdir(parents=True)
        (root / "src/oegproc/codec").mkdir(parents=True)
        (root / "csrc").mkdir(parents=True)
        (root / "runtime_wgsl").mkdir(parents=True)

        # Clean baseline passes
        clean_py = root / "src/oegproc/codec/clean_op.py"
        clean_py.write_bytes(b"def forward(x):\n    return x\n")
        clean_res = verify_static_production_paths(root)
        assert clean_res["passed"] and clean_res["scanned_count"] == 1

        # Four distinct anti-cheat poison pills across Python, C++20 and WGSL
        pills = [
            (root / "src/oegproc/prior/leak_judge.py", b"from oegproc.judge.judge_v3 import evaluate_svbrdf_judge_v3\n", "judge_v3"),
            (root / "src/oegproc/codec/dct_fallback.py", b"def encode():\n    return 'op7f_subband'\n", "op7f"),
            (root / "csrc/asset_branch.cpp", b"// special branch for WetFloorSign_01_0\nint f() { return 0; }\n", "wetfloorsign"),
            (root / "runtime_wgsl/bad_upstream.wgsl", "// read from D:/code/EEngine - 副本/shaders\n".encode("utf-8"), "eengine - 副本"),
        ]
        for file_path, payload, expected_token in pills:
            file_path.write_bytes(payload)

        poisoned = verify_static_production_paths(root)
        assert not poisoned["passed"]
        joined = "\n".join(poisoned["violations"])
        for _, _, expected_token in pills:
            assert expected_token in joined


def test_step5_source_registry_enforces_new_csrc_cpp_implementations():
    paths.TMP_GPU_PROBES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.TMP_GPU_PROBES_DIR) as tmp:
        root = Path(tmp)
        (root / "third_party").mkdir()
        (root / "csrc").mkdir()
        # Historical kernel files are exempted, but new C++20 modules in csrc/ must register
        (root / "csrc/oegproc_kernel.c").write_bytes(b"int k(void) { return 0; }\n")
        (root / "csrc/unregistered_codec.cpp").write_bytes(b"int c() { return 1; }\n")
        (root / "third_party/algorithms.toml").write_bytes(
            b'schema = 1\n[[algorithm]]\nname = "dummy"\nentrypoint = "k"\n'
            b'runtime = "client"\npaths = ["csrc/oegproc_kernel.c"]\n'
            b'differences = "test"\nstatus = "pending"\n'
        )
        errors, _ = check_sources(root, strict=False)
        assert "Unregistered implementation: csrc/unregistered_codec.cpp" in errors


def test_step5_external_temp_dir_zero_torch_dual_dll_and_op5pak_tamper_rejection():
    code = """
import json, struct, sys
sys.modules["torch"] = None
import numpy as np
from oegproc import paths
from oegproc.asset import corner_tangents
from oegproc.gltf_io import UniversalGltfScene
from oegproc.geometry.compiler import compile_geometry_pak
from oegproc.geometry.decoder import decode_geometry_pak

pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
nrm = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
tri = np.array([[0, 1, 2]], dtype=np.uint32)
tan = corner_tangents(pos, nrm, uv, tri)
assert tan.shape == (1, 3, 4) and np.isfinite(tan).all()

glb = paths.KHRONOS5_DIR / "DamagedHelmet.glb"
scene = UniversalGltfScene(str(glb))
pak, info, _ = compile_geometry_pak(scene, use_c=True)
assert pak[:8] == b"OP5PAK01"
dec = decode_geometry_pak(pak, use_c=True)
assert len(dec["meshes"]) == len(scene.gltf["meshes"])

# Container ABI tamper 1: trailing unbilled byte must be rejected
try:
    decode_geometry_pak(pak + b"\\x00", use_c=True)
    raise AssertionError("trailing byte accepted")
except ValueError:
    pass

# Container ABI tamper 2: wrong magic header must be rejected
try:
    decode_geometry_pak(b"BADMAGIC" + pak[8:], use_c=True)
    raise AssertionError("bad magic accepted")
except ValueError:
    pass

print(json.dumps({"ok": True, "pak_bytes": len(pak), "root": str(paths.REPO_ROOT)}))
"""
    with tempfile.TemporaryDirectory() as external_tmp:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [str(paths.VENV_PYTHON), "-B", "-c", code],
            cwd=external_tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["ok"] is True
    assert out["root"] == str(paths.REPO_ROOT)
    assert out["pak_bytes"] > 1000
